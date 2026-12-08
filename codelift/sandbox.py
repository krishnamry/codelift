"""Dual-Venv Docker Sandbox Management and Baseline Capture."""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Optional
import docker
from docker.models.containers import Container

from codelift.state import AgentState, DeprecationSignal


@dataclass
class ExecResult:
    """Structured execution result from sandbox command."""

    exit_code: int
    stdout: str
    stderr: str

logger = logging.getLogger(__name__)


class DockerSandbox:
    """Manages persistent dual-venv Docker sandbox container with enforced command timeouts."""

    def __init__(
        self,
        repo_path: Path | str,
        image: str = "api-migration-sandbox:latest",
        network_disabled: bool = True,
        auto_start: bool = True,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.image = image
        self.network_disabled = network_disabled
        self.client: Optional[docker.DockerClient] = None
        self.container: Optional[Container] = None
        self.start_error: Optional[str] = None
        self.mode: str = "docker"
        if auto_start:
            self.start()

    def start(self) -> None:
        """Start persistent container running sleep infinity."""
        try:
            self.client = docker.from_env()
            uid = os.getuid()
            gid = os.getgid()
            self.container = self.client.containers.run(
                image=self.image,
                command=["sleep", "infinity"],
                detach=True,
                network_disabled=self.network_disabled,
                mem_limit="1g",
                nano_cpus=1_000_000_000,
                user=f"{uid}:{gid}",
                environment={"PYTHONDONTWRITEBYTECODE": "1"},
                volumes={str(self.repo_path): {"bind": "/workspace", "mode": "rw"}},
            )
            self.mode = "docker"
            self.start_error = None
        except Exception as exc:
            self.container = None
            self.mode = "local_fallback"
            self.start_error = f"{type(exc).__name__}: {exc}"
            logger.error("Docker sandbox failed to start; using local fallback: %s", exc)

    def run(
        self,
        cmd: list[str],
        env: str = "new",
        timeout: int = 60,
        workdir: str = "/workspace",
    ) -> ExecResult:
        """Run command inside target virtualenv wrapped with Linux timeout -k 5."""
        venv_bin = "/opt/venv-old/bin" if env == "old" else "/opt/venv-new/bin"
        binary = cmd[0] if cmd[0].startswith("/") else f"{venv_bin}/{cmd[0]}"
        full_cmd = ["timeout", "-k", "5", str(timeout), binary, *cmd[1:]]

        if self.container is not None:
            res = self.container.exec_run(full_cmd, demux=True, workdir=workdir)
            raw_out, raw_err = res.output if isinstance(res.output, tuple) else (res.output, b"")
            out = (raw_out or b"").decode("utf-8", errors="replace")
            err = (raw_err or b"").decode("utf-8", errors="replace")
            return ExecResult(exit_code=res.exit_code or 0, stdout=out, stderr=err)

        # Local fallback if container not available
        host_cmd: list[str] = []
        for idx, arg in enumerate(cmd):
            if idx == 0 and arg.startswith(("/opt/venv-old/bin/", "/opt/venv-new/bin/")):
                tool = Path(arg).name
                resolved_tool = shutil.which(tool)
                if resolved_tool:
                    host_cmd.append(resolved_tool)
                elif tool == "pytest":
                    host_cmd.extend([sys.executable, "-m", "pytest"])
                else:
                    host_cmd.append(tool)
            elif arg == "/workspace":
                host_cmd.append(str(self.repo_path))
            else:
                host_cmd.append(arg.replace("/workspace/", f"{self.repo_path}/"))

        host_cwd = workdir.replace("/workspace", str(self.repo_path))

        try:
            proc = subprocess.run(
                host_cmd,
                cwd=host_cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ExecResult(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired:
            return ExecResult(exit_code=124, stdout="", stderr=f"Command timed out after {timeout}s")
        except FileNotFoundError as exc:
            return ExecResult(exit_code=127, stdout="", stderr=f"Local fallback binary missing: {exc}")
        except Exception as e:
            return ExecResult(exit_code=1, stdout="", stderr=str(e))

    def exec(
        self,
        cmd: list[str] | str,
        workdir: str = "/workspace",
        timeout: int = 60,
    ) -> tuple[int, str]:
        """Backward-compatible wrapper returning (exit_code, combined_output) with timeout enforcement."""
        cmd_list = cmd if isinstance(cmd, list) else cmd.split()
        env = "old" if cmd_list[0].startswith("/opt/venv-old") else "new"
        res = self.run(cmd_list, env=env, timeout=timeout, workdir=workdir)
        combined = res.stdout
        if res.stderr:
            combined = f"{res.stdout}\n{res.stderr}".strip()
        return res.exit_code, combined

    def stop(self) -> None:
        """Stop and remove container."""
        if self.container is not None:
            try:
                self.container.stop(timeout=2)
                self.container.remove()
            except Exception:
                logger.exception("Failed to stop or remove the Docker sandbox container.")
            self.container = None

    def __enter__(self) -> "DockerSandbox":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def parse_baseline_warnings(report_path: Path, repo_root: Path) -> list[DeprecationSignal]:
    """Parse pytest-json-report warnings array, keeping only repo-local files relative to repo_root."""
    if not report_path.exists():
        return []
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    resolved_repo = repo_root.resolve()
    signals: list[DeprecationSignal] = []
    seen: set[tuple[str, int, str]] = set()

    for w in data.get("warnings", []):
        if not isinstance(w, dict):
            continue
        raw_filename = str(w.get("filename") or "").strip()
        message = str(w.get("message") or "").strip()
        try:
            lineno = int(w.get("lineno") or 0)
        except (TypeError, ValueError):
            lineno = 0

        if not raw_filename or not message or lineno <= 0:
            continue

        # Filter out third-party site-packages / dist-packages / stdlib / venv files
        normalized_raw = raw_filename.replace("\\", "/")
        if any(seg in normalized_raw for seg in ("site-packages", "dist-packages", "/opt/venv-", "/usr/lib/", "/usr/local/lib/")):
            continue

        rel_path: Optional[str] = None
        if normalized_raw.startswith("/workspace/"):
            rel_path = normalized_raw[len("/workspace/"):].lstrip("/")
        elif normalized_raw == "/workspace":
            continue
        else:
            p = Path(normalized_raw)
            if p.is_absolute():
                try:
                    rel_path = p.resolve().relative_to(resolved_repo).as_posix()
                except ValueError:
                    continue
            else:
                candidate = normalized_raw.removeprefix("./")
                if not candidate.startswith(".."):
                    rel_path = candidate

        if not rel_path or rel_path.startswith((".venv/", "venv/", ".agent_cache/")):
            continue

        key = (rel_path, lineno, message)
        if key not in seen:
            seen.add(key)
            signals.append(DeprecationSignal(file_path=rel_path, lineno=lineno, message=message))

    return signals


def capture_baseline(state: AgentState, exec_fn: Any, repo_root: Path) -> AgentState:
    """Run baseline pytest via pytest-json-report on /opt/venv-old and tag git pre-migration-baseline."""
    report_rel = ".agent_cache/baseline.json"
    cache_dir = repo_root / ".agent_cache"
    if repo_root.is_dir():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.exception("Unable to create baseline cache directory %s.", cache_dir)
            return state
    report_path = repo_root / report_rel
    report_path.unlink(missing_ok=True)
    cmd = [
        "/opt/venv-old/bin/pytest",
        "-W",
        "default::DeprecationWarning",
        "-W",
        "default::FutureWarning",
        "--json-report",
        f"--json-report-file={report_rel}",
        "--json-report-omit=keywords,log",
        "--tb=no",
        "-q",
    ]
    exit_code, output = exec_fn(cmd)

    failed_nodeids: set[str] = set()
    report_path = repo_root / report_rel
    if report_path.exists():
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            for t in data.get("tests", []):
                if t.get("outcome") in ("failed", "error"):
                    failed_nodeids.add(t["nodeid"])
            for c in data.get("collectors", []):
                if c.get("outcome") == "failed" and c.get("nodeid"):
                    failed_nodeids.add(c["nodeid"])
        except Exception:
            logger.warning("Could not parse baseline test report", exc_info=True)

    if not failed_nodeids and exit_code != 0:
        for line in output.splitlines():
            match = re.search(r"FAILED\s+([^\s:]+::[^\s]+)", line)
            if match:
                failed_nodeids.add(match.group(1))

    state.baseline_failed_tests = failed_nodeids
    state.baseline_warnings = parse_baseline_warnings(report_path, repo_root)

    # Ensure target repo is git-initialized and has git identity, then tag pre-migration-baseline
    try:
        git_root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if git_root_result.returncode == 0:
            git_root = Path(git_root_result.stdout.strip()).resolve()
        elif os.getenv("CODELIFT_AUTO_COMMIT") == "1":
            subprocess.run(["git", "init"], cwd=str(repo_root), check=True, capture_output=True)
            git_root = repo_root.resolve()
        else:
            logger.warning(
                "No Git repository found; baseline tag was skipped. Set CODELIFT_AUTO_COMMIT=1 to initialize and commit."
            )
            return state

        name_chk = subprocess.run(["git", "config", "user.name"], cwd=str(repo_root), capture_output=True, text=True)
        if name_chk.returncode != 0 or not name_chk.stdout.strip():
            subprocess.run(["git", "config", "user.name", "Migration Agent"], cwd=str(repo_root), check=True, capture_output=True)
        email_chk = subprocess.run(["git", "config", "user.email"], cwd=str(repo_root), capture_output=True, text=True)
        if email_chk.returncode != 0 or not email_chk.stdout.strip():
            subprocess.run(["git", "config", "user.email", "agent@migration.ai"], cwd=str(repo_root), check=True, capture_output=True)

        head_chk = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=str(repo_root), capture_output=True)
        if head_chk.returncode != 0 and os.getenv("CODELIFT_AUTO_COMMIT") == "1":
            subprocess.run(["git", "add", "."], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(["git", "reset", "--", ".agent_cache"], cwd=str(repo_root), capture_output=True)
            subprocess.run(["git", "commit", "-m", "chore: initial pre-migration baseline"], cwd=str(repo_root), check=True, capture_output=True)
            logger.warning("Created initial baseline commit because CODELIFT_AUTO_COMMIT=1.")
            git_root = repo_root.resolve()
        elif head_chk.returncode != 0:
            logger.warning(
                "No Git repository found; baseline tag was skipped. Set CODELIFT_AUTO_COMMIT=1 to initialize and commit."
            )
            return state

        tag_check = subprocess.run(
            ["git", "tag", "--list", "pre-migration-baseline"],
            cwd=str(git_root),
            check=True,
            capture_output=True,
            text=True,
        )
        if tag_check.stdout.strip():
            logger.warning("Git tag pre-migration-baseline already exists; reusing it.")
        else:
            subprocess.run(
                ["git", "tag", "pre-migration-baseline"],
                cwd=str(git_root),
                check=True,
                capture_output=True,
            )
    except Exception:
        logger.exception("Failed to create or reuse the pre-migration Git baseline.")

    return state
