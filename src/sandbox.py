"""Dual-Venv Docker Sandbox Management and Baseline Capture."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Optional
import docker
from docker.models.containers import Container

from src.state import AgentState


@dataclass
class ExecResult:
    """Structured execution result from sandbox command."""

    exit_code: int
    stdout: str
    stderr: str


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
        except Exception:
            self.container = None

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
        local_cmd = [cmd[0], *cmd[1:]]
        try:
            proc = subprocess.run(
                local_cmd,
                cwd=str(self.repo_path),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ExecResult(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired:
            return ExecResult(exit_code=124, stdout="", stderr=f"Command timed out after {timeout}s")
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
                pass
            self.container = None

    def __enter__(self) -> "DockerSandbox":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def capture_baseline(state: AgentState, exec_fn: Any, repo_root: Path) -> AgentState:
    """Run baseline pytest via pytest-json-report on /opt/venv-old and tag git pre-migration-baseline."""
    report_rel = ".pytest_baseline.json"
    cmd = [
        "/opt/venv-old/bin/pytest",
        "--json-report",
        f"--json-report-file=/workspace/{report_rel}",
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
            pass
        finally:
            try:
                report_path.unlink()
            except Exception:
                pass

    if not failed_nodeids and exit_code != 0:
        for line in output.splitlines():
            match = re.search(r"FAILED\s+([^\s:]+::[^\s]+)", line)
            if match:
                failed_nodeids.add(match.group(1))

    state.baseline_failed_tests = failed_nodeids

    # Ensure target repo is git-initialized, then create tag pre-migration-baseline
    try:
        if not (repo_root / ".git").exists():
            subprocess.run(["git", "init"], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Migration Agent"], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "agent@migration.ai"], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "chore: initial pre-migration baseline"], cwd=str(repo_root), check=True, capture_output=True)

        subprocess.run(
            ["git", "tag", "-f", "pre-migration-baseline"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
        )
    except Exception:
        pass

    return state
