"""Dual-Venv Docker Sandbox Management and Baseline Capture."""

import os
from pathlib import Path
import re
import subprocess
from typing import Any, Optional
import docker
from docker.models.containers import Container

from src.state import AgentState


class DockerSandbox:
    """Manages persistent dual-venv Docker sandbox container."""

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
        except Exception as e:
            self.container = None

    def exec(self, cmd: list[str] | str, workdir: str = "/workspace") -> tuple[int, str]:
        """Execute command inside container or fallback locally."""
        if self.container is not None:
            res = self.container.exec_run(cmd, workdir=workdir)
            out = res.output.decode("utf-8", errors="replace") if isinstance(res.output, bytes) else str(res.output or "")
            return res.exit_code or 0, out

        cmd_list = cmd if isinstance(cmd, list) else cmd.split()
        try:
            res = subprocess.run(
                cmd_list,
                cwd=str(self.repo_path),
                capture_output=True,
                text=True,
            )
            return res.returncode, res.stdout + "\n" + res.stderr
        except Exception as e:
            return 1, str(e)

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
    """Run baseline pytest on /opt/venv-old, record failures, and tag git pre-migration-baseline."""
    cmd = ["/opt/venv-old/bin/pytest", "--tb=no", "-q"]
    exit_code, output = exec_fn(cmd)

    failed_nodeids = set()
    for line in output.splitlines():
        match = re.search(r"FAILED\s+([^\s:]+::[^\s]+)", line)
        if match:
            failed_nodeids.add(match.group(1))
        elif "::" in line and ("FAILED" in line or line.strip().startswith("FAILED")):
            parts = line.strip().split()
            for p in parts:
                if "::" in p:
                    failed_nodeids.add(p)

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
