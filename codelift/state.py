"""Core Data Contracts for Hybrid API Migration Agent."""

<<<<<<< HEAD:src/state.py
import json
import logging
=======
>>>>>>> origin/main:codelift/state.py
import hashlib
from pathlib import Path
import subprocess
from typing import Literal
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def _repo_cache_dir(base_dir: Path | str, repo_path: Path | str) -> Path:
    resolved_repo = (Path(base_dir) / repo_path).resolve()
    repo_key = hashlib.sha256(str(resolved_repo).encode("utf-8")).hexdigest()[:16]
    return Path(base_dir) / ".agent_cache" / repo_key


class MigrationRule(BaseModel):
    rule_id: str
    target_symbol: str
    replacement_symbol: str | None = None
    change_type: Literal["rename", "signature_change", "return_type_change", "removed"]
    old_pattern: str
    new_pattern: str
    notes: str
    is_deterministic: bool = False  # True only for clean 1-to-1 renames
    verified_against_sdk: bool = False


class DeprecationSignal(BaseModel):
    file_path: str
    lineno: int
    message: str


class LearnedFix(BaseModel):
    rule_id: str
    before_snippet: str
    after_snippet: str
    source_file: str


class CallSite(BaseModel):
    file_path: str
    symbol: str
    enclosing_scope: str  # Function or class name
    start_line: int
    end_line: int
    source_snippet: str
    matched_rule_ids: list[str]
    pyright_errors: list[str] = Field(default_factory=list)
    deprecation_warnings: list[str] = Field(default_factory=list)


class FileContext(BaseModel):
    file_path: str
    imports: list[str]
    module_globals: list[str]  # Top-level ast.Assign / ast.AnnAssign (depth 0)
    call_sites: list[CallSite]


class FileBatch(BaseModel):
    batch_id: int
    files: list[str]  # Usually 1 file; >1 only for circular imports (SCC)
    status: Literal["pending", "patched", "type_checked", "verified", "failed"] = "pending"
    patch_method: Literal["codemod", "llm", "hybrid"] | None = None
    retries: int = 0
    error_hashes: list[str] = Field(default_factory=list)
    confidence: Literal["HIGH CONFIDENCE", "NEEDS REVIEW"] = "NEEDS REVIEW"
    review_reasons: list[str] = Field(default_factory=list)


class AgentState(BaseModel):
    repo_path: str
    target_sdk: str
    rules: list[MigrationRule] = Field(default_factory=list)
    baseline_failed_tests: set[str] = Field(default_factory=set)
    baseline_warnings: list[DeprecationSignal] = Field(default_factory=list)
    learned_fixes: list[LearnedFix] = Field(default_factory=list)
    file_contexts: dict[str, FileContext] = Field(default_factory=dict)
    batches: list[FileBatch] = Field(default_factory=list)
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    pyright_ok: bool = True


def resolve_cache_dir(base_dir: Path | str = ".") -> Path:
    """Resolve the .agent_cache directory, avoiding nested .agent_cache paths."""
    p = Path(base_dir)
    if p.parent.name == ".agent_cache" or p.name == ".agent_cache":
        return p
    return p / ".agent_cache"


def get_repo_cache_dir(base_dir: Path | str, repo_root: Path | str) -> Path:
    """Return a repo-scoped cache directory under .agent_cache/<repo_hash>."""
    repo_hash = hashlib.sha256(str(Path(repo_root).resolve()).encode()).hexdigest()[:12]
    return Path(base_dir) / ".agent_cache" / repo_hash


def save_checkpoint(state: AgentState, phase: int, base_dir: Path | str = ".") -> Path:
    """Save the agent state checkpoint to .agent_cache/state_phase{phase}.json."""
<<<<<<< HEAD:src/state.py
    cache_dir = _repo_cache_dir(base_dir, state.repo_path)
=======
    cache_dir = resolve_cache_dir(base_dir)
>>>>>>> origin/main:codelift/state.py
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = cache_dir / f"state_phase{phase}.json"
    checkpoint_data = state.model_dump(mode="json")
    repo_root = Path(base_dir) / state.repo_path
    if repo_root.is_dir():
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if commit_result.returncode == 0:
            checkpoint_data["_phase_commit"] = commit_result.stdout.strip()
        else:
            logger.warning("Unable to record Git commit for phase %s: %s", phase, commit_result.stderr.strip())
    else:
        logger.warning("Unable to record Git commit for phase %s: repository path does not exist.", phase)
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump(checkpoint_data, f, indent=2)
    return checkpoint_file


def load_checkpoint(phase: int, base_dir: Path | str = ".") -> AgentState:
    """Load the agent state checkpoint from .agent_cache/state_phase{phase}.json."""
<<<<<<< HEAD:src/state.py
    checkpoint_file = Path(base_dir) / ".agent_cache" / f"state_phase{phase}.json"
    return _load_checkpoint_file(checkpoint_file, phase, base_dir)


def load_checkpoint_for_repo(
    phase: int,
    repo_path: Path | str,
    base_dir: Path | str = ".",
) -> AgentState:
    """Load a repository-scoped checkpoint, falling back to the legacy cache location."""
    checkpoint_file = _repo_cache_dir(base_dir, repo_path) / f"state_phase{phase}.json"
    if not checkpoint_file.exists():
        legacy_checkpoint = Path(base_dir) / ".agent_cache" / f"state_phase{phase}.json"
        if not legacy_checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint for phase {phase} does not exist at {checkpoint_file}")
        state = _load_checkpoint_file(legacy_checkpoint, phase, base_dir)
        expected_repo = (Path(base_dir) / repo_path).resolve()
        actual_repo = (Path(base_dir) / state.repo_path).resolve()
        if expected_repo != actual_repo:
            raise ValueError(f"Legacy checkpoint belongs to a different repository: {legacy_checkpoint}")
        return state
    return _load_checkpoint_file(checkpoint_file, phase, base_dir)


def _load_checkpoint_file(
    checkpoint_file: Path,
    phase: int,
    base_dir: Path | str,
) -> AgentState:
=======
    cache_dir = resolve_cache_dir(base_dir)
    checkpoint_file = cache_dir / f"state_phase{phase}.json"
>>>>>>> origin/main:codelift/state.py
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint for phase {phase} does not exist at {checkpoint_file}")
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        checkpoint_data = json.load(f)
    phase_commit = checkpoint_data.pop("_phase_commit", None)
    state = AgentState.model_validate(checkpoint_data)
    if not phase_commit:
        raise ValueError(f"Checkpoint for phase {phase} has no Git commit; refusing unsafe resume.")

    repo_root = Path(base_dir) / state.repo_path
    current_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status_output = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    dirty_entries = [
        line for line in status_output.splitlines()
        if not line[3:].strip().startswith(".agent_cache/")
    ]
    if current_commit != phase_commit or dirty_entries:
        raise ValueError(
            f"working tree differs from phase {phase} checkpoint commit; refusing unsafe resume."
        )
    return state
