"""Core Data Contracts for Hybrid API Migration Agent."""

import hashlib
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field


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
    cache_dir = resolve_cache_dir(base_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = cache_dir / f"state_phase{phase}.json"
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        f.write(state.model_dump_json(indent=2))
    return checkpoint_file


def load_checkpoint(phase: int, base_dir: Path | str = ".") -> AgentState:
    """Load the agent state checkpoint from .agent_cache/state_phase{phase}.json."""
    cache_dir = resolve_cache_dir(base_dir)
    checkpoint_file = cache_dir / f"state_phase{phase}.json"
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint for phase {phase} does not exist at {checkpoint_file}")
    with open(checkpoint_file, "r", encoding="utf-8") as f:
        return AgentState.model_validate_json(f.read())
