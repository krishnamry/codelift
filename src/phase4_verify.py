"""Phase 4: Post-Graph Verification & Bounded Self-Healing."""

import hashlib
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Optional

from src.llm import LLMRouter
from src.phase2_impact import build_dependency_graph
from src.phase3_patcher import apply_search_replace_patch, SEARCH_REPLACE_PATTERN
from src.state import AgentState, FileBatch, save_checkpoint

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
MAX_TRACEBACK_LINES_PER_TEST = int(os.getenv("CODELIFT_MAX_TRACEBACK_LINES_PER_TEST", "80"))

SELF_HEALING_SYSTEM_PROMPT = """You are a senior debugging engineer fixing integration test failures post-SDK migration.
You will be provided with failing test tracebacks, along with the source code of both caller and callee modules.
Fix the failure by outputting minimal, surgical Search/Replace blocks in this format:

<<<<<<< SEARCH
exact lines from source
=======
replacement lines
>>>>>>> REPLACE
"""

SELF_HEALING_USER_PROMPT = """The test suite failed with the following traceback:
```
{traceback}
```

Caller Source ({caller_path}):
```python
{caller_code}
```

Callee Source ({callee_path}):
```python
{callee_code}
```

Instructions:
1. Identify the root cause of the failure between the caller and callee.
2. Produce only surgical Search/Replace blocks targeting the appropriate file(s).
3. Do NOT regress any other functionality.
"""


def normalize_traceback(tb: str) -> str:
    """Normalize traceback to strip volatile timestamps, durations, and memory addresses."""
    # Strip memory addresses e.g. 0x7f8b9c...
    clean = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", tb)
    # Strip timing values e.g. 0.05s
    clean = re.sub(r"\b\d+\.\d+s\b", "0.00s", clean)
    # Strip line numbers from pytest summaries to avoid jitter
    clean = re.sub(r":\d+:", ":LINE:", clean)
    return clean.strip()


def compute_error_hash(tb: str) -> str:
    """Compute SHA-256 hash of normalized error message."""
    norm = normalize_traceback(tb)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _truncate_traceback(tb: str, max_lines: int = MAX_TRACEBACK_LINES_PER_TEST) -> str:
    if max_lines < 1:
        raise ValueError("max_lines must be positive")

    lines = tb.splitlines()
    test_starts = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^_{3,}.*_{3,}\s*$", line)
    ]
    if not test_starts:
        return "\n".join(lines[-max_lines:])

    truncated = lines[:test_starts[0]][-max_lines:]
    for index, start in enumerate(test_starts):
        end = test_starts[index + 1] if index + 1 < len(test_starts) else len(lines)
        truncated.extend(lines[start:end][-max_lines:])
    return "\n".join(truncated)


def parse_pytest_failures(output: str) -> set[str]:
    """Extract failed test node IDs from pytest output."""
    failures = set()
    for line in output.splitlines():
        # Match FAILED tests/test_services.py::test_func
        match = re.search(r"FAILED\s+([^\s:]+::[^\s]+)", line)
        if match:
            failures.add(match.group(1))
    return failures


def parse_pytest_coverage(output: str) -> dict[str, int]:
    """Parse pytest-cov summary table into a dictionary mapping file path to coverage percentage."""
    coverage_map = {}
    lines = output.splitlines()
    in_table = False
    for line in lines:
        if "---------- coverage:" in line or "Name " in line:
            in_table = True
            continue
        if in_table:
            if line.startswith("-----") or line.startswith("TOTAL"):
                continue
            parts = line.split()
            if len(parts) >= 4 and parts[0].endswith(".py"):
                file_rel = parts[0]
                cov_str = parts[-1].rstrip("%")
                try:
                    coverage_map[file_rel] = int(cov_str)
                except ValueError:
                    pass
    return coverage_map


def run_full_tests(exec_fn: Any) -> tuple[int, str, set[str], dict[str, int]]:
    """Execute pytest with coverage in Docker container."""
    cmd = ["/opt/venv-new/bin/pytest", "--cov=app", "--tb=short", "-q"]
    exit_code, output = exec_fn(cmd)
    failures = parse_pytest_failures(output)
    coverage = parse_pytest_coverage(output)
    return exit_code, output, failures, coverage


def _assign_confidence(state: AgentState, coverage: dict[str, int]) -> None:
    """Deterministically assign HIGH CONFIDENCE or NEEDS REVIEW to every batch."""
    rule_map = {r.rule_id: r for r in state.rules}

    for batch in state.batches:
        if batch.status != "verified":
            batch.confidence = "NEEDS REVIEW"
            if not batch.review_reasons:
                batch.review_reasons.append(f"Batch status is {batch.status}")
            continue

        reasons = list(batch.review_reasons)

        if batch.retries >= 1:
            reasons.append(f"Required {batch.retries} self-healing retry/escalation(s)")

        for fp in batch.files:
            cov = coverage.get(fp)
            if cov is not None and cov == 0:
                reasons.append(f"0% test coverage in {fp} (pytest-cov)")

            ctx = state.file_contexts.get(fp)
            if ctx:
                for cs in ctx.call_sites:
                    for rid in cs.matched_rule_ids:
                        rule = rule_map.get(rid)
                        if rule and rule.change_type in ("return_type_change", "removed"):
                            reason = f"Behavioral/return change ({rule.change_type}: {rule.target_symbol})"
                            if reason not in reasons:
                                reasons.append(reason)

        # Deduplicate while preserving order
        batch.review_reasons = list(dict.fromkeys(reasons))

        if batch.review_reasons:
            batch.confidence = "NEEDS REVIEW"
        else:
            batch.confidence = "HIGH CONFIDENCE"


def run_phase4(
    state: AgentState,
    exec_fn: Any,
    router: Optional[LLMRouter] = None,
    base_dir: Path | str = ".",
) -> AgentState:
    """Execute Phase 4: Post-Graph Verification & Bounded Self-Healing."""
    if router is None:
        router = LLMRouter()

    repo_root = Path(base_dir) / state.repo_path

    # Step 1: Run full test suite post-migration
    exit_code, output, failures, coverage = run_full_tests(exec_fn)
    new_failures = failures - state.baseline_failed_tests

    # If all tests pass (except baseline failures), mark batches verified
    if not new_failures:
        for batch in state.batches:
            if batch.status == "type_checked":
                batch.status = "verified"
            else:
                batch.review_reasons.append("Batch did not pass the Phase 3 type gate.")
        _assign_confidence(state, coverage)
        save_checkpoint(state, 4, base_dir=base_dir)
        return state

    # Step 2: Bounded Self-Healing Loop
    seen_error_hashes = set()
    for retry_idx in range(MAX_RETRIES):
        if not new_failures:
            break

        # Check loop breaker via normalized error hash
        err_hash = compute_error_hash(output)

        # Target batch containing the failing files
        failing_file = None
        traceback_files = []
        for line in output.splitlines():
            match = re.search(r"""File ["'](?:/workspace/)?(app/[a-zA-Z0-9_./-]+\.py)["']""", line)
            if match:
                failing_file = match.group(1)
                traceback_files.append(failing_file)

        if not failing_file and state.batches:
            failing_file = state.batches[0].files[0]

        target_batch = None
        for b in state.batches:
            if failing_file and failing_file in b.files:
                target_batch = b
                break
        if not target_batch and state.batches:
            target_batch = state.batches[0]

        if target_batch is None:
            break

        # Loop Breaker Check: abort if error hash repeated
        if err_hash in seen_error_hashes:
            target_batch.status = "failed"
            target_batch.review_reasons.append("Self-healing loop broken: identical error hash repeated")
            break

        seen_error_hashes.add(err_hash)
        target_batch.error_hashes.append(err_hash)
        target_batch.retries += 1

        # Model Escalation: Attempt 1 Flash -> Attempt 2+ Pro
        model_tier = "flash" if target_batch.retries == 1 else "pro"

        # Pack caller and callee scopes
        caller_path = failing_file or "app/services.py"
        callee_path = next(
            (path for path in reversed(traceback_files) if path != caller_path),
            None,
        )
        if callee_path is None:
            file_paths = sorted(
                {file_path for batch in state.batches for file_path in batch.files}
                | set(state.file_contexts)
            )
            dependency_graph = build_dependency_graph(repo_root, file_paths)
            callee_path = next(
                (
                    path
                    for path in dependency_graph.successors(caller_path)
                    if state.file_contexts.get(path)
                    and state.file_contexts[path].call_sites
                ),
                "",
            )

        caller_code = (repo_root / caller_path).read_text(encoding="utf-8") if (repo_root / caller_path).exists() else ""
        callee_code = (
            (repo_root / callee_path).read_text(encoding="utf-8")
            if callee_path and (repo_root / callee_path).exists()
            else ""
        )

        heal_prompt = SELF_HEALING_USER_PROMPT.format(
            traceback=_truncate_traceback(output),
            caller_path=caller_path,
            caller_code=caller_code,
            callee_path=callee_path,
            callee_code=callee_code,
        )

        resp = router.complete(
            prompt=heal_prompt,
            system_prompt=SELF_HEALING_SYSTEM_PROMPT,
            model_tier=model_tier,
            max_tokens=3000,
            temperature=0.0,
        )
        router.track(state, resp)

        # Apply Search/Replace patches to targeted files
        patches = SEARCH_REPLACE_PATTERN.findall(resp.content)
        modified_files = []
        for s_b, r_b in patches:
            matches_caller = s_b in caller_code
            matches_callee = bool(callee_code) and s_b in callee_code
            if matches_caller and matches_callee:
                target_batch.review_reasons.append(
                    "Skipped ambiguous self-healing patch that matches both caller and callee."
                )
            elif matches_caller:
                s_ok, caller_code, _ = apply_search_replace_patch(caller_code, s_b, r_b)
                if s_ok:
                    (repo_root / caller_path).write_text(caller_code, encoding="utf-8")
                    modified_files.append(caller_path)
            elif matches_callee:
                s_ok, callee_code, _ = apply_search_replace_patch(callee_code, s_b, r_b)
                if s_ok:
                    (repo_root / callee_path).write_text(callee_code, encoding="utf-8")
                    modified_files.append(callee_path)

        # Run tests again to check regressions
        exit_code, output, failures, coverage = run_full_tests(exec_fn)
        current_new_failures = failures - state.baseline_failed_tests

        # Anti-Regression Rollback: If failures increased, roll back modified files
        if not current_new_failures < new_failures and modified_files:
            try:
                subprocess.run(
                    ["git", "checkout", "--"] + modified_files,
                    cwd=str(repo_root),
                    check=True,
                    capture_output=True,
                )
                target_batch.review_reasons.append(
                    f"Rollback triggered: retry {target_batch.retries} introduced regression"
                )
            except Exception:
                logger.exception(
                    "Failed to roll back self-healing changes for batch %s.",
                    target_batch.batch_id,
                )
        else:
            new_failures = current_new_failures
            if modified_files and os.getenv("CODELIFT_AUTO_COMMIT") == "1":
                try:
                    subprocess.run(
                        ["git", "add"] + modified_files,
                        cwd=str(repo_root),
                        check=True,
                        capture_output=True,
                    )
                    subprocess.run(
                        ["git", "commit", "-m", f"heal: retry {target_batch.retries} on batch {target_batch.batch_id}"],
                        cwd=str(repo_root),
                        check=True,
                        capture_output=True,
                    )
                except Exception:
                    logger.exception("Automatic commit failed for Phase 4 self-healing batch %s.", target_batch.batch_id)
            elif modified_files:
                logger.warning(
                    "Automatic commit skipped for Phase 4 self-healing batch %s; "
                    "set CODELIFT_AUTO_COMMIT=1 to enable.",
                    target_batch.batch_id,
                )
            if not new_failures:
                for b in state.batches:
                    if b.status == "type_checked":
                        b.status = "verified"
                    else:
                        b.review_reasons.append("Batch did not pass the Phase 3 type gate.")
                break

    if new_failures:
        failing_files = {
            match.group(1)
            for line in output.splitlines()
            if (match := re.search(r"""File ["'](?:/workspace/)?(app/[a-zA-Z0-9_./-]+\.py)["']""", line))
        }
        for b in state.batches:
            if any(file_path in b.files for file_path in failing_files):
                b.status = "failed"

    _assign_confidence(state, coverage)
    save_checkpoint(state, 4, base_dir=base_dir)
    return state
