"""Phase 4: Post-Graph Verification & Bounded Self-Healing."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Optional

from src.llm import LLMRouter
from src.phase3_patcher import apply_search_replace_patch, SEARCH_REPLACE_PATTERN
from src.state import AgentState, FileBatch, save_checkpoint

MAX_RETRIES = 3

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


def parse_pytest_json_report(
    report_path: Path,
    baseline_failed_tests: Optional[set[str]] = None,
) -> tuple[set[str], str]:
    """Parse pytest-json-report file for exact failed nodeids and structured tracebacks."""
    baseline = baseline_failed_tests or set()
    failures: set[str] = set()
    tracebacks: list[str] = []

    data = json.loads(report_path.read_text(encoding="utf-8"))
    for t in data.get("tests", []):
        nodeid = t.get("nodeid", "")
        if t.get("outcome") in ("failed", "error") and nodeid:
            failures.add(nodeid)
            if nodeid not in baseline:
                for stage in ("setup", "call", "teardown"):
                    stage_data = t.get(stage) or {}
                    longrepr = stage_data.get("longrepr")
                    if longrepr:
                        tracebacks.append(f"=== {nodeid} ({stage}) ===\n{longrepr}")
                    elif stage_data.get("crash"):
                        tracebacks.append(f"=== {nodeid} ({stage}) ===\n{stage_data['crash']}")

    for c in data.get("collectors", []):
        if c.get("outcome") == "failed":
            nodeid = c.get("nodeid", "collection_error")
            failures.add(nodeid)
            if nodeid not in baseline and c.get("longrepr"):
                tracebacks.append(f"=== {nodeid} (collection) ===\n{c['longrepr']}")

    return failures, "\n\n".join(tracebacks)


def parse_coverage_json(cov_path: Path) -> dict[str, int]:
    """Parse pytest-cov JSON report into per-file integer coverage percentages."""
    data = json.loads(cov_path.read_text(encoding="utf-8"))
    coverage_map: dict[str, int] = {}
    for fp, info in data.get("files", {}).items():
        rel_fp = fp.replace("/workspace/", "").lstrip("/")
        pct = info.get("summary", {}).get("percent_covered")
        if pct is not None:
            coverage_map[rel_fp] = int(round(float(pct)))
    return coverage_map


def run_full_tests(
    exec_fn: Any,
    repo_root: Optional[Path] = None,
    baseline_failed_tests: Optional[set[str]] = None,
) -> tuple[int, str, set[str], dict[str, int]]:
    """Execute pytest with pytest-json-report and JSON coverage in Docker container."""
    report_rel = ".pytest_report.json"
    cov_rel = ".cov.json"
    cmd = [
        "/opt/venv-new/bin/pytest",
        "--json-report",
        f"--json-report-file=/workspace/{report_rel}",
        "--json-report-omit=keywords,log",
        "--cov=app",
        f"--cov-report=json:/workspace/{cov_rel}",
        "--tb=short",
        "-q",
    ]
    exit_code, output = exec_fn(cmd)

    failures: set[str] = set()
    structured_tb = ""
    coverage: dict[str, int] = {}

    if repo_root is not None:
        report_path = repo_root / report_rel
        cov_path = repo_root / cov_rel
        if report_path.exists():
            try:
                failures, structured_tb = parse_pytest_json_report(
                    report_path, baseline_failed_tests=baseline_failed_tests
                )
            except Exception:
                failures = parse_pytest_failures(output)
            finally:
                try:
                    report_path.unlink()
                except Exception:
                    pass
        else:
            failures = parse_pytest_failures(output)

        if cov_path.exists():
            try:
                coverage = parse_coverage_json(cov_path)
            except Exception:
                coverage = parse_pytest_coverage(output)
            finally:
                try:
                    cov_path.unlink()
                except Exception:
                    pass
        else:
            coverage = parse_pytest_coverage(output)
    else:
        failures = parse_pytest_failures(output)
        coverage = parse_pytest_coverage(output)

    tb_output = structured_tb if structured_tb else output
    return exit_code, tb_output, failures, coverage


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
        elif batch.patch_method in ("codemod", "llm", "hybrid", None):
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
    exit_code, output, failures, coverage = run_full_tests(
        exec_fn, repo_root=repo_root, baseline_failed_tests=state.baseline_failed_tests
    )
    new_failures = failures - state.baseline_failed_tests

    # If all tests pass (except baseline failures), mark batches verified
    if not new_failures:
        for batch in state.batches:
            batch.status = "verified"
        _assign_confidence(state, coverage)
        save_checkpoint(state, 4, base_dir=base_dir)
        return state

    # Step 2: Bounded Self-Healing Loop
    for retry_idx in range(MAX_RETRIES):
        if not new_failures:
            break

        # Check loop breaker via normalized error hash
        err_hash = compute_error_hash(output)

        # Target batch containing the failing files
        failing_file = None
        for line in output.splitlines():
            if "/workspace/app/" in line:
                match = re.search(r"/workspace/(app/[a-zA-Z0-9_\.]+\.py)", line)
                if match:
                    failing_file = match.group(1)
                    break

        if not failing_file and state.batches:
            failing_file = state.batches[0].files[0]

        target_batch = None
        for b in state.batches:
            if failing_file and failing_file in b.files:
                target_batch = b
                break
        if not target_batch and state.batches:
            target_batch = state.batches[0]

        # Loop Breaker Check: abort if error hash repeated
        if err_hash in target_batch.error_hashes:
            target_batch.status = "failed"
            target_batch.review_reasons.append("Self-healing loop broken: identical error hash repeated")
            break

        target_batch.error_hashes.append(err_hash)
        target_batch.retries += 1

        # Model Escalation: Attempt 1 Flash -> Attempt 2+ Pro
        model_tier = "flash" if target_batch.retries == 1 else "pro"

        # Pack caller and callee scopes
        caller_path = failing_file or "app/services.py"
        callee_path = "app/client.py" if caller_path != "app/client.py" else "app/utils.py"

        caller_code = (repo_root / caller_path).read_text(encoding="utf-8") if (repo_root / caller_path).exists() else ""
        callee_code = (repo_root / callee_path).read_text(encoding="utf-8") if (repo_root / callee_path).exists() else ""

        heal_prompt = SELF_HEALING_USER_PROMPT.format(
            traceback=output,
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

        # Apply Search/Replace patches to targeted files (supports Tier A & Tier B)
        patches = SEARCH_REPLACE_PATTERN.findall(resp.content)
        modified_files = []
        for s_b, r_b in patches:
            s_ok, new_caller, _ = apply_search_replace_patch(caller_code, s_b, r_b)
            if s_ok:
                caller_code = new_caller
                (repo_root / caller_path).write_text(caller_code, encoding="utf-8")
                modified_files.append(caller_path)
            else:
                s_ok2, new_callee, _ = apply_search_replace_patch(callee_code, s_b, r_b)
                if s_ok2:
                    callee_code = new_callee
                    (repo_root / callee_path).write_text(callee_code, encoding="utf-8")
                    modified_files.append(callee_path)

        # Run tests again to check regressions
        prev_failures_count = len(new_failures)
        exit_code, output, failures, coverage = run_full_tests(
            exec_fn, repo_root=repo_root, baseline_failed_tests=state.baseline_failed_tests
        )
        current_new_failures = failures - state.baseline_failed_tests

        # Anti-Regression Rollback: If failures increased, roll back modified files
        if len(current_new_failures) > prev_failures_count and modified_files:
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
                pass
        else:
            new_failures = current_new_failures
            if modified_files:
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
                    pass
            if not new_failures:
                for b in state.batches:
                    b.status = "verified"
                break

    if new_failures:
        for b in state.batches:
            if b.status != "verified":
                b.status = "failed"

    _assign_confidence(state, coverage)
    save_checkpoint(state, 4, base_dir=base_dir)
    return state
