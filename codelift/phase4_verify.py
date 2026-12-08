"""Phase 4: Post-Graph Verification & Bounded Self-Healing."""

import ast
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Optional

from codelift.llm import LLMRouter
from codelift.phase2_impact import build_dependency_graph
from codelift.phase3_patcher import apply_search_replace_patch, SEARCH_REPLACE_PATTERN
from codelift.state import AgentState, FileBatch, LearnedFix, save_checkpoint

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
    """Normalize traceback to strip volatile durations and memory addresses."""
    # Strip memory addresses e.g. 0x7f8b9c...
    clean = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", tb)
    # Strip timing values e.g. 0.05s
    clean = re.sub(r"\b\d+\.\d+s\b", "0.00s", clean)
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


def _detect_cov_target(repo_root: Optional[Path]) -> str:
    """Detect the coverage source directory for pytest-cov."""
    if repo_root is not None:
        if (repo_root / "app").is_dir():
            return "app"
        if (repo_root / "src").is_dir():
            return "src"
    return "."


def run_full_tests(
    exec_fn: Any,
    repo_root: Optional[Path] = None,
    baseline_failed_tests: Optional[set[str]] = None,
    test_targets: Optional[list[str]] = None,
) -> tuple[int, str, set[str], dict[str, int]]:
    """Execute pytest with pytest-json-report and JSON coverage in Docker container."""
    report_rel = ".pytest_report.json"
    cov_rel = ".cov.json"
    cov_target = _detect_cov_target(repo_root)
    cmd = [
        "/opt/venv-new/bin/pytest",
        "--json-report",
        f"--json-report-file=/workspace/{report_rel}",
        "--json-report-omit=keywords,log",
        f"--cov={cov_target}",
        "--cov-fail-under=0",
        f"--cov-report=json:/workspace/{cov_rel}",
        "--tb=short",
        "-q",
    ]
    if test_targets:
        cmd.extend(test_targets)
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
    if exit_code != 0 and not failures:
        failures.add(f"__pytest_infra_failure_exit_{exit_code}__")
    return exit_code, tb_output, failures, coverage


def _is_test_file(rel_path: str) -> bool:
    """Return True if rel_path points to a pytest test module or conftest."""
    p = Path(rel_path)
    if any(part in ("tests", "test") for part in p.parts):
        return True
    name = p.name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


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


def _resolve_rule_id(
    state: AgentState,
    source_file: str,
    before_snippet: str,
    after_snippet: str,
) -> str:
    """Resolve the best matching rule_id for a verified self-healing Search/Replace fix."""
    ctx = state.file_contexts.get(source_file)
    before_stripped = before_snippet.strip()
    before_lines = {line.strip() for line in before_snippet.splitlines() if line.strip()}

    if ctx:
        for cs in ctx.call_sites:
            if not cs.matched_rule_ids:
                continue
            if before_stripped and before_stripped in cs.source_snippet:
                return cs.matched_rule_ids[0]

        if before_lines:
            for cs in ctx.call_sites:
                if not cs.matched_rule_ids:
                    continue
                cs_lines = {line.strip() for line in cs.source_snippet.splitlines() if line.strip()}
                if before_lines & cs_lines:
                    return cs.matched_rule_ids[0]

    for rule in state.rules:
        candidates = (rule.target_symbol, rule.old_pattern, rule.replacement_symbol)
        if any(cand and (cand in before_snippet or cand in after_snippet) for cand in candidates):
            return rule.rule_id

    if ctx:
        for cs in ctx.call_sites:
            if cs.matched_rule_ids:
                return cs.matched_rule_ids[0]

    return "self_heal"


def resolve_cache_dir(base_dir: Path | str = ".") -> Path:
    """Resolve the .agent_cache directory, avoiding nested .agent_cache paths."""
    base = Path(base_dir)
    if base.parent.name == ".agent_cache" or base.name == ".agent_cache":
        return base
    return base / ".agent_cache"


def _record_learned_fixes(
    state: AgentState,
    applied_fixes: list[tuple[str, str, str]],
    base_dir: Path | str,
) -> None:
    """Record verified self-healing fixes into state.learned_fixes and persist to .agent_cache."""
    existing = {
        (f.rule_id, f.before_snippet, f.after_snippet, f.source_file)
        for f in state.learned_fixes
    }

    for source_file, before_snippet, after_snippet in applied_fixes:
        rule_id = _resolve_rule_id(state, source_file, before_snippet, after_snippet)
        key = (rule_id, before_snippet, after_snippet, source_file)
        if key not in existing:
            state.learned_fixes.append(
                LearnedFix(
                    rule_id=rule_id,
                    before_snippet=before_snippet,
                    after_snippet=after_snippet,
                    source_file=source_file,
                )
            )
            existing.add(key)

    cache_dir = resolve_cache_dir(base_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    learned_fixes_path = cache_dir / "learned_fixes.json"
    learned_fixes_path.write_text(
        json.dumps([f.model_dump() for f in state.learned_fixes], indent=2),
        encoding="utf-8",
    )


def _normalize_traceback_path(path: str) -> Optional[str]:
    """Strip only literal leading "./" segments; reject absolute or parent-escaping paths."""
    while path.startswith("./"):
        path = path[2:]
    if not path or path.startswith("/") or ".." in path.split("/"):
        return None
    return path


def run_phase4(
    state: AgentState,
    exec_fn: Any,
    router: Optional[LLMRouter] = None,
    base_dir: Path | str = ".",
    test_targets: Optional[list[str]] = None,
) -> AgentState:
    """Execute Phase 4: Post-Graph Verification & Bounded Self-Healing."""
    if router is None:
        router = LLMRouter()

    repo_root = Path(base_dir) / state.repo_path

    # Step 1: Run full test suite post-migration
    exit_code, output, failures, coverage = run_full_tests(
        exec_fn,
        repo_root=repo_root,
        baseline_failed_tests=state.baseline_failed_tests,
        test_targets=test_targets,
    )
    new_failures = failures - state.baseline_failed_tests

    # If all tests pass (except baseline failures) and pytest exited cleanly (or only baseline failures failed), mark batches verified
    if not new_failures and (exit_code == 0 or (bool(failures) and failures <= state.baseline_failed_tests)):
        for batch in state.batches:
            if batch.status == "type_checked":
                batch.status = "verified"
            else:
                batch.review_reasons.append("Batch did not pass the Phase 3 type gate.")
        _assign_confidence(state, coverage)
        save_checkpoint(state, 4, base_dir=base_dir)
        return state

    # Step 2: Bounded Self-Healing Loop
    pending_verified_fixes: list[tuple[str, str, str]] = []
    last_target_batch: Optional[FileBatch] = None
    total_attempts = 0
    max_total_attempts = MAX_RETRIES * max(1, len(state.batches))
    seen_error_hashes: set[str] = set()
    while new_failures and total_attempts < max_total_attempts:
        total_attempts += 1

        # Check loop breaker via normalized error hash
        err_hash = compute_error_hash(output)

        # Target batch containing the failing files
        known_files = {
            f for f in (set(state.file_contexts.keys()) | {f for b in state.batches for f in b.files})
            if not _is_test_file(f)
        }
        failing_file = None
        resolved_repo = repo_root.resolve()
        for line in output.splitlines():
            if "/workspace/" in line:
                match = re.search(r"/workspace/([a-zA-Z0-9_./-]+\.py)", line)
                if match:
                    candidate = match.group(1)
                    if (not known_files or candidate in known_files) and not _is_test_file(candidate):
                        failing_file = candidate
            # pytest --tb=short prints "app/x.py:12: in func" (no File "..." prefix)
            m_short = re.match(r"\s*([a-zA-Z0-9_./-]+\.py):\d+: ", line)
            if m_short:
                candidate = _normalize_traceback_path(m_short.group(1))
                if candidate and (not known_files or candidate in known_files) and not _is_test_file(candidate):
                    failing_file = candidate
            m_abs = re.search(r'File "([^"]+\.py)"', line)
            if m_abs:
                try:
                    candidate = Path(m_abs.group(1)).resolve().relative_to(resolved_repo).as_posix()
                    if (not known_files or candidate in known_files) and not _is_test_file(candidate):
                        failing_file = candidate
                except Exception:
                    pass
            for kf in sorted(known_files, key=len, reverse=True):
                if kf in line:
                    failing_file = kf

        if not failing_file and state.batches:
            non_test = [f for b in state.batches for f in b.files if not _is_test_file(f)]
            if non_test:
                failing_file = non_test[0]
            elif state.batches[0].files:
                failing_file = state.batches[0].files[0]

        if not state.batches:
            if any(f.startswith("__pytest_infra_failure_exit_") for f in new_failures):
                state.batches.append(
                    FileBatch(
                        batch_id=1,
                        files=[],
                        status="failed",
                        review_reasons=["Test runner failed before collecting tests."],
                    )
                )
            break
        target_batch = None
        for b in state.batches:
            if failing_file and failing_file in b.files:
                target_batch = b
                break
        if not target_batch and state.batches:
            target_batch = state.batches[0]
        if target_batch is None:
            fallback_files = [failing_file] if failing_file else []
            target_batch = FileBatch(batch_id=len(state.batches) + 1, files=fallback_files)
            state.batches.append(target_batch)

        last_target_batch = target_batch

        if not target_batch.files:
            break
        if target_batch.retries >= MAX_RETRIES:
            target_batch.status = "failed"
            reason = f"Self-healing exhausted max retries ({MAX_RETRIES})"
            if reason not in target_batch.review_reasons:
                target_batch.review_reasons.append(reason)
            break

        # Model Escalation: Attempt 1 Flash -> Attempt 2+ Pro
        model_tier = "flash" if target_batch.retries == 0 else "pro"
        err_key = f"{model_tier}:{err_hash}"

        # Loop Breaker Check: abort if same model tier hits identical error hash repeatedly
        if err_key in seen_error_hashes or err_key in target_batch.error_hashes:
            target_batch.status = "failed"
            reason = "Self-healing loop broken: identical error hash repeated"
            if reason not in target_batch.review_reasons:
                target_batch.review_reasons.append(reason)
            break

        target_batch.error_hashes.append(err_key)
        target_batch.retries += 1
        seen_error_hashes.add(err_key)

        # Pack caller and callee scopes dynamically from batch/repo files
        caller_path = failing_file or (target_batch.files[0] if target_batch.files else "app/services.py")
        all_repo_files = [f for b in state.batches for f in b.files]
        other_files = [f for f in all_repo_files if f != caller_path]
        # Prefer failing test file from traceback as read-only context so test assertions are visible
        failing_test_path = None
        for line in output.splitlines():
            m_test = re.search(r"((?:tests/)?[a-zA-Z0-9_./-]*test[a-zA-Z0-9_./-]*\.py)", line)
            if m_test:
                cand_test = m_test.group(1).lstrip("/")
                if (repo_root / cand_test).exists() and _is_test_file(cand_test):
                    failing_test_path = cand_test
                    break
        if failing_test_path and failing_test_path != caller_path:
            callee_path = failing_test_path
        elif "app/client.py" in other_files:
            callee_path = "app/client.py"
        elif other_files:
            callee_path = other_files[0]
        else:
            callee_path = "app/utils.py" if caller_path != "app/utils.py" else caller_path

        caller_code = (repo_root / caller_path).read_text(encoding="utf-8") if (repo_root / caller_path).exists() else ""
        callee_code = (repo_root / callee_path).read_text(encoding="utf-8") if (repo_root / callee_path).exists() else ""
        callee_label = f"{callee_path} (READ-ONLY TEST FILE - DO NOT PATCH)" if _is_test_file(callee_path) else callee_path

        heal_prompt = SELF_HEALING_USER_PROMPT.format(
            traceback=_truncate_traceback(output),
            caller_path=caller_path,
            caller_code=caller_code,
            callee_path=callee_label,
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

        # Apply Search/Replace patches only to known non-test application files (with AST syntax check)
        allowed_patch_files = (
            set(all_repo_files) | set(state.file_contexts.keys())
        ) - {f for f in (set(all_repo_files) | set(state.file_contexts.keys())) if _is_test_file(f)}
        response_content = resp.content if isinstance(resp.content, str) else ""
        patches = SEARCH_REPLACE_PATTERN.findall(response_content)
        modified_files = []
        # Snapshot pre-heal contents so rollback never depends on git commits existing
        file_snapshots = {caller_path: caller_code, callee_path: callee_code}
        retry_applied_fixes: list[tuple[str, str, str]] = []
        for s_b, r_b in patches:
            matches_caller = s_b in caller_code
            matches_callee = bool(callee_code) and s_b in callee_code
            if matches_caller and matches_callee:
                target_batch.review_reasons.append(
                    "Skipped ambiguous self-healing patch that matches both caller and callee."
                )
                continue
            s_ok, new_caller, _ = apply_search_replace_patch(caller_code, s_b, r_b)
            if s_ok and (not allowed_patch_files or caller_path in allowed_patch_files) and not _is_test_file(caller_path):
                try:
                    ast.parse(new_caller)
                except SyntaxError:
                    continue
                caller_code = new_caller
                (repo_root / caller_path).write_text(caller_code, encoding="utf-8")
                modified_files.append(caller_path)
                retry_applied_fixes.append((caller_path, s_b, r_b))
            elif not _is_test_file(callee_path) and (not allowed_patch_files or callee_path in allowed_patch_files):
                s_ok2, new_callee, _ = apply_search_replace_patch(callee_code, s_b, r_b)
                if s_ok2:
                    try:
                        ast.parse(new_callee)
                    except SyntaxError:
                        continue
                    callee_code = new_callee
                    (repo_root / callee_path).write_text(callee_code, encoding="utf-8")
                    modified_files.append(callee_path)
                    retry_applied_fixes.append((callee_path, s_b, r_b))

        # Run tests again to check regressions
        prev_output = output
        prev_failures_count = len(new_failures)
        exit_code, output, failures, coverage = run_full_tests(
            exec_fn,
            repo_root=repo_root,
            baseline_failed_tests=state.baseline_failed_tests,
            test_targets=test_targets,
        )
        current_new_failures = failures - state.baseline_failed_tests

        # Anti-Regression Rollback: If failures increased, roll back modified files
        if not current_new_failures < new_failures and modified_files:
            try:
                for mf in dict.fromkeys(modified_files):
                    if mf in file_snapshots:
                        (repo_root / mf).write_text(file_snapshots[mf], encoding="utf-8")
                target_batch.review_reasons.append(
                    f"Rollback triggered: retry {target_batch.retries} introduced regression"
                )
            except Exception:
                logger.exception("Rollback of self-healing patch failed for %s", modified_files)
                target_batch.review_reasons.append("Rollback failed; manual review required.")
            output = prev_output
        else:
            new_failures = current_new_failures
            if len(current_new_failures) < prev_failures_count and retry_applied_fixes:
                _record_learned_fixes(state, retry_applied_fixes, base_dir)
            else:
                pending_verified_fixes.extend(retry_applied_fixes)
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
                    logger.warning("Could not commit self-healing patch", exc_info=True)
            if not new_failures and (exit_code == 0 or (bool(failures) and failures <= state.baseline_failed_tests)):
                if pending_verified_fixes:
                    _record_learned_fixes(state, pending_verified_fixes, base_dir)
                for b in state.batches:
                    if b.status == "type_checked":
                        b.status = "verified"
                    else:
                        b.review_reasons.append("Batch did not pass the Phase 3 type gate.")
                break

    if new_failures:
        for b in state.batches:
            has_failing_file = any(
                f in output or any(f in nf for nf in new_failures)
                for f in b.files
            )
            if b.status == "failed" or b is last_target_batch or has_failing_file:
                b.status = "failed"

    _assign_confidence(state, coverage)
    save_checkpoint(state, 4, base_dir=base_dir)
    return state
