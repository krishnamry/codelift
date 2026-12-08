"""Confidence Scoring & Audit Report Generation via Jinja2."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import subprocess
from typing import Any
import jinja2

from codelift.state import AgentState, resolve_cache_dir

logger = logging.getLogger(__name__)


def compute_scorecard(state: AgentState, elapsed_seconds: float) -> dict[str, Any]:
    """Calculate aggregate migration metrics and statistics."""
    repo_root = Path(state.repo_path)
    changed_files: set[str] = set()
    if repo_root.is_dir():
        tag_check = subprocess.run(
            ["git", "tag", "--list", "pre-migration-baseline"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        reference = (
            "pre-migration-baseline"
            if tag_check.returncode == 0 and tag_check.stdout.strip()
            else "HEAD~1..HEAD"
        )
        diff_result = subprocess.run(
            ["git", "diff", "--relative", "--name-only", reference],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if diff_result.returncode == 0:
            changed_files = {Path(file_path).as_posix() for file_path in diff_result.stdout.splitlines()}
        else:
            logger.warning("Unable to determine changed files for scorecard: %s", diff_result.stderr.strip())
    else:
        logger.warning("Unable to determine changed files for scorecard: repository path does not exist.")

    file_methods: dict[str, str] = {}
    batch_files: set[str] = set()

    pass_at_1 = 0
    pass_at_3 = 0
    failed_count = 0

    for b in state.batches:
        for f in b.files:
            batch_files.add(f)
            if b.patch_method:
                previous_method = file_methods.get(f)
                file_methods[f] = (
                    b.patch_method
                    if previous_method is None or previous_method == b.patch_method
                    else "hybrid"
                )

        if b.status == "verified" and b.patch_method is not None:
            if b.retries == 0:
                pass_at_1 += 1
            else:
                pass_at_3 += 1
        elif b.status == "failed":
            failed_count += 1

    unique_files = batch_files.intersection(changed_files)
    codemod_files = sum(file_methods[file_path] == "codemod" for file_path in file_methods)
    llm_files = sum(file_methods[file_path] in ("llm", "hybrid") for file_path in file_methods)
    total_patched = codemod_files + llm_files
    codemod_percent = int((codemod_files / total_patched) * 100) if total_patched > 0 else 0

    return {
        "files_migrated": len(unique_files),
        "codemod_count": codemod_files,
        "llm_count": llm_files,
        "codemod_percent": codemod_percent,
        "pass_at_1": pass_at_1,
        "pass_at_3": pass_at_3,
        "regressions": failed_count,
        "baseline_ignored": len(state.baseline_failed_tests),
        "total_tokens_in": state.total_tokens_in,
        "total_tokens_out": state.total_tokens_out,
        "total_cost_usd": state.total_cost_usd,
        "elapsed_seconds": elapsed_seconds,
    }


def get_unified_diff(repo_root: Path) -> str:
    """Extract unified git diff between the pre-migration baseline and working tree."""
    try:
        # Check if pre-migration-baseline tag exists
        tag_check = subprocess.run(
            ["git", "tag", "-l", "pre-migration-baseline"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        if "pre-migration-baseline" in tag_check.stdout:
            res = subprocess.run(
                ["git", "diff", "pre-migration-baseline"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip()
        else:
            # Fall back to root commit diff
            res = subprocess.run(
                ["git", "diff", "HEAD~1..HEAD"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            return res.stdout.strip() or "No git changes."
    except Exception as e:
        return f"Unable to generate git diff: {e}"


def render_audit_report(
    state: AgentState,
    elapsed_seconds: float = 0.0,
    base_dir: Path | str = ".",
    template_dir: Path | str = "templates",
) -> str:
    """Render audit_report.md using Jinja2 with deterministic scoring and diff."""
    repo_root = (Path(base_dir) / state.repo_path).resolve()
    template_path = Path(base_dir) / template_dir / "audit_report.md.j2"
    if not template_path.exists():
        template_path = Path(__file__).resolve().parent.parent / template_dir / "audit_report.md.j2"

    scorecard = compute_scorecard(state, elapsed_seconds)

    file_risk_rows = []
    for b in state.batches:
        files_str = ", ".join(b.files)
        badge = (
            "🟢 `HIGH CONFIDENCE`"
            if b.confidence == "HIGH CONFIDENCE"
            else "⚠️ `NEEDS REVIEW`"
        )
        notes = "; ".join(b.review_reasons) if b.review_reasons else "All automated checks and tests passed cleanly"
        file_risk_rows.append(
            {
                "files": files_str,
                "patch_method": b.patch_method or "none",
                "retries": b.retries,
                "confidence_badge": badge,
                "review_reasons": notes,
            }
        )

    unified_diff = get_unified_diff(repo_root)
    longest_backtick_run = max(
        (len(run) for run in re.findall(r"`+", unified_diff)),
        default=0,
    )
    diff_fence = "`" * max(3, longest_backtick_run + 1)

    template_str = template_path.read_text(encoding="utf-8")
    template = jinja2.Template(template_str, trim_blocks=True, lstrip_blocks=True)

    overall_status = "SUCCESS" if scorecard["regressions"] == 0 else "FAILED"

    report_markdown = template.render(
        target_sdk=state.target_sdk,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        status=overall_status,
        scorecard=scorecard,
        file_risk_rows=file_risk_rows,
        unified_diff=unified_diff,
        diff_fence=diff_fence,
    )

    # Save to report file
    report_output = repo_root / "audit_report.md"
    report_output.write_text(report_markdown, encoding="utf-8")

    cache_output = resolve_cache_dir(base_dir) / "audit_report.md"
    cache_output.parent.mkdir(parents=True, exist_ok=True)
    cache_output.write_text(report_markdown, encoding="utf-8")

    return report_markdown
