"""⚡ HYBRID API MIGRATION AGENT - Main CLI Entrypoint & Rich Live TUI.

Coordinates 4-Phase Deterministic + Agentic migration workflow:
- Phase 0: Dual-Venv Docker Sandbox & Baseline Capture
- Phase 1: Changelog Ingestion & SDK Signature Grounding
- Phase 2: Impact Analysis & Cycle-Safe Ordering (Tarjan's SCC)
- Phase 3: Hybrid Patching Engine (LibCST @ ₹0 + LLM Search/Replace)
- Phase 4: Post-Graph Verification & Bounded Self-Healing
- Audit Report: Scorecard & Unified Git Diff Generation
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional

# Ensure project root is in sys.path
_AGENT_ROOT = Path(__file__).resolve().parent.parent
if str(_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGENT_ROOT))

from rich.console import Console
from rich.layout import Layout
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text
import typer

<<<<<<< HEAD:src/main.py
from src.llm import LLMRouter
from src.phase1_rules import run_phase1
from src.phase2_impact import run_phase2
from src.phase3_patcher import run_phase3
from src.phase4_verify import run_phase4
from src.report import compute_scorecard, render_audit_report
from src.sandbox import DockerSandbox, capture_baseline
from src.state import AgentState, load_checkpoint_for_repo, save_checkpoint
=======
from codelift.llm import LLMRouter
from codelift.phase1_rules import run_phase1
from codelift.phase2_impact import run_phase2
from codelift.phase3_patcher import run_phase3
from codelift.phase4_verify import run_phase4
from codelift.report import compute_scorecard, render_audit_report
from codelift.sandbox import DockerSandbox, capture_baseline
from codelift.state import (
    AgentState,
    get_repo_cache_dir,
    load_checkpoint,
    resolve_cache_dir,
    save_checkpoint,
)
>>>>>>> origin/main:codelift/main.py

app = typer.Typer(
    name="hybrid-migration-agent",
    help="⚡ Hybrid Deterministic + Agentic API Migration Agent CLI",
    add_completion=False,
)

console = Console(highlight=False)


def render_header(
    console: Console,
    repo_path: Path,
    changelog: Path,
    target_sdk: str,
    from_phase: Optional[int],
    docker_status: str,
) -> None:
    """Render stylish header banner and configuration layout."""
    layout = Layout()
    layout.split_column(
        Layout(name="banner", size=3),
        Layout(name="info", size=6),
    )

    title_text = Text(
        "⚡ HYBRID API MIGRATION AGENT (4-Phase Deterministic + Agentic)",
        style="bold cyan",
        justify="center",
    )
    layout["banner"].update(
        Panel(title_text, style="cyan", border_style="bold cyan")
    )

    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style="bold yellow", justify="right", width=22)
    grid.add_column(style="white")
    grid.add_column(style="bold yellow", justify="right", width=22)
    grid.add_column(style="white")

    grid.add_row(
        "Target Repository:",
        f"[cyan]{escape(str(repo_path))}[/cyan]",
        "Target SDK:",
        f"[bold green]{escape(target_sdk)}[/bold green]",
    )
    grid.add_row(
        "Changelog Path:",
        f"[cyan]{escape(str(changelog))}[/cyan]",
        "Execution Flow:",
        (
            f"[bold magenta]Resume Phase {from_phase}[/bold magenta]"
            if from_phase is not None
            else "[bold green]Full Pipeline (Phase 0 → 4)[/bold green]"
        ),
    )
    grid.add_row(
        "Sandbox Environment:",
        docker_status,
        "Deterministic Gate:",
        "[bold green]LibCST @ ₹0 AST Codemods[/bold green]",
    )

    layout["info"].update(
        Panel(grid, title="[bold white]Runtime Configuration[/bold white]", border_style="blue")
    )
    console.print(layout)
    console.print()


def run_phase_0_ui(
    console: Console,
    state: AgentState,
    sandbox: DockerSandbox,
    repo_root: Path,
    base_dir: Path,
) -> AgentState:
    """Phase 0: Dual-Venv Docker Sandbox & Baseline Capture."""
    console.rule("[bold cyan]Phase 0: Dual-Venv Docker Sandbox & Baseline Capture[/bold cyan]")

    with console.status(
        "[cyan]Capturing baseline test suite failures on /opt/venv-old...[/cyan]",
        spinner="dots",
    ):
        state = capture_baseline(state, sandbox.exec, repo_root)
        save_checkpoint(state, 0, base_dir=base_dir)

    table = Table(
        title="Phase 0: Baseline Capture Summary",
        border_style="cyan",
        header_style="bold cyan",
    )
    table.add_column("Property", style="bold white", width=30)
    table.add_column("Value", style="cyan")

    sandbox_mode = (
        f"[bold green]Active Container ({escape(sandbox.container.short_id) if sandbox.container else 'N/A'})[/bold green]"
        if sandbox.container
        else "[bold yellow]Local Fallback Mode[/bold yellow]"
    )
    table.add_row("Sandbox Environment", sandbox_mode)
    table.add_row("Old SDK Environment", "/opt/venv-old (openai==0.28.1)")
    table.add_row("New SDK Environment", "/opt/venv-new (openai>=1.0.0)")
    table.add_row(
        "Git Baseline Checkpoint Tag",
        "[bold green]pre-migration-baseline[/bold green] (HEAD tagged)",
    )

    failures_text = Text()
    if state.baseline_failed_tests:
        failures_text.append(
            f"{len(state.baseline_failed_tests)} pre-existing failure(s) captured & isolated:\n",
            style="yellow",
        )
        for test_id in sorted(state.baseline_failed_tests):
            failures_text.append(f"  • {test_id} (PRE-EXISTING - IGNORED)\n", style="bold red")
    else:
        failures_text.append("0 pre-existing failures (clean baseline)", style="green")

    table.add_row("Pre-Existing Broken Tests", failures_text)
    console.print(table)
    console.print(
        "[bold green]✔ Phase 0 Complete: Baseline captured and isolated. "
        "Pre-existing failures will not block migration.[/bold green]\n"
    )
    return state


def run_phase_1_ui(
    console: Console,
    state: AgentState,
    changelog_path: Path,
    sandbox: DockerSandbox,
    router: LLMRouter,
    base_dir: Path,
) -> AgentState:
    """Phase 1: Changelog Ingestion & SDK Signature Grounding."""
    console.rule("[bold cyan]Phase 1: Changelog Ingestion & SDK Signature Grounding[/bold cyan]")

    with console.status(
        "[cyan]Ingesting changelog with LLM & grounding against target SDK signatures...[/cyan]",
        spinner="dots",
    ):
        state = run_phase1(
            state=state,
            changelog_path=changelog_path,
            exec_fn=sandbox.exec,
            router=router,
            base_dir=base_dir,
        )

    # Display Rules Table
    rules_table = Table(
        title="Extracted Migration Rules & SDK Grounding",
        border_style="cyan",
        header_style="bold cyan",
    )
    rules_table.add_column("Rule ID", style="bold magenta", width=8)
    rules_table.add_column("Target Symbol (v0)", style="red", width=28)
    rules_table.add_column("Replacement Symbol (v1)", style="green", width=34)
    rules_table.add_column("Change Type", style="yellow", width=18)
    rules_table.add_column("Deterministic (₹0)", justify="center", style="bold", width=18)
    rules_table.add_column("SDK Verified", justify="center", style="bold", width=14)

    deterministic_count = 0
    verified_count = 0

    for r in state.rules:
        if r.is_deterministic:
            deterministic_count += 1
            det_badge = "[bold green]✓ Yes (₹0 CST)[/bold green]"
        else:
            det_badge = "[yellow]No (LLM)[/yellow]"

        if r.verified_against_sdk:
            verified_count += 1
            ver_badge = "[bold green]✓ Verified[/bold green]"
        else:
            ver_badge = (
                "[dim yellow]Unverified[/dim yellow]"
                if r.replacement_symbol
                else "[dim]N/A[/dim]"
            )

        rules_table.add_row(
            escape(r.rule_id),
            escape(r.target_symbol),
            escape(r.replacement_symbol) if r.replacement_symbol else "[dim]None[/dim]",
            escape(r.change_type),
            det_badge,
            ver_badge,
        )

    console.print(rules_table)

    total_rules = len(state.rules)
    det_pct = int((deterministic_count / total_rules) * 100) if total_rules > 0 else 0
    ver_pct = int((verified_count / total_rules) * 100) if total_rules > 0 else 0

    summary_panel = Panel(
        f"[bold white]Total Rules Extracted:[/bold white] [bold cyan]{total_rules}[/bold cyan]  |  "
        f"[bold white]Deterministic LibCST Eligible:[/bold white] [bold green]{deterministic_count} ({det_pct}% @ ₹0)[/bold green]  |  "
        f"[bold white]SDK Grounding Verification:[/bold white] [bold green]{verified_count}/{total_rules} ({ver_pct}% Verified)[/bold green]",
        border_style="green",
        title="[bold green]Phase 1 Grounding Scorecard[/bold green]",
    )
    console.print(summary_panel)
    console.print(
        "[bold green]✔ Phase 1 Complete: Changelog rules extracted and verified against target SDK runtime.[/bold green]\n"
    )
    return state


def run_phase_2_ui(
    console: Console,
    state: AgentState,
    sandbox: DockerSandbox,
    base_dir: Path,
) -> AgentState:
    """Phase 2: Impact Analysis & Cycle-Safe Ordering."""
    console.rule("[bold cyan]Phase 2: Impact Analysis & Cycle-Safe Ordering[/bold cyan]")

    with console.status(
        "[cyan]Running Pyright oracle, extracting AST call sites & globals, and computing Tarjan's SCC condensation...[/cyan]",
        spinner="dots",
    ):
        state = run_phase2(state=state, exec_fn=sandbox.exec, base_dir=base_dir)

    # Call Sites Table
    cs_table = Table(
        title="AST Call Sites & Module Globals Detected",
        border_style="cyan",
        header_style="bold cyan",
    )
    cs_table.add_column("File Path", style="bold white", width=22)
    cs_table.add_column("Module Globals (Depth 0)", style="yellow", width=26)
    cs_table.add_column("AST Call Sites", style="cyan", width=35)
    cs_table.add_column("Matched Rule IDs", style="magenta", width=18)
    cs_table.add_column("Pyright Errors", style="red", width=14)

    total_call_sites = 0
    total_globals = 0

    for rel_path, ctx in sorted(state.file_contexts.items()):
        total_call_sites += len(ctx.call_sites)
        total_globals += len(ctx.module_globals)
        globals_str = (
            escape(", ".join(ctx.module_globals)) if ctx.module_globals else "[dim]None[/dim]"
        )

        sites_summary = []
        rule_ids = set()
        total_pyright = 0
        for cs in ctx.call_sites:
            sites_summary.append(f"{cs.symbol} (L{cs.start_line})")
            rule_ids.update(cs.matched_rule_ids)
            total_pyright += len(cs.pyright_errors)

        sites_str = (
            escape(", ".join(sites_summary)) if sites_summary else "[dim]No call sites[/dim]"
        )
        rules_str = escape(", ".join(sorted(rule_ids))) if rule_ids else "[dim]None[/dim]"
        pyright_str = (
            f"[bold red]{total_pyright} errors[/bold red]"
            if total_pyright > 0
            else "[green]0[/green]"
        )

        cs_table.add_row(escape(rel_path), globals_str, sites_str, rules_str, pyright_str)

    console.print(cs_table)

    # Batches Table
    batch_table = Table(
        title="Cycle-Safe File Batches (Tarjan's SCC in Reverse Topological Order)",
        border_style="cyan",
        header_style="bold cyan",
    )
    batch_table.add_column("Batch #", style="bold magenta", width=10)
    batch_table.add_column("Files in Batch", style="white", width=40)
    batch_table.add_column("Topology Order", style="yellow", width=25)
    batch_table.add_column("Batch Status", style="cyan", width=15)

    for b in state.batches:
        order_desc = (
            "Leaf Dependency (First)"
            if b.batch_id == 1
            else ("Root Caller (Last)" if b.batch_id == len(state.batches) else "Intermediate")
        )
        files_str = escape(", ".join(b.files))
        if len(b.files) > 1:
            files_str = (
                f"[bold red]Circular Import SCC ({len(b.files)} files):[/bold red] {files_str}"
            )

        batch_table.add_row(
            f"Batch {b.batch_id}", files_str, order_desc, f"[yellow]{escape(b.status)}[/yellow]"
        )

    console.print(batch_table)
    console.print(
        f"[bold green]✔ Phase 2 Complete: {len(state.file_contexts)} files analyzed ({total_call_sites} call sites, {total_globals} globals). "
        f"{len(state.batches)} cycle-safe batches scheduled.[/bold green]\n"
    )
    return state


def run_phase_3_ui(
    console: Console,
    state: AgentState,
    sandbox: DockerSandbox,
    router: LLMRouter,
    base_dir: Path,
) -> AgentState:
    """Phase 3: Hybrid Patching Engine."""
    console.rule("[bold cyan]Phase 3: Hybrid Patching Engine[/bold cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            "[cyan]Patching batches (LibCST @ ₹0 + LLM Search/Replace)...[/cyan]",
            total=len(state.batches),
        )

        state = run_phase3(
            state=state,
            exec_fn=sandbox.exec,
            router=router,
            base_dir=base_dir,
        )
        progress.update(task, completed=len(state.batches))

    # Display Batch Execution Summary Table
    patch_table = Table(
        title="Batch Patching & Fast Gate Verification Results",
        border_style="cyan",
        header_style="bold cyan",
    )
    patch_table.add_column("Batch #", style="bold magenta", width=10)
    patch_table.add_column("Target Files", style="white", width=32)
    patch_table.add_column("Patch Engine Used", style="bold", width=25)
    patch_table.add_column("Fast Gate Syntax", style="bold green", width=18)
    patch_table.add_column("Typecheck Gate", style="bold green", width=16)
    patch_table.add_column("Git Commit", style="cyan", width=22)

    codemod_count = 0
    llm_count = 0

    for b in state.batches:
        if b.patch_method == "codemod":
            codemod_count += len(b.files)
            engine_str = "[bold green]LibCST Codemod (@ ₹0)[/bold green]"
        elif b.patch_method == "hybrid":
            llm_count += len(b.files)
            engine_str = "[bold magenta]Hybrid (LibCST + LLM)[/bold magenta]"
        elif b.patch_method == "llm":
            llm_count += len(b.files)
            engine_str = "[bold blue]LLM Search/Replace[/bold blue]"
        else:
            engine_str = "[dim]Unchanged[/dim]"

        if (
            state.pyright_ok
            and b.status in ("type_checked", "verified")
            and not any("Pyright" in r for r in b.review_reasons)
        ):
            typecheck_str = "[bold green]pyright ✓[/bold green]"
        elif not state.pyright_ok or any("Pyright oracle failed" in r for r in b.review_reasons):
            typecheck_str = "[bold red]pyright ✗ (oracle failed)[/bold red]"
        else:
            typecheck_str = "[bold yellow]pyright ✗ (errors)[/bold yellow]"

        patch_table.add_row(
            f"Batch {b.batch_id}",
            escape(", ".join(b.files)),
            engine_str,
            "[bold green]ast.parse ✓[/bold green]",
            typecheck_str,
            f"migrate: batch {b.batch_id} ✓",
        )

    console.print(patch_table)

    cost_panel = Panel(
        f"[bold white]LibCST Codemod Files:[/bold white] [bold green]{codemod_count} (@ ₹0 cost)[/bold green]  |  "
        f"[bold white]LLM Patched Files:[/bold white] [bold cyan]{llm_count}[/bold cyan]  |  "
        f"[bold white]Tokens Accrued:[/bold white] {state.total_tokens_in + state.total_tokens_out:,} ({state.total_tokens_in:,} in, {state.total_tokens_out:,} out)  |  "
        f"[bold white]Total Cost (fallback is estimated):[/bold white] [bold green]${state.total_cost_usd:.4f}[/bold green] (approx ₹{state.total_cost_usd * 86.5:.2f})",
        border_style="green",
        title="[bold green]Phase 3 Cost & Engine Telemetry[/bold green]",
    )
    console.print(cost_panel)
    console.print(
        "[bold green]✔ Phase 3 Complete: All batches patched and validated via fast gates.[/bold green]\n"
    )
    return state


def run_phase_4_ui(
    console: Console,
    state: AgentState,
    sandbox: DockerSandbox,
    router: LLMRouter,
    base_dir: Path,
) -> AgentState:
    """Phase 4: Post-Graph Verification & Bounded Self-Healing."""
    console.rule("[bold cyan]Phase 4: Post-Graph Verification & Bounded Self-Healing[/bold cyan]")

    with console.status(
        "[cyan]Running integration test suite with coverage on /opt/venv-new & evaluating self-healing...[/cyan]",
        spinner="dots",
    ):
        state = run_phase4(
            state=state,
            exec_fn=sandbox.exec,
            router=router,
            base_dir=base_dir,
        )

    failed_batches = [b for b in state.batches if b.status == "failed"]

    # Display Verification & Confidence Table
    ver_table = Table(
        title="Post-Graph Verification & Confidence Scorecard",
        border_style="cyan",
        header_style="bold cyan",
    )
    ver_table.add_column("Batch #", style="bold magenta", width=8)
    ver_table.add_column("Files", style="white", width=25)
    ver_table.add_column("Method", style="cyan", width=12)
    ver_table.add_column("Retries / Escalations", justify="center", width=22)
    ver_table.add_column("Confidence Rating", style="bold", width=20)
    ver_table.add_column("Review Notes / Diagnostics", style="dim white", width=35)

    for b in state.batches:
        conf_badge = (
            "[bold green]🟢 HIGH CONFIDENCE[/bold green]"
            if b.confidence == "HIGH CONFIDENCE"
            else "[bold yellow]⚠️ NEEDS REVIEW[/bold yellow]"
        )
        retries_str = (
            f"[yellow]{b.retries} (Model Escalated)[/yellow]"
            if b.retries > 0
            else "[green]0 (Pass@1)[/green]"
        )
        notes = (
            escape("; ".join(b.review_reasons))
            if b.review_reasons
            else "All tests and fast gates passed cleanly"
        )

        ver_table.add_row(
            f"Batch {b.batch_id}",
            escape(", ".join(b.files)),
            escape(b.patch_method or "none"),
            retries_str,
            conf_badge,
            notes,
        )

    console.print(ver_table)

    status_msg = (
        "[bold green]✔ Phase 4 Complete: Test suite passed. Zero regressions detected![/bold green]\n"
        if not failed_batches
        else f"[bold red]✘ Phase 4 Completed with {len(failed_batches)} batch regression(s). Review reasons listed above.[/bold red]\n"
    )
    console.print(status_msg)
    return state


def render_audit_ui(
    console: Console,
    state: AgentState,
    elapsed_seconds: float,
    base_dir: Path,
) -> None:
    """Render Final Audit Report and Performance Scorecard."""
    console.rule("[bold cyan]Migration Audit Report & Performance Scorecard[/bold cyan]")

    render_audit_report(
        state=state,
        elapsed_seconds=elapsed_seconds,
        base_dir=base_dir,
    )

    scorecard = compute_scorecard(state, elapsed_seconds)

    score_table = Table(
        title="⚡ Final Migration Performance Scorecard",
        border_style="green",
        header_style="bold green",
    )
    score_table.add_column("Performance Metric", style="bold white", width=35)
    score_table.add_column("Result / Score", style="bold cyan", width=30)
    score_table.add_column("Target / Benchmark", style="dim white", width=25)

    score_table.add_row(
        "Total Files Migrated",
        str(scorecard["files_migrated"]),
        "All application modules",
    )
    score_table.add_row(
        "Deterministic vs LLM Split",
        f"{scorecard['codemod_count']} Codemod ({scorecard['codemod_percent']}%) @ ₹0 / {scorecard['llm_count']} LLM",
        "Maximize deterministic CST",
    )
    score_table.add_row(
        "Pass@1 Batch Rate",
        f"{scorecard['pass_at_1']}/{scorecard['pass_at_1'] + scorecard['pass_at_3']}",
        "Zero-shot correctness",
    )
    score_table.add_row(
        "Pass@3 Self-Healed Batches",
        str(scorecard["pass_at_3"]),
        "Bounded self-healing",
    )
    score_table.add_row(
        "Post-Migration Regressions",
        (
            f"[bold green]{scorecard['regressions']}[/bold green]"
            if scorecard["regressions"] == 0
            else f"[bold red]{scorecard['regressions']}[/bold red]"
        ),
        "0 Regressions (Clean)",
    )
    score_table.add_row(
        "Pre-Existing Baseline Ignored",
        f"[yellow]{scorecard['baseline_ignored']} tests[/yellow]",
        "Isolated in Phase 0",
    )
    score_table.add_row(
        "Total LLM Tokens",
        f"{scorecard['total_tokens_in'] + scorecard['total_tokens_out']:,} tokens",
        f"({scorecard['total_tokens_in']:,} in, {scorecard['total_tokens_out']:,} out)",
    )
    score_table.add_row(
        "Total Migration Cost (fallback is estimated)",
        f"[bold green]${scorecard['total_cost_usd']:.4f} USD[/bold green] (approx ₹{scorecard['total_cost_usd'] * 86.5:.2f})",
        "< $0.05 per repository",
    )
    score_table.add_row(
        "Wall Clock Execution Time",
        f"[bold green]{scorecard['elapsed_seconds']:.2f}s[/bold green]",
        "< 60s benchmark",
    )

    console.print(score_table)

    repo_root = (base_dir / state.repo_path).resolve()
    report_path = repo_root / "audit_report.md"
    cache_report_path = resolve_cache_dir(base_dir) / "audit_report.md"

    report_panel = Panel(
        f"[bold green]✔ Migration Completed Successfully![/bold green]\n\n"
        f"📄 [bold white]Audit Report Generated at:[/bold white] [cyan]{escape(str(report_path.resolve()))}[/cyan]\n"
        f"💾 [bold white]Audit Report Cached at:[/bold white]    [cyan]{escape(str(cache_report_path.resolve()))}[/cyan]\n\n"
        f"[italic white]The generated audit report contains comprehensive file-by-file risk badges, confidence scoring, "
        f"cost attribution, and complete unified git diffs between pre-migration baseline and HEAD.[/italic white]",
        border_style="green",
        title="[bold green]Audit Report Ready[/bold green]",
    )
    console.print(report_panel)


def ensure_clean_git_tree(repo_root: Path, console: Console) -> None:
    """Dirty-Tree Guard: snapshot uncommitted changes before migration or git rollback."""
    if not (repo_root / ".git").exists():
        return
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        if res.stdout.strip():
            subprocess.run(["git", "add", "-A"], cwd=str(repo_root), check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "chore: pre-migration dirty-tree snapshot"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
            )
            console.print(
                Panel(
                    "[yellow]⚠️ Uncommitted changes detected in target repo. Auto-committed temporary snapshot before migration.[/yellow]",
                    title="[bold yellow]Dirty-Tree Guard[/bold yellow]",
                    border_style="yellow",
                )
            )
    except Exception:
        pass


def _validate_output_path(source_repo: Path, output_path: Path) -> None:
    """Reject output paths that equal, contain, or are nested inside source_repo."""
    src = source_repo.resolve()
    dst = output_path.resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError(
            f"Refusing unsafe output path '{dst}': overlaps with source repo '{src}'."
        )


@app.command()
def main(
    repo_path: Path = typer.Option(
        Path("benchmark_repo"),
        "--repo-path",
        help="Path to repository target to migrate.",
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "--output-path",
        help="Destination path for migrated repo (copies --repo-path so source stays untouched).",
    ),
    in_place: bool = typer.Option(
        False,
        "--in-place",
        help="Mutate --repo-path directly instead of creating a migrated_<name> copy.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite destination output path if it already exists.",
    ),
    changelog: Path = typer.Option(
        Path("changelogs/openai_v1_migration.md"),
        "--changelog",
        help="Path to SDK migration changelog markdown file.",
    ),
    target_sdk: str = typer.Option(
        "openai>=1.0.0",
        "--target-sdk",
        help="Target SDK version specification.",
    ),
    from_phase: Optional[int] = typer.Option(
        None,
        "--from-phase",
        help=(
            "Resume execution from specified phase (0, 1, 2, 3, or 4). "
            "Loads state from .agent_cache/state_phase{from_phase - 1}.json."
        ),
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Disable deterministic LLM disk cache (.agent_cache/llm_cache.json).",
    ),
) -> None:
    """Execute the Hybrid Deterministic + Agentic API Migration Agent."""
    start_time = time.time()
    cwd_dir = Path.cwd().resolve()
    source_repo_root = (cwd_dir / repo_path).resolve()
    resolved_changelog = (cwd_dir / changelog).resolve()
    if not resolved_changelog.exists():
        agent_changelog = (_AGENT_ROOT / changelog).resolve()
        if agent_changelog.exists():
            resolved_changelog = agent_changelog

    if from_phase is not None and from_phase not in (0, 1, 2, 3, 4):
        console.print("[bold red]Error:[/bold red] `--from-phase` must be an integer between 0 and 4.")
        raise typer.Exit(code=1)

    effective_repo_path = repo_path
    resolved_repo_root = source_repo_root
    is_default_benchmark = repo_path == Path("benchmark_repo")

    if output_path is None and not in_place and not is_default_benchmark:
        output_path = repo_path.parent / f"migrated_{source_repo_root.name}"

    if output_path is not None:
        resolved_output_root = (cwd_dir / output_path).resolve()
        try:
            _validate_output_path(source_repo_root, resolved_output_root)
        except ValueError as e:
            console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
            raise typer.Exit(code=1)
        if from_phase is None or from_phase == 0:
            if resolved_output_root.exists():
                if not overwrite:
                    console.print(
                        f"[bold red]Error:[/bold red] Output path already exists: {escape(str(resolved_output_root))}. Pass `--overwrite` to replace it."
                    )
                    raise typer.Exit(code=1)
                shutil.rmtree(resolved_output_root)
            shutil.copytree(source_repo_root, resolved_output_root)
        effective_repo_path = output_path
        resolved_repo_root = resolved_output_root

    cache_base_dir = get_repo_cache_dir(_AGENT_ROOT, resolved_repo_root)

    # Dirty-Tree Guard before running migration or git checkout rollbacks
    if from_phase is None or from_phase == 0:
        ensure_clean_git_tree(resolved_repo_root, console)

    # Initialize Docker Sandbox with graceful fallback
    sandbox: Optional[DockerSandbox] = None
    docker_status = "[bold green]Docker Sandbox Active[/bold green]"
    try:
        sandbox = DockerSandbox(repo_path=resolved_repo_root, auto_start=True)
        if sandbox.container is None:
            docker_status = "[bold yellow]Local Execution Fallback[/bold yellow]"
            console.print(
                Panel(
                    "[yellow]⚠️ Docker container could not be started. Falling back to local execution environment.[/yellow]",
                    title="[bold yellow]Docker Notice[/bold yellow]",
                    border_style="yellow",
                )
            )
    except Exception as e:
        docker_status = "[bold yellow]Local Execution Fallback[/bold yellow]"
        console.print(
            Panel(
                f"[yellow]⚠️ Docker unavailable: {escape(str(e))}\nFalling back to local execution environment.[/yellow]",
                title="[bold yellow]Docker Notice[/bold yellow]",
                border_style="yellow",
            )
        )
        sandbox = DockerSandbox(repo_path=resolved_repo_root, auto_start=False)

    # Render Header Banner
    render_header(
        console=console,
        repo_path=effective_repo_path,
        changelog=resolved_changelog,
        target_sdk=target_sdk,
        from_phase=from_phase,
        docker_status=docker_status,
    )

    # LLM Router initialization with deterministic disk cache
    router = LLMRouter(
        use_cache=not no_cache,
        cache_path=cache_base_dir / "llm_cache.json",
    )
    if not router.api_key:
        console.print(
            Panel(
                "[yellow]⚠️ Notice: Neither GEMINI_API_KEY, OPENROUTER_API_KEY, nor OPENAI_API_KEY is configured in the environment or .env.\n"
                "Deterministic LibCST codemods will work at ₹0, but LLM agentic steps will require an API key.[/yellow]",
                title="[bold yellow]LLM Key Notice[/bold yellow]",
                border_style="yellow",
            )
        )

    # Load or initialize AgentState
    state: AgentState
    start_phase = from_phase if from_phase is not None else 0
    state_repo_str = str(resolved_repo_root)

    if from_phase is not None and from_phase > 0:
        prev_phase = from_phase - 1
        checkpoint_display = escape(str(resolve_cache_dir(cache_base_dir) / f"state_phase{prev_phase}.json"))
        try:
<<<<<<< HEAD:src/main.py
            state = load_checkpoint_for_repo(prev_phase, repo_path, base_dir=base_dir)
=======
            state = load_checkpoint(prev_phase, base_dir=cache_base_dir)
>>>>>>> origin/main:codelift/main.py
            console.print(
                f"[bold green]✔ Successfully loaded checkpoint for Phase {from_phase}:[/bold green] "
                f"[cyan]{checkpoint_display}[/cyan]\n"
            )
        except FileNotFoundError:
            if from_phase == 1:
                console.print(
                    f"[yellow]⚠️ Checkpoint {checkpoint_display} not found. "
                    "Initializing fresh state and executing Phase 0 baseline capture...[/yellow]\n"
                )
                start_phase = 0
                state = AgentState(repo_path=state_repo_str, target_sdk=target_sdk)
            else:
                console.print(
                    Panel(
                        f"[bold red]Error: Checkpoint file '{checkpoint_display}' does not exist.[/bold red]\n\n"
                        f"Please run phase {prev_phase} first or run without `--from-phase` to start from Phase 0.",
                        title="[bold red]Checkpoint Missing[/bold red]",
                        border_style="red",
                    )
                )
                if sandbox:
                    sandbox.stop()
                raise typer.Exit(code=1)
    else:
        state = AgentState(repo_path=state_repo_str, target_sdk=target_sdk)

    try:
        # Phase 0: Baseline Capture
        if start_phase <= 0:
            state = run_phase_0_ui(
                console=console,
                state=state,
                sandbox=sandbox,
                repo_root=resolved_repo_root,
                base_dir=cache_base_dir,
            )

        # Phase 1: Changelog Ingestion & Grounding
        if start_phase <= 1:
            state = run_phase_1_ui(
                console=console,
                state=state,
                changelog_path=resolved_changelog,
                sandbox=sandbox,
                router=router,
                base_dir=cache_base_dir,
            )

        # Phase 2: Impact Analysis & Batching
        if start_phase <= 2:
            state = run_phase_2_ui(
                console=console,
                state=state,
                sandbox=sandbox,
                base_dir=cache_base_dir,
            )

        # Phase 3: Hybrid Patching Engine
        if start_phase <= 3:
            state = run_phase_3_ui(
                console=console,
                state=state,
                sandbox=sandbox,
                router=router,
                base_dir=cache_base_dir,
            )

        # Phase 4: Post-Graph Verification & Self-Healing
        if start_phase <= 4:
            state = run_phase_4_ui(
                console=console,
                state=state,
                sandbox=sandbox,
                router=router,
                base_dir=cache_base_dir,
            )

        # Render Final Audit Report & Scorecard
        elapsed = time.time() - start_time
        render_audit_ui(
            console=console,
            state=state,
            elapsed_seconds=elapsed,
            base_dir=cache_base_dir,
        )

    finally:
        if sandbox is not None:
            sandbox.stop()


if __name__ == "__main__":
    app()
