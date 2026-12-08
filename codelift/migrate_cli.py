"""Unified `migrate` CLI supporting both folder and single-file migration (`migrate <src> to <dest>`)."""

import argparse
import ast
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

# Ensure project root is in sys.path
_AGENT_ROOT = Path(__file__).resolve().parent.parent
if str(_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGENT_ROOT))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from codelift.llm import LLMRouter
from codelift.main import main as run_folder_pipeline
from codelift.phase1_rules import run_phase1
from codelift.phase2_impact import (
    analyze_file,
    ensure_pyright_config,
    merge_baseline_warnings,
    run_pyright_oracle,
)
from codelift.phase3_patcher import patch_file, run_pyright_fast_gate
from codelift.phase4_verify import run_phase4
from codelift.sandbox import DockerSandbox, capture_baseline, parse_baseline_warnings
from codelift.state import AgentState, FileBatch, get_repo_cache_dir, save_checkpoint

console = Console(highlight=False)


def parse_migrate_args(argv: list[str] | None = None) -> tuple[str, str | None, argparse.Namespace]:
    """Parse `<source> [to <dest>]` syntax plus optional migration flags."""
    parser = argparse.ArgumentParser(
        prog="migrate",
        description="Migrate a Python folder or single file to a new SDK version without modifying the source.",
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="Usage: migrate <source_file_or_folder> to <dest_file_or_folder>",
    )
    parser.add_argument(
        "--changelog",
        default="changelogs/openai_v1_migration.md",
        help="Path to SDK migration changelog markdown file.",
    )
    parser.add_argument(
        "--target-sdk",
        default="openai>=1.0.0",
        help="Target SDK version specification.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination file or folder if it already exists.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable deterministic LLM disk cache.",
    )

    args = parser.parse_args(argv)
    tokens = args.targets

    if len(tokens) == 1:
        source_raw, dest_raw = tokens[0], None
    elif len(tokens) == 2:
        if tokens[1].lower() == "to":
            parser.error("Missing destination after 'to'. Expected: migrate <source> to <dest>")
        source_raw, dest_raw = tokens[0], tokens[1]
    elif len(tokens) == 3 and tokens[1].lower() == "to":
        source_raw, dest_raw = tokens[0], tokens[2]
    else:
        parser.error("Expected syntax: migrate <source> to <dest>")

    return source_raw, dest_raw, args


def _resolve_non_clobber_dest(base_dest: Path, allow_overwrite: bool) -> Path:
    """Never overwrite an existing destination unless --overwrite; redirect to *_migrated_N instead."""
    if allow_overwrite or not base_dest.exists():
        return base_dest
    counter = 1
    while True:
        candidate = base_dest.with_name(f"{base_dest.stem}_migrated_{counter}{base_dest.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _resolve_changelog(changelog_arg: str) -> Path:
    cwd_candidate = (Path.cwd() / changelog_arg).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    agent_candidate = (_AGENT_ROOT / changelog_arg).resolve()
    if agent_candidate.exists():
        return agent_candidate
    return cwd_candidate


def _sanitize_python_source(code: str) -> str:
    """Clean minor leading-backslash paste typos if raw source fails ast.parse."""
    try:
        ast.parse(code)
        return code
    except SyntaxError:
        lines = code.splitlines(keepends=True)
        cleaned = [line[1:] if line.lstrip().startswith("\\") and line.startswith("\\") else line for line in lines]
        candidate = "".join(cleaned)
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            return code


def _top_level_names(stmt: ast.stmt) -> set[str]:
    """Return top-level symbol names defined by a module statement."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, ast.Assign):
        return {t.id for t in stmt.targets if isinstance(t, ast.Name)}
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return {stmt.target.id}
    return set()


def _extract_top_level_defs(source_code: str) -> dict[str, str]:
    """Extract top-level functions, async functions, classes, and simple variable assignments keyed by symbol name."""
    clean_source = _sanitize_python_source(source_code)
    try:
        tree = ast.parse(clean_source)
    except SyntaxError:
        return {}

    lines = clean_source.splitlines()
    defs: dict[str, str] = {}
    for stmt in tree.body:
        names = _top_level_names(stmt)
        if not names:
            continue
        decorators = getattr(stmt, "decorator_list", None)
        if decorators:
            first_line = min([stmt.lineno] + [d.lineno for d in decorators])
        else:
            first_line = stmt.lineno
        end_line = getattr(stmt, "end_lineno", stmt.lineno)
        segment = "\n".join(lines[first_line - 1 : end_line])
        for name in names:
            defs[name] = segment
    return defs


def merge_new_code_from_existing(migrated_src: str, existing_src: str) -> tuple[str, list[str]]:
    """Merge top-level imports and non-conflicting definitions from existing_src into migrated_src."""
    clean_existing = _sanitize_python_source(existing_src)
    try:
        mig_tree = ast.parse(migrated_src)
        ex_tree = ast.parse(clean_existing)
    except SyntaxError:
        return migrated_src, []

    migrated_defs = _extract_top_level_defs(migrated_src)
    existing_defs = _extract_top_level_defs(clean_existing)

    conflicts: list[str] = []
    for name, existing_code in existing_defs.items():
        if name in migrated_defs and migrated_defs[name].strip() != existing_code.strip():
            conflicts.append(name)

    existing_imports: set[str] = set()
    defined_names: set[str] = set(migrated_defs.keys())
    for stmt in mig_tree.body:
        defined_names.update(_top_level_names(stmt))
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            seg = ast.get_source_segment(migrated_src, stmt)
            if seg:
                existing_imports.add(seg.strip())

    ex_lines = clean_existing.splitlines()
    new_future_imports: list[str] = []
    new_imports: list[str] = []
    new_preamble_blocks: list[str] = []  # Classes / globals placed before functions
    new_func_blocks: list[str] = []      # Functions placed after existing definitions
    last_consumed_line = 0

    for stmt in ex_tree.body:
        decorators = getattr(stmt, "decorator_list", None)
        if decorators:
            first_line = min([stmt.lineno] + [d.lineno for d in decorators])
        else:
            first_line = stmt.lineno
        end_line = getattr(stmt, "end_lineno", stmt.lineno)

        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            seg = "\n".join(ex_lines[first_line - 1 : end_line]).strip()
            if seg and seg not in existing_imports:
                existing_imports.add(seg)
                new_future_imports.append(seg)
            last_consumed_line = max(last_consumed_line, end_line)
            continue

        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            seg = "\n".join(ex_lines[first_line - 1 : end_line]).strip()
            if seg and seg not in existing_imports:
                existing_imports.add(seg)
                new_imports.append(seg)
            last_consumed_line = max(last_consumed_line, end_line)
            continue

        stmt_names = _top_level_names(stmt)
        if stmt_names and not (stmt_names & defined_names):
            comment_start = first_line
            while comment_start - 1 > last_consumed_line:
                prev = ex_lines[comment_start - 2].strip()
                if prev.startswith("#"):
                    comment_start -= 1
                else:
                    break
            block_text = "\n".join(ex_lines[comment_start - 1 : end_line]).rstrip()
            if block_text:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    new_func_blocks.append(block_text)
                else:
                    new_preamble_blocks.append(block_text)
                defined_names.update(stmt_names)
        last_consumed_line = max(last_consumed_line, end_line)

    if not new_future_imports and not new_imports and not new_preamble_blocks and not new_func_blocks:
        return migrated_src, conflicts

    mig_lines = migrated_src.splitlines()

    # Locate module docstring, __future__ imports, top imports, and first function in migrated_src
    docstring_end = 0
    future_end = 0
    top_imports_end = 0
    first_func_start: int | None = None

    for idx, stmt in enumerate(mig_tree.body):
        s_end = getattr(stmt, "end_lineno", stmt.lineno)
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            docstring_end = s_end
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            future_end = s_end
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and first_func_start is None:
            top_imports_end = s_end
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and first_func_start is None:
            decs = getattr(stmt, "decorator_list", None)
            first_func_start = min([stmt.lineno] + [d.lineno for d in decs]) if decs else stmt.lineno

    import_insert_line = max(docstring_end, future_end, top_imports_end)
    preamble_insert_line = (first_func_start - 1) if first_func_start is not None else len(mig_lines)
    if preamble_insert_line < import_insert_line:
        preamble_insert_line = import_insert_line

    # Build result preserving docstring + __future__ order
    out_lines: list[str] = []
    if new_future_imports:
        if future_end > 0:
            out_lines.extend(mig_lines[:future_end])
            out_lines.extend(new_future_imports)
            rest_start = future_end
        elif docstring_end > 0:
            out_lines.extend(mig_lines[:docstring_end])
            out_lines.append("")
            out_lines.extend(new_future_imports)
            rest_start = docstring_end
        else:
            out_lines.extend(new_future_imports)
            rest_start = 0
    else:
        rest_start = 0

    if new_imports:
        out_lines.extend(mig_lines[rest_start:import_insert_line])
        out_lines.extend(new_imports)
        rest_start = import_insert_line

    if new_preamble_blocks:
        out_lines.extend(mig_lines[rest_start:preamble_insert_line])
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.append("\n\n".join(new_preamble_blocks))
        out_lines.append("")
        rest_start = preamble_insert_line

    out_lines.extend(mig_lines[rest_start:])
    if new_func_blocks:
        while out_lines and not out_lines[-1].strip():
            out_lines.pop()
        out_lines.append("")
        out_lines.append("\n\n".join(new_func_blocks))

    candidate = "\n".join(out_lines).rstrip() + "\n"
    try:
        ast.parse(candidate)
        return candidate, conflicts
    except SyntaxError:
        return migrated_src, conflicts


def _merge_existing_dir_additions(existing_dir: Path, migrated_dir: Path) -> None:
    """Preserve extra files and new top-level definitions from existing_dir in migrated_dir."""
    ignored = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".agent_cache"}
    for src_item in existing_dir.rglob("*"):
        if not src_item.is_file():
            continue
        rel = src_item.relative_to(existing_dir)
        if any(part in ignored for part in rel.parts):
            continue
        dest_item = migrated_dir / rel
        if not dest_item.exists():
            dest_item.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_item, dest_item)
        elif src_item.suffix == ".py":
            existing_content = src_item.read_text(encoding="utf-8")
            merged, conflicts = merge_new_code_from_existing(
                dest_item.read_text(encoding="utf-8"),
                existing_content,
            )
            dest_item.write_text(merged, encoding="utf-8")
            if conflicts:
                conflict_file = dest_item.with_name(f"{dest_item.stem}.conflict.py")
                conflict_file.write_text(existing_content, encoding="utf-8")
                console.print(
                    f"[bold yellow]⚠ Merge conflict in {rel} for symbol(s): {', '.join(conflicts)}. "
                    f"Existing version saved to {conflict_file}[/bold yellow]"
                )


def migrate_single_file(
    src_file: Path,
    dest_file: Path,
    changelog_path: Path,
    target_sdk: str,
    overwrite: bool,
    no_cache: bool,
    existing_dest: Path | None = None,
) -> None:
    """Migrate a single Python file without modifying the original source file."""
    start_time = time.time()

    if src_file.suffix != ".py":
        console.print(f"[bold red]Error:[/bold red] Single-file migration currently supports `.py` files, got: {src_file.name}")
        raise SystemExit(1)

    if dest_file.exists() and dest_file.is_dir():
        dest_file = dest_file / src_file.name

    if dest_file.resolve() == src_file.resolve():
        console.print("[bold red]Error:[/bold red] Destination file must differ from source file so the original stays unchanged.")
        raise SystemExit(1)

    if dest_file.exists() and not overwrite:
        console.print(
            f"[bold red]Error:[/bold red] Destination file already exists: {dest_file}. Pass `--overwrite` to replace it."
        )
        raise SystemExit(1)

    cache_base_dir = get_repo_cache_dir(_AGENT_ROOT, src_file.resolve())
    router = LLMRouter(
        use_cache=not no_cache,
        cache_path=cache_base_dir / "llm_cache.json",
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_root = Path(tmp_dir)
        staged_file = stage_root / src_file.name
        shutil.copy2(src_file, staged_file)

        is_git_repo = (src_file.parent / ".git").exists()
        if is_git_repo:
            for sibling in src_file.parent.glob("*.py"):
                if sibling.name == src_file.name or sibling.name.endswith("_migrated.py"):
                    continue
                shutil.copy2(sibling, stage_root / sibling.name)

        sandbox: DockerSandbox | None = None
        try:
            sandbox = DockerSandbox(repo_path=stage_root, auto_start=True)
        except Exception:
            sandbox = DockerSandbox(repo_path=stage_root, auto_start=False)

        try:
            exec_fn = sandbox.exec if sandbox is not None else None
            state = AgentState(repo_path=str(stage_root), target_sdk=target_sdk)

            with console.status(f"[cyan]Phase 0: Capturing baseline & deprecation warnings for {src_file.name}...[/cyan]", spinner="dots"):
                if exec_fn is not None:
                    if is_git_repo:
                        state = capture_baseline(state, exec_fn, stage_root)
                    else:
                        (stage_root / ".agent_cache").mkdir(parents=True, exist_ok=True)
                        baseline_rel = ".agent_cache/baseline.json"
                        exec_fn([
                            "/opt/venv-old/bin/pytest",
                            "-W",
                            "default::DeprecationWarning",
                            "-W",
                            "default::FutureWarning",
                            "--json-report",
                            f"--json-report-file={baseline_rel}",
                            "--json-report-omit=keywords,log",
                            "--tb=no",
                            "-q",
                            src_file.name,
                        ])
                        state.baseline_warnings = parse_baseline_warnings(
                            stage_root / baseline_rel, stage_root
                        )

                # Also check if a pre-captured baseline.json already exists in the source directory
                parent_baseline = src_file.parent / ".agent_cache" / "baseline.json"
                if not state.baseline_warnings and parent_baseline.exists():
                    state.baseline_warnings = [
                        w
                        for w in parse_baseline_warnings(parent_baseline, src_file.parent)
                        if w.file_path == src_file.name
                    ]

            with console.status("[cyan]Phase 1: Extracting & grounding migration rules...[/cyan]", spinner="dots"):
                state = run_phase1(
                    state=state,
                    changelog_path=changelog_path,
                    exec_fn=exec_fn,
                    router=router,
                    base_dir=cache_base_dir,
                )

            with console.status(f"[cyan]Phase 2: Analyzing {src_file.name}...[/cyan]", spinner="dots"):
                pyright_ok, diags_map = run_pyright_oracle(stage_root, exec_fn=exec_fn)
                state.pyright_ok = pyright_ok
                diags = diags_map.get(src_file.name, [])
                ctx = analyze_file(staged_file, src_file.name, state.rules, diags)
                state.file_contexts = {src_file.name: ctx}
                merge_baseline_warnings(state.file_contexts, state.baseline_warnings, stage_root)
                save_checkpoint(state, 2, base_dir=cache_base_dir)

            with console.status(f"[cyan]Phase 3: Migrating {src_file.name}...[/cyan]", spinner="dots"):
                sdk_roots = {r.target_symbol.split(".")[0].split("(")[0].strip() for r in state.rules if r.target_symbol}
                has_sdk_ref = bool(ctx.call_sites) or any(
                    root in item for root in sdk_roots for item in (ctx.imports + ctx.module_globals)
                )
                if has_sdk_ref:
                    method, migrated_code = patch_file(
                        src_file.name,
                        stage_root,
                        ctx,
                        state,
                        router,
                        base_dir=cache_base_dir,
                        git_repo_root=src_file.parent,
                    )
                else:
                    method = "unchanged"
                    migrated_code = staged_file.read_text(encoding="utf-8")

                merge_conflicts: list[str] = []
                existing_dest_content: str | None = None
                if existing_dest is not None and existing_dest.is_file():
                    existing_dest_content = existing_dest.read_text(encoding="utf-8")
                    migrated_code, merge_conflicts = merge_new_code_from_existing(
                        migrated_code,
                        existing_dest_content,
                    )
                    staged_file.write_text(migrated_code, encoding="utf-8")

                ast.parse(migrated_code)

                single_batch = FileBatch(
                    batch_id=1,
                    files=[src_file.name],
                    status="patched",
                    patch_method=method if method in ("codemod", "llm", "hybrid") else "llm",
                )
                if merge_conflicts:
                    single_batch.confidence = "NEEDS REVIEW"
                    single_batch.review_reasons.append(
                        f"Merge conflicts with existing destination for symbol(s): {', '.join(merge_conflicts)}"
                    )
                state.batches = [single_batch]

                pyright_status = "skipped"
                if exec_fn is not None:
                    ensure_pyright_config(stage_root)
                    type_clean, rem_errs = run_pyright_fast_gate(
                        single_batch, stage_root, state, exec_fn, router
                    )
                    migrated_code = staged_file.read_text(encoding="utf-8")
                    ast.parse(migrated_code)
                    if not type_clean and rem_errs < 0:
                        pyright_status = "oracle failed ✗"
                        single_batch.confidence = "NEEDS REVIEW"
                        if "Pyright oracle failed" not in single_batch.review_reasons:
                            single_batch.review_reasons.append("Pyright oracle failed")
                    else:
                        pyright_status = "clean ✓" if type_clean else f"{rem_errs} warning/error(s)"

                save_checkpoint(state, 3, base_dir=cache_base_dir)

                has_tests = "def test_" in migrated_code or any(
                    p.name.startswith("test_") or p.name.endswith("_test.py")
                    for p in stage_root.glob("*.py")
                )
                if has_tests and exec_fn is not None and has_sdk_ref:
                    explicit_targets = [src_file.name] if "def test_" in migrated_code else None
                    state = run_phase4(
                        state=state,
                        exec_fn=exec_fn,
                        router=router,
                        base_dir=cache_base_dir,
                        test_targets=explicit_targets,
                    )
                    migrated_code = staged_file.read_text(encoding="utf-8")
                    ast.parse(migrated_code)
                    if exec_fn is not None:
                        type_clean_p4, rem_after_p4 = run_pyright_fast_gate(
                            single_batch, stage_root, state, exec_fn, router
                        )
                        migrated_code = staged_file.read_text(encoding="utf-8")
                        ast.parse(migrated_code)
                        if not type_clean_p4 and rem_after_p4 < 0:
                            pyright_status = "oracle failed ✗"
                            single_batch.confidence = "NEEDS REVIEW"
                            if "Pyright oracle failed" not in single_batch.review_reasons:
                                single_batch.review_reasons.append("Pyright oracle failed")
                        else:
                            pyright_status = "clean ✓" if type_clean_p4 else f"{rem_after_p4} warning/error(s)"
                else:
                    single_batch.status = "patched"
                    single_batch.confidence = "NEEDS REVIEW"
                    if not has_tests:
                        skip_reason = "Verification NOT RUN: no tests discovered"
                    elif exec_fn is None:
                        skip_reason = "Verification NOT RUN: no tests discovered (sandbox unavailable)"
                    else:
                        skip_reason = "Verification NOT RUN: no target SDK references discovered"
                    if skip_reason not in single_batch.review_reasons:
                        single_batch.review_reasons.append(skip_reason)
                    save_checkpoint(state, 3, base_dir=cache_base_dir)

            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_text(migrated_code, encoding="utf-8")
            conflict_file: Path | None = None
            if merge_conflicts and existing_dest_content is not None:
                conflict_file = dest_file.with_name(f"{dest_file.stem}.conflict.py")
                conflict_file.write_text(existing_dest_content, encoding="utf-8")
        finally:
            if sandbox is not None:
                sandbox.stop()

    final_batch = state.batches[0] if state.batches else single_batch
    if final_batch.confidence == "HIGH CONFIDENCE":
        verification_status = f"[bold green]{final_batch.confidence}[/bold green]"
    else:
        reasons_text = "; ".join(final_batch.review_reasons) if final_batch.review_reasons else "Manual review recommended"
        verification_status = f"[bold yellow]{final_batch.confidence}[/bold yellow] ({reasons_text})"

    warnings_count = sum(len(cs.deprecation_warnings) for cs in state.file_contexts.get(src_file.name, ctx).call_sites)
    elapsed = time.time() - start_time
    table = Table(title="Single-File Migration Summary", border_style="green", header_style="bold green")
    table.add_column("Property", style="bold white", width=26)
    table.add_column("Value", style="cyan")
    table.add_row("Target Type", "Single Python File")
    table.add_row("Original File (Untouched)", str(src_file))
    table.add_row("Migrated Output File", str(dest_file))
    table.add_row("Patch Engine", method)
    table.add_row("Runtime Warnings Mined", str(warnings_count))
    table.add_row("Learned Fixes Recorded", str(len(state.learned_fixes)))
    table.add_row("Syntax Gate (ast.parse)", "Passed ✓")
    table.add_row("Typecheck Gate (pyright)", pyright_status)
    table.add_row("Verification Status", verification_status)
    if conflict_file is not None:
        table.add_row("Merge Conflict Backup", str(conflict_file))
    table.add_row("Tokens / Cost", f"{state.total_tokens_in + state.total_tokens_out:,} (${state.total_cost_usd:.4f})")
    table.add_row("Elapsed Time", f"{elapsed:.2f}s")
    console.print(table)
    console.print(f"[bold green]✔ Migrated file created at:[/bold green] [cyan]{dest_file}[/cyan]")


def entrypoint(argv: list[str] | None = None) -> None:
    """Entrypoint for `migrate <source> to <dest>`."""
    source_raw, dest_raw, args = parse_migrate_args(argv)
    src_path = (Path.cwd() / source_raw).resolve()
    changelog_path = _resolve_changelog(args.changelog)

    if not src_path.exists():
        console.print(f"[bold red]Error:[/bold red] Source path does not exist: [cyan]{src_path}[/cyan]")
        raise SystemExit(1)

    if src_path.is_dir():
        raw_dest = (
            (Path.cwd() / dest_raw).resolve()
            if dest_raw is not None
            else (src_path.parent / f"migrated_{src_path.name}")
        )
        dest_path = _resolve_non_clobber_dest(raw_dest, args.overwrite)
        redirected = dest_path != raw_dest
        extra_note = (
            f"\n[bold white]Existing Target (Untouched):[/bold white] [yellow]{raw_dest}[/yellow]"
            if redirected
            else ""
        )
        console.print(
            Panel(
                f"[bold white]Target Type:[/bold white] [bold green]Folder / Directory[/bold green]\n"
                f"[bold white]Source (Untouched):[/bold white] [cyan]{src_path}[/cyan]"
                f"{extra_note}\n"
                f"[bold white]Migrated Output:[/bold white]    [cyan]{dest_path}[/cyan]",
                title="[bold cyan]Target Check: Directory Migration[/bold cyan]",
                border_style="cyan",
            )
        )
        run_folder_pipeline(
            repo_path=src_path,
            output_path=dest_path,
            in_place=False,
            overwrite=args.overwrite,
            changelog=changelog_path,
            target_sdk=args.target_sdk,
            from_phase=None,
            no_cache=args.no_cache,
        )
        if redirected and raw_dest.is_dir():
            _merge_existing_dir_additions(raw_dest, dest_path)
    elif src_path.is_file():
        raw_dest = (
            (Path.cwd() / dest_raw).resolve()
            if dest_raw is not None
            else (src_path.parent / f"{src_path.stem}_v2{src_path.suffix}")
        )
        if raw_dest.exists() and raw_dest.is_dir():
            raw_dest = raw_dest / src_path.name
        dest_path = _resolve_non_clobber_dest(raw_dest, args.overwrite)
        redirected = dest_path != raw_dest
        extra_note = (
            f"\n[bold white]Existing Target (Untouched):[/bold white] [yellow]{raw_dest}[/yellow]"
            if redirected
            else ""
        )
        console.print(
            Panel(
                f"[bold white]Target Type:[/bold white] [bold green]Single File[/bold green]\n"
                f"[bold white]Source (Untouched):[/bold white] [cyan]{src_path}[/cyan]"
                f"{extra_note}\n"
                f"[bold white]Migrated Output:[/bold white]    [cyan]{dest_path}[/cyan]",
                title="[bold cyan]Target Check: Single-File Migration[/bold cyan]",
                border_style="cyan",
            )
        )
        migrate_single_file(
            src_file=src_path,
            dest_file=dest_path,
            changelog_path=changelog_path,
            target_sdk=args.target_sdk,
            overwrite=args.overwrite,
            no_cache=args.no_cache,
            existing_dest=raw_dest if (redirected and raw_dest.is_file()) else None,
        )
    else:
        console.print(f"[bold red]Error:[/bold red] Unsupported target type (not a file or directory): {src_path}")
        raise SystemExit(1)


if __name__ == "__main__":
    entrypoint()
