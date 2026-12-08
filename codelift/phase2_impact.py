"""Phase 2: Impact Analysis & Cycle-Safe Ordering."""

import ast
import json
import logging
from pathlib import Path
import re
from typing import Any, Optional
import networkx as nx

from codelift.state import (
    AgentState,
    CallSite,
    DeprecationSignal,
    FileBatch,
    FileContext,
    MigrationRule,
    save_checkpoint,
)

logger = logging.getLogger(__name__)


def ensure_pyright_config(repo_path: Path | str) -> Path:
    """Ensure a minimal pyrightconfig.json pointing to /opt/venv-new with basic mode."""
    repo = Path(repo_path)
    cfg_path = repo / "pyrightconfig.json"
    if not cfg_path.exists():
        repo.mkdir(parents=True, exist_ok=True)
        config: dict[str, Any] = {
            "pythonPath": "/opt/venv-new/bin/python",
            "typeCheckingMode": "basic",
            "exclude": ["**/__pycache__", ".pytest_cache", ".venv"],
        }
        if (repo / "src").is_dir():
            config["extraPaths"] = ["src"]
        cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def _normalize_repo_rel_path(file_path: str, repo_path: Path) -> str:
    """Normalize a Pyright diagnostic path from /workspace or local host path to repo-relative POSIX path."""
    normalized = file_path.replace("\\", "/")
    if normalized.startswith("/workspace/"):
        return normalized[len("/workspace/"):].lstrip("/")
    try:
        return Path(file_path).resolve().relative_to(repo_path.resolve()).as_posix()
    except Exception:
        return normalized.lstrip("/")


def run_pyright_oracle(
    repo_path: Path | str,
    exec_fn: Optional[Any] = None,
) -> tuple[bool, dict[str, list[dict[str, Any]]]]:
    """Execute pyright against target repository and parse generalDiagnostics."""
    if exec_fn is None:
        return True, {}

    repo = Path(repo_path)
    ensure_pyright_config(repo)
    cmd = [
        "/opt/venv-new/bin/pyright",
        "--pythonpath",
        "/opt/venv-new/bin/python",
        "--outputjson",
        "/workspace",
    ]
    exit_code, output = exec_fn(cmd)

    diagnostics_by_file: dict[str, list[dict[str, Any]]] = {}
    try:
        if not isinstance(output, str):
            logger.warning("Pyright output was not text (exit code %s).", exit_code)
            return False, {}
        # Pyright may print some banners; locate JSON object start
        json_start = output.find("{")
        if json_start == -1:
            logger.warning("Pyright output did not contain JSON (exit code %s).", exit_code)
            return False, {}
        data, _ = json.JSONDecoder().raw_decode(output, json_start)
        if not isinstance(data, dict):
            logger.warning("Pyright output did not contain a JSON object (exit code %s).", exit_code)
            return False, {}
        raw_general = data.get("generalDiagnostics")
        has_valid_diags = isinstance(raw_general, list) and len(raw_general) > 0
        if exit_code not in (0, 1) and not has_valid_diags:
            return False, {}
        general = raw_general if isinstance(raw_general, list) else []
        for diag in general:
            file_path = diag.get("file", "")
            rel_path = _normalize_repo_rel_path(file_path, repo)
            diagnostics_by_file.setdefault(rel_path, []).append(diag)
    except Exception as exc:
        logger.warning("Failed to parse Pyright output (exit code %s): %s", exit_code, exc)
        return False, {}

    return True, diagnostics_by_file


def _resolve_symbol(symbol_name: str, import_aliases: dict[str, str]) -> str:
    """Resolve leading symbol or module alias using recorded import aliases."""
    head, *rest = symbol_name.split(".")
    if head in import_aliases:
        return ".".join([import_aliases[head], *rest])
    return symbol_name


def _matches_rule(resolved_symbol: str, target_symbol: str) -> bool:
    """Return True if resolved_symbol matches target_symbol cleanly without substring false positives."""
    target = target_symbol.split("(")[0].strip()
    if not target:
        return False
    return (
        resolved_symbol == target
        or resolved_symbol.startswith(f"{target}.")
        or resolved_symbol.endswith(f".{target}")
    )


def _get_node_attribute_name(node: ast.AST) -> str:
    """Helper to reconstruct dotted name from ast.Attribute / ast.Name."""
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        value_name = _get_node_attribute_name(node.value)
        if value_name:
            return f"{value_name}.{node.attr}"
        return node.attr
    return ""


class ASTCallSiteVisitor(ast.NodeVisitor):
    """Walks AST to extract imports, module globals, and rule-matching call sites."""

    def __init__(self, source_code: str, file_path: str, rules: list[MigrationRule]):
        self.source_code = source_code
        self.lines = source_code.splitlines()
        self.file_path = file_path
        self.rules = rules
        self.imports: list[str] = []
        self.import_aliases: dict[str, str] = {}  # alias -> original
        self.module_globals: list[str] = []
        self.call_sites: list[CallSite] = []
        self.scope_stack: list[tuple[str, int, int]] = []  # (name, start_line, end_line)
        self.matched_sdk_scopes: set[tuple[str, int, int]] = set()
        self.pending_subscripts: list[tuple[tuple[str, int, int], CallSite]] = []

    def _current_scope_key(self) -> tuple[str, int, int]:
        if self.scope_stack:
            return self.scope_stack[-1]
        return ("<module>", 0, len(self.lines))

    def visit_Import(self, node: ast.Import) -> None:
        stmt = ast.get_source_segment(self.source_code, node) or f"import {node.names[0].name}"
        self.imports.append(stmt)
        for alias in node.names:
            if alias.asname:
                self.import_aliases[alias.asname] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        stmt = ast.get_source_segment(self.source_code, node) or f"from {node.module} import ..."
        self.imports.append(stmt)
        for alias in node.names:
            if alias.name == "*":
                continue
            full_name = f"{node.module}.{alias.name}" if node.module else alias.name
            if alias.asname:
                self.import_aliases[alias.asname] = full_name
            else:
                self.import_aliases[alias.name] = full_name
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        start = node.lineno
        end = getattr(node, "end_lineno", node.lineno)
        self.scope_stack.append((node.name, start, end))
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        start = node.lineno
        end = getattr(node, "end_lineno", node.lineno)
        self.scope_stack.append((node.name, start, end))
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        start = node.lineno
        end = getattr(node, "end_lineno", node.lineno)
        self.scope_stack.append((node.name, start, end))
        self.generic_visit(node)
        self.scope_stack.pop()

    def _check_symbol_match(self, symbol_name: str, node: ast.AST) -> None:
        """Check if symbol_name matches any MigrationRule target_symbol."""
        resolved_symbol = _resolve_symbol(symbol_name, self.import_aliases)
        matched_rule_ids = []
        for r in self.rules:
            if _matches_rule(resolved_symbol, r.target_symbol):
                matched_rule_ids.append(r.rule_id)

        if matched_rule_ids:
            self.matched_sdk_scopes.add(self._current_scope_key())
            if self.scope_stack:
                scope_name, start_line, end_line = self.scope_stack[-1]
            else:
                scope_name = "<module>"
                start_line = node.lineno
                end_line = getattr(node, "end_lineno", node.lineno)

            # Extract source snippet
            start_idx = max(0, start_line - 1)
            end_idx = min(len(self.lines), end_line)
            snippet = "\n".join(self.lines[start_idx:end_idx])

            self.call_sites.append(
                CallSite(
                    file_path=self.file_path,
                    symbol=symbol_name,
                    enclosing_scope=scope_name,
                    start_line=start_line,
                    end_line=end_line,
                    source_snippet=snippet,
                    matched_rule_ids=list(set(matched_rule_ids)),
                )
            )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
            matched_rule_ids = [
                rule.rule_id
                for rule in self.rules
                if rule.change_type == "return_type_change"
                and key in re.findall(r"""['"]([^'"]+)['"]""", rule.old_pattern)
            ]
            if matched_rule_ids:
                scope_key = self._current_scope_key()
                if self.scope_stack:
                    scope_name, start_line, end_line = self.scope_stack[-1]
                else:
                    scope_name = "<module>"
                    start_line = node.lineno
                    end_line = getattr(node, "end_lineno", node.lineno)
                self.pending_subscripts.append(
                    (
                        scope_key,
                        CallSite(
                            file_path=self.file_path,
                            symbol=ast.get_source_segment(self.source_code, node) or "",
                            enclosing_scope=scope_name,
                            start_line=start_line,
                            end_line=end_line,
                            source_snippet="\n".join(
                                self.lines[max(0, start_line - 1):min(len(self.lines), end_line)]
                            ),
                            matched_rule_ids=matched_rule_ids,
                        ),
                    )
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func_name = _get_node_attribute_name(node.func)
        if func_name:
            self._check_symbol_match(func_name, node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr_name = _get_node_attribute_name(node)
        if attr_name:
            self._check_symbol_match(attr_name, node)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type:
            exc_name = _get_node_attribute_name(node.type)
            if exc_name:
                self._check_symbol_match(exc_name, node)
        self.generic_visit(node)


def analyze_file(
    file_path: Path,
    rel_path: str,
    rules: list[MigrationRule],
    diagnostics: list[dict[str, Any]],
) -> FileContext:
    """Analyze single python file for AST structure, globals, and overlapping pyright diagnostics."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    tree = ast.parse(content, filename=str(file_path))
    visitor = ASTCallSiteVisitor(content, rel_path, rules)

    # Extract module globals at depth 0
    for stmt in tree.body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            seg = ast.get_source_segment(content, stmt)
            if seg:
                visitor.module_globals.append(seg.strip())

    visitor.visit(tree)
    visitor.call_sites.extend(
        site
        for scope_key, site in visitor.pending_subscripts
        if scope_key in visitor.matched_sdk_scopes
    )

    # Deduplicate call sites by (file_path, enclosing_scope, start_line, end_line)
    deduped: dict[tuple[str, str, int, int], CallSite] = {}
    for cs in visitor.call_sites:
        key = (cs.file_path, cs.enclosing_scope, cs.start_line, cs.end_line)
        if key not in deduped:
            deduped[key] = cs
        else:
            existing = deduped[key]
            symbols = list(dict.fromkeys(existing.symbol.split(", ") + [cs.symbol]))
            existing.symbol = ", ".join(symbols)
            existing.matched_rule_ids = sorted(
                set(existing.matched_rule_ids) | set(cs.matched_rule_ids)
            )

    deduped_sites = list(deduped.values())

    # Attach pyright diagnostics overlapping with deduplicated scopes
    for cs in deduped_sites:
        overlapping = []
        for diag in diagnostics:
            # Pyright lines are 0-indexed
            diag_line = diag.get("range", {}).get("start", {}).get("line", -1) + 1
            if cs.start_line <= diag_line <= cs.end_line:
                msg = diag.get("message", "")
                if msg and msg not in overlapping:
                    overlapping.append(msg)
        cs.pyright_errors = overlapping

    return FileContext(
        file_path=rel_path,
        imports=visitor.imports,
        module_globals=visitor.module_globals,
        call_sites=deduped_sites,
    )


def discover_python_files(repo_root: Path) -> list[str]:
    """Discover application Python files, preferring app/, then src/, then non-test root files."""
    app_dir = repo_root / "app"
    if app_dir.is_dir():
        return sorted([p.relative_to(repo_root).as_posix() for p in app_dir.glob("**/*.py")])

    src_dir = repo_root / "src"
    if src_dir.is_dir():
        return sorted([
            p.relative_to(repo_root).as_posix()
            for p in src_dir.glob("**/*.py")
            if "__pycache__" not in p.parts
        ])

    ignored_dirs = {
        ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".agent_cache",
        "node_modules", "tests", "test", "docs", "scripts", "build", "dist",
    }
    py_files: list[str] = []
    for p in repo_root.glob("**/*.py"):
        rel = p.relative_to(repo_root)
        if any(part in ignored_dirs for part in rel.parts):
            continue
        name = p.name
        if name.startswith("test_") or name.endswith("_test.py") or name in ("conftest.py", "setup.py", "noxfile.py"):
            continue
        py_files.append(rel.as_posix())
    return sorted(py_files)


def build_dependency_graph(repo_root: Path, file_paths: list[str]) -> nx.DiGraph:
    """Build directed graph where A -> B means module A imports module B."""
    G = nx.DiGraph()
    for fp in file_paths:
        G.add_node(fp)

    # Map python module dotted names to file paths
    module_to_file: dict[str, str] = {}
    for fp in file_paths:
        p = Path(fp)
        dotted = ".".join(p.with_suffix("").parts)
        if p.name == "__init__.py":
            dotted = ".".join(p.parent.parts)
        module_to_file[dotted] = fp
        if dotted.endswith(".__init__"):
            pkg = dotted[: -len(".__init__")]
            if pkg:
                module_to_file[pkg] = fp
        for prefix in ("app.", "src."):
            if dotted.startswith(prefix):
                stripped = dotted[len(prefix):]
                module_to_file[stripped] = fp
                if stripped.endswith(".__init__"):
                    pkg = stripped[: -len(".__init__")]
                    if pkg:
                        module_to_file[pkg] = fp

    for fp in file_paths:
        full_path = repo_root / fp
        if not full_path.exists():
            continue
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8"))
            pkg_parts = list(Path(fp).parent.parts)
            for node in ast.walk(tree):
                candidates: list[str] = []
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        candidates.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        base_parts = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                        if node.module:
                            candidates.append(".".join(base_parts + [node.module]))
                        else:
                            for alias in node.names:
                                candidates.append(".".join(base_parts + [alias.name]))
                    elif node.module:
                        candidates.append(node.module)
                        for alias in node.names:
                            candidates.append(f"{node.module}.{alias.name}")

                for imported_mod in candidates:
                    target_file = module_to_file.get(imported_mod)
                    if target_file and target_file != fp:
                        G.add_edge(fp, target_file)
        except Exception:
            logger.warning("Could not parse imports for dependency graph", exc_info=True)

    return G


def compute_cycle_safe_batches(repo_root: Path, file_paths: list[str]) -> list[FileBatch]:
    """Compute cycle-safe FileBatches using Tarjan's SCC condensation in reverse topo order."""
    G = build_dependency_graph(repo_root, file_paths)
    condensation = nx.condensation(G)

    # In G, A -> B means A imports B.
    # In condensation DAG, topological sort gives callers (sources) first, dependencies (sinks) last.
    # Therefore, reverse topological sort gives leaf dependencies first!
    topo_order = list(nx.topological_sort(condensation))
    reverse_topo = list(reversed(topo_order))

    batches: list[FileBatch] = []
    for batch_id, comp_node in enumerate(reverse_topo, start=1):
        members = list(condensation.nodes[comp_node]["members"])
        # Deterministic file order inside batch
        members.sort()
        batches.append(
            FileBatch(
                batch_id=batch_id,
                files=members,
                status="pending",
                confidence="NEEDS REVIEW",
            )
        )

    return batches


def _extract_enclosing_scope(content: str, lineno: int) -> tuple[str, int, int, str]:
    """Extract the innermost enclosing function/class scope (or module line) for lineno."""
    lines = content.splitlines()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        idx = max(0, min(len(lines) - 1, lineno - 1))
        snippet = lines[idx] if lines else ""
        return "<module>", lineno, lineno, snippet

    best_node: Optional[ast.AST] = None
    best_span: Optional[tuple[int, int]] = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", node.lineno)
            if start <= lineno <= end:
                span = end - start
                if best_span is None or span < (best_span[1] - best_span[0]):
                    best_node = node
                    best_span = (start, end)

    if best_node is not None and best_span is not None:
        scope_name = getattr(best_node, "name", "<module>")
        start_line, end_line = best_span
    else:
        scope_name = "<module>"
        start_line = lineno
        end_line = lineno

    start_idx = max(0, start_line - 1)
    end_idx = min(len(lines), end_line)
    snippet = "\n".join(lines[start_idx:end_idx])
    return scope_name, start_line, end_line, snippet


def merge_baseline_warnings(
    file_contexts: dict[str, FileContext],
    baseline_warnings: list[DeprecationSignal],
    repo_root: Path,
) -> None:
    """Merge runtime DeprecationWarning/FutureWarning signals into FileContext CallSites."""
    if not baseline_warnings:
        return

    file_content_cache: dict[str, str] = {}
    for warning in baseline_warnings:
        ctx = file_contexts.get(warning.file_path)
        if ctx is None:
            continue

        # Prefer tightest enclosing CallSite matching (file_path, lineno)
        matching_sites = [
            cs for cs in ctx.call_sites if cs.start_line <= warning.lineno <= cs.end_line
        ]
        if matching_sites:
            target_cs = min(matching_sites, key=lambda c: c.end_line - c.start_line)
            if warning.message not in target_cs.deprecation_warnings:
                target_cs.deprecation_warnings.append(warning.message)
            continue

        # Not caught by AST/pyright: extract enclosing scope and create a new CallSite
        if warning.file_path not in file_content_cache:
            full_path = repo_root / warning.file_path
            if not full_path.exists():
                continue
            file_content_cache[warning.file_path] = full_path.read_text(encoding="utf-8")

        content = file_content_cache[warning.file_path]
        scope_name, start_line, end_line, snippet = _extract_enclosing_scope(
            content, warning.lineno
        )

        # If a new runtime-warning CallSite for this scope was just created, reuse it
        existing_scope_site = next(
            (
                cs
                for cs in ctx.call_sites
                if cs.enclosing_scope == scope_name
                and cs.start_line == start_line
                and cs.end_line == end_line
            ),
            None,
        )
        if existing_scope_site is not None:
            if warning.message not in existing_scope_site.deprecation_warnings:
                existing_scope_site.deprecation_warnings.append(warning.message)
        else:
            ctx.call_sites.append(
                CallSite(
                    file_path=warning.file_path,
                    symbol="<runtime_warning>",
                    enclosing_scope=scope_name,
                    start_line=start_line,
                    end_line=end_line,
                    source_snippet=snippet,
                    matched_rule_ids=[],
                    pyright_errors=[],
                    deprecation_warnings=[warning.message],
                )
            )


def run_phase2(
    state: AgentState,
    exec_fn: Optional[Any] = None,
    base_dir: Path | str = ".",
) -> AgentState:
    """Execute Phase 2: Static Oracle (Pyright), AST Extraction, and SCC Ordering."""
    repo_root = (Path(base_dir) / state.repo_path).resolve()
    pyright_ok, diagnostics_by_file = run_pyright_oracle(repo_root, exec_fn=exec_fn)
    state.pyright_ok = pyright_ok

    py_files = discover_python_files(repo_root)

    file_contexts: dict[str, FileContext] = {}
    for rel_path in py_files:
        full_path = repo_root / rel_path
        diags = diagnostics_by_file.get(rel_path, [])
        ctx = analyze_file(full_path, rel_path, state.rules, diags)
        file_contexts[rel_path] = ctx

    merge_baseline_warnings(file_contexts, state.baseline_warnings, repo_root)

    state.file_contexts = file_contexts
    state.batches = compute_cycle_safe_batches(repo_root, py_files)
    if not pyright_ok:
        for batch in state.batches:
            if "Pyright oracle failed" not in batch.review_reasons:
                batch.review_reasons.append("Pyright oracle failed")

    save_checkpoint(state, 2, base_dir=base_dir)
    return state
