"""Phase 2: Impact Analysis & Cycle-Safe Ordering."""

import ast
import json
import logging
from pathlib import Path
import re
from typing import Any, Optional
import networkx as nx

from src.state import (
    AgentState,
    CallSite,
    FileBatch,
    FileContext,
    MigrationRule,
    save_checkpoint,
)

logger = logging.getLogger(__name__)


def run_pyright_oracle(
    repo_path: Path | str,
    exec_fn: Optional[Any] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Execute pyright against target repository and parse generalDiagnostics."""
    if exec_fn is None:
        return {}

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
        # Pyright may print some banners; locate JSON object start
        json_start = output.find("{")
        if json_start == -1:
            logger.warning("Pyright output did not contain JSON (exit code %s).", exit_code)
            return diagnostics_by_file
        data, _ = json.JSONDecoder().raw_decode(output[json_start:])
        general = data.get("generalDiagnostics", [])
        for diag in general:
            file_path = diag.get("file", "")
            # Normalize file path relative to repo or workspace
            rel_path = file_path.replace("/workspace/", "").lstrip("/")
            diagnostics_by_file.setdefault(rel_path, []).append(diag)
    except Exception as exc:
        logger.warning("Failed to parse Pyright output (exit code %s): %s", exit_code, exc)

    return diagnostics_by_file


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
            full_name = f"{node.module}.{alias.name}" if node.module else alias.name
            if alias.asname:
                self.import_aliases[alias.asname] = full_name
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
        matched_rule_ids = []
        symbol_parts = symbol_name.split(".")
        symbol_prefix = self.import_aliases.get(symbol_parts[0], symbol_parts[0])
        resolved_symbol = ".".join([symbol_prefix, *symbol_parts[1:]])
        for r in self.rules:
            target = r.target_symbol
            if resolved_symbol == target or resolved_symbol.startswith(f"{target}."):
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

    # Attach pyright diagnostics overlapping with call sites
    for cs in visitor.call_sites:
        overlapping = []
        for diag in diagnostics:
            # Pyright lines are 0-indexed
            diag_line = diag.get("range", {}).get("start", {}).get("line", -1) + 1
            if cs.start_line <= diag_line <= cs.end_line:
                overlapping.append(diag.get("message", ""))
        cs.pyright_errors = overlapping

    return FileContext(
        file_path=rel_path,
        imports=visitor.imports,
        module_globals=visitor.module_globals,
        call_sites=visitor.call_sites,
    )


def build_dependency_graph(repo_root: Path, file_paths: list[str]) -> nx.DiGraph:
    """Build directed graph where A -> B means module A imports module B."""
    G = nx.DiGraph()
    for fp in file_paths:
        G.add_node(fp)

    # Map python module dotted names to file paths
    module_to_file: dict[str, str] = {}
    for fp in file_paths:
        p = Path(fp)
        # e.g. app/services.py -> app.services
        dotted = ".".join(p.with_suffix("").parts)
        if p.name == "__init__.py":
            dotted = ".".join(p.parent.parts)
        module_to_file[dotted] = fp
        if dotted.startswith("app."):
            module_to_file[dotted.removeprefix("app.")] = fp

    for fp in file_paths:
        full_path = repo_root / fp
        if not full_path.exists():
            continue
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target_file = module_to_file.get(alias.name)
                        if target_file and target_file != fp:
                            G.add_edge(fp, target_file)
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        package_parts = list(Path(fp).with_suffix("").parts)
                        package_parts.pop()
                        if node.level > 1:
                            package_parts = package_parts[:-(node.level - 1)]
                        imported_parts = node.module.split(".") if node.module else []
                        imported_mod = ".".join(package_parts + imported_parts)
                    else:
                        imported_mod = node.module or ""

                    for alias in node.names:
                        submodule = f"{imported_mod}.{alias.name}" if imported_mod else alias.name
                        target_file = module_to_file.get(submodule) or module_to_file.get(imported_mod)
                        if target_file and target_file != fp:
                            G.add_edge(fp, target_file)
        except Exception as exc:
            logger.warning("Failed to build dependency edges from %s: %s", fp, exc)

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


def run_phase2(
    state: AgentState,
    exec_fn: Optional[Any] = None,
    base_dir: Path | str = ".",
) -> AgentState:
    """Execute Phase 2: Static Oracle (Pyright), AST Extraction, and SCC Ordering."""
    repo_root = Path(base_dir) / state.repo_path
    diagnostics_by_file = run_pyright_oracle(repo_root, exec_fn=exec_fn)

    # Find all python files under app/
    app_dir = repo_root / "app"
    py_files = sorted([p.relative_to(repo_root).as_posix() for p in app_dir.glob("**/*.py")])

    file_contexts: dict[str, FileContext] = {}
    for rel_path in py_files:
        full_path = repo_root / rel_path
        diags = diagnostics_by_file.get(rel_path, [])
        ctx = analyze_file(full_path, rel_path, state.rules, diags)
        file_contexts[rel_path] = ctx

    state.file_contexts = file_contexts
    state.batches = compute_cycle_safe_batches(repo_root, py_files)

    save_checkpoint(state, 2, base_dir=base_dir)
    return state
