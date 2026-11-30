"""Phase 2: Impact Analysis & Cycle-Safe Ordering."""

import ast
import json
from pathlib import Path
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


def ensure_pyright_config(repo_path: Path | str) -> Path:
    """Ensure a minimal pyrightconfig.json pointing to /opt/venv-new with basic mode."""
    cfg_path = Path(repo_path) / "pyrightconfig.json"
    if not cfg_path.exists():
        config = {
            "pythonPath": "/opt/venv-new/bin/python",
            "typeCheckingMode": "basic",
            "exclude": ["**/__pycache__", ".pytest_cache", ".venv"],
        }
        cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def run_pyright_oracle(
    repo_path: Path | str,
    exec_fn: Optional[Any] = None,
) -> dict[str, list[dict[str, Any]]]:
    """Execute pyright against target repository and parse generalDiagnostics."""
    if exec_fn is None:
        return {}

    ensure_pyright_config(repo_path)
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
        if json_start != -1:
            data = json.loads(output[json_start:])
            general = data.get("generalDiagnostics", [])
            for diag in general:
                file_path = diag.get("file", "")
                # Normalize file path relative to repo or workspace
                rel_path = file_path.replace("/workspace/", "").lstrip("/")
                diagnostics_by_file.setdefault(rel_path, []).append(diag)
    except Exception:
        pass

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
        for r in self.rules:
            target = r.target_symbol
            # Match directly or via alias
            if symbol_name == target or symbol_name.endswith(f".{target}"):
                matched_rule_ids.append(r.rule_id)
            elif target in symbol_name:
                matched_rule_ids.append(r.rule_id)

        if matched_rule_ids:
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
        module_to_file[dotted] = fp
        if dotted.startswith("app."):
            module_to_file[dotted.replace("app.", "")] = fp

    for fp in file_paths:
        full_path = repo_root / fp
        if not full_path.exists():
            continue
        try:
            tree = ast.parse(full_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                imported_mod = None
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_mod = alias.name
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_mod = node.module

                if imported_mod:
                    target_file = module_to_file.get(imported_mod)
                    if target_file and target_file != fp:
                        G.add_edge(fp, target_file)
        except Exception:
            pass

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
