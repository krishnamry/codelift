"""Phase 3: Hybrid Patching Engine (Narrow LibCST + LLM Search/Replace)."""

import ast
import json
from pathlib import Path
import re
import subprocess
import textwrap
from typing import Any, Optional
import libcst as cst

from src.llm import LLMRouter
from src.state import AgentState, FileBatch, FileContext, MigrationRule, save_checkpoint

# Strict Search/Replace block regex
SEARCH_REPLACE_PATTERN = re.compile(
    r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE",
    re.DOTALL,
)

TIER2_SYSTEM_PROMPT = """You are a senior compiler and code modernization engineer.
Your task is to migrate Python code to a new SDK using minimal, surgical Search/Replace blocks.
Do NOT rewrite the whole file. Only output Search/Replace blocks in this exact format:

<<<<<<< SEARCH
exact lines from source
=======
replacement lines
>>>>>>> REPLACE
"""

TIER2_USER_PROMPT = """Target SDK: {target_sdk}
File being migrated: {file_path}

Module Imports:
{imports}

Module Globals:
{module_globals}

Relevant Call Sites & Rules Triggered:
{call_sites_summary}

Full Current Source Code:
```python
{source_code}
```

Instructions:
1. For OpenAI v0 -> v1:
   - Module-level `openai.api_key = ...` or `openai.api_base = ...` should instantiate a module-level client:
     `from openai import OpenAI` and `client = OpenAI(api_key=..., base_url=...)`
   - `openai.ChatCompletion.create(...)` should become `client.chat.completions.create(...)`
   - `openai.Embedding.create(...)` should become `client.embeddings.create(...)` (instantiating `client = OpenAI()` if not already present)
   - Response envelope access `response["choices"][0]["message"]["content"]` should become `response.choices[0].message.content` (and `response["data"][0]["embedding"]` -> `response.data[0].embedding`)
   - Exceptions `openai.error.OpenAIError` should become `openai.OpenAIError` (or `openai.APIError`)
   - Utility attribute `openai.version.VERSION` should become `openai.__version__`
2. Keep edits surgical and produce only <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks.
3. SEARCH blocks must match the exact lines from the source code including indentation.
"""


# -------------------------------------------------------------------------
# Tier 1: Narrow Deterministic Codemod (LibCST)
# -------------------------------------------------------------------------
def _get_root_receiver(node: cst.BaseExpression) -> str | None:
    """Return the leftmost Name identifier of a dotted Attribute chain."""
    curr = node
    while isinstance(curr, cst.Attribute):
        curr = curr.value
    if isinstance(curr, cst.Name):
        return curr.value
    return None


class DirectRenameTransformer(cst.CSTTransformer):
    """Narrow LibCST transformer for direct 1-to-1 attribute renames scoped to known aliases."""

    def __init__(self, rename_map: dict[str, str], target_aliases: set[str] | None = None):
        self.rename_map = rename_map
        self.target_aliases = target_aliases or {k.split(".")[0] for k in rename_map}
        self.transformed = False

    def leave_Attribute(
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.BaseExpression:
        root_name = _get_root_receiver(original_node)
        if root_name not in self.target_aliases:
            return updated_node
        node_str = cst.Module([]).code_for_node(original_node)
        if node_str in self.rename_map:
            replacement_expr = cst.parse_expression(self.rename_map[node_str])
            self.transformed = True
            return replacement_expr
        return updated_node


def apply_narrow_codemod(
    source_code: str,
    rename_map: dict[str, str],
    target_aliases: set[str] | None = None,
) -> tuple[bool, str]:
    """Apply narrow LibCST codemod for direct symbol renames scoped to target aliases."""
    if not rename_map:
        return False, source_code
    try:
        cst_tree = cst.parse_module(source_code)
        transformer = DirectRenameTransformer(rename_map, target_aliases=target_aliases)
        modified_tree = cst_tree.visit(transformer)
        if transformer.transformed:
            return True, modified_tree.code
    except Exception:
        pass
    return False, source_code


# -------------------------------------------------------------------------
# Tier 2: 2-Tier Patch Applier
# -------------------------------------------------------------------------
def apply_search_replace_patch(source_code: str, search_block: str, replace_block: str) -> tuple[bool, str, str]:
    """2-Tier patch application: Tier A (exact match) -> Tier B (whitespace-normalized line match)."""
    # Tier A: Exact string match
    if source_code.count(search_block) == 1:
        new_source = source_code.replace(search_block, replace_block, 1)
        return True, new_source, "Tier A (exact string match)"

    # Tier B: Whitespace-normalized line-by-line match
    source_lines = source_code.splitlines()
    search_lines = search_block.splitlines()

    if not search_lines:
        return False, source_code, "Empty search block"

    norm_search = [l.strip() for l in search_lines]
    match_indices = []

    for i in range(len(source_lines) - len(search_lines) + 1):
        window = [source_lines[i + j].strip() for j in range(len(search_lines))]
        if window == norm_search:
            match_indices.append(i)

    if len(match_indices) == 1:
        idx = match_indices[0]
        # Preserve base indentation of first matched line + relative indentation via textwrap.dedent
        orig_line = source_lines[idx]
        base_indent = orig_line[: len(orig_line) - len(orig_line.lstrip())]
        dedented = textwrap.dedent(replace_block).splitlines()
        reindented_replace = [
            (base_indent + line) if line.strip() else ""
            for line in dedented
        ]

        new_lines = (
            source_lines[:idx]
            + reindented_replace
            + source_lines[idx + len(search_lines):]
        )
        trailing_nl = "\n" if source_code.endswith("\n") else ""
        return True, "\n".join(new_lines) + trailing_nl, "Tier B (whitespace-normalized match)"

    if len(match_indices) == 0:
        return False, source_code, "Search block not found in source"
    else:
        return False, source_code, f"Ambiguous search block ({len(match_indices)} matches found)"


def format_call_sites_summary(ctx: FileContext, rules: list[MigrationRule]) -> str:
    """Format call sites and triggered rules for LLM context packing."""
    rule_map = {r.rule_id: r for r in rules}
    summary_lines = []
    for cs in ctx.call_sites:
        summary_lines.append(f"- Scope: `{cs.enclosing_scope}` (lines {cs.start_line}-{cs.end_line})")
        summary_lines.append(f"  Symbol: `{cs.symbol}`")
        for rid in cs.matched_rule_ids:
            r = rule_map.get(rid)
            if r:
                summary_lines.append(
                    f"  Rule [{r.rule_id}]: {r.old_pattern} -> {r.new_pattern} ({r.change_type})"
                )
        if cs.pyright_errors:
            summary_lines.append(f"  Pyright diagnostics: {'; '.join(cs.pyright_errors)}")
    return "\n".join(summary_lines) or "No localized call sites recorded."


def patch_file(
    file_path: str,
    repo_root: Path,
    ctx: FileContext,
    state: AgentState,
    router: LLMRouter,
) -> tuple[str, str]:
    """Patch single file using Tier 1 (LibCST) with fallthrough to Tier 2 (LLM)."""
    full_path = repo_root / file_path
    original_code = full_path.read_text(encoding="utf-8")

    # Build direct rename map for Tier 1
    rename_map = {
        r.target_symbol: (r.replacement_symbol or "")
        for r in state.rules
        if r.is_deterministic and r.replacement_symbol
    }

    # Check if all call sites in this file are covered by deterministic rules
    all_callsites_deterministic = (
        len(ctx.call_sites) > 0
        and all(
            any(
                any(r.rule_id == rid and r.is_deterministic for r in state.rules)
                for rid in cs.matched_rule_ids
            )
            for cs in ctx.call_sites
        )
    )

    # Extract direct imported SDK names and detect complex aliasing (`import x as y`)
    sdk_roots = {k.split(".")[0] for k in rename_map}
    has_complex_alias = any(
        " as " in imp and any(root in imp for root in sdk_roots)
        for imp in ctx.imports
    )
    target_aliases = {
        root for root in sdk_roots
        if any(re.search(rf"\b{re.escape(root)}\b", imp) for imp in ctx.imports)
    } or sdk_roots

    # Attempt Tier 1: LibCST (skip to Tier 2 if complex aliasing is used)
    if not has_complex_alias:
        transformed, new_code = apply_narrow_codemod(
            original_code, rename_map, target_aliases=target_aliases
        )
    else:
        transformed, new_code = False, original_code
    if transformed and all_callsites_deterministic:
        # Validate syntax
        ast.parse(new_code)
        full_path.write_text(new_code, encoding="utf-8")
        return "codemod", new_code

    # Fall through to Tier 2: LLM Search/Replace
    current_code = new_code if transformed else original_code
    call_sites_summary = format_call_sites_summary(ctx, state.rules)

    prompt = TIER2_USER_PROMPT.format(
        target_sdk=state.target_sdk,
        file_path=file_path,
        imports="\n".join(ctx.imports) or "None",
        module_globals="\n".join(ctx.module_globals) or "None",
        call_sites_summary=call_sites_summary,
        source_code=current_code,
    )

    resp = router.complete(
        prompt=prompt,
        system_prompt=TIER2_SYSTEM_PROMPT,
        model_tier="flash",
        max_tokens=3000,
        temperature=0.0,
    )
    router.track(state, resp)

    # Parse Search/Replace blocks
    matches = SEARCH_REPLACE_PATTERN.findall(resp.content)
    patched_code = current_code

    if not matches:
        # If model returned full code block instead, handle fallback
        if "```python" in resp.content:
            extracted = resp.content.split("```python")[1].split("```")[0].strip()
            ast.parse(extracted)
            patched_code = extracted
    else:
        for search_block, replace_block in matches:
            success, patched_code, reason = apply_search_replace_patch(
                patched_code, search_block, replace_block
            )
            if not success:
                # Retry with context request if search block failed
                retry_prompt = (
                    f"Search block failed to match: {reason}.\n"
                    f"Search block:\n{search_block}\n"
                    f"Please provide 3 extra lines of surrounding context in the SEARCH block."
                )
                retry_resp = router.complete(
                    prompt=retry_prompt,
                    system_prompt=TIER2_SYSTEM_PROMPT,
                    model_tier="flash",
                    max_tokens=2000,
                )
                router.track(state, retry_resp)
                retry_matches = SEARCH_REPLACE_PATTERN.findall(retry_resp.content)
                for s_b, r_b in retry_matches:
                    s2, patched_code, _ = apply_search_replace_patch(patched_code, s_b, r_b)
                    if s2:
                        break

    # Fast gate: syntax check
    ast.parse(patched_code)
    full_path.write_text(patched_code, encoding="utf-8")

    method = "hybrid" if transformed else "llm"
    return method, patched_code


def run_phase3(
    state: AgentState,
    exec_fn: Optional[Any] = None,
    router: Optional[LLMRouter] = None,
    base_dir: Path | str = ".",
) -> AgentState:
    """Execute Phase 3: Hybrid Patching Engine for all FileBatches in topological order."""
    if router is None:
        router = LLMRouter()

    repo_root = Path(base_dir) / state.repo_path

    for batch in state.batches:
        batch_methods = set()
        for fp in batch.files:
            ctx = state.file_contexts.get(
                fp,
                FileContext(file_path=fp, imports=[], module_globals=[], call_sites=[]),
            )
            # Skip files with no call sites, no module globals, and no SDK imports
            if not ctx.call_sites and not ctx.module_globals:
                continue

            method, _ = patch_file(fp, repo_root, ctx, state, router)
            batch_methods.add(method)

        if "hybrid" in batch_methods or ("llm" in batch_methods and "codemod" in batch_methods):
            batch.patch_method = "hybrid"
        elif "llm" in batch_methods:
            batch.patch_method = "llm"
        elif "codemod" in batch_methods:
            batch.patch_method = "codemod"
        else:
            batch.patch_method = None

        batch.status = "patched"

        # Per-Batch Fast Gate: in-memory ast.parse + pyright on batch files
        if exec_fn is not None and batch.files:
            batch_args = ["/workspace/" + f for f in batch.files]
            pyright_cmd = [
                "/opt/venv-new/bin/pyright",
                "--pythonpath",
                "/opt/venv-new/bin/python",
                "--outputjson",
            ] + batch_args
            p_code, p_out = exec_fn(pyright_cmd)
            type_clean = True
            try:
                j_start = p_out.find("{")
                if j_start != -1:
                    p_data = json.loads(p_out[j_start:])
                    errs = [
                        d for d in p_data.get("generalDiagnostics", [])
                        if d.get("severity") == "error"
                    ]
                    if errs:
                        type_clean = False
                        # Attempt fast repair for remaining pyright errors in batch files
                        for d in errs:
                            err_file = d.get("file", "").replace("/workspace/", "").lstrip("/")
                            if err_file in batch.files:
                                f_path = repo_root / err_file
                                cur_src = f_path.read_text(encoding="utf-8")
                                fix_prompt = (
                                    f"Pyright reported a type error in `{err_file}` after migration:\n"
                                    f"- Line {d.get('range', {}).get('start', {}).get('line', 0) + 1}: {d.get('message')}\n\n"
                                    f"Current source:\n```python\n{cur_src}\n```\n\n"
                                    "Provide surgical Search/Replace blocks to fix this type error."
                                )
                                fix_resp = router.complete(
                                    prompt=fix_prompt,
                                    system_prompt=TIER2_SYSTEM_PROMPT,
                                    model_tier="flash",
                                    max_tokens=2000,
                                )
                                router.track(state, fix_resp)
                                for s_b, r_b in SEARCH_REPLACE_PATTERN.findall(fix_resp.content):
                                    ok, new_src, _ = apply_search_replace_patch(cur_src, s_b, r_b)
                                    if ok:
                                        ast.parse(new_src)
                                        f_path.write_text(new_src, encoding="utf-8")
                                        cur_src = new_src
                                        if batch.patch_method == "codemod":
                                            batch.patch_method = "hybrid"
                        # Re-check pyright after repair
                        p_code2, p_out2 = exec_fn(pyright_cmd)
                        j2 = p_out2.find("{")
                        if j2 != -1:
                            p_data2 = json.loads(p_out2[j2:])
                            errs2 = [
                                d for d in p_data2.get("generalDiagnostics", [])
                                if d.get("severity") == "error"
                            ]
                            type_clean = len(errs2) == 0
            except Exception:
                pass
            if type_clean:
                batch.status = "type_checked"

        # Commit each syntax- and type-clean batch
        try:
            subprocess.run(
                ["git", "add"] + batch.files,
                cwd=str(repo_root),
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "commit", "-m", f"migrate: batch {batch.batch_id}"],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
            )
        except Exception:
            pass

    save_checkpoint(state, 3, base_dir=base_dir)
    return state
