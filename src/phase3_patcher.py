"""Phase 3: Hybrid Patching Engine (Narrow LibCST + LLM Search/Replace)."""

import ast
import json
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Optional
import libcst as cst

from src.llm import LLMRouter
from src.state import AgentState, FileBatch, FileContext, MigrationRule, save_checkpoint

logger = logging.getLogger(__name__)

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
class DirectRenameTransformer(cst.CSTTransformer):
    """Narrow LibCST transformer for direct 1-to-1 attribute renames under 60 lines."""

    def __init__(self, rename_map: dict[str, str]):
        self.rename_map = rename_map
        self.transformed = False

    def leave_Attribute(
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.BaseExpression:
        node_str = cst.Module([]).code_for_node(original_node)
        if node_str in self.rename_map:
            replacement_expr = cst.parse_expression(self.rename_map[node_str])
            self.transformed = True
            return replacement_expr
        return updated_node


def apply_narrow_codemod(source_code: str, rename_map: dict[str, str]) -> tuple[bool, str]:
    """Apply narrow LibCST codemod for direct symbol renames."""
    if not rename_map:
        return False, source_code
    try:
        cst_tree = cst.parse_module(source_code)
        transformer = DirectRenameTransformer(rename_map)
        modified_tree = cst_tree.visit(transformer)
        if transformer.transformed:
            return True, modified_tree.code
    except Exception as exc:
        logger.warning("Unable to apply deterministic codemod: %s", exc)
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
        # Preserve base indentation of first matched line
        orig_indent = len(source_lines[idx]) - len(source_lines[idx].lstrip())
        search_base_indent = len(search_lines[0]) - len(search_lines[0].lstrip())

        reindented_replace = []
        for r_line in replace_block.splitlines():
            r_indent = len(r_line) - len(r_line.lstrip())
            indent_delta = r_indent - search_base_indent
            target_indent = max(0, orig_indent + indent_delta)
            reindented_replace.append(" " * target_indent + r_line.lstrip())

        new_lines = (
            source_lines[:idx]
            + reindented_replace
            + source_lines[idx + len(search_lines):]
        )
        return True, "\n".join(new_lines), "Tier B (whitespace-normalized match)"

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
            bool(cs.matched_rule_ids)
            and all(
                any(r.rule_id == rid and r.is_deterministic for r in state.rules)
                for rid in cs.matched_rule_ids
            )
            for cs in ctx.call_sites
        )
    )

    # Attempt Tier 1: LibCST
    transformed, new_code = apply_narrow_codemod(original_code, rename_map)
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
            for batch in state.batches:
                if file_path in batch.files:
                    batch.review_reasons.append(
                        f"LLM returned full-file code for {file_path}; manual review required."
                    )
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
                    f"Current source code:\n```python\n{patched_code}\n```\n"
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
        file_failed = False
        for fp in batch.files:
            ctx = state.file_contexts.get(
                fp,
                FileContext(file_path=fp, imports=[], module_globals=[], call_sites=[]),
            )
            # Skip files with no call sites, no module globals, and no SDK imports
            sdk_module = re.split(r"[<=>!~\s]", state.target_sdk, maxsplit=1)[0]
            has_sdk_import = any(
                re.search(rf"\b(?:import|from)\s+{re.escape(sdk_module)}(?:\b|\.)", stmt)
                for stmt in ctx.imports
            )
            if not ctx.call_sites and (not ctx.module_globals or not has_sdk_import):
                continue

            file_path = repo_root / fp
            original_code = file_path.read_text(encoding="utf-8")
            try:
                method, _ = patch_file(fp, repo_root, ctx, state, router)
            except SyntaxError as exc:
                file_path.write_text(original_code, encoding="utf-8")
                batch.status = "failed"
                batch.review_reasons.append(f"Invalid syntax while patching {fp}: {exc}")
                file_failed = True
                continue
            batch_methods.add(method)

        if file_failed:
            batch.status = "failed"
            continue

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
            type_clean = False
            repair_path = None
            repair_original = None
            try:
                j_start = p_out.find("{")
                if j_start != -1:
                    p_data, _ = json.JSONDecoder().raw_decode(p_out[j_start:])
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
                                repair_path = f_path
                                repair_original = cur_src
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
                            p_data2, _ = json.JSONDecoder().raw_decode(p_out2[j2:])
                            errs2 = [
                                d for d in p_data2.get("generalDiagnostics", [])
                                if d.get("severity") == "error"
                            ]
                            type_clean = len(errs2) == 0
                            if errs2:
                                batch.review_reasons.append("Pyright type errors remain after repair.")
                    else:
                        type_clean = True
                else:
                    batch.review_reasons.append("Pyright output did not contain JSON.")
            except SyntaxError as exc:
                if repair_path is not None and repair_original is not None:
                    repair_path.write_text(repair_original, encoding="utf-8")
                batch.status = "failed"
                batch.review_reasons.append(f"Invalid syntax during Phase 3 repair: {exc}")
            except Exception as exc:
                batch.review_reasons.append(f"Pyright check or repair failed: {exc}")
            if type_clean:
                batch.status = "type_checked"

        type_gate_passed = batch.status == "type_checked"
        if not type_gate_passed:
            batch.review_reasons.append("Batch did not pass the Phase 3 type gate.")

        if os.getenv("CODELIFT_AUTO_COMMIT") == "1":
            commit_prefix = "migrate" if type_gate_passed else "wip"
            try:
                subprocess.run(
                    ["git", "add"] + batch.files,
                    cwd=str(repo_root),
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    ["git", "commit", "-m", f"{commit_prefix}: batch {batch.batch_id}"],
                    cwd=str(repo_root),
                    check=True,
                    capture_output=True,
                )
            except Exception:
                logger.exception("Automatic commit failed for Phase 3 batch %s.", batch.batch_id)
        else:
            logger.warning(
                "Automatic commit skipped for Phase 3 batch %s; set CODELIFT_AUTO_COMMIT=1 to enable.",
                batch.batch_id,
            )

    save_checkpoint(state, 3, base_dir=base_dir)
    return state
