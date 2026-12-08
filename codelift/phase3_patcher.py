"""Phase 3: Hybrid Patching Engine (Narrow LibCST + LLM Search/Replace)."""

import ast
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import textwrap
from typing import Any, Optional
import libcst as cst

from codelift.llm import LLMRouter
from codelift.state import (
    AgentState,
    FileBatch,
    FileContext,
    LearnedFix,
    MigrationRule,
    resolve_cache_dir,
    save_checkpoint,
)

logger = logging.getLogger(__name__)

# Strict Search/Replace block regex (supports empty REPLACE blocks)
SEARCH_REPLACE_PATTERN = re.compile(
    r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(?:((?:(?!>>>>>>> REPLACE).)*?)\r?\n)?>>>>>>> REPLACE",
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

OPENAI_SDK_INSTRUCTIONS = """1. For OpenAI v0 -> v1:
   - Module-level `openai.api_key = ...` or `openai.api_base = ...` should instantiate a module-level client:
     `from openai import OpenAI` and `client = OpenAI(api_key=..., base_url=...)`
   - `openai.ChatCompletion.create(...)` should become `client.chat.completions.create(...)`
   - `openai.Embedding.create(...)` should become `client.embeddings.create(...)` (instantiating `client = OpenAI()` if not already present)
   - Response envelope access `response["choices"][0]["message"]["content"]` should become `response.choices[0].message.content` (and `response["data"][0]["embedding"]` -> `response.data[0].embedding`)
   - Exceptions `openai.error.OpenAIError` should become `openai.OpenAIError` (or `openai.APIError`)
   - Utility attribute `openai.version.VERSION` should become `openai.__version__`
   - If a call site has `Deprecation warnings` (even with `Symbol: <runtime_warning>` and no static rule, such as `getattr(openai, ...)`), migrate that deprecated usage to the new `client` / v1 API and ensure no undefined `openai` references remain.
2. Keep edits surgical and produce only <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks.
3. SEARCH blocks must match the exact lines from the source code including indentation."""

GENERIC_SDK_INSTRUCTIONS = """1. Follow the extracted migration rules, deprecation warnings, verified repo fixes, and prior in-repo migration examples above to migrate to `{target_sdk}`.
2. If a call site lists `Deprecation warnings` (even with no static rule, such as dynamic `getattr` wrappers), migrate that deprecated usage to the target SDK API.
3. Preserve all unrelated business logic, comments, and custom helpers untouched.
4. Keep edits surgical and produce only <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks.
5. SEARCH blocks must match the exact lines from the source code including indentation."""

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
{sdk_instructions}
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
        if cs.deprecation_warnings:
            summary_lines.append(f"  Deprecation warnings: {'; '.join(cs.deprecation_warnings)}")
    return "\n".join(summary_lines) or "No localized call sites recorded."


def _load_learned_fixes(
    state: AgentState,
    base_dir: Path | str | None = None,
) -> list[LearnedFix]:
    """Load and deduplicate learned fixes from state and .agent_cache/learned_fixes.json."""
    combined: list[LearnedFix] = []
    seen: set[tuple[str, str, str, str]] = set()

    def _add(fix: LearnedFix) -> None:
        key = (fix.rule_id, fix.before_snippet, fix.after_snippet, fix.source_file)
        if key not in seen:
            seen.add(key)
            combined.append(fix)

    for fix in state.learned_fixes:
        _add(fix)

    if base_dir is not None:
        cache_path = resolve_cache_dir(base_dir) / "learned_fixes.json"
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        _add(LearnedFix.model_validate(item))
            except Exception:
                logger.warning("Could not load learned fixes", exc_info=True)

    return combined


def _select_relevant_learned_fixes(
    file_path: str,
    ctx: FileContext,
    state: AgentState,
    base_dir: Path | str | None = None,
    limit: int = 2,
) -> list[LearnedFix]:
    """Return up to `limit` learned fixes matching rules triggered in `ctx`, prioritizing other files."""
    triggered_rule_ids = {rid for cs in ctx.call_sites for rid in cs.matched_rule_ids}
    if not triggered_rule_ids:
        return []

    all_fixes = _load_learned_fixes(state, base_dir=base_dir)
    matching = [fix for fix in all_fixes if fix.rule_id in triggered_rule_ids]
    if not matching:
        return []

    prioritized = sorted(matching, key=lambda fix: 0 if fix.source_file != file_path else 1)
    return prioritized[:limit]


def _format_learned_fixes_section(fixes: list[LearnedFix]) -> str:
    """Format verified learned fixes for prompt injection."""
    if not fixes:
        return ""
    lines = ["VERIFIED FIXES FROM EARLIER FILES IN THIS REPO:"]
    for fix in fixes:
        lines.append(f"- Rule [{fix.rule_id}] (from `{fix.source_file}`):")
        lines.append(f"  Before:\n```python\n{fix.before_snippet}\n```")
        lines.append(f"  After:\n```python\n{fix.after_snippet}\n```")
    return "\n".join(lines)


def get_git_style_examples(repo_path: str, target_symbol: str, max_chars: int = 1500) -> str:
    """Mine up to 3 recent git commits touching target_symbol in Python files."""
    if not repo_path or not target_symbol:
        return ""
    try:
        proc = subprocess.run(
            ["git", "log", "-n", "3", "-p", "-S", target_symbol, "--", "*.py"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout and proc.stdout.strip():
            return proc.stdout[:max_chars]
    except Exception:
        logger.warning("Could not mine git history for style examples", exc_info=True)
    return ""


def _normalize_newlines(text: str, newline_style: str) -> str:
    """Normalize text line endings to the target newline_style ('\\n' or '\\r\\n')."""
    normalized = text.replace("\r\n", "\n")
    if newline_style != "\n":
        return normalized.replace("\n", newline_style)
    return normalized


def patch_file(
    file_path: str,
    repo_root: Path,
    ctx: FileContext,
    state: AgentState,
    router: LLMRouter,
    base_dir: Path | str | None = None,
    git_repo_root: Path | None = None,
) -> tuple[str, str]:
    """Patch single file using Tier 1 (LibCST) with fallthrough to Tier 2 (LLM)."""
    full_path = repo_root / file_path
    raw_bytes = full_path.read_bytes()
    newline_style = "\r\n" if b"\r\n" in raw_bytes else "\n"
    original_code = raw_bytes.decode("utf-8").replace("\r\n", "\n")

    # Build direct rename map for Tier 1
    rename_map = {
        r.target_symbol: (r.replacement_symbol or "")
        for r in state.rules
        if r.is_deterministic and r.replacement_symbol
    }

    # Check if all call sites in this file are covered strictly by verified deterministic rules
    rule_map = {r.rule_id: r for r in state.rules}
    all_rule_ids = [rid for cs in ctx.call_sites for rid in cs.matched_rule_ids]
    is_fully_deterministic = (
        len(ctx.call_sites) > 0
        and all(bool(cs.matched_rule_ids) for cs in ctx.call_sites)
        and bool(all_rule_ids)
        and all(
            rid in rule_map
            and rule_map[rid].is_deterministic
            and rule_map[rid].verified_against_sdk
            for rid in all_rule_ids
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
    if transformed and is_fully_deterministic:
        # Validate syntax
        ast.parse(new_code)
        final_code = _normalize_newlines(new_code, newline_style)
        full_path.write_bytes(final_code.encode("utf-8"))
        return "codemod", final_code

    # Fall through to Tier 2: LLM Search/Replace
    current_code = new_code if transformed else original_code
    call_sites_summary = format_call_sites_summary(ctx, state.rules)

    is_openai = "openai" in state.target_sdk.lower() or any(
        "openai" in item.lower() for item in ctx.imports
    ) or any("openai" in r.target_symbol.lower() for r in state.rules)
    sdk_instructions = (
        OPENAI_SDK_INSTRUCTIONS
        if is_openai
        else GENERIC_SDK_INSTRUCTIONS.format(target_sdk=state.target_sdk)
    )

    prompt = TIER2_USER_PROMPT.format(
        target_sdk=state.target_sdk,
        file_path=file_path,
        imports="\n".join(ctx.imports) or "None",
        module_globals="\n".join(ctx.module_globals) or "None",
        call_sites_summary=call_sites_summary,
        source_code=current_code,
        sdk_instructions=sdk_instructions,
    )

    extra_sections: list[str] = []

    relevant_fixes = _select_relevant_learned_fixes(
        file_path, ctx, state, base_dir=base_dir, limit=2
    )
    learned_fixes_section = _format_learned_fixes_section(relevant_fixes)
    if learned_fixes_section:
        extra_sections.append(learned_fixes_section)

    triggered_symbols: list[str] = []
    seen_symbols: set[str] = set()
    for cs in ctx.call_sites:
        for rid in cs.matched_rule_ids:
            rule = rule_map.get(rid)
            clean_sym = rule.target_symbol.split("(")[0].strip() if rule and rule.target_symbol else ""
            if clean_sym and clean_sym not in seen_symbols:
                seen_symbols.add(clean_sym)
                triggered_symbols.append(clean_sym)
        if cs.symbol and cs.symbol != "<runtime_warning>" and cs.symbol not in seen_symbols:
            seen_symbols.add(cs.symbol)
            triggered_symbols.append(cs.symbol)

    if not triggered_symbols:
        for r in state.rules:
            clean_sym = r.target_symbol.split("(")[0].strip() if r.target_symbol else ""
            if clean_sym:
                root = clean_sym.split(".")[0].strip()
                if root and any(re.search(rf"\b{re.escape(root)}\b", imp) for imp in ctx.imports):
                    if clean_sym not in seen_symbols:
                        seen_symbols.add(clean_sym)
                        triggered_symbols.append(clean_sym)
        for cs in ctx.call_sites:
            for warn in cs.deprecation_warnings:
                m_sym = re.search(r"([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*)", warn)
                if m_sym and m_sym.group(1) not in seen_symbols:
                    seen_symbols.add(m_sym.group(1))
                    triggered_symbols.append(m_sym.group(1))

    git_cwd = str(git_repo_root or repo_root)
    git_examples: list[str] = []
    remaining_chars = 1500
    for target_symbol in triggered_symbols:
        if remaining_chars <= 0:
            break
        ex = get_git_style_examples(git_cwd, target_symbol, max_chars=remaining_chars)
        if ex and ex not in git_examples:
            git_examples.append(ex)
            remaining_chars -= len(ex)
    if not git_examples:
        sdk_roots_in_ctx = {
            r.target_symbol.split(".")[0].split("(")[0].strip()
            for r in state.rules
            if r.target_symbol
        }
        for root in sorted(sdk_roots_in_ctx):
            if remaining_chars <= 0:
                break
            if root and any(re.search(rf"\b{re.escape(root)}\b", imp) for imp in ctx.imports):
                ex = get_git_style_examples(git_cwd, root, max_chars=remaining_chars)
                if ex and ex not in git_examples:
                    git_examples.append(ex)
                    remaining_chars -= len(ex)
    if git_examples:
        extra_sections.append(
            "PRIOR IN-REPO MIGRATION EXAMPLES:\n"
            + "\n\n".join(f"```diff\n{ex}\n```" for ex in git_examples)
        )

    if extra_sections:
        prompt = prompt.replace(
            "\nInstructions:\n",
            "\n" + "\n\n".join(extra_sections) + "\n\nInstructions:\n",
            1,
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
    applied_count = 0

    if not matches:
        if "```python" in resp.content:
            for batch in state.batches:
                if file_path in batch.files:
                    batch.review_reasons.append(
                        f"LLM returned full-file code for {file_path}; manual review required."
                    )
    else:
        for search_block, replace_block in matches:
            replace_block = replace_block or ""
            success, patched_code, reason = apply_search_replace_patch(
                patched_code, search_block, replace_block
            )
            if success:
                applied_count += 1
            else:
                # Retry with full context if search block failed
                retry_prompt = (
                    f"Your previous SEARCH block did not match `{file_path}` ({reason}).\n"
                    f"Failed SEARCH:\n```python\n{search_block}\n```\n"
                    f"Intended REPLACE:\n```python\n{replace_block}\n```\n"
                    f"Current file content:\n```python\n{patched_code}\n```\n"
                    "Return a corrected SEARCH/REPLACE block copied verbatim from the current file."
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
                    r_b = r_b or ""
                    s2, patched_code, _ = apply_search_replace_patch(patched_code, s_b, r_b)
                    if s2:
                        applied_count += 1

    if applied_count == 0:
        if transformed:
            ast.parse(current_code)
            final_code = _normalize_newlines(current_code, newline_style)
            full_path.write_bytes(final_code.encode("utf-8"))
            return "hybrid", final_code
        return "failed", current_code

    # Fast gate: syntax check
    ast.parse(patched_code)
    final_code = _normalize_newlines(patched_code, newline_style)
    full_path.write_bytes(final_code.encode("utf-8"))

    method = "hybrid" if transformed else "llm"
    return method, final_code


def _normalize_pyright_err_file(raw_err_file: str, repo_root: Path) -> str:
    """Normalize Pyright diagnostic file path relative to repo_root."""
    if raw_err_file.startswith("/workspace/"):
        return raw_err_file[len("/workspace/"):].lstrip("/")
    try:
        return Path(raw_err_file).resolve().relative_to(repo_root.resolve()).as_posix()
    except Exception:
        return raw_err_file.lstrip("/")


def _parse_pyright_gate_output(
    exit_code: Any, output: Any
) -> tuple[bool, dict[str, Any]]:
    """Parse Pyright JSON output for the fast gate; return (ok, parsed_dict)."""
    if not isinstance(output, str):
        return False, {}
    j_start = output.find("{")
    if j_start == -1:
        return False, {}
    try:
        data, _ = json.JSONDecoder().raw_decode(output, j_start)
    except Exception:
        return False, {}
    if not isinstance(data, dict):
        return False, {}
    diags = data.get("generalDiagnostics")
    has_valid_diags = isinstance(diags, list) and len(diags) > 0
    if exit_code not in (0, 1) and not has_valid_diags:
        return False, {}
    return True, data


def run_pyright_fast_gate(
    batch: FileBatch,
    repo_root: Path,
    state: AgentState,
    exec_fn: Any,
    router: LLMRouter,
) -> tuple[bool, int]:
    """Run Pyright on batch.files, attempt surgical fast repair on errors, and re-check."""
    if exec_fn is None or not batch.files:
        return True, 0

    batch_args = ["/workspace/" + f for f in batch.files]
    pyright_cmd = [
        "/opt/venv-new/bin/pyright",
        "--pythonpath",
        "/opt/venv-new/bin/python",
        "--outputjson",
    ] + batch_args
    p_code, p_out = exec_fn(pyright_cmd)
    ok, p_data = _parse_pyright_gate_output(p_code, p_out)
    if not ok:
        type_clean = False
        remaining_errors = -1
        batch.review_reasons.append("Pyright oracle failed")
        return type_clean, remaining_errors

    type_clean = True
    remaining_errors = 0

    try:
        errs = [
            d for d in p_data.get("generalDiagnostics", [])
            if d.get("severity") == "error"
        ]
        if errs:
            type_clean = False
            remaining_errors = len(errs)
            for d in errs:
                err_file = _normalize_pyright_err_file(d.get("file", ""), repo_root)
                if err_file in batch.files:
                    f_path = repo_root / err_file
                    raw_bytes = f_path.read_bytes()
                    newline_style = "\r\n" if b"\r\n" in raw_bytes else "\n"
                    cur_src = raw_bytes.decode("utf-8").replace("\r\n", "\n")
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
                        r_b = r_b or ""
                        ok_patch, new_src, _ = apply_search_replace_patch(cur_src, s_b, r_b)
                        if ok_patch:
                            ast.parse(new_src)
                            normalized_src = _normalize_newlines(new_src, newline_style)
                            f_path.write_bytes(normalized_src.encode("utf-8"))
                            cur_src = new_src
                            if batch.patch_method == "codemod":
                                batch.patch_method = "hybrid"

            p_code2, p_out2 = exec_fn(pyright_cmd)
            ok2, p_data2 = _parse_pyright_gate_output(p_code2, p_out2)
            if not ok2:
                type_clean = False
                remaining_errors = -1
                batch.review_reasons.append("Pyright oracle failed")
                return type_clean, remaining_errors

            errs2 = [
                d for d in p_data2.get("generalDiagnostics", [])
                if d.get("severity") == "error"
            ]
            remaining_errors = len(errs2)
            type_clean = remaining_errors == 0
            if not type_clean:
                batch.review_reasons.append(
                    f"Pyright reported {remaining_errors} error(s) after Phase 3 fast repair"
                )
    except Exception:
        type_clean = False
        remaining_errors = -1
        batch.review_reasons.append("Pyright oracle failed")
        return type_clean, remaining_errors

    if type_clean:
        batch.status = "type_checked"
    return type_clean, remaining_errors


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

    sdk_roots = {r.target_symbol.split(".")[0] for r in state.rules if r.target_symbol}
    target_sdk_root = re.split(r"[<=>!~\s]", state.target_sdk, maxsplit=1)[0].strip()
    if target_sdk_root:
        sdk_roots.add(target_sdk_root)

    for batch in state.batches:
        batch_methods = set()
        file_failed = False
        for fp in batch.files:
            ctx = state.file_contexts.get(
                fp,
                FileContext(file_path=fp, imports=[], module_globals=[], call_sites=[]),
            )
            has_sdk_import_or_global = any(
                re.search(rf"\b{re.escape(root)}\b", item)
                for root in sdk_roots
                for item in (ctx.imports + ctx.module_globals)
            )
            # Skip files with no matched call sites and no SDK imports/globals
            if not ctx.call_sites and not has_sdk_import_or_global:
                continue

            file_path = repo_root / fp
            original_code = file_path.read_text(encoding="utf-8")
            try:
                method, _ = patch_file(fp, repo_root, ctx, state, router, base_dir=base_dir)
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

        if "failed" in batch_methods:
            batch.status = "failed"
            batch.review_reasons.append("LLM patch failed to match source")
            continue

        batch.status = "patched"

        # Per-Batch Fast Gate: in-memory ast.parse + pyright on batch files
        run_pyright_fast_gate(batch, repo_root, state, exec_fn, router)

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
