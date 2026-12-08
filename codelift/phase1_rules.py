"""Phase 1: Changelog Ingestion & SDK Grounding."""

import json
import logging
from pathlib import Path
import re
from typing import Any, Optional

from codelift.llm import LLMRouter
from codelift.state import AgentState, MigrationRule, save_checkpoint

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are an expert compiler and SDK migration engineer.
Your task is to parse SDK migration documentation into structured, machine-executable migration rules.
Return a valid JSON object matching the requested schema exactly."""

EXTRACTION_USER_PROMPT = """Analyze the following SDK changelog/migration documentation and extract all migration rules.
Target SDK: {target_sdk}

You must return a JSON object with a single key "rules" containing a list of objects with the following schema:
{{
  "rules": [
    {{
      "rule_id": "R1",
      "target_symbol": "openai.version.VERSION",
      "replacement_symbol": "openai.__version__",
      "change_type": "rename",
      "old_pattern": "openai.version.VERSION",
      "new_pattern": "openai.__version__",
      "notes": "Direct 1-to-1 attribute rename",
      "is_deterministic": true
    }}
  ]
}}

VALID CHANGE TYPES:
- "rename": Clean 1-to-1 symbol or attribute rename
- "signature_change": Function or method argument / call changes
- "return_type_change": Dict to object or response envelope changes
- "removed": Deprecated or removed symbols without direct drop-in replacement

CRITICAL RULES:
1. "is_deterministic" MUST be true ONLY for direct 1-to-1 renames where change_type == "rename" and replacement_symbol is a valid non-null string.
2. For client instantiation, signature changes, exception handling, or return envelope changes, set "is_deterministic": false.
3. Be comprehensive and extract rules for client initialization, completions, embeddings, exceptions, and version/utility attributes.

Changelog Content:
{changelog}
"""

GROUNDING_CODE = """
import importlib
import inspect
import json
import sys

if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

raw_input = sys.argv[1]
rules = json.loads(raw_input)
results = {}

# Collect candidate SDK root module names from rules
sdk_modules = []
for r in rules:
    for key in ("target_symbol", "replacement_symbol"):
        val = (r.get(key) or "").split("(")[0].strip()
        if val and "." in val:
            root = val.split(".")[0]
            if root not in ("client", "response", "self") and root not in sdk_modules:
                sdk_modules.append(root)
if "openai" not in sdk_modules:
    sdk_modules.append("openai")

for r in rules:
    sym = r.get("replacement_symbol")
    rule_id = r["rule_id"]
    if not sym:
        results[rule_id] = {"verified": False, "sig": None}
        continue

    # Clean function call parens if present e.g. OpenAI() -> OpenAI
    clean_sym = sym.split("(")[0].strip()
    parts = clean_sym.split(".")
    found = False
    curr = None

    try:
        mod = importlib.import_module(parts[0])
        curr = mod
        found = True
        for p in parts[1:]:
            if hasattr(curr, p):
                curr = getattr(curr, p)
            else:
                found = False
                break
    except Exception:
        found = False

    # Handle bare OpenAI / Client symbol or client.<resource>.<method>
    if not found and (parts[0] in ("OpenAI", "Client") or clean_sym.startswith("client.")):
        for sdk_name in sdk_modules:
            try:
                sdk_mod = importlib.import_module(sdk_name)
                client_cls = getattr(sdk_mod, "OpenAI", None) or getattr(sdk_mod, "Client", None)
                if client_cls:
                    if parts[0] in ("OpenAI", "Client") and len(parts) == 1:
                        curr = client_cls
                        found = True
                    else:
                        inst = client_cls(api_key="test-key")
                        curr = inst
                        found = True
                        for p in parts[1:]:
                            if hasattr(curr, p):
                                curr = getattr(curr, p)
                            else:
                                found = False
                                break
                if found:
                    break
            except Exception:
                found = False

    sig_str = None
    if found and curr is not None and callable(curr):
        try:
            sig_str = str(inspect.signature(curr))
        except Exception:
            sig_str = None

    results[rule_id] = {"verified": found, "sig": sig_str}

print(json.dumps(results))
"""


def extract_rules_from_changelog(
    changelog_text: str,
    target_sdk: str,
    router: Optional[LLMRouter] = None,
    state: Optional[AgentState] = None,
) -> list[MigrationRule]:
    """Ingest changelog and extract structured MigrationRule objects via LLM."""
    if router is None:
        router = LLMRouter()

    prompt = EXTRACTION_USER_PROMPT.format(target_sdk=target_sdk, changelog=changelog_text)
    resp = router.complete(
        prompt=prompt,
        system_prompt=EXTRACTION_SYSTEM_PROMPT,
        model_tier="flash",
        json_mode=True,
        max_tokens=3000,
        temperature=0.0,
    )
    if state is not None:
        router.track(state, resp)

    content = re.sub(r"```[A-Za-z0-9_-]*\s*", "", resp.content).strip()
    data = json.loads(content)
    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list):
        logger.warning("Skipping migration rules: expected a list, received %s.", type(raw_rules).__name__)
        return []

    rules: list[MigrationRule] = []
    for index, r in enumerate(raw_rules):
        if not isinstance(r, dict):
            logger.warning("Skipping invalid migration rule at index %s: expected an object.", index)
            continue
        if not r.get("rule_id") or not r.get("target_symbol"):
            logger.warning("Skipping invalid migration rule at index %s: missing rule_id or target_symbol.", index)
            continue
        if r.get("change_type") not in {"rename", "signature_change", "return_type_change", "removed"}:
            logger.warning(
                "Skipping invalid migration rule %s: unsupported change_type %r.",
                r.get("rule_id"),
                r.get("change_type"),
            )
            continue

        # Enforce deterministic constraint strictly
        repl_sym = r.get("replacement_symbol")
        is_det = (
            r.get("change_type") == "rename"
            and bool(repl_sym)
            and bool(r.get("is_deterministic", False))
        )
        try:
            rule = MigrationRule(
                rule_id=r["rule_id"],
                target_symbol=r["target_symbol"],
                replacement_symbol=repl_sym,
                change_type=r["change_type"],
                old_pattern=r.get("old_pattern") or r["target_symbol"],
                new_pattern=r.get("new_pattern") or repl_sym or "",
                notes=r.get("notes") or "",
                is_deterministic=is_det,
                verified_against_sdk=False,
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Skipping invalid migration rule at index %s: %s", index, exc)
            continue
        rules.append(rule)

    return rules


def ground_rules_against_sdk(
    rules: list[MigrationRule],
    exec_fn: Any,
) -> list[MigrationRule]:
    """Ground rules using importlib + inspect.signature against target SDK in /opt/venv-new."""
    rules_payload = [
        {
            "rule_id": r.rule_id,
            "target_symbol": r.target_symbol,
            "replacement_symbol": r.replacement_symbol,
        }
        for r in rules
    ]
    payload_str = json.dumps(rules_payload)
    cmd = ["/opt/venv-new/bin/python", "-c", GROUNDING_CODE, payload_str]
    exit_code, output = exec_fn(cmd)

    if exit_code == 0:
        try:
            verification_map = json.loads(output.strip().splitlines()[-1])
            for r in rules:
                info = verification_map.get(r.rule_id, {})
                verified = bool(info.get("verified", False))
                sig = info.get("sig")
                r.verified_against_sdk = verified
                if verified and sig:
                    r.notes = f"{r.notes} [SDK signature: {sig}]".strip()
                elif not verified and r.replacement_symbol:
                    r.is_deterministic = False
                    r.notes = f"{r.notes} [Mismatch: symbol not found in target SDK]".strip()
        except Exception as exc:
            logger.warning("Failed to parse SDK grounding output: %s", exc)

    return rules


def run_phase1(
    state: AgentState,
    changelog_path: Path | str,
    exec_fn: Optional[Any] = None,
    router: Optional[LLMRouter] = None,
    base_dir: Path | str = ".",
) -> AgentState:
    """Execute Phase 1: Changelog Ingestion & SDK Grounding."""
    if router is None:
        router = LLMRouter()
    with open(changelog_path, "r", encoding="utf-8") as f:
        changelog_text = f.read()

    rules = extract_rules_from_changelog(
        changelog_text, state.target_sdk, router=router, state=state
    )

    if exec_fn is not None:
        rules = ground_rules_against_sdk(rules, exec_fn)

    state.rules = rules
    save_checkpoint(state, 1, base_dir=base_dir)
    return state
