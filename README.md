# codelift

**Hybrid Deterministic + Agentic API Migration Agent** — migrates Python repositories and single files across breaking SDK major versions (e.g., `openai` v0 → v1 or custom internal SDKs) using a 4-phase state machine, JSON phase checkpointing, dual-venv Docker sandboxing, Tarjan SCC topological batching, `libcst` codemods, runtime log & git-history signal mining, and bounded self-healing.

---

## Key Capabilities

- **4-Phase Checkpointed Pipeline (`.agent_cache/`):** Saves `state_phase0.json` through `state_phase4.json` so any run can resume safely with `--from-phase N`.
- **Dual-Venv Docker Sandbox (`sandbox/Dockerfile`):** Runs baseline verification in `/opt/venv-old` (`openai==0.28.1`) and post-migration verification in `/opt/venv-new` (`openai>=1.0.0`, `pytest-cov`, `pyright`) with timeouts and automatic local fallback.
- **Runtime Deprecation Warning Capture (`codelift/sandbox.py` + `codelift/phase2_impact.py`):** Executes pytest with `-W default::DeprecationWarning -W default::FutureWarning` into `.agent_cache/baseline.json`, filters out third-party `site-packages`, and merges warnings into existing `CallSite`s or extracts enclosing scopes for dynamic callers (e.g., `getattr(...)`).
- **Tarjan SCC Topological Batching (`codelift/phase2_impact.py`):** Orders leaf dependencies before callers and groups circular imports into a single `FileBatch` via `networkx.condensation`.
- **Hybrid Patching Engine (`codelift/phase3_patcher.py`):**
  - **Tier 1 (`libcst`):** Narrow, alias-scoped deterministic AST codemods (`DirectRenameTransformer`) at `$0` LLM cost for 1-to-1 renames.
  - **Tier 2 (LLM Search/Replace):** Scoped context packing combining AST call sites, Pyright diagnostics, runtime deprecation warnings, **cross-file fix memory** (`VERIFIED FIXES FROM EARLIER FILES IN THIS REPO:`), and **optional git history style mining** (`git log -n 3 -p -S` under `PRIOR IN-REPO MIGRATION EXAMPLES:`).
  - **Fast Gate:** `ast.parse()` + Pyright typecheck & surgical fast-repair before committing each batch.
- **Bounded Self-Healing & Cross-File Fix Memory (`codelift/phase4_verify.py`):** Runs `pytest` + `pytest-cov` in `/opt/venv-new`, ignores pre-existing `baseline_failed_tests`, escalates Flash → Pro across up to `MAX_RETRIES=3` attempts with SHA-256 error-hash loop breaking, anti-regression `git checkout` rollback, test-file write protection, and persists verified fixes to `.agent_cache/learned_fixes.json`.
- **Non-Clobber `migrate` CLI (`codelift/migrate_cli.py`):** Supports both directory and single-file migration (`migrate <src> to <dest>`), never mutating the source and redirecting existing destinations to `*_migrated` while preserving custom top-level additions.

---

## Architecture

<<<<<<< HEAD
1. **Phase 0 — Dual-Venv Docker Sandbox & Baseline Capture (`src/sandbox.py`)**
   - Pre-baked `sandbox/Dockerfile` with `/opt/venv-old` (`openai==0.28.1`) and `/opt/venv-new` (`openai>=1.0.0`, `pytest-cov`, `pyright`).
   - Captures pre-existing failing tests (`baseline_failed_tests`) and tags `pre-migration-baseline`.
2. **Phase 1 — Changelog Ingestion & SDK Grounding (`src/phase1_rules.py`)**
   - Extracts structured `MigrationRule` schemas from migration guides and verifies target symbols via `importlib` + `inspect.signature` inside `/opt/venv-new/bin/python`.
3. **Phase 2 — Impact Analysis & Cycle-Safe Ordering (`src/phase2_impact.py`)**
   - Combines Pyright JSON diagnostics with Python `ast` extraction (imports, depth-0 `module_globals`, call sites) and NetworkX Tarjan SCC condensation (`nx.condensation`) to patch leaf dependencies first and group circular imports into a single `FileBatch`.
4. **Phase 3 — Hybrid Patching Engine (`src/phase3_patcher.py`)**
   - **Tier 1 (`libcst`)**: Narrow deterministic codemod (`DirectRenameTransformer`) at `$0` LLM cost for 1-to-1 renames.
   * **Tier 2 (LLM Search/Replace)**: Scoped context packing + 2-tier matcher (exact + whitespace-normalized).
   - **Per-Batch Fast Gate**: In-memory `ast.parse()` + Pyright; batches that fail the gate receive a `wip:` commit prefix and review reason.
5. **Phase 4 — Post-Graph Verification & Bounded Self-Healing (`src/phase4_verify.py`)**
   - Runs `/opt/venv-new/bin/pytest --cov=app` across the full repo, filters `baseline_failed_tests`, and uses bounded retries (`MAX_RETRIES=3`) with Flash → Pro escalation, SHA-256 error-hash loop breaking, and `git checkout` anti-regression rollback.
6. **Audit Report (`src/report.py`)**
   - Renders `audit_report.md` via Jinja2 with scorecard metrics, deterministic confidence badges (`HIGH CONFIDENCE` vs `NEEDS REVIEW`), and `git diff pre-migration-baseline..HEAD`.
=======
| Phase | Module | Responsibility |
| :--- | :--- | :--- |
| **Phase 0** | `codelift/sandbox.py` | Dual-venv container setup, `pre-migration-baseline` git tag, baseline failure isolation, and runtime `DeprecationWarning` / `FutureWarning` capture (`.agent_cache/baseline.json`) |
| **Phase 1** | `codelift/phase1_rules.py` | Changelog ingestion into structured `MigrationRule` schemas + SDK grounding via `importlib` / `inspect.signature` in `/opt/venv-new` |
| **Phase 2** | `codelift/phase2_impact.py` | Pyright JSON diagnostics, Python `ast` call-site & global extraction, runtime warning merging, and Tarjan SCC batch ordering |
| **Phase 3** | `codelift/phase3_patcher.py` | LibCST Tier 1 codemods, Tier 2 LLM Search/Replace (with learned fixes + git history examples), and Pyright fast-gate repair |
| **Phase 4** | `codelift/phase4_verify.py` | Full test suite + coverage verification, bounded Flash → Pro self-healing, test-file write guard, and `.agent_cache/learned_fixes.json` persistence |
| **Report** | `codelift/report.py` | Jinja2 `audit_report.md` generation with confidence badges (`HIGH CONFIDENCE` / `NEEDS REVIEW`), scorecard, and unified git diff |

---

## Project Structure

```text
api-migration-agent/
├── codelift/
│   ├── main.py             # `codelift` CLI & Rich TUI orchestrator (Phases 0–4)
│   ├── migrate_cli.py      # `migrate <src> to <dest>` folder & single-file CLI
│   ├── state.py            # Pydantic v2 contracts & JSON checkpoint serialization
│   ├── llm.py              # Gemini / OpenRouter / OpenAI router + deterministic disk cache
│   ├── sandbox.py          # Dual-venv Docker sandbox & baseline capture
│   ├── phase1_rules.py     # Changelog rule extraction & SDK signature grounding
│   ├── phase2_impact.py    # Pyright oracle, AST analysis, warning merge & SCC batching
│   ├── phase3_patcher.py   # LibCST codemod, Tier 2 Search/Replace, git style mining & fast gate
│   ├── phase4_verify.py    # Test verification, bounded self-healing & learned_fixes.json
│   └── report.py           # Scorecard computation & audit_report.md rendering
├── changelogs/
│   └── openai_v1_migration.md
├── sandbox/
│   └── Dockerfile          # Dual-venv image (/opt/venv-old + /opt/venv-new + pyright)
├── templates/
│   └── audit_report.md.j2
├── benchmark_repo/         # Sample v0 repository with circular imports & baseline failure
└── tests/
    └── test_agent.py       # Unit & integration test suite
```

---
>>>>>>> origin/main

## Quickstart

### 1. Build the Dual-Venv Docker Sandbox
```bash
docker build -t api-migration-sandbox:latest sandbox/
```

### 2. Install Host CLI Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Configure an LLM API Key
Set any one of `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` (via environment variable or `.env`):
```bash
export GEMINI_API_KEY="your-key-here"
# or: export OPENROUTER_API_KEY="your-key-here"
```

### 4. Run Migrations

**Repository migration (`codelift`):**
```bash
# Run full 4-phase migration on the built-in benchmark repo
codelift

# Migrate a custom repository into a separate output directory
codelift --repo-path /path/to/repo --output-path /path/to/migrated_repo \
  --changelog changelogs/openai_v1_migration.md --target-sdk "openai>=1.0.0"

# Resume from any saved phase checkpoint (0..4)
codelift --from-phase 3
```

**Unified `migrate` CLI (folders or single files):**
```bash
# Migrate a folder without modifying the original
migrate path/to/v1_repo to path/to/v2_repo --changelog path/to/CHANGELOG.md --target-sdk my_sdk_v2

# Migrate a single Python file (runs baseline warnings, Pyright fast-gate, git mining, and tests)
migrate app.py to app_v2.py
```

### 5. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```
