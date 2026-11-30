# codelift

**Hybrid Deterministic + Agentic API Migration Agent** — migrates Python repositories across breaking SDK major versions (e.g., `openai` v0 → v1) using a 4-phase state machine with JSON phase checkpointing, dual-venv Docker sandboxing, Tarjan SCC topological batching, `libcst` codemods, and bounded self-healing.

## Architecture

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

## Quickstart

```bash
# 1. Build the dual-venv Docker sandbox image
docker build -t api-migration-sandbox:latest sandbox/

# 2. Install host CLI dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 3. Export your OpenRouter API key
export OPENROUTER_API_KEY="your-key-here"

# 4. Run the full 4-phase migration pipeline
python -m src.main

# Resume from any checkpoint phase (0..4)
python -m src.main --from-phase 4

# Run agent unit & integration tests
python -m unittest discover -s tests -v
```
