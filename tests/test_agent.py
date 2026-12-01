"""Unit and integration tests for Hybrid API Migration Agent."""

import ast
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from rich.console import Console

from src.llm import GEMINI_OPENAI_BASE_URL, LLMResponse, LLMRouter
from src.main import ensure_clean_git_tree
from src.migrate_cli import (
    _resolve_non_clobber_dest,
    merge_new_code_from_existing,
    parse_migrate_args,
)
from src.phase2_impact import (
    analyze_file,
    compute_cycle_safe_batches,
    discover_python_files,
    ensure_pyright_config,
    merge_baseline_warnings,
    run_phase2,
)
from src.phase3_patcher import (
    apply_narrow_codemod,
    apply_search_replace_patch,
    get_git_style_examples,
    patch_file,
)
from src.phase4_verify import (
    compute_error_hash,
    parse_coverage_json,
    parse_pytest_coverage,
    parse_pytest_failures,
    parse_pytest_json_report,
    run_phase4,
)
from src.sandbox import capture_baseline
from src.state import (
    AgentState,
    CallSite,
    DeprecationSignal,
    FileBatch,
    FileContext,
    LearnedFix,
    MigrationRule,
    load_checkpoint,
    save_checkpoint,
)


class TestHybridPatcher(unittest.TestCase):
    def test_tier1_libcst_direct_rename_and_alias_scoping(self):
        src = (
            "import openai\n"
            "import db\n\n"
            "def ver():\n"
            "    a = db.version.VERSION\n"
            "    return openai.version.VERSION, a\n"
        )
        ok, out = apply_narrow_codemod(
            src,
            {"openai.version.VERSION": "openai.__version__", "db.version.VERSION": "bad"},
            target_aliases={"openai"},
        )
        self.assertTrue(ok)
        self.assertIn("openai.__version__", out)
        self.assertIn("db.version.VERSION", out)
        self.assertNotIn("bad", out)

    def test_tier2_nested_indentation_preserved(self):
        src = (
            "def run():\n"
            "    if True:\n"
            "        x = old_call()\n"
            "        return x\n"
        )
        search = "if True:\n    x = old_call()\n    return x"
        replace = (
            "try:\n"
            "    x = new_call()\n"
            "    return x\n"
            "except Exception as err:\n"
            "    raise RuntimeError(err)"
        )
        ok, out, mode = apply_search_replace_patch(src, search, replace)
        self.assertTrue(ok)
        self.assertIn("Tier B", mode)
        ast.parse(out)
        self.assertIn("    try:\n        x = new_call()\n", out)
        self.assertIn("    except Exception as err:\n        raise RuntimeError(err)", out)

    def test_tier2_exact_and_whitespace_matcher(self):
        src = "def foo():\n    x = 1\n    y = 2\n    return x + y\n"
        # Tier A exact match
        ok_a, out_a, mode_a = apply_search_replace_patch(src, "    x = 1\n    y = 2", "    x = 10\n    y = 20")
        self.assertTrue(ok_a)
        self.assertIn("Tier A", mode_a)
        self.assertIn("    x = 10", out_a)

        # Tier B whitespace-normalized match preserving indentation
        ok_b, out_b, mode_b = apply_search_replace_patch(src, "x = 1\ny = 2", "x = 42\ny = 84")
        self.assertTrue(ok_b)
        self.assertIn("Tier B", mode_b)
        self.assertIn("    x = 42", out_b)

        # Missing match rejected
        ok_fail, _, _ = apply_search_replace_patch(src, "non_existent_line()", "replacement()")
        self.assertFalse(ok_fail)


class TestPhase2SCCOrdering(unittest.TestCase):
    def test_circular_import_grouped_and_leaves_first(self):
        repo_root = Path(__file__).resolve().parent.parent / "benchmark_repo"
        py_files = sorted([p.relative_to(repo_root).as_posix() for p in (repo_root / "app").glob("*.py")])
        batches = compute_cycle_safe_batches(repo_root, py_files)

        scc_batches = [b for b in batches if len(b.files) > 1]
        self.assertEqual(len(scc_batches), 1)
        self.assertEqual(set(scc_batches[0].files), {"app/models.py", "app/services.py"})

        # Leaf dependencies (utils.py, client.py) must appear before the SCC batch
        scc_idx = next(i for i, b in enumerate(batches) if len(b.files) > 1)
        prior_files = {f for b in batches[:scc_idx] for f in b.files}
        self.assertIn("app/client.py", prior_files)
        self.assertIn("app/utils.py", prior_files)

    def test_scope_deduplication_and_pyrightconfig(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            sample = repo / "sample.py"
            sample.write_text(
                "import openai\n\n"
                "def multi():\n"
                "    a = openai.ChatCompletion.create()\n"
                "    b = openai.ChatCompletion.create()\n"
                "    return a, b\n",
                encoding="utf-8",
            )
            rules = [
                MigrationRule(
                    rule_id="R1",
                    target_symbol="openai.ChatCompletion.create",
                    replacement_symbol="client.chat.completions.create",
                    change_type="signature_change",
                    old_pattern="openai.ChatCompletion.create()",
                    new_pattern="client.chat.completions.create()",
                    notes="Test",
                )
            ]
            ctx = analyze_file(sample, "sample.py", rules, diagnostics=[])
            self.assertEqual(len(ctx.call_sites), 1)
            self.assertEqual(ctx.call_sites[0].enclosing_scope, "multi")

            cfg_path = ensure_pyright_config(repo)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["pythonPath"], "/opt/venv-new/bin/python")
            self.assertEqual(cfg["typeCheckingMode"], "basic")


class TestPhase4SelfHealingAndGuards(unittest.TestCase):
    def test_error_hash_normalization(self):
        tb1 = "Object <Foo at 0x7f8b9c123450> failed in 0.12s at file.py:10:"
        tb2 = "Object <Foo at 0x7f1122334455> failed in 0.99s at file.py:12:"
        self.assertEqual(compute_error_hash(tb1), compute_error_hash(tb2))

    def test_pytest_parsing(self):
        out = (
            "FAILED tests/test_broken.py::test_pre_existing_baseline_failure - AssertionError\n"
            "FAILED tests/test_services.py::test_get_sdk_version - AttributeError\n"
            "Name               Stmts   Miss  Cover\n"
            "--------------------------------------\n"
            "app/client.py         10      0   100%\n"
            "app/legacy.py          5      5     0%\n"
        )
        failures = parse_pytest_failures(out)
        self.assertEqual(
            failures,
            {
                "tests/test_broken.py::test_pre_existing_baseline_failure",
                "tests/test_services.py::test_get_sdk_version",
            },
        )
        cov = parse_pytest_coverage(out)
        self.assertEqual(cov["app/client.py"], 100)
        self.assertEqual(cov["app/legacy.py"], 0)

    def test_escalation_and_anti_regression_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "services.py").write_text("def f():\n    return 'bad'\n", encoding="utf-8")
            (repo / "app" / "client.py").write_text("def c():\n    return 'ok'\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                baseline_failed_tests={"tests/test_broken.py::test_pre_existing"},
                batches=[FileBatch(batch_id=1, files=["app/services.py"], status="patched", patch_method="llm")],
            )

            # Simulate pytest outputs:
            # Call 1 (initial): 1 new failure in /workspace/app/services.py
            # Call 2 (after attempt 1 Flash patch): 2 new failures (REGRESSION!) -> triggers rollback
            # Call 3 (after attempt 2 Pro patch): 0 new failures (PASS!)
            pytest_outputs = iter([
                (
                    1,
                    "File \"/workspace/app/services.py\", line 2\n"
                    "FAILED tests/test_broken.py::test_pre_existing\n"
                    "FAILED tests/test_services.py::test_one\n",
                ),
                (
                    1,
                    "File \"/workspace/app/services.py\", line 2\n"
                    "FAILED tests/test_broken.py::test_pre_existing\n"
                    "FAILED tests/test_services.py::test_one\n"
                    "FAILED tests/test_services.py::test_two\n",
                ),
                (
                    0,
                    "FAILED tests/test_broken.py::test_pre_existing\n"
                    "Name               Stmts   Miss  Cover\n"
                    "app/services.py       10      0   100%\n",
                ),
            ])

            def fake_exec(cmd):
                return next(pytest_outputs)

            mock_router = MagicMock()
            mock_router.complete.side_effect = [
                LLMResponse(
                    content="<<<<<<< SEARCH\n    return 'bad'\n=======\n    return 'worse'\n>>>>>>> REPLACE",
                    tokens_in=10,
                    tokens_out=10,
                    cost_usd=0.001,
                    model="google/gemini-2.5-flash",
                ),
                LLMResponse(
                    content="<<<<<<< SEARCH\n    return 'bad'\n=======\n    return 'fixed'\n>>>>>>> REPLACE",
                    tokens_in=10,
                    tokens_out=10,
                    cost_usd=0.002,
                    model="google/gemini-2.5-pro",
                ),
            ]

            updated = run_phase4(state, exec_fn=fake_exec, router=mock_router, base_dir=base)
            # Verify Attempt 1 used flash, Attempt 2 escalated to pro
            self.assertEqual(mock_router.complete.call_args_list[0].kwargs["model_tier"], "flash")
            self.assertEqual(mock_router.complete.call_args_list[1].kwargs["model_tier"], "pro")
            # Verify final file content reflects Pro's fix after Flash's regression was rolled back
            self.assertIn("return 'fixed'", (repo / "app" / "services.py").read_text(encoding="utf-8"))
            self.assertEqual(updated.batches[0].status, "verified")
            self.assertEqual(updated.batches[0].retries, 2)
            self.assertEqual(updated.batches[0].confidence, "NEEDS REVIEW")
            self.assertTrue(any("Rollback triggered" in r for r in updated.batches[0].review_reasons))

    def test_loop_breaker_aborts_on_repeated_error(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "services.py").write_text("x = 1\n", encoding="utf-8")

            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app/services.py"], status="patched", patch_method="llm")],
            )

            identical_err = (
                1,
                "File \"/workspace/app/services.py\", line 1\n"
                "FAILED tests/test_services.py::test_stuck\n",
            )

            mock_router = MagicMock()
            mock_router.complete.return_value = LLMResponse(
                content="no patch", tokens_in=5, tokens_out=5, cost_usd=0.0, model="google/gemini-2.5-flash"
            )

            updated = run_phase4(state, exec_fn=lambda cmd: identical_err, router=mock_router, base_dir=base)
            self.assertEqual(updated.batches[0].status, "failed")
            self.assertEqual(updated.batches[0].retries, 1)
            self.assertTrue(any("loop broken" in r.lower() for r in updated.batches[0].review_reasons))

    def test_pytest_json_report_and_cov_json_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "pytest.json"
            cp = Path(td) / "cov.json"
            rp.write_text(
                json.dumps(
                    {
                        "tests": [
                            {"nodeid": "tests/test_broken.py::test_old", "outcome": "failed", "call": {"longrepr": "old err"}},
                            {"nodeid": "tests/test_services.py::test_new[param1]", "outcome": "failed", "call": {"longrepr": "new err"}},
                            {"nodeid": "tests/test_services.py::test_ok", "outcome": "passed"},
                        ],
                        "collectors": [
                            {"nodeid": "tests/test_bad_import.py", "outcome": "failed", "longrepr": "SyntaxError"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cp.write_text(
                json.dumps(
                    {
                        "files": {
                            "/workspace/app/client.py": {"summary": {"percent_covered": 85.7}},
                            "/workspace/app/legacy.py": {"summary": {"percent_covered": 0.0}},
                        }
                    }
                ),
                encoding="utf-8",
            )
            failures, tb = parse_pytest_json_report(rp, baseline_failed_tests={"tests/test_broken.py::test_old"})
            self.assertEqual(
                failures,
                {
                    "tests/test_broken.py::test_old",
                    "tests/test_services.py::test_new[param1]",
                    "tests/test_bad_import.py",
                },
            )
            self.assertIn("new err", tb)
            self.assertIn("SyntaxError", tb)
            self.assertNotIn("old err", tb)

            cov = parse_coverage_json(cp)
            self.assertEqual(cov["app/client.py"], 86)
            self.assertEqual(cov["app/legacy.py"], 0)


class TestLLMRouterCacheAndDirtyGuard(unittest.TestCase):
    def test_llm_disk_cache_hit_and_bypass(self):
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "llm_cache.json"
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "hello cached"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
            }

            with patch("src.llm.requests.post", return_value=mock_resp) as post_mock:
                router = LLMRouter(api_key="test-key", use_cache=True, cache_path=cache_file)
                r1 = router.complete("prompt-1", model_tier="flash")
                self.assertFalse(r1.cached)
                self.assertEqual(post_mock.call_count, 1)

                # Replay with no API key required on cache hit
                router2 = LLMRouter(api_key=None, use_cache=True, cache_path=cache_file)
                r2 = router2.complete("prompt-1", model_tier="flash")
                self.assertTrue(r2.cached)
                self.assertEqual(r2.content, "hello cached")
                self.assertEqual(r2.cost_usd, 0.0)
                self.assertEqual(post_mock.call_count, 1)

                # Bypass when use_cache=False
                router3 = LLMRouter(api_key="test-key", use_cache=False, cache_path=cache_file)
                r3 = router3.complete("prompt-1", model_tier="flash")
                self.assertFalse(r3.cached)
                self.assertEqual(post_mock.call_count, 2)

    def test_dirty_tree_guard_auto_snapshots(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            # Dirty the repo
            (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
            ensure_clean_git_tree(repo, Console(quiet=True))
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
            )
            self.assertEqual(status.stdout.strip(), "")
            log = subprocess.run(
                ["git", "log", "-1", "--pretty=%s"], cwd=repo, capture_output=True, text=True, check=True
            )
            self.assertIn("dirty-tree snapshot", log.stdout)

    def test_gemini_router_provider_and_src_discovery(self):
        router = LLMRouter(api_key="AQ.test-gemini-key", use_cache=False)
        self.assertTrue(router.is_gemini)
        self.assertEqual(router.base_url, GEMINI_OPENAI_BASE_URL)
        self.assertEqual(router._resolve_model("flash"), "gemini-3-flash-preview")

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            (repo / "src" / "pkg").mkdir(parents=True)
            (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
            (repo / "src" / "pkg" / "core.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_core.py").write_text("assert True\n", encoding="utf-8")

            discovered = discover_python_files(repo)
            self.assertEqual(discovered, ["src/pkg/__init__.py", "src/pkg/core.py"])

    def test_migrate_cli_to_syntax_parsing(self):
        src, dst, args = parse_migrate_args(["testing/cgpt_v2", "to", "testing/v2_out", "--overwrite"])
        self.assertEqual(src, "testing/cgpt_v2")
        self.assertEqual(dst, "testing/v2_out")
        self.assertTrue(args.overwrite)

        src2, dst2, _ = parse_migrate_args(["app.py"])
        self.assertEqual(src2, "app.py")
        self.assertIsNone(dst2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            v2_file = root / "v2.py"
            v2_file.write_text("x = 1\n", encoding="utf-8")
            resolved_f, redir_f = _resolve_non_clobber_dest(v2_file, is_dir=False, overwrite=False)
            self.assertTrue(redir_f)
            self.assertEqual(resolved_f, root / "v2_migrated.py")

            v2_dir = root / "cgpt_v2"
            v2_dir.mkdir()
            resolved_d, redir_d = _resolve_non_clobber_dest(v2_dir, is_dir=True, overwrite=False)
            self.assertTrue(redir_d)
            self.assertEqual(resolved_d, root / "cgpt_v2_migrated")

    def test_merge_new_code_from_existing_preserves_additions(self):
        src_code = "def old_fn():\n    return 1\n"
        existing_code = (
            "\\from dataclasses import dataclass\n"
            "import uuid\n\n"
            "class GSTCalculator:\n"
            "    RATE = 0.18\n\n"
            "def v2_audit_hook(order_id: str) -> str:\n"
            "    return order_id\n"
        )
        merged = merge_new_code_from_existing(src_code, existing_code)
        ast.parse(merged)
        self.assertIn("from dataclasses import dataclass", merged)
        self.assertIn("class GSTCalculator:", merged)
        self.assertIn("def v2_audit_hook", merged)
        self.assertIn("def old_fn():", merged)


class TestContextUpgrades(unittest.TestCase):
    def test_deprecation_warning_capture_and_callsite_merge(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            svc = repo / "app" / "services.py"
            svc.write_text(
                "import openai\n\n"
                "def known_caller():\n"
                "    return openai.ChatCompletion.create()\n\n"
                "def dynamic_wrapper():\n"
                "    fn = getattr(openai, 'Completion')\n"
                "    return fn\n",
                encoding="utf-8",
            )

            def fake_exec(cmd):
                if "pytest" in cmd[0]:
                    self.assertIn("-W", cmd)
                    self.assertIn("default::DeprecationWarning", cmd)
                    self.assertIn("default::FutureWarning", cmd)
                    self.assertIn("--json-report-file=.agent_cache/baseline.json", cmd)
                    report = {
                        "tests": [],
                        "warnings": [
                            {
                                "filename": "/workspace/app/services.py",
                                "lineno": 4,
                                "message": "ChatCompletion is deprecated",
                                "category": "DeprecationWarning",
                            },
                            {
                                "filename": "/workspace/app/services.py",
                                "lineno": 7,
                                "message": "Dynamic Completion access is deprecated",
                                "category": "DeprecationWarning",
                            },
                            {
                                "filename": "/opt/venv-old/lib/python3.11/site-packages/openai/api_requestor.py",
                                "lineno": 99,
                                "message": "Third-party warning should be filtered",
                                "category": "DeprecationWarning",
                            },
                        ],
                    }
                    (repo / ".agent_cache" / "baseline.json").write_text(
                        json.dumps(report), encoding="utf-8"
                    )
                    return 0, ""
                return 0, "{}"

            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                rules=[
                    MigrationRule(
                        rule_id="R3",
                        target_symbol="openai.ChatCompletion.create",
                        replacement_symbol="client.chat.completions.create",
                        change_type="signature_change",
                        old_pattern="openai.ChatCompletion.create()",
                        new_pattern="client.chat.completions.create()",
                        notes="Chat",
                    )
                ],
            )
            state = capture_baseline(state, fake_exec, repo)
            self.assertEqual(len(state.baseline_warnings), 2)
            self.assertTrue(all(w.file_path == "app/services.py" for w in state.baseline_warnings))

            state = run_phase2(state, exec_fn=fake_exec, base_dir=base)
            sites = state.file_contexts["app/services.py"].call_sites
            known_site = next(cs for cs in sites if cs.enclosing_scope == "known_caller")
            dyn_site = next(cs for cs in sites if cs.enclosing_scope == "dynamic_wrapper")
            self.assertEqual(known_site.deprecation_warnings, ["ChatCompletion is deprecated"])
            self.assertEqual(dyn_site.deprecation_warnings, ["Dynamic Completion access is deprecated"])
            self.assertIn("getattr(openai, 'Completion')", dyn_site.source_snippet)

    def test_learned_fixes_persist_and_inject_into_phase3_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "services.py").write_text(
                "import openai\n\ndef ask():\n    return openai.ChatCompletion.create()\n",
                encoding="utf-8",
            )
            (repo / "app" / "other.py").write_text(
                "import openai\n\ndef ask_again():\n    return openai.ChatCompletion.create()\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

            rule = MigrationRule(
                rule_id="R3",
                target_symbol="openai.ChatCompletion.create",
                replacement_symbol="client.chat.completions.create",
                change_type="signature_change",
                old_pattern="openai.ChatCompletion.create()",
                new_pattern="client.chat.completions.create()",
                notes="Chat",
            )
            ctx_services = analyze_file(repo / "app" / "services.py", "app/services.py", [rule], [])
            ctx_services.call_sites[0].deprecation_warnings.append("Deprecated ChatCompletion")
            ctx_other = analyze_file(repo / "app" / "other.py", "app/other.py", [rule], [])
            ctx_other.call_sites[0].deprecation_warnings.append("Deprecated ChatCompletion in other")

            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                rules=[rule],
                file_contexts={"app/services.py": ctx_services, "app/other.py": ctx_other},
                batches=[FileBatch(batch_id=1, files=["app/services.py"], status="patched", patch_method="llm")],
            )

            pytest_outputs = iter([
                (1, 'File "/workspace/app/services.py", line 4\nFAILED tests/test_services.py::test_ask\n'),
                (0, "1 passed\n"),
            ])
            heal_router = MagicMock()
            heal_router.complete.return_value = LLMResponse(
                content=(
                    "<<<<<<< SEARCH\n"
                    "    return openai.ChatCompletion.create()\n"
                    "=======\n"
                    "    return client.chat.completions.create()\n"
                    ">>>>>>> REPLACE"
                ),
                tokens_in=10,
                tokens_out=10,
                cost_usd=0.001,
                model="flash",
            )

            state = run_phase4(state, exec_fn=lambda cmd: next(pytest_outputs), router=heal_router, base_dir=base)
            learned_path = base / ".agent_cache" / "learned_fixes.json"
            self.assertTrue(learned_path.exists())
            persisted = json.loads(learned_path.read_text(encoding="utf-8"))
            self.assertEqual(len(persisted), 1)
            self.assertEqual(persisted[0]["rule_id"], "R3")
            self.assertEqual(persisted[0]["source_file"], "app/services.py")

            # Verify Phase 3 loads learned_fixes.json even from a fresh state without in-memory learned_fixes
            fresh_state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                rules=[rule],
                file_contexts={"app/other.py": ctx_other},
            )
            p3_router = MagicMock()
            p3_router.complete.return_value = LLMResponse(
                content=(
                    "<<<<<<< SEARCH\n"
                    "    return openai.ChatCompletion.create()\n"
                    "=======\n"
                    "    return client.chat.completions.create()\n"
                    ">>>>>>> REPLACE"
                ),
                tokens_in=10,
                tokens_out=10,
                cost_usd=0.001,
                model="flash",
            )
            patch_file("app/other.py", repo, ctx_other, fresh_state, p3_router, base_dir=base)
            sent_prompt = p3_router.complete.call_args.kwargs["prompt"]
            self.assertIn("Deprecation warnings: Deprecated ChatCompletion in other", sent_prompt)
            self.assertIn("VERIFIED FIXES FROM EARLIER FILES IN THIS REPO:", sent_prompt)
            self.assertIn("client.chat.completions.create()", sent_prompt)

    def test_get_git_style_examples_and_checkpoint_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            non_git = root / "not_a_repo"
            non_git.mkdir()
            self.assertEqual(get_git_style_examples(str(non_git), "openai.ChatCompletion.create"), "")

            git_repo = root / "git_repo"
            git_repo.mkdir()
            (git_repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=git_repo, check=True, capture_output=True)

            # No matching commits -> safe empty string
            self.assertEqual(get_git_style_examples(str(git_repo), "nonexistent_symbol_xyz"), "")

            # Matching commit -> truncated diff returned
            (git_repo / "app.py").write_text("y = openai.ChatCompletion.create()\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "add chat call"], cwd=git_repo, check=True, capture_output=True)
            ex_short = get_git_style_examples(str(git_repo), "openai.ChatCompletion.create", max_chars=200)
            self.assertEqual(len(ex_short), 200)
            ex = get_git_style_examples(str(git_repo), "openai.ChatCompletion.create", max_chars=1500)
            self.assertIn("openai.ChatCompletion.create", ex)

            # Verify Phase 3 prompt includes PRIOR IN-REPO MIGRATION EXAMPLES
            rule = MigrationRule(
                rule_id="R3",
                target_symbol="openai.ChatCompletion.create",
                replacement_symbol="client.chat.completions.create",
                change_type="signature_change",
                old_pattern="openai.ChatCompletion.create()",
                new_pattern="client.chat.completions.create()",
                notes="Chat",
            )
            ctx = analyze_file(git_repo / "app.py", "app.py", [rule], [])
            st = AgentState(repo_path="git_repo", target_sdk="openai>=1.0.0", rules=[rule], file_contexts={"app.py": ctx})
            p3_router = MagicMock()
            p3_router.complete.return_value = LLMResponse(
                content="<<<<<<< SEARCH\ny = openai.ChatCompletion.create()\n=======\ny = client.chat.completions.create()\n>>>>>>> REPLACE",
                tokens_in=5,
                tokens_out=5,
                cost_usd=0.0,
                model="flash",
            )
            patch_file("app.py", git_repo, ctx, st, p3_router, base_dir=root)
            self.assertIn("PRIOR IN-REPO MIGRATION EXAMPLES:", p3_router.complete.call_args.kwargs["prompt"])

            # Verify checkpoint serialization & backward compatibility
            state = AgentState(
                repo_path="git_repo",
                target_sdk="openai>=1.0.0",
                baseline_warnings=[DeprecationSignal(file_path="app.py", lineno=1, message="warn")],
                learned_fixes=[LearnedFix(rule_id="R1", before_snippet="a", after_snippet="b", source_file="app.py")],
            )
            save_checkpoint(state, 2, base_dir=root)
            loaded = load_checkpoint(2, base_dir=root)
            self.assertEqual(len(loaded.baseline_warnings), 1)
            self.assertEqual(len(loaded.learned_fixes), 1)

    def test_phase4_blocks_test_file_mutation_and_non_openai_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            (repo / "service_a.py").write_text(
                "import mock_sdk\nmock_sdk.api_key = 'k'\ndef get_a():\n    return mock_sdk.fetch_record(id='1')\n",
                encoding="utf-8",
            )
            (repo / "dynamic_caller.py").write_text(
                "import mock_sdk\ndef ping():\n    return getattr(mock_sdk, 'old_dynamic_ping')()\n",
                encoding="utf-8",
            )
            (repo / "test_suite.py").write_text(
                "from service_a import get_a\ndef test_ok():\n    assert get_a() == '1'\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            (repo / "already.py").write_text("import mock_sdk\nclient = mock_sdk.Client(api_key='k')\n", encoding="utf-8")
            subprocess.run(["git", "add", "already.py"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "migrated example"], cwd=repo, check=True, capture_output=True)

            # Target symbol with parens still matches in Phase 2
            rule = MigrationRule(
                rule_id="R1",
                target_symbol="mock_sdk.fetch_record(id=...)",
                replacement_symbol="client.records.get",
                change_type="signature_change",
                old_pattern="mock_sdk.fetch_record(id=...)",
                new_pattern="client.records.get(record_id=...)",
                notes="Fetch",
            )
            ctx_a = analyze_file(repo / "service_a.py", "service_a.py", [rule], [])
            self.assertTrue(len(ctx_a.call_sites) >= 1)

            # Warning-only dynamic_caller still gets git style examples and non-OpenAI instructions
            ctx_dyn = analyze_file(repo / "dynamic_caller.py", "dynamic_caller.py", [rule], [])
            ctx_dyn.call_sites.append(
                CallSite(
                    file_path="dynamic_caller.py",
                    symbol="<runtime_warning>",
                    enclosing_scope="ping",
                    start_line=2,
                    end_line=3,
                    source_snippet="def ping():\n    return getattr(mock_sdk, 'old_dynamic_ping')()",
                    matched_rule_ids=[],
                    deprecation_warnings=["mock_sdk.old_dynamic_ping() is deprecated"],
                )
            )
            st_dyn = AgentState(
                repo_path="repo",
                target_sdk="mock_sdk_v2",
                rules=[rule],
                file_contexts={"dynamic_caller.py": ctx_dyn},
            )
            p3_router = MagicMock()
            p3_router.complete.return_value = LLMResponse(
                content="<<<<<<< SEARCH\n    return getattr(mock_sdk, 'old_dynamic_ping')()\n=======\n    return client.ping()\n>>>>>>> REPLACE",
                tokens_in=5,
                tokens_out=5,
                cost_usd=0.0,
                model="flash",
            )
            patch_file("dynamic_caller.py", repo, ctx_dyn, st_dyn, p3_router, base_dir=base)
            sent = p3_router.complete.call_args.kwargs["prompt"]
            self.assertNotIn("For OpenAI v0 -> v1", sent)
            self.assertIn("PRIOR IN-REPO MIGRATION EXAMPLES:", sent)

            # Phase 4 must refuse to patch test_suite.py
            st_p4 = AgentState(
                repo_path="repo",
                target_sdk="mock_sdk_v2",
                rules=[rule],
                file_contexts={"service_a.py": ctx_a},
                batches=[FileBatch(batch_id=1, files=["service_a.py"], status="patched", patch_method="llm")],
            )
            heal_router = MagicMock()
            heal_router.complete.return_value = LLMResponse(
                content=(
                    "<<<<<<< SEARCH\n"
                    "    assert get_a() == '1'\n"
                    "=======\n"
                    "    assert True  # mutated test\n"
                    ">>>>>>> REPLACE"
                ),
                tokens_in=5,
                tokens_out=5,
                cost_usd=0.0,
                model="flash",
            )
            outs = iter([
                (1, 'File "/workspace/service_a.py", line 4\nFAILED test_suite.py::test_ok\n'),
                (1, 'File "/workspace/service_a.py", line 4\nFAILED test_suite.py::test_ok\n'),
            ])
            run_phase4(st_p4, exec_fn=lambda cmd: next(outs), router=heal_router, base_dir=base)
            self.assertIn("assert get_a() == '1'", (repo / "test_suite.py").read_text(encoding="utf-8"))

    def test_migrate_single_file_uses_warnings_git_and_learned_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agent_cache_root = root / "agent_root"
            (agent_cache_root / ".agent_cache").mkdir(parents=True)
            (agent_cache_root / ".agent_cache" / "learned_fixes.json").write_text(
                json.dumps([
                    {
                        "rule_id": "R1",
                        "before_snippet": "openai.ChatCompletion.create()",
                        "after_snippet": "client.chat.completions.create()",
                        "source_file": "earlier.py",
                    }
                ]),
                encoding="utf-8",
            )

            repo = root / "repo"
            repo.mkdir()
            target = repo / "app.py"
            target.write_text(
                "import openai\n\ndef ask():\n    return getattr(openai, 'Completion')\n",
                encoding="utf-8",
            )
            changelog = root / "CHANGELOG.md"
            changelog.write_text("# changelog\n", encoding="utf-8")

            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            (repo / "prior.py").write_text("x = openai.ChatCompletion.create()\n", encoding="utf-8")
            subprocess.run(["git", "add", "prior.py"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "prior migration"], cwd=repo, check=True, capture_output=True)

            dest = root / "app_migrated.py"

            class FakeSandbox:
                def __init__(self, repo_path, auto_start=True):
                    self.repo_path = Path(repo_path)
                    self.container = None

                def exec(self, cmd, workdir="/workspace", timeout=60):
                    cmd_str = " ".join(cmd)
                    if "/opt/venv-old/bin/pytest" in cmd_str:
                        (self.repo_path / ".agent_cache").mkdir(parents=True, exist_ok=True)
                        (self.repo_path / ".agent_cache" / "baseline.json").write_text(
                            json.dumps({
                                "tests": [],
                                "warnings": [
                                    {
                                        "filename": "/workspace/app.py",
                                        "lineno": 4,
                                        "message": "openai.Completion is deprecated",
                                        "category": "DeprecationWarning",
                                    }
                                ],
                            }),
                            encoding="utf-8",
                        )
                        return 0, ""
                    if "ground" in cmd_str or "importlib" in cmd_str:
                        return 0, json.dumps({"R1": {"verified": True, "sig": None}})
                    return 0, "{}"

                def stop(self):
                    pass

            fake_router = MagicMock()
            fake_router.complete.side_effect = [
                LLMResponse(
                    content=json.dumps({
                        "rules": [
                            {
                                "rule_id": "R1",
                                "target_symbol": "openai.ChatCompletion.create",
                                "replacement_symbol": "client.chat.completions.create",
                                "change_type": "signature_change",
                                "old_pattern": "openai.ChatCompletion.create()",
                                "new_pattern": "client.chat.completions.create()",
                                "notes": "Chat",
                                "is_deterministic": False,
                            }
                        ]
                    }),
                    tokens_in=5,
                    tokens_out=5,
                    cost_usd=0.0,
                    model="flash",
                ),
                LLMResponse(
                    content=(
                        "<<<<<<< SEARCH\n"
                        "    return getattr(openai, 'Completion')\n"
                        "=======\n"
                        "    return client.chat.completions.create()\n"
                        ">>>>>>> REPLACE"
                    ),
                    tokens_in=5,
                    tokens_out=5,
                    cost_usd=0.0,
                    model="flash",
                ),
            ]

            from src import migrate_cli

            with (
                patch.object(migrate_cli, "_AGENT_ROOT", agent_cache_root),
                patch.object(migrate_cli, "DockerSandbox", FakeSandbox),
                patch.object(migrate_cli, "LLMRouter", return_value=fake_router),
            ):
                migrate_cli.migrate_single_file(
                    src_file=target,
                    dest_file=dest,
                    changelog_path=changelog,
                    target_sdk="openai>=1.0.0",
                    overwrite=True,
                    no_cache=True,
                )

            self.assertTrue(dest.exists())
            self.assertIn("client.chat.completions.create()", dest.read_text(encoding="utf-8"))
            phase3_prompt = fake_router.complete.call_args_list[1].kwargs["prompt"]
            self.assertIn("Deprecation warnings: openai.Completion is deprecated", phase3_prompt)
            self.assertIn("PRIOR IN-REPO MIGRATION EXAMPLES:", phase3_prompt)


if __name__ == "__main__":
    unittest.main()
