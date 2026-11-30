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

from src.llm import LLMResponse, LLMRouter
from src.main import ensure_clean_git_tree
from src.phase2_impact import analyze_file, compute_cycle_safe_batches, ensure_pyright_config
from src.phase3_patcher import apply_narrow_codemod, apply_search_replace_patch
from src.phase4_verify import (
    compute_error_hash,
    parse_coverage_json,
    parse_pytest_coverage,
    parse_pytest_failures,
    parse_pytest_json_report,
    run_phase4,
)
from src.state import AgentState, FileBatch, MigrationRule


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


if __name__ == "__main__":
    unittest.main()
