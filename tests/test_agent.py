"""Unit and integration tests for Hybrid API Migration Agent."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock

from src.llm import LLMResponse
from src.phase2_impact import compute_cycle_safe_batches
from src.phase3_patcher import apply_narrow_codemod, apply_search_replace_patch
from src.phase4_verify import compute_error_hash, parse_pytest_coverage, parse_pytest_failures, run_phase4
from src.state import AgentState, FileBatch, MigrationRule


class TestHybridPatcher(unittest.TestCase):
    def test_tier1_libcst_direct_rename(self):
        src = "import openai\n\ndef ver():\n    return openai.version.VERSION\n"
        ok, out = apply_narrow_codemod(src, {"openai.version.VERSION": "openai.__version__"})
        self.assertTrue(ok)
        self.assertIn("openai.__version__", out)
        self.assertNotIn("openai.version.VERSION", out)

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


if __name__ == "__main__":
    unittest.main()
