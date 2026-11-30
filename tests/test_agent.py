"""Unit and integration tests for Hybrid API Migration Agent."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.llm import LLMResponse, LLMRouter
from src.phase2_impact import (
    analyze_file,
    build_dependency_graph,
    compute_cycle_safe_batches,
    run_pyright_oracle,
)
from src.phase1_rules import extract_rules_from_changelog, ground_rules_against_sdk
from src.phase3_patcher import apply_narrow_codemod, apply_search_replace_patch, patch_file, run_phase3
from src.report import compute_scorecard, render_audit_report
from src.sandbox import DockerSandbox, capture_baseline
from src.phase4_verify import compute_error_hash, parse_pytest_coverage, parse_pytest_failures, run_phase4
from src.state import (
    AgentState,
    CallSite,
    FileBatch,
    FileContext,
    MigrationRule,
    load_checkpoint_for_repo,
    save_checkpoint,
)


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


class TestPhase3TypeGate(unittest.TestCase):
    def test_invalid_pyright_json_does_not_pass_type_gate(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "module.py").write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app/module.py"])],
            )

            updated = run_phase3(
                state,
                exec_fn=lambda cmd: (
                    1,
                    '{"generalDiagnostics": [{"severity": "error", "file": "/workspace/app/module.py", '
                    '"range": {"start": {"line": 0}}, "message": "type error"}]}\n'
                    'pyright stderr: {"not": "json"}',
                ),
                router=MagicMock(complete=MagicMock(return_value=LLMResponse(
                    content="No applicable changes.",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ))),
                base_dir=td,
            )

            self.assertEqual(updated.batches[0].status, "patched")
            self.assertTrue(updated.batches[0].review_reasons)


class TestPhase3FullFileFallback(unittest.TestCase):
    def test_python_code_block_does_not_replace_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            target = repo / "app" / "module.py"
            target.parent.mkdir(parents=True)
            original = "def keep_me():\n    return 1\n"
            target.write_text(original, encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app/module.py"])],
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="```python\ndef replacement():\n    pass\n```",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            patch_file(
                "app/module.py",
                repo,
                FileContext(file_path="app/module.py", imports=[], module_globals=[], call_sites=[]),
                state,
                router,
            )

            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertTrue(state.batches[0].review_reasons)


class TestPhase3SyntaxFailures(unittest.TestCase):
    def test_syntax_error_fails_only_its_batch_and_preserves_file(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "app").mkdir(parents=True)
            for name in ("broken.py", "valid.py"):
                (repo / "app" / name).write_text("import openai\nvalue = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                file_contexts={
                    f"app/{name}": FileContext(
                        file_path=f"app/{name}",
                        imports=["import openai"],
                        module_globals=["value = 1"],
                        call_sites=[],
                    )
                    for name in ("broken.py", "valid.py")
                },
                batches=[
                    FileBatch(batch_id=1, files=["app/broken.py"]),
                    FileBatch(batch_id=2, files=["app/valid.py"]),
                ],
            )
            router = MagicMock()
            router.complete.side_effect = [
                LLMResponse(
                    content="<<<<<<< SEARCH\nvalue = 1\n=======\nvalue = (\n>>>>>>> REPLACE",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
                LLMResponse(
                    content="<<<<<<< SEARCH\nvalue = 1\n=======\nvalue = 2\n>>>>>>> REPLACE",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
            ]

            updated = run_phase3(
                state,
                exec_fn=lambda cmd: (0, '{"generalDiagnostics": []}'),
                router=router,
                base_dir=td,
            )

            self.assertEqual(
                (repo / "app" / "broken.py").read_text(encoding="utf-8"),
                "import openai\nvalue = 1\n",
            )
            self.assertEqual(updated.batches[0].status, "failed")
            self.assertTrue(updated.batches[0].review_reasons)
            self.assertEqual(updated.batches[1].status, "type_checked")


class TestPhase3Determinism(unittest.TestCase):
    def test_non_deterministic_matched_rule_forces_llm_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            target = repo / "app" / "module.py"
            target.parent.mkdir(parents=True)
            target.write_text("import openai\nvalue = openai.old()\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                rules=[
                    MigrationRule(
                        rule_id="det",
                        target_symbol="openai.old",
                        replacement_symbol="openai.new",
                        change_type="rename",
                        old_pattern="openai.old",
                        new_pattern="openai.new",
                        notes="",
                        is_deterministic=True,
                    ),
                    MigrationRule(
                        rule_id="non-det",
                        target_symbol="openai.old",
                        change_type="signature_change",
                        old_pattern="openai.old",
                        new_pattern="",
                        notes="",
                    ),
                ],
            )
            ctx = FileContext(
                file_path="app/module.py",
                imports=["import openai"],
                module_globals=[],
                call_sites=[
                    CallSite(
                        file_path="app/module.py",
                        symbol="openai.old",
                        enclosing_scope="module",
                        start_line=2,
                        end_line=2,
                        source_snippet="openai.old()",
                        matched_rule_ids=["det", "non-det"],
                    )
                ],
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            method, _ = patch_file("app/module.py", repo, ctx, state, router)

            self.assertEqual(method, "hybrid")
            router.complete.assert_called_once()


class TestPhase3RetryContext(unittest.TestCase):
    def test_retry_uses_source_context_and_applies_all_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            target = repo / "app" / "module.py"
            target.parent.mkdir(parents=True)
            source = "def calculate():\n    value = 1\n    return value\n"
            target.write_text(source, encoding="utf-8")
            router = MagicMock()
            router.complete.side_effect = [
                LLMResponse(
                    content="<<<<<<< SEARCH\nmissing = 1\n=======\nmissing = 2\n>>>>>>> REPLACE",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
                LLMResponse(
                    content=(
                        "<<<<<<< SEARCH\n    value = 1\n=======\n    value = 2\n>>>>>>> REPLACE\n"
                        "<<<<<<< SEARCH\n    return value\n=======\n    return value + 1\n>>>>>>> REPLACE"
                    ),
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
            ]

            patch_file(
                "app/module.py",
                repo,
                FileContext(file_path="app/module.py", imports=[], module_globals=[], call_sites=[]),
                AgentState(repo_path="repo", target_sdk="openai>=1.0.0"),
                router,
            )

            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "def calculate():\n    value = 2\n    return value + 1\n",
            )
            retry_prompt = router.complete.call_args_list[1].kwargs["prompt"]
            self.assertIn(source, retry_prompt)


class TestPhase3SkipIrrelevant(unittest.TestCase):
    def test_module_globals_without_sdk_import_are_not_sent_to_llm(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            target = repo / "app" / "module.py"
            target.parent.mkdir(parents=True)
            target.write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                file_contexts={
                    "app/module.py": FileContext(
                        file_path="app/module.py",
                        imports=["import os"],
                        module_globals=["value = 1"],
                        call_sites=[],
                    )
                },
                batches=[FileBatch(batch_id=1, files=["app/module.py"])],
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No migration required",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            run_phase3(state, router=router, base_dir=td)

            router.complete.assert_not_called()


class TestPhase2SymbolMatching(unittest.TestCase):
    def test_symbol_match_respects_dotted_boundaries_and_aliases(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "module.py"
            rule = MigrationRule(
                rule_id="api-key",
                target_symbol="openai.api_key",
                change_type="removed",
                old_pattern="openai.api_key",
                new_pattern="",
                notes="",
            )

            path.write_text('openai.api_key_backup = "secret"\n', encoding="utf-8")
            unmatched = analyze_file(path, "app/module.py", [rule], [])
            self.assertEqual(unmatched.call_sites, [])

            path.write_text('import openai as sdk\nsdk.api_key = "secret"\n', encoding="utf-8")
            aliased = analyze_file(path, "app/module.py", [rule], [])
            self.assertTrue(aliased.call_sites)


class TestPhase2ResponseSubscripts(unittest.TestCase):
    def test_return_shape_subscripts_attach_inside_sdk_call_scope(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "module.py"
            path.write_text(
                "import openai\n"
                "def fetch():\n"
                "    response = openai.ChatCompletion.create()\n"
                "    return response['choices'][0]['message']['content']\n",
                encoding="utf-8",
            )
            rule = MigrationRule(
                rule_id="response-shape",
                target_symbol="openai.ChatCompletion.create",
                change_type="return_type_change",
                old_pattern="response['choices'][0]['message']['content']",
                new_pattern="response.choices[0].message.content",
                notes="",
            )

            context = analyze_file(path, "app/module.py", [rule], [])

            self.assertTrue(any("choices" in site.symbol for site in context.call_sites))


class TestPhase2DependencyGraph(unittest.TestCase):
    def test_dependency_graph_handles_import_forms_and_dotted_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files = {
                "app/__init__.py": "",
                "app/main.py": (
                    "import a, b\n"
                    "from app import services\n"
                    "from . import utils\n"
                    "from .pkg.mod import func\n"
                    "import foo.app.bar\n"
                ),
                "app/a.py": "",
                "app/b.py": "",
                "app/services.py": "",
                "app/utils.py": "",
                "app/pkg/__init__.py": "",
                "app/pkg/mod.py": "",
                "app/pkg/consumer.py": "from . import mod\nfrom .mod import func\n",
                "app/foo/bar.py": "",
                "app/foo/app/bar.py": "",
            }
            for file_name, contents in files.items():
                file_path = root / file_name
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(contents, encoding="utf-8")

            graph = build_dependency_graph(root, [name for name in files if name.endswith(".py")])
            expected_edges = {
                ("app/main.py", "app/a.py"),
                ("app/main.py", "app/b.py"),
                ("app/main.py", "app/services.py"),
                ("app/main.py", "app/utils.py"),
                ("app/main.py", "app/pkg/mod.py"),
                ("app/main.py", "app/foo/app/bar.py"),
                ("app/pkg/consumer.py", "app/pkg/mod.py"),
            }

            self.assertTrue(expected_edges.issubset(set(graph.edges)))


class TestPhase1RuleGrounding(unittest.TestCase):
    def test_unverified_replacement_is_not_deterministic(self):
        rule = MigrationRule(
            rule_id="rename",
            target_symbol="openai.old",
            replacement_symbol="openai.new",
            change_type="rename",
            old_pattern="openai.old",
            new_pattern="openai.new",
            notes="",
            is_deterministic=True,
        )

        grounded = ground_rules_against_sdk(
            [rule],
            exec_fn=lambda cmd: (0, '{"rename": {"verified": false}}'),
        )

        self.assertFalse(grounded[0].verified_against_sdk)
        self.assertFalse(grounded[0].is_deterministic)

    def test_rule_parser_strips_fences_and_skips_invalid_rules(self):
        router = MagicMock()
        router.complete.return_value = LLMResponse(
            content=(
                '```JSON\n{"rules": ['
                '{"rule_id": "valid", "target_symbol": "openai.old", '
                '"change_type": "rename", "replacement_symbol": "openai.new"},'
                '{"target_symbol": "openai.missing_id", "change_type": "rename"},'
                '{"rule_id": "bad_type", "target_symbol": "openai.bad", "change_type": "unknown"}'
                ']}\n```'
            ),
            tokens_in=1,
            tokens_out=1,
            cost_usd=0.0,
            model="test",
        )

        with self.assertLogs("src.phase1_rules", level="WARNING") as logs:
            rules = extract_rules_from_changelog("changelog", "openai>=1.0.0", router=router)

        self.assertEqual([rule.rule_id for rule in rules], ["valid"])
        self.assertEqual(len(logs.output), 2)


class TestDockerSandboxFallback(unittest.TestCase):
    def test_new_environment_pins_openai_one_x(self):
        dockerfile = (Path(__file__).parents[1] / "sandbox" / "Dockerfile").read_text(
            encoding="utf-8"
        )
        self.assertRegex(
            dockerfile,
            r'/opt/venv-new/bin/pip install[^\n]*"openai==1\.\d+\.\d+"',
        )
    def test_local_fallback_maps_paths_and_logs_start_failure(self):
        with tempfile.TemporaryDirectory() as td:
            sandbox = DockerSandbox(td, auto_start=False)
            with self.assertLogs("src.sandbox", level="ERROR") as logs:
                with patch("src.sandbox.docker.from_env", side_effect=RuntimeError("image not built")):
                    sandbox.start()

            run_result = MagicMock(returncode=0, stdout="", stderr="")
            with patch("src.sandbox.shutil.which", return_value="/usr/bin/python"):
                with patch("src.sandbox.subprocess.run", return_value=run_result) as run:
                    sandbox.exec(
                        ["/opt/venv-new/bin/python", "-c", "print('/workspace/example.py')"],
                        workdir="/workspace/app",
                    )

            self.assertIn("image not built", logs.output[0])
            self.assertEqual(
                run.call_args.args[0],
                ["/usr/bin/python", "-c", f"print('{td}/example.py')"],
            )
            self.assertEqual(run.call_args.kwargs["cwd"], f"{td}/app")


class TestLLMUsageReporting(unittest.TestCase):
    def test_openrouter_usage_is_requested(self):
        response = MagicMock(
            status_code=200,
            json=MagicMock(return_value={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "cost": 0.01},
            }),
        )

        with patch("src.llm.requests.post", return_value=response) as post:
            result = LLMRouter(api_key="test").complete("prompt")

        self.assertEqual(result.cost_usd, 0.01)
        self.assertEqual(post.call_args.kwargs["json"]["usage"], {"include": True})

    def test_non_retryable_http_errors_are_not_retried(self):
        response = MagicMock(status_code=401, text="unauthorized")
        with patch("src.llm.requests.post", return_value=response) as post:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                LLMRouter(api_key="test").complete("prompt", max_retries=3)

        self.assertEqual(post.call_count, 1)

    def test_rate_limit_retry_after_is_respected(self):
        limited = MagicMock(status_code=429, text="rate limited", headers={"Retry-After": "7"})
        success = MagicMock(
            status_code=200,
            json=MagicMock(return_value={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0},
            }),
        )
        with patch("src.llm.requests.post", side_effect=[limited, success]) as post:
            with patch("src.llm.time.sleep") as sleep:
                LLMRouter(api_key="test").complete("prompt", max_retries=2)

        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(7.0)


class TestBaselineTag(unittest.TestCase):
    def test_baseline_git_errors_are_logged(self):
        state = AgentState(repo_path="repo", target_sdk="openai>=1.0.0")
        with patch("src.sandbox.subprocess.run", side_effect=RuntimeError("git unavailable")):
            with self.assertLogs("src.sandbox", level="ERROR") as logs:
                returned = capture_baseline(
                    state,
                    exec_fn=lambda cmd: (0, ""),
                    repo_root=Path("/repo"),
                )

        self.assertIs(returned, state)
        self.assertIn("git unavailable", logs.output[0])

    def test_existing_baseline_tag_is_not_moved(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            source = repo / "app.py"
            source.write_text("version = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            baseline_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()
            subprocess.run(["git", "tag", "pre-migration-baseline"], cwd=repo, check=True)
            source.write_text("version = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "migration"], cwd=repo, check=True, capture_output=True)

            with self.assertLogs("src.sandbox", level="WARNING") as logs:
                capture_baseline(
                    AgentState(repo_path=td, target_sdk="openai>=1.0.0"),
                    exec_fn=lambda cmd: (0, ""),
                    repo_root=repo,
                )

            tag_commit = subprocess.check_output(
                ["git", "rev-parse", "pre-migration-baseline"],
                cwd=repo,
                text=True,
            ).strip()
            self.assertEqual(tag_commit, baseline_commit)
            self.assertIn("already exists", logs.output[0])


class TestReportScorecard(unittest.TestCase):
    def test_scorecard_counts_changed_files_and_excludes_unpatched_passes(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            for name in ("codemod.py", "llm.py", "unpatched.py"):
                (repo / name).write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "tag", "pre-migration-baseline"], cwd=repo, check=True, capture_output=True)
            (repo / "codemod.py").write_text("value = 2\n", encoding="utf-8")
            state = AgentState(
                repo_path=td,
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(batch_id=1, files=["codemod.py"], status="verified", patch_method="codemod"),
                    FileBatch(batch_id=2, files=["llm.py"], status="verified", patch_method="llm"),
                    FileBatch(batch_id=3, files=["unpatched.py"], status="verified", patch_method=None),
                ],
            )

            scorecard = compute_scorecard(state, 1.0)

            self.assertEqual(scorecard["files_migrated"], 1)
            self.assertEqual(scorecard["pass_at_1"], 2)
            self.assertEqual(scorecard["codemod_count"], 1)
            self.assertEqual(scorecard["llm_count"], 1)

    def test_audit_report_escapes_pipes_and_uses_longer_diff_fence(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            source = repo / "module.py"
            source.write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "tag", "pre-migration-baseline"], cwd=repo, check=True, capture_output=True)
            source.write_text('value = "```"\n', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "migration"], cwd=repo, check=True, capture_output=True)
            state = AgentState(
                repo_path=str(repo),
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(
                        batch_id=1,
                        files=["module.py"],
                        status="verified",
                        patch_method="llm",
                        review_reasons=["review | this"],
                    )
                ],
            )

            report = render_audit_report(
                state,
                base_dir=base,
                template_dir=Path(__file__).resolve().parent.parent / "templates",
            )

            self.assertIn("review \\| this", report)
            self.assertIn("\n````diff\n", report)
            self.assertTrue(report.endswith("````"))


class TestCheckpointResume(unittest.TestCase):
    def test_resume_refuses_changed_repository_files(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            source = repo / "app.py"
            source.write_text("version = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            state = AgentState(repo_path="repo", target_sdk="openai>=1.0.0")

            checkpoint = save_checkpoint(state, 0, base_dir=base)
            self.assertEqual(checkpoint.name, "state_phase0.json")
            self.assertEqual(load_checkpoint_for_repo(0, "repo", base_dir=base).repo_path, "repo")

            source.write_text("version = 2\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "working tree"):
                load_checkpoint_for_repo(0, "repo", base_dir=base)

    def test_repo_scoped_loader_reads_legacy_checkpoint_location(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            checkpoint = save_checkpoint(
                AgentState(repo_path="repo", target_sdk="openai>=1.0.0"),
                0,
                base_dir=base,
            )
            legacy_checkpoint = base / ".agent_cache" / "state_phase0.json"
            legacy_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint, legacy_checkpoint)
            checkpoint.unlink()

            loaded = load_checkpoint_for_repo(0, "repo", base_dir=base)

            self.assertEqual(loaded.repo_path, "repo")

    def test_checkpoints_are_namespaced_per_repository(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            checkpoints = []
            for name in ("repo_a", "repo_b"):
                repo = base / name
                repo.mkdir()
                (repo / "app.py").write_text(f"value = '{name}'\n", encoding="utf-8")
                subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
                subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
                subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
                subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
                subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
                checkpoints.append(
                    save_checkpoint(
                        AgentState(repo_path=name, target_sdk="openai>=1.0.0"),
                        0,
                        base_dir=base,
                    )
                )

            self.assertNotEqual(checkpoints[0].parent, checkpoints[1].parent)
            self.assertEqual(checkpoints[0].name, checkpoints[1].name)


class TestGitSafety(unittest.TestCase):
    def test_baseline_does_not_initialize_nested_repository(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "nested" / "repo"
            target.mkdir(parents=True)
            (root / "README.md").write_text("root\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "root"], cwd=root, check=True, capture_output=True)

            capture_baseline(
                AgentState(repo_path=str(target), target_sdk="openai>=1.0.0"),
                exec_fn=lambda cmd: (0, ""),
                repo_root=target,
            )

            self.assertFalse((target / ".git").exists())

    def test_phase3_does_not_auto_commit_without_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            source = repo / "app.py"
            source.write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            original_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            source.write_text("value = 2\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app.py"])],
            )

            run_phase3(
                state,
                exec_fn=lambda cmd: (0, '{"generalDiagnostics": []}'),
                router=MagicMock(),
                base_dir=base,
            )

            current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            self.assertEqual(current_commit, original_commit)
            self.assertNotEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True), "")

    def test_type_check_failure_is_committed_as_wip_when_opted_in(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            source = repo / "app.py"
            source.write_text("value = 1\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
            source.write_text("value = 2\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app.py"])],
            )
            pyright_error = (
                '{"generalDiagnostics": [{"severity": "error", "file": "/workspace/app.py", '
                '"range": {"start": {"line": 0}}, "message": "type error"}]}'
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            with patch.dict("os.environ", {"CODELIFT_AUTO_COMMIT": "1"}):
                updated = run_phase3(
                    state,
                    exec_fn=lambda cmd: (1, pyright_error),
                    router=router,
                    base_dir=base,
                )

            commit_subject = subprocess.check_output(
                ["git", "log", "-1", "--format=%s"],
                cwd=repo,
                text=True,
            ).strip()
            self.assertTrue(commit_subject.startswith("wip:"))
            self.assertTrue(any("type gate" in reason.lower() for reason in updated.batches[0].review_reasons))


class TestPhase2PyrightOracle(unittest.TestCase):
    def test_pyright_diagnostics_parse_before_stderr(self):
        output = (
            '{"generalDiagnostics": [{"file": "/workspace/app/module.py", '
            '"severity": "error", "message": "type error"}]}\n'
            'pyright stderr: {"not": "pyright output"}'
        )

        diagnostics = run_pyright_oracle("repo", exec_fn=lambda cmd: (1, output))

        self.assertEqual(len(diagnostics["app/module.py"]), 1)

    def test_invalid_pyright_output_is_logged(self):
        with self.assertLogs("src.phase2_impact", level="WARNING") as logs:
            diagnostics = run_pyright_oracle("repo", exec_fn=lambda cmd: (1, "not json"))

        self.assertEqual(diagnostics, {})
        self.assertIn("did not contain JSON", logs.output[0])


class TestPhase4TypeGate(unittest.TestCase):
    def test_passing_tests_only_verify_type_checked_batches(self):
        with tempfile.TemporaryDirectory() as td:
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(batch_id=1, files=["app/checked.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/unchecked.py"], status="patched"),
                ],
            )

            updated = run_phase4(
                state,
                exec_fn=lambda cmd: (0, "Name Stmts Miss Cover\napp/checked.py 1 0 100%\n"),
                router=MagicMock(),
                base_dir=td,
            )

            self.assertEqual(updated.batches[0].status, "verified")
            self.assertEqual(updated.batches[1].status, "patched")
            self.assertTrue(any("type gate" in reason for reason in updated.batches[1].review_reasons))


class TestPhase4TracebackTargeting(unittest.TestCase):
    def test_deepest_app_frame_is_selected_for_relative_and_workspace_paths(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "app" / "core").mkdir(parents=True)
            (repo / "app" / "services.py").write_text("value = 1\n", encoding="utf-8")
            (repo / "app" / "core" / "client.py").write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(batch_id=1, files=["app/services.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/core/client.py"], status="type_checked"),
                ],
            )
            output = (
                'File "/workspace/app/services.py", line 1\n'
                'File "app/core/client.py", line 1\n'
                "FAILED tests/test_services.py::test_error\n"
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            run_phase4(
                state,
                exec_fn=lambda cmd: (1, output),
                router=router,
                base_dir=td,
            )

            prompt = router.complete.call_args.kwargs["prompt"]
            self.assertIn("Caller Source (app/core/client.py):", prompt)

    def test_imported_sdk_callee_is_selected_instead_of_hardcoded_file(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "services.py").write_text("from app import gateway\n", encoding="utf-8")
            (repo / "app" / "gateway.py").write_text(
                "import openai\nopenai.ChatCompletion.create()\n",
                encoding="utf-8",
            )
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                file_contexts={
                    "app/services.py": FileContext(
                        file_path="app/services.py",
                        imports=["from app import gateway"],
                        module_globals=[],
                        call_sites=[],
                    ),
                    "app/gateway.py": FileContext(
                        file_path="app/gateway.py",
                        imports=["import openai"],
                        module_globals=[],
                        call_sites=[
                            CallSite(
                                file_path="app/gateway.py",
                                symbol="openai.ChatCompletion.create",
                                enclosing_scope="<module>",
                                start_line=2,
                                end_line=2,
                                source_snippet="openai.ChatCompletion.create()",
                                matched_rule_ids=["sdk-call"],
                            )
                        ],
                    ),
                },
                batches=[
                    FileBatch(batch_id=1, files=["app/services.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/gateway.py"], status="type_checked"),
                ],
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            run_phase4(
                state,
                exec_fn=lambda cmd: (
                    1,
                    'File "app/services.py", line 1\nFAILED tests/test_services.py::test_error\n',
                ),
                router=router,
                base_dir=td,
            )

            self.assertIn("Callee Source (app/gateway.py):", router.complete.call_args.kwargs["prompt"])

    def test_patch_matching_both_files_is_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "app").mkdir(parents=True)
            shared = "def shared():\n    return 1\n"
            (repo / "app" / "services.py").write_text(
                "from app import gateway\n\n" + shared,
                encoding="utf-8",
            )
            (repo / "app" / "gateway.py").write_text(
                "import openai\nopenai.ChatCompletion.create()\n\n" + shared,
                encoding="utf-8",
            )
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                file_contexts={
                    "app/services.py": FileContext(
                        file_path="app/services.py",
                        imports=["from app import gateway"],
                        module_globals=[],
                        call_sites=[],
                    ),
                    "app/gateway.py": FileContext(
                        file_path="app/gateway.py",
                        imports=["import openai"],
                        module_globals=[],
                        call_sites=[
                            CallSite(
                                file_path="app/gateway.py",
                                symbol="openai.ChatCompletion.create",
                                enclosing_scope="<module>",
                                start_line=2,
                                end_line=2,
                                source_snippet="openai.ChatCompletion.create()",
                                matched_rule_ids=["sdk-call"],
                            )
                        ],
                    ),
                },
                batches=[
                    FileBatch(batch_id=1, files=["app/services.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/gateway.py"], status="type_checked"),
                ],
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content=(
                    "<<<<<<< SEARCH\n"
                    "def shared():\n    return 1\n"
                    "=======\n"
                    "def shared():\n    return 2\n"
                    ">>>>>>> REPLACE"
                ),
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            run_phase4(
                state,
                exec_fn=lambda cmd: (
                    1,
                    'File "app/services.py", line 1\nFAILED tests/test_services.py::test_error\n',
                ),
                router=router,
                base_dir=td,
            )

            self.assertIn("return 1", (repo / "app" / "services.py").read_text(encoding="utf-8"))
            self.assertIn("return 1", (repo / "app" / "gateway.py").read_text(encoding="utf-8"))
            self.assertTrue(any("ambiguous" in reason.lower() for reason in state.batches[0].review_reasons))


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
                batches=[FileBatch(batch_id=1, files=["app/services.py"], status="type_checked", patch_method="llm")],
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

    def test_same_count_different_failures_roll_back_patch(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            target = repo / "app" / "services.py"
            target.write_text("def f():\n    return 'bad'\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app/services.py"], status="type_checked")],
            )
            outputs = iter([
                (1, 'File "/workspace/app/services.py", line 2\nFAILED tests/test_a.py::test_one\n'),
                (1, 'File "/workspace/app/services.py", line 2\nFAILED tests/test_b.py::test_two\n'),
                (0, "All tests passed\n"),
            ])
            router = MagicMock()
            router.complete.side_effect = [
                LLMResponse(
                    content="<<<<<<< SEARCH\n    return 'bad'\n=======\n    return 'worse'\n>>>>>>> REPLACE",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
                LLMResponse(
                    content="<<<<<<< SEARCH\n    return 'bad'\n=======\n    return 'fixed'\n>>>>>>> REPLACE",
                    tokens_in=1,
                    tokens_out=1,
                    cost_usd=0.0,
                    model="test",
                ),
            ]

            run_phase4(
                state,
                exec_fn=lambda cmd: next(outputs),
                router=router,
                base_dir=base,
            )

            self.assertIn("return 'fixed'", target.read_text(encoding="utf-8"))
            self.assertTrue(
                any("Rollback triggered" in reason for reason in state.batches[0].review_reasons)
            )

    def test_repeated_error_hash_is_shared_across_batches(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            for name in ("a.py", "b.py"):
                (repo / "app" / name).write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(batch_id=1, files=["app/a.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/b.py"], status="type_checked"),
                ],
            )
            outputs = iter([
                (1, 'File "app/a.py", line 1\nFAILED tests/test_a.py::test_a\n'),
                (1, 'File "app/b.py", line 1\nFAILED tests/test_b.py::test_b\n'),
                (1, 'File "app/b.py", line 1\nFAILED tests/test_b.py::test_b\n'),
            ])
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            with patch("src.phase4_verify.compute_error_hash", return_value="same-error"):
                run_phase4(
                    state,
                    exec_fn=lambda cmd: next(outputs),
                    router=router,
                    base_dir=base,
                )

            self.assertEqual(router.complete.call_count, 1)

    def test_only_batches_in_failing_traceback_are_failed(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            for name in ("a.py", "b.py"):
                (repo / "app" / name).write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[
                    FileBatch(batch_id=1, files=["app/a.py"], status="type_checked"),
                    FileBatch(batch_id=2, files=["app/b.py"], status="type_checked"),
                ],
            )
            failing_output = 'File "app/a.py", line 1\nFAILED tests/test_a.py::test_a\n'
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            updated = run_phase4(
                state,
                exec_fn=lambda cmd: (1, failing_output),
                router=router,
                base_dir=base,
            )

            self.assertEqual(updated.batches[0].status, "failed")
            self.assertEqual(updated.batches[1].status, "type_checked")
            self.assertEqual(updated.batches[1].confidence, "NEEDS REVIEW")

    def test_self_healing_prompt_truncates_long_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "app").mkdir(parents=True)
            (repo / "app" / "module.py").write_text("value = 1\n", encoding="utf-8")
            state = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                batches=[FileBatch(batch_id=1, files=["app/module.py"], status="type_checked")],
            )
            long_output = (
                "____________________________ test_long ____________________________\n"
                + "\n".join(f"trace-line-{index}" for index in range(100))
                + "\nFAILED tests/test_long.py::test_long\n"
            )
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content="No patch",
                tokens_in=1,
                tokens_out=1,
                cost_usd=0.0,
                model="test",
            )

            run_phase4(
                state,
                exec_fn=lambda cmd: (1, long_output),
                router=router,
                base_dir=base,
            )

            prompt = router.complete.call_args.kwargs["prompt"]
            self.assertNotIn("trace-line-0\n", prompt)
            self.assertIn("trace-line-99", prompt)

    def test_phase4_handles_failing_tests_without_batches(self):
        with tempfile.TemporaryDirectory() as td:
            state = AgentState(repo_path="repo", target_sdk="openai>=1.0.0")

            updated = run_phase4(
                state,
                exec_fn=lambda cmd: (
                    1,
                    'FAILED tests/test_app.py::test_error\n',
                ),
                router=MagicMock(),
                base_dir=td,
            )

            self.assertEqual(updated.batches, [])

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
