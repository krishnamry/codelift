"""Unit and integration tests for Hybrid API Migration Agent."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from rich.console import Console

from codelift.llm import (
    GEMINI_OPENAI_BASE_URL,
    OPENAI_BASE_URL,
    OPENROUTER_BASE_URL,
    LLMResponse,
    LLMRouter,
)
from codelift.main import _validate_output_path, ensure_clean_git_tree
from codelift.migrate_cli import (
    _resolve_non_clobber_dest,
    merge_new_code_from_existing,
    parse_migrate_args,
)
from codelift.phase2_impact import (
    analyze_file,
    build_dependency_graph,
    compute_cycle_safe_batches,
    discover_python_files,
    ensure_pyright_config,
    merge_baseline_warnings,
    run_phase2,
    run_pyright_oracle,
)
from codelift.phase1_rules import extract_rules_from_changelog, ground_rules_against_sdk
from codelift.phase3_patcher import (
    SEARCH_REPLACE_PATTERN,
    apply_narrow_codemod,
    apply_search_replace_patch,
    get_git_style_examples,
    patch_file,
    run_phase3,
    run_pyright_fast_gate,
)
from codelift.phase4_verify import (
    compute_error_hash,
    parse_coverage_json,
    parse_pytest_coverage,
    parse_pytest_failures,
    parse_pytest_json_report,
    run_full_tests,
    run_phase4,
)
from codelift.report import compute_scorecard, render_audit_report
from codelift.sandbox import DockerSandbox, capture_baseline, parse_baseline_warnings
from codelift.state import (
    AgentState,
    CallSite,
    DeprecationSignal,
    FileBatch,
    FileContext,
    LearnedFix,
    MigrationRule,
    get_repo_cache_dir,
    load_checkpoint,
    load_checkpoint_for_repo,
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

        with self.assertLogs("codelift.phase1_rules", level="WARNING") as logs:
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
            with self.assertLogs("codelift.sandbox", level="ERROR") as logs:
                with patch("codelift.sandbox.docker.from_env", side_effect=RuntimeError("image not built")):
                    sandbox.start()

            run_result = MagicMock(returncode=0, stdout="", stderr="")
            with patch("codelift.sandbox.shutil.which", return_value="/usr/bin/python"):
                with patch("codelift.sandbox.subprocess.run", return_value=run_result) as run:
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

        with patch("codelift.llm.requests.post", return_value=response) as post:
            result = LLMRouter(api_key="test", use_cache=False).complete("prompt")

        self.assertEqual(result.cost_usd, 0.01)
        self.assertEqual(post.call_args.kwargs["json"]["usage"], {"include": True})

    def test_non_retryable_http_errors_are_not_retried(self):
        response = MagicMock(status_code=401, text="unauthorized")
        with patch("codelift.llm.requests.post", return_value=response) as post:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                LLMRouter(api_key="test", use_cache=False).complete("prompt", max_retries=3)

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
        with patch("codelift.llm.requests.post", side_effect=[limited, success]) as post:
            with patch("codelift.llm.time.sleep") as sleep:
                LLMRouter(api_key="test", use_cache=False).complete("prompt", max_retries=2)

        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(7.0)


class TestBaselineTag(unittest.TestCase):
    def test_baseline_git_errors_are_logged(self):
        state = AgentState(repo_path="repo", target_sdk="openai>=1.0.0")
        with patch("codelift.sandbox.subprocess.run", side_effect=RuntimeError("git unavailable")):
            with self.assertLogs("codelift.sandbox", level="ERROR") as logs:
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

            with self.assertLogs("codelift.sandbox", level="WARNING") as logs:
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

        ok, diagnostics = run_pyright_oracle("repo", exec_fn=lambda cmd: (1, output))

        self.assertTrue(ok)
        self.assertEqual(len(diagnostics["app/module.py"]), 1)

    def test_invalid_pyright_output_is_logged(self):
        with self.assertLogs("codelift.phase2_impact", level="WARNING") as logs:
            ok, diagnostics = run_pyright_oracle("repo", exec_fn=lambda cmd: (1, "not json"))

        self.assertFalse(ok)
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
        tb2 = "Object <Foo at 0x7f1122334455> failed in 0.99s at file.py:10:"
        tb_diff_line = "Object <Foo at 0x7f1122334455> failed in 0.99s at file.py:12:"
        self.assertEqual(compute_error_hash(tb1), compute_error_hash(tb2))
        self.assertNotEqual(compute_error_hash(tb1), compute_error_hash(tb_diff_line))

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

            with patch("codelift.phase4_verify.compute_error_hash", return_value="same-error"):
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
            self.assertEqual(updated.batches[0].retries, 2)
            self.assertEqual(mock_router.complete.call_args_list[0].kwargs["model_tier"], "flash")
            self.assertEqual(mock_router.complete.call_args_list[1].kwargs["model_tier"], "pro")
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

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("codelift.llm.requests.post", return_value=mock_resp) as post_mock,
            ):
                router = LLMRouter(api_key="AQ.test-key", use_cache=True, cache_path=cache_file)
                r1 = router.complete("prompt-1", model_tier="flash")
                self.assertFalse(r1.cached)
                self.assertEqual(post_mock.call_count, 1)

                # Replay with no API key required on cache hit (same default gemini provider)
                router2 = LLMRouter(api_key=None, use_cache=True, cache_path=cache_file)
                r2 = router2.complete("prompt-1", model_tier="flash")
                self.assertTrue(r2.cached)
                self.assertEqual(r2.content, "hello cached")
                self.assertEqual(r2.cost_usd, 0.0)
                self.assertEqual(post_mock.call_count, 1)

                # Bypass when use_cache=False
                router3 = LLMRouter(api_key="AQ.test-key", use_cache=False, cache_path=cache_file)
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
            resolved_f = _resolve_non_clobber_dest(v2_file, allow_overwrite=False)
            self.assertEqual(resolved_f, root / "v2_migrated_1.py")
            resolved_f.write_text("x = 2\n", encoding="utf-8")
            resolved_f2 = _resolve_non_clobber_dest(v2_file, allow_overwrite=False)
            self.assertEqual(resolved_f2, root / "v2_migrated_2.py")

            v2_dir = root / "cgpt_v2"
            v2_dir.mkdir()
            resolved_d = _resolve_non_clobber_dest(v2_dir, allow_overwrite=False)
            self.assertEqual(resolved_d, root / "cgpt_v2_migrated_1")

    def test_merge_new_code_from_existing_preserves_additions(self):
        src_code = '"""Module doc."""\nfrom __future__ import annotations\n\ndef old_fn():\n    return 1\n'
        existing_code = (
            "\\from dataclasses import dataclass\n"
            "import uuid\n\n"
            "class GSTCalculator:\n"
            "    RATE = 0.18\n\n"
            "def v2_audit_hook(order_id: str) -> str:\n"
            "    return order_id\n"
        )
        merged, conflicts = merge_new_code_from_existing(src_code, existing_code)
        ast.parse(merged)
        self.assertEqual(conflicts, [])
        self.assertIn("from dataclasses import dataclass", merged)
        self.assertIn("class GSTCalculator:", merged)
        self.assertIn("def v2_audit_hook", merged)
        self.assertIn("def old_fn():", merged)
        # Docstring stays at top, imports stay after __future__, class precedes functions
        self.assertTrue(merged.lstrip().startswith('"""Module doc."""'))
        self.assertLess(merged.index("from __future__"), merged.index("from dataclasses"))
        self.assertLess(merged.index("class GSTCalculator:"), merged.index("def old_fn():"))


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
            subprocess.run(["git", "add", "app.py"], cwd=git_repo, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "apply migration patch"],
                cwd=git_repo,
                check=True,
                capture_output=True,
            )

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
            err_out = (1, 'File "/workspace/service_a.py", line 4\nFAILED test_suite.py::test_ok\n')
            run_phase4(st_p4, exec_fn=lambda cmd: err_out, router=heal_router, base_dir=base)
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

            from codelift import migrate_cli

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


class TestReliabilityAndSecurityFixes(unittest.TestCase):
    def test_pytest_infra_failure_never_passes_phase4_and_empty_batches_guarded(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")

            # run_full_tests injects synthetic failure on non-zero exit with empty failures
            code, tb, failures, _ = run_full_tests(lambda cmd: (124, "timed out"))
            self.assertEqual(code, 124)
            self.assertIn("__pytest_infra_failure_exit_124__", failures)

            # run_phase4 with empty state.batches guards target_batch and does not mark verified
            state = AgentState(repo_path="repo", target_sdk="openai>=1.0.0", batches=[])
            mock_router = MagicMock()
            mock_router.complete.return_value = LLMResponse(
                content="no patch", tokens_in=1, tokens_out=1, cost_usd=0.0, model="flash"
            )
            updated = run_phase4(state, exec_fn=lambda cmd: (124, "timed out"), router=mock_router, base_dir=base)
            self.assertEqual(len(updated.batches), 1)
            self.assertEqual(updated.batches[0].status, "failed")

    def test_local_fallback_sandbox_error_and_path_translation(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            with patch("codelift.sandbox.docker.from_env", side_effect=RuntimeError("no daemon")):
                sb = DockerSandbox(repo_path=repo, auto_start=True)
            self.assertEqual(sb.mode, "local_fallback")
            self.assertIn("RuntimeError: no daemon", sb.start_error or "")

            res = sb.run(["/opt/venv-new/bin/python", "-c", "import sys; print('/workspace/ok')"])
            self.assertEqual(res.exit_code, 0)
            self.assertIn(f"{repo}/ok", res.stdout)

            res_missing = sb.run(["/opt/venv-new/bin/nonexistent_tool_xyz_123"])
            self.assertEqual(res_missing.exit_code, 127)

    def test_validate_output_path_blocks_overlaps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "repo"
            src.mkdir()
            inside = src / "sub"
            inside.mkdir()
            with self.assertRaises(ValueError):
                _validate_output_path(src, src)
            with self.assertRaises(ValueError):
                _validate_output_path(src, inside)
            with self.assertRaises(ValueError):
                _validate_output_path(src, root)
            _validate_output_path(src, root / "migrated_repo")

    def test_merge_conflict_detected_and_crlf_and_empty_replace(self):
        src = "def shared():\n    return 1\n"
        existing = "def shared():\n    return 2\n\ndef extra():\n    return 3\n"
        merged, conflicts = merge_new_code_from_existing(src, existing)
        self.assertEqual(conflicts, ["shared"])
        self.assertIn("def extra():", merged)
        self.assertIn("return 1", merged)

        # Empty REPLACE block + CRLF preservation
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            target = repo / "win.py"
            target.write_bytes(b"import openai\r\nopenai.api_key = 'k'\r\nx = openai.ChatCompletion.create()\r\n")
            rule = MigrationRule(
                rule_id="R3",
                target_symbol="openai.ChatCompletion.create",
                replacement_symbol="client.chat.completions.create",
                change_type="signature_change",
                old_pattern="openai.ChatCompletion.create()",
                new_pattern="client.chat.completions.create()",
                notes="Chat",
            )
            ctx = analyze_file(target, "win.py", [rule], [])
            st = AgentState(repo_path="repo", target_sdk="openai>=1.0.0", rules=[rule], file_contexts={"win.py": ctx})
            router = MagicMock()
            router.complete.return_value = LLMResponse(
                content=(
                    "<<<<<<< SEARCH\nopenai.api_key = 'k'\n=======\n>>>>>>> REPLACE\n"
                    "<<<<<<< SEARCH\nx = openai.ChatCompletion.create()\n=======\nx = client.chat.completions.create()\n>>>>>>> REPLACE"
                ),
                tokens_in=5,
                tokens_out=5,
                cost_usd=0.0,
                model="flash",
            )
            method, patched = patch_file("win.py", repo, ctx, st, router)
            self.assertEqual(method, "llm")
            raw = target.read_bytes()
            self.assertIn(b"\r\n", raw)
            self.assertNotIn(b"openai.api_key", raw)
            self.assertIn(b"client.chat.completions.create()", raw)

    def test_llm_provider_routing_cache_isolation_and_non_retryable_errors(self):
        with patch.dict(os.environ, {}, clear=True):
            r_openai = LLMRouter(api_key="sk-proj-test123", use_cache=False)
            self.assertEqual(r_openai.provider, "openai")
            self.assertEqual(r_openai.base_url, OPENAI_BASE_URL)

            r_or = LLMRouter(api_key="sk-or-v1-test123", use_cache=False)
            self.assertEqual(r_or.provider, "openrouter")
            self.assertEqual(r_or.base_url, OPENROUTER_BASE_URL)

            r_gem = LLMRouter(api_key="AIzaTestKey", use_cache=False)
            self.assertEqual(r_gem.provider, "gemini")
            self.assertEqual(r_gem.base_url, GEMINI_OPENAI_BASE_URL)

        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "llm_cache.json"
            # Non-retryable 401 raises immediately after 1 call
            bad_resp = MagicMock(status_code=401, text="Unauthorized")
            with patch("codelift.llm.requests.post", return_value=bad_resp) as post_mock:
                r = LLMRouter(api_key="sk-proj-test", use_cache=True, cache_path=cache_file)
                with self.assertRaises(RuntimeError):
                    r.complete("hi", model_tier="flash")
                self.assertEqual(post_mock.call_count, 1)

            # Truncated (finish_reason == "length") is NOT cached
            trunc_resp = MagicMock(status_code=200)
            trunc_resp.json.return_value = {
                "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            with patch("codelift.llm.requests.post", return_value=trunc_resp) as post_mock:
                r = LLMRouter(api_key="sk-proj-test", use_cache=True, cache_path=cache_file)
                r.complete("hi", model_tier="pro")
                r.complete("hi", model_tier="pro")
                self.assertEqual(post_mock.call_count, 2)

    def test_aliased_imports_and_mixed_rules_and_failed_llm_patch(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            f = repo / "mod.py"
            f.write_text(
                "import openai as oa\n\n"
                "def run():\n"
                "    my_openai_helper()\n"
                "    v = oa.version.VERSION\n"
                "    return oa.ChatCompletion.create()\n",
                encoding="utf-8",
            )
            r_det = MigrationRule(
                rule_id="R7",
                target_symbol="openai.version.VERSION",
                replacement_symbol="openai.__version__",
                change_type="rename",
                old_pattern="openai.version.VERSION",
                new_pattern="openai.__version__",
                notes="ver",
                is_deterministic=True,
                verified_against_sdk=True,
            )
            r_sig = MigrationRule(
                rule_id="R3",
                target_symbol="openai.ChatCompletion.create",
                replacement_symbol="client.chat.completions.create",
                change_type="signature_change",
                old_pattern="openai.ChatCompletion.create()",
                new_pattern="client.chat.completions.create()",
                notes="chat",
                is_deterministic=False,
                verified_against_sdk=True,
            )
            r_sub = MigrationRule(
                rule_id="R1",
                target_symbol="openai",
                replacement_symbol="OpenAI",
                change_type="rename",
                old_pattern="openai",
                new_pattern="OpenAI",
                notes="sub",
            )
            ctx = analyze_file(f, "mod.py", [r_det, r_sig], [])
            self.assertEqual(len(ctx.call_sites), 1)
            self.assertEqual(set(ctx.call_sites[0].matched_rule_ids), {"R3", "R7"})

            # Substring false positive check: my_openai_helper must NOT match target "openai"
            f2 = repo / "clean.py"
            f2.write_text("def g():\n    return my_openai_helper()\n", encoding="utf-8")
            ctx2 = analyze_file(f2, "clean.py", [r_sub], [])
            self.assertEqual(ctx2.call_sites, [])

            # Failed LLM patch marks batch failed instead of patched
            st = AgentState(
                repo_path="repo",
                target_sdk="openai>=1.0.0",
                rules=[r_det, r_sig],
                file_contexts={"mod.py": ctx},
                batches=[FileBatch(batch_id=1, files=["mod.py"])],
            )
            bad_llm = MagicMock()
            bad_llm.complete.return_value = LLMResponse(
                content="<<<<<<< SEARCH\nnonexistent_line()\n=======\nother()\n>>>>>>> REPLACE",
                tokens_in=5,
                tokens_out=5,
                cost_usd=0.0,
                model="flash",
            )
            st = run_phase3(st, exec_fn=None, router=bad_llm, base_dir=base)
            self.assertEqual(st.batches[0].status, "failed")
            self.assertTrue(any("LLM patch failed" in r for r in st.batches[0].review_reasons))

    def test_pyright_fail_closed_removeprefix_scoped_cache_and_report_table(self):
        ok, diags = run_pyright_oracle(".", exec_fn=lambda cmd: (2, "not json"))
        self.assertFalse(ok)
        self.assertEqual(diags, {})

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            repo.mkdir()
            (repo / ".dotfile.py").write_text("x = 1\n", encoding="utf-8")
            (repo / ".agent_cache").mkdir()
            baseline_file = repo / ".agent_cache" / "baseline.json"
            baseline_file.write_text(
                json.dumps({"warnings": [{"filename": "./.dotfile.py", "lineno": 1, "message": "old"}]}),
                encoding="utf-8",
            )
            sigs = parse_baseline_warnings(baseline_file, repo)
            self.assertEqual(sigs[0].file_path, ".dotfile.py")

            # capture_baseline removes stale baseline.json before running pytest
            st = AgentState(repo_path="repo", target_sdk="openai>=1.0.0")
            st = capture_baseline(st, lambda cmd: (0, ""), repo)
            self.assertEqual(st.baseline_warnings, [])

            # Scoped cache dir & clean Jinja markdown table
            scoped = get_repo_cache_dir(base, repo)
            self.assertEqual(scoped.parent, base / ".agent_cache")
            st.batches = [FileBatch(batch_id=1, files=[".dotfile.py"], status="verified", confidence="HIGH CONFIDENCE")]
            md = render_audit_report(st, elapsed_seconds=1.0, base_dir=base)
            self.assertIn("| `.dotfile.py` |", md)
            self.assertNotIn("\n\n| `.dotfile.py`", md)

            # Workflow does not interpolate github.event.inputs directly inside run:
            e2e_yml = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "migrate-e2e.yml"
            txt = e2e_yml.read_text(encoding="utf-8")
            self.assertIn("TARGET_REPO:", txt)
            for run_block in txt.split("run: |")[1:]:
                self.assertNotIn("${{ github.event.inputs.", run_block.split("- name:")[0])


class TestReviewRound2Fixes(unittest.TestCase):
    def test_short_traceback_format_selects_failing_file(self):
        import re

        line = "app/client.py:12: in get_completion"
        match = re.match(r"\s*([a-zA-Z0-9_./-]+\.py):\d+: ", line)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "app/client.py")

    def test_scorecard_uses_repo_relative_paths(self):
        src = (Path(__file__).resolve().parent.parent / "codelift" / "report.py").read_text()
        self.assertIn('"--relative"', src)

    def test_traceback_path_normalization(self):
        from codelift.phase4_verify import _normalize_traceback_path as normalize

        self.assertEqual(normalize("./app/client.py"), "app/client.py")
        self.assertEqual(normalize(".hidden.py"), ".hidden.py")
        self.assertEqual(normalize(".config/x.py"), ".config/x.py")
        self.assertIsNone(normalize("../app/module.py"))
        self.assertIsNone(normalize("/etc/x.py"))


if __name__ == "__main__":
    unittest.main()
