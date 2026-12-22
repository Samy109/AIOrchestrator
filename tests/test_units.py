from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path, PureWindowsPath

from orchestrator.coerce import as_bool, as_score, as_str_list, as_text
from orchestrator.context import compact, estimate_tokens, message_budget
from orchestrator.engine import carry_over_progress, code_block
from orchestrator.models import (
    AgentRole,
    DesignPlan,
    DesignTask,
    OllamaModelInfo,
    OrchestratorConfig,
    ReviewVerdict,
    TaskStatus,
)
from orchestrator.ollama_client import _detect_repetition_loop, _keep_alive_value, _ThinkSplitter
from orchestrator.text_tools import recover_tool_calls
from orchestrator.tool_executor import is_check_command, is_test_command
from orchestrator.workspace import (
    EditError,
    WorkspaceManager,
    apply_edit,
    blocked_reason,
    check_syntax,
    extract_signatures,
)


class CoerceTests(unittest.TestCase):
    def test_values_models_really_send(self):
        self.assertIs(as_bool("false"), False)
        self.assertIs(as_bool("PASS"), True)
        self.assertIsNone(as_bool("partially"))
        self.assertEqual(as_score("90/100", 50), 90)
        self.assertEqual(as_score(0.9, 50), 90)
        self.assertEqual(as_score("great", 55), 55)
        self.assertEqual(as_str_list("src/a.py, src/b.py", split_commas=True), ["src/a.py", "src/b.py"])
        self.assertEqual(as_str_list('["x", "y"]'), ["x", "y"])
        self.assertEqual(as_str_list("- one\n- two, still two"), ["one", "two, still two"])
        self.assertEqual(as_text({"a": True}), '{\n  "a": true\n}')


class EditTests(unittest.TestCase):
    def test_exact_and_ambiguous(self):
        self.assertEqual(apply_edit("a\nb\n", "b", "c"), ("a\nc\n", 1))
        with self.assertRaisesRegex(EditError, "lines 1, 2"):
            apply_edit("x\nx\n", "x", "y")
        self.assertEqual(apply_edit("x\nx\n", "x", "y", replace_all=True), ("y\ny\n", 2))

    def test_line_number_prefixes_are_forgiven(self):
        out, _ = apply_edit("def f():\n    return 1\n", "2:     return 1", "2:     return 2")
        self.assertEqual(out, "def f():\n    return 2\n")

    def test_wrong_indentation_is_reindented(self):
        src = "class A:\n    def f(self):\n        return 1\n"
        out, _ = apply_edit(src, "def f(self):\n    return 1", "def f(self):\n    x = 2\n    return x")
        self.assertEqual(out, "class A:\n    def f(self):\n        x = 2\n        return x\n")

    def test_failure_shows_closest_text(self):
        with self.assertRaisesRegex(EditError, "line 2:\n    total = price"):
            apply_edit("def f():\n    total = price * qty\n", "total = price * quantity", "x")


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ws = WorkspaceManager(tmp.name)

    def test_edit_preserves_encoding_and_newlines(self):
        for raw in (b"a\nQ\n", b"a\r\nQ\r\n", b"\xef\xbb\xbfa\nQ\n", b"a \xe9\nQ\n"):
            (self.dir / "f.txt").write_bytes(raw)
            self.ws.edit_file("f.txt", "Q", "Z")
            self.assertEqual((self.dir / "f.txt").read_bytes(), raw.replace(b"Q", b"Z"))

    def test_new_files_use_lf_except_batch(self):
        self.ws.write_text("run.sh", "a\nb\n")
        self.ws.write_text("run.bat", "a\nb\n")
        self.assertEqual((self.dir / "run.sh").read_bytes(), b"a\nb\n")
        self.assertEqual((self.dir / "run.bat").read_bytes(), b"a\r\nb\r\n")

    def test_paths(self):
        with self.assertRaises(ValueError):
            self.ws.write_text("../evil.txt", "x")
        self.assertEqual(self.ws.normalize("./src/a.py"), "src/a.py")
        self.assertEqual(self.ws.normalize(str(self.ws.root / "src" / "a.py")), "src/a.py")

    def test_disk_writes_off_never_touches_disk(self):
        (self.dir / "a.py").write_text("x = 1\n")
        self.ws.write_enabled = False
        self.ws.edit_file("a.py", "1", "2")
        self.ws.write_text("b.py", "y = 1\n")
        self.assertEqual((self.dir / "a.py").read_text(), "x = 1\n")
        self.assertFalse((self.dir / "b.py").exists())
        self.assertIn("x = 2", self.ws.read_file("a.py"))
        self.assertEqual([f["path"] for f in self.ws.list_files()], ["a.py", "b.py"])

    def test_walk_prunes(self):
        for rel in ("node_modules/x.js", "target/A.class", "src/target/keep.py", "pom.xml"):
            self.ws.write_text(rel, "x")
        self.assertEqual({f["path"] for f in self.ws.list_files()}, {"pom.xml", "src/target/keep.py"})

    def test_read_reports_continuation_and_range_errors(self):
        self.ws.write_text("a.txt", "\n".join(f"line {i}" for i in range(1, 101)))
        self.assertIn("continue with start_line=", self.ws.read_numbered("a.txt", max_chars=200))
        self.assertIn("(lines 5-6 of 100)\n5: line 5\n6: line 6", self.ws.read_numbered("a.txt", 5, 6))
        with self.assertRaisesRegex(ValueError, "has 100 lines"):
            self.ws.read_numbered("a.txt", 200)

    def test_index_and_syntax(self):
        self.ws.write_text(
            "pkg/m.py",
            "class A(B):\n    n: int\n    def f(self,\n          x: int = 1) -> str: ...\n    def _p(self): ...\n",
        )
        index = self.ws.build_api_index()
        self.assertIn("def f(self, x: int=1) -> str", index)
        self.assertNotIn("_p", index)
        self.assertIn("line 1", check_syntax("a.py", "def f(:\n"))
        self.assertEqual(check_syntax("tsconfig.json", "// c\n{}"), "")
        java = "package x;\npublic enum E {\n  A, B;\n}\npublic enum F { C }\npublic void g(int a,\n int b) {\n"
        self.assertEqual(
            extract_signatures(java, "java")[1],
            ["  public enum E", "  // constants: A, B", "  public enum F { C }", "  public void g(int a, int b)"],
        )


class GuardTests(unittest.TestCase):
    """Only the pure classifier is exercised: these strings must never reach a shell."""

    root = PureWindowsPath("E:/proj")

    def test_blocks(self):
        for cmd in (
            "rm -rf /", "rm -rf ~", "del /s /q c:\\", "rd /s /q D:\\", "format c:", "x & shutdown /s",
            "dir /s C:\\Users", "dir C:\\ /s", "where /r c:\\ java", "find / -name x",
        ):
            self.assertTrue(blocked_reason(cmd, self.root), cmd)

    def test_allows(self):
        for cmd in (
            "npm run format src", "pytest tests/test_shutdown.py", "rm -rf ./build", "rm -rf /tmp/x",
            'dir /s "E:\\proj\\src"', "dir /s /b E:/proj", "git log --format %H", "del /q out.txt",
        ):
            self.assertEqual(blocked_reason(cmd, self.root), "", cmd)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ws = WorkspaceManager(tmp.name)
        self.py = f'"{sys.executable}"'

    async def test_user_logs_survive_and_redirected_output_is_returned(self):
        (self.dir / "build.log").write_text("mine")
        res = await self.ws.run_command("echo hello> tc.log")
        self.assertEqual((self.dir / "build.log").read_text(), "mine")
        self.assertFalse((self.dir / "tc.log").exists())
        self.assertIn("hello", res["stdout"])

    async def test_timeout_keeps_partial_output(self):
        (self.dir / "slow.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(60)")
        start = time.perf_counter()
        res = await self.ws.run_command(f"{self.py} slow.py", timeout_sec=5)
        self.assertLess(time.perf_counter() - start, 15)
        self.assertTrue(res["timed_out"])
        self.assertIn("started", res["stdout"])

    async def test_stdin_closed_and_output_bounded(self):
        (self.dir / "p.py").write_text(
            "print('x' * 3_000_000 + 'END')\ntry:\n    input()\nexcept EOFError:\n    print('eof')"
        )
        res = await self.ws.run_command(f"{self.py} p.py")
        self.assertIn("END", res["stdout"])
        self.assertIn("eof", res["stdout"])
        self.assertLess(len(res["stdout"]), 15_000)

    async def test_cancel(self):
        (self.dir / "slow.py").write_text("import time\ntime.sleep(60)")
        event = asyncio.Event()
        asyncio.get_running_loop().call_later(0.5, event.set)
        with self.assertRaises(asyncio.CancelledError):
            await self.ws.run_command(f"{self.py} slow.py", cancel_event=event)


class ContextTests(unittest.TestCase):
    def history(self, turns: int, size: int = 3_000):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
        for i in range(turns):
            fn = {"function": {"name": "read_file", "arguments": {}}}
            meta = {"tool": "read_file", "path": f"f{i}", "start": None, "end": None}
            msgs.append({"role": "assistant", "content": "", "tool_calls": [fn]})
            msgs.append({"role": "tool", "content": "x" * size, "_meta": meta})
        return msgs

    def test_append_only_until_full_then_long_quiet_period(self):
        msgs = self.history(5)
        self.assertIs(compact(msgs, 32_768), msgs)
        forgotten = []
        out = compact(self.history(40), 32_768, forget_read=forgotten.append, progress_note="wrote a.py")
        self.assertLessEqual(estimate_tokens(out), message_budget(32_768) * 0.6)
        self.assertIs(compact(out, 32_768), out)
        self.assertTrue(forgotten)
        self.assertTrue(out[1]["content"].startswith("task"))

    def test_budget_follows_configured_context(self):
        big = self.history(90)
        self.assertGreater(estimate_tokens(big), 52_000)
        self.assertIs(compact(big, 128_000), big)

    def test_always_fits_and_never_orphans_tool_results(self):
        for size in (500, 5_000, 200_000):
            out = compact(self.history(60, size), 8_192, progress_note="n")
            self.assertLessEqual(estimate_tokens(out), message_budget(8_192))
            self.assertNotEqual(out[2]["role"], "tool")


class MiscTests(unittest.TestCase):
    def test_recover_text_calls(self):
        for raw in (
            '<tool_call>{"name": "write_file", "arguments": {"path": "a"}}</tool_call>',
            '```json\n{"name": "write_file", "parameters": {"path": "a"}}\n```',
            "<function=write_file><parameter=path>\na\n</parameter></function>",
        ):
            self.assertEqual(recover_tool_calls(raw, {"write_file"})[0].arguments, {"path": "a"}, raw)
        self.assertEqual(recover_tool_calls('{"name": "other", "arguments": {}}', {"write_file"}), [])

    def test_think_tag_split_across_chunks(self):
        s = _ThinkSplitter()
        got = [s.feed(c) for c in ("a<th", "ink>b</thi", "nk>c <", "d")]
        self.assertEqual("".join(c for c, _ in got), "ac <d")
        self.assertEqual("".join(t for _, t in got), "b")

    def test_loops_and_keep_alive(self):
        self.assertTrue(_detect_repetition_loop("The same sentence again and again. " * 40))
        self.assertFalse(_detect_repetition_loop(" ".join(map(str, range(2_000)))))
        self.assertEqual([_keep_alive_value(v) for v in ("-1", "10m", "")], [-1, "10m", "10m"])

    def test_command_classification(self):
        for cmd in ("pytest -q", "mvn -B test", "npm run test", "python -m unittest"):
            self.assertTrue(is_test_command(cmd), cmd)
        for cmd in ("pip install pytest", "dir test", "mvn -q test-compile", "pytest --version"):
            self.assertFalse(is_test_command(cmd), cmd)
        self.assertTrue(is_check_command("mvn -q test-compile"))

    def test_carry_over(self):
        def task(i, title, files, status=TaskStatus.PENDING):
            return DesignTask(id=i, title=title, description="d", target_files=files, status=status, current_output="o")

        old = DesignPlan(tasks=[task(f"T{i}", f"t{i}", [f"{i}.py"], TaskStatus.PASSED) for i in range(1, 5)])
        new = DesignPlan(
            tasks=[
                task("t1", "renamed", ["1.py"]),
                task("T2", "t2", ["2.py"]),
                task("T3", "different work", ["z.py"]),
                task("T4", "t4", ["4.py"]),
            ]
        )
        carry_over_progress(new, old, ReviewVerdict(approved=False, affected_task_ids=["Task t2: fix"]))
        self.assertEqual([t.status.value for t in new.tasks], ["passed", "pending", "pending", "passed"])

    def test_models(self):
        cfg = OrchestratorConfig()
        cfg.reconcile_models(
            [OllamaModelInfo(name="embed", capabilities=["embedding"]), OllamaModelInfo(name="q", capabilities=["tools"])]
        )
        self.assertEqual({rc.model for rc in cfg.roles.values()}, {"q"})
        self.assertEqual(cfg.context_reload_models(), [])
        cfg.roles[AgentRole.QA].num_ctx = 4096
        self.assertEqual(cfg.context_reload_models(), ["q"])
        self.assertTrue(code_block("```js\n```").startswith("````"))


if __name__ == "__main__":
    unittest.main()
