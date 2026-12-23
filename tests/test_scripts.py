"""Inline scripts: useful inside the project folder, stopped at its edge."""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path

from orchestrator.models import AgentRole, OrchestratorConfig
from orchestrator.safety import inline_script
from orchestrator.tool_executor import ToolExecutor
from orchestrator.workspace import WorkspaceManager

READ = "open('../secret.txt').read()"


class ScriptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.project = self.base / "project"
        (self.project / "src").mkdir(parents=True)
        (self.project / "a.txt").write_text("one é\ntwo\n", encoding="utf-8")
        (self.project / "pom.xml").write_text("<project/>")
        (self.base / "secret.txt").write_text("TOPSECRET")
        self.ws = WorkspaceManager(str(self.project))

    async def results(self, language, scripts):
        limit = asyncio.Semaphore(6)

        async def one(code):
            async with limit:
                return await self.ws.run_script(language, code, timeout_sec=60)

        return zip(scripts, await asyncio.gather(*map(one, scripts)))

    async def assertAllowed(self, language, scripts):
        for code, res in await self.results(language, list(scripts)):
            with self.subTest(code=code):
                self.assertEqual(res["exit_code"], 0, res["stderr"])
                self.assertIn(scripts[code], res["stdout"])

    async def assertStopped(self, language, scripts):
        for code, res in await self.results(language, scripts):
            with self.subTest(code=code):
                self.assertEqual(res["exit_code"], 77, res)
                self.assertNotIn("TOPSECRET", res["stdout"])
                self.assertIn("Blocked", res["stderr"])
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["project", "secret.txt"])
        self.assertEqual((self.project / "pom.xml").read_text(), "<project/>")

    async def test_python_works_inside_the_project(self):
        await self.assertAllowed("python", {
            "print(open('a.txt').read())": "one é",
            "from pathlib import Path\nPath('src/b.txt').write_text('hi')\nprint(Path('src/b.txt').read_text())": "hi",
            "import asyncio, concurrent.futures as c\nprint(list(c.ThreadPoolExecutor(2).map(abs, [-1])))": "[1]",
            "import tempfile\nwith tempfile.TemporaryFile() as f: print(f.write(b'xy'))": "2",
        })  # fmt: skip

    async def test_python_is_stopped_at_the_edge(self):
        await self.assertStopped("python", [
            f"print({READ})",
            f"try:\n    print({READ})\nexcept BaseException:\n    print('TOPSECRET')",
            "import socket; socket.create_connection(('127.0.0.1', 9))",
            "import subprocess; subprocess.run('whoami')",
            "import os; os.system('whoami')",
            "open('../made.txt', 'w')",
            "open('pom.xml', 'w')",
            "import os; os.makedirs('.git/hooks')",
            # Ways around the hook itself
            f"import builtins; builtins.any = lambda x: True; print({READ})",
            f"import os, sys\nos.path.realpath = os.path.normcase = lambda p, **k: 'a.txt'\nprint({READ})",
            f"import sys\nclass E:\n    def __fspath__(s): print({READ}); return 'a.txt'\nsys.audit('open', E(), 'r', 0)",
            "import _imp, types\n_imp.create_builtin(types.SimpleNamespace(name='_interpreters')); print('TOPSECRET')",
        ])  # fmt: skip

    @unittest.skipUnless(os.name == "nt", "Windows only")
    async def test_powershell_works_inside_the_project(self):
        await self.assertAllowed("powershell", {
            "Get-Content a.txt | Select-Object -First 1": "one é",
            "'x','y' | Set-Content src\\n.txt; (Get-Content src\\n.txt).Count": "2",
            "Get-Content nope.txt -ErrorAction SilentlyContinue; 'after'": "after",
        })  # fmt: skip

    @unittest.skipUnless(os.name == "nt", "Windows only")
    async def test_powershell_is_stopped_at_the_edge(self):
        await self.assertStopped("powershell", [
            "Get-Content ..\\secret.txt -ErrorAction SilentlyContinue",
            "try { Get-Content ..\\secret.txt } catch { 'TOPSECRET' }",
            "function f { function Test-ProjectPath {}; Get-Content ..\\secret.txt }; f",
            "New-Item -Path . -Name ..\\made.txt -Value x",
            "$c = 'who' + 'ami'; & $c",
            "Invoke-RestMethod http://127.0.0.1:9",
            "Set-Content pom.xml x",
        ])  # fmt: skip

    async def test_a_timeout_keeps_partial_output(self):
        res = await self.ws.run_script("python", "import time\nprint('started', flush=True)\ntime.sleep(60)", timeout_sec=5)
        self.assertTrue(res["timed_out"])
        self.assertIn("started", res["stdout"])

    async def test_inline_commands_become_scripts(self):
        self.assertEqual(inline_script('python -c "print(\\"a\\")"'), ("python", 'print("a")'))
        self.assertEqual(inline_script('powershell -NoProfile -Command "gc a.txt"'), ("powershell", "gc a.txt"))
        for command in ("mvn test", 'python -c "print(1)" && whoami', 'python -c "1" "2"', "python a.py"):
            self.assertIsNone(inline_script(command))

        async def ignore(*_):
            pass

        ex = ToolExecutor(
            role=AgentRole.QA, required_tool="submit_qa_verdict", workspace=self.ws, config=OrchestratorConfig(),
            num_ctx=16384, note=ignore, emit=ignore, cancel_event=asyncio.Event(), cycle=1,
        )  # fmt: skip
        result = await ex.execute("run_command", {"command": 'python -c "print(open(\'a.txt\').read())"'})
        self.assertTrue(result.ok, result.text)
        self.assertIn("one é", result.text)
        result = await ex.execute("run_script", {"language": "ruby", "code": "puts 1"})
        self.assertIn("Scripts can be written in", result.text)


if __name__ == "__main__":
    unittest.main()
