from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from orchestrator import agent, storage
from orchestrator.engine import OrchestratorEngine
from orchestrator.models import AgentRole, OrchestratorConfig, RunState, RunStatus, TaskStatus
from orchestrator.ollama_client import OllamaClient
from orchestrator.reference import Docset
from orchestrator.tool_executor import ToolExecutor
from orchestrator.workspace import WorkspaceManager

from .fake_ollama import FakeOllama, call, text

PLAN = [
    call("set_plan_overview", title="P", summary="S", architecture="A"),
    call("add_design_task", id="T1", title="One", description="Do", acceptance_criteria="works", target_files="a.py"),
    call("finalize_design_plan"),
]
WRITE = call("write_file", path="a.py", content="x = 1\n")
SUBMIT = call("submit_task_deliverable", summary="s", deliverable_markdown="done")
QA_PASS = call("submit_qa_verdict", passed=True, score="95/100", summary="ok", issues=[], fix_instructions="")
QA_FAIL = call("submit_qa_verdict", passed="false", score=40, summary="bad", issues="broken import", fix_instructions="fix")
APPROVE = call("submit_design_review", approved=True, score=95, summary="great")
REJECT = call(
    "submit_design_review",
    approved=False,
    score=50,
    summary="no",
    critical_gaps=["gap"],
    affected_task_ids=["T1"],
    revision_instructions="redo",
)
BUILD = [WRITE, SUBMIT, QA_PASS]


def prompt_of(chat: dict) -> str:
    return chat["messages"][1]["content"]


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.project = base / "project"
        for patch in (
            mock.patch.object(storage, "DATA_DIR", base / "data"),
            mock.patch.object(storage, "RUNS_DIR", base / "data" / "runs"),
            mock.patch.object(agent, "RETRY_DELAYS_SEC", (0.0, 0.0)),
            mock.patch.object(agent, "detect_host_environment", lambda: "- OS: test"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def engine(self, url, **config):
        cfg = OrchestratorConfig(ollama_url=url, **config)
        for rc in cfg.roles.values():
            rc.model = "m1"
        return OrchestratorEngine(cfg, OllamaClient(url), WorkspaceManager())

    async def run_script(self, script, models=None, **config):
        async with FakeOllama(script, models) as server:
            eng = self.engine(server.url, **config)
            await eng.start("build it", str(self.project))
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        return eng, server

    def assertCompleted(self, eng):
        self.assertEqual(eng.state.status, RunStatus.COMPLETED, eng.state.error_message)

    async def test_happy_path(self):
        eng, server = await self.run_script([*PLAN, *BUILD, APPROVE])
        self.assertCompleted(eng)
        self.assertTrue(eng.state.approved)
        self.assertEqual(eng.state.plan.tasks[0].target_files, ["a.py"])
        self.assertEqual(eng.state.plan.tasks[0].qa_history[0].score, 95)
        self.assertEqual((self.project / "a.py").read_bytes(), b"x = 1\n")
        self.assertTrue((self.project / "DESIGN_OVERVIEW.md").exists())
        self.assertFalse(any("_meta" in m for c in server.chats for m in c["messages"]))
        self.assertEqual(server.paths.count("/api/ps"), 4)  # once per role step, not per turn

    async def test_history_is_append_only_between_turns(self):
        _, server = await self.run_script([*PLAN, *BUILD, APPROVE])
        first, second = (c["messages"] for c in server.chats[:2])
        self.assertEqual(second[: len(first)], first)

    async def test_string_false_is_a_fail_and_reaches_the_engineer(self):
        eng, server = await self.run_script([*PLAN, WRITE, SUBMIT, QA_FAIL, *BUILD, APPROVE])
        self.assertEqual([v.passed for v in eng.state.plan.tasks[0].qa_history], [False, True])
        self.assertIn("broken import", prompt_of(server.chats[6]))
        self.assertIn("Issues From the Previous QA Round", prompt_of(server.chats[8]))

    async def test_exhausted_qa_is_unverified_not_passed(self):
        eng, server = await self.run_script([*PLAN, WRITE, SUBMIT, QA_FAIL, APPROVE], max_qa_loops=1)
        self.assertEqual(eng.state.plan.tasks[0].status, TaskStatus.UNVERIFIED)
        self.assertIn("UNVERIFIED", prompt_of(server.chats[-1]))

    async def test_rejection_replans_and_tells_engineer_why(self):
        eng, server = await self.run_script([*PLAN, *BUILD, REJECT, *PLAN, *BUILD, APPROVE])
        self.assertCompleted(eng)
        self.assertEqual(eng.state.macro_cycle, 2)
        self.assertIn("WHY THIS TASK WAS REOPENED", prompt_of(server.chats[10]))

    async def test_transient_failures_are_retried(self):
        eng, _ = await self.run_script([500, *PLAN, "drop", *BUILD, APPROVE])
        self.assertCompleted(eng)

    async def test_fallback_skips_models_without_tools(self):
        models = [
            {"name": "embed", "capabilities": ["embedding"]},
            {"name": "m1", "capabilities": ["tools"]},
            {"name": "m2", "capabilities": ["tools"]},
        ]
        eng, server = await self.run_script([*PLAN[:2], *[text("hm")] * 3, *PLAN, *BUILD, APPROVE], models)
        self.assertCompleted(eng)
        self.assertEqual(server.chats[5]["model"], "m2")
        self.assertEqual(len(eng.state.plan.tasks), 1)

    async def test_unsupported_thinking_setting_falls_back_to_default(self):
        rest = [*PLAN, *BUILD, APPROVE]

        def reply(body):
            return "no-think" if "think" in body else rest.pop(0)

        async with FakeOllama(reply) as server:
            eng = self.engine(server.url)
            for rc in eng.config.roles.values():
                rc.think = "low"
            await eng.start("build it", str(self.project))
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        self.assertCompleted(eng)
        self.assertEqual(server.chats[0]["think"], "low")
        self.assertEqual(sum("think" in c for c in server.chats), 4)

    async def test_earlier_thinking_reaches_every_model(self):
        for caps, template, expected in (
            (["tools", "thinking"], "", None),
            (["tools"], "x [THINK] y", "[THINK]use a map[/THINK]on it"),
            (["tools"], "", "<think>use a map</think>on it"),
        ):
            with self.subTest(caps=caps, template=template):
                first = {**BUILD[0], "thinking": "use a map", "content": "on it"}
                _, server = await self.run_script(
                    [*PLAN, first, *BUILD[1:], APPROVE], [{"name": "m1", "capabilities": caps, "template": template}]
                )
                sent = next(m for m in server.chats[len(PLAN) + 1]["messages"] if m["role"] == "assistant")
                self.assertEqual(sent["content"], expected or "on it")
                self.assertEqual(sent.get("thinking"), None if expected else "use a map")

    async def test_long_thinking_is_kept_whole_in_a_large_context(self):
        plan = " ".join(f"step{i}" for i in range(6_000))  # Over 50,000 characters
        script = [*PLAN, {**BUILD[0], "thinking": plan}, *BUILD[1:], APPROVE]
        async with FakeOllama(script) as server:
            eng = self.engine(server.url)
            for rc in eng.config.roles.values():
                rc.num_ctx = 96_000
            await eng.start("build it", str(self.project))
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        self.assertCompleted(eng)
        sent = next(m for m in server.chats[len(PLAN) + 1]["messages"] if m["role"] == "assistant")
        self.assertEqual(sent["content"], f"<think>{plan}</think>")

    async def test_failure_reports_real_reason(self):
        eng, _ = await self.run_script(lambda body: 500)
        self.assertEqual(eng.state.status, RunStatus.ERROR)
        self.assertIn("unexpectedly stopped", eng.state.error_message)

    async def test_bad_arguments_never_kill_the_run(self):
        eng, server = await self.run_script(
            [
                *PLAN,
                WRITE,
                call("read_file", path="a.py", start_line="1-1"),
                call("read_file", path="../../x"),
                call("write_file", path="../evil", content="x"),
                call("edit_file", path="a.py", target="zz", replacement="y"),
                SUBMIT,
                QA_PASS,
                APPROVE,
            ]
        )
        self.assertCompleted(eng)
        self.assertFalse((self.project.parent / "evil").exists())
        self.assertIn("ERROR", server.chats[7]["messages"][-1]["content"])  # the blocked write is reported

    async def test_submitting_over_failing_tests_is_challenged_once(self):
        fail = call("run_command", command="python -m unittest nonexistent_module_xyz")
        eng, server = await self.run_script([*PLAN, WRITE, fail, SUBMIT, SUBMIT, QA_PASS, APPROVE])
        self.assertCompleted(eng)
        self.assertIn("has not passed since", server.chats[6]["messages"][-1]["content"])

    async def test_guidance_reaches_later_steps(self):
        async with FakeOllama([*PLAN, *BUILD, APPROVE]) as server:
            eng = self.engine(server.url)
            await eng.start("build it", str(self.project))
            eng.inject_guidance("use tabs")
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        self.assertIn("use tabs", prompt_of(server.chats[-1]))

    async def test_stop_during_replan_keeps_finished_work(self):
        async with FakeOllama([*PLAN, *BUILD, REJECT, PLAN[0]]) as server:
            eng = self.engine(server.url)

            def stop_once_replanning(_kind, _payload):
                if eng.state.plan and eng.state.plan.cycle == 2:
                    asyncio.get_running_loop().call_soon(eng.stop)

            eng.subscribe(stop_once_replanning)
            await eng.start("build it", str(self.project))
            await asyncio.wait_for(eng._task, 30)
            eng.unsubscribe(stop_once_replanning)
            self.assertEqual(eng.state.status, RunStatus.STOPPED)

            restored = RunState.model_validate_json(eng.state.model_dump_json())
            self.assertEqual(restored.prior_plan.tasks[0].current_files[0].path, "a.py")
            server.script = [*PLAN, *BUILD, APPROVE]
            eng.load_saved_run(restored)
            await eng.resume_from_saved_state()
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        self.assertCompleted(eng)
        self.assertEqual(len(eng.state.plan.tasks[0].revisions), 2)
        self.assertIsNone(eng.state.prior_plan)

    async def test_run_killed_with_the_app_is_resumable(self):
        eng = self.engine("http://127.0.0.1:1")
        eng.load_saved_run(RunState(run_id="r", prompt="p", status=RunStatus.RUNNING))
        self.assertTrue(eng.can_resume_run)

    async def test_offline_error_is_clear(self):
        eng = self.engine("http://127.0.0.1:1")
        await eng.start("x", str(self.project))
        await asyncio.wait_for(eng._task, 60)
        self.assertIn("Cannot reach Ollama", eng.state.error_message)
        await eng.ollama.aclose()

    async def test_memory_only_run(self):
        edit = call("edit_file", path="a.py", target="1", replacement="2")
        eng, _ = await self.run_script(
            [*PLAN, WRITE, edit, call("read_file", path="a.py"), SUBMIT, QA_PASS, APPROVE],
            write_files_to_disk=False,
        )
        self.assertCompleted(eng)
        self.assertEqual(eng.state.plan.tasks[0].current_files[0].content, "x = 2\n")
        self.assertEqual(list(self.project.iterdir()), [])

    async def test_failing_check_clears_only_when_it_should(self):
        async def ignore(*_):
            pass

        def executor():
            return ToolExecutor(
                role=AgentRole.ENGINEER, required_tool="submit_task_deliverable", workspace=WorkspaceManager(),
                config=OrchestratorConfig(), num_ctx=16384, note=ignore, emit=ignore, cancel_event=asyncio.Event(), cycle=1,
            )  # fmt: skip

        unresolved, no_tests = "[ERROR] Could not resolve dependencies", "[INFO] Tests run: 0\nBUILD SUCCESS"
        ex = executor()  # Nothing to test yet: the build broke, then passed
        await ex._assess("mvn test", unresolved, True)
        self.assertEqual(ex.failing_check, "mvn test")
        await ex._assess("mvn compile", "BUILD SUCCESS", False)
        self.assertEqual(ex.failing_check, "mvn test")
        await ex._assess("mvn test", no_tests, False)
        self.assertEqual(ex.failing_check, "")

        ex = executor()  # Real tests failed, so running none of them proves nothing
        await ex._assess("mvn test", "Tests run: 5, Failures: 1", True)
        await ex._assess("mvn test -Dtest=None", no_tests, False)
        self.assertEqual(ex.failing_check, "mvn test")
        await ex._assess("mvn test", "Tests run: 5, Failures: 0", False)
        self.assertEqual(ex.failing_check, "")

    async def test_outside_text_stays_with_the_isolated_reader(self):
        script = [
            *PLAN[:2],
            call("research", question="How do I freeze a header row?"),
            PLAN[2],
            call("run_command", command="wget example.com"),
            *BUILD,
            APPROVE,
        ]

        def reply(chat):
            if "format" in chat:
                return text('{"found": true, "answer": "Use freeze().", "code": "", "speaks_to_ai": false}')
            return script.pop(0)

        async with FakeOllama(reply) as server:
            eng = self.engine(server.url)
            page = {"freeze header": "<p>Use freeze() for the header row. RAW-PAGE-TEXT</p>"}
            eng.library.import_docset(Docset("demo", "Demo", "1", 1, "MIT"), page)
            await eng.start("build a secret thing", str(self.project))
            await asyncio.wait_for(eng._task, 30)
            await eng.ollama.aclose()
        self.assertCompleted(eng)

        reader = [c for c in server.chats if "format" in c]
        agents = [c for c in server.chats if "format" not in c]
        self.assertEqual(len(reader), 1)
        self.assertNotIn("tools", reader[0])
        self.assertIn("RAW-PAGE-TEXT", json.dumps(reader))
        self.assertNotIn("secret thing", json.dumps(reader))
        self.assertNotIn("RAW-PAGE-TEXT", json.dumps(agents))
        self.assertIn("Use freeze().", json.dumps(agents))
        self.assertIn("Blocked: 'wget'", json.dumps(agents))
        self.assertEqual(eng.state.lookups[0].question, "How do I freeze a header row?")
        for chat in agents:
            names = {t["function"]["name"] for t in chat["tools"]}
            if names & {"submit_qa_verdict", "submit_design_review"}:
                self.assertFalse(names & {"research", "read_source", "lookup_package"})


if __name__ == "__main__":
    unittest.main()
