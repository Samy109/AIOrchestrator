"""Executes agent tool calls for one role step and tracks what they changed."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from .coerce import as_bool, as_int, as_str_list, as_text
from .context import ReadKey, tool_output_limit
from .models import AgentRole, DesignPlan, DesignTask, FileArtifact, OrchestratorConfig
from .registries import LookupFailed
from .research import Researcher
from .safety import filter_lines, inline_script
from .workspace import WorkspaceManager, check_syntax

Note = Callable[[str], Awaitable[None]]
Emit = Callable[..., Awaitable[None]]

_RUNNERS = r"mvnw?|gradlew?|npm|pnpm|yarn|bun|cargo|go|dotnet|make"
_TEST_RE = re.compile(
    rf"\b(?:pytest|unittest|tox|jest|vitest|mocha|ctest)\b|\b(?:{_RUNNERS})\b[^&|\n]*\btest\b(?!-)", re.I
)
_BUILD_RE = re.compile(
    rf"\b(?:javac|tsc|py_compile|compileall|msbuild)\b"
    rf"|\b(?:{_RUNNERS})\b[^&|\n]*\b(?:build|compile|test-compile|package|verify|install|check|vet|clippy|lint)\b",
    re.I,
)
_NOT_A_CHECK_RE = re.compile(r"\b(?:pip3?|npm|pnpm|yarn|uv|poetry)\s+(?:install|add|i|ci)\b|--version|--collect-only|--help", re.I)
_RAN_TESTS_RE = re.compile(r"tests run:\s*[1-9]|\b[1-9]\d* (?:passed|passing)|ran [1-9]\d* tests?", re.I)
_NO_TESTS_RE = re.compile(r"no tests ran|ran 0 tests|collected 0 items|tests run:\s*0\b|no test files|no tests? found", re.I)
# Text here came from the internet, through a package manager
_INSTALLED_RE = re.compile(r"(?:^|/)(?:node_modules|site-packages|vendor|\.venv|venv)/")
_ERROR_LINE_RE = re.compile(r"syntax error|Exception|Error:|\[ERROR\]|FAILURE|FAILED|error\[", re.I)
_NOISE_RE = re.compile(r"\[Help |For more information|Re-run Maven|To see the full")
# The Director arguing with itself inside a task ("tighter than ^? NO, define: ..."), which the Engineer then reopens
_UNFINISHED_RE = re.compile(
    r"\?\s*(?:NO\b|No\s*[—–:-])|\b(?i:settle(?:d)?(?: it)?(?: as)?:|on second thought|scratch that"
    r"|actually,? (?:no|wait|let'?s|let me)\b)|[—–]\s*(?i:define:)"
)

_CHECK_PLANS_FROM = 3  # Smaller plans have little to contradict
_PLAN_CHECK = """The plan is saved but not handed off yet. Check it once against these three points:
1. Work through every example, expected result and expected structure in the tasks. Each must give exactly what the user asked for and agree with the rule stated next to it.
2. Compare each task with the architecture and with the tasks that use its work: same names, signatures, formats and behavior.
3. For each pitfall in your guidelines that this project touches, make sure the task that builds that part states the required behavior.
Call add_design_task again, with the same id and the full corrected task, only for tasks that are wrong or miss something. Then call finalize_design_plan. If nothing is wrong, call it right away."""

_FAIL_CHECK = """This FAIL is not recorded yet. Sort each issue once, from what you have already read:
A. It breaks a listed acceptance criterion or a statement in the task that has only one fair reading, or it makes this project crash, lose data or give the user a wrong result.
B. The task can fairly be read in a way that fits the code, or the task does not mention it, or your fix would not make the result better for the user.
If any A is left, submit again with passed=false and only the A issues. If all are B, submit with passed=true and mention them briefly in `summary`."""


@dataclass
class ToolResult:
    """`strike` marks misuse of a tool (counts toward model fallback); a failed edit or build is not misuse."""

    text: str
    ok: bool = True
    strike: bool = False
    complete: bool = False
    args: dict[str, Any] = field(default_factory=dict)  # Normalized completion arguments
    meta: dict[str, Any] = field(default_factory=dict)
    nudge: str = ""


def _misuse(text: str) -> ToolResult:
    return ToolResult(f"ERROR: {text}", ok=False, strike=True)


def _failed(text: str) -> ToolResult:
    return ToolResult(f"ERROR: {text}", ok=False)


def _task_text(task: DesignTask) -> str:
    return "\n".join([task.description, *task.acceptance_criteria])


def unfinished_wording(text: str) -> str:
    """An excerpt around the first place where plan text still debates a decision, or ''."""
    m = _UNFINISHED_RE.search(text)
    return " ".join(text[max(0, m.start() - 80) : m.end() + 60].split()) if m else ""


def is_test_command(command: str) -> bool:
    return bool(_TEST_RE.search(command)) and not _NOT_A_CHECK_RE.search(command)


def is_check_command(command: str) -> bool:
    """True for test, build, compile and lint commands, whose failure means the project is broken."""
    return not _NOT_A_CHECK_RE.search(command) and bool(_TEST_RE.search(command) or _BUILD_RE.search(command))


class ToolExecutor:
    def __init__(
        self,
        *,
        role: AgentRole,
        required_tool: str,
        workspace: WorkspaceManager,
        config: OrchestratorConfig,
        num_ctx: int,
        note: Note,
        emit: Emit,
        cancel_event: asyncio.Event,
        cycle: int,
        expected_files: Optional[list[str]] = None,
        researcher: Optional[Researcher] = None,
        on_plan: Callable[[DesignPlan], None] = lambda plan: None,
        on_working_command: Callable[[str], None] = lambda command: None,
    ) -> None:
        self.role = role
        self.required_tool = required_tool
        self.workspace = workspace
        self.config = config
        self.output_limit = tool_output_limit(num_ctx)
        self.note = note
        self.emit = emit
        self.cancel_event = cancel_event
        self.cycle = cycle
        self.expected_files = [self._norm(p) for p in expected_files or []]
        self.researcher = researcher
        self.on_plan = on_plan
        self.on_working_command = on_working_command

        self.plan = DesignPlan(cycle=cycle)
        self.written: dict[str, FileArtifact] = {}
        self.read_counts: dict[ReadKey, int] = {}
        self.last_command: dict[str, Any] = {}
        self.command_failed = False  # Set by the most recent run_command
        self.failing_check = ""  # Last build/test command that failed and has not passed since
        self._failure_ran_tests = False
        self._error_signature = ""
        self._error_streak = 0
        self._challenged: set[str] = set()

    def _norm(self, path: str) -> str:
        try:
            return self.workspace.normalize(path)
        except (ValueError, OSError):
            return path.strip()

    def reset_plan(self) -> None:
        self.plan = DesignPlan(cycle=self.cycle)
        self._challenged.discard("plan_check")
        self.on_plan(self.plan)

    def missing_files(self) -> list[str]:
        return [p for p in self.expected_files if p not in self.written and not self.workspace.file_exists(p)]

    def progress_note(self) -> str:
        """What this step has accomplished, for when its history is condensed or handed to another model."""
        parts = []
        if self.written:
            parts.append(f"Files you already wrote or edited in this step: {', '.join(sorted(self.written))}")
        if self.plan.tasks:
            parts.append("Plan tasks already added: " + "; ".join(f"{t.id}: {t.title}" for t in self.plan.tasks))
        if self.failing_check:
            parts.append(f"Last failing check: `{self.failing_check}`")
        return "\n".join(parts)

    async def execute(self, name: str, args: dict[str, Any], *, final_turn: bool = False) -> ToolResult:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            return _misuse(f"Unknown tool '{name}'.")
        try:
            return await handler(args, final_turn)
        except Exception as exc:  # A bad call must reach the model as feedback, never end the run
            await self.note(f"\n[Tool] {name} failed: {exc}")
            return _failed(str(exc) or type(exc).__name__)

    # ── Inspection ───────────────────────────────────────────────────────────

    async def _list_project_files(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        tree = await asyncio.to_thread(self.workspace.tree_summary, 500, self.output_limit)
        await self.note("\n[Tool] list_project_files() ✓")
        return ToolResult(tree, meta={"tool": "list_project_files"})

    async def _read_file(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        raw = as_text(args.get("path")).strip()
        if not raw:
            return _misuse("read_file requires 'path'.")
        rel = self.workspace.normalize(raw)
        if not self.workspace.file_exists(rel):
            similar = await asyncio.to_thread(self.workspace.find_similar_paths, rel)
            hint = f" Did you mean: {', '.join(similar)}?" if similar else ""
            await self.note(f"\n[Tool] read_file('{rel}') → not found{hint}")
            return _failed(f"File not found: '{rel}'.{hint}")

        start, end = as_int(args.get("start_line")), as_int(args.get("end_line"))
        if end is None and isinstance(args.get("start_line"), str):
            if span := re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*", args["start_line"]):
                end = int(span.group(2))
        start = start if start and start > 1 else None
        end = end if end and end > 0 else None
        key: ReadKey = (rel.lower(), start, end)
        self.read_counts[key] = self.read_counts.get(key, 0) + 1
        if self.read_counts[key] >= 3:
            await self.note(f"\n[Loop Guard] Blocked redundant re-read of '{rel}'")
            return ToolResult(
                f"You already read these exact lines of '{rel}' twice and they have not changed. "
                f"Use what you have: make your edit, or call `{self.required_tool}`.",
                ok=False,
            )
        text = await asyncio.to_thread(self.workspace.read_numbered, rel, start, end, self.output_limit)
        if _INSTALLED_RE.search(rel):
            text = filter_lines(text)
        await self.note(f"\n[Tool] read_file('{rel}' L{start or 1}-{end or 'end'}) → {len(text):,} chars")
        return ToolResult(f"{rel} {text}", meta={"tool": "read_file", "path": rel, "start": start, "end": end})

    async def _search_in_files(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        query = as_text(args.get("query")).strip()
        if not query:
            return _misuse("search_in_files requires 'query'.")
        matches = await asyncio.to_thread(self.workspace.search_in_files, query)
        await self.note(f"\n[Tool] search_in_files('{query}') → {len(matches)} match(es)")
        return ToolResult("\n".join(matches) or f"No matches for '{query}'.", meta={"tool": "search_in_files"})

    async def _look_up(self, name: str, answer: Callable[[Researcher], Awaitable[str]]) -> ToolResult:
        if self.researcher is None:
            return _misuse(f"{name} is not available in this step.")
        try:
            return ToolResult(await answer(self.researcher), meta={"tool": name})
        except LookupFailed as exc:
            await self.note(f"\n[Lookup] {name} ✗ {exc}")
            return _failed(str(exc))

    async def _lookup_package(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        registry, name = as_text(args.get("registry")), as_text(args.get("name"))
        return await self._look_up("lookup_package", lambda r: r.package(registry, name))

    async def _research(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        question = as_text(args.get("question"))
        return await self._look_up("research", lambda r: r.research(question))

    async def _read_source(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        source, question = as_text(args.get("source")), as_text(args.get("question"))
        return await self._look_up("read_source", lambda r: r.read_source(source, question))

    # ── Changes ──────────────────────────────────────────────────────────────

    async def _record_write(self, tool: str, rel: str, content: str, summary: str) -> ToolResult:
        ext = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
        self.written[rel] = FileArtifact(path=rel, content=content, language=ext)
        low = rel.lower()
        self.read_counts = {k: v for k, v in self.read_counts.items() if k[0] != low}
        await self.emit("files_updated", {"paths": [rel]})
        problem = check_syntax(rel, content)
        await self.note(f"\n[Tool] {tool}('{rel}') ✓ {summary}" + (f" | ⚠ {problem}" if problem else ""))
        warning = f"\nWARNING: the file now has a syntax problem. {problem}. Fix it before continuing." if problem else ""
        return ToolResult(f"OK: {rel} {summary}{warning}", meta={"tool": tool, "path": rel})

    async def _write_file(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        path = as_text(args.get("path")).strip()
        if not path or args.get("content") is None:
            return _misuse("write_file requires both 'path' and 'content'.")
        content = as_text(args["content"])
        rel = self.workspace.write_text(path, content)
        where = "saved to disk" if self.workspace.persist else "staged in memory"
        return await self._record_write("write_file", rel, content, f"{len(content):,} chars {where}")

    async def _edit_file(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        path = as_text(args.get("path")).strip()
        if not path or args.get("target") is None or args.get("replacement") is None:
            return _misuse("edit_file requires 'path', 'target' and 'replacement'.")
        rel = self.workspace.normalize(path)
        updated, count = self.workspace.edit_file(
            rel, as_text(args["target"]), as_text(args["replacement"]), bool(as_bool(args.get("replace_all")))
        )
        return await self._record_write("edit_file", rel, updated, f"{count} replacement(s)")

    async def _run_command(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        command = as_text(args.get("command")).strip()
        if not command:
            return _misuse("run_command requires 'command'.")
        if script := inline_script(command):
            return await self._run_script({"language": script[0], "code": script[1]}, final_turn)
        await self.note(f"\n[Tool] run_command('{command}') running...")
        res = await self.workspace.run_command(
            command,
            timeout_sec=self.config.command_timeout_sec,
            max_output_chars=min(14_000, self.output_limit),
            cancel_event=self.cancel_event,
        )
        # Piped commands can hide Maven's exit code
        self.command_failed = res["exit_code"] != 0 or "BUILD FAILURE" in f"{res['stdout']}\n{res['stderr']}"
        self.last_command = res
        return await self._report_run("run_command", command, res, self.command_failed)

    async def _run_script(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        language, code = as_text(args.get("language")).strip().lower(), as_text(args.get("code"))
        if not code.strip():
            return _misuse("run_script requires 'language' and 'code'.")
        await self.note(f"\n[Tool] run_script({language}) running...\n{code.strip()[:1500]}")
        res = await self.workspace.run_script(
            language,
            code,
            timeout_sec=self.config.command_timeout_sec,
            max_output_chars=min(14_000, self.output_limit),
            cancel_event=self.cancel_event,
        )
        return await self._report_run("run_script", res["command"], res, res["exit_code"] != 0)

    async def _report_run(self, tool: str, command: str, res: dict[str, Any], failed: bool) -> ToolResult:
        self.read_counts.clear()  # It may have changed any file
        await self.emit("files_updated", {"paths": []})
        res["stdout"], res["stderr"] = filter_lines(res["stdout"]), filter_lines(res["stderr"])
        nudge = await self._assess(command, f"{res['stdout']}\n{res['stderr']}", failed)

        status = "timed out" if res["timed_out"] else f"exit {res['exit_code']}"
        error_line = self._error_signature if failed else ""
        await self.note(
            f"[Tool] {tool} {'✗' if failed else '✓'} {status} ({res['elapsed_sec']}s)"
            + (f" | {error_line[:140]}" if error_line else "")
        )
        sections = [f"$ {command}\n{status} in {res['elapsed_sec']}s"]
        sections += [f"--- {name} ---\n{res[name].strip()}" for name in ("stdout", "stderr") if res[name].strip()]
        if len(sections) == 1:
            sections.append("(no output)")
        return ToolResult(
            "\n".join(sections), ok=not failed, meta={"tool": tool, "command": command}, nudge=nudge
        )

    async def _assess(self, command: str, blob: str, failed: bool) -> str:
        """Track failing checks and repeated errors; return a nudge for the model when one is warranted."""
        if failed:
            if is_check_command(command):
                self.failing_check = command
                self._failure_ran_tests = bool(_RAN_TESTS_RE.search(blob))
            lines = [ln.strip() for ln in blob.splitlines() if ln.strip() and not _NOISE_RE.search(ln)]
            signature = next((ln for ln in lines if _ERROR_LINE_RE.search(ln)), lines[-1] if lines else "")[:160]
            self._error_streak = self._error_streak + 1 if signature and signature == self._error_signature else 1
            self._error_signature = signature
            if self._error_streak < 3:
                return ""
            self._error_streak = 0
            await self.note("\n[Blind-Spot Check] Same error 3x — nudging model to re-audit the root cause")
            return (
                f"[BLIND-SPOT CHECK] You have hit the same error 3 times in a row:\n`{signature}`\n"
                "Stop assuming the code looks valid. Re-read the exact failing statement character by character "
                "(brackets, quotes, commas, types, imports), consider that your diagnosis of the cause is wrong, "
                "and fix the root cause directly instead of writing diagnostic scripts."
            )

        self._error_signature = ""
        self._error_streak = 0
        if not is_check_command(command):
            return ""
        ran_tests = is_test_command(command) and (_RAN_TESTS_RE.search(blob) or not _NO_TESTS_RE.search(blob))
        if ran_tests or not is_test_command(command):
            self.on_working_command(command)
        # A clean compile does not clear failing tests. A project without tests yet can only fail to build,
        # so there the test command passing is enough.
        if ran_tests or not is_test_command(self.failing_check) or (is_test_command(command) and not self._failure_ran_tests):
            self.failing_check = ""
        if (
            ran_tests
            and self.role == AgentRole.ENGINEER
            and (self.written or self.expected_files)
            and not self.missing_files()
        ):
            return (
                "[TESTS GREEN — SUBMIT NOW] All target files exist and your test run passed. "
                f"If the task's criteria are met, call `{self.required_tool}` on your next turn."
            )
        return ""

    # ── Planning ─────────────────────────────────────────────────────────────

    async def _set_plan_overview(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        title, summary = as_text(args.get("title")).strip(), as_text(args.get("summary")).strip()
        if not title or not summary:
            return _misuse("set_plan_overview requires 'title', 'summary' and 'architecture'.")
        self.plan.title, self.plan.summary = title, summary
        self.plan.architecture = as_text(args.get("architecture")).strip()
        self.on_plan(self.plan)
        await self.note(f"\n[Tool] set_plan_overview('{title}') ✓")
        await self.emit("state")
        if excerpt := unfinished_wording(self.plan.architecture):
            return ToolResult(
                f"The overview is saved, but its architecture still debates a decision: \"...{excerpt}...\". "
                "Call set_plan_overview again with only the final decisions, then add the tasks."
            )
        return ToolResult("OK: overview set. Now call add_design_task for each task.")

    async def _add_design_task(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        title, description = as_text(args.get("title")).strip(), as_text(args.get("description")).strip()
        if not title or not description:
            return _misuse("add_design_task requires 'id', 'title' and 'description'.")
        task = DesignTask(
            id=as_text(args.get("id")).strip() or f"T{len(self.plan.tasks) + 1}",
            title=title,
            description=description,
            acceptance_criteria=as_str_list(args.get("acceptance_criteria")),
            target_files=[self._norm(p) for p in as_str_list(args.get("target_files"), split_commas=True)],
        )
        existing = next((i for i, t in enumerate(self.plan.tasks) if t.id.lower() == task.id.lower()), None)
        if existing is None:
            self.plan.tasks.append(task)
        else:
            self.plan.tasks[existing] = task
        self.on_plan(self.plan)
        verb = "added" if existing is None else "replaced"
        await self.note(f"\n[Tool] add_design_task({task.id}: '{title}' · {len(task.target_files)} file(s)) ✓ {verb}")
        await self.emit("state")
        if excerpt := unfinished_wording(_task_text(task)):
            return ToolResult(
                f"Task {task.id} is saved, but it still debates a decision: \"...{excerpt}...\". The Engineer would reopen "
                f"that question. Call add_design_task again with id {task.id}: state only the final behavior, leave out the "
                "options you rejected, and make every acceptance criterion agree with it."
            )
        return ToolResult(
            f"OK: task {task.id} {verb}; the plan now has {len(self.plan.tasks)} task(s). "
            "If a case in it still has two possible behaviors, or a criterion disagrees with the description, "
            "call add_design_task again with the same id and the corrected text."
        )

    # ── Completion ───────────────────────────────────────────────────────────

    def _challenge(self, key: str, text: str, final_turn: bool) -> Optional[ToolResult]:
        """Push back once on a doubtful submission. Repeating it is accepted, so nothing can deadlock."""
        if final_turn or key in self._challenged:
            return None
        self._challenged.add(key)
        return _failed(text)

    def _challenge_failing_check(self, claim: str, final_turn: bool) -> Optional[ToolResult]:
        if not self.failing_check:
            return None
        return self._challenge(
            "failing_check",
            f"You are {claim}, but `{self.failing_check}` failed and has not passed since. Resolve that first. "
            f"If the failure is genuinely unrelated to this work, call `{self.required_tool}` again and explain why.",
            final_turn,
        )

    async def _finalize_design_plan(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        if not self.plan.tasks:
            return _misuse("Add at least one task with add_design_task before calling finalize_design_plan.")
        drafts = [f'{t.id}: "...{x}..."' for t in self.plan.tasks if (x := unfinished_wording(_task_text(t)))]
        if drafts and (
            pushback := self._challenge(
                "unfinished_wording",
                "These tasks still debate a decision instead of stating it:\n" + "\n".join(drafts)
                + "\nCall add_design_task again for each one with only the final behavior, then finalize.",
                final_turn,
            )
        ):
            return pushback
        if len(self.plan.tasks) >= _CHECK_PLANS_FROM and "plan_check" not in self._challenged and not final_turn:
            self._challenged.add("plan_check")
            await self.note("\n[Plan Check] Looking for contradictions and missed pitfalls before the hand-off")
            return ToolResult(_PLAN_CHECK)
        self.plan.title = self.plan.title or "Design Plan"
        self.plan.plan_finalized = True
        await self.note(f"\n[Tool] finalize_design_plan() ✓ {len(self.plan.tasks)} task(s) locked in")
        return ToolResult("Accepted.", complete=True)

    async def _submit_task_deliverable(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        summary = as_text(args.get("summary")).strip()
        body = as_text(args.get("deliverable_markdown")).strip() or summary
        if not body:
            return _misuse("submit_task_deliverable requires 'summary' and 'deliverable_markdown'.")
        if missing := self.missing_files():
            text = f"Target files not written yet: {', '.join(missing)}. Write them with write_file before submitting."
            if not self.written and not final_turn:
                return _misuse(text)
            if pushback := self._challenge("missing_files", f"{text} If one is truly unnecessary, submit again and say why.", final_turn):
                return pushback
        if pushback := self._challenge_failing_check("submitting", final_turn):
            return pushback
        await self.note("\n[Tool] submit_task_deliverable() ✓ handed off to QA")
        return ToolResult("Accepted.", complete=True, args={"summary": summary, "deliverable_markdown": body})

    async def _submit_verdict(self, args: dict[str, Any], final_turn: bool, flag: str, words: tuple[str, str]) -> ToolResult:
        positive = as_bool(args.get(flag))
        if positive is None:
            return _misuse(f"{self.required_tool} requires a boolean '{flag}' (true or false).")
        if positive and (pushback := self._challenge_failing_check(f"about to report {words[0]}", final_turn)):
            return pushback
        await self.note(f"\n[Tool] {self.required_tool}({words[0] if positive else words[1]}) ✓")
        return ToolResult("Accepted.", complete=True, args={**args, flag: positive})

    async def _submit_qa_verdict(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        if as_bool(args.get("passed")) is False and not self.failing_check and not final_turn and "fail_check" not in self._challenged:
            self._challenged.add("fail_check")
            await self.note("\n[QA Check] Confirming that each issue is worth sending the task back")
            return ToolResult(_FAIL_CHECK)
        return await self._submit_verdict(args, final_turn, "passed", ("PASS", "FAIL"))

    async def _submit_design_review(self, args: dict[str, Any], final_turn: bool) -> ToolResult:
        return await self._submit_verdict(args, final_turn, "approved", ("APPROVED", "REJECTED"))
