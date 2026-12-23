"""Pipeline: Director plans, Engineer and QA iterate on each task, Design Review signs off or sends it back."""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from typing import Any, Awaitable, Callable, Optional

from .agent import AgentStep, RoleTurnResult
from .coerce import as_bool, as_score, as_str_list, as_text
from .context import char_share
from .models import (
    DONE_STATUSES,
    AgentRole,
    DesignPlan,
    DesignTask,
    FeedEntry,
    FileArtifact,
    LookupRecord,
    OrchestratorConfig,
    QAVerdict,
    ReviewVerdict,
    RunState,
    RunStatus,
    TaskRevision,
    TaskStatus,
    TelemetrySnapshot,
)
from .ollama_client import OllamaClient
from .prompts import (
    DIRECTOR_SYSTEM,
    ENGINEER_SYSTEM,
    QA_SYSTEM,
    REVIEW_SYSTEM,
    build_director_prompt,
    build_engineer_prompt,
    build_qa_prompt,
    build_review_prompt,
)
from .reference import ReferenceLibrary
from .research import Reader, Researcher
from .secret_store import load_key
from .storage import save_run
from .workspace import WorkspaceManager

log = logging.getLogger(__name__)

EventCallback = Callable[[str, dict], Awaitable[None] | None]
OVERVIEW_FILE = "DESIGN_OVERVIEW.md"


def code_block(content: str, language: str = "") -> str:
    """Fence content with more backticks than it contains, so nested Markdown cannot break out."""
    longest = max((len(run) for run in re.findall(r"`{3,}", content)), default=2)
    fence = "`" * (longest + 1)
    return f"{fence}{language}\n{content}\n{fence}"


def _qa_from_args(args: dict[str, Any], iteration: int) -> QAVerdict:
    passed = bool(as_bool(args.get("passed")))
    return QAVerdict(
        passed=passed,
        score=as_score(args.get("score"), 90 if passed else 55),
        summary=as_text(args.get("summary")).strip() or ("QA Passed" if passed else "QA Failed"),
        issues=as_str_list(args.get("issues")),
        fix_instructions=as_text(args.get("fix_instructions")),
        iteration=iteration,
    )


def _review_from_args(args: dict[str, Any], cycle: int) -> ReviewVerdict:
    approved = bool(as_bool(args.get("approved")))
    return ReviewVerdict(
        approved=approved,
        score=as_score(args.get("score"), 92 if approved else 60),
        summary=as_text(args.get("summary")).strip() or ("Design Approved" if approved else "Revisions Required"),
        critical_gaps=as_str_list(args.get("critical_gaps")),
        affected_task_ids=as_str_list(args.get("affected_task_ids"), split_commas=True),
        revision_instructions=as_text(args.get("revision_instructions")),
        cycle=cycle,
    )


def _affected_ids(plan: DesignPlan, review: ReviewVerdict) -> set[str]:
    """Ids of plan tasks the review flagged. Matches "T3", "t3" or "Task T3: ..."; if none match, all are."""
    text = " ".join(review.affected_task_ids).lower()
    hits = {t.id for t in plan.tasks if re.search(rf"(?<![\w-]){re.escape(t.id.lower())}(?![\w-])", text)}
    return hits or {t.id for t in plan.tasks}


def merge_revision(plan: DesignPlan, previous: DesignPlan) -> None:
    """Complete a revised plan with everything the Director left out because it does not change."""
    if plan.architecture.strip(" .\"'").lower() in ("", "unchanged"):
        plan.architecture = previous.architecture
    listed = {t.id.lower() for t in plan.tasks}
    kept = [t.model_copy(deep=True) for t in previous.tasks if t.id.lower() not in listed]
    for task in kept:
        if task.status != TaskStatus.PASSED:
            task.status = TaskStatus.PENDING  # Never verified, so it gets another attempt
            task.qa_iteration = 0
    plan.tasks = kept + plan.tasks


def carry_over_progress(plan: DesignPlan, previous: DesignPlan, review: ReviewVerdict) -> None:
    """Keep finished, unaffected tasks done in a revised plan, and retain history for the others."""
    affected = _affected_ids(previous, review)
    old_by_id = {t.id.lower(): t for t in previous.tasks}
    for task in plan.tasks:
        old = old_by_id.get(task.id.lower())
        if old is None:
            continue
        # The Director may reuse an id for different work, which must not inherit "passed"
        same_work = task.title.strip().lower() == old.title.strip().lower() or (
            bool(task.target_files) and set(task.target_files) <= set(old.target_files)
        )
        if not same_work:
            continue
        task.revisions = list(old.revisions)
        task.qa_history = list(old.qa_history)
        task.current_files = list(old.current_files)
        if old.status == TaskStatus.PASSED and old.id not in affected:
            task.current_output = old.current_output
            task.qa_iteration = old.qa_iteration
            task.status = TaskStatus.PASSED


def _without_file_contents(task: DesignTask) -> str:
    """The Engineer's own words, without the code appended after them for exports and diffs."""
    starts = [task.current_output.find(f"\n\n#### `{f.path}`\n") for f in task.current_files]
    return task.current_output[: min((s for s in starts if s >= 0), default=None)]


def build_assembled_markdown(state: RunState, with_code: bool = True) -> str:
    """Compile the Director's plan and all task deliverables into one Markdown document."""
    plan = state.plan
    if not plan:
        return "_No design plan generated yet._"
    lines = [
        f"# {plan.title or 'Assembled Design'}",
        "",
        "> **Prompt:** " + state.prompt.replace("\n", "\n> "),
        f"> **Cycle:** {state.macro_cycle} · **Status:** {state.status.value.upper()}",
        "",
    ]
    if plan.summary:
        lines += ["## Executive Summary", "", plan.summary, ""]
    if plan.architecture:
        lines += ["## Architecture & Approach", "", plan.architecture, ""]
    lines += ["---", "", "## Task Deliverables", ""]
    for t in plan.tasks:
        badge = ""
        if t.qa_history:
            last = t.qa_history[-1]
            badge = f" — QA {'PASS' if last.passed else 'FAIL'} ({last.score}/100)"
        lines += [f"### {t.id}: {t.title} `[{t.status.value.upper()}{badge}]`", ""]
        if t.current_files:
            lines += ["**Generated Files:** " + ", ".join(f"`{f.path}`" for f in t.current_files), ""]
        lines += [(t.current_output if with_code else _without_file_contents(t)) or "_Not started yet._", ""]
    if state.review_history:
        rev = state.review_history[-1]
        verdict = "APPROVED" if rev.approved else "REJECTED"
        lines += ["---", "", f"## Final Design Review (`{verdict}` · {rev.score}/100)", "", rev.summary, ""]
        lines += [f"- {gap}" for gap in rev.critical_gaps]
    if state.lookups:
        lines += ["", "---", "", "## Outside Sources Used", ""]
        lines += [f"- {r.question}: `{r.sources.replace('`', '')}`" for r in state.lookups]
    return "\n".join(lines)


class OrchestratorEngine:
    """Owns run state and drives the four-agent pipeline."""

    def __init__(self, config: OrchestratorConfig, ollama: OllamaClient, workspace: WorkspaceManager) -> None:
        self.config = config
        self.ollama = ollama
        self.workspace = workspace
        self.library = ReferenceLibrary()
        self.state = RunState()
        self.cancel_event = asyncio.Event()
        self.force_approve_requested = False

        self._task: Optional[asyncio.Task[None]] = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._pending_guidance: list[str] = []
        self._listeners: list[EventCallback] = []
        self._background: set[asyncio.Task[Any]] = set()
        self._run_start_time = 0.0
        self._last_tps_sample = 0.0
        self._search_key = ""

    # ── Events ───────────────────────────────────────────────────────────────

    def subscribe(self, cb: EventCallback) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def unsubscribe(self, cb: EventCallback) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    async def emit(self, event_type: str, payload: Optional[dict] = None) -> None:
        for cb in list(self._listeners):
            try:
                res = cb(event_type, payload or {})
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                log.exception("Listener failed on '%s'", event_type)

    def _emit_soon(self, event_type: str) -> None:
        task = asyncio.create_task(self.emit(event_type))
        self._background.add(task)  # The event loop only keeps weak references
        task.add_done_callback(self._background.discard)

    async def note(self, line: str) -> None:
        """Append a harness line to the live console."""
        text = self.state.live_stream_text
        self.state.live_stream_text = f"{text}{'' if not text or text.endswith(chr(10)) else chr(10)}{line}\n"
        await self.emit("token")

    def sample_speed(self, tps: float, force: bool = False) -> None:
        now = time.perf_counter()
        tele = self.state.telemetry
        tele.elapsed_sec = round(now - self._run_start_time, 1)
        if tps > 0 and (force or now - self._last_tps_sample >= 0.45):
            self._last_tps_sample = now
            tele.tps_history = [*tele.tps_history[-47:], round(tps, 1)]

    # ── Lookups ──────────────────────────────────────────────────────────────

    def researcher(self, read: Reader) -> Researcher:
        self._set_guard()  # A key or documentation may have been added since the run started
        return Researcher(
            read,
            self.note,
            self.library,
            online=self.config.online_lookups,
            search_key=self._search_key,
            user_text=self._user_text(),
            log=lambda question, sources: self.state.lookups.append(LookupRecord(question=question, sources=sources)),
        )

    def _user_text(self) -> str:
        return "\n".join([self.state.prompt, *self.state.guidance, *self._pending_guidance])

    def _set_guard(self) -> None:
        """Strict command and file rules apply to every role as soon as outside text can reach any of them."""
        self._search_key = load_key() if self.config.online_lookups else ""
        self.workspace.guarded = bool(self._search_key or self.state.lookups or self.library.installed())
        self.workspace.user_text = self._user_text()

    # ── Run control ──────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def pause(self) -> None:
        """Takes effect at the next turn boundary."""
        if self.state.status == RunStatus.RUNNING:
            self._resume_event.clear()
            self.state.status = RunStatus.PAUSED
            save_run(self.state)
            self._emit_soon("state")

    def resume(self) -> None:
        if self.state.status == RunStatus.PAUSED:
            self.state.status = RunStatus.RUNNING
            self._resume_event.set()
            self._emit_soon("state")

    def stop(self) -> None:
        if self.cancel_event.is_set():
            return  # Already stopping; a second cancel would interrupt the final save
        self.cancel_event.set()
        self._resume_event.set()
        if self._task and not self._task.done():
            self._task.cancel()

    async def wait_stopped(self) -> None:
        if self._task:
            await asyncio.wait({self._task}, timeout=8.0)

    def force_approve_current_task(self) -> None:
        self.force_approve_requested = True

    def inject_guidance(self, text: str) -> None:
        if cleaned := text.strip():
            self._pending_guidance.append(cleaned)

    def consume_guidance(self) -> str:
        """Return newly injected guidance and remember it for all later steps of the run."""
        text = "\n".join(self._pending_guidance)
        self.state.guidance.extend(self._pending_guidance)
        self._pending_guidance.clear()
        self.workspace.user_text = self._user_text()
        return text

    def _standing_guidance(self) -> str:
        self.consume_guidance()
        return "\n".join(f"- {g}" for g in self.state.guidance)

    async def check_gates(self) -> None:
        """Honour pause and stop between turns."""
        if not self._resume_event.is_set():
            paused_at = time.perf_counter()
            self.state.telemetry.phase = "paused"
            await self.emit("state")
            await self._resume_event.wait()
            self._run_start_time += time.perf_counter() - paused_at
        if self.cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")

    def load_saved_run(self, saved: RunState) -> None:
        if self.is_running:
            raise RuntimeError("Stop the active run before loading a saved run.")
        if saved.status in (RunStatus.RUNNING, RunStatus.PAUSED):
            # The app was closed mid-run; nothing is executing, so make the run resumable
            saved.status = RunStatus.STOPPED
            saved.active_role = None
            saved.telemetry.phase = "idle"
        self.state = saved
        if saved.project_folder:
            try:
                self.workspace.set_folder(saved.project_folder)
            except (ValueError, OSError):
                log.warning("Project folder of run %s is missing: %s", saved.run_id, saved.project_folder)
        self._emit_soon("state")

    def validate_before_start(self, prompt: str) -> Optional[str]:
        if not prompt.strip():
            return "Please enter a prompt describing what you want to design or build."
        for role in AgentRole:
            rc = self.config.roles.get(role)
            if not rc or not rc.model.strip():
                return f"Please select an Ollama model for {role.value.title()} in Model Settings."
        return None

    async def start(self, prompt: str, project_folder: str = "") -> None:
        self._ensure_startable(prompt)
        if project_folder:
            self.workspace.set_folder(project_folder, create_if_missing=True)
        self.workspace.staged.clear()
        self._pending_guidance.clear()
        self.state = RunState(
            run_id=f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            prompt=prompt.strip(),
            project_folder=str(self.workspace.root or ""),
            macro_cycle=1,
            telemetry=TelemetrySnapshot(),
        )
        await self._launch(elapsed=0.0)

    async def resume_from_saved_state(self) -> None:
        """Continue a stopped or errored run from its first unfinished step."""
        if not self.can_resume_run:
            raise ValueError("No resumable stopped or errored run is loaded.")
        self._ensure_startable(self.state.prompt)
        if self.state.project_folder:
            self.workspace.set_folder(self.state.project_folder, create_if_missing=True)
        else:
            self.state.project_folder = str(self.workspace.root or "")
        self.state.error_message = ""
        await self._launch(elapsed=self.state.telemetry.elapsed_sec)

    def _ensure_startable(self, prompt: str) -> None:
        if self.is_running:
            raise RuntimeError("An orchestration run is already in progress.")
        if err := self.validate_before_start(prompt):
            raise ValueError(err)
        self.ollama.set_base_url(self.config.ollama_url)

    async def _launch(self, elapsed: float) -> None:
        self.cancel_event.clear()
        self._resume_event.set()
        self.force_approve_requested = False
        self._run_start_time = time.perf_counter() - elapsed
        self._last_tps_sample = 0.0

        self.workspace.write_enabled = self.config.write_files_to_disk
        self._set_guard()
        if not self.workspace.persist and self.state.plan:
            # In-memory runs have no files on disk, so restore them from the saved deliverables
            for task in self.state.plan.tasks:
                self.workspace.staged.update({f.path: f.content for f in task.current_files})

        self.state.status = RunStatus.RUNNING
        self.state.telemetry.phase = "loading_model"
        save_run(self.state)
        self._task = asyncio.create_task(self._run_pipeline())
        self._task.add_done_callback(self._on_task_done)
        await self.emit("state")

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        # Only reachable while "running" if the task was cancelled before its first step
        if self.state.status in (RunStatus.RUNNING, RunStatus.PAUSED):
            self.state.status = RunStatus.STOPPED
            save_run(self.state)
            self._emit_soon("state")

    @property
    def can_resume_run(self) -> bool:
        return (
            not self.is_running
            and self.state.status in (RunStatus.ERROR, RunStatus.STOPPED)
            and bool(self.state.prompt.strip())
        )

    def _was_rejected(self) -> bool:
        """True when the current plan's own review rejected it and the Director has not replanned yet."""
        plan, reviews = self.state.plan, self.state.review_history
        return bool(plan and reviews and reviews[-1].cycle == plan.cycle and not reviews[-1].approved)

    def resume_target_label(self) -> str:
        """Describe the exact point a stopped or errored run will resume from."""
        plan = self.state.plan
        if not plan or not plan.is_ready:
            return "Resume Director"
        if self._was_rejected():
            return f"Resume Director (Cycle {plan.cycle + 1})"
        task = next((t for t in plan.tasks if t.status not in DONE_STATUSES), None)
        if not task:
            return "Resume Final Review"
        if task.status == TaskStatus.QA_REVIEW and task.current_output:
            return f"Resume QA ({task.id})"
        return f"Resume {task.id}"

    async def select_fallback_model(self, exclude: set[str]) -> Optional[str]:
        """Pick another tool-capable model: the configured fallback, then team models, then any installed."""
        try:
            installed = {m.name: m for m in await self.ollama.list_models(include_context=False)}
        except Exception:
            log.warning("Could not list models for fallback selection", exc_info=True)
            installed = {}
        preferred = [self.config.fallback_model.strip()]
        preferred += [self.config.roles[r].model.strip() for r in AgentRole]
        for name in [*preferred, *installed]:
            if not name or name in exclude:
                continue
            if not installed or (name in installed and installed[name].supports_tools):
                return name
        return None

    # ── Pipeline ─────────────────────────────────────────────────────────────

    async def _run_pipeline(self) -> None:
        try:
            for model in self.config.context_reload_models():
                await self.note(
                    f"[Performance] {model} is assigned to roles with different context limits, so Ollama reloads "
                    "it at every handoff. Give those roles the same limit to avoid that."
                )
            await self._run_cycles()
        except asyncio.CancelledError:
            self.state.status = RunStatus.STOPPED
            await self._conclude("idle")
        except Exception as exc:
            log.exception("Run failed")
            self.state.status = RunStatus.ERROR
            self.state.error_message = str(exc) or type(exc).__name__
            await self._conclude("error", chime="error")

    async def _run_cycles(self) -> None:
        plan = self.state.plan
        resume_plan = plan is not None and plan.is_ready
        cycle = max(1, self.state.macro_cycle)
        if resume_plan and self._was_rejected():
            cycle = plan.cycle + 1
            resume_plan = False

        # A resumed run always gets the cycle it was promised, even if the limit was lowered since
        for cycle in range(cycle, max(cycle, self.config.max_macro_cycles) + 1):
            await self.check_gates()
            self.state.macro_cycle = cycle
            self._set_active_task(None)
            if not resume_plan:
                await self._plan(cycle)
            resume_plan = False

            plan = self.state.plan
            for index, task in enumerate(plan.tasks):
                if task.status not in DONE_STATUSES:
                    self._set_active_task(task, index)
                    await self._run_task(plan, task, cycle)
            self._set_active_task(None)

            if await self._final_review(plan, cycle):
                break
        await self._complete()

    def _set_active_task(self, task: Optional[DesignTask], index: int = -1) -> None:
        self.state.active_task_id = task.id if task else None
        self.state.active_task_index = index

    def _num_ctx(self, role: AgentRole) -> int:
        return self.config.roles[role].num_ctx

    async def _tree(self, role: AgentRole) -> str:
        limit = min(12_000, char_share(self._num_ctx(role), 0.1))
        return await asyncio.to_thread(self.workspace.tree_summary, 300, limit)

    async def _step(self, role: AgentRole, system: str, prompt: str, title: str, files: Optional[list[str]] = None) -> RoleTurnResult:
        return await AgentStep(self, role, system, prompt, title, files).run()

    async def _plan(self, cycle: int) -> None:
        """Have the Director create or revise the plan. The last finalized plan survives an interruption."""
        if self.state.plan and self.state.plan.is_ready:
            self.state.prior_plan = self.state.plan
        previous = self.state.prior_plan
        review = self.state.review_history[-1] if self.state.review_history else None

        prompt = build_director_prompt(
            user_prompt=self.state.prompt,
            workspace_tree=await self._tree(AgentRole.DIRECTOR),
            cycle=cycle,
            previous_plan=previous,
            review_verdict=review,
            user_guidance=self._standing_guidance(),
        )
        verb = "creating" if cycle == 1 else "revising"
        res = await self._step(AgentRole.DIRECTOR, DIRECTOR_SYSTEM, prompt, f"Cycle {cycle} · Director {verb} Design Plan")
        plan = res.plan
        if plan is None or not plan.tasks:
            raise RuntimeError("Director finalized the plan without adding any tasks.")
        if previous and review:
            carry_over_progress(plan, previous, review)
            merge_revision(plan, previous)
        self.state.plan = plan
        self.state.prior_plan = None
        listing = "\n".join(f"- **{t.id}**: {t.title}" for t in plan.tasks)
        self._add_feed(
            AgentRole.DIRECTOR,
            res,
            f"Design Plan (Cycle {cycle}): {plan.title}",
            f"{len(plan.tasks)} tasks planned · {plan.summary[:150]}",
            f"**{plan.title}**\n\n{plan.summary}\n\n{listing}",
        )
        await self._checkpoint()

    async def _run_task(self, plan: DesignPlan, task: DesignTask, cycle: int) -> None:
        self.force_approve_requested = False
        max_loops = self.config.max_qa_loops
        feedback = task.qa_history[-1] if task.qa_history and not task.qa_history[-1].passed else None
        audit_first = task.status == TaskStatus.QA_REVIEW and bool(task.current_output)

        start = max(1, task.qa_iteration)
        if not audit_first and feedback and feedback.iteration == task.qa_iteration:
            start = min(max_loops, task.qa_iteration + 1)  # That iteration was already judged

        for iteration in range(start, max(start, max_loops) + 1):
            await self.check_gates()
            task.qa_iteration = iteration
            if audit_first:
                audit_first = False
            else:
                await self._engineer(plan, task, cycle, iteration, feedback)
            verdict = await self._audit(plan, task, cycle, iteration, feedback)
            task.qa_history.append(verdict)
            if task.revisions:
                task.revisions[-1].qa_verdict = verdict
            task.status = TaskStatus.PASSED if verdict.passed else TaskStatus.REVISING
            await self._checkpoint("task_passed" if verdict.passed else "qa_failed")
            if verdict.passed:
                return
            feedback = verdict

        task.status = TaskStatus.UNVERIFIED
        await self.note(f"\n[QA Limit] {task.id} did not pass within {max_loops} iterations; flagged for Design Review")
        await self._checkpoint()

    async def _engineer(
        self, plan: DesignPlan, task: DesignTask, cycle: int, iteration: int, feedback: Optional[QAVerdict]
    ) -> None:
        task.status = TaskStatus.ENGINEERING if iteration == 1 else TaskStatus.REVISING
        await self.emit("state")
        num_ctx = self._num_ctx(AgentRole.ENGINEER)
        review = self.state.review_history[-1] if self.state.review_history else None
        prompt = build_engineer_prompt(
            user_prompt=self.state.prompt,
            plan=plan,
            task=task,
            completed_tasks=[t for t in plan.tasks if t.id != task.id and t.current_output],
            num_ctx=num_ctx,
            workspace_tree=await self._tree(AgentRole.ENGINEER),
            api_index=await asyncio.to_thread(self.workspace.build_api_index, min(14_000, char_share(num_ctx, 0.15))),
            qa_feedback=feedback,
            review=review if iteration == 1 and task.revisions else None,
            user_guidance=self._standing_guidance(),
            working_commands=self.state.working_commands,
        )
        res = await self._step(
            AgentRole.ENGINEER,
            ENGINEER_SYSTEM,
            prompt,
            f"Cycle {cycle} · {task.id}: {task.title} · Engineer (Iter {iteration})",
            task.target_files,
        )

        task.current_files = self._current_artifacts(task.current_files, res.artifacts)
        body = as_text(res.args.get("deliverable_markdown"))
        # Include file contents so revision diffs show code changes, not just prose
        sections = [
            f"\n\n#### `{a.path}`\n{code_block(a.content, a.language)}"
            for a in task.current_files
            if a.path not in body or a.content[:60] not in body
        ]
        task.current_output = body + "".join(sections)
        task.revisions.append(TaskRevision(iteration=iteration, cycle=cycle, output_markdown=task.current_output))
        files = ", ".join(f"`{f.path}`" for f in task.current_files) or "none"
        self._add_feed(
            AgentRole.ENGINEER,
            res,
            f"{task.id}: {task.title} (Iter {iteration})",
            f"Delivered {len(task.current_files)} file(s)",
            f"{body}\n\n**Files:** {files}",
            task_id=task.id,
            iteration=iteration,
        )
        save_run(self.state)

    def _current_artifacts(self, earlier: list[FileArtifact], new: list[FileArtifact]) -> list[FileArtifact]:
        """Merge a task's files across iterations, re-reading them since commands may have changed them."""
        merged = {f.path: f for f in [*earlier, *new]}
        for path, artifact in list(merged.items()):
            try:
                artifact.content = self.workspace.load_text(path).text
            except FileNotFoundError:
                del merged[path]
            except (ValueError, OSError):
                pass
        return list(merged.values())

    async def _audit(
        self, plan: DesignPlan, task: DesignTask, cycle: int, iteration: int, previous: Optional[QAVerdict]
    ) -> QAVerdict:
        if self._take_force_approval():
            return QAVerdict(passed=True, score=100, summary="Force-approved by user.", iteration=iteration)
        task.status = TaskStatus.QA_REVIEW
        await self._checkpoint()
        prompt = build_qa_prompt(
            user_prompt=self.state.prompt,
            plan=plan,
            task=task,
            engineer_output=task.current_output,
            iteration=iteration,
            num_ctx=self._num_ctx(AgentRole.QA),
            previous_verdict=previous,
            user_guidance=self._standing_guidance(),
            working_commands=self.state.working_commands,
        )
        res = await self._step(
            AgentRole.QA, QA_SYSTEM, prompt, f"Cycle {cycle} · {task.id}: {task.title} · QA Audit (Iter {iteration})"
        )
        verdict = _qa_from_args(res.args, iteration)
        if self._take_force_approval() and not verdict.passed:
            verdict.passed = True
            verdict.summary += " (Force-approved by user)"
        details = [f"**Verdict:** {'PASS' if verdict.passed else 'FAIL'} ({verdict.score}/100)", verdict.summary]
        if verdict.issues:
            details.append("**Issues:**\n" + "\n".join(f"- {i}" for i in verdict.issues))
        if verdict.fix_instructions:
            details.append(f"**Fix Instructions:**\n{verdict.fix_instructions}")
        self._add_feed(
            AgentRole.QA,
            res,
            f"QA Audit {task.id} (Iter {iteration}) — {verdict.score}/100",
            verdict.summary,
            "\n\n".join(details),
            task_id=task.id,
            iteration=iteration,
            verdict="PASS" if verdict.passed else "FAIL",
        )
        return verdict

    def _take_force_approval(self) -> bool:
        requested, self.force_approve_requested = self.force_approve_requested, False
        return requested

    async def _final_review(self, plan: DesignPlan, cycle: int) -> bool:
        await self.check_gates()
        prompt = build_review_prompt(
            user_prompt=self.state.prompt,
            plan=plan,
            workspace_tree=await self._tree(AgentRole.REVIEW),
            cycle=cycle,
            num_ctx=self._num_ctx(AgentRole.REVIEW),
            user_guidance=self._standing_guidance(),
            working_commands=self.state.working_commands,
        )
        res = await self._step(
            AgentRole.REVIEW, REVIEW_SYSTEM, prompt, f"Cycle {cycle} · Final Design Review auditing the complete design"
        )
        review = _review_from_args(res.args, cycle)
        self.state.review_history.append(review)
        decision = "APPROVED" if review.approved else "REJECTED"
        details = [f"**Decision:** {decision} ({review.score}/100)", review.summary]
        if review.critical_gaps:
            details.append("**Critical Gaps:**\n" + "\n".join(f"- {g}" for g in review.critical_gaps))
        if review.revision_instructions:
            details.append(f"**Revision Instructions:**\n{review.revision_instructions}")
        self._add_feed(
            AgentRole.REVIEW,
            res,
            f"Final Design Review (Cycle {cycle}) — {review.score}/100",
            review.summary,
            "\n\n".join(details),
            verdict=decision,
        )
        if not review.approved:
            affected = _affected_ids(plan, review)
            for task in plan.tasks:
                if task.id in affected:
                    task.status = TaskStatus.NEEDS_REVISION
            await self._checkpoint("review_rejected")
        return review.approved

    async def _complete(self) -> None:
        self.state.status = RunStatus.COMPLETED
        if self.workspace.persist:
            try:
                self.workspace.write_text(OVERVIEW_FILE, build_assembled_markdown(self.state))
                await self.emit("files_updated", {"paths": [OVERVIEW_FILE]})
            except OSError as exc:
                await self.note(f"\n[Warning] Could not write {OVERVIEW_FILE}: {exc}")
        await self._conclude("completed", chime="design_approved" if self.state.approved else "")

    async def _conclude(self, phase: str, chime: str = "") -> None:
        self.state.telemetry.phase = phase
        self.state.active_role = None
        await self._checkpoint(chime)

    async def _checkpoint(self, chime: str = "") -> None:
        """Persist the run and refresh every listener."""
        save_run(self.state)
        if chime:
            await self.emit("chime", {"sound": chime})
        await self.emit("state")

    def _add_feed(
        self,
        role: AgentRole,
        res: RoleTurnResult,
        title: str,
        summary: str,
        content: str,
        *,
        task_id: Optional[str] = None,
        iteration: int = 1,
        verdict: Optional[str] = None,
    ) -> None:
        m = res.metrics
        timing = (
            f"{res.turns} turn(s) in {m.elapsed_sec:.0f}s of model time "
            f"(prompt processing {res.prompt_eval_sec:.0f}s, model loading {res.load_sec:.0f}s)"
        )
        self.state.feed.insert(
            0,
            FeedEntry(
                id=uuid.uuid4().hex[:10],
                role=role,
                model=res.model_used,
                title=title,
                summary=f"{summary}\n{timing}",
                content=content,
                thinking=m.thinking,
                cycle=self.state.macro_cycle,
                task_id=task_id,
                iteration=iteration,
                verdict=verdict,
                tokens_per_sec=round(m.tokens_per_sec, 1),
                tokens=m.completion_tokens,
                elapsed_sec=round(m.elapsed_sec, 1),
            ),
        )
