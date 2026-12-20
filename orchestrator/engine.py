"""Async 4-agent orchestration engine (Director -> Engineer <-> QA -> Final Design Review)."""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Awaitable, Callable, Optional

from .models import (
    AgentRole,
    DesignPlan,
    DesignTask,
    FeedEntry,
    OrchestratorConfig,
    QAVerdict,
    ReviewVerdict,
    RunState,
    RunStatus,
    TaskRevision,
    TaskStatus,
    TelemetrySnapshot,
    utc_now_iso,
)
from .ollama_client import OllamaClient, StreamMetrics
from .parser import (
    extract_file_artifacts,
    parse_design_plan,
    parse_qa_verdict,
    parse_review_verdict,
)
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
from .storage import save_run
from .workspace import WorkspaceManager

EventCallback = Callable[[str, dict], Awaitable[None] | None]


def build_assembled_markdown(state: RunState) -> str:
    """Compile the Director's plan and all task deliverables into one clean Markdown document."""
    if not state.plan:
        return "_No design plan generated yet._"

    lines: list[str] = [
        f"# {state.plan.title or 'Assembled Design'}",
        "",
        f"> **Prompt:** {state.prompt}",
        f"> **Cycle:** {state.macro_cycle} · **Status:** {state.status.value.upper()}",
        "",
    ]
    if state.plan.summary:
        lines += ["## Executive Summary", "", state.plan.summary, ""]
    if state.plan.architecture:
        lines += ["## Architecture & Approach", "", state.plan.architecture, ""]

    lines += ["---", "", "## Task Deliverables", ""]
    for t in state.plan.tasks:
        qa_badge = ""
        if t.qa_history:
            last = t.qa_history[-1]
            qa_badge = f" — QA {'PASS' if last.passed else 'FAIL'} ({last.score}/100)"
        lines.append(f"### {t.id}: {t.title} `[{t.status.value.upper()}{qa_badge}]`")
        lines.append("")
        if t.current_files:
            files_list = ", ".join(f"`{f.path}`" for f in t.current_files)
            lines.append(f"**Generated Files:** {files_list}")
            lines.append("")
        if t.current_output:
            lines.append(t.current_output)
        else:
            lines.append("_Pending implementation..._")
        lines.append("")

    if state.review_history:
        last_rev = state.review_history[-1]
        lines += [
            "---",
            "",
            f"## Final Design Review (`{'APPROVED' if last_rev.approved else 'REJECTED'}` · {last_rev.score}/100)",
            "",
            last_rev.summary,
            "",
        ]
    return "\n".join(lines)


class OrchestratorEngine:
    """Runs the 4-agent loop asynchronously with pause, resume, stop, and live telemetry."""

    def __init__(
        self,
        config: OrchestratorConfig,
        ollama: OllamaClient,
        workspace: WorkspaceManager,
    ) -> None:
        self.config = config
        self.ollama = ollama
        self.workspace = workspace
        self.state = RunState()

        self._task: Optional[asyncio.Task] = None
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._force_approve = False
        self._pending_guidance: list[str] = []
        self._listeners: list[EventCallback] = []
        self._run_start_time: float = 0.0
        self._last_tps_sample_time: float = 0.0

    def subscribe(self, cb: EventCallback) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def unsubscribe(self, cb: EventCallback) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    async def _emit(self, event_type: str, payload: Optional[dict] = None) -> None:
        data = payload or {}
        for cb in list(self._listeners):
            try:
                res = cb(event_type, data)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def pause(self) -> None:
        if self.state.status == RunStatus.RUNNING:
            self._resume_event.clear()
            self.state.status = RunStatus.PAUSED
            self.state.telemetry.phase = "paused"
            asyncio.create_task(self._emit("state"))

    def resume(self) -> None:
        if self.state.status == RunStatus.PAUSED:
            self.state.status = RunStatus.RUNNING
            self._resume_event.set()
            asyncio.create_task(self._emit("state"))

    def stop(self) -> None:
        self._cancel_event.set()
        self._resume_event.set()
        if self._task and not self._task.done():
            self._task.cancel()

    def force_approve_current_task(self) -> None:
        self._force_approve = True

    def inject_guidance(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self._pending_guidance.append(cleaned)

    def _consume_guidance(self) -> str:
        if not self._pending_guidance:
            return ""
        combined = "\n".join(self._pending_guidance)
        self._pending_guidance.clear()
        return combined

    def load_saved_run(self, saved: RunState) -> None:
        if self.is_running:
            raise RuntimeError("Stop the active run before loading a saved run.")
        self.state = saved
        if saved.project_folder:
            try:
                self.workspace.set_folder(saved.project_folder, create_if_missing=False)
            except Exception:
                pass
        asyncio.create_task(self._emit("state"))

    def validate_before_start(self, prompt: str) -> Optional[str]:
        if not prompt.strip():
            return "Please enter a prompt describing what you want to design or build."
        for role in (AgentRole.DIRECTOR, AgentRole.ENGINEER, AgentRole.QA, AgentRole.REVIEW):
            rc = self.config.roles.get(role)
            if not rc or not rc.model.strip():
                return f"Please select an Ollama model for {role.value.title()} in Model Settings."
        return None

    async def start(self, prompt: str, project_folder: str = "") -> None:
        if self.is_running:
            raise RuntimeError("An orchestration run is already in progress.")

        err = self.validate_before_start(prompt)
        if err:
            raise ValueError(err)

        self.ollama.set_base_url(self.config.ollama_url)
        if project_folder:
            self.workspace.set_folder(project_folder, create_if_missing=True)

        self._cancel_event.clear()
        self._resume_event.set()
        self._force_approve = False
        self._pending_guidance.clear()
        self._run_start_time = time.perf_counter()
        self._last_tps_sample_time = 0.0

        self.state = RunState(
            run_id=f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
            prompt=prompt.strip(),
            project_folder=str(self.workspace.root) if self.workspace.root else "",
            status=RunStatus.RUNNING,
            macro_cycle=1,
            telemetry=TelemetrySnapshot(phase="loading_model"),
        )
        save_run(self.state)
        await self._emit("state")

        self._task = asyncio.create_task(self._run_pipeline())

    async def _check_gates(self) -> None:
        if self._cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")
        if not self._resume_event.is_set():
            self.state.telemetry.phase = "paused"
            await self._emit("state")
            await self._resume_event.wait()
        if self._cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")

    async def _invoke_role(
        self,
        role: AgentRole,
        default_system: str,
        user_prompt: str,
        stream_title: str,
    ) -> StreamMetrics:
        await self._check_gates()

        rc = self.config.roles[role]
        system_prompt = rc.system_prompt_override.strip() or default_system

        self.state.active_role = role
        self.state.live_stream_title = stream_title
        self.state.live_stream_text = ""
        self.state.live_thinking_text = ""
        self.state.telemetry.active_role = role
        self.state.telemetry.active_model = rc.model
        self.state.telemetry.num_ctx = rc.num_ctx
        self.state.telemetry.phase = "loading_model"
        self.state.telemetry.tokens_per_sec = 0.0
        self.state.telemetry.completion_tokens = 0
        self.state.telemetry.ttft_ms = 0.0
        self.state.updated_at = utc_now_iso()
        await self._emit("state")

        async def on_token(
            delta_content: str,
            delta_thinking: str,
            live_tps: float,
            token_count: int,
            phase: str,
        ) -> None:
            if delta_content:
                self.state.live_stream_text += delta_content
            if delta_thinking:
                self.state.live_thinking_text += delta_thinking

            now = time.perf_counter()
            self.state.telemetry.phase = phase
            self.state.telemetry.tokens_per_sec = round(live_tps, 1)
            self.state.telemetry.completion_tokens = token_count
            self.state.telemetry.elapsed_sec = round(now - self._run_start_time, 1)

            if live_tps > 0 and (now - self._last_tps_sample_time) >= 0.45:
                self._last_tps_sample_time = now
                self.state.telemetry.tps_history.append(round(live_tps, 1))
                if len(self.state.telemetry.tps_history) > 48:
                    self.state.telemetry.tps_history = self.state.telemetry.tps_history[-48:]

            await self._emit("token", {"phase": phase})

        metrics = await self.ollama.stream_chat(
            model=rc.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_ctx=rc.num_ctx,
            temperature=rc.temperature,
            keep_alive=rc.keep_alive,
            on_token=on_token,
            cancel_event=self._cancel_event,
        )

        # Finalize telemetry for this step
        self.state.telemetry.prompt_tokens = metrics.prompt_tokens
        self.state.telemetry.completion_tokens = metrics.completion_tokens
        self.state.telemetry.total_prompt_tokens += metrics.prompt_tokens
        self.state.telemetry.total_completion_tokens += metrics.completion_tokens
        self.state.telemetry.tokens_per_sec = round(metrics.tokens_per_sec, 1)
        self.state.telemetry.ttft_ms = round(metrics.ttft_ms, 0)
        self.state.telemetry.load_duration_ms = round(metrics.load_duration_ms, 0)
        self.state.telemetry.elapsed_sec = round(time.perf_counter() - self._run_start_time, 1)
        if metrics.tokens_per_sec > 0:
            self.state.telemetry.tps_history.append(round(metrics.tokens_per_sec, 1))
            self.state.telemetry.tps_history = self.state.telemetry.tps_history[-48:]
        self.state.updated_at = utc_now_iso()
        return metrics

    def _add_feed(
        self,
        role: AgentRole,
        title: str,
        summary: str,
        metrics: StreamMetrics,
        *,
        cycle: int,
        task_id: Optional[str] = None,
        iteration: int = 1,
        verdict: Optional[str] = None,
    ) -> None:
        self.state.feed.insert(
            0,
            FeedEntry(
                id=uuid.uuid4().hex[:10],
                role=role,
                model=self.config.roles[role].model,
                title=title,
                summary=summary,
                content=metrics.content,
                thinking=metrics.thinking,
                cycle=cycle,
                task_id=task_id,
                iteration=iteration,
                verdict=verdict,
                tokens_per_sec=round(metrics.tokens_per_sec, 1),
                tokens=metrics.completion_tokens,
            ),
        )

    async def _run_pipeline(self) -> None:
        try:
            last_review: Optional[ReviewVerdict] = None
            previous_plan: Optional[DesignPlan] = None

            for cycle in range(1, self.config.max_macro_cycles + 1):
                await self._check_gates()
                self.state.macro_cycle = cycle
                self.state.active_task_id = None
                self.state.active_task_index = -1

                # ── 1. DIRECTOR: Create or revise Design Plan ──────────────
                ws_tree = self.workspace.tree_summary()
                director_prompt = build_director_prompt(
                    user_prompt=self.state.prompt,
                    workspace_tree=ws_tree,
                    cycle=cycle,
                    previous_plan=previous_plan,
                    review_verdict=last_review,
                    user_guidance=self._consume_guidance(),
                )
                d_title = (
                    f"Cycle {cycle} · Director creating Design Plan"
                    if cycle == 1
                    else f"Cycle {cycle} · Director revising Design Plan"
                )
                d_metrics = await self._invoke_role(
                    AgentRole.DIRECTOR, DIRECTOR_SYSTEM, director_prompt, d_title
                )
                plan = parse_design_plan(d_metrics.content, cycle=cycle)

                # Carry over passed tasks if revising and task wasn't flagged affected;
                # preserve prior revisions on affected tasks so cross-cycle diffs work too.
                if previous_plan and last_review:
                    prev_by_id = {t.id: t for t in previous_plan.tasks}
                    affected_set = set(last_review.affected_task_ids)
                    for t in plan.tasks:
                        old = prev_by_id.get(t.id)
                        if not old:
                            continue
                        t.revisions = list(old.revisions)
                        t.qa_history = list(old.qa_history)
                        if old.status == TaskStatus.PASSED and affected_set and t.id not in affected_set:
                            t.current_output = old.current_output
                            t.current_files = old.current_files
                            t.qa_iteration = old.qa_iteration
                            t.status = TaskStatus.PASSED

                self.state.plan = plan
                previous_plan = plan
                self._add_feed(
                    AgentRole.DIRECTOR,
                    f"Design Plan (Cycle {cycle}): {plan.title}",
                    f"{len(plan.tasks)} tasks planned · {plan.summary[:160]}",
                    d_metrics,
                    cycle=cycle,
                )
                save_run(self.state)
                await self._emit("state")

                # ── 2 & 3. ENGINEER <-> QA LOOP FOR EACH TASK ─────────────
                for idx, task in enumerate(plan.tasks):
                    if task.status == TaskStatus.PASSED:
                        continue

                    self.state.active_task_id = task.id
                    self.state.active_task_index = idx
                    qa_feedback: Optional[QAVerdict] = None
                    self._force_approve = False

                    for qa_iter in range(1, self.config.max_qa_loops + 1):
                        await self._check_gates()
                        task.qa_iteration = qa_iter
                        task.status = TaskStatus.ENGINEERING if qa_iter == 1 else TaskStatus.REVISING
                        await self._emit("state")

                        completed_tasks = [
                            t for t in plan.tasks if t.id != task.id and t.current_output
                        ]
                        eng_prompt = build_engineer_prompt(
                            user_prompt=self.state.prompt,
                            plan=plan,
                            task=task,
                            completed_tasks=completed_tasks,
                            qa_feedback=qa_feedback,
                            user_guidance=self._consume_guidance(),
                        )
                        e_title = (
                            f"Cycle {cycle} · {task.id}: {task.title} · Engineer (Iter {qa_iter})"
                        )
                        e_metrics = await self._invoke_role(
                            AgentRole.ENGINEER, ENGINEER_SYSTEM, eng_prompt, e_title
                        )

                        artifacts = extract_file_artifacts(e_metrics.content)
                        task.current_output = e_metrics.content
                        task.current_files = artifacts

                        written_paths: list[str] = []
                        if self.config.write_files_to_disk and self.workspace.root and artifacts:
                            written_paths = self.workspace.write_artifacts(artifacts)
                            if written_paths:
                                await self._emit("files_updated", {"paths": written_paths})

                        revision = TaskRevision(
                            iteration=qa_iter,
                            cycle=cycle,
                            output_markdown=e_metrics.content,
                            files=artifacts,
                        )
                        task.revisions.append(revision)

                        files_note = (
                            f" · Wrote {len(written_paths)} file(s)"
                            if written_paths
                            else (f" · {len(artifacts)} file(s)" if artifacts else "")
                        )
                        self._add_feed(
                            AgentRole.ENGINEER,
                            f"{task.id}: {task.title} (Iter {qa_iter})",
                            f"Delivered {e_metrics.completion_tokens} tokens @ {e_metrics.tokens_per_sec:.1f} tok/s{files_note}",
                            e_metrics,
                            cycle=cycle,
                            task_id=task.id,
                            iteration=qa_iter,
                        )
                        save_run(self.state)

                        # Check if user clicked Force-Approve during engineering
                        if self._force_approve:
                            self._force_approve = False
                            forced = QAVerdict(
                                passed=True,
                                score=100,
                                summary="Force-approved by user.",
                                iteration=qa_iter,
                            )
                            task.qa_history.append(forced)
                            revision.qa_verdict = forced
                            task.status = TaskStatus.PASSED
                            await self._emit("chime", {"sound": "task_passed"})
                            await self._emit("state")
                            break

                        # ── QA AUDIT ───────────────────────────────────────
                        task.status = TaskStatus.QA_REVIEW
                        await self._emit("state")

                        qa_prompt = build_qa_prompt(
                            user_prompt=self.state.prompt,
                            plan=plan,
                            task=task,
                            engineer_output=e_metrics.content,
                            iteration=qa_iter,
                        )
                        q_title = f"Cycle {cycle} · {task.id}: {task.title} · QA Audit (Iter {qa_iter})"
                        q_metrics = await self._invoke_role(
                            AgentRole.QA, QA_SYSTEM, qa_prompt, q_title
                        )
                        verdict = parse_qa_verdict(q_metrics.content, iteration=qa_iter)
                        if self._force_approve:
                            self._force_approve = False
                            verdict.passed = True
                            verdict.summary = f"{verdict.summary} (Force-approved by user)"

                        task.qa_history.append(verdict)
                        revision.qa_verdict = verdict

                        self._add_feed(
                            AgentRole.QA,
                            f"QA Audit {task.id} (Iter {qa_iter}) — {verdict.score}/100",
                            verdict.summary,
                            q_metrics,
                            cycle=cycle,
                            task_id=task.id,
                            iteration=qa_iter,
                            verdict="PASS" if verdict.passed else "FAIL",
                        )

                        if verdict.passed:
                            task.status = TaskStatus.PASSED
                            save_run(self.state)
                            await self._emit("chime", {"sound": "task_passed"})
                            await self._emit("state")
                            break
                        else:
                            qa_feedback = verdict
                            task.status = TaskStatus.REVISING
                            save_run(self.state)
                            await self._emit("chime", {"sound": "qa_failed"})
                            await self._emit("state")
                    else:
                        # Max QA loops reached; proceed to Final Design Review to adjudicate
                        task.status = TaskStatus.PASSED
                        await self._emit("state")

                # ── 4. FINAL DESIGN REVIEW ─────────────────────────────────
                await self._check_gates()
                self.state.active_task_id = None
                self.state.active_task_index = -1

                ws_tree = self.workspace.tree_summary()
                rev_prompt = build_review_prompt(
                    user_prompt=self.state.prompt,
                    plan=plan,
                    workspace_tree=ws_tree,
                    cycle=cycle,
                )
                r_title = f"Cycle {cycle} · Final Design Review Agent auditing complete design"
                r_metrics = await self._invoke_role(
                    AgentRole.REVIEW, REVIEW_SYSTEM, rev_prompt, r_title
                )
                review_verdict = parse_review_verdict(r_metrics.content, cycle=cycle)
                self.state.review_history.append(review_verdict)
                last_review = review_verdict

                self._add_feed(
                    AgentRole.REVIEW,
                    f"Final Design Review (Cycle {cycle}) — {review_verdict.score}/100",
                    review_verdict.summary,
                    r_metrics,
                    cycle=cycle,
                    verdict="APPROVED" if review_verdict.approved else "REJECTED",
                )

                if review_verdict.approved:
                    self.state.status = RunStatus.COMPLETED
                    self.state.telemetry.phase = "completed"
                    self.state.active_role = None
                    if self.config.write_files_to_disk and self.workspace.root:
                        self.workspace.write_markdown_file(
                            "DESIGN_OVERVIEW.md",
                            build_assembled_markdown(self.state),
                        )
                        await self._emit("files_updated", {"paths": ["DESIGN_OVERVIEW.md"]})
                    save_run(self.state)
                    await self._emit("chime", {"sound": "design_approved"})
                    await self._emit("state")
                    return
                else:
                    # Mark affected tasks for revision visually
                    affected = set(review_verdict.affected_task_ids)
                    for t in plan.tasks:
                        if not affected or t.id in affected:
                            t.status = TaskStatus.NEEDS_REVISION
                    save_run(self.state)
                    await self._emit("chime", {"sound": "review_rejected"})
                    await self._emit("state")

            # Reached max macro cycles without explicit approval
            self.state.status = RunStatus.COMPLETED
            self.state.telemetry.phase = "completed"
            self.state.active_role = None
            if self.config.write_files_to_disk and self.workspace.root:
                self.workspace.write_markdown_file(
                    "DESIGN_OVERVIEW.md",
                    build_assembled_markdown(self.state),
                )
            save_run(self.state)
            await self._emit("chime", {"sound": "design_approved"})
            await self._emit("state")

        except asyncio.CancelledError:
            self.state.status = RunStatus.STOPPED
            self.state.telemetry.phase = "idle"
            self.state.active_role = None
            save_run(self.state)
            await self._emit("state")
        except Exception as exc:
            self.state.status = RunStatus.ERROR
            self.state.error_message = str(exc)
            self.state.telemetry.phase = "error"
            self.state.active_role = None
            save_run(self.state)
            await self._emit("chime", {"sound": "error"})
            await self._emit("state")
