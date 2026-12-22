"""Async 4-agent orchestration engine with native Ollama tool calling & 3-strike model fallback."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from .models import (
    AgentRole,
    DesignPlan,
    DesignTask,
    FeedEntry,
    FileArtifact,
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
from .ollama_client import (
    OllamaClient,
    RepetitionLoopError,
    StreamMetrics,
    ToolCallStreamError,
    ToolsNotSupportedError,
)
from .prompts import (
    DIRECTOR_SYSTEM,
    ENGINEER_SYSTEM,
    QA_SYSTEM,
    REVIEW_SYSTEM,
    append_host_environment,
    build_director_prompt,
    build_engineer_prompt,
    build_qa_prompt,
    build_review_prompt,
)
from .storage import save_run
from .tools import ROLE_COMPLETION_TOOL, ROLE_TOOLS
from .workspace import WorkspaceManager, detect_host_environment

EventCallback = Callable[[str, dict], Awaitable[None] | None]


@dataclass
class RoleTurnResult:
    metrics: StreamMetrics
    model_used: str
    fallback_from: str = ""
    completion_args: Optional[dict[str, Any]] = None
    built_plan: Optional[DesignPlan] = None
    written_artifacts: list[FileArtifact] = field(default_factory=list)
    tool_log: list[str] = field(default_factory=list)


def _plan_from_tool_args(args: dict[str, Any], cycle: int) -> Optional[DesignPlan]:
    raw_tasks = args.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return None
    tasks: list[DesignTask] = []
    for idx, raw_t in enumerate(raw_tasks, start=1):
        if not isinstance(raw_t, dict):
            continue
        tasks.append(
            DesignTask(
                id=str(raw_t.get("id") or f"T{idx}"),
                title=str(raw_t.get("title") or f"Task {idx}"),
                description=str(raw_t.get("description") or ""),
                acceptance_criteria=[
                    str(c) for c in (raw_t.get("acceptance_criteria") or []) if str(c).strip()
                ],
                target_files=[
                    str(f).strip() for f in (raw_t.get("target_files") or []) if str(f).strip()
                ],
            )
        )
    if not tasks:
        return None
    return DesignPlan(
        title=str(args.get("title") or "Design Plan"),
        summary=str(args.get("summary") or ""),
        architecture=str(args.get("architecture") or ""),
        tasks=tasks,
        cycle=cycle,
    )


def _qa_from_tool_args(args: dict[str, Any], iteration: int) -> QAVerdict:
    passed = bool(args.get("passed"))
    score = int(args.get("score", 90 if passed else 55) or 0)
    return QAVerdict(
        passed=passed,
        score=max(0, min(100, score)),
        summary=str(args.get("summary") or ("QA Passed" if passed else "QA Failed")),
        issues=[str(i) for i in (args.get("issues") or []) if str(i).strip()],
        fix_instructions=str(args.get("fix_instructions") or ""),
        iteration=iteration,
    )


def _review_from_tool_args(args: dict[str, Any], cycle: int) -> ReviewVerdict:
    approved = bool(args.get("approved"))
    score = int(args.get("score", 92 if approved else 60) or 0)
    return ReviewVerdict(
        approved=approved,
        score=max(0, min(100, score)),
        summary=str(args.get("summary") or ("Design Approved" if approved else "Revisions Required")),
        critical_gaps=[str(g) for g in (args.get("critical_gaps") or []) if str(g).strip()],
        affected_task_ids=[str(a) for a in (args.get("affected_task_ids") or []) if str(a).strip()],
        revision_instructions=str(args.get("revision_instructions") or ""),
        cycle=cycle,
    )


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
    """Runs the 4-agent loop asynchronously with native tool calling & 3-strike model fallback."""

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
            save_run(self.state)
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

        self._task = asyncio.create_task(self._run_pipeline(resume_existing_plan=False))

    @property
    def can_resume_run(self) -> bool:
        return (
            not self.is_running
            and self.state.status in (RunStatus.ERROR, RunStatus.STOPPED)
            and bool(self.state.prompt.strip())
        )

    def resume_target_label(self) -> str:
        """Human-readable label describing the exact point a stopped/errored run will resume from."""
        plan = self.state.plan
        if not plan or not plan.tasks:
            return "Resume Director"
        # Backward-compat: older saved plans without plan_finalized flag are considered finalized if any task ran
        is_finalized = plan.plan_finalized or any(
            t.status != TaskStatus.PENDING or bool(t.current_output) for t in plan.tasks
        )
        if not is_finalized:
            return "Resume Director"
        if self.state.review_history:
            last_rev = self.state.review_history[-1]
            if last_rev.cycle == plan.cycle and not last_rev.approved:
                return f"Resume Director (Cycle {plan.cycle + 1})"
        next_t = next((t for t in plan.tasks if t.status != TaskStatus.PASSED), None)
        if not next_t:
            return "Resume Final Review"
        if next_t.status == TaskStatus.QA_REVIEW and next_t.current_output:
            return f"Resume QA ({next_t.id})"
        return f"Resume {next_t.id}"

    async def resume_from_saved_state(self) -> None:
        """Resume an errored or stopped run from its first non-PASSED task without redoing completed tasks."""
        if not self.can_resume_run:
            raise ValueError("No resumable stopped or errored run is loaded.")
        err = self.validate_before_start(self.state.prompt)
        if err:
            raise ValueError(err)

        self.ollama.set_base_url(self.config.ollama_url)
        if self.state.project_folder:
            self.workspace.set_folder(self.state.project_folder, create_if_missing=True)

        self._cancel_event.clear()
        self._resume_event.set()
        self._force_approve = False
        self._pending_guidance.clear()
        self._run_start_time = time.perf_counter() - float(self.state.telemetry.elapsed_sec or 0.0)
        self._last_tps_sample_time = 0.0

        self.state.status = RunStatus.RUNNING
        self.state.error_message = ""
        self.state.telemetry.phase = "loading_model"
        save_run(self.state)
        await self._emit("state")

        self._task = asyncio.create_task(self._run_pipeline(resume_existing_plan=True))

    async def _check_gates(self) -> None:
        if self._cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")
        if not self._resume_event.is_set():
            self.state.telemetry.phase = "paused"
            await self._emit("state")
            await self._resume_event.wait()
        if self._cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")

    async def _select_fallback_model(self, exclude: set[str]) -> Optional[str]:
        """Pick an alternate model when a model fails tool calling 3 times."""
        # 1. Explicit user-configured fallback model
        fb = (self.config.fallback_model or "").strip()
        if fb and fb not in exclude:
            return fb

        # 2. Other role models configured in the team
        for r in (AgentRole.ENGINEER, AgentRole.DIRECTOR, AgentRole.REVIEW, AgentRole.QA):
            candidate = (self.config.roles[r].model or "").strip()
            if candidate and candidate not in exclude:
                return candidate

        # 3. Any other locally installed model in Ollama
        try:
            installed = await self.ollama.list_models(include_context=False)
            for m in installed:
                if m.name and m.name not in exclude:
                    return m.name
        except Exception:
            pass
        return None

    async def _append_stream_note(self, line: str) -> None:
        if self.state.live_stream_text and not self.state.live_stream_text.endswith("\n"):
            self.state.live_stream_text += "\n"
        self.state.live_stream_text += f"{line}\n"
        await self._emit("token", {"phase": self.state.telemetry.phase})

    @staticmethod
    def _estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
        total_chars = 0
        for m in messages:
            total_chars += len(str(m.get("content") or ""))
            total_chars += len(str(m.get("thinking") or ""))
            if m.get("tool_calls"):
                total_chars += len(json.dumps(m["tool_calls"]))
        return total_chars // 3

    def _trim_messages_to_budget(
        self,
        messages: list[dict[str, Any]],
        num_ctx: int,
        read_counts: Optional[dict[tuple[str, Optional[int], Optional[int]], int]] = None,
    ) -> list[dict[str, Any]]:
        """Prevent BOTH hard context overflow AND mid-context 'Context Rot' WITHOUT blindfolding the model:
        1. Supersedes an older run_command ONLY when the exact same command was re-run (never wipes `javap A` when running `javap B`).
        2. Supersedes an older read_file ONLY if a newer edit/write modified that file OR the exact same (path, start, end) was re-read.
        3. Keeps up to min(72% num_ctx, 52,000 tokens) and the last 14 messages intact; clears read_counts for any compacted read so the model is NEVER locked out of a file it can no longer see."""
        trimmed = [dict(m) for m in messages]

        # Working-memory cap: roomy enough (52K) to hold 10+ full files simultaneously, while stopping 100K rot
        budget = max(2048, min(int(num_ctx * 0.72), 52_000))
        # KV-Cache Fast Path: while comfortably under budget, keep messages strictly append-only!
        # Mutating earlier tool outputs mid-task invalidates Ollama's KV-cache prefix (costing 40-70s TTFT on large models).
        if self._estimate_messages_tokens(trimmed) <= budget:
            return trimmed

        # Pass 0: Deduplicate identical repeated commands & pre-edit/identical read_file chunks
        seen_commands: set[str] = set()
        modified_paths: set[str] = set()
        seen_read_ranges: set[tuple[str, Any, Any]] = set()
        for idx in range(len(trimmed) - 1, 1, -1):
            m = trimmed[idx]
            if m.get("role") != "tool":
                continue
            raw_content = str(m.get("content") or "")
            try:
                parsed = json.loads(raw_content)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue

            # If a newer write_file or edit_file modified this path, older reads of that path are stale
            if parsed.get("status") == "ok" and parsed.get("path") and "content" not in parsed:
                pkey = str(parsed["path"]).replace("\\", "/").lstrip("/").lower()
                modified_paths.add(pkey)
                continue

            if len(raw_content) <= 300:
                continue

            # Deduplicate ONLY identical repeated commands (e.g. re-running `mvn test` supersedes older `mvn test`)
            if "command" in parsed and "exit_code" in parsed:
                ckey = re.sub(r"\s+", " ", str(parsed.get("command") or "").strip().lower())
                if ckey and ckey in seen_commands:
                    m["content"] = json.dumps(
                        {
                            "command": parsed.get("command"),
                            "exit_code": parsed.get("exit_code"),
                            "note": "Superseded by a newer run of this same command below.",
                        }
                    )
                elif ckey:
                    seen_commands.add(ckey)
            # Keep distinct line ranges visible; supersede only if file was edited later or exact same range repeated
            elif "path" in parsed and "content" in parsed:
                pkey = str(parsed["path"]).replace("\\", "/").lstrip("/").lower()
                rkey = (pkey, parsed.get("start_line"), parsed.get("end_line"))
                if pkey in modified_paths or rkey in seen_read_ranges:
                    m["content"] = json.dumps(
                        {
                            "path": parsed["path"],
                            "start_line": parsed.get("start_line"),
                            "end_line": parsed.get("end_line"),
                            "status": "superseded",
                            "note": "Superseded by a newer edit/write or identical read of these lines below.",
                        }
                    )
                else:
                    seen_read_ranges.add(rkey)

        if self._estimate_messages_tokens(trimmed) <= budget:
            return trimmed

        # Pass 0.5: Strip older assistant thinking FIRST (preserving the latest 8 messages' thinking)
        # so ancient reasoning never evicts active read_file outputs.
        for idx in range(2, max(2, len(trimmed) - 8)):
            m = trimmed[idx]
            if m.get("role") == "assistant" and m.get("thinking"):
                m.pop("thinking", None)

        if self._estimate_messages_tokens(trimmed) <= budget:
            return trimmed

        # Pass 1: Compact older large tool outputs (preserve the last 14 messages untouched!)
        for idx in range(2, max(2, len(trimmed) - 14)):
            m = trimmed[idx]
            raw_content = str(m.get("content") or "")
            if m.get("role") == "tool" and len(raw_content) > 1200:
                stub: dict[str, Any] = {
                    "status": "compacted",
                    "note": "Earlier tool output compacted for context budget.",
                }
                try:
                    parsed = json.loads(raw_content)
                    if isinstance(parsed, dict) and parsed.get("path"):
                        stub["path"] = parsed["path"]
                        # Unlock read_counts so the model is NEVER blocked from re-reading a compacted file!
                        if read_counts is not None:
                            pkey = str(parsed["path"]).replace("\\", "/").lstrip("/").lower()
                            rkey = (pkey, parsed.get("start_line"), parsed.get("end_line"))
                            read_counts.pop(rkey, None)
                except Exception:
                    pass
                m["content"] = json.dumps(stub)

        if self._estimate_messages_tokens(trimmed) <= budget:
            return trimmed

        # Pass 2: Drop oldest middle turns (after system[0] and user[1]) while keeping the latest 12 messages
        while len(trimmed) > 14 and self._estimate_messages_tokens(trimmed) > budget:
            popped = trimmed.pop(2)
            while len(trimmed) > 14 and trimmed[2].get("role") == "tool":
                popped_tool = trimmed.pop(2)
                if read_counts is not None:
                    try:
                        p = json.loads(str(popped_tool.get("content") or ""))
                        if isinstance(p, dict) and p.get("path"):
                            pk = str(p["path"]).replace("\\", "/").lstrip("/").lower()
                            read_counts.pop((pk, p.get("start_line"), p.get("end_line")), None)
                    except Exception:
                        pass

        return trimmed

    async def _invoke_role_with_tools(
        self,
        role: AgentRole,
        default_system: str,
        user_prompt: str,
        stream_title: str,
        expected_target_files: Optional[list[str]] = None,
    ) -> RoleTurnResult:
        """Run an agent turn with native Ollama tool calling and automatic 3-strike model fallback."""
        await self._check_gates()

        rc = self.config.roles[role]
        base_system = rc.system_prompt_override.strip() or default_system
        env_summary = await asyncio.to_thread(detect_host_environment)
        system_prompt = append_host_environment(base_system, env_summary)
        tools = [
            t
            for t in ROLE_TOOLS[role]
            if self.config.allow_shell_commands or t["function"]["name"] != "run_command"
        ]
        allowed_tool_names = {t["function"]["name"] for t in tools}
        required_tool = ROLE_COMPLETION_TOOL[role]
        max_failures = max(1, int(self.config.max_tool_failures or 3))

        current_model = rc.model
        original_model = rc.model
        fallback_from = ""
        tried_models: set[str] = {current_model}

        written_artifacts: dict[str, FileArtifact] = {}
        read_counts: dict[tuple[str, Optional[int], Optional[int]], int] = {}
        plan_draft: Optional[DesignPlan] = (
            DesignPlan(cycle=self.state.macro_cycle) if role == AgentRole.DIRECTOR else None
        )
        tool_log: list[str] = []
        completion_args: Optional[dict[str, Any]] = None

        agg_metrics = StreamMetrics()
        all_content_parts: list[str] = []
        all_thinking_parts: list[str] = []

        self.state.active_role = role
        self.state.live_stream_title = stream_title
        self.state.live_stream_text = ""
        self.state.live_thinking_text = ""
        self.state.telemetry.active_role = role
        self.state.telemetry.active_model = current_model
        self.state.telemetry.fallback_from_model = ""
        self.state.telemetry.tool_strikes = 0
        self.state.telemetry.active_tool = ""
        self.state.telemetry.num_ctx = rc.num_ctx
        self.state.telemetry.phase = "loading_model"
        self.state.telemetry.tokens_per_sec = 0.0
        self.state.telemetry.completion_tokens = 0
        self.state.telemetry.ttft_ms = 0.0
        self.state.updated_at = utc_now_iso()
        await self._emit("state")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        consecutive_failures = 0
        if role == AgentRole.ENGINEER:
            max_total_turns = 80
        elif role == AgentRole.DIRECTOR:
            max_total_turns = 60
        else:
            max_total_turns = 40
        thinking_turn_idx = 0
        turns_since_refresh = 0
        turns_since_write = 0
        last_cmd_state: dict[str, Any] = {}
        just_ran_failed_cmd = False
        last_cmd_error_sig = ""
        same_error_streak = 0

        for turn_idx in range(max_total_turns):
            await self._check_gates()

            # Deliver any user live guidance IMMEDIATELY on the very next turn (not next task!)
            live_guidance = self._consume_guidance()
            if live_guidance:
                messages.append(
                    {
                        "role": "user",
                        "content": f"## LIVE USER GUIDANCE (Act on this immediately)\n{live_guidance}",
                    }
                )
                await self._append_stream_note(f"\n[User Guidance] {live_guidance}")

            # Automatic Fresh-Context Checkpoint Reset for long Engineer debugging loops:
            # ONLY triggers right after a failed run_command (never mid-read_file or mid-edit!)
            if (
                role == AgentRole.ENGINEER
                and just_ran_failed_cmd
                and turns_since_refresh >= 14
                and self._estimate_messages_tokens(messages) > 20_000
                and (max_total_turns - turn_idx) > 4
            ):
                turns_since_refresh = 0
                just_ran_failed_cmd = False
                read_counts.clear()
                written_list = ", ".join(sorted(written_artifacts.keys())) or "(none yet)"
                cmd_note = (
                    f"\n\n### Latest Command Failure (`{last_cmd_state.get('command', '')}` — exit {last_cmd_state.get('exit_code')})\n"
                    f"STDOUT:\n{(last_cmd_state.get('stdout') or '')[-3500:]}\n"
                    f"STDERR:\n{(last_cmd_state.get('stderr') or '')[-1500:]}"
                )
                last_cmd_state.clear()
                checkpoint_prompt = (
                    f"{user_prompt}\n\n"
                    f"## Fresh-Context Checkpoint (Turn {turn_idx + 1})\n"
                    f"Your earlier multi-turn edit history was cleared to keep reasoning sharp.\n"
                    f"**Files already written/updated on disk in this task:** {written_list}"
                    f"{cmd_note}\n\n"
                    f"Inspect ONLY the specific failing file/lines via `read_file(path, start_line, end_line)`, "
                    f"fix the remaining issues cleanly via `edit_file` (or rewrite a corrupted file cleanly via `write_file`), "
                    f"verify with `run_command`, and call `{required_tool}`."
                )
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": checkpoint_prompt},
                ]
                await self._append_stream_note(
                    f"\n[Context Hygiene] Refreshed working context at Turn {turn_idx + 1} after build/test failure"
                )
            turns_since_refresh += 1
            just_ran_failed_cmd = False

            turns_left = max_total_turns - turn_idx
            active_tools = tools

            # Engineer Analysis-Paralysis Watchdog: never let Engineer spin 15+ turns reading without writing code!
            if role == AgentRole.ENGINEER and turns_left > 2:
                missing_targets = [
                    p
                    for p in (expected_target_files or [])
                    if p not in written_artifacts and not self.workspace.file_exists(p)
                ]
                if turns_since_write == 10 and (missing_targets or not written_artifacts):
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[ACTION REQUIRED] You have spent 10 turns reading/inspecting without writing any code. "
                                f"Pending target files: {missing_targets or expected_target_files}. "
                                "STOP inspecting and call `write_file` for your next target file RIGHT NOW."
                            ),
                        }
                    )
                    await self._append_stream_note(
                        "\n[Progress Guard] 10 read-only turns — nudging Engineer to start writing files"
                    )
                elif turns_since_write >= 15 and (missing_targets or not written_artifacts):
                    # Temporarily lock tools to write/edit/submit for 1 turn to break read-only paralysis!
                    write_only = [
                        t
                        for t in tools
                        if t["function"]["name"] in ("write_file", "edit_file", required_tool)
                    ]
                    if write_only:
                        active_tools = write_only
                    turns_since_write = 6  # allow normal reads again next turn after writing
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[PROGRESS LOCK] You have spent 15+ turns inspecting without writing code. "
                                f"Read/search/command tools are paused for THIS turn. "
                                f"You MUST call `write_file` (or `edit_file`) RIGHT NOW for: {missing_targets or expected_target_files}."
                            ),
                        }
                    )
                    await self._append_stream_note(
                        "\n[Progress Guard] Breaking read-only paralysis — requiring write_file/edit_file this turn"
                    )
            turns_since_write += 1
            if turns_left in (5, 2):
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[TURN BUDGET WARNING] Only {turns_left} turn(s) remaining. "
                            f"Wrap up your work and invoke `{required_tool}` with your result."
                        ),
                    }
                )
            elif turns_left == 1:
                # Lock BOTH advertised tools AND allowed tool execution strictly to required_tool
                completion_only = [t for t in tools if t["function"]["name"] == required_tool]
                if completion_only:
                    active_tools = completion_only
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[FINAL TURN] You have 1 turn left. ALL other tools are now disabled. "
                            f"You MUST call `{required_tool}` right now to hand off your current progress cleanly."
                        ),
                    }
                )
            turn_allowed_names = {t["function"]["name"] for t in active_tools}

            self.state.telemetry.active_model = current_model
            self.state.telemetry.active_tool = ""
            self.state.telemetry.phase = "loading_model"
            await self._emit("state")

            if self.config.unload_on_model_switch:
                unloaded = await self.ollama.unload_other_models(current_model)
                if unloaded:
                    await self._append_stream_note(
                        f"[VRAM] Unloaded {', '.join(unloaded)} before loading {current_model}"
                    )

            turn_started_thinking = False

            async def on_token(
                delta_content: str,
                delta_thinking: str,
                live_tps: float,
                token_count: int,
                phase: str,
            ) -> None:
                nonlocal thinking_turn_idx, turn_started_thinking
                if delta_content:
                    self.state.live_stream_text += delta_content
                if delta_thinking:
                    if not turn_started_thinking:
                        turn_started_thinking = True
                        thinking_turn_idx += 1
                        if self.state.live_thinking_text.strip():
                            self.state.live_thinking_text = (
                                self.state.live_thinking_text.rstrip()
                                + f"\n\n─── Turn {thinking_turn_idx} ───\n"
                            )
                    self.state.live_thinking_text += delta_thinking

                now = time.perf_counter()
                self.state.telemetry.phase = phase
                self.state.telemetry.tokens_per_sec = round(live_tps, 1)
                self.state.telemetry.completion_tokens = agg_metrics.completion_tokens + token_count
                self.state.telemetry.elapsed_sec = round(now - self._run_start_time, 1)

                if live_tps > 0 and (now - self._last_tps_sample_time) >= 0.45:
                    self._last_tps_sample_time = now
                    self.state.telemetry.tps_history.append(round(live_tps, 1))
                    if len(self.state.telemetry.tps_history) > 48:
                        self.state.telemetry.tps_history = self.state.telemetry.tps_history[-48:]

                await self._emit("token", {"phase": phase})

            try:
                safe_messages = self._trim_messages_to_budget(messages, rc.num_ctx, read_counts=read_counts)
                # Slightly raise temperature on retry strikes to break deterministic loops
                effective_temp = min(0.85, rc.temperature + (consecutive_failures * 0.12))
                step_metrics = await self.ollama.stream_chat(
                    model=current_model,
                    messages=safe_messages,
                    tools=active_tools,
                    num_ctx=rc.num_ctx,
                    temperature=effective_temp,
                    keep_alive=rc.keep_alive,
                    on_token=on_token,
                    cancel_event=self._cancel_event,
                )
            except RepetitionLoopError as rle:
                consecutive_failures += 1
                self.state.telemetry.tool_strikes = consecutive_failures
                await self._append_stream_note(
                    f"\n[Loop Detected · Strike {consecutive_failures}/{max_failures}] {rle} Breaking loop and retrying..."
                )
                self.state.live_thinking_text = ""
                thinking_turn_idx = 0
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"STOP REPEATING YOURSELF (Attempt {consecutive_failures}/{max_failures}). "
                            f"Do NOT overthink. Make your decision concisely and immediately invoke `{required_tool}` via tool calling."
                        ),
                    }
                )
                step_metrics = StreamMetrics()
            except ToolsNotSupportedError as tnse:
                consecutive_failures = max_failures
                self.state.telemetry.tool_strikes = consecutive_failures
                await self._append_stream_note(
                    f"\n[Tool Error] {current_model} does not support native tool calling ({tnse})."
                )
                step_metrics = StreamMetrics()
            except ToolCallStreamError as tcse:
                consecutive_failures += 1
                self.state.telemetry.tool_strikes = consecutive_failures
                await self._append_stream_note(
                    f"\n[Tool Strike {consecutive_failures}/{max_failures}] {current_model} emitted malformed tool-call syntax: {tcse}"
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"TOOL CALL FAILED (Attempt {consecutive_failures}/{max_failures}): "
                            f"Ollama rejected your tool call because the tool syntax/arguments were malformed ({tcse}). "
                            f"Emit ONLY ONE tool call in this turn (do not batch multiple tool calls together) "
                            f"with strictly valid, properly closed UTF-8 arguments and concise text."
                        ),
                    }
                )
                step_metrics = StreamMetrics()
            else:
                # Aggregate telemetry from this turn
                agg_metrics.prompt_tokens = step_metrics.prompt_tokens
                agg_metrics.completion_tokens += step_metrics.completion_tokens
                agg_metrics.tokens_per_sec = step_metrics.tokens_per_sec
                agg_metrics.ttft_ms = step_metrics.ttft_ms
                agg_metrics.load_duration_ms = step_metrics.load_duration_ms
                agg_metrics.elapsed_sec += step_metrics.elapsed_sec
                if step_metrics.content:
                    all_content_parts.append(step_metrics.content)
                if step_metrics.thinking:
                    cleaned_think = step_metrics.thinking.strip()
                    if cleaned_think:
                        if thinking_turn_idx > 1:
                            all_thinking_parts.append(f"─── Turn {thinking_turn_idx} ───\n{cleaned_think}")
                        else:
                            all_thinking_parts.append(cleaned_think)

                self.state.telemetry.prompt_tokens = step_metrics.prompt_tokens
                self.state.telemetry.completion_tokens = agg_metrics.completion_tokens
                self.state.telemetry.total_prompt_tokens += step_metrics.prompt_tokens
                self.state.telemetry.total_completion_tokens += step_metrics.completion_tokens
                self.state.telemetry.tokens_per_sec = round(step_metrics.tokens_per_sec, 1)
                self.state.telemetry.ttft_ms = round(step_metrics.ttft_ms, 0)
                self.state.telemetry.elapsed_sec = round(time.perf_counter() - self._run_start_time, 1)
                if step_metrics.tokens_per_sec > 0:
                    self.state.telemetry.tps_history.append(round(step_metrics.tokens_per_sec, 1))
                    self.state.telemetry.tps_history = self.state.telemetry.tps_history[-48:]

                if step_metrics.tool_calls:
                    # Keep exact assistant tool_calls AND interleaved thinking intact!
                    # Preserving `thinking` across tool turns lets reasoning models (Mistral, Qwen,
                    # DeepSeek, Gemma) remember decisions already made instead of re-thinking the
                    # entire task from scratch on every turn, AND keeps Ollama's KV-cache prefix hot.
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": step_metrics.content or "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            }
                            for tc in step_metrics.tool_calls
                        ],
                    }
                    if step_metrics.thinking:
                        # Keep thinking VERBATIM (never .strip()!) so rendered tokens match
                        # Ollama's KV-cache prefix byte-for-byte across consecutive tool turns.
                        t_text = step_metrics.thinking
                        if len(t_text) > 24_000:
                            t_text = (
                                t_text[:8_000]
                                + "\n... [middle thinking condensed] ...\n"
                                + t_text[-15_500:]
                            )
                        assistant_msg["thinking"] = t_text
                    messages.append(assistant_msg)

                    any_valid_call = False
                    blind_spot_nudge: Optional[str] = None
                    for tc in step_metrics.tool_calls:
                        self.state.telemetry.phase = "calling_tool"
                        self.state.telemetry.active_tool = tc.name or "unknown"
                        await self._emit("token", {"phase": "calling_tool"})

                        if tc.parse_error or tc.name not in turn_allowed_names:
                            consecutive_failures += 1
                            self.state.telemetry.tool_strikes = consecutive_failures
                            err_detail = tc.parse_error or f"Tool '{tc.name}' is not allowed on this turn. Allowed: {sorted(turn_allowed_names)}"
                            await self._append_stream_note(
                                f"\n[Tool Strike {consecutive_failures}/{max_failures}] {current_model}: {err_detail}"
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "content": json.dumps({"error": err_detail}),
                                }
                            )
                            continue

                        # Execute valid tool call
                        tool_result, is_err, is_complete = await self._execute_tool(
                            tc.name,
                            tc.arguments,
                            required_tool,
                            written_artifacts,
                            read_counts,
                            plan_draft,
                            tool_log,
                            expected_target_files=expected_target_files,
                            is_final_turn=(turns_left <= 1),
                        )
                        if is_err:
                            consecutive_failures += 1
                            self.state.telemetry.tool_strikes = consecutive_failures
                            await self._append_stream_note(
                                f"\n[Tool Strike {consecutive_failures}/{max_failures}] {tc.name}: {tool_result}"
                            )
                        else:
                            any_valid_call = True
                            consecutive_failures = 0
                            self.state.telemetry.tool_strikes = 0
                            if tc.name in ("write_file", "edit_file"):
                                turns_since_write = 0

                        # Track latest run_command result for Fresh-Context Checkpoints & Blind-Spot Detection
                        if tc.name == "run_command" and not is_err:
                            try:
                                parsed_cmd = json.loads(tool_result)
                                if isinstance(parsed_cmd, dict) and "exit_code" in parsed_cmd:
                                    last_cmd_state.clear()
                                    last_cmd_state.update(parsed_cmd)
                                    out_blob = str(parsed_cmd.get("stdout") or "") + "\n" + str(parsed_cmd.get("stderr") or "")
                                    failed = (
                                        parsed_cmd.get("exit_code") != 0
                                        or "[ERROR]" in out_blob
                                        or "BUILD FAILURE" in out_blob
                                    )
                                    if failed:
                                        just_ran_failed_cmd = True
                                        # Extract normalized signature of the core error to catch repeated blind spots
                                        err_sig = ""
                                        for ln in out_blob.splitlines():
                                            s = ln.strip()
                                            if any(k in s for k in ("syntax error", "Exception", "Error:", "[ERROR]", "FAILURE")):
                                                if not any(n in s for n in ("[Help ", "For more information", "Re-run Maven")):
                                                    err_sig = s[:120]
                                                    break
                                        if err_sig and err_sig == last_cmd_error_sig:
                                            same_error_streak += 1
                                        else:
                                            last_cmd_error_sig = err_sig
                                            same_error_streak = 1

                                        if same_error_streak >= 3:
                                            same_error_streak = 0
                                            blind_spot_nudge = (
                                                f"[BLIND-SPOT CHECK] You have hit the same error 3 times in a row:\n"
                                                f"`{err_sig}`\n"
                                                "STOP assuming your code or SQL 'looks valid' and stop writing throwaway diagnostic scripts. "
                                                "Re-read the exact failing statement character-by-character against strict language/SQL grammar "
                                                "(missing parentheses like `IN (...)`, mismatched quotes/commas, wrong types, or missing imports) "
                                                "and fix the root cause directly."
                                            )
                                            await self._append_stream_note(
                                                f"\n[Blind-Spot Check] Same error repeated 3x — nudging model to re-audit exact syntax"
                                            )
                                    else:
                                        last_cmd_error_sig = ""
                                        same_error_streak = 0
                                        # Post-Green Submit Nudge: once tests actually pass AND all target files exist,
                                        # stop Engineer from wasting 15-20 min chasing hypothetical "hidden tests"!
                                        cmd_low = str(parsed_cmd.get("command") or "").lower()
                                        is_test_run = (
                                            ("test" in cmd_low and "test-compile" not in cmd_low)
                                            or "pytest" in cmd_low
                                            or "tests run:" in out_blob.lower()
                                        )
                                        if role == AgentRole.ENGINEER and is_test_run:
                                            still_missing = [
                                                p
                                                for p in (expected_target_files or [])
                                                if p not in written_artifacts and not self.workspace.file_exists(p)
                                            ]
                                            if not still_missing and (written_artifacts or expected_target_files):
                                                blind_spot_nudge = (
                                                    "[TESTS GREEN — SUBMIT NOW] All target files exist on disk and your test run passed (exit 0). "
                                                    "There are NO hidden grading scripts — our QA Specialist audits right after handoff. "
                                                    f"Call `{required_tool}` on your very next turn without wasting extra turns on micro-polish."
                                                )
                            except Exception:
                                pass

                        messages.append({"role": "tool", "content": tool_result})

                        if is_complete and not is_err:
                            completion_args = tc.arguments
                            break

                    if blind_spot_nudge and completion_args is None:
                        messages.append({"role": "user", "content": blind_spot_nudge})

                    if completion_args is not None:
                        break
                    if any_valid_call:
                        continue
                else:
                    # Model failed to invoke any tool
                    consecutive_failures += 1
                    self.state.telemetry.tool_strikes = consecutive_failures
                    await self._append_stream_note(
                        f"\n[Tool Strike {consecutive_failures}/{max_failures}] {current_model} did not call tool '{required_tool}'."
                    )
                    messages.append({"role": "assistant", "content": step_metrics.content or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"TOOL CALL REQUIRED (Attempt {consecutive_failures}/{max_failures}): "
                                f"You responded with plain text instead of calling a tool. "
                                f"You MUST invoke `{required_tool}` via native tool calling right now."
                            ),
                        }
                    )

            # Check 3-strike fallback trigger
            if consecutive_failures >= max_failures:
                next_model = await self._select_fallback_model(exclude=tried_models)
                if next_model:
                    prev_model = current_model
                    fallback_from = original_model
                    current_model = next_model
                    tried_models.add(current_model)
                    consecutive_failures = 0

                    self.state.telemetry.fallback_from_model = prev_model
                    self.state.telemetry.active_model = current_model
                    self.state.telemetry.tool_strikes = 0
                    self.state.telemetry.phase = "fallback_switch"
                    note = (
                        f"\n⚡ [FALLBACK SWITCH] {prev_model} failed tool calling {max_failures}x — "
                        f"switching to {current_model} to complete this step.\n"
                    )
                    await self._append_stream_note(note)
                    tool_log.append(f"Fallback: {prev_model} -> {current_model}")
                    self.state.feed.insert(
                        0,
                        FeedEntry(
                            id=uuid.uuid4().hex[:10],
                            role=role,
                            model=current_model,
                            title=f"Tool-Call Fallback: {prev_model} → {current_model}",
                            summary=f"{prev_model} failed tool calling {max_failures} times; {current_model} took over.",
                            content=note.strip(),
                            cycle=self.state.macro_cycle,
                            task_id=self.state.active_task_id,
                            verdict="FALLBACK",
                        ),
                    )
                    await self._emit("chime", {"sound": "qa_failed"})
                    await self._emit("state")

                    # Reset conversation cleanly for the fallback model (preserving written files context)
                    read_counts.clear()
                    turns_since_write = 0
                    already_written = (
                        f"\n\nFiles already written during this step: {', '.join(written_artifacts.keys())}"
                        if written_artifacts
                        else ""
                    )
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt + already_written},
                    ]
                    continue
                else:
                    raise RuntimeError(
                        f"Tool calling failed: '{current_model}' failed to invoke required tool "
                        f"'{required_tool}' {max_failures} times, and no other fallback model is available."
                    )

        if completion_args is None:
            raise RuntimeError(
                f"Tool calling failed: '{current_model}' did not invoke required tool '{required_tool}' "
                f"within {max_total_turns} turns."
            )

        self.state.telemetry.active_tool = ""
        self.state.updated_at = utc_now_iso()
        agg_metrics.content = "\n\n".join(p for p in all_content_parts if p.strip())
        agg_metrics.thinking = "\n\n".join(p for p in all_thinking_parts if p.strip())

        return RoleTurnResult(
            metrics=agg_metrics,
            model_used=current_model,
            fallback_from=fallback_from,
            completion_args=completion_args,
            built_plan=plan_draft,
            written_artifacts=list(written_artifacts.values()),
            tool_log=tool_log,
        )

    async def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        required_tool: str,
        written_artifacts: dict[str, FileArtifact],
        read_counts: dict[tuple[str, Optional[int], Optional[int]], int],
        plan_draft: Optional[DesignPlan],
        tool_log: list[str],
        expected_target_files: Optional[list[str]] = None,
        is_final_turn: bool = False,
    ) -> tuple[str, bool, bool]:
        """Execute a tool call. Returns (result_json, is_error, is_completion_tool)."""
        if name == "list_project_files":
            files = self.workspace.list_files()
            tool_log.append(f"list_project_files() -> {len(files)} file(s)")
            await self._append_stream_note(f"\n[Tool] list_project_files() → {len(files)} file(s)")
            return json.dumps({"files": files}), False, False

        if name == "read_file":
            rel = str(args.get("path") or "").strip()
            if not rel:
                return json.dumps({"error": "Missing required argument 'path'"}), True, False
            if not self.workspace.file_exists(rel):
                suggestions = self.workspace.find_similar_paths(rel)
                hint = f" Did you mean: {suggestions}?" if suggestions else ""
                err_msg = f"File not found: '{rel}'.{hint}"
                await self._append_stream_note(f"\n[Tool] read_file('{rel}') → not found{hint}")
                return json.dumps({"error": err_msg, "suggestions": suggestions}), False, False
            s_line = int(args["start_line"]) if args.get("start_line") is not None else None
            e_line = int(args["end_line"]) if args.get("end_line") is not None else None
            norm_path = rel.replace("\\", "/").lstrip("/").lower()
            read_key = (norm_path, s_line, e_line)
            read_counts[read_key] = read_counts.get(read_key, 0) + 1
            if read_counts[read_key] >= 3:
                note = (
                    f"You have already read this exact range of '{rel}' {read_counts[read_key] - 1} times without changing it. "
                    f"Do NOT re-read the exact same lines again — proceed with your edits or call `{required_tool}`."
                )
                await self._append_stream_note(f"\n[Loop Guard] Blocked redundant re-read of '{rel}'")
                return json.dumps({"status": "already_read", "note": note}), False, False
            try:
                content = self.workspace.read_file(
                    rel,
                    start_line=s_line,
                    end_line=e_line,
                    numbered=True,
                )
                range_note = f" (L{s_line or 1}-{e_line or 'end'})" if (s_line or e_line) else ""
                tool_log.append(f"read_file({rel}{range_note}) -> {len(content)} chars")
                await self._append_stream_note(f"\n[Tool] read_file('{rel}'{range_note}) → {len(content):,} chars")
                return (
                    json.dumps(
                        {
                            "path": rel,
                            "start_line": s_line,
                            "end_line": e_line,
                            "content": content,
                        }
                    ),
                    False,
                    False,
                )
            except Exception as exc:
                return json.dumps({"error": str(exc)}), True, False

        if name == "search_in_files":
            query = str(args.get("query") or "").strip()
            if not query:
                return json.dumps({"error": "Missing required argument 'query'"}), True, False
            matches = self.workspace.search_in_files(query)
            tool_log.append(f"search_in_files({query}) -> {len(matches)} match(es)")
            await self._append_stream_note(f"\n[Tool] search_in_files('{query}') → {len(matches)} match(es)")
            return json.dumps({"query": query, "matches": matches}), False, False

        if name == "write_file":
            rel = str(args.get("path") or "").strip().replace("\\", "/").lstrip("/")
            content = args.get("content")
            if not rel or content is None:
                return json.dumps({"error": "write_file requires both 'path' and 'content'"}), True, False
            content_str = str(content)
            ext = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
            art = FileArtifact(path=rel, content=content_str, language=ext)
            written_artifacts[rel] = art
            norm_w = rel.lower()
            for k in [rk for rk in read_counts if rk[0] == norm_w]:
                read_counts.pop(k, None)

            wrote_disk = False
            if self.config.write_files_to_disk and self.workspace.root:
                written = self.workspace.write_artifacts([art])
                wrote_disk = bool(written)
                if written:
                    await self._emit("files_updated", {"paths": written})

            disk_note = " (saved to disk)" if wrote_disk else " (staged in memory)"
            tool_log.append(f"write_file({rel}, {len(content_str)} chars)")
            await self._append_stream_note(f"\n[Tool] write_file('{rel}') ✓ {len(content_str):,} chars{disk_note}")
            return json.dumps({"status": "ok", "path": rel, "bytes": len(content_str)}), False, False

        if name == "edit_file":
            rel = str(args.get("path") or "").strip().replace("\\", "/").lstrip("/")
            target_text = args.get("target")
            replacement_text = args.get("replacement")
            if not rel or target_text is None or replacement_text is None:
                return json.dumps({"error": "edit_file requires 'path', 'target', and 'replacement'"}), True, False
            try:
                updated_content, count = self.workspace.edit_file(
                    rel, str(target_text), str(replacement_text)
                )
                ext = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
                written_artifacts[rel] = FileArtifact(path=rel, content=updated_content, language=ext)
                norm_e = rel.lower()
                for k in [rk for rk in read_counts if rk[0] == norm_e]:
                    read_counts.pop(k, None)
                await self._emit("files_updated", {"paths": [rel]})
                tool_log.append(f"edit_file({rel}, {count} edit)")
                await self._append_stream_note(
                    f"\n[Tool] edit_file('{rel}') ✓ ({len(updated_content):,} chars)"
                )
                return json.dumps({"status": "ok", "path": rel, "edits": count, "bytes": len(updated_content)}), False, False
            except Exception as exc:
                await self._append_stream_note(f"\n[Tool] edit_file('{rel}') failed: {exc}")
                return json.dumps({"error": str(exc)}), False, False

        if name == "run_command":
            if not self.config.allow_shell_commands:
                return json.dumps({"error": "Shell commands are disabled in settings."}), True, False
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return json.dumps({"error": "Missing required argument 'command'"}), True, False
            await self._append_stream_note(f"\n[Tool] run_command('{cmd}') running...")
            try:
                res = await self.workspace.run_command(
                    cmd,
                    timeout_sec=self.config.command_timeout_sec,
                    cancel_event=self._cancel_event,
                )
                code = res["exit_code"]
                if res.get("timed_out"):
                    status_icon = "✗ timed out"
                else:
                    status_icon = "✓" if code == 0 else f"✗ exit {code}"
                tool_log.append(f"run_command({cmd}) -> exit {code}")
                combined_out = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
                summary_line = ""
                skip_noise = ("[Help ", "For more information", "Re-run Maven", "To see the full")
                for ln in combined_out.splitlines():
                    s = ln.strip()
                    if any(n in s for n in skip_noise):
                        continue
                    if any(k in s for k in ("Tests run:", "[ERROR]", "BUILD FAILURE", "BUILD SUCCESS", "FAILED")):
                        summary_line = f" | {s[:140]}"
                        if "[ERROR]" in s or "Tests run:" in s:
                            break
                await self._append_stream_note(
                    f"[Tool] run_command('{cmd}') {status_icon} ({res['elapsed_sec']}s){summary_line}"
                )
                self.workspace.cleanup_scratch_logs()
                await self._emit("files_updated", {"paths": []})
                return json.dumps(res), False, False
            except Exception as exc:
                await self._append_stream_note(f"[Tool] run_command('{cmd}') blocked/error: {exc}")
                return json.dumps({"error": str(exc)}), False, False

        # Incremental Director planning tools
        if name == "set_plan_overview" and plan_draft is not None:
            title = str(args.get("title") or "").strip()
            summary = str(args.get("summary") or "").strip()
            architecture = str(args.get("architecture") or "").strip()
            if not title or not summary:
                return json.dumps({"error": "set_plan_overview requires 'title', 'summary', and 'architecture'"}), True, False
            plan_draft.title = title
            plan_draft.summary = summary
            plan_draft.architecture = architecture
            self.state.plan = plan_draft
            tool_log.append(f"set_plan_overview({title})")
            await self._append_stream_note(f"\n[Tool] set_plan_overview('{title}') ✓")
            await self._emit("state")
            return json.dumps({"status": "ok", "title": title}), False, False

        if name == "add_design_task" and plan_draft is not None:
            tid = str(args.get("id") or f"T{len(plan_draft.tasks) + 1}").strip()
            title = str(args.get("title") or "").strip()
            desc = str(args.get("description") or "").strip()
            criteria = [str(c) for c in (args.get("acceptance_criteria") or []) if str(c).strip()]
            files = [str(f).strip() for f in (args.get("target_files") or []) if str(f).strip()]
            if not title or not desc:
                return json.dumps({"error": "add_design_task requires 'id', 'title', and 'description'"}), True, False
            # Replace existing task if same ID re-submitted, else append
            existing_idx = next((i for i, t in enumerate(plan_draft.tasks) if t.id == tid), None)
            new_task = DesignTask(
                id=tid,
                title=title,
                description=desc,
                acceptance_criteria=criteria,
                target_files=files,
            )
            if existing_idx is not None:
                plan_draft.tasks[existing_idx] = new_task
            else:
                plan_draft.tasks.append(new_task)
            self.state.plan = plan_draft
            tool_log.append(f"add_design_task({tid}: {title})")
            await self._append_stream_note(
                f"\n[Tool] add_design_task({tid}: '{title}' · {len(files)} target file(s)) ✓"
            )
            await self._emit("state")
            return json.dumps({"status": "ok", "task_id": tid, "total_tasks": len(plan_draft.tasks)}), False, False

        # Required completion tools
        if name == required_tool:
            if name == "finalize_design_plan":
                if plan_draft is None or len(plan_draft.tasks) == 0:
                    return (
                        json.dumps({"error": "You must add at least one task via add_design_task before calling finalize_design_plan."}),
                        True,
                        False,
                    )
                if not plan_draft.title:
                    plan_draft.title = "Design Plan"
                plan_draft.plan_finalized = True
                tool_log.append(f"finalize_design_plan({len(plan_draft.tasks)} tasks)")
                await self._append_stream_note(
                    f"\n[Tool] finalize_design_plan() ✓ {len(plan_draft.tasks)} task(s) locked in"
                )
                return json.dumps({"status": "accepted", "tasks": len(plan_draft.tasks)}), False, True

            if name == "submit_task_deliverable":
                if not str(args.get("deliverable_markdown") or args.get("summary") or "").strip():
                    return (
                        json.dumps({"error": "submit_task_deliverable requires 'summary' and 'deliverable_markdown'"}),
                        True,
                        False,
                    )
                if (
                    not is_final_turn
                    and expected_target_files
                    and not written_artifacts
                    and self.config.write_files_to_disk
                    and self.workspace.root
                ):
                    missing = [
                        p for p in expected_target_files
                        if p not in written_artifacts and not self.workspace.file_exists(p)
                    ]
                    if missing:
                        return (
                            json.dumps(
                                {
                                    "error": (
                                        f"Missing target files not yet written via write_file: {missing}. "
                                        "Write the required files with write_file before calling submit_task_deliverable."
                                    )
                                }
                            ),
                            True,
                            False,
                        )
                tool_log.append("submit_task_deliverable()")
                await self._append_stream_note("\n[Tool] submit_task_deliverable() ✓ handed off to QA")
                return json.dumps({"status": "accepted"}), False, True

            if name == "submit_qa_verdict":
                if "passed" not in args:
                    return json.dumps({"error": "submit_qa_verdict requires boolean 'passed'"}), True, False
                v_str = "PASS" if args.get("passed") else "FAIL"
                tool_log.append(f"submit_qa_verdict({v_str}, score={args.get('score', 0)})")
                await self._append_stream_note(
                    f"\n[Tool] submit_qa_verdict({v_str} · {args.get('score', 0)}/100) ✓"
                )
                return json.dumps({"status": "accepted"}), False, True

            if name == "submit_design_review":
                if "approved" not in args:
                    return json.dumps({"error": "submit_design_review requires boolean 'approved'"}), True, False
                v_str = "APPROVED" if args.get("approved") else "REJECTED"
                tool_log.append(f"submit_design_review({v_str}, score={args.get('score', 0)})")
                await self._append_stream_note(
                    f"\n[Tool] submit_design_review({v_str} · {args.get('score', 0)}/100) ✓"
                )
                return json.dumps({"status": "accepted"}), False, True

        return json.dumps({"error": f"Unhandled tool '{name}'"}), True, False

    def _add_feed(
        self,
        role: AgentRole,
        model_used: str,
        title: str,
        summary: str,
        metrics: StreamMetrics,
        content_override: str = "",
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
                model=model_used,
                title=title,
                summary=summary,
                content=content_override or metrics.content or summary,
                thinking=metrics.thinking,
                cycle=cycle,
                task_id=task_id,
                iteration=iteration,
                verdict=verdict,
                tokens_per_sec=round(metrics.tokens_per_sec, 1),
                tokens=metrics.completion_tokens,
            ),
        )

    async def _run_pipeline(self, resume_existing_plan: bool = False) -> None:
        try:
            last_review: Optional[ReviewVerdict] = (
                self.state.review_history[-1] if (resume_existing_plan and self.state.review_history) else None
            )
            previous_plan: Optional[DesignPlan] = self.state.plan if resume_existing_plan else None
            start_cycle = max(1, self.state.macro_cycle) if resume_existing_plan else 1

            # Determine whether the existing plan is finalized or needs Director (re)planning
            skip_director_first_cycle = False
            if resume_existing_plan and self.state.plan and self.state.plan.tasks:
                plan_obj = self.state.plan
                is_finalized = plan_obj.plan_finalized or any(
                    t.status != TaskStatus.PENDING or bool(t.current_output) for t in plan_obj.tasks
                )
                if last_review and last_review.cycle == plan_obj.cycle and not last_review.approved:
                    # Last review rejected this cycle -> advance to next cycle Director replan
                    start_cycle = plan_obj.cycle + 1
                    skip_director_first_cycle = False
                elif is_finalized:
                    skip_director_first_cycle = True

            for cycle in range(start_cycle, self.config.max_macro_cycles + 1):
                await self._check_gates()
                self.state.macro_cycle = cycle
                self.state.active_task_id = None
                self.state.active_task_index = -1

                # ── 1. DIRECTOR: Create or revise Design Plan ──────────────
                if skip_director_first_cycle and cycle == start_cycle and self.state.plan and self.state.plan.tasks:
                    plan = self.state.plan
                    previous_plan = plan
                    skip_director_first_cycle = False
                else:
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
                    d_res = await self._invoke_role_with_tools(
                        AgentRole.DIRECTOR, DIRECTOR_SYSTEM, director_prompt, d_title
                    )
                    plan = d_res.built_plan
                    if plan is None or not plan.tasks:
                        raise RuntimeError("Director finalized plan without adding any tasks.")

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
                    plan_md = (
                        f"**{plan.title}**\n\n{plan.summary}\n\n"
                        + "\n".join(f"- **{t.id}**: {t.title}" for t in plan.tasks)
                    )
                    self._add_feed(
                        AgentRole.DIRECTOR,
                        d_res.model_used,
                        f"Design Plan (Cycle {cycle}): {plan.title}",
                        f"{len(plan.tasks)} tasks planned · {plan.summary[:150]}",
                        d_res.metrics,
                        content_override=d_res.metrics.content or plan_md,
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
                    qa_feedback: Optional[QAVerdict] = (
                        task.qa_history[-1]
                        if (task.qa_history and not task.qa_history[-1].passed)
                        else None
                    )
                    self._force_approve = False

                    # If resuming a task that already finished Engineering and was in QA_REVIEW,
                    # jump directly to QA Audit instead of re-running Engineer!
                    resume_at_qa = (
                        task.status == TaskStatus.QA_REVIEW and bool(task.current_output)
                    )
                    if resume_at_qa:
                        start_qa_iter = max(1, task.qa_iteration)
                    elif qa_feedback and task.qa_iteration > 0:
                        start_qa_iter = min(self.config.max_qa_loops, task.qa_iteration + 1)
                    else:
                        start_qa_iter = 1

                    for qa_iter in range(start_qa_iter, self.config.max_qa_loops + 1):
                        await self._check_gates()
                        task.qa_iteration = qa_iter

                        if resume_at_qa:
                            resume_at_qa = False
                            full_output = task.current_output
                            revision = (
                                task.revisions[-1]
                                if task.revisions
                                else TaskRevision(
                                    iteration=qa_iter,
                                    cycle=cycle,
                                    output_markdown=full_output,
                                    files=list(task.current_files),
                                )
                            )
                        else:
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
                                workspace_tree=self.workspace.tree_summary(),
                                api_index=self.workspace.build_api_index(),
                                qa_feedback=qa_feedback,
                                user_guidance=self._consume_guidance(),
                            )
                            e_title = (
                                f"Cycle {cycle} · {task.id}: {task.title} · Engineer (Iter {qa_iter})"
                            )
                            e_res = await self._invoke_role_with_tools(
                                AgentRole.ENGINEER,
                                ENGINEER_SYSTEM,
                                eng_prompt,
                                e_title,
                                expected_target_files=task.target_files,
                            )

                            # Merge newly written artifacts with prior files from earlier iterations of this task
                            merged_files: dict[str, FileArtifact] = {
                                f.path: f for f in task.current_files
                            }
                            for art in e_res.written_artifacts:
                                merged_files[art.path] = art
                            artifacts = list(merged_files.values())

                            deliverable_md = str(
                                (e_res.completion_args or {}).get("deliverable_markdown")
                                or (e_res.completion_args or {}).get("summary")
                                or ""
                            )

                            # Append concise file code blocks to deliverable_md so Revision Diffs show file changes too!
                            full_output = deliverable_md
                            if artifacts:
                                file_sections = [
                                    f"\n\n#### `{a.path}`\n```{a.language}\n{a.content}\n```"
                                    for a in artifacts
                                    if a.path not in deliverable_md or a.content[:60] not in deliverable_md
                                ]
                                if file_sections:
                                    full_output = deliverable_md + "".join(file_sections)

                            task.current_output = full_output
                            task.current_files = artifacts

                            revision = TaskRevision(
                                iteration=qa_iter,
                                cycle=cycle,
                                output_markdown=full_output,
                                files=artifacts,
                            )
                            task.revisions.append(revision)

                            files_note = f" · {len(artifacts)} file(s)" if artifacts else ""
                            self._add_feed(
                                AgentRole.ENGINEER,
                                e_res.model_used,
                                f"{task.id}: {task.title} (Iter {qa_iter})",
                                f"Delivered {e_res.metrics.completion_tokens} tokens @ {e_res.metrics.tokens_per_sec:.1f} tok/s{files_note}",
                                e_res.metrics,
                                content_override=full_output,
                                cycle=cycle,
                                task_id=task.id,
                                iteration=qa_iter,
                            )
                            save_run(self.state)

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
                            engineer_output=full_output,
                            iteration=qa_iter,
                        )
                        q_title = f"Cycle {cycle} · {task.id}: {task.title} · QA Audit (Iter {qa_iter})"
                        q_res = await self._invoke_role_with_tools(
                            AgentRole.QA, QA_SYSTEM, qa_prompt, q_title
                        )
                        verdict = _qa_from_tool_args(q_res.completion_args or {}, iteration=qa_iter)
                        if self._force_approve:
                            self._force_approve = False
                            verdict.passed = True
                            verdict.summary = f"{verdict.summary} (Force-approved by user)"

                        task.qa_history.append(verdict)
                        revision.qa_verdict = verdict

                        qa_md = (
                            f"**Verdict:** {'PASS' if verdict.passed else 'FAIL'} ({verdict.score}/100)\n\n"
                            f"{verdict.summary}\n"
                            + (
                                "\n**Issues:**\n" + "\n".join(f"- {i}" for i in verdict.issues)
                                if verdict.issues
                                else ""
                            )
                            + (f"\n\n**Fix Instructions:**\n{verdict.fix_instructions}" if verdict.fix_instructions else "")
                        )
                        self._add_feed(
                            AgentRole.QA,
                            q_res.model_used,
                            f"QA Audit {task.id} (Iter {qa_iter}) — {verdict.score}/100",
                            verdict.summary,
                            q_res.metrics,
                            content_override=qa_md,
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
                        task.status = TaskStatus.PASSED
                        save_run(self.state)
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
                r_res = await self._invoke_role_with_tools(
                    AgentRole.REVIEW, REVIEW_SYSTEM, rev_prompt, r_title
                )
                review_verdict = _review_from_tool_args(r_res.completion_args or {}, cycle=cycle)
                self.state.review_history.append(review_verdict)
                last_review = review_verdict

                rev_md = (
                    f"**Decision:** {'APPROVED' if review_verdict.approved else 'REJECTED'} "
                    f"({review_verdict.score}/100)\n\n{review_verdict.summary}\n"
                    + (
                        "\n**Critical Gaps:**\n"
                        + "\n".join(f"- {g}" for g in review_verdict.critical_gaps)
                        if review_verdict.critical_gaps
                        else ""
                    )
                    + (
                        f"\n\n**Revision Instructions:**\n{review_verdict.revision_instructions}"
                        if review_verdict.revision_instructions
                        else ""
                    )
                )
                self._add_feed(
                    AgentRole.REVIEW,
                    r_res.model_used,
                    f"Final Design Review (Cycle {cycle}) — {review_verdict.score}/100",
                    review_verdict.summary,
                    r_res.metrics,
                    content_override=rev_md,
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
                    affected = set(review_verdict.affected_task_ids)
                    for t in plan.tasks:
                        if not affected or t.id in affected:
                            t.status = TaskStatus.NEEDS_REVISION
                    save_run(self.state)
                    await self._emit("chime", {"sound": "review_rejected"})
                    await self._emit("state")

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
