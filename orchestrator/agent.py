"""Runs one agent role step: a tool-calling conversation that ends with the role's completion tool."""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from .context import Message, char_share, clip_middle, compact, estimate_tokens, for_model, message_budget
from .models import AgentRole, DesignPlan, FeedEntry, FileArtifact, utc_now_iso
from .ollama_client import (
    ModelUnavailableError,
    OllamaOfflineError,
    OllamaTransientError,
    RepetitionLoopError,
    ThinkingNotSupportedError,
    StreamMetrics,
    ToolCall,
    ToolCallStreamError,
    ToolsNotSupportedError,
)
from .prompts import COMMAND_RULES, append_host_environment, lookup_section
from .text_tools import recover_tool_calls
from .tool_executor import ToolExecutor
from .research import ANSWER_FORM, Researcher
from .tools import LOOKUP_ROLES, RESEARCH_TOOLS, ROLE_COMPLETION_TOOL, ROLE_TOOLS, TOOL_LOOKUP_PACKAGE
from .workspace import detect_host_environment

if TYPE_CHECKING:
    from .engine import OrchestratorEngine

MAX_TURNS = {AgentRole.ENGINEER: 80, AgentRole.DIRECTOR: 60, AgentRole.QA: 40, AgentRole.REVIEW: 40}
RETRY_DELAYS_SEC = (2.0, 6.0, 15.0)
CHECKPOINT_AFTER_TURNS = 14
MAX_WORKING_COMMANDS = 3


@dataclass
class RoleTurnResult:
    metrics: StreamMetrics
    model_used: str
    args: dict[str, Any] = field(default_factory=dict)
    plan: Optional[DesignPlan] = None
    artifacts: list[FileArtifact] = field(default_factory=list)
    turns: int = 0
    prompt_eval_sec: float = 0.0
    load_sec: float = 0.0


class AgentStep:
    """One role step. Handles retries, strikes, model fallback, context hygiene and progress guards."""

    def __init__(
        self,
        engine: "OrchestratorEngine",
        role: AgentRole,
        system_prompt: str,
        user_prompt: str,
        title: str,
        expected_files: Optional[list[str]] = None,
    ) -> None:
        self.engine = engine
        self.state = engine.state
        self.role = role
        self.role_config = engine.config.roles[role]
        self.system_prompt = self.role_config.system_prompt_override.strip() or system_prompt
        self.user_prompt = user_prompt
        self.title = title
        self.required_tool = ROLE_COMPLETION_TOOL[role]
        self.max_failures = max(1, engine.config.max_tool_failures)

        self.model = self.role_config.model
        self.num_ctx = self.role_config.num_ctx
        self.tried = {self.model}
        self.think = self.role_config.think
        self.strikes = 0
        self.last_failure = ""
        self.guidance: list[str] = []  # Delivered during this step; must survive history resets

        can_run = engine.config.allow_shell_commands and engine.workspace.persist
        self.tools = [t for t in ROLE_TOOLS[role] if can_run or t["function"]["name"] not in ("run_command", "run_script")]
        researcher = engine.researcher(self._read_isolated) if role in LOOKUP_ROLES else None
        if researcher:
            extra = [TOOL_LOOKUP_PACKAGE] if researcher.online else []
            extra += RESEARCH_TOOLS if researcher.can_research else []
            self.tools = self.tools[:-1] + extra + self.tools[-1:]
            self.system_prompt += lookup_section(researcher.online, researcher.can_research)
        if can_run:
            self.system_prompt += COMMAND_RULES
        self.executor = ToolExecutor(
            role=role,
            required_tool=self.required_tool,
            workspace=engine.workspace,
            config=engine.config,
            num_ctx=self.num_ctx,
            note=engine.note,
            emit=engine.emit,
            cancel_event=engine.cancel_event,
            cycle=self.state.macro_cycle,
            expected_files=expected_files,
            researcher=researcher,
            on_plan=self._publish_plan,
            on_working_command=self._remember_command,
        )

        self.messages: list[Message] = []
        self.totals = StreamMetrics()
        self.turns = 0
        self.prompt_eval_sec = 0.0
        self.load_sec = 0.0
        self.turns_since_refresh = 0
        self.turns_since_write = 0
        self._thinking_turns = 0
        self._new_thinking_block = True
        self._thoughts: list[str] = []
        self._outputs: list[str] = []

    def _publish_plan(self, plan: DesignPlan) -> None:
        self.state.plan = plan

    def _remember_command(self, command: str) -> None:
        """Later steps start with fresh contexts; this saves them from working out the toolchain again."""
        if len(command) <= 400 and "\n" not in command:
            others = [c for c in self.state.working_commands if c != command]
            self.state.working_commands = [command, *others][:MAX_WORKING_COMMANDS]

    # ── Conversation state ───────────────────────────────────────────────────

    def _reset_messages(self, extra: str = "") -> None:
        content = self.user_prompt
        if self.guidance:
            content += "\n\n## LIVE USER GUIDANCE\n" + "\n".join(self.guidance)
        if extra:
            content += f"\n\n{extra}"
        self.messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": content}]

    def _say(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    async def _strike(self, reason: str, label: str = "Tool Strike") -> None:
        self.strikes += 1
        self.last_failure = reason
        self.state.telemetry.tool_strikes = self.strikes
        await self.engine.note(f"\n[{label} {self.strikes}/{self.max_failures}] {self.model}: {reason}")

    # ── Main loop ────────────────────────────────────────────────────────────

    async def run(self) -> RoleTurnResult:
        await self.engine.check_gates()
        self._begin()
        await self.engine.emit("state")
        environment = await asyncio.to_thread(detect_host_environment)
        self.system_prompt = append_host_environment(self.system_prompt, environment)
        self._reset_messages()
        await self._prepare_model()

        budget = MAX_TURNS[self.role]
        turns_left = budget
        while turns_left > 0:
            await self.engine.check_gates()
            if self.role == AgentRole.QA and self.engine.force_approve_requested:
                return self._result({"passed": True, "score": 100, "summary": "Force-approved by user."})
            await self._deliver_guidance()
            await self._maybe_checkpoint(turns_left)
            tools = await self._apply_guards(turns_left)

            self.turns += 1
            self.turns_since_refresh += 1
            self.turns_since_write += 1
            self.executor.command_failed = False
            metrics = await self._generate(tools)
            if metrics is not None:
                args = await self._handle_response(metrics, tools, final_turn=turns_left == 1)
                if args is not None:
                    return self._result(args)
            turns_left -= 1

            if self.strikes >= self.max_failures:
                await self._switch_model()
                turns_left = budget  # The replacement deserves a full attempt

        raise RuntimeError(
            f"'{self.model}' did not call '{self.required_tool}' within {budget} turns."
            + (f" Last problem: {self.last_failure}" if self.last_failure else "")
        )

    def _begin(self) -> None:
        st = self.state
        st.active_role = self.role
        st.live_stream_title = self.title
        st.live_stream_text = ""
        st.live_thinking_text = ""
        st.updated_at = utc_now_iso()
        tele = st.telemetry
        tele.active_role = self.role
        tele.active_model = self.model
        tele.fallback_from_model = ""
        tele.tool_strikes = 0
        tele.active_tool = ""
        tele.num_ctx = self.num_ctx
        tele.phase = "loading_model"
        tele.tokens_per_sec = tele.ttft_ms = 0.0
        tele.completion_tokens = tele.turn_completion_tokens = tele.prompt_tokens = 0

    async def _prepare_model(self) -> None:
        """Free VRAM once per model switch; polling before every turn would only add latency."""
        if self.engine.config.unload_on_model_switch:
            if unloaded := await self.engine.ollama.unload_other_models(self.model):
                await self.engine.note(f"[VRAM] Unloaded {', '.join(unloaded)} before loading {self.model}")

    async def _deliver_guidance(self) -> None:
        if text := self.engine.consume_guidance():
            self.guidance.append(text)
            self._say(f"## LIVE USER GUIDANCE (Act on this immediately)\n{text}")
            await self.engine.note(f"\n[User Guidance] {text}")

    async def _maybe_checkpoint(self, turns_left: int) -> None:
        """Restart a long debugging loop from a clean context, but only right after a failed command."""
        if (
            self.role != AgentRole.ENGINEER
            or not self.executor.command_failed
            or self.turns_since_refresh < CHECKPOINT_AFTER_TURNS
            or turns_left <= 4
            or estimate_tokens(self.messages) <= message_budget(self.num_ctx) // 2
        ):
            return
        self.turns_since_refresh = 0
        self.executor.read_counts.clear()
        cmd = self.executor.last_command
        self._reset_messages(
            "## Fresh-Context Checkpoint\n"
            "Your earlier edit history was cleared to keep reasoning sharp. All your work is on disk.\n"
            f"{self.executor.progress_note()}\n\n"
            f"### Latest Command Failure (`{cmd.get('command', '')}` — exit {cmd.get('exit_code')})\n"
            f"STDOUT:\n{cmd.get('stdout', '')[-3500:]}\nSTDERR:\n{cmd.get('stderr', '')[-1500:]}\n\n"
            "Inspect only the failing lines with `read_file(path, start_line, end_line)`, fix them with `edit_file`, "
            f"verify with `run_command`, then call `{self.required_tool}`."
        )
        await self.engine.note("\n[Context Hygiene] Refreshed working context after a build/test failure")

    async def _apply_guards(self, turns_left: int) -> list[dict[str, Any]]:
        """Append progress warnings and return the tools allowed this turn."""

        def only(*names: str) -> list[dict[str, Any]]:
            return [t for t in self.tools if t["function"]["name"] in names]

        if turns_left == 1:
            self._say(
                f"[FINAL TURN] All other tools are now disabled. Call `{self.required_tool}` right now "
                "to hand off your current progress."
            )
            return only(self.required_tool)
        if turns_left in (5, 2):
            self._say(
                f"[TURN BUDGET WARNING] Only {turns_left} turns remain. Wrap up and call `{self.required_tool}`."
            )
        if self.role != AgentRole.ENGINEER:
            return self.tools

        missing = self.executor.missing_files()
        if self.executor.written and not missing:
            return self.tools
        pending = ", ".join(missing or self.executor.expected_files) or "your deliverable files"
        if self.turns_since_write == 10:
            self._say(
                f"[ACTION REQUIRED] You have spent 10 turns without writing any code. Pending: {pending}. "
                "Stop inspecting and call `write_file` for the next file now."
            )
            await self.engine.note("\n[Progress Guard] 10 read-only turns — nudging Engineer to start writing")
        elif self.turns_since_write >= 15:
            self.turns_since_write = 6
            self._say(
                f"[PROGRESS LOCK] Read, search and command tools are paused for this turn. "
                f"Call `write_file` or `edit_file` now for: {pending}."
            )
            await self.engine.note("\n[Progress Guard] Requiring write_file/edit_file this turn")
            return only("write_file", "edit_file", self.required_tool)
        return self.tools

    async def _read_isolated(self, messages: list[Message]) -> str:
        """Answer from outside text in a separate call: no tools, and nothing from this step's conversation."""
        for think in dict.fromkeys(("off", "")):
            try:
                metrics = await self.engine.ollama.stream_chat(
                    model=self.model,
                    messages=messages,
                    num_ctx=self.num_ctx,  # The same as the agent's, so the model is not reloaded
                    temperature=0.1,
                    keep_alive=self.role_config.keep_alive,
                    think=think,
                    schema=ANSWER_FORM,
                    cancel_event=self.engine.cancel_event,
                )
            except ThinkingNotSupportedError:
                continue
            tele = self.state.telemetry
            tele.total_prompt_tokens += metrics.prompt_tokens
            tele.total_completion_tokens += metrics.completion_tokens
            return metrics.content
        return ""

    # ── Generation ───────────────────────────────────────────────────────────

    async def _generate(self, tools: list[dict[str, Any]]) -> Optional[StreamMetrics]:
        """Stream one response. Returns None when it failed in a way that was recorded as a strike."""
        tele = self.state.telemetry
        tele.active_model = self.model
        tele.active_tool = ""
        tele.phase = "loading_model"
        await self.engine.emit("token")
        self._new_thinking_block = True

        # Keep the compacted history: re-trimming a full copy each turn would break Ollama's prefix cache
        self.messages = compact(
            self.messages,
            self.num_ctx,
            forget_read=lambda key: self.executor.read_counts.pop(key, None),
            progress_note=self.executor.progress_note(),
        )
        try:
            metrics = await self._stream_with_retry(tools)
        except RepetitionLoopError as exc:
            await self._strike(str(exc), "Loop Detected · Strike")
            self.state.live_thinking_text = ""
            self._thinking_turns = 0
            self._say(
                "STOP: you were repeating yourself verbatim. Decide concisely and make your next tool call now."
            )
        except ToolCallStreamError as exc:
            await self._strike(f"malformed tool-call syntax: {exc}")
            self._say(
                f"TOOL CALL FAILED: Ollama could not parse your tool call ({exc}). Emit exactly ONE tool call "
                "with valid, properly closed arguments."
            )
        except (ToolsNotSupportedError, ModelUnavailableError, OllamaTransientError) as exc:
            if isinstance(exc, OllamaOfflineError):
                raise  # No other model would do better
            await self._strike(str(exc), "Model Error · Strike")
            self.strikes = self.max_failures  # Retrying the same model is pointless
        else:
            self._record(metrics)
            return metrics
        return None

    async def _stream_with_retry(self, tools: list[dict[str, Any]]) -> StreamMetrics:
        attempt = 0
        while True:
            try:
                return await self.engine.ollama.stream_chat(
                    model=self.model,
                    messages=for_model(self.messages),
                    tools=tools,
                    num_ctx=self.num_ctx,
                    # Warmer on retries to escape deterministic failures, but never below the user's setting
                    temperature=max(self.role_config.temperature, min(0.85, self.role_config.temperature + self.strikes * 0.12)),
                    keep_alive=self.role_config.keep_alive,
                    think=self.think,
                    on_token=self._on_token,
                    cancel_event=self.engine.cancel_event,
                )
            except ThinkingNotSupportedError as exc:
                if not self.think:
                    raise
                # "low" may be too fine-grained for a model that only knows on and off
                await self.engine.note(f"\n[Thinking] {exc} Using the model's default instead.")
                self.think = ""
            except OllamaTransientError as exc:
                if attempt == len(RETRY_DELAYS_SEC):
                    raise
                delay = RETRY_DELAYS_SEC[attempt]
                attempt += 1
                await self.engine.note(f"\n[Connection] {exc} Retrying in {delay:g}s...")
                await asyncio.sleep(delay)

    async def _on_token(self, content: str, thinking: str, tps: float, tokens: int, phase: str) -> None:
        st = self.state
        if content:
            st.live_stream_text += content
        if thinking:
            if self._new_thinking_block:
                self._new_thinking_block = False
                self._thinking_turns += 1
                if st.live_thinking_text.strip():
                    st.live_thinking_text += f"\n\n─── Turn {self._thinking_turns} ───\n"
            st.live_thinking_text += thinking
        tele = st.telemetry
        tele.phase = phase
        tele.tokens_per_sec = round(tps, 1)
        tele.turn_completion_tokens = tokens
        tele.completion_tokens = self.totals.completion_tokens + tokens
        self.engine.sample_speed(tps)
        await self.engine.emit("token")

    def _record(self, m: StreamMetrics) -> None:
        total = self.totals
        total.prompt_tokens = m.prompt_tokens
        total.completion_tokens += m.completion_tokens
        total.tokens_per_sec = m.tokens_per_sec
        total.ttft_ms = m.ttft_ms
        total.elapsed_sec += m.elapsed_sec
        self.prompt_eval_sec += m.prompt_eval_ms / 1000
        self.load_sec += m.load_duration_ms / 1000
        if m.content.strip():
            self._outputs.append(m.content)
        if m.thinking.strip():
            prefix = f"─── Turn {self._thinking_turns} ───\n" if self._thinking_turns > 1 else ""
            self._thoughts.append(prefix + m.thinking.strip())

        tele = self.state.telemetry
        tele.prompt_tokens = m.prompt_tokens
        tele.turn_completion_tokens = m.completion_tokens
        tele.completion_tokens = total.completion_tokens
        tele.total_prompt_tokens += m.prompt_tokens
        tele.total_completion_tokens += m.completion_tokens
        tele.tokens_per_sec = round(m.tokens_per_sec, 1)
        tele.ttft_ms = round(m.ttft_ms)
        tele.load_duration_ms = m.load_duration_ms
        self.engine.sample_speed(m.tokens_per_sec, force=True)

    # ── Tool handling ────────────────────────────────────────────────────────

    async def _handle_response(
        self, metrics: StreamMetrics, tools: list[dict[str, Any]], final_turn: bool
    ) -> Optional[dict[str, Any]]:
        """Execute the response's tool calls. Returns completion arguments when the step is done."""
        allowed = {t["function"]["name"] for t in tools}
        calls = metrics.tool_calls
        if not calls and (calls := recover_tool_calls(metrics.content, allowed)):
            metrics.content = ""
            await self.engine.note(f"\n[Recovered] {self.model} wrote its tool call as text; executing it")
        if not calls:
            await self._handle_no_call(metrics)
            return None

        reply: Message = {
            "role": "assistant",
            "content": metrics.content,
            "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls],
        }
        if metrics.thinking:
            # Verbatim, so the rendered tokens keep matching Ollama's cached prefix. Only a huge one is shortened:
            # whatever is missing here gets worked out again.
            reply["thinking"] = clip_middle(metrics.thinking, max(24_000, char_share(self.num_ctx, 0.3)))
        self.messages.append(reply)

        nudge = ""
        for call in calls:
            done, call_nudge = await self._run_call(call, allowed, final_turn)
            if done is not None:
                return done
            nudge = call_nudge or nudge
        if nudge:
            self._say(nudge)
        return None

    async def _run_call(
        self, call: ToolCall, allowed: set[str], final_turn: bool
    ) -> tuple[Optional[dict[str, Any]], str]:
        tele = self.state.telemetry
        tele.phase = "calling_tool"
        tele.active_tool = call.name or "unknown"
        await self.engine.emit("token")

        if call.parse_error or call.name not in allowed:
            error = call.parse_error or f"Tool '{call.name}' is not available this turn. Available: {', '.join(sorted(allowed))}"
            await self._strike(error)
            self.messages.append({"role": "tool", "tool_name": call.name, "content": f"ERROR: {error}"})
            return None, ""

        result = await self.executor.execute(call.name, call.arguments, final_turn=final_turn)
        if result.strike:
            await self._strike(f"{call.name}: {result.text}")
        else:
            self.strikes = tele.tool_strikes = 0
            if result.ok and call.name in ("write_file", "edit_file"):
                self.turns_since_write = 0
        self.messages.append(
            {"role": "tool", "tool_name": call.name, "content": result.text, "_meta": result.meta}
        )
        return (result.args if result.complete else None), result.nudge

    async def _handle_no_call(self, metrics: StreamMetrics) -> None:
        if metrics.content.strip():
            self.messages.append({"role": "assistant", "content": metrics.content})
        if metrics.truncated:
            await self._strike("response hit the output limit before any tool call")
            self._say(
                "Your response was cut off by the context limit before you called a tool. Think far more briefly "
                "and call one tool now; split large files into smaller ones."
            )
            return
        await self._strike("replied without calling a tool")
        self._say(
            "TOOL CALL REQUIRED: you replied with plain text. Continue by calling the next tool you need, "
            f"or `{self.required_tool}` if your work is finished."
        )

    async def _switch_model(self) -> None:
        """Hand the step to another model after repeated failures, or fail with the real reason."""
        failed = self.model
        replacement = await self.engine.select_fallback_model(self.tried)
        if not replacement:
            raise RuntimeError(
                f"'{failed}' could not complete the {self.role.value} step and no other tool-capable model is "
                f"available. Last problem: {self.last_failure}"
            )
        self.model = replacement
        self.tried.add(replacement)
        self.think = self.role_config.think
        self.strikes = 0
        self.turns_since_write = self.turns_since_refresh = 0

        tele = self.state.telemetry
        tele.fallback_from_model = failed
        tele.active_model = replacement
        tele.tool_strikes = 0
        tele.phase = "fallback_switch"
        text = f"⚡ [FALLBACK SWITCH] {failed} → {replacement}. Reason: {self.last_failure}"
        await self.engine.note(f"\n{text}\n")
        self.state.feed.insert(
            0,
            FeedEntry(
                id=uuid.uuid4().hex[:10],
                role=self.role,
                model=replacement,
                title=f"Model Fallback: {failed} → {replacement}",
                summary=f"{replacement} took over: {self.last_failure[:200]}",
                content=text,
                cycle=self.state.macro_cycle,
                task_id=self.state.active_task_id,
                verdict="FALLBACK",
            ),
        )
        await self.engine.emit("chime", {"sound": "qa_failed"})
        await self.engine.emit("state")

        self.executor.read_counts.clear()
        if self.role == AgentRole.DIRECTOR:
            self.executor.reset_plan()  # A half-built plan would mix two designs
        note = self.executor.progress_note()
        self._reset_messages(f"## Work Already Done In This Step\n{note}" if note else "")
        await self._prepare_model()

    def _result(self, args: dict[str, Any]) -> RoleTurnResult:
        self.state.telemetry.active_tool = ""
        self.state.updated_at = utc_now_iso()
        self.totals.content = "\n\n".join(self._outputs)
        self.totals.thinking = "\n\n".join(self._thoughts)
        return RoleTurnResult(
            metrics=self.totals,
            model_used=self.model,
            args=args,
            plan=self.executor.plan if self.role == AgentRole.DIRECTOR else None,
            artifacts=list(self.executor.written.values()),
            turns=self.turns,
            prompt_eval_sec=self.prompt_eval_sec,
            load_sec=self.load_sec,
        )
