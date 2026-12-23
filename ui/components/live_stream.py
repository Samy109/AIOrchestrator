"""Live token streaming workspace, always-visible thinking stream, and agent handoff feed."""
from __future__ import annotations

import html
import json

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from orchestrator.models import ROLE_META, FeedEntry, RunState, RunStatus

from ..theme import BAD, GOOD, MUTED, WARN, fmt_duration, pill
from .stream_view import STREAM_JS, StreamView

VERDICT_COLORS = {"PASS": GOOD, "APPROVED": GOOD, "FALLBACK": WARN}
FEED_LIMIT = 30


def _copy(text: str, what: str) -> None:
    if text:
        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(text)});")
        ui.notify(f"Copied {what}", type="positive")


def _waiting_message(state: RunState) -> str:
    if state.status != RunStatus.RUNNING:
        return "Model output and tool calls appear here while your team works."
    return {
        "loading_model": "Loading the model into memory...",
        "thinking": "Thinking (shown above). Output and tool calls appear here next.",
        "calling_tool": f"Running {state.telemetry.active_tool or 'a tool'}...",
    }.get(state.telemetry.phase, "Waiting for the first token...")


class LiveStreamPanel:
    """Shows full real-time token streaming (thinking + output + tool calls) and handoff timeline."""

    def __init__(self) -> None:
        self._state = RunState()
        self._feed_items: dict[str, ui.expansion] = {}
        ui.add_head_html(STREAM_JS)

        with ui.column().classes("w-full gap-3"):
            self.banner = ui.html("", sanitize=False).classes("w-full")

            self.thinking_box = ui.column().classes("w-full studio-card-elevated overflow-hidden gap-0")
            with self.thinking_box:
                self._pane_header("Thinking", lambda: _copy(self._state.live_thinking_text, "the thinking trace"))
                self.thinking = StreamView(28_000, "clamp(130px, 20vh, 260px)", quiet=True)
            self.thinking_box.set_visibility(False)

            with ui.column().classes("w-full studio-card-elevated overflow-hidden gap-0"):
                self._pane_header("Output and tool calls", lambda: _copy(self._state.live_stream_text, "the output"))
                self.output = StreamView(40_000, "clamp(240px, 38vh, 620px)")

            with ui.row().classes("w-full items-center justify-between mt-1"):
                ui.label("Handoffs and verdicts").classes("studio-heading")
                self.feed_count = ui.label("").classes("text-xs text-studio-muted")
            self.feed_container = ui.column().classes("w-full gap-2")

    @staticmethod
    def _pane_header(title: str, on_copy) -> None:
        with ui.row().classes("w-full items-center justify-between pl-4 pr-2 py-1 border-b studio-border"):
            ui.label(title).classes("studio-heading")
            ui.button("Copy", icon="content_copy", on_click=on_copy).props("flat dense size=sm")

    def update_stream_only(self, state: RunState) -> None:
        """Fast path called during token streaming to avoid rebuilding the feed."""
        self._state = state
        running = state.status == RunStatus.RUNNING
        thinking_now = running and state.telemetry.phase == "thinking"
        meta = ROLE_META[state.active_role] if state.active_role else None
        who = pill(meta["label"], meta["color"], dot=True) if meta else pill("No agent active", MUTED)
        fallback = state.telemetry.fallback_from_model
        self.banner.content = f"""
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            {who}
            <span style="font-size:0.88rem;font-weight:600;">{html.escape(state.live_stream_title or "Ready to start")}</span>
            {pill(f"Fallback from {fallback}", WARN) if fallback else ""}
          </div>
          <span style="font-size:0.75rem;font-family:var(--font-mono);color:var(--text-muted);">{html.escape(state.telemetry.active_model)}</span>
        </div>
        """

        self.thinking_box.set_visibility(bool(state.live_thinking_text))
        self.thinking.update(state.live_thinking_text, live=thinking_now)
        self.output.update(state.live_stream_text, live=running and not thinking_now, placeholder=_waiting_message(state))

    def update_full(self, state: RunState) -> None:
        self.update_stream_only(state)
        total = len(state.feed)
        self.feed_count.text = f"Latest {FEED_LIMIT} of {total}" if total > FEED_LIMIT else f"{total} so far"

        # The feed is newest-first and append-only: add what is new, so open entries stay open
        shown = state.feed[:FEED_LIMIT]
        keep = {entry.id for entry in shown}
        for entry_id in [i for i in self._feed_items if i not in keep]:
            self._feed_items.pop(entry_id).delete()
        for entry in reversed(shown):
            if entry.id not in self._feed_items:
                with self.feed_container:
                    item = self._build_feed_item(entry)
                item.move(target_index=0)
                self._feed_items[entry.id] = item

    def _build_feed_item(self, entry: FeedEntry) -> ui.expansion:
        verdict = pill(entry.verdict.capitalize(), VERDICT_COLORS.get(entry.verdict, BAD)) if entry.verdict else ""
        details = [entry.model, f"{entry.tokens:,} tok", f"{entry.tokens_per_sec:.1f} tok/s"]
        if entry.elapsed_sec:
            details.append(fmt_duration(entry.elapsed_sec))

        with ui.expansion().classes("w-full studio-card-elevated overflow-hidden").props("dense") as item:
            with item.add_slot("header"):
                ui.html(
                    f"""
                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px 12px;padding:3px 0;">
                      <div style="display:flex;align-items:center;gap:9px;min-width:0;--c:{ROLE_META[entry.role]["color"]};">
                        <span class="studio-dot"></span>
                        <span style="font-weight:600;font-size:0.82rem;">{html.escape(entry.title)}</span>
                        {verdict}
                      </div>
                      <div style="font-family:var(--font-mono);font-size:0.73rem;color:var(--text-muted);">{html.escape(" · ".join(details))}</div>
                    </div>
                    """,
                    sanitize=False,
                ).classes("w-full")
            body = ui.column().classes("w-full p-3 gap-2")

        def fill(e: ValueChangeEventArguments) -> None:
            """Render the body on first open; most entries are never opened."""
            if not e.value or body.default_slot.children:
                return
            with body:
                ui.label(entry.summary).classes("text-sm text-studio-secondary whitespace-pre-wrap")
                if entry.thinking:
                    with ui.expansion("Thinking trace", icon="psychology").classes("w-full text-sm").props("dense"):
                        ui.html(
                            '<pre style="white-space:pre-wrap;font-size:0.78rem;color:var(--text-secondary);margin:0;">'
                            f"{html.escape(entry.thinking)}</pre>",
                            sanitize=False,
                        )
                ui.markdown(entry.content).classes("studio-markdown w-full")

        item.on_value_change(fill)
        return item
