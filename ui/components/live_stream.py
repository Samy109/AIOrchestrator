"""Live token streaming workspace, always-visible thinking stream, and agent handoff feed."""
from __future__ import annotations

import html
import json
import re

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from orchestrator.models import ROLE_META, FeedEntry, RunState, RunStatus

CONSOLE_HOTKEYS_JS = """
<script>
if (!window._studioConsoleHotkeysBound) {
  window._studioConsoleHotkeysBound = true;
  document.addEventListener('keydown', function(e) {
    const active = document.activeElement;
    if (!active) return;
    const box = active.closest && active.closest('.console-selectable');
    if (!box) return;
    const key = (e.key || '').toLowerCase();
    if ((e.ctrlKey || e.metaKey) && key === 'a') {
      e.preventDefault();
      e.stopPropagation();
      const range = document.createRange();
      range.selectNodeContents(box);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    } else if ((e.ctrlKey || e.metaKey) && key === 'c') {
      const sel = window.getSelection();
      const txt = sel && sel.toString() ? sel.toString() : box.innerText;
      if (txt && navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).catch(() => {});
      }
    }
  }, true);
}
</script>
"""


class LiveStreamPanel:
    """Shows full real-time token streaming (thinking + output + tool calls) and handoff timeline."""

    def __init__(self) -> None:
        self._last_thinking = ""
        self._last_stream = ""
        self._feed_items: dict[str, ui.expansion] = {}
        ui.add_head_html(CONSOLE_HOTKEYS_JS)

        with ui.column().classes("w-full gap-3"):
            # Active stream header
            self.banner = ui.html("", sanitize=False).classes("w-full")

            # Live Thinking / Reasoning pane (expanded by default, copyable with Ctrl+A/Ctrl+C + Copy btn)
            self.thinking_expansion = (
                ui.expansion(icon="psychology", value=True)
                .classes("w-full studio-card-elevated text-xs")
                .style("border-left: 3px solid #f59e0b;")
                .props("dense")
            )
            with self.thinking_expansion.add_slot("header"):
                with ui.row().classes("w-full items-center justify-between pr-2"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("psychology", size="17px").classes("text-amber-400")
                        ui.label("Model Thinking / Reasoning (Live)").classes("text-xs font-semibold")
                    ui.button(
                        "Copy",
                        icon="content_copy",
                        on_click=self._copy_thinking,
                    ).props("flat dense size=xs no-caps").on("click.stop", lambda: None)

            with self.thinking_expansion:
                with ui.scroll_area().classes("w-full px-3 py-2 console-selectable").props(
                    'tabindex="0"'
                ).style("height: 185px;") as self.thinking_scroll:
                    self.thinking_code = ui.html("", sanitize=False).classes("w-full console-selectable")
            self.thinking_expansion.set_visibility(False)

            # Live token & tool-call output box (copyable with Ctrl+A/Ctrl+C + Copy btn)
            with ui.column().classes("w-full studio-card-elevated overflow-hidden gap-0"):
                with ui.row().classes(
                    "w-full items-center justify-between px-3 py-1.5 border-b studio-border"
                ):
                    ui.label("Live Output & Tool Console (Click + Ctrl+A / Ctrl+C)").classes(
                        "text-[11px] font-mono text-studio-muted"
                    )
                    ui.button(
                        "Copy Output",
                        icon="content_copy",
                        on_click=self._copy_stream,
                    ).props("flat dense size=xs no-caps")
                with ui.scroll_area().classes("w-full p-4 console-selectable").props(
                    'tabindex="0"'
                ).style("height: 350px;") as self.stream_scroll:
                    self.stream_html = ui.html("", sanitize=False).classes("w-full console-selectable")

            # Chronological agent handoff feed
            with ui.row().classes("w-full items-center justify-between mt-1"):
                ui.label("Agent Handoff & Verdict Timeline").classes(
                    "text-xs font-semibold uppercase tracking-wider text-studio-muted"
                )
                self.feed_count = ui.label("0 events").classes("text-xs font-mono text-studio-muted")

            self.feed_container = ui.column().classes("w-full gap-2")

    def _copy_thinking(self) -> None:
        if not self._last_thinking:
            return
        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(self._last_thinking)});")
        ui.notify("Copied thinking trace to clipboard!", type="positive")

    def _copy_stream(self) -> None:
        if not self._last_stream:
            return
        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(self._last_stream)});")
        ui.notify("Copied live console output to clipboard!", type="positive")

    def update_stream_only(self, state: RunState) -> None:
        """Fast path called during token streaming to avoid rebuilding the feed."""
        self._last_thinking = state.live_thinking_text or ""
        self._last_stream = state.live_stream_text or ""
        role = state.active_role
        meta = ROLE_META[role] if role else None
        color = meta["color"] if meta else "#64748b"
        role_label = meta["label"] if meta else "Idle"
        model_name = state.telemetry.active_model or "—"
        title = state.live_stream_title or "Ready to orchestrate"
        is_running = state.status == RunStatus.RUNNING
        phase = state.telemetry.phase

        fallback_from = state.telemetry.fallback_from_model or ""
        fallback_badge = (
            f'<span style="font-size:0.68rem;font-weight:700;padding:1px 7px;border-radius:999px;'
            f'background:rgba(249,115,22,0.18);color:#fb923c;">Fallback from {html.escape(fallback_from)}</span>'
            if fallback_from
            else ""
        )

        self.banner.content = f"""
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;
                    padding:8px 12px;border-radius:10px;background:var(--bg-elevated);border-left:3px solid {color};">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.74rem;font-weight:700;color:{color};text-transform:uppercase;">{html.escape(role_label)}</span>
            <span style="font-size:0.82rem;font-weight:600;color:var(--text-primary);">{html.escape(title)}</span>
            {fallback_badge}
          </div>
          <span style="font-size:0.74rem;font-family:'JetBrains Mono',monospace;color:var(--text-muted);">{html.escape(model_name)}</span>
        </div>
        """

        # Live Thinking / Reasoning stream (auto-expanded & auto-scrolling; DOM-capped for 60fps smoothness)
        if state.live_thinking_text:
            self.thinking_expansion.set_visibility(True)
            is_thinking_now = is_running and phase == "thinking"
            think_cursor = '<span class="stream-cursor-think"></span>' if is_thinking_now else ""
            raw_think = state.live_thinking_text
            if len(raw_think) > 28_000:
                raw_think = "... [earlier thinking truncated in live view — click Copy for full trace]\n\n" + raw_think[-28_000:]
            safe_think = html.escape(raw_think)
            safe_think = re.sub(
                r"(─── Turn \d+ ───)",
                r'<span style="display:inline-block;color:#f59e0b;font-weight:700;letter-spacing:0.04em;">\1</span>',
                safe_think,
            )
            self.thinking_code.content = (
                f'<pre style="white-space:pre-wrap;word-break:break-word;margin:0;'
                f"font-family:'JetBrains Mono',monospace;font-size:0.78rem;line-height:1.55;"
                f'color:var(--text-secondary);">{safe_think}{think_cursor}</pre>'
            )
            if is_thinking_now:
                try:
                    self.thinking_scroll.scroll_to(percent=1.0)
                except Exception:
                    pass
        else:
            self.thinking_expansion.set_visibility(False)

        # Live Output & Tool-Call stream
        if state.live_stream_text:
            raw_text = state.live_stream_text
            if len(raw_text) > 40_000:
                raw_text = "... [earlier output hidden in live view — click Copy Output for all of it]\n\n" + raw_text[-40_000:]
            safe_text = html.escape(raw_text)
            cursor = '<span class="stream-cursor"></span>' if is_running else ""
            self.stream_html.content = (
                f'<pre style="white-space:pre-wrap;word-break:break-word;margin:0;'
                f"font-family:'JetBrains Mono',monospace;font-size:0.83rem;line-height:1.6;"
                f'color:var(--text-primary);">{safe_text}{cursor}</pre>'
            )
            try:
                self.stream_scroll.scroll_to(percent=1.0)
            except Exception:
                pass
        else:
            if is_running:
                if phase == "loading_model":
                    msg = "Loading model into VRAM..."
                elif phase == "thinking":
                    msg = "Model is thinking above (output & tool calls will stream here next)..."
                elif phase == "calling_tool":
                    msg = f"Executing tool: {state.telemetry.active_tool or 'tool'}..."
                else:
                    msg = "Waiting for first token..."
                self.stream_html.content = (
                    f'<div style="color:var(--text-muted);font-size:0.85rem;padding:12px 0;">'
                    f'{html.escape(msg)} <span class="stream-cursor"></span></div>'
                )
            else:
                self.stream_html.content = (
                    '<div style="color:var(--text-muted);font-size:0.85rem;padding:24px 0;text-align:center;">'
                    "Live thinking, token output, and tool calls will stream here as your Director, Engineer, QA, and Design Review agents work."
                    "</div>"
                )

    def update_full(self, state: RunState) -> None:
        self.update_stream_only(state)
        self.feed_count.text = f"{len(state.feed)} event(s)"

        # The feed is newest-first and append-only: add what is new, so open entries stay open
        shown = state.feed[:30]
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
        color = ROLE_META[entry.role]["color"]
        verdict_html = ""
        if entry.verdict:
            v_col = {"PASS": "#10b981", "APPROVED": "#10b981", "FALLBACK": "#f97316"}.get(entry.verdict, "#f43f5e")
            verdict_html = (
                f'<span style="font-size:0.68rem;font-weight:700;padding:2px 8px;border-radius:999px;'
                f'background:{v_col}22;color:{v_col};">{html.escape(entry.verdict)}</span>'
            )
        minutes, seconds = divmod(int(entry.elapsed_sec), 60)
        duration = f" · {minutes}m {seconds:02d}s" if entry.elapsed_sec else ""

        with ui.expansion().classes("w-full studio-card-elevated").props("dense") as item:
            with item.add_slot("header"):
                ui.html(
                    f"""
                    <div style="display:flex;align-items:center;justify-content:space-between;width:100%;gap:10px;padding:2px 4px;">
                      <div style="display:flex;align-items:center;gap:8px;min-width:0;">
                        <span style="width:8px;height:8px;border-radius:999px;background:{color};flex-shrink:0;"></span>
                        <span style="font-weight:600;font-size:0.8rem;color:var(--text-primary);">{html.escape(entry.title)}</span>
                        {verdict_html}
                      </div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:var(--text-muted);white-space:nowrap;">
                        {html.escape(entry.model)} · {entry.tokens:,} tok · {entry.tokens_per_sec:.1f} tok/s{duration}
                      </div>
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
                ui.label(entry.summary).classes("text-xs text-studio-secondary whitespace-pre-wrap")
                if entry.thinking:
                    with ui.expansion("Thinking Trace", icon="psychology").classes("w-full text-xs").props("dense"):
                        ui.html(
                            '<pre style="white-space:pre-wrap;font-size:0.75rem;color:var(--text-muted);margin:0;">'
                            f"{html.escape(entry.thinking)}</pre>",
                            sanitize=False,
                        )
                ui.markdown(entry.content).classes("studio-markdown w-full")

        item.on_value_change(fill)
        return item
