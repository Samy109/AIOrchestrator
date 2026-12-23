"""Append-only live text pane that sends the browser only what is new."""
from __future__ import annotations

import html
import re

from nicegui import ui

_TURN_MARK = re.compile(r"(─── Turn \d+ ───)")

# Finds panes itself, so it survives reconnects and tab switches without per-pane setup
STREAM_JS = """
<script>
(() => {
  if (window._studioStream) return;
  window._studioStream = true;
  const paneOf = (node) => node && node.closest ? node.closest('.studio-follow') : null;

  // Only the reader's own upward scroll stops the pane from following; reaching the end resumes it
  let dragging = false;
  const stopFollowing = (node) => {
    const pane = paneOf(node);
    if (pane && pane.scrollTop > 0) pane._reading = true;
  };
  document.addEventListener('wheel', (e) => { if (e.deltaY < 0) stopFollowing(e.target); }, {capture: true, passive: true});
  document.addEventListener('keydown', (e) => {
    if (['PageUp', 'ArrowUp', 'Home'].includes(e.key)) stopFollowing(document.activeElement);
  }, true);
  document.addEventListener('pointerdown', (e) => { dragging = !!paneOf(e.target); }, true);
  document.addEventListener('pointerup', () => { dragging = false; }, true);
  document.addEventListener('scroll', (e) => {
    const pane = e.target;
    if (!pane.classList || !pane.classList.contains('studio-follow')) return;
    const gap = pane.scrollHeight - pane.scrollTop - pane.clientHeight;
    const up = pane.scrollTop < (pane._top || 0);
    pane._top = pane.scrollTop;
    if (up && dragging && gap > 40) pane._reading = true;
    else if (!up && gap < 160) pane._reading = false;
  }, true);

  document.addEventListener('DOMContentLoaded', () => {
    new MutationObserver(() => {
      document.querySelectorAll('.studio-follow').forEach((pane) => {
        if (!pane._reading) pane.scrollTop = pane.scrollHeight;
      });
    }).observe(document.body, {childList: true, subtree: true, characterData: true});
  });

  document.addEventListener('keydown', (e) => {
    const pane = paneOf(document.activeElement);
    if (!pane || !(e.ctrlKey || e.metaKey) || (e.key || '').toLowerCase() !== 'a') return;
    e.preventDefault();
    window.getSelection().selectAllChildren(pane);
  }, true);
})();
</script>
"""


class StreamView:
    """Shows growing text as fixed blocks. Only the last block changes, so the cost of an update
    does not grow with the length of the stream."""

    BLOCK = 3_000

    def __init__(self, max_chars: int, height: str, quiet: bool = False) -> None:
        self._max_blocks = max(2, max_chars // self.BLOCK)
        self._text = ""
        self._tail_start = 0
        self._blocks: list[ui.html] = []
        self._placeholder = ""
        self.pane = (
            ui.element("div")
            .classes("w-full studio-follow console-selectable" + (" is-quiet" if quiet else ""))
            .style(f"height: {height};")
            .props('tabindex="0"')
        )

    def update(self, text: str, live: bool, placeholder: str = "") -> None:
        self.pane.classes(add="stream-live" if live else "", remove="" if live else "stream-live")
        if not text:
            self._show_placeholder(placeholder)
            return
        if self._placeholder or not self._blocks or not text.startswith(self._text):
            self._reset()
            # Skip straight to the part that stays visible
            self._tail_start = max(0, len(text) - self._max_blocks * self.BLOCK)
        elif len(text) == len(self._text):
            return
        self._text = text

        while len(text) - self._tail_start > self.BLOCK:
            # Break at a line end so blocks join up invisibly
            cut = text.find("\n", self._tail_start + self.BLOCK)
            if cut < 0:
                break
            self._write_tail(text[self._tail_start : cut])
            self._tail_start = cut + 1
            self._add_block()
        self._write_tail(text[self._tail_start :])

        while len(self._blocks) > self._max_blocks:
            self._blocks.pop(0).delete()

    def _write_tail(self, chunk: str) -> None:
        if not self._blocks:
            self._add_block()
        safe = _TURN_MARK.sub(r'<span class="turn-mark">\1</span>', html.escape(chunk))
        # The parser drops a newline right after <pre>, and an empty line would collapse
        self._blocks[-1].content = f"<pre>\n{safe or '&#8203;'}</pre>"

    def _add_block(self) -> None:
        with self.pane:
            self._blocks.append(ui.html("", sanitize=False).classes("w-full"))

    def _show_placeholder(self, message: str) -> None:
        if self._placeholder == message and message:
            return
        self._reset()
        self._placeholder = message
        if message:
            with self.pane:
                self._blocks.append(
                    ui.html(f"<pre>{html.escape(message)}</pre>", sanitize=False).classes("w-full opacity-70")
                )

    def _reset(self) -> None:
        self.pane.clear()
        self._blocks.clear()
        self._text = self._placeholder = ""
        self._tail_start = 0
