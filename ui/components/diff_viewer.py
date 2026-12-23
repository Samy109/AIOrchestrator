"""Engineer-vs-QA Revision Diff Viewer."""
from __future__ import annotations

import html

from nicegui import ui

from orchestrator.models import DesignTask, RunState
from orchestrator.workspace import compute_unified_diff

from ..theme import SCORE_COLORS, WARN, pill, tint


def _render_diff_html(diff_text: str) -> str:
    if not diff_text.strip():
        return '<div style="padding:12px;color:var(--text-muted);font-size:0.8rem;">No textual differences between these two iterations.</div>'
    rows: list[str] = []
    for line in diff_text.splitlines():
        esc = html.escape(line)
        if line.startswith("+++") or line.startswith("---"):
            rows.append(f'<div class="diff-line diff-hunk">{esc}</div>')
        elif line.startswith("@@"):
            rows.append(f'<div class="diff-line diff-hunk">{esc}</div>')
        elif line.startswith("+"):
            rows.append(f'<div class="diff-line diff-add">{esc}</div>')
        elif line.startswith("-"):
            rows.append(f'<div class="diff-line diff-del">{esc}</div>')
        else:
            rows.append(f'<div class="diff-line">{esc}</div>')
    return f'<div class="diff-container">{"".join(rows)}</div>'


class DiffViewerPanel:
    """Shows color-coded unified diffs across Engineer <-> QA iterations."""

    def __init__(self) -> None:
        self._state: RunState = RunState()
        self.selected_task_id: str | None = None
        self._signature: object = None
        self._updating = False

        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("Engineer and QA revisions").classes("text-sm font-semibold")
                self.task_select = (
                    ui.select(options={}, label="Revised task", on_change=self._render_selected)
                    .classes("w-72")
                    .props("outlined dense")
                )

            with ui.element("div").classes("studio-scroll w-full").style("height: clamp(420px, 60vh, 900px);"):
                self.diff_body = ui.column().classes("w-full gap-4 pr-2")

    def update(self, state: RunState) -> None:
        self._state = state
        revised_tasks: list[DesignTask] = []
        if state.plan:
            revised_tasks = [t for t in state.plan.tasks if len(t.revisions) >= 2]

        opts = {t.id: f"{t.id}: {t.title} ({len(t.revisions)} iters)" for t in revised_tasks}
        signature = (state.run_id, tuple((t.id, len(t.revisions), len(t.qa_history)) for t in revised_tasks))
        if signature == self._signature:
            return
        self._signature = signature
        wanted = self.selected_task_id if self.selected_task_id in opts else next(iter(opts), None)
        self._updating = True  # Setting options and value fires on_change; render once below instead
        self.task_select.set_options(opts, value=wanted)
        self._updating = False
        self._render_selected()

    def _render_selected(self, _=None) -> None:
        if self._updating:
            return
        self.diff_body.clear()
        tid = self.task_select.value
        self.selected_task_id = tid

        if not tid or not self._state.plan:
            with self.diff_body:
                with ui.column().classes("w-full items-center justify-center py-14 text-center gap-2"):
                    ui.icon("difference", size="34px").classes("text-studio-muted opacity-40")
                    ui.label("No revisions yet").classes("text-sm font-medium text-studio-muted")
                    ui.label(
                        "When QA fails a task and the Engineer revises it, the changes between iterations appear here."
                    ).classes("text-xs text-studio-muted max-w-[360px]")
            return

        task = next((t for t in self._state.plan.tasks if t.id == tid), None)
        if not task or len(task.revisions) < 2:
            return

        with self.diff_body:
            for idx in range(len(task.revisions) - 1):
                prev_rev = task.revisions[idx]
                next_rev = task.revisions[idx + 1]
                qa_trigger = prev_rev.qa_verdict

                with ui.card().classes("w-full studio-card-elevated p-4 gap-2"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(
                            f"Cycle {prev_rev.cycle} Iter {prev_rev.iteration}  →  "
                            f"Cycle {next_rev.cycle} Iter {next_rev.iteration}"
                        ).classes("text-xs font-semibold font-mono text-studio-secondary")
                        if next_rev.qa_verdict:
                            v = next_rev.qa_verdict
                            result = f"{'Passed' if v.passed else 'Failed'} {v.score}/100"
                            ui.html(pill(result, SCORE_COLORS[v.passed]), sanitize=False)

                    if qa_trigger and not qa_trigger.passed:
                        with ui.column().classes("w-full p-2.5 rounded-lg mb-1").style(
                            f"background: {tint(WARN, 12)};"
                        ):
                            ui.label(f"QA feedback that triggered this revision ({qa_trigger.score}/100)").classes(
                                "text-xs font-semibold text-studio-warn"
                            )
                            ui.label(qa_trigger.summary).classes("text-xs")
                            if qa_trigger.fix_instructions:
                                ui.label(f"Fix: {qa_trigger.fix_instructions}").classes("text-xs text-studio-secondary")

                    diff_text = compute_unified_diff(
                        prev_rev.output_markdown,
                        next_rev.output_markdown,
                        from_label=f"Iter {prev_rev.iteration}",
                        to_label=f"Iter {next_rev.iteration}",
                    )
                    ui.html(_render_diff_html(diff_text), sanitize=False).classes("w-full")
