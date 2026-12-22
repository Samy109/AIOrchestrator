"""Director's Design Plan & live Task Tracker sidebar."""
from __future__ import annotations

from nicegui import ui

from orchestrator.models import DesignTask, RunState, TaskStatus


STATUS_STYLES: dict[TaskStatus, tuple[str, str, str]] = {
    TaskStatus.PENDING: ("radio_button_unchecked", "#64748b", "Pending"),
    TaskStatus.ENGINEERING: ("engineering", "#06b6d4", "Engineering"),
    TaskStatus.QA_REVIEW: ("fact_check", "#f59e0b", "In QA"),
    TaskStatus.REVISING: ("autorenew", "#f97316", "Revising"),
    TaskStatus.PASSED: ("check_circle", "#10b981", "Passed"),
    TaskStatus.UNVERIFIED: ("gpp_maybe", "#f97316", "Unverified"),
    TaskStatus.NEEDS_REVISION: ("warning", "#f43f5e", "Needs Replan"),
}


class PlanSidebar:
    """Left panel displaying the Director's Design Plan and highlighting the active task."""

    def __init__(self) -> None:
        self._signature: object = None
        self.inspect_dialog = ui.dialog()
        self.inspect_body = None
        with self.inspect_dialog, ui.card().classes("w-[820px] max-w-[95vw] max-h-[88vh] studio-card p-5"):
            with ui.row().classes("w-full items-center justify-between mb-2"):
                self.inspect_title = ui.label("Task Details").classes("text-lg font-semibold")
                ui.button(icon="close", on_click=self.inspect_dialog.close).props("flat round dense")
            with ui.scroll_area().classes("w-full h-[68vh] pr-2"):
                self.inspect_body = ui.column().classes("w-full gap-3")

        with ui.column().classes("w-full h-full gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("architecture", size="18px").classes("text-violet-400")
                    ui.label("Director's Design Plan").classes("text-sm font-semibold")
                self.progress_label = ui.label("0 / 0").classes("text-xs font-mono text-studio-muted")

            self.plan_header = ui.column().classes("w-full gap-1")
            with ui.scroll_area().classes("w-full flex-1 pr-1").style("min-height: 360px; max-height: 64vh;"):
                self.tasks_container = ui.column().classes("w-full gap-2")

    def _open_task_inspector(self, task: DesignTask) -> None:
        self.inspect_title.text = f"{task.id}: {task.title}"
        self.inspect_body.clear()
        with self.inspect_body:
            ui.label(task.description).classes("text-sm text-studio-secondary whitespace-pre-wrap")

            if task.acceptance_criteria:
                ui.label("Acceptance Criteria").classes("text-xs font-semibold uppercase tracking-wider text-studio-muted mt-2")
                for c in task.acceptance_criteria:
                    ui.label(f"• {c}").classes("text-xs text-studio-secondary")

            if task.qa_history:
                ui.label("QA Review History").classes("text-xs font-semibold uppercase tracking-wider text-studio-muted mt-2")
                for v in task.qa_history:
                    color = "#10b981" if v.passed else "#f43f5e"
                    badge = "PASS" if v.passed else "FAIL"
                    with ui.card().classes("w-full studio-card-elevated p-3").style(f"border-left:3px solid {color};"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(f"Iteration {v.iteration} · {badge}").classes("text-xs font-bold").style(f"color:{color};")
                            ui.label(f"Score: {v.score}/100").classes("text-xs font-mono text-studio-muted")
                        ui.label(v.summary).classes("text-xs mt-1")
                        for issue in v.issues:
                            ui.label(f"- {issue}").classes("text-xs text-rose-400")
                        if v.fix_instructions:
                            ui.label(f"Fix: {v.fix_instructions}").classes("text-xs text-amber-400 mt-1")

            if task.current_output:
                ui.label("Latest Engineer Output").classes("text-xs font-semibold uppercase tracking-wider text-studio-muted mt-2")
                ui.markdown(task.current_output).classes("studio-markdown w-full")

        self.inspect_dialog.open()

    def update(self, state: RunState) -> None:
        plan = state.plan
        signature = plan and (
            id(plan), plan.title, plan.summary, plan.architecture, state.active_task_id,
            tuple(
                (id(t), t.status, t.qa_iteration, len(t.qa_history), len(t.current_files), t.title)
                for t in plan.tasks
            ),
        )
        if signature == self._signature and self.progress_label.text != "0 / 0":
            return
        self._signature = signature
        self.plan_header.clear()
        self.tasks_container.clear()

        if not plan:
            self.progress_label.text = "—"
            with self.tasks_container:
                with ui.column().classes("w-full items-center justify-center py-10 text-center gap-2"):
                    ui.icon("pending_actions", size="32px").classes("text-studio-muted opacity-40")
                    ui.label("Waiting for Director").classes("text-sm font-medium text-studio-muted")
                    ui.label(
                        "Enter a prompt below and click Launch. The Director will break it into tasks here."
                    ).classes("text-xs text-studio-muted max-w-[240px]")
            return

        passed_count = sum(1 for t in plan.tasks if t.status == TaskStatus.PASSED)
        self.progress_label.text = f"{passed_count} / {len(plan.tasks)} passed"

        with self.plan_header:
            ui.label(plan.title or "Design Plan").classes("text-sm font-bold leading-snug")
            if plan.summary:
                ui.label(plan.summary).classes("text-xs text-studio-secondary leading-relaxed")
            if plan.architecture:
                with ui.expansion("Architecture & Standards", icon="hub").classes(
                    "w-full text-xs studio-card-elevated mt-1"
                ).props("dense"):
                    ui.label(plan.architecture).classes("text-xs text-studio-secondary whitespace-pre-wrap p-2")

        with self.tasks_container:
            for task in plan.tasks:
                icon_name, color, label = STATUS_STYLES.get(
                    task.status, ("circle", "#64748b", task.status.value)
                )
                is_active = state.active_task_id == task.id
                border_style = (
                    f"border: 1.5px solid {color}; background: {color}14;"
                    if is_active
                    else "border: 1px solid var(--border-subtle);"
                )

                with ui.card().classes(
                    "w-full studio-card-elevated p-3 cursor-pointer hover:opacity-95 transition-all"
                ).style(border_style).on("click", lambda _, t=task: self._open_task_inspector(t)):
                    with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                        with ui.row().classes("items-center gap-2 min-w-0"):
                            ui.icon(icon_name, size="17px").style(f"color:{color};")
                            ui.label(f"{task.id} · {task.title}").classes(
                                "text-xs font-semibold truncate"
                            )
                        ui.label(label).classes("text-[10px] font-semibold px-2 py-0.5 rounded-full").style(
                            f"background:{color}22; color:{color}; white-space:nowrap;"
                        )

                    # Metadata row: QA loop & score & files count
                    meta_parts: list[str] = []
                    if task.qa_iteration > 0:
                        meta_parts.append(f"Loop #{task.qa_iteration}")
                    if task.qa_history:
                        last_qa = task.qa_history[-1]
                        meta_parts.append(f"QA {last_qa.score}/100")
                    if task.current_files:
                        meta_parts.append(f"{len(task.current_files)} file(s)")
                    elif task.target_files:
                        meta_parts.append(f"Target: {len(task.target_files)} file(s)")

                    if meta_parts:
                        ui.label(" · ".join(meta_parts)).classes(
                            "text-[11px] font-mono text-studio-muted mt-1"
                        )
