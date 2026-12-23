"""Director's Design Plan & live Task Tracker sidebar."""
from __future__ import annotations

from nicegui import ui

from orchestrator.models import DesignTask, RunState, TaskStatus

from ..theme import BAD, GOOD, MUTED, SCORE_COLORS, WARN, pill, tint

STATUS_STYLES: dict[TaskStatus, tuple[str, str, str]] = {
    TaskStatus.PENDING: ("radio_button_unchecked", MUTED, "Pending"),
    TaskStatus.ENGINEERING: ("engineering", "var(--role-engineer)", "Engineering"),
    TaskStatus.QA_REVIEW: ("fact_check", "var(--role-qa)", "In QA"),
    TaskStatus.REVISING: ("autorenew", WARN, "Revising"),
    TaskStatus.PASSED: ("check_circle", GOOD, "Passed"),
    TaskStatus.UNVERIFIED: ("gpp_maybe", WARN, "Unverified"),
    TaskStatus.NEEDS_REVISION: ("warning", BAD, "Needs replan"),
}


def _files(count: int) -> str:
    return f"{count} file{'' if count == 1 else 's'}"


class PlanSidebar:
    """Left panel displaying the Director's Design Plan and highlighting the active task."""

    def __init__(self) -> None:
        self._signature: object = None
        self._rendered = False
        self.inspect_dialog = ui.dialog()
        self.inspect_body = None
        with self.inspect_dialog, ui.card().classes("w-[820px] max-w-[95vw] max-h-[88vh] studio-card p-5"):
            with ui.row().classes("w-full items-center justify-between mb-2"):
                self.inspect_title = ui.label("Task Details").classes("text-lg font-semibold")
                ui.button(icon="close", on_click=self.inspect_dialog.close).props("flat round dense")
            with ui.element("div").classes("studio-scroll w-full h-[68vh] pr-2"):
                self.inspect_body = ui.column().classes("w-full gap-3")

        with ui.column().classes("w-full h-full gap-3"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Design plan").classes("text-sm font-semibold")
                self.progress_label = ui.label("").classes("text-xs font-mono text-studio-muted")

            self.plan_header = ui.column().classes("w-full gap-1")
            with ui.element("div").classes("studio-scroll w-full").style("height: clamp(360px, 62vh, 900px);"):
                self.tasks_container = ui.column().classes("w-full gap-2")

    def _open_task_inspector(self, task: DesignTask) -> None:
        self.inspect_title.text = f"{task.id}: {task.title}"
        self.inspect_body.clear()
        with self.inspect_body:
            ui.label(task.description).classes("text-sm text-studio-secondary whitespace-pre-wrap")

            if task.acceptance_criteria:
                ui.label("Acceptance criteria").classes("studio-heading mt-2")
                for c in task.acceptance_criteria:
                    ui.label(f"• {c}").classes("text-sm text-studio-secondary")

            if task.qa_history:
                ui.label("QA history").classes("studio-heading mt-2")
                for v in task.qa_history:
                    with ui.card().classes("w-full studio-card-elevated p-3 gap-1.5"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2"):
                                ui.html(pill("Pass" if v.passed else "Fail", SCORE_COLORS[v.passed]), sanitize=False)
                                ui.label(f"Iteration {v.iteration}").classes("text-sm font-semibold")
                            ui.label(f"{v.score}/100").classes("text-xs font-mono text-studio-muted")
                        ui.label(v.summary).classes("text-sm")
                        for issue in v.issues:
                            ui.label(f"• {issue}").classes("text-sm text-studio-bad")
                        if v.fix_instructions:
                            ui.label(f"Fix: {v.fix_instructions}").classes("text-sm text-studio-warn")

            if task.current_output:
                ui.label("Latest Engineer output").classes("studio-heading mt-2")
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
        if self._rendered and signature == self._signature:
            return
        self._signature, self._rendered = signature, True
        self.plan_header.clear()
        self.tasks_container.clear()

        if not plan:
            self.progress_label.text = ""
            with self.tasks_container:
                with ui.column().classes("w-full items-center justify-center py-10 text-center gap-2"):
                    ui.icon("pending_actions", size="32px").classes("text-studio-muted opacity-40")
                    ui.label("No plan yet").classes("text-sm font-medium text-studio-muted")
                    ui.label(
                        "Describe your project above and launch the team. The Director's tasks appear here."
                    ).classes("text-xs text-studio-muted max-w-[240px]")
            return

        passed_count = sum(1 for t in plan.tasks if t.status == TaskStatus.PASSED)
        self.progress_label.text = f"{passed_count} of {len(plan.tasks)} passed"

        with self.plan_header:
            ui.label(plan.title or "Design Plan").classes("text-sm font-bold leading-snug")
            if plan.summary or plan.architecture:
                with ui.expansion("Summary and architecture").classes(
                    "w-full text-sm studio-card-elevated overflow-hidden mt-1"
                ).props("dense"):
                    with ui.column().classes("w-full max-h-[40vh] overflow-y-auto p-3 gap-3"):
                        for text in filter(None, (plan.summary, plan.architecture)):
                            ui.label(text).classes("text-xs text-studio-secondary leading-relaxed whitespace-pre-wrap")

        with self.tasks_container:
            for task in plan.tasks:
                icon_name, color, label = STATUS_STYLES[task.status]
                active_style = (
                    f"border-color: {color}; background: {tint(color, 10)};" if state.active_task_id == task.id else ""
                )

                with ui.card().classes("w-full studio-card-elevated studio-clickable p-2.5 gap-0.5").style(
                    active_style
                ).on("click", lambda _, t=task: self._open_task_inspector(t)):
                    with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                        with ui.row().classes("items-center gap-2 min-w-0 no-wrap"):
                            ui.icon(icon_name, size="17px").style(f"color:{color};")
                            ui.label(f"{task.id} · {task.title}").classes(
                                "text-xs font-semibold truncate"
                            ).tooltip(task.title)
                        if task.status not in (TaskStatus.PENDING, TaskStatus.PASSED):
                            ui.html(pill(label, color), sanitize=False)

                    # Metadata row: QA loop & score & files count
                    meta_parts: list[str] = []
                    if task.qa_iteration > 1:
                        meta_parts.append(f"Revised {task.qa_iteration - 1}x")
                    if task.qa_history:
                        last_qa = task.qa_history[-1]
                        meta_parts.append(f"QA {last_qa.score}/100")
                    if task.current_files:
                        meta_parts.append(_files(len(task.current_files)))
                    elif task.target_files:
                        meta_parts.append(f"{_files(len(task.target_files))} planned")

                    if meta_parts:
                        ui.label(" · ".join(meta_parts)).classes(
                            "text-xs text-studio-muted pl-[25px]"
                        )
