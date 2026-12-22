"""Animated 4-agent pipeline visualizer with clickable model & context cards."""
from __future__ import annotations

import html
from typing import Callable, Optional

from nicegui import ui

from orchestrator.models import AgentRole, OrchestratorConfig, ROLE_META, RunState, RunStatus


def _fmt_ctx(num_ctx: int) -> str:
    if num_ctx >= 1024:
        return f"{num_ctx // 1024}K ctx"
    return f"{num_ctx} ctx"


class PipelineHeader:
    """Renders the 4-node workflow bar: Director -> Engineer <-> QA -> Design Review.
    Clicking any agent card opens the Model & Context configuration dialog."""

    def __init__(self, on_configure_role: Optional[Callable[[], None]] = None) -> None:
        self.on_configure_role = on_configure_role
        self._signature: object = None
        self._card = ui.card().classes("w-full studio-card p-3.5 gap-2.5")
        with self._card:
            self._top_row = ui.row().classes("w-full items-center justify-between flex-wrap gap-2")
            self._nodes_row = ui.row().classes("w-full items-center gap-2 flex-nowrap overflow-x-auto py-0.5")

    def update(self, state: RunState, config: OrchestratorConfig) -> None:
        active = state.active_role
        roles_order = [AgentRole.DIRECTOR, AgentRole.ENGINEER, AgentRole.QA, AgentRole.REVIEW]

        cycle_text = f"Cycle {state.macro_cycle}/{config.max_macro_cycles}" if state.macro_cycle else "Ready"
        task_text = ""
        qa_text = ""
        if state.plan and state.active_task_id:
            total_tasks = len(state.plan.tasks)
            idx = max(0, state.active_task_index) + 1
            active_task = next((t for t in state.plan.tasks if t.id == state.active_task_id), None)
            task_text = f"Task {idx}/{total_tasks} ({state.active_task_id})"
            if active_task and active_task.qa_iteration > 0:
                qa_text = f"Eng ↔ QA Loop {active_task.qa_iteration}/{config.max_qa_loops}"
        elif state.status == RunStatus.COMPLETED:
            task_text = "All Tasks Verified & Approved" if state.approved else "Finished With Open Review Findings"

        status_color = {
            RunStatus.IDLE: "#64748b",
            RunStatus.RUNNING: "#06b6d4",
            RunStatus.PAUSED: "#f59e0b",
            RunStatus.COMPLETED: "#10b981",
            RunStatus.STOPPED: "#64748b",
            RunStatus.ERROR: "#f43f5e",
        }.get(state.status, "#64748b")

        signature = (
            state.status, active, cycle_text, task_text, qa_text,
            tuple((config.roles[r].model, config.roles[r].num_ctx) for r in roles_order),
        )
        if signature == self._signature:
            return
        self._signature = signature

        # Rebuild top status strip
        self._top_row.clear()
        with self._top_row:
            pills: list[str] = [
                f'<span style="display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;'
                f'font-size:0.74rem;font-weight:600;background:{status_color}22;color:{status_color};">'
                f'<span style="width:6px;height:6px;border-radius:999px;background:{status_color};"></span>'
                f'{state.status.value.upper()}</span>',
                f'<span style="padding:3px 10px;border-radius:999px;font-size:0.74rem;font-weight:500;'
                f'background:var(--bg-elevated);color:var(--text-secondary);">{html.escape(cycle_text)}</span>',
            ]
            if task_text:
                pills.append(
                    f'<span style="padding:3px 10px;border-radius:999px;font-size:0.74rem;font-weight:500;'
                    f'background:rgba(6,182,212,0.14);color:#06b6d4;">{html.escape(task_text)}</span>'
                )
            if qa_text:
                pills.append(
                    f'<span style="padding:3px 10px;border-radius:999px;font-size:0.74rem;font-weight:500;'
                    f'background:rgba(245,158,11,0.14);color:#f59e0b;">{html.escape(qa_text)}</span>'
                )
            if state.macro_cycle > 1:
                pills.append(
                    '<span style="padding:3px 10px;border-radius:999px;font-size:0.74rem;font-weight:500;'
                    'background:rgba(244,63,94,0.14);color:#f43f5e;">↺ Review → Director Replan</span>'
                )
            ui.html(
                f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">{"".join(pills)}</div>',
                sanitize=False,
            )
            ui.label("Click any agent card below to change its Ollama model & context limit").classes(
                "text-xs text-studio-muted"
            )

        # Rebuild clickable 4-agent cards
        self._nodes_row.clear()
        with self._nodes_row:
            for idx, role in enumerate(roles_order):
                meta = ROLE_META[role]
                rc = config.roles[role]
                is_active = active == role and state.status == RunStatus.RUNNING
                model_label = rc.model or "Not assigned"
                ctx_label = _fmt_ctx(rc.num_ctx)
                color = meta["color"]

                active_style = (
                    f"border: 1.5px solid {color}; background: {meta['bg_soft']}; --pulse-color: {meta['border']};"
                    if is_active
                    else "border: 1.5px solid var(--border-subtle); background: var(--bg-surface);"
                )
                cls = (
                    "flex-1 min-w-[185px] rounded-xl px-3.5 py-2.5 cursor-pointer transition-all "
                    "hover:border-violet-400/70 "
                    + ("agent-node-active" if is_active else "")
                )

                card = ui.column().classes(cls).style(active_style)
                if self.on_configure_role:
                    card.on("click", self.on_configure_role)
                card.tooltip(f"Click to configure {meta['label']} model & context limit")

                with card:
                    with ui.row().classes("w-full items-center justify-between gap-1.5 no-wrap"):
                        with ui.row().classes("items-center gap-1.5 min-w-0"):
                            ui.html(
                                f'<span style="width:8px;height:8px;border-radius:999px;background:{color};'
                                f'opacity:{"1" if is_active else "0.55"};display:inline-block;flex-shrink:0;"></span>',
                                sanitize=False,
                            )
                            ui.label(meta["label"]).classes("font-semibold text-xs truncate")
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            ui.label(ctx_label).classes(
                                "text-[11px] font-mono px-1.5 py-0.5 rounded studio-card-elevated text-studio-muted"
                            )
                            ui.icon("edit", size="13px").classes("text-studio-muted opacity-65")

                    ui.label(model_label).classes("text-xs font-mono truncate w-full mt-0.5").style(
                        f"color: {color if is_active else 'var(--text-secondary)'};"
                    )

                if idx < len(roles_order) - 1:
                    if role == AgentRole.ENGINEER:
                        arrow = "⇄"
                        arrow_active = active in (AgentRole.ENGINEER, AgentRole.QA) and state.status == RunStatus.RUNNING
                    else:
                        arrow = "→"
                        arrow_active = False
                    arrow_col = "#06b6d4" if arrow_active else "var(--text-muted)"
                    ui.label(arrow).classes("text-lg font-bold px-0.5 select-none").style(
                        f"color: {arrow_col}; opacity: {'1' if arrow_active else '0.55'};"
                    )
