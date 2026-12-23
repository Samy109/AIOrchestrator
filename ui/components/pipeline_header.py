"""Animated 4-agent pipeline visualizer with clickable model & context cards."""
from __future__ import annotations

from typing import Callable

from nicegui import ui

from orchestrator.models import AgentRole, OrchestratorConfig, ROLE_META, RunState, RunStatus

from ..theme import ACCENT, BAD, GOOD, MUTED, WARN, pill

ROLES = (AgentRole.DIRECTOR, AgentRole.ENGINEER, AgentRole.QA, AgentRole.REVIEW)

STATUS_COLORS = {
    RunStatus.IDLE: MUTED,
    RunStatus.RUNNING: ACCENT,
    RunStatus.PAUSED: WARN,
    RunStatus.COMPLETED: GOOD,
    RunStatus.STOPPED: MUTED,
    RunStatus.ERROR: BAD,
}


def _fmt_ctx(num_ctx: int) -> str:
    return f"{num_ctx // 1024}K ctx" if num_ctx >= 1024 else f"{num_ctx} ctx"


class PipelineHeader:
    """Renders the 4-node workflow bar: Director -> Engineer <-> QA -> Design Review.
    Clicking any agent card opens the Model & Context configuration dialog."""

    def __init__(self, on_configure_role: Callable[[], None]) -> None:
        self.on_configure_role = on_configure_role
        self._signature: object = None
        with ui.card().classes("w-full studio-card p-3.5 gap-2.5"):
            self._status = ui.html("", sanitize=False).classes("w-full")
            self._nodes_row = ui.row().classes("w-full items-center gap-2 flex-nowrap overflow-x-auto p-1 -m-1")

    def update(self, state: RunState, config: OrchestratorConfig) -> None:
        running = state.status == RunStatus.RUNNING
        active = state.active_role if running else None
        pills = [(state.status.value.capitalize(), STATUS_COLORS[state.status], True)]
        if state.macro_cycle:
            pills.append((f"Cycle {state.macro_cycle} of {config.max_macro_cycles}", "", False))
        if state.plan and state.active_task_id:
            position = max(0, state.active_task_index) + 1
            pills.append((f"Task {position} of {len(state.plan.tasks)} ({state.active_task_id})", ACCENT, False))
            task = next((t for t in state.plan.tasks if t.id == state.active_task_id), None)
            if task and task.qa_iteration > 1:
                pills.append((f"Revision {task.qa_iteration - 1} of {config.max_qa_loops - 1}", WARN, False))
        elif state.status == RunStatus.COMPLETED:
            pills.append(
                ("All tasks verified and approved", GOOD, False)
                if state.approved
                else ("Finished with open review findings", WARN, False)
            )
        if running and state.macro_cycle > 1:
            pills.append(("Replanned after review", "", False))

        signature = (tuple(pills), active, tuple((config.roles[r].model, config.roles[r].num_ctx) for r in ROLES))
        if signature == self._signature:
            return
        self._signature = signature

        self._status.content = (
            f'<div style="display:flex;gap:8px;flex-wrap:wrap;">{"".join(pill(*p) for p in pills)}</div>'
        )
        self._nodes_row.clear()
        with self._nodes_row:
            for role in ROLES:
                self._build_node(role, config, active == role)
                if role != AgentRole.REVIEW:
                    loop = role == AgentRole.ENGINEER
                    looping = loop and active in (AgentRole.ENGINEER, AgentRole.QA)
                    ui.icon("sync_alt" if loop else "arrow_forward", size="18px").classes(
                        "text-studio-accent" if looping else "text-studio-muted"
                    )

    def _build_node(self, role: AgentRole, config: OrchestratorConfig, is_active: bool) -> None:
        meta, rc = ROLE_META[role], config.roles[role]
        with (
            ui.column()
            .classes("agent-node studio-clickable flex-1 min-w-[190px] px-3.5 py-2.5 gap-1")
            .classes("agent-node-active" if is_active else "")
            .style(f"--c: {meta['color']};")
            .on("click", self.on_configure_role)
            .tooltip(f"Change the {meta['label']} model and context limit")
        ):
            with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
                with ui.row().classes("items-center gap-2 min-w-0 no-wrap"):
                    ui.html('<span class="studio-dot" style="display:block"></span>', sanitize=False)
                    ui.label(meta["label"]).classes("font-semibold text-sm truncate")
                ui.label(_fmt_ctx(rc.num_ctx)).classes("text-xs font-mono text-studio-muted whitespace-nowrap")
            ui.label(rc.model or "No model selected").classes(
                "text-xs font-mono truncate w-full " + ("text-studio-secondary" if rc.model else "text-studio-warn")
            )
