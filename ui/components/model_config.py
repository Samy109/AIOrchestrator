"""Model, Context Limit (num_ctx), and Orchestrator settings modal."""
from __future__ import annotations

from typing import Callable

from nicegui import ui

from orchestrator.models import (
    AgentRole,
    CONTEXT_PRESETS,
    OllamaModelInfo,
    OrchestratorConfig,
    ROLE_META,
    THINK_OPTIONS,
)
from orchestrator.ollama_client import OllamaClient
from orchestrator.storage import save_config


class ModelConfigDialog:
    """Configure Ollama URL, per-role models, context limits, temperatures, and loop limits."""

    def __init__(
        self,
        config: OrchestratorConfig,
        ollama: OllamaClient,
        on_saved: Callable[[], None],
    ) -> None:
        self.config = config
        self.ollama = ollama
        self.on_saved = on_saved
        self.models: list[OllamaModelInfo] = []

        self.dialog = ui.dialog()
        self.url_input = None
        self.max_qa_input = None
        self.max_cycles_input = None
        self.max_tool_failures_input = None
        self.fallback_model_select = None
        self.unload_switch = None
        self.write_disk_switch = None
        self.shell_cmd_switch = None
        self.status_label = None
        self.roles_container = None

        self._role_model_selects: dict[AgentRole, ui.select] = {}
        self._role_ctx_inputs: dict[AgentRole, ui.number] = {}
        self._role_temp_inputs: dict[AgentRole, ui.number] = {}
        self._role_keepalive_inputs: dict[AgentRole, ui.input] = {}
        self._role_think_selects: dict[AgentRole, ui.select] = {}
        self._role_prompt_inputs: dict[AgentRole, ui.textarea] = {}
        self._role_max_ctx_labels: dict[AgentRole, ui.label] = {}
        self.volume_slider = None

        self._build()

    def _build(self) -> None:
        with self.dialog, ui.card().classes("w-[860px] max-w-[96vw] max-h-[90vh] studio-card p-5"):
            with ui.row().classes("w-full items-center justify-between mb-3"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("tune", size="22px").classes("text-violet-400")
                    ui.label("Team Models, Context Limits & Run Settings").classes("text-lg font-semibold")
                ui.button(icon="close", on_click=self.dialog.close).props("flat round dense")

            # Ollama Connection + Global Controls
            with ui.row().classes("w-full items-center gap-3 mb-3 flex-wrap"):
                self.url_input = (
                    ui.input(label="Ollama Host URL", value=self.config.ollama_url)
                    .classes("flex-1 min-w-[240px] font-mono text-xs")
                    .props("outlined dense")
                )
                ui.button(
                    "Refresh Models",
                    icon="refresh",
                    on_click=self.refresh_models,
                ).props("outline dense")
                self.status_label = ui.label("").classes("text-xs text-studio-muted")

            # Global Context Limit Shortcut
            with ui.row().classes("w-full items-center justify-between studio-card-elevated px-3 py-2 mb-3 flex-wrap gap-2"):
                ui.label("Quick Apply Context Limit (num_ctx) to All Roles:").classes("text-xs font-medium")
                with ui.row().classes("items-center gap-1.5 flex-wrap"):
                    for label, val in CONTEXT_PRESETS:
                        ui.button(
                            label,
                            on_click=lambda v=val: self._apply_ctx_all(v),
                        ).props("outline dense size=sm").classes("font-mono text-xs")

            # Per-Role Cards
            with ui.scroll_area().classes("w-full h-[380px] pr-2 mb-3"):
                self.roles_container = ui.column().classes("w-full gap-3")

            # Loop, Tool-Calling Fallback & Disk Settings
            with ui.column().classes("w-full studio-card-elevated px-4 py-3 mb-4 gap-3"):
                with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                    fb_init_opts = {"": "Auto-pick another installed model"}
                    if self.config.fallback_model:
                        fb_init_opts[self.config.fallback_model] = self.config.fallback_model
                    self.fallback_model_select = (
                        ui.select(
                            options=fb_init_opts,
                            value=self.config.fallback_model or "",
                            label="Tool-Calling Fallback Model (after 3 failures)",
                        )
                        .classes("flex-1 min-w-[260px]")
                        .props("outlined dense")
                    )
                    self.max_tool_failures_input = (
                        ui.number(
                            label="Tool Fails Before Switch",
                            value=self.config.max_tool_failures,
                            min=1,
                            max=10,
                            step=1,
                        )
                        .classes("w-44 font-mono")
                        .props("outlined dense")
                    )

                with ui.row().classes("w-full items-center justify-between flex-wrap gap-4"):
                    with ui.row().classes("items-center gap-4 flex-wrap"):
                        self.max_qa_input = (
                            ui.number(
                                label="Max Engineer↔QA Loops",
                                value=self.config.max_qa_loops,
                                min=1,
                                max=15,
                                step=1,
                            )
                            .classes("w-40")
                            .props("outlined dense")
                        )
                        self.max_cycles_input = (
                            ui.number(
                                label="Max Review→Director Cycles",
                                value=self.config.max_macro_cycles,
                                min=1,
                                max=10,
                                step=1,
                            )
                            .classes("w-48")
                            .props("outlined dense")
                        )
                    self.write_disk_switch = ui.switch(
                        "Write generated files directly to project folder",
                        value=self.config.write_files_to_disk,
                    )
                    self.unload_switch = ui.switch(
                        "Unload previous model from VRAM on switch",
                        value=self.config.unload_on_model_switch,
                    )
                    self.shell_cmd_switch = ui.switch(
                        "Allow build/test commands (run_command)",
                        value=self.config.allow_shell_commands,
                    )
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("volume_up", size="18px").classes("text-studio-muted")
                        ui.label("Chime Vol").classes("text-xs text-studio-muted")
                        self.volume_slider = ui.slider(
                            min=0.05, max=0.6, step=0.05, value=self.config.audio_volume
                        ).classes("w-24")

            with ui.row().classes("w-full items-center justify-end gap-2"):
                ui.button("Cancel", on_click=self.dialog.close).props("flat")
                ui.button("Save Team Config", icon="save", on_click=self._save).props("color=primary")

    async def open(self) -> None:
        self.dialog.open()
        await self.refresh_models()

    async def refresh_models(self) -> None:
        url = (self.url_input.value or "http://localhost:11434").strip()
        self.status_label.text = "Connecting to Ollama..."
        # Probe with a separate client: the shared one may be serving an active run, and Save applies the URL
        probe = OllamaClient(url)
        try:
            self.models = await probe.list_models(include_context=True)
            if self.models:
                self.status_label.text = f"Connected · {len(self.models)} local model(s) found"
                # Skip while previewing another host: Save applies that one
                if probe.base_url == self.ollama.base_url:
                    if self.config.reconcile_models(self.models):
                        save_config(self.config)
                        self.on_saved()
            else:
                self.status_label.text = "Connected · No models pulled yet (run `ollama pull ...`)"
        except Exception as exc:
            self.models = []
            self.status_label.text = f"Offline: {exc}"
        finally:
            await probe.aclose()

        self._render_roles()

    def _model_options(self) -> dict[str, str]:
        opts: dict[str, str] = {}
        for m in self.models:
            label = f"{m.name}  ({m.badge})" if m.badge else m.name
            opts[m.name] = label if m.supports_tools else f"{label}  ⚠ no tool calling"
        # Offline there is no installed list, so keep the configured models selectable
        if not self.models:
            for rc in self.config.roles.values():
                if rc.model and rc.model not in opts:
                    opts[rc.model] = rc.model
        return opts

    def _model_info_by_name(self, name: str) -> OllamaModelInfo | None:
        return next((m for m in self.models if m.name == name), None)

    def _apply_ctx_all(self, value: int) -> None:
        for role, inp in self._role_ctx_inputs.items():
            inp.value = value
        ui.notify(f"Set all roles to {value:,} context tokens", type="info")

    def _on_role_model_change(self, role: AgentRole, model_name: str) -> None:
        lbl = self._role_max_ctx_labels.get(role)
        info = self._model_info_by_name(model_name)
        if lbl:
            if info and info.context_length:
                lbl.text = f"Model native max: {info.context_length:,} tokens"
            else:
                lbl.text = ""

    def _render_roles(self) -> None:
        self.roles_container.clear()
        self._role_model_selects.clear()
        self._role_ctx_inputs.clear()
        self._role_temp_inputs.clear()
        self._role_keepalive_inputs.clear()
        self._role_think_selects.clear()
        self._role_prompt_inputs.clear()
        self._role_max_ctx_labels.clear()

        opts = self._model_options()

        if self.fallback_model_select is not None:
            fb_opts = {"": "Auto-pick another installed model", **opts}
            fallback = self.config.fallback_model or ""
            if not self.models:
                fb_opts.setdefault(fallback, fallback)
            self.fallback_model_select.options = fb_opts
            self.fallback_model_select.value = fallback if fallback in fb_opts else ""
            self.fallback_model_select.update()

        with self.roles_container:
            for role in (AgentRole.DIRECTOR, AgentRole.ENGINEER, AgentRole.QA, AgentRole.REVIEW):
                meta = ROLE_META[role]
                rc = self.config.roles[role]
                info = self._model_info_by_name(rc.model)

                with ui.card().classes("w-full studio-card-elevated p-3.5").style(
                    f"border-left: 4px solid {meta['color']};"
                ):
                    with ui.row().classes("w-full items-center justify-between mb-2"):
                        with ui.row().classes("items-center gap-2"):
                            ui.icon(meta["icon"], size="20px").style(f"color: {meta['color']}")
                            ui.label(meta["label"]).classes("font-semibold text-sm")
                            ui.label(meta["description"]).classes("text-xs text-studio-muted")
                        max_txt = f"Model native max: {info.context_length:,} tokens" if (info and info.context_length) else ""
                        self._role_max_ctx_labels[role] = ui.label(max_txt).classes(
                            "text-xs font-mono text-studio-muted"
                        )

                    with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                        sel = (
                            ui.select(
                                options=opts,
                                value=rc.model if rc.model in opts else (next(iter(opts), None)),
                                label="Ollama Model",
                                on_change=lambda e, r=role: self._on_role_model_change(r, e.value or ""),
                            )
                            .classes("flex-1 min-w-[260px]")
                            .props("outlined dense")
                        )
                        self._role_model_selects[role] = sel

                        ctx_inp = (
                            ui.number(
                                label="Context Limit (num_ctx)",
                                value=rc.num_ctx,
                                min=1024,
                                max=262144,
                                step=1024,
                            )
                            .classes("w-44 font-mono")
                            .props("outlined dense")
                        )
                        self._role_ctx_inputs[role] = ctx_inp

                        temp_inp = (
                            ui.number(
                                label="Temp",
                                value=rc.temperature,
                                min=0.0,
                                max=1.5,
                                step=0.05,
                                format="%.2f",
                            )
                            .classes("w-24 font-mono")
                            .props("outlined dense")
                        )
                        self._role_temp_inputs[role] = temp_inp

                        ka_inp = (
                            ui.input(label="Keep Alive", value=rc.keep_alive)
                            .classes("w-24 font-mono")
                            .props("outlined dense")
                        )
                        self._role_keepalive_inputs[role] = ka_inp

                        self._role_think_selects[role] = (
                            ui.select(
                                options=THINK_OPTIONS,
                                value=rc.think if rc.think in THINK_OPTIONS else "",
                                label="Thinking",
                            )
                            .classes("w-36")
                            .props("outlined dense")
                            .tooltip("Reasoning is often most of a slow run. Lower it for faster turns.")
                        )

                    # Per-role context preset pills
                    with ui.row().classes("w-full items-center gap-1 mt-2"):
                        ui.label("Ctx presets:").classes("text-[11px] text-studio-muted mr-1")
                        for p_label, p_val in CONTEXT_PRESETS:
                            ui.button(
                                p_label,
                                on_click=lambda _, inp=ctx_inp, v=p_val: setattr(inp, "value", v),
                            ).props("flat dense size=xs").classes("font-mono text-[11px]")

                    with ui.expansion("Custom System Prompt Override (Optional)", icon="edit_note").classes(
                        "w-full text-xs mt-1"
                    ).props("dense"):
                        prompt_inp = (
                            ui.textarea(
                                placeholder="Leave blank to use the built-in role system prompt...",
                                value=rc.system_prompt_override,
                            )
                            .classes("w-full text-xs font-mono")
                            .props("outlined autogrow rows=2")
                        )
                        self._role_prompt_inputs[role] = prompt_inp

    def _save(self) -> None:
        self.ollama.set_base_url(self.url_input.value or "")
        self.config.ollama_url = self.ollama.base_url
        self.config.max_qa_loops = max(1, int(self.max_qa_input.value or 5))
        self.config.max_macro_cycles = max(1, int(self.max_cycles_input.value or 3))
        if self.max_tool_failures_input is not None:
            self.config.max_tool_failures = max(1, int(self.max_tool_failures_input.value or 3))
        if self.fallback_model_select is not None:
            self.config.fallback_model = str(self.fallback_model_select.value or "")
        self.config.write_files_to_disk = bool(self.write_disk_switch.value)
        if self.unload_switch is not None:
            self.config.unload_on_model_switch = bool(self.unload_switch.value)
        if self.shell_cmd_switch is not None:
            self.config.allow_shell_commands = bool(self.shell_cmd_switch.value)
        if self.volume_slider is not None and self.volume_slider.value is not None:
            self.config.audio_volume = float(self.volume_slider.value)

        for role in (AgentRole.DIRECTOR, AgentRole.ENGINEER, AgentRole.QA, AgentRole.REVIEW):
            rc = self.config.roles[role]
            if role in self._role_model_selects:
                rc.model = str(self._role_model_selects[role].value or "")
            if role in self._role_ctx_inputs:
                val = self._role_ctx_inputs[role].value
                rc.num_ctx = max(1024, int(val) if val is not None else 16384)
            if role in self._role_temp_inputs:
                tval = self._role_temp_inputs[role].value
                rc.temperature = float(tval) if tval is not None else 0.3
            if role in self._role_keepalive_inputs:
                rc.keep_alive = str(self._role_keepalive_inputs[role].value or "10m")
            if role in self._role_think_selects:
                rc.think = str(self._role_think_selects[role].value or "")
            if role in self._role_prompt_inputs:
                rc.system_prompt_override = str(self._role_prompt_inputs[role].value or "")

        save_config(self.config)
        self.on_saved()
        self.dialog.close()
        ui.notify("Team configuration saved!", type="positive")
        if shared := self.config.context_reload_models():
            ui.notify(
                f"{', '.join(shared)} has different context limits per role. Ollama reloads the model at every "
                "handoff; matching limits are much faster.",
                type="warning",
                multi_line=True,
                timeout=10_000,
            )
