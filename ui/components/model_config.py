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
from orchestrator.reference import ReferenceLibrary
from orchestrator.storage import save_config

from .lookup_settings import LookupSettings


AUTO_FALLBACK = "Pick another installed model automatically"


class ModelConfigDialog:
    """Configure Ollama URL, per-role models, context limits, temperatures, and loop limits."""

    def __init__(
        self,
        config: OrchestratorConfig,
        ollama: OllamaClient,
        on_saved: Callable[[], None],
        library: ReferenceLibrary,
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

        self.library = library
        self._build()

    def _build(self) -> None:
        config = self.config
        with self.dialog, ui.card().classes(
            "w-[920px] max-w-[96vw] h-[88vh] studio-card p-0 gap-0 no-wrap overflow-hidden"
        ):
            with ui.row().classes("w-full items-center justify-between px-6 py-4 border-b studio-border"):
                ui.label("Models and settings").classes("text-lg font-semibold")
                ui.button(icon="close", on_click=self.dialog.close).props('flat round dense aria-label="Close"')

            with ui.column().classes("w-full flex-1 min-h-0 overflow-y-auto px-6 py-5 gap-6 no-wrap"):
                with ui.column().classes("w-full gap-2"):
                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                        self.url_input = (
                            ui.input(label="Ollama address", value=config.ollama_url)
                            .classes("flex-1 font-mono")
                            .props("outlined dense")
                        )
                        ui.button("Refresh models", icon="refresh", on_click=self.refresh_models).props("outline")
                    self.status_label = ui.label("").classes("text-xs text-studio-muted")

                with ui.column().classes("w-full gap-3"):
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        ui.label("Team").classes("text-base font-semibold")
                        with ui.row().classes("items-center gap-1"):
                            ui.label("Context for everyone").classes("text-xs text-studio-muted mr-1")
                            for label, val in CONTEXT_PRESETS:
                                ui.button(label, on_click=lambda v=val: self._apply_ctx_all(v)).props(
                                    "flat dense size=sm"
                                ).classes("px-1.5")
                    self.roles_container = ui.column().classes("w-full gap-3")

                self.lookups = LookupSettings(config, self.library)

                with ui.column().classes("w-full gap-3"):
                    ui.label("Run").classes("text-base font-semibold")
                    with ui.element("div").classes("w-full grid grid-cols-1 sm:grid-cols-2 gap-3"):
                        fallback_options = {"": AUTO_FALLBACK}
                        if config.fallback_model:
                            fallback_options[config.fallback_model] = config.fallback_model
                        self.fallback_model_select = ui.select(
                            options=fallback_options, value=config.fallback_model or "", label="Fallback model"
                        ).props("outlined dense")
                        self.max_tool_failures_input = ui.number(
                            label="Failed tool calls before fallback",
                            value=config.max_tool_failures, min=1, max=10, step=1,
                        ).props("outlined dense")
                        self.max_qa_input = ui.number(
                            label="Attempts per task (Engineer and QA)",
                            value=config.max_qa_loops, min=1, max=15, step=1,
                        ).props("outlined dense")
                        self.max_cycles_input = ui.number(
                            label="Design cycles (Review and replan)",
                            value=config.max_macro_cycles, min=1, max=10, step=1,
                        ).props("outlined dense")
                    with ui.column().classes("w-full gap-0"):
                        self.write_disk_switch = ui.switch(
                            "Write files to the project folder", value=config.write_files_to_disk
                        )
                        self.shell_cmd_switch = ui.switch(
                            "Let agents run build and test commands", value=config.allow_shell_commands
                        )
                        self.unload_switch = ui.switch(
                            "Free GPU memory when switching models", value=config.unload_on_model_switch
                        )
                    with ui.row().classes("items-center gap-3"):
                        ui.label("Sound volume").classes("text-sm")
                        self.volume_slider = (
                            ui.slider(min=0.05, max=0.6, step=0.05, value=config.audio_volume)
                            .classes("w-40")
                            .props('aria-label="Sound volume"')
                        )

            with ui.row().classes("w-full items-center justify-end gap-2 px-6 py-3.5 border-t studio-border"):
                ui.button("Cancel", on_click=self.dialog.close).props("flat")
                ui.button("Save", on_click=self._save).props("color=primary unelevated").classes("px-5")

    async def open(self) -> None:
        self.lookups.refresh()
        self.dialog.open()
        await self.refresh_models()

    async def refresh_models(self) -> None:
        url = (self.url_input.value or "http://localhost:11434").strip()
        self.status_label.text = "Connecting..."
        # Probe with a separate client: the shared one may be serving an active run, and Save applies the URL
        probe = OllamaClient(url)
        try:
            self.models = await probe.list_models(include_context=True)
            if self.models:
                self.status_label.text = f"Connected, {len(self.models)} models installed"
                # Skip while previewing another host: Save applies that one
                if probe.base_url == self.ollama.base_url:
                    if self.config.reconcile_models(self.models):
                        save_config(self.config)
                        self.on_saved()
            else:
                self.status_label.text = "Connected, but no models are installed. Run: ollama pull <model>"
        except Exception as exc:
            self.models = []
            self.status_label.text = f"Can't reach Ollama: {exc}"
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
        ui.notify(f"Context set to {value:,} for every role. Save to keep it.", type="info")

    def _on_role_model_change(self, role: AgentRole, model_name: str) -> None:
        if label := self._role_max_ctx_labels.get(role):
            label.text = self._native_max(self._model_info_by_name(model_name))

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
            fb_opts = {"": AUTO_FALLBACK, **opts}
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

                with ui.card().classes("w-full studio-card-elevated p-4 gap-3"):
                    with ui.row().classes("w-full items-start justify-between gap-3 no-wrap"):
                        with ui.row().classes("items-start gap-3 no-wrap"):
                            ui.icon(meta["icon"], size="20px").style(f"color: {meta['color']}")
                            with ui.column().classes("gap-0"):
                                ui.label(meta["label"]).classes("font-semibold text-sm")
                                ui.label(meta["description"]).classes("text-xs text-studio-muted")
                        self._role_max_ctx_labels[role] = ui.label(self._native_max(info)).classes(
                            "text-xs text-studio-muted whitespace-nowrap"
                        )

                    self._role_model_selects[role] = (
                        ui.select(
                            options=opts,
                            value=rc.model if rc.model in opts else next(iter(opts), None),
                            label="Model",
                            on_change=lambda e, r=role: self._on_role_model_change(r, e.value or ""),
                        )
                        .classes("w-full")
                        .props("outlined dense")
                    )
                    with ui.element("div").classes("w-full grid grid-cols-2 sm:grid-cols-4 gap-3"):
                        ctx_inp = ui.number(
                            label="Context (tokens)", value=rc.num_ctx, min=1024, max=1_048_576, step=1024
                        ).props("outlined dense")
                        self._role_ctx_inputs[role] = ctx_inp
                        self._role_think_selects[role] = (
                            ui.select(
                                options=THINK_OPTIONS,
                                value=rc.think if rc.think in THINK_OPTIONS else "",
                                label="Thinking",
                            )
                            .props("outlined dense")
                            .tooltip("Thinking is often most of a slow run. Lower it for faster turns.")
                        )
                        self._role_temp_inputs[role] = ui.number(
                            label="Temperature", value=rc.temperature, min=0.0, max=1.5, step=0.05, format="%.2f"
                        ).props("outlined dense")
                        self._role_keepalive_inputs[role] = ui.input(
                            label="Keep loaded for", value=rc.keep_alive
                        ).props("outlined dense")

                    with ui.row().classes("w-full items-center gap-1 -mt-1"):
                        for p_label, p_val in CONTEXT_PRESETS:
                            ui.button(
                                p_label, on_click=lambda _, inp=ctx_inp, v=p_val: setattr(inp, "value", v)
                            ).props("flat dense size=sm").classes("px-1.5")

                    with ui.expansion("Custom system prompt").classes("w-full text-sm").props("dense"):
                        self._role_prompt_inputs[role] = (
                            ui.textarea(
                                placeholder="Leave empty to use the built-in prompt for this role",
                                value=rc.system_prompt_override,
                            )
                            .classes("w-full font-mono")
                            .props("outlined autogrow rows=2")
                        )

    @staticmethod
    def _native_max(info: OllamaModelInfo | None) -> str:
        return f"Model supports up to {info.context_length:,}" if info and info.context_length else ""

    async def _save(self) -> None:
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

        new_key = bool((self.lookups.key_input.value or "").strip())
        problem = self.lookups.save()
        save_config(self.config)
        self.on_saved()
        self.dialog.close()
        if problem:
            ui.notify(problem, type="negative")
        ui.notify("Settings saved", type="positive")
        if shared := self.config.context_reload_models():
            ui.notify(
                f"{', '.join(shared)} has different context limits per role. Ollama reloads the model at every "
                "handoff; matching limits are much faster.",
                type="warning",
                multi_line=True,
                timeout=10_000,
            )
        if new_key and not problem and self.config.online_lookups:
            if refused := await self.lookups.check_key():
                ui.notify(f"Web search does not work yet. {refused}", type="negative", multi_line=True, timeout=10_000)
            else:
                ui.notify("Web search is working", type="positive")
