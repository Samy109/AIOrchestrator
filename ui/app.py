"""Main NiceGUI Studio Application for the AI Orchestrator."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

from nicegui import app, run, ui

from orchestrator.engine import OrchestratorEngine
from orchestrator.models import RunStatus
from orchestrator.ollama_client import OllamaClient
from orchestrator.storage import list_runs, load_config, load_run, save_config
from orchestrator.workspace import WorkspaceManager

from .audio import AUDIO_JS_INIT, trigger_chime
from .components.design_preview import DesignPreviewPanel
from .components.diff_viewer import DiffViewerPanel
from .components.files_explorer import FilesExplorerPanel
from .components.folder_picker import FolderPickerDialog
from .components.live_stream import LiveStreamPanel
from .components.model_config import ModelConfigDialog
from .components.pipeline_header import STATUS_COLORS, PipelineHeader
from .components.plan_sidebar import PlanSidebar
from .components.telemetry_bar import TelemetryBar
from .theme import BAD, CANVAS, GOOD, LINK_GUARD_JS, STUDIO_CSS, THEME_WATCH_JS, pill
from .window import WINDOW_TITLE, style_title_bar, system_prefers_dark

# ── Server-wide persistent orchestrator instances ────────────────────────────
_config = load_config()
_ollama = OllamaClient(_config.ollama_url)
_workspace = WorkspaceManager(
    _config.last_project_folder if (_config.last_project_folder and Path(_config.last_project_folder).exists()) else ""
)
_engine = OrchestratorEngine(_config, _ollama, _workspace)


@app.on_shutdown
async def _shutdown() -> None:
    """Checkpoint an active run as stopped, so it can be resumed after closing the window."""
    _engine.stop()
    await _engine.wait_stopped()
    await _ollama.aclose()


def _short_folder_label(path_str: str) -> str:
    if not path_str:
        return "Choose project folder"
    return Path(path_str).name or path_str


def _local_time(utc_iso: str) -> str:
    try:
        moment = datetime.fromisoformat(utc_iso).astimezone()
    except ValueError:
        return utc_iso
    return f"{moment:%b} {moment.day}, {moment:%I:%M %p}".replace(", 0", ", ")


# Quasar's dark mode value for each theme; None follows the system
_DARK_VALUES = {"system": None, "light": False, "dark": True}
_THEME_BUTTONS = (
    ("system", "desktop_windows", "Match Windows"),
    ("light", "light_mode", "Light"),
    ("dark", "dark_mode", "Dark"),
)

_BRAND_MARK = """
<svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true" style="display:block">
  <path d="M6 6.5h14v13H6z" stroke="var(--text-muted)" stroke-width="1.5"/>
  <circle cx="6" cy="6.5" r="4" fill="var(--role-director)"/><circle cx="20" cy="6.5" r="4" fill="var(--role-engineer)"/>
  <circle cx="20" cy="19.5" r="4" fill="var(--role-qa)"/><circle cx="6" cy="19.5" r="4" fill="var(--role-review)"/>
</svg>
"""


@ui.page("/")
async def studio_page() -> None:
    ui.add_head_html(STUDIO_CSS)
    ui.add_head_html(AUDIO_JS_INIT)
    ui.add_head_html(THEME_WATCH_JS)
    ui.add_head_html(LINK_GUARD_JS)

    dark = ui.dark_mode(value=_DARK_VALUES[_config.theme])
    ui.on("studio_theme", lambda e: style_title_bar(bool(e.args)))

    # Per-client dirty flags (flushed smoothly by timer so high tok/s never lags the browser)
    flags = {
        "stream": False,
        "full": False,
        "files": False,
        "design": False,
        "diffs": False,
    }
    pending_chimes: list[str] = []

    def on_engine_event(event_type: str, payload: dict) -> None:
        if event_type == "token":
            flags["stream"] = True
        elif event_type == "state":
            flags["full"] = True
        elif event_type == "files_updated":
            flags["files"] = True
        elif event_type == "chime":
            sound = payload.get("sound")
            if sound:
                pending_chimes.append(str(sound))

    _engine.subscribe(on_engine_event)
    # on_delete, not on_disconnect: a brief websocket drop (e.g. PC sleep) must not freeze the page forever
    ui.context.client.on_delete(lambda: _engine.unsubscribe(on_engine_event))

    # ── Dialogs ──────────────────────────────────────────────────────────────
    def on_folder_selected(folder_path: str) -> None:
        folder_btn.text = _short_folder_label(folder_path)
        folder_tooltip.text = folder_path or "Select or create a project folder"
        files_panel.refresh()

    folder_dialog = FolderPickerDialog(
        _config, _workspace, on_selected=on_folder_selected, is_locked=lambda: _engine.is_running
    )

    def on_config_saved() -> None:
        pipeline_header.update(_engine.state, _config)

    model_dialog = ModelConfigDialog(_config, _ollama, on_saved=on_config_saved, library=_engine.library)

    # Run History dialog
    history_dialog = ui.dialog()
    with history_dialog, ui.card().classes("w-[640px] max-w-[94vw] studio-card p-5"):
        with ui.row().classes("w-full items-center justify-between mb-3"):
            ui.label("Recent runs").classes("text-lg font-semibold")
            ui.button(icon="close", on_click=history_dialog.close).props('flat round dense aria-label="Close"')
        history_list = ui.column().classes("w-full gap-2 max-h-[60vh] overflow-y-auto no-wrap")

    async def open_history() -> None:
        runs = await run.io_bound(list_runs, 25)
        history_list.clear()
        with history_list:
            if not runs:
                ui.label("No saved runs yet.").classes("text-xs text-studio-muted p-4 text-center w-full")
            for r in runs:
                async def _load(_=None, rid=r["run_id"], title=r["title"]) -> None:
                    if _engine.is_running:
                        ui.notify("Stop the active run first.", type="warning")
                        return
                    loaded = await run.io_bound(load_run, rid)
                    if loaded:
                        _engine.load_saved_run(loaded)
                        prompt_input.value = loaded.prompt
                        if loaded.project_folder:
                            on_folder_selected(loaded.project_folder)
                        history_dialog.close()
                        refresh_all()
                        ui.notify(f"Loaded run: {title}", type="info")
                    else:
                        ui.notify("That run file could not be read.", type="negative")

                with ui.card().classes("w-full studio-card-elevated studio-clickable p-3 gap-1 shrink-0").on(
                    "click", _load
                ):
                    with ui.row().classes("w-full items-center justify-between no-wrap gap-3"):
                        ui.label(r["title"]).classes("text-sm font-semibold truncate min-w-0")
                        status = RunStatus(r["status"])
                        ui.html(pill(status.value.capitalize(), STATUS_COLORS[status]), sanitize=False)
                    folder = Path(r["project_folder"]).name if r["project_folder"] else "No folder"
                    ui.label(f"{_local_time(r['created_at'])} · {folder}").classes("text-xs text-studio-muted")
        history_dialog.open()

    # ── Top Navigation Bar ───────────────────────────────────────────────────
    with ui.header().classes("studio-header px-5 py-2.5 shadow-none"):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.row().classes("items-center gap-3"):
                ui.html(_BRAND_MARK, sanitize=False)
                ui.label("AI Orchestrator").classes("text-base font-semibold tracking-tight")
                ollama_badge = ui.html(pill("Checking Ollama"), sanitize=False)

            with ui.row().classes("items-center gap-2 flex-wrap"):
                folder_btn = ui.button(
                    _short_folder_label(str(_workspace.root) if _workspace.root else ""),
                    icon="folder_open",
                    on_click=folder_dialog.open,
                ).props("flat dense").classes("px-2.5")
                with folder_btn:
                    folder_tooltip = ui.tooltip(
                        str(_workspace.root) if _workspace.root else "Select or create a project folder"
                    )
                ui.button("History", icon="history", on_click=open_history).props("flat dense").classes("px-2.5")
                ui.button("Settings", icon="tune", on_click=model_dialog.open).props("flat dense").classes("px-2.5")

                def toggle_audio() -> None:
                    _config.audio_enabled = not _config.audio_enabled
                    save_config(_config)
                    audio_btn.props(f"icon={'volume_up' if _config.audio_enabled else 'volume_off'}")
                    if _config.audio_enabled:
                        trigger_chime("task_passed", True, _config.audio_volume)
                    ui.notify("Sounds on" if _config.audio_enabled else "Sounds off", type="info")

                audio_btn = (
                    ui.button(icon="volume_up" if _config.audio_enabled else "volume_off", on_click=toggle_audio)
                    .props('flat round dense aria-label="Sounds"')
                    .tooltip("Turn sounds on or off")
                )

                theme_btns: dict[str, ui.button] = {}

                def show_theme() -> None:
                    dark.value = _DARK_VALUES[_config.theme]
                    for name, btn in theme_btns.items():
                        selected = name == _config.theme
                        btn.classes(add="is-active" if selected else "", remove="" if selected else "is-active")
                        btn.props(f"aria-pressed={str(selected).lower()}")

                def set_theme(name: str) -> None:
                    _config.theme = name
                    save_config(_config)
                    show_theme()

                with ui.row().classes("studio-segment items-center no-wrap"):
                    for name, icon, label in _THEME_BUTTONS:
                        theme_btns[name] = (
                            ui.button(icon=icon, on_click=lambda _, n=name: set_theme(n))
                            .props(f'flat dense size=sm aria-label="{label} theme"')
                            .tooltip(label)
                        )
                show_theme()

    # ── Main Studio Body ─────────────────────────────────────────────────────
    with ui.column().classes("w-full max-w-[1640px] mx-auto px-5 py-4 gap-3"):
        # 1. Animated 4-Agent Pipeline Header (click any card to configure model & context)
        pipeline_header = PipelineHeader(on_configure_role=model_dialog.open)

        # 2. Live Telemetry HUD
        telemetry_bar = TelemetryBar()

        # 3. Prompt Composer & Run Control Bar
        with ui.card().classes("w-full studio-card p-4 gap-3"):
            with ui.row().classes("w-full items-start gap-4 no-wrap"):
                prompt_input = (
                    ui.textarea(
                        placeholder="Describe what you want built. Your team plans it, writes it, tests it, and reviews it.",
                        value=_engine.state.prompt,
                    )
                    .classes("studio-prompt flex-1 min-w-0 text-sm")
                    .props("outlined autogrow rows=3")
                )
                # Stands in for the prompt box during a run, so the live work stays on screen
                prompt_summary = ui.label("").classes(
                    "studio-prompt-summary flex-1 min-w-0 text-sm text-studio-secondary leading-relaxed"
                )

                with ui.column().classes("gap-2 w-[190px] shrink-0"):
                    async def start_run() -> None:
                        try:
                            await _engine.start(
                                prompt_input.value or "",
                                project_folder=str(_workspace.root) if _workspace.root else "",
                            )
                            refresh_all()
                        except ValueError as ve:
                            ui.notify(str(ve), type="warning")
                            if "model" in str(ve).lower():
                                await model_dialog.open()
                        except Exception as exc:
                            ui.notify(f"Could not start run: {exc}", type="negative")

                    launch_btn = ui.button(
                        "Launch team",
                        icon="play_arrow",
                        on_click=start_run,
                    ).props("color=primary unelevated").classes("w-full font-semibold")

                    async def resume_saved_run() -> None:
                        try:
                            await _engine.resume_from_saved_state()
                            refresh_all()
                            ui.notify("Picked up where the run left off", type="positive")
                        except Exception as exc:
                            ui.notify(f"Could not resume run: {exc}", type="negative")

                    resume_run_btn = ui.button(
                        "Resume run",
                        icon="replay",
                        on_click=resume_saved_run,
                    ).props("outline").classes("w-full")
                    resume_run_btn.set_visibility(False)

                    with ui.row().classes("w-full gap-2 no-wrap") as run_buttons:
                        def toggle_pause() -> None:
                            if _engine.state.status == RunStatus.RUNNING:
                                _engine.pause()
                            elif _engine.state.status == RunStatus.PAUSED:
                                _engine.resume()
                            refresh_controls()

                        pause_btn = ui.button(
                            "Pause", icon="pause", on_click=toggle_pause
                        ).props("outline").classes("flex-1")

                        stop_btn = ui.button(
                            "Stop", icon="stop", on_click=_engine.stop
                        ).props("outline color=negative").classes("flex-1")

            # Live mid-run intervention row (visible while running/paused)
            with ui.row().classes("w-full items-center gap-2 flex-wrap") as live_controls_row:
                guidance_input = (
                    ui.input(placeholder="Send the team a note for its next step")
                    .classes("flex-1 min-w-[240px]")
                    .props("outlined dense")
                )

                def send_guidance() -> None:
                    txt = (guidance_input.value or "").strip()
                    if not txt:
                        return
                    _engine.inject_guidance(txt)
                    guidance_input.value = ""
                    ui.notify("The next agent step will see your note", type="info")

                guidance_input.on("keydown.enter", send_guidance)
                ui.button("Send", icon="send", on_click=send_guidance).props("outline")
                ui.button(
                    "Approve task now",
                    icon="fast_forward",
                    on_click=lambda: (
                        _engine.force_approve_current_task(),
                        ui.notify("The task will be approved at its next checkpoint", type="info"),
                    ),
                ).props("flat")

            # Error banner if run errored
            error_banner = ui.label("").classes(
                "w-full text-sm text-studio-bad studio-card-elevated px-3 py-2 whitespace-pre-wrap"
            )
            error_banner.set_visibility(False)

        # 4. Main Split Workspace: Director's Plan (Left) + 4-Tab Live Studio (Right)
        with ui.row().classes("w-full gap-3 items-start flex-col lg:flex-row no-wrap"):
            # Left: Director's Design Plan & Active Task Tracker
            with ui.card().classes("w-full lg:w-[350px] lg:min-w-[320px] studio-card p-4"):
                plan_sidebar = PlanSidebar()

            # Right: 4-Tab Live Workspace
            with ui.card().classes("w-full flex-1 min-w-0 studio-card p-4"):
                with ui.tabs().classes("w-full mb-3").props("dense no-caps inline-label align=left active-color=primary") as tabs:
                    tab_stream = ui.tab("Live", icon="bolt")
                    tab_design = ui.tab("Design", icon="article")
                    tab_files = ui.tab("Files", icon="folder_copy")
                    tab_diffs = ui.tab("Revisions", icon="difference")

                with ui.tab_panels(tabs, value=tab_stream, animated=False).classes("w-full bg-transparent"):
                    with ui.tab_panel(tab_stream).classes("p-0"):
                        live_stream_panel = LiveStreamPanel()
                    with ui.tab_panel(tab_design).classes("p-0"):
                        design_preview_panel = DesignPreviewPanel()
                    with ui.tab_panel(tab_files).classes("p-0"):
                        files_panel = FilesExplorerPanel(_workspace)
                    with ui.tab_panel(tab_diffs).classes("p-0"):
                        diff_panel = DiffViewerPanel()

    # ── State Synchronization Helpers ────────────────────────────────────────
    def refresh_controls() -> None:
        st = _engine.state.status
        running_or_paused = st in (RunStatus.RUNNING, RunStatus.PAUSED)
        launch_btn.set_visibility(not running_or_paused)
        run_buttons.set_visibility(running_or_paused)
        prompt_input.set_visibility(not running_or_paused)
        prompt_summary.set_visibility(running_or_paused)
        prompt_summary.text = _engine.state.prompt
        pause_btn.text = "Resume" if st == RunStatus.PAUSED else "Pause"
        pause_btn.props(f"icon={'play_arrow' if st == RunStatus.PAUSED else 'pause'}")
        live_controls_row.set_visibility(running_or_paused)

        can_res = _engine.can_resume_run
        resume_run_btn.set_visibility(can_res)
        if can_res:
            resume_run_btn.text = _engine.resume_target_label()

        if st == RunStatus.ERROR and _engine.state.error_message:
            error_banner.text = _engine.state.error_message
            error_banner.set_visibility(True)
        else:
            error_banner.set_visibility(False)

    def refresh_all() -> None:
        pipeline_header.update(_engine.state, _config)
        telemetry_bar.update(_engine.state.telemetry)
        plan_sidebar.update(_engine.state)
        live_stream_panel.update_full(_engine.state)
        flags["design"] = flags["diffs"] = True
        refresh_controls()
        flush_hidden_tabs()

    def flush_hidden_tabs() -> None:
        """Expensive panels render only while their tab is open."""
        if flags["design"] and tabs.value == "Design":
            flags["design"] = False
            design_preview_panel.update(_engine.state)
        if flags["diffs"] and tabs.value == "Revisions":
            flags["diffs"] = False
            diff_panel.update(_engine.state)
        if flags["files"] and tabs.value == "Files":
            flags["files"] = False
            files_panel.refresh()

    tabs.on_value_change(flush_hidden_tabs)
    last_clock = 0.0

    def flush_ui_tick() -> None:
        nonlocal last_clock
        # Keep the clock moving while Ollama loads a model or processes a long prompt silently
        if _engine.state.status == RunStatus.RUNNING and time.monotonic() - last_clock >= 1.0:
            last_clock = time.monotonic()
            _engine.sample_speed(0.0)
            flags["stream"] = True

        if pending_chimes:
            for snd in list(pending_chimes):
                trigger_chime(snd, _config.audio_enabled, _config.audio_volume)
            pending_chimes.clear()

        if flags["full"]:
            flags["full"] = False
            flags["stream"] = False
            refresh_all()
        elif flags["stream"]:
            flags["stream"] = False
            telemetry_bar.update(_engine.state.telemetry)
            live_stream_panel.update_stream_only(_engine.state)

        if flags["files"]:
            flush_hidden_tabs()

    ui.timer(0.1, flush_ui_tick)

    # Initial Ollama auto-discovery on page load
    async def init_ollama_check() -> None:
        try:
            models = await _ollama.list_models(include_context=False)
            ollama_badge.content = pill("Ollama connected", GOOD, dot=True)
            # Replace unassigned or deleted models with an installed, tool-capable one
            if _config.reconcile_models(models):
                save_config(_config)
        except Exception:
            ollama_badge.content = pill("Ollama is not running", BAD, dot=True)
        refresh_all()
        files_panel.refresh()

    ui.timer(0.1, init_ollama_check, once=True)


@app.middleware("http")
async def only_local_content(request: Any, call_next: Any) -> Any:
    """Agents write what this window shows. Nothing they write may load from, or send to, another computer."""
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self' 'unsafe-inline' 'unsafe-eval' data: blob:; form-action 'self'; frame-src 'none'; "
        "object-src 'none'; base-uri 'self'"
    )
    return response


def run_studio(reload: bool = False) -> None:
    app.title = WINDOW_TITLE
    start_dark = _config.theme == "dark" or (_config.theme == "system" and system_prefers_dark())
    app.native.window_args["background_color"] = CANVAS["dark" if start_dark else "light"]
    app.native.window_args["resizable"] = True
    app.native.start_args["debug"] = False
    ui.run(
        title=WINDOW_TITLE,
        dark=_DARK_VALUES[_config.theme],
        favicon=Path(__file__).parent / "assets" / "icon.ico",
        native=True,
        window_size=(1480, 920),
        reload=reload,
        show=False,
    )
