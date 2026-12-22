"""Project folder browser and creator modal."""
from __future__ import annotations

import string
from pathlib import Path
from typing import Callable

from nicegui import app, ui
import webview

from orchestrator.models import OrchestratorConfig
from orchestrator.storage import add_recent_folder
from orchestrator.workspace import WorkspaceManager


def _list_windows_drives() -> list[str]:
    drives = []
    for letter in string.ascii_uppercase:
        p = Path(f"{letter}:\\")
        if p.exists():
            drives.append(str(p))
    return drives


class FolderPickerDialog:
    """Allows browsing disk directories, creating a new project folder, or choosing a recent one."""

    def __init__(
        self,
        config: OrchestratorConfig,
        workspace: WorkspaceManager,
        on_selected: Callable[[str], None],
        is_locked: Callable[[], bool] = lambda: False,
    ) -> None:
        self.is_locked = is_locked
        self.config = config
        self.workspace = workspace
        self.on_selected = on_selected
        self.current_dir = Path(
            config.last_project_folder or Path.cwd()
        ).expanduser().resolve()
        if not self.current_dir.exists():
            self.current_dir = Path.cwd().resolve()

        self.dialog = ui.dialog()
        self.path_input = None
        self.new_folder_input = None
        self.dir_list_container = None
        self.recents_container = None
        self._build()

    def _build(self) -> None:
        with self.dialog, ui.card().classes("w-[680px] max-w-[95vw] studio-card p-5"):
            with ui.row().classes("w-full items-center justify-between mb-3"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("folder_open", size="22px").classes("text-cyan-400")
                    ui.label("Select or Create Project Folder").classes("text-lg font-semibold")
                ui.button(icon="close", on_click=self.dialog.close).props("flat round dense")

            ui.label(
                "Generated code, docs, and DESIGN_OVERVIEW.md will be written safely inside this folder."
            ).classes("text-xs text-studio-muted mb-3")

            # Direct path bar
            with ui.row().classes("w-full items-center gap-2 mb-3"):
                self.path_input = (
                    ui.input(label="Folder Path", value=str(self.current_dir))
                    .classes("flex-1 font-mono text-xs")
                    .props("outlined dense")
                )
                ui.button("Go", icon="arrow_forward", on_click=self._go_to_typed_path).props(
                    "outline dense"
                )
                ui.button("OS Picker", icon="desktop_windows", on_click=self._open_os_picker).props(
                    "outline dense color=primary"
                ).tooltip("Open native Windows folder dialog")

            # Drives & Up button
            with ui.row().classes("w-full items-center gap-1.5 flex-wrap mb-2"):
                ui.button("Up", icon="arrow_upward", on_click=self._go_up).props("flat dense size=sm")
                for drv in _list_windows_drives():
                    ui.button(
                        drv,
                        on_click=lambda d=drv: self._navigate(Path(d)),
                    ).props("flat dense size=sm").classes("font-mono text-xs")

            # Create new folder row
            with ui.row().classes("w-full items-center gap-2 mb-3"):
                self.new_folder_input = (
                    ui.input(placeholder="New project folder name (e.g. MyAwesomeApp)")
                    .classes("flex-1 text-sm")
                    .props("outlined dense")
                )
                ui.button(
                    "Create Folder",
                    icon="create_new_folder",
                    on_click=self._create_new_folder,
                ).props("color=primary dense")

            # Directory listing
            with ui.scroll_area().classes("w-full h-60 studio-card-elevated p-2 mb-3"):
                self.dir_list_container = ui.column().classes("w-full gap-1")

            # Recent folders
            self.recents_container = ui.column().classes("w-full gap-1 mb-3")

            # Footer actions
            with ui.row().classes("w-full items-center justify-end gap-2"):
                ui.button("Cancel", on_click=self.dialog.close).props("flat")
                ui.button(
                    "Use This Folder",
                    icon="check",
                    on_click=self._confirm_selection,
                ).props("color=positive")

    def open(self) -> None:
        if self.workspace.root and self.workspace.root.exists():
            self.current_dir = self.workspace.root
        self._refresh_listing()
        self.dialog.open()

    def _navigate(self, target: Path) -> None:
        if target.exists() and target.is_dir():
            self.current_dir = target.resolve()
            self._refresh_listing()

    def _go_up(self) -> None:
        parent = self.current_dir.parent
        if parent != self.current_dir:
            self._navigate(parent)

    async def _open_os_picker(self) -> None:
        try:
            if app.native.main_window:
                result = await app.native.main_window.create_file_dialog(
                    webview.FileDialog.FOLDER,
                    directory=str(self.current_dir),
                )
                if result and len(result) > 0:
                    self._navigate(Path(result[0]))
            else:
                ui.notify("Native OS picker is only available in desktop window mode.", type="info")
        except Exception as exc:
            ui.notify(f"Could not open OS folder dialog: {exc}", type="warning")

    def _go_to_typed_path(self) -> None:
        raw = (self.path_input.value or "").strip()
        if not raw:
            return
        p = Path(raw).expanduser()
        if p.exists() and p.is_dir():
            self._navigate(p)
        else:
            try:
                p.mkdir(parents=True, exist_ok=True)
                self._navigate(p)
                ui.notify(f"Created folder: {p}", type="positive")
            except Exception as exc:
                ui.notify(f"Cannot open or create folder: {exc}", type="negative")

    def _create_new_folder(self) -> None:
        name = (self.new_folder_input.value or "").strip()
        if not name:
            ui.notify("Enter a folder name first.", type="warning")
            return
        try:
            created = self.workspace.create_subfolder(str(self.current_dir), name)
            self.new_folder_input.value = ""
            self._navigate(created)
            ui.notify(f"Created & opened: {created.name}", type="positive")
        except Exception as exc:
            ui.notify(str(exc), type="negative")

    def _confirm_selection(self) -> None:
        if self.is_locked():
            ui.notify("Stop the active run before switching folders; its agents are writing here.", type="warning")
            return
        raw = (self.path_input.value or "").strip()
        target = Path(raw).expanduser() if raw else self.current_dir
        try:
            resolved = self.workspace.set_folder(str(target), create_if_missing=True)
            add_recent_folder(self.config, str(resolved))
            self.on_selected(str(resolved))
            self.dialog.close()
            ui.notify(f"Project folder set: {resolved}", type="positive")
        except Exception as exc:
            ui.notify(f"Failed to select folder: {exc}", type="negative")

    def _refresh_listing(self) -> None:
        self.path_input.value = str(self.current_dir)
        self.dir_list_container.clear()
        with self.dir_list_container:
            try:
                subdirs = sorted(
                    [p for p in self.current_dir.iterdir() if p.is_dir() and not p.name.startswith(".")],
                    key=lambda p: p.name.lower(),
                )
            except OSError as exc:
                ui.label(f"Cannot read this directory: {exc.strerror or exc}").classes("text-xs text-rose-400 p-2")
                subdirs = []

            if not subdirs:
                ui.label("No subfolders here — you can create a new folder above or select this folder.").classes(
                    "text-xs text-studio-muted p-2"
                )
            for d in subdirs[:120]:
                with ui.row().classes(
                    "w-full items-center justify-between px-2 py-1.5 rounded-lg cursor-pointer hover:bg-white/5"
                ).on("click", lambda _, path=d: self._navigate(path)):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("folder", size="18px").classes("text-amber-400")
                        ui.label(d.name).classes("text-sm")
                    ui.icon("chevron_right", size="16px").classes("text-studio-muted")

        self.recents_container.clear()
        if self.config.recent_folders:
            with self.recents_container:
                ui.label("Recent Project Folders").classes("text-xs font-semibold text-studio-muted")
                with ui.row().classes("w-full gap-1.5 flex-wrap"):
                    for rf in self.config.recent_folders[:5]:
                        p = Path(rf)
                        ui.button(
                            p.name or rf,
                            icon="history",
                            on_click=lambda path=p: self._navigate(path),
                        ).props("flat dense size=sm no-caps").tooltip(rf)
