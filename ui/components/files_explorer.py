"""Live Project Files Explorer & syntax-highlighted code viewer."""
from __future__ import annotations

import os
from typing import Optional

from nicegui import ui

from orchestrator.context import code_block
from orchestrator.workspace import WorkspaceManager


def _fmt_size(size: int) -> str:
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} KB"


class FilesExplorerPanel:
    """Displays files inside the chosen project folder and previews their contents."""

    def __init__(self, workspace: WorkspaceManager) -> None:
        self.workspace = workspace
        self.selected_file: Optional[str] = None
        self._rows: dict[str, ui.row] = {}

        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                self.folder_label = ui.label("No project folder selected").classes(
                    "text-xs font-mono text-studio-muted"
                )
                with ui.row().classes("items-center gap-2"):
                    ui.button("Refresh", icon="refresh", on_click=self.refresh).props("outline size=sm padding='5px 10px'")
                    ui.button("Open in Explorer", icon="open_in_new", on_click=self._open_in_os).props(
                        "outline size=sm padding='5px 10px'"
                    )

            with ui.row().classes("w-full gap-3 no-wrap items-start").style("height: clamp(420px, 60vh, 900px);"):
                # File list
                with ui.element("div").classes("studio-scroll w-[300px] min-w-[240px] h-full studio-card-elevated p-1"):
                    self.file_list = ui.column().classes("w-full gap-1")

                # Code preview
                with ui.column().classes("flex-1 min-w-0 h-full studio-card-elevated p-3 gap-2"):
                    self.preview_header = ui.label("Select a file to inspect").classes(
                        "text-xs font-mono font-semibold text-studio-secondary"
                    )
                    with ui.element("div").classes("studio-scroll w-full flex-1 min-h-0"):
                        self.preview_md = ui.markdown("_Click any file on the left to view its contents._").classes(
                            "studio-markdown w-full"
                        )

    def _open_in_os(self) -> None:
        if not self.workspace.root or not self.workspace.root.exists():
            ui.notify("Select a project folder first.", type="warning")
            return
        try:
            os.startfile(str(self.workspace.root))  # type: ignore[attr-defined]
        except Exception as exc:
            ui.notify(f"Could not open folder: {exc}", type="negative")

    def _select_file(self, rel_path: str, ext: str) -> None:
        if row := self._rows.get(self.selected_file or ""):
            row.classes(remove="studio-row-selected")
        if row := self._rows.get(rel_path):
            row.classes(add="studio-row-selected")
        self.selected_file = rel_path
        self.preview_header.text = rel_path
        content = self.workspace.read_file(rel_path)
        lang = ext or ""
        if lang == "md":
            self.preview_md.content = content
        else:
            self.preview_md.content = code_block(content, lang)

    def refresh(self) -> None:
        self.file_list.clear()
        self._rows.clear()
        if not self.workspace.root:
            self.folder_label.text = "No project folder selected. Pick or create one in the top bar."
            with self.file_list:
                ui.label("No folder active.").classes("text-xs text-studio-muted p-2")
            return

        self.folder_label.text = str(self.workspace.root)
        files = self.workspace.list_files()
        with self.file_list:
            if not files:
                ui.label("Folder is empty. Files written by the Engineer will appear here live.").classes(
                    "text-xs text-studio-muted p-2"
                )
                return
            for f in files:
                rel = str(f["path"])
                ext = str(f["ext"])
                size = int(f["size"])
                folder, _, name = rel.replace("\\", "/").rpartition("/")
                row = ui.row().classes("w-full items-center justify-between no-wrap gap-2 px-2 py-1 studio-row")
                self._rows[rel] = row
                with row.on("click", lambda _, p=rel, e=ext: self._select_file(p, e)).tooltip(rel):
                    with ui.column().classes("gap-0 min-w-0"):
                        ui.label(name).classes("text-xs font-mono truncate w-full")
                        if folder:
                            ui.label(folder).classes("text-[11px] text-studio-muted truncate w-full")
                    ui.label(_fmt_size(size)).classes("text-[11px] font-mono text-studio-muted whitespace-nowrap")

        # Refresh currently previewed file if it still exists
        if self.selected_file:
            match = next((f for f in files if f["path"] == self.selected_file), None)
            if match:
                self._select_file(str(match["path"]), str(match["ext"]))
