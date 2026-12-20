"""Live Project Files Explorer & syntax-highlighted code viewer."""
from __future__ import annotations

import os
from typing import Optional

from nicegui import ui

from orchestrator.workspace import WorkspaceManager


class FilesExplorerPanel:
    """Displays files inside the chosen project folder and previews their contents."""

    def __init__(self, workspace: WorkspaceManager) -> None:
        self.workspace = workspace
        self.selected_file: Optional[str] = None

        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                self.folder_label = ui.label("No project folder selected").classes(
                    "text-xs font-mono text-studio-muted"
                )
                with ui.row().classes("items-center gap-2"):
                    ui.button("Refresh", icon="refresh", on_click=self.refresh).props("outline dense size=sm")
                    ui.button("Open in Explorer", icon="open_in_new", on_click=self._open_in_os).props(
                        "outline dense size=sm"
                    )

            with ui.row().classes("w-full gap-3 no-wrap items-start").style("height: 530px;"):
                # File list
                with ui.scroll_area().classes("w-64 min-w-[220px] h-full studio-card-elevated p-2"):
                    self.file_list = ui.column().classes("w-full gap-1")

                # Code preview
                with ui.column().classes("flex-1 h-full studio-card-elevated p-3 gap-2"):
                    self.preview_header = ui.label("Select a file to inspect").classes(
                        "text-xs font-mono font-semibold text-studio-secondary"
                    )
                    with ui.scroll_area().classes("w-full flex-1"):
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
        self.selected_file = rel_path
        self.preview_header.text = rel_path
        content = self.workspace.read_file(rel_path)
        lang = ext or ""
        if lang == "md":
            self.preview_md.content = content
        else:
            fence = "````" if "```" in content else "```"
            self.preview_md.content = f"{fence}{lang}\n{content}\n{fence}"

    def refresh(self) -> None:
        self.file_list.clear()
        if not self.workspace.root:
            self.folder_label.text = "No project folder selected — pick or create one in the top bar."
            with self.file_list:
                ui.label("No folder active.").classes("text-xs text-studio-muted p-2")
            return

        self.folder_label.text = f"Workspace: {self.workspace.root}"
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
                is_sel = rel == self.selected_file
                cls = (
                    "w-full items-center justify-between px-2 py-1.5 rounded-lg cursor-pointer "
                    + ("bg-cyan-500/15 text-cyan-400" if is_sel else "hover:bg-white/5")
                )
                with ui.row().classes(cls).on("click", lambda _, p=rel, e=ext: self._select_file(p, e)):
                    with ui.row().classes("items-center gap-1.5 min-w-0"):
                        ui.icon("description", size="15px").classes("opacity-70")
                        ui.label(rel).classes("text-xs font-mono truncate")
                    ui.label(f"{size:,}B").classes("text-[10px] font-mono text-studio-muted")

        # Refresh currently previewed file if it still exists
        if self.selected_file:
            match = next((f for f in files if f["path"] == self.selected_file), None)
            if match:
                self._select_file(str(match["path"]), str(match["ext"]))
