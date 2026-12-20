"""Assembled Design Preview tab with Copy, Markdown Export, and JSON Export."""
from __future__ import annotations

import json
from pathlib import Path

from nicegui import app, ui
import webview

from orchestrator.engine import build_assembled_markdown
from orchestrator.models import RunState


class DesignPreviewPanel:
    """Renders the live-assembled full design document with export buttons."""

    def __init__(self) -> None:
        self._last_markdown = ""
        self._last_state_json = "{}"

        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("Complete Assembled Design").classes("text-sm font-semibold")
                with ui.row().classes("items-center gap-2"):
                    ui.button("Copy Markdown", icon="content_copy", on_click=self._copy_md).props(
                        "outline dense size=sm"
                    )
                    ui.button("Export .md", icon="download", on_click=self._download_md).props(
                        "outline dense size=sm"
                    )
                    ui.button("Export .json", icon="data_object", on_click=self._download_json).props(
                        "outline dense size=sm"
                    )

            with ui.scroll_area().classes("w-full studio-card-elevated p-5").style("height: 540px;"):
                self.md_view = ui.markdown("_No design generated yet._").classes("studio-markdown w-full")

    def update(self, state: RunState) -> None:
        self._last_markdown = build_assembled_markdown(state)
        self._last_state_json = state.model_dump_json(indent=2)
        self.md_view.content = self._last_markdown

    def _copy_md(self) -> None:
        if not self._last_markdown:
            return
        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(self._last_markdown)});")
        ui.notify("Copied assembled Markdown to clipboard!", type="positive")

    async def _save_file(self, content: str, default_name: str, file_types: tuple[str, ...]) -> None:
        try:
            if app.native.main_window:
                result = await app.native.main_window.create_file_dialog(
                    webview.FileDialog.SAVE,
                    save_filename=default_name,
                    file_types=file_types,
                )
                if result:
                    target = Path(result[0] if isinstance(result, (list, tuple)) else str(result))
                    target.write_text(content, encoding="utf-8")
                    ui.notify(f"Saved to {target}", type="positive")
                return
        except Exception:
            pass
        ui.download(content.encode("utf-8"), filename=default_name)

    async def _download_md(self) -> None:
        await self._save_file(self._last_markdown, "DESIGN_OVERVIEW.md", ("Markdown (*.md)", "All files (*.*)"))

    async def _download_json(self) -> None:
        await self._save_file(self._last_state_json, "orchestrator_run.json", ("JSON (*.json)", "All files (*.*)"))
