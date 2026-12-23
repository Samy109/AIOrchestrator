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
        self._state = RunState()

        with ui.column().classes("w-full gap-3"):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("Assembled design").classes("text-sm font-semibold")
                with ui.row().classes("items-center gap-2"):
                    ui.button("Copy Markdown", icon="content_copy", on_click=self._copy_md).props(
                        "outline size=sm padding='5px 10px'"
                    )
                    ui.button("Export .md", icon="download", on_click=self._download_md).props(
                        "outline size=sm padding='5px 10px'"
                    )
                    ui.button("Export .json", icon="data_object", on_click=self._download_json).props(
                        "outline size=sm padding='5px 10px'"
                    )

            with ui.element("div").classes("studio-scroll w-full studio-card-elevated p-5").style("height: clamp(420px, 60vh, 900px);"):
                self.md_view = ui.markdown("_No design generated yet._").classes("studio-markdown w-full")

    def update(self, state: RunState) -> None:
        self._state = state
        self.md_view.content = build_assembled_markdown(state, with_code=False)  # Code is in Files and exports

    def _copy_md(self) -> None:
        ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(build_assembled_markdown(self._state))});")
        ui.notify("Copied the design as Markdown", type="positive")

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
        await self._save_file(build_assembled_markdown(self._state), "DESIGN_OVERVIEW.md", ("Markdown (*.md)", "All files (*.*)"))

    async def _download_json(self) -> None:
        await self._save_file(
            self._state.model_dump_json(indent=2), "orchestrator_run.json", ("JSON (*.json)", "All files (*.*)")
        )
