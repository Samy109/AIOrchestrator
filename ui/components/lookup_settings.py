"""Settings section for online lookups and the offline programming reference."""
from __future__ import annotations

import asyncio
import os

import httpx
from nicegui import ui

from orchestrator.models import OrchestratorConfig
from orchestrator.reference import BOOK_TYPES, Docset, ReferenceLibrary, download_docset, fetch_catalog
from orchestrator.registries import LookupFailed
from orchestrator.research import WebSearch
from orchestrator.secret_store import can_save, load_key, save_key

KEY_PAGE = "https://app.tavily.com"
# Newest version of each, chosen with "Pick common ones"
COMMON = (
    "openjdk python javascript typescript node html css dom react vue kotlin rust go c cpp dotnet php ruby "
    "sqlite postgresql spring_boot django flask fastapi express vite tailwindcss git bash npm docker"
).split()


def _mb(size: int) -> str:
    return f"{size / 1e6:,.0f} MB" if size >= 1e6 else "under 1 MB"


class LookupSettings:
    def __init__(self, config: OrchestratorConfig, library: ReferenceLibrary) -> None:
        self.config = config
        self.library = library
        self._catalog: dict[str, Docset] = {}
        self._busy = False

        with ui.column().classes("w-full gap-3"):
            with ui.column().classes("w-full gap-0"):
                ui.label("Lookups").classes("text-base font-semibold")
                ui.label(
                    "The Director and Engineer can check facts. Outside text goes to a separate reader that has no tools, "
                    "and QA and Review never see it."
                ).classes("text-xs text-studio-muted")
            self.online_switch = ui.switch("Look things up online", value=config.online_lookups)
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                self.key_input = (
                    ui.input(label="Web search key (Tavily or Ollama)", password=True)
                    .classes("flex-1 font-mono")
                    .props('outlined dense autocomplete="off"')
                )
                ui.button("Get a free key", icon="open_in_new", on_click=lambda: _open(KEY_PAGE)).props("flat")
                self.remove_button = ui.button("Remove", on_click=self._remove_key).props("flat color=negative")
            self.key_status = ui.label("").classes("text-xs text-studio-muted -mt-2")

            with ui.card().classes("w-full studio-card-elevated p-4 gap-3"):
                with ui.column().classes("w-full gap-0"):
                    ui.label("Offline programming reference").classes("font-semibold text-sm")
                    self.installed_label = ui.label("").classes("text-xs text-studio-muted")
                with ui.row().classes("w-full items-start gap-2 no-wrap"):
                    self.picker = (
                        ui.select(options={}, multiple=True, with_input=True, label="Official docs from DevDocs", on_change=self._sum)
                        .classes("flex-1 min-w-0")
                        .props("outlined dense use-chips")
                    )
                    self.list_button = ui.button("Show available", on_click=self._load_catalog).props("outline")
                    self.common_button = ui.button("Pick common ones", on_click=self._pick_common).props("flat")
                    self.download_button = ui.button("Download", icon="download", on_click=self._download).props("unelevated color=primary")
                self.progress = ui.label("").classes("text-xs text-studio-muted")
                with ui.row().classes("w-full items-center gap-2"):
                    kinds = ", ".join(sorted(t[1:] for t in BOOK_TYPES if t != ".htm"))
                    ui.label(f"Your own books ({kinds})").classes("text-sm flex-1")
                    ui.button("Open folder", icon="folder_open", on_click=self._open_books).props("flat")
                    ui.button("Index books", on_click=self._index_books).props("outline")
        self.refresh()

    def refresh(self) -> None:
        self.online_switch.value = self.config.online_lookups
        self.key_input.value = ""
        saved = bool(load_key())
        self.remove_button.set_visibility(saved and can_save())
        self.key_status.text = (
            f"A {WebSearch(load_key()).name} key is saved. Type a new one to replace it."
            if saved
            else "Tavily gives 1,000 free searches a month. Ollama needs paid credits. Without a key, agents can still "
            "check package versions and use the offline reference."
        )
        self._show_installed()
        for button in (self.common_button, self.download_button):
            button.set_visibility(bool(self._catalog))
        self.list_button.set_visibility(not self._catalog)
        self.picker.set_enabled(bool(self._catalog))

    def _show_installed(self) -> None:
        sets = self.library.installed()
        names = ", ".join(f"{name} {release}".strip() for _, name, release, _ in sets[:40])
        if len(sets) > 40:
            names = f"{len(sets)} sets with {sum(s[3] for s in sets):,} passages, including {names}"
        self.installed_label.text = f"Installed: {names}" if sets else "Nothing installed yet."

    def save(self) -> str:
        """Apply the section to the config. Returns a problem to show, or ''."""
        self.config.online_lookups = bool(self.online_switch.value)
        if key := (self.key_input.value or "").strip():
            try:
                save_key(key)
            except OSError as exc:
                return f"The key was not saved: {exc}"
        return ""

    @staticmethod
    async def check_key() -> str:
        """Run one search with the saved key. Returns the problem, or ''."""
        try:
            await WebSearch(load_key()).search("programming language documentation")
        except LookupFailed as exc:
            return str(exc)
        return ""

    def _remove_key(self) -> None:
        save_key("")
        self.refresh()
        ui.notify("Key removed", type="info")

    async def _load_catalog(self) -> None:
        self.progress.text = "Loading the list..."
        try:
            found = await fetch_catalog()
        except (httpx.HTTPError, ValueError) as exc:
            self.progress.text = f"Could not load the list: {type(exc).__name__}"
            return
        self._catalog = {}
        for docset in found:  # The catalog lists the newest version first
            if not any(d.name == docset.name for d in self._catalog.values()):
                self._catalog[docset.slug] = docset
        self.picker.options = {d.slug: f"{d.name} {d.release}".strip() + f" ({_mb(d.size)})" for d in self._catalog.values()}
        self.picker.update()
        self.progress.text = f"{len(self._catalog)} documentation sets available."
        self.refresh()

    def _pick_common(self) -> None:
        self.picker.value = [slug for slug in self._catalog if slug.split("~")[0] in COMMON]

    def _sum(self) -> None:
        chosen = [self._catalog[s] for s in self.picker.value or [] if s in self._catalog]
        if chosen and not self._busy:
            self.progress.text = f"{len(chosen)} chosen, {_mb(sum(d.size for d in chosen))} from devdocs.io"

    async def _download(self) -> None:
        chosen = [self._catalog[s] for s in self.picker.value or [] if s in self._catalog]
        if self._busy or not chosen:
            return
        self._busy = True
        self.download_button.disable()
        failed = []
        try:
            for i, docset in enumerate(chosen, 1):
                self.progress.text = f"Downloading {docset.name} ({_mb(docset.size)}), {i} of {len(chosen)}..."
                try:
                    pages = await download_docset(docset)
                    self.progress.text = f"Indexing {docset.name}, {i} of {len(chosen)}..."
                    await asyncio.to_thread(self.library.import_docset, docset, pages)
                except (httpx.HTTPError, ValueError, OSError):
                    failed.append(docset.name)
                self._show_installed()
            self.picker.value = []
            self.progress.text = f"Could not download: {', '.join(failed)}" if failed else f"Done. {len(chosen)} added."
        finally:
            self._busy = False
            self.download_button.enable()

    def _open_books(self) -> None:
        self.library.books_dir.mkdir(parents=True, exist_ok=True)
        _open(str(self.library.books_dir))

    async def _index_books(self) -> None:
        if self._busy:
            return
        self._busy = True
        self.progress.text = "Indexing your books..."
        try:
            count = await asyncio.to_thread(self.library.import_books)
            self.progress.text = f"Indexed {count} file(s)." if count else "The books folder is empty."
        except OSError as exc:
            self.progress.text = f"Could not index the books: {exc}"
        finally:
            self._busy = False
        self._show_installed()


def _open(target: str) -> None:
    try:
        os.startfile(target)  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        ui.notify(target, type="info")
