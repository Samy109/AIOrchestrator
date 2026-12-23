"""Offline programming reference: official docs from DevDocs and the user's own files, searched with SQLite FTS5."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import zipfile
from contextlib import closing
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import httpx

from . import storage
from .safety import clean_text

CATALOG_URL = "https://devdocs.io/docs/docs.json"
DOCSET_URL = "https://documents.devdocs.io/{slug}/db.json"
_SLUG_RE = re.compile(r"[a-z0-9_.+-]{1,60}(?:~[a-z0-9_.+-]{1,30})?")
_MAX_DOCSET_BYTES = 400_000_000
_PASSAGE_CHARS = 1_800
BOOK_TYPES = {".md", ".txt", ".html", ".htm", ".epub"}
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from get how i in into is it its of on or set that the their this to use "
    "used using what when where which with without you your".split()
)


_ALSO_WORDS = frozenset(
    "go c d r q love click flow fish async less composer trio rack pony phoenix crystal dart nix falcon bottle varnish grunt "
    "bower liquid modernizr flask express node backbone underscore http requests immutable marionette meteor lit sass".split()
)
_ALIASES = {
    "java": "openjdk", "jdk": "openjdk", "swing": "swing openjdk", "javafx": "javafx openjdk", "js": "javascript",
    "ts": "typescript", "py": "python", "golang": "go", "c++": "cpp", "node.js": "node", "nodejs": "node", "postgres": "postgresql",
    "k8s": "kubernetes", "vue.js": "vue", "next.js": "nextjs", "react.js": "react", "junit": "junit openjdk",
}  # fmt: skip


@dataclass
class Passage:
    title: str
    body: str
    docset: str


@dataclass
class Docset:
    slug: str
    name: str
    release: str
    size: int
    license: str


class _Text(HTMLParser):
    _BLOCKS = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "section", "table", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = self._pre = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        self._skip += tag in ("script", "style")
        self._pre += tag == "pre"
        if tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        if tag == "pre":
            self._pre = max(0, self._pre - 1)
        if tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data if self._pre else re.sub(r"\s+", " ", data))


def html_to_text(markup: str) -> str:
    parser = _Text()
    parser.feed(markup)
    parser.close()
    return re.sub(r"\n\s*\n\s*", "\n\n", "".join(parser.parts)).strip()


def split_passages(text: str, size: int = _PASSAGE_CHARS) -> Iterator[str]:
    """Split at blank lines into pieces of about `size` characters."""
    piece = ""
    for block in re.split(r"\n{2,}", text):
        for part in [block] if len(block) <= size else [block[i : i + size] for i in range(0, len(block), size)]:
            if piece and len(piece) + len(part) > size:
                yield piece.strip()
                piece = ""
            piece += part + "\n\n"
    if piece.strip():
        yield piece.strip()


def terms(question: str) -> list[str]:
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]+|\d+", question)
    return list(dict.fromkeys(w for w in words if w.lower() not in _STOPWORDS))[:14]


def _named_docsets(question: str, slugs: list[str]) -> list[str]:
    """Docsets for the languages and tools a question names."""
    text = " " + re.sub(r"[^a-z0-9+#.]+", " ", question.lower()).replace(". ", " ") + " "
    for word, slug in _ALIASES.items():
        text = text.replace(f" {word} ", f" {slug} ")
    found = []
    for slug in slugs:
        name = slug.split("~")[0].replace("_", " ")
        # "Go" and "Click" are tools, "go" and "click" are usually just words
        if f" {name} " in text and (name not in _ALSO_WORDS or re.search(rf"\b{name.title()}\b|\b{name}lang\b", question)):
            found.append(slug)
    return found


class ReferenceLibrary:
    def __init__(self, path: Optional[Path] = None) -> None:
        self._path = path
        self._write_lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or storage.DATA_DIR / "reference" / "library.sqlite"

    @property
    def books_dir(self) -> Path:
        return self.path.parent / "books"

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.execute(
            "CREATE TABLE IF NOT EXISTS docsets (slug TEXT PRIMARY KEY, name TEXT, release TEXT, license TEXT, passages INT)"
        )
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS passages "
            "USING fts5(title, body, docset UNINDEXED, tokenize='porter unicode61')"
        )
        return db

    def installed(self) -> list[tuple[str, str, str, int]]:
        """(slug, name, release, passages) of each docset."""
        if not self.path.is_file():
            return []
        with closing(self._open()) as db:
            return db.execute("SELECT slug, name, release, passages FROM docsets ORDER BY name").fetchall()

    def _replace(self, docset: Docset, rows: Iterable[tuple[str, str]]) -> int:
        with self._write_lock, closing(self._open()) as db, db:
            if db.execute("SELECT 1 FROM docsets WHERE slug = ?", (docset.slug,)).fetchone():
                db.execute("DELETE FROM passages WHERE docset = ?", (docset.slug,))  # Reads the whole library
            count = 0
            for title, body in rows:
                db.execute("INSERT INTO passages VALUES (?, ?, ?)", (title, body, docset.slug))
                count += 1
            db.execute(
                "INSERT OR REPLACE INTO docsets VALUES (?, ?, ?, ?, ?)",
                (docset.slug, docset.name, docset.release, docset.license, count),
            )
            return count

    def remove(self, slug: str) -> None:
        with self._write_lock, closing(self._open()) as db, db:
            db.execute("DELETE FROM passages WHERE docset = ?", (slug,))
            db.execute("DELETE FROM docsets WHERE slug = ?", (slug,))

    def import_docset(self, docset: Docset, pages: dict[str, str]) -> int:
        def rows() -> Iterator[tuple[str, str]]:
            for path, markup in pages.items():
                if isinstance(markup, str):
                    title = clean_text(re.sub(r"[/_-]+", " ", path))[:160]
                    for piece in split_passages(clean_text(html_to_text(markup))):
                        yield title, piece

        return self._replace(docset, rows())

    def import_books(self) -> int:
        """Index the user's own files from the books folder. Returns how many files were found."""
        self.books_dir.mkdir(parents=True, exist_ok=True)
        files = [p for p in sorted(self.books_dir.rglob("*")) if p.is_file() and p.suffix.lower() in BOOK_TYPES]

        def rows() -> Iterator[tuple[str, str]]:
            for book in files:
                try:
                    text = _book_text(book)
                except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile):
                    continue
                title = clean_text(_book_title(book.relative_to(self.books_dir), text))
                for piece in split_passages(clean_text(text)):
                    yield title, piece

        if files:
            self._replace(Docset("my-books", "Your books", "", 0, "Your own files"), rows())
        elif self.path.is_file():
            self.remove("my-books")
        return len(files)

    def search(self, question: str, limit: int = 6) -> list[Passage]:
        words = terms(question)
        if not words or not self.path.is_file():
            return []
        query = " OR ".join(f'"{w}"' for w in words)
        select = "SELECT title, body, docset FROM passages WHERE passages MATCH ?"
        ranked = "ORDER BY bm25(passages, 6.0, 1.0) LIMIT ?"
        with closing(self._open()) as db:
            rows = db.execute(f"{select} {ranked}", (query, limit)).fetchall()
            slugs = [slug for (slug,) in db.execute("SELECT slug FROM docsets")]
            if named := _named_docsets(question, slugs):  # Those docs first, then the best of everything else
                marks = ", ".join("?" * len(named))
                own = db.execute(f"{select} AND docset IN ({marks}) {ranked}", (query, *named, limit - limit // 3)).fetchall()
                rows = list(dict.fromkeys(own + rows))[:limit]
        return [Passage(*row) for row in rows]

    def page(self, title: str, docset: str) -> str:
        with closing(self._open()) as db:
            # The title search uses the index; comparing titles alone would read the whole library
            rows = db.execute(
                "SELECT body FROM passages WHERE passages MATCH ? AND docset = ? AND title = ? ORDER BY rowid",
                ('title : "' + title.replace('"', '""') + '"', docset, title),
            )
            return "\n\n".join(r[0] for r in rows.fetchmany(200))


_FRONT_TITLE_RE = re.compile(r"title:\s*(.+)", re.IGNORECASE)


def _book_title(relative: Path, text: str) -> str:
    """Book and chapter, from the folders a file is in and its first heading."""
    parts = [p for p in relative.with_suffix("").parts if p.lower() not in ("readme", "index", "src", "docs")]
    place = " ".join(re.sub(r"[_-]+", " ", p) for p in parts) or relative.stem
    lines = text[:6_000].lstrip("\ufeff").splitlines()[:60] if relative.suffix.lower() == ".md" else []
    heading = next((ln[2:] for ln in lines if ln.startswith("# ")), "")
    if lines and lines[0].strip() == "---":  # Front matter names the page better than its first heading
        heading = next((m[1].strip(" \"'") for ln in lines if (m := _FRONT_TITLE_RE.match(ln))), heading)
    heading = re.sub(r"[*`#]|\]\([^)]*\)|\[", "", heading).strip()
    if not heading or heading.lower() in place.lower():
        return place[:160]
    return f"{place[: 157 - len(heading[:90])]}: {heading[:90]}"


def _book_text(path: Path) -> str:
    if path.suffix.lower() != ".epub":
        if path.stat().st_size > 60_000_000:
            raise ValueError("file too large")
        text = path.read_text(encoding="utf-8", errors="replace")
        return html_to_text(text) if path.suffix.lower() in (".html", ".htm") else text
    parts: list[str] = []
    total = 0
    with zipfile.ZipFile(path) as z:  # Read in memory only: nothing is ever unpacked to disk
        for info in z.infolist():
            if info.filename.lower().endswith((".xhtml", ".html", ".htm")):
                total += info.file_size
                if total > 120_000_000:
                    raise ValueError("book too large")
                parts.append(html_to_text(z.read(info).decode("utf-8", errors="replace")))
    return "\n\n".join(parts)


async def fetch_catalog() -> list[Docset]:
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as http:
        resp = await http.get(CATALOG_URL)
        resp.raise_for_status()
        data = resp.json()
    found = []
    for item in data:
        slug = str(item.get("slug") or "")
        if _SLUG_RE.fullmatch(slug):
            credit = " ".join(html_to_text(str(item.get("attribution") or "")).split())[:400]
            name, release = str(item.get("name") or slug)[:60], str(item.get("release") or "")[:20]
            found.append(Docset(slug, name, release, int(item.get("db_size") or 0), credit))
    return found


async def download_docset(docset: Docset, on_progress: Callable[[int], None] = lambda done: None) -> dict[str, str]:
    if not _SLUG_RE.fullmatch(docset.slug):
        raise ValueError("Unknown documentation set.")
    body = bytearray()
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as http:
        async with http.stream("GET", DOCSET_URL.format(slug=docset.slug)) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > _MAX_DOCSET_BYTES:
                    raise ValueError("The documentation set is larger than expected.")
                on_progress(len(body))
    pages = json.loads(body)
    if not isinstance(pages, dict):
        raise ValueError("Unexpected documentation format.")
    return pages
