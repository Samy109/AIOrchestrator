"""Safe project folder management, disk file writing, tree inspection, and diffs."""
from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Optional

from .models import FileArtifact


class WorkspaceManager:
    """Manages reading/writing generated files safely inside a user-selected project folder."""

    def __init__(self, root_folder: str = "") -> None:
        self.root: Optional[Path] = Path(root_folder).resolve() if root_folder else None

    def set_folder(self, folder: str, create_if_missing: bool = False) -> Path:
        p = Path(folder).expanduser().resolve()
        if create_if_missing:
            p.mkdir(parents=True, exist_ok=True)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Project folder does not exist: {p}")
        self.root = p
        return p

    def create_subfolder(self, parent_folder: str, name: str) -> Path:
        clean_name = name.strip().strip("\\/")
        if not clean_name or any(c in clean_name for c in '<>:"|?*'):
            raise ValueError("Invalid folder name.")
        parent = Path(parent_folder).expanduser().resolve()
        if not parent.exists() or not parent.is_dir():
            raise ValueError(f"Parent folder does not exist: {parent}")
        target = (parent / clean_name).resolve()
        if parent not in target.parents and target != parent:
            raise ValueError("Invalid subfolder path.")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _safe_resolve(self, relative_path: str) -> Path:
        if not self.root:
            raise RuntimeError("No project folder selected.")
        clean_rel = relative_path.strip().replace("\\", "/").lstrip("/")
        if not clean_rel:
            raise ValueError("Empty file path.")
        target = (self.root / clean_rel).resolve()
        if self.root != target and self.root not in target.parents:
            raise ValueError(f"Blocked path traversal outside project folder: {relative_path}")
        return target

    @staticmethod
    def _atomic_write(target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)

    def write_artifacts(self, artifacts: list[FileArtifact]) -> list[str]:
        """Write file artifacts atomically inside the project folder. Returns written relative paths."""
        if not self.root:
            return []
        written: list[str] = []
        for art in artifacts:
            try:
                target = self._safe_resolve(art.path)
                self._atomic_write(target, art.content)
                rel = target.relative_to(self.root).as_posix()
                written.append(rel)
            except Exception:
                continue
        return written

    def write_markdown_file(self, filename: str, content: str) -> Optional[str]:
        if not self.root:
            return None
        target = self._safe_resolve(filename)
        self._atomic_write(target, content)
        return target.relative_to(self.root).as_posix()

    def list_files(self, max_files: int = 500) -> list[dict[str, str | int]]:
        """List files inside the project folder (skipping hidden/venv/node_modules)."""
        if not self.root or not self.root.exists():
            return []
        skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".idea", ".vscode"}
        results: list[dict[str, str | int]] = []
        for path in sorted(self.root.rglob("*")):
            if len(results) >= max_files:
                break
            if any(part in skip_dirs for part in path.relative_to(self.root).parts):
                continue
            if path.is_file():
                try:
                    stat = path.stat()
                    results.append(
                        {
                            "path": path.relative_to(self.root).as_posix(),
                            "size": stat.st_size,
                            "ext": path.suffix.lower().lstrip("."),
                        }
                    )
                except OSError:
                    continue
        return results

    def file_exists(self, relative_path: str) -> bool:
        try:
            target = self._safe_resolve(relative_path)
            return target.exists() and target.is_file()
        except Exception:
            return False

    def find_similar_paths(self, query_path: str, limit: int = 5) -> list[str]:
        """Suggest matching relative paths when an agent passes a basename instead of a full path."""
        needle = query_path.strip().replace("\\", "/").lstrip("/").lower()
        if not needle:
            return []
        matches = [
            str(f["path"])
            for f in self.list_files(max_files=500)
            if str(f["path"]).lower().endswith(f"/{needle}") or needle in str(f["path"]).lower()
        ]
        return matches[:limit]

    def read_file(self, relative_path: str, max_chars: int = 120_000) -> str:
        target = self._safe_resolve(relative_path)
        if not target.exists() or not target.is_file():
            return ""
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            return text[:max_chars] + "\n\n... [truncated]"
        return text

    def search_in_files(self, query: str, max_matches: int = 40) -> list[dict[str, str | int]]:
        """Case-insensitive text search across project files for cross-module contract verification."""
        if not self.root or not self.root.exists() or not query.strip():
            return []
        needle = query.strip().lower()
        matches: list[dict[str, str | int]] = []
        for f in self.list_files(max_files=500):
            rel = str(f["path"])
            try:
                text = self.read_file(rel, max_chars=200_000)
            except Exception:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    matches.append({"path": rel, "line": lineno, "text": line.strip()[:220]})
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def tree_summary(self, max_files: int = 200) -> str:
        files = self.list_files(max_files=max_files)
        if not files:
            return "(empty project folder)"
        return "\n".join(f"- {f['path']} ({f['size']} bytes)" for f in files)


def compute_unified_diff(
    before: str,
    after: str,
    from_label: str = "Previous Iteration",
    to_label: str = "Revised Iteration",
) -> str:
    """Generate a clean unified diff string between two text versions."""
    lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=from_label,
            tofile=to_label,
            n=3,
        )
    )
    return "".join(lines)
