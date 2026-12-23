"""Project folder access for agents: safe paths, encoding-preserving edits, search, and commands."""
from __future__ import annotations

import ast
import asyncio
import difflib
import json
import locale
import os
import platform
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from .context import clip_middle
from .safety import CONTROL_FILES, command_problem, without_secrets, write_problem
from .storage import replace_with_retry

_ENV_CACHE_TTL_SEC = 600.0
_env_cache: Optional[tuple[float, str, str]] = None  # (timestamp, PATH, summary)

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".idea", ".vscode", ".gradle",
    ".next", ".nuxt", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".cache",
}
# Generic names that are only build output when a matching build file sits beside them
_BUILD_DIRS: dict[str, tuple[str, ...]] = {
    "target": ("pom.xml", "Cargo.toml"),
    "build": ("build.gradle", "build.gradle.kts"),
    "bin": (".csproj", ".fsproj"),
    "obj": (".csproj", ".fsproj"),
    "dist": ("package.json", "pyproject.toml", "setup.py"),
}
_SCRATCH_LOGS = {
    "tc.log", "t.log", "compile.log", "test.log", "tests.log", "build.log", "mvn.log", "out.log",
    "err.log", "stderr.log", "stdout.log", "tmp.log", "temp.log", "output.log",
}
_MAX_TEXT_BYTES = 2_000_000
_GUARDS_DIR = Path(__file__).with_name("guards")
SCRIPT_LANGUAGES = ("python", "powershell") if os.name == "nt" else ("python",)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _build_fresh_env() -> dict[str, str]:
    """Return a copy of os.environ with Windows Machine+User registry PATH/toolchain vars merged in."""
    env = without_secrets(dict(os.environ))
    if os.name != "nt":
        return env
    try:
        import winreg

        def _read_reg_val(root: int, subkey: str, name: str) -> str:
            try:
                with winreg.OpenKey(root, subkey) as k:
                    val, _ = winreg.QueryValueEx(k, name)
                    return str(val).strip()
            except OSError:
                return ""

        sys_key = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
        usr_key = r"Environment"

        # Refresh key toolchain home variables (User overrides Machine)
        for var in ("JAVA_HOME", "MAVEN_HOME", "M2_HOME", "GRADLE_HOME", "GOPATH", "CARGO_HOME"):
            val = _read_reg_val(winreg.HKEY_CURRENT_USER, usr_key, var) or _read_reg_val(
                winreg.HKEY_LOCAL_MACHINE, sys_key, var
            )
            if val:
                env[var] = os.path.expandvars(val)

        sys_path = _read_reg_val(winreg.HKEY_LOCAL_MACHINE, sys_key, "Path")
        usr_path = _read_reg_val(winreg.HKEY_CURRENT_USER, usr_key, "Path")
        cur_path = env.get("PATH") or env.get("Path") or ""

        # Expand %VAR% using our refreshed env dict
        def _expand(p: str) -> str:
            for k, v in env.items():
                if f"%{k}%" in p:
                    p = p.replace(f"%{k}%", v)
            return os.path.expandvars(p)

        seen: set[str] = set()
        merged: list[str] = []
        for raw_block in (cur_path, sys_path, usr_path):
            for entry in _expand(raw_block).split(";"):
                cleaned = entry.strip().strip('"')
                if not cleaned:
                    continue
                norm = cleaned.rstrip("\\").lower()
                if norm not in seen:
                    seen.add(norm)
                    merged.append(cleaned)
        env["PATH"] = ";".join(merged)
    except Exception:
        pass
    return env


# Accident guards, not a sandbox: they stop classic destructive or endless commands, nothing more.
_AT_COMMAND = r"(?:^|[&|;(]\s*)"
_DRIVE_ROOT = r"[\"']?[a-z]:(?:\\|/)?\*?[\"']?(?=\s|$|[&|;])"
_BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), reason)
    for pattern, reason in (
        (r"\brm\s+(?:-\S+\s+)+[\"']?(?:/|~|/\*|~/|~/\*)[\"']?(?=\s|$|[&|;])", "deletion of the root or home folder"),
        (_AT_COMMAND + r"format(?:\.com)?\s+[a-z]:", "drive format"),
        (_AT_COMMAND + r"(?:shutdown|restart-computer|stop-computer|reboot)\b", "machine shutdown"),
        (_AT_COMMAND + r"(?:del|erase|rd|rmdir)\b[^&|;\n]*\s" + _DRIVE_ROOT, "whole-drive deletion"),
        (r"\bdir\b(?=[^&|;\n]*/s\b)[^&|;\n]*\s[\"']?[a-z]:[\\/]", "recursive 'dir /s' scan outside the project"),
        (r"\bwhere\b[^&|;\n]*/r\s+[\"']?[a-z]:[\\/]", "recursive 'where /r' scan outside the project"),
        (
            r"\b(?:get-childitem|gci|ls)\b(?=[^&|;\n]*-r(?:ecurse)?\b)[^&|;\n]*\s[\"']?[a-z]:[\\/]",
            "recursive PowerShell scan outside the project",
        ),
        (r"\bfind\s+(?:/|~)(?=\s|$)", "root/home recursive 'find' scan"),
    )
)


def blocked_reason(command: str, root: Path) -> str:
    """Why a command must not run, or '' if it may. Pure: never executes anything."""
    # Absolute paths inside the project are fine, so hide them from the scan guards
    scanned = command
    for form in (str(root), root.as_posix()):
        scanned = re.sub(re.escape(form) + r"(?=[\\/\s\"']|$)", ".", scanned, flags=re.IGNORECASE)
    for pattern, reason in _BLOCKED_PATTERNS:
        if pattern.search(scanned if "outside the project" in reason else command):
            return reason
    return ""


def _probe_tool_version(exe: str, args: list[str], env: dict[str, str]) -> Optional[str]:
    """Return a concise single-line version string for an executable on PATH, or None."""
    path = shutil.which(exe, path=env.get("PATH"))
    if not path:
        return None
    try:
        completed = subprocess.run(
            [path, *args],
            capture_output=True,
            text=True,
            timeout=2.5,
            env=env,
            stdin=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
        )
        raw = (completed.stdout or "").strip() or (completed.stderr or "").strip()
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
        return first_line[:120] if first_line else f"available ({path})"
    except Exception:
        return f"available ({path})"


def detect_host_environment(force_refresh: bool = False) -> str:
    """Describe OS, shell and installed toolchains. Probes run in parallel and are cached until
    PATH changes or ten minutes pass."""
    global _env_cache
    now = time.monotonic()
    env = _build_fresh_env()
    search_path = env.get("PATH") or ""
    if _env_cache and not force_refresh:
        cached_at, cached_path, summary = _env_cache
        if cached_path == search_path and now - cached_at < _ENV_CACHE_TTL_SEC:
            return summary

    sys_name = platform.system() or os.name
    sys_rel = platform.release()
    is_win = os.name == "nt"
    shell_desc = (
        "Windows cmd.exe (use Windows cmd syntax: `where`, `dir`, `&`; "
        "do NOT use POSIX commands like `which`, `tail`, `head`, `grep`, or `ls`)"
        if is_win
        else "/bin/sh (POSIX shell)"
    )

    probes: list[tuple[str, str, list[str]]] = [
        ("java", "java", ["-version"]),
        ("javac", "javac", ["-version"]),
        ("mvn", "mvn", ["-v"]),
        ("gradle", "gradle", ["-v"]),
        ("python", "python" if shutil.which("python", path=search_path) else "python3", ["--version"]),
        ("node", "node", ["-v"]),
        ("npm", "npm", ["-v"]),
        ("dotnet", "dotnet", ["--version"]),
        ("cargo", "cargo", ["--version"]),
        ("go", "go", ["version"]),
        ("git", "git", ["--version"]),
    ]

    with ThreadPoolExecutor(max_workers=len(probes)) as pool:
        versions = list(pool.map(lambda p: _probe_tool_version(p[1], p[2], env), probes))
    installed = [f"- `{label}`: {ver}" for (label, _, _), ver in zip(probes, versions) if ver]
    missing = [label for (label, _, _), ver in zip(probes, versions) if not ver]

    java_home = env.get("JAVA_HOME", "").strip()
    lines = [
        f"- **OS**: {sys_name} {sys_rel}".strip(),
        f"- **Shell (`run_command`)**: {shell_desc}",
    ]
    if java_home:
        lines.append(f"- **`JAVA_HOME`**: `{java_home}`")
    lines.append("- **Installed on PATH**:")
    lines.extend(f"  {item}" for item in installed or ["- (none detected)"])
    if missing:
        lines.append(f"- **NOT on PATH**: {', '.join(f'`{m}`' for m in missing)}")

    summary = "\n".join(lines)
    _env_cache = (now, search_path, summary)
    return summary


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Force-terminate a subprocess and all of its children (especially cmd.exe trees on Windows)."""
    if proc.returncode is not None:
        return
    if os.name == "nt" and proc.pid:
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=_NO_WINDOW,
            )
            await asyncio.wait_for(killer.communicate(), timeout=5.0)
        except Exception:
            pass
    elif proc.pid:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            pass
    if proc.returncode is None:
        try:
            proc.kill()
        except Exception:
            pass


class _OutputTail:
    """Bounded capture of a stream: keeps the head and the tail, however much is printed."""

    def __init__(self, limit: int) -> None:
        self._head_limit = limit
        self._tail_limit = limit * 3
        self._head = bytearray()
        self._tail = bytearray()
        self._dropped = False

    def feed(self, data: bytes) -> None:
        room = self._head_limit - len(self._head)
        if room > 0:
            self._head += data[:room]
            data = data[room:]
        self._tail += data
        if len(self._tail) > self._tail_limit * 2:
            del self._tail[: -self._tail_limit]
            self._dropped = True

    def text(self) -> str:
        gap = b"\n... [output dropped] ...\n" if self._dropped else b""
        raw = bytes(self._head) + gap + bytes(self._tail)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # A cut inside a multi-byte character is not a reason to switch code pages
            text = raw.decode("utf-8" if self._dropped else locale.getpreferredencoding(False), errors="replace")
        return _ANSI_RE.sub("", text.replace("\r\n", "\n"))


@dataclass
class TextFile:
    """Decoded file plus what is needed to write it back unchanged. `text` always uses \\n."""

    text: str
    encoding: str = "utf-8"
    newline: str = "\n"

    @classmethod
    def decode(cls, raw: bytes) -> "TextFile":
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        elif raw.startswith(b"\xef\xbb\xbf"):
            encoding = "utf-8-sig"
        elif b"\0" in raw[:8192]:
            raise ValueError("Binary file; it cannot be read or edited as text.")
        else:
            encoding = "utf-8"
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            encoding = "latin-1"  # Round-trips every byte
            text = raw.decode(encoding)
        crlf = text.count("\r\n")
        newline = "\r\n" if crlf and crlf * 2 >= text.count("\n") else "\n"
        return cls(text.replace("\r\n", "\n"), encoding, newline)

    def encode(self) -> bytes:
        text = self.text.replace("\r\n", "\n")
        if self.newline != "\n":
            text = text.replace("\n", self.newline)
        try:
            return text.encode(self.encoding)
        except UnicodeEncodeError:
            return text.encode("utf-8")


class EditError(ValueError):
    """An edit could not be applied; the message tells the model how to fix its call."""


_LINE_PREFIX_RE = re.compile(r"^\s*\d+: ?")


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _reindent(replacement: str, target_line: str, actual_line: str) -> str:
    """Shift replacement by the indentation difference between what was asked for and what is there."""
    want, have = _indent(target_line), _indent(actual_line)
    if want == have:
        return replacement
    out = []
    for line in replacement.split("\n"):
        if line.strip() and line.startswith(want):
            line = have + line[len(want):]
        out.append(line)
    return "\n".join(out)


def apply_edit(text: str, target: str, replacement: str, replace_all: bool = False) -> tuple[str, int]:
    """Replace target in text. Falls back to matches that differ only in copied line-number prefixes,
    trailing whitespace or indentation, but never guesses between several candidates."""
    target = target.replace("\r\n", "\n")
    replacement = replacement.replace("\r\n", "\n")
    if not target.strip():
        raise EditError("'target' must contain the existing text to replace.")
    if target == replacement:
        raise EditError("'target' and 'replacement' are identical, so nothing would change.")

    count = text.count(target)
    if count == 0:
        t_lines = target.split("\n")
        if all(_LINE_PREFIX_RE.match(ln) for ln in t_lines if ln.strip()):
            target = "\n".join(_LINE_PREFIX_RE.sub("", ln) for ln in t_lines)
            r_lines = replacement.split("\n")
            if all(_LINE_PREFIX_RE.match(ln) for ln in r_lines if ln.strip()):
                replacement = "\n".join(_LINE_PREFIX_RE.sub("", ln) for ln in r_lines)
            count = text.count(target)
    if count == 1 or (count > 1 and replace_all):
        return text.replace(target, replacement), count
    if count > 1:
        lines_at = [text.count("\n", 0, m.start()) + 1 for m in re.finditer(re.escape(target), text)]
        raise EditError(
            f"'target' matches {count} places (lines {', '.join(map(str, lines_at[:10]))}). Include more "
            "surrounding lines so it is unique, or set replace_all=true."
        )

    lines = text.split("\n")
    wanted = target.strip("\n").split("\n")
    size = len(wanted)
    for normalize in (str.rstrip, str.strip):
        key = [normalize(ln) for ln in wanted]
        have = [normalize(ln) for ln in lines]
        hits = [i for i in range(len(lines) - size + 1) if have[i : i + size] == key]
        if len(hits) == 1:
            at = hits[0]
            anchor = next(i for i, ln in enumerate(wanted) if ln.strip())
            new = _reindent(replacement.strip("\n"), wanted[anchor], lines[at + anchor])
            lines[at : at + size] = new.split("\n") if new else []
            return "\n".join(lines), 1
        if hits:
            raise EditError(
                f"'target' matches lines {', '.join(str(h + 1) for h in hits[:10])} when whitespace is ignored. "
                "Copy the exact text with more surrounding lines."
            )

    raise EditError("Target text not found." + _closest_region(lines, wanted))


def _closest_region(lines: list[str], wanted: list[str]) -> str:
    """Show the lines most similar to a failed target, so the next attempt can copy them exactly."""
    probe = max((ln.strip() for ln in wanted), key=len)
    offset = next(i for i, ln in enumerate(wanted) if ln.strip() == probe)
    best = difflib.get_close_matches(probe, {ln.strip() for ln in lines[:5000] if ln.strip()}, n=1, cutoff=0.6)
    if not best:
        return " Call read_file to see the current contents."
    at = next(i for i, ln in enumerate(lines) if ln.strip() == best[0])
    start = max(0, at - offset)
    region = lines[start : start + min(len(wanted), 25)]
    return f" The closest existing text is at line {start + 1}:\n" + "\n".join(region)


def check_syntax(path: str, text: str) -> str:
    """Return a one-line syntax error for file types that are cheap to parse, else ''."""
    ext = path.rsplit(".", 1)[-1].lower()
    try:
        if ext == "py":
            ast.parse(text)
        elif ext == "json" and not re.search(r"(?:tsconfig|jsconfig|\.vscode|\.eslintrc)", path) and text.strip():
            json.loads(text)
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"
    except json.JSONDecodeError as exc:
        return f"Invalid JSON at line {exc.lineno}: {exc.msg}"
    except (ValueError, RecursionError):
        pass
    return ""


class WorkspaceManager:
    """Reads and writes project files inside one folder.

    While `persist` is off (disk writes disabled, or no folder chosen) writes are staged in memory and
    every read sees them, so agents behave the same either way."""

    def __init__(self, root_folder: str = "") -> None:
        self.user_text = ""  # What the user asked for by name is exempt from some safety rules
        self.root: Optional[Path] = Path(root_folder).resolve() if root_folder else None
        self.write_enabled = True
        self.staged: dict[str, str] = {}
        self._signature_cache: dict[str, tuple[int, int, str]] = {}

    @property
    def persist(self) -> bool:
        return self.write_enabled and self.root is not None

    def set_folder(self, folder: str, create_if_missing: bool = False) -> Path:
        p = Path(folder).expanduser().resolve()
        if create_if_missing:
            p.mkdir(parents=True, exist_ok=True)
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Project folder does not exist: {p}")
        if p != self.root:
            self.staged.clear()
            self._signature_cache.clear()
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

    def normalize(self, path: str) -> str:
        """Canonical project-relative posix path. Raises ValueError if it leaves the project."""
        if self.root:
            target = self._safe_resolve(path)
            if target == self.root:
                raise ValueError("Path must name a file inside the project folder.")
            return target.relative_to(self.root).as_posix()
        clean = posixpath.normpath(path.strip().replace("\\", "/").lstrip("/"))
        if clean in ("", ".") or clean.startswith("..") or ":" in clean:
            raise ValueError(f"Invalid project path: {path!r}")
        return clean

    def _check_write(self, rel: str, content: str) -> None:
        try:
            previous = self.load_text(rel).text
        except (OSError, ValueError):
            previous = ""
        if problem := write_problem(rel, content, previous, self.user_text):
            raise ValueError(f"Blocked: {problem}")

    @staticmethod
    def _atomic_write(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_bytes(data)
        if os.name != "nt" and target.exists():
            shutil.copymode(target, tmp)
        replace_with_retry(tmp, target)

    def load_text(self, relative_path: str) -> TextFile:
        rel = self.normalize(relative_path)
        if rel in self.staged:
            return TextFile(self.staged[rel])
        if not self.root or not (target := self._safe_resolve(rel)).is_file():
            raise FileNotFoundError(f"File not found: {relative_path}")
        return TextFile.decode(target.read_bytes())

    def write_text(self, relative_path: str, content: str) -> str:
        """Write (or stage) a file and return its normalized path. Existing newline style is kept."""
        rel = self.normalize(relative_path)
        self._check_write(rel, content)
        newline = "\r\n" if rel.lower().endswith((".bat", ".cmd")) else "\n"
        encoding = "utf-8"
        if self.persist:
            target = self._safe_resolve(rel)
            if target.is_dir():
                raise IsADirectoryError(f"'{rel}' is a folder, not a file.")
            if target.is_file():
                try:
                    current = TextFile.decode(target.read_bytes())
                    newline = current.newline
                    if current.encoding != "latin-1":
                        encoding = current.encoding
                except ValueError:
                    pass
            self._atomic_write(target, TextFile(content, encoding, newline).encode())
            self.staged.pop(rel, None)
        else:
            self.staged[rel] = content.replace("\r\n", "\n")
        return rel

    def edit_file(
        self, relative_path: str, target_text: str, replacement_text: str, replace_all: bool = False
    ) -> tuple[str, int]:
        """Edit an existing file in place, preserving its encoding and line endings."""
        rel = self.normalize(relative_path)
        current = self.load_text(rel)
        updated, count = apply_edit(current.text, target_text, replacement_text, replace_all)
        self._check_write(rel, updated)
        if self.persist:
            current.text = updated
            self._atomic_write(self._safe_resolve(rel), current.encode())
        else:
            self.staged[rel] = updated
        return updated, count

    def _walk(self) -> Iterator[tuple[str, int]]:
        """Yield (relative path, size), pruning dependency and build folders before descending."""
        seen: set[str] = set()
        if self.root and self.root.is_dir():
            base = str(self.root)
            for folder, dirs, names in os.walk(base):
                dirs[:] = sorted(
                    d for d in dirs
                    if d not in _SKIP_DIRS
                    and not (d in _BUILD_DIRS and any(n.endswith(_BUILD_DIRS[d]) for n in names))
                )
                prefix = os.path.relpath(folder, base).replace("\\", "/")
                for name in sorted(names):
                    rel = name if prefix == "." else f"{prefix}/{name}"
                    try:
                        size = os.stat(os.path.join(folder, name)).st_size
                    except OSError:
                        continue
                    if rel in self.staged:
                        size = len(self.staged[rel])
                        seen.add(rel)
                    yield rel, size
        for rel, text in sorted(self.staged.items()):
            if rel not in seen:
                yield rel, len(text)

    def list_files(self, max_files: int = 500) -> list[dict[str, Any]]:
        """List project files (skipping VCS, dependency and build folders)."""
        results: list[dict[str, Any]] = []
        for rel, size in self._walk():
            if len(results) >= max_files:
                break
            results.append({"path": rel, "size": size, "ext": Path(rel).suffix.lower().lstrip(".")})
        return results

    def file_exists(self, relative_path: str) -> bool:
        try:
            rel = self.normalize(relative_path)
            return rel in self.staged or (self.root is not None and (self.root / rel).is_file())
        except (ValueError, OSError):
            return False

    def find_similar_paths(self, query_path: str, limit: int = 5) -> list[str]:
        """Suggest matching relative paths when an agent passes a basename instead of a full path."""
        needle = query_path.strip().replace("\\", "/").lstrip("/").lower()
        if not needle:
            return []
        name = needle.rsplit("/", 1)[-1]
        paths = [rel for rel, _ in self._walk()]
        matches = [p for p in paths if p.lower().rsplit("/", 1)[-1] == name]
        matches += [p for p in paths if p not in matches and needle in p.lower()]
        return matches[:limit]

    def read_file(self, relative_path: str, max_chars: int = 120_000) -> str:
        """Plain text for previews; '' when missing."""
        try:
            text = self.load_text(relative_path).text
        except FileNotFoundError:
            return ""
        except ValueError as exc:
            return f"[{exc}]"
        return text if len(text) <= max_chars else text[:max_chars] + "\n\n... [truncated]"

    def read_numbered(
        self,
        relative_path: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        max_chars: int = 60_000,
    ) -> str:
        """Line-numbered text for agents. Oversized reads stop at a line and say where to continue."""
        lines = self.load_text(relative_path).text.splitlines()
        total = len(lines)
        if total == 0:
            return "(empty file)"
        start = max(1, start_line or 1)
        end = min(total, end_line or total)
        if start > total:
            raise ValueError(f"start_line {start} is past the end: the file has {total} lines.")
        if end < start:
            raise ValueError(f"end_line {end} is before start_line {start}.")
        out: list[str] = []
        used = 0
        last = start - 1
        for number in range(start, end + 1):
            row = f"{number}: {lines[number - 1]}"
            if out and used + len(row) > max_chars:
                break
            out.append(row[:max_chars])
            used += len(row) + 1
            last = number
        header = f"(lines {start}-{last} of {total})"
        if last < end:
            header += f" Output limit reached; continue with start_line={last + 1}."
        return header + "\n" + "\n".join(out)

    def search_in_files(self, query: str, max_matches: int = 40) -> list[str]:
        """Case-insensitive text search returning 'path:line: text' rows."""
        needle = query.strip().lower()
        if not needle:
            return []
        matches: list[str] = []
        for rel, size in self._walk():
            if size > _MAX_TEXT_BYTES:
                continue
            try:
                text = self.load_text(rel).text
            except (ValueError, OSError):
                continue
            if needle not in text.lower():
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    matches.append(f"{rel}:{lineno}: {line.strip()[:220]}")
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def _scratch_logs(self) -> dict[str, int]:
        """Root-level throwaway log names mapped to mtime."""
        found: dict[str, int] = {}
        if self.root:
            for child in self.root.iterdir():
                if child.name.lower() in _SCRATCH_LOGS and child.is_file():
                    found[child.name] = child.stat().st_mtime_ns
        return found

    def _absorb_new_scratch_logs(self, before: dict[str, int]) -> str:
        """Delete throwaway logs a command just created and return their text, since the redirect hid it
        from stdout. Files that existed beforehand belong to the user and are never touched."""
        collected: list[str] = []
        for name in self._scratch_logs():
            if name in before:
                continue
            path = self._safe_resolve(name)
            try:
                text = path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
                path.unlink()
            except OSError:
                continue
            collected.append(f"[contents of {name}, now removed]\n{text}")
        return "\n".join(collected)

    def tree_summary(self, max_files: int = 200, max_chars: int = 12_000) -> str:
        rows: list[str] = []
        used = total = 0
        for rel, size in self._walk():
            total += 1
            row = f"- {rel} ({size} bytes)"
            if len(rows) < max_files and used + len(row) <= max_chars:
                rows.append(row)
                used += len(row) + 1
        if not rows:
            return "(empty project folder)"
        if total > len(rows):
            rows.append(f"- ... and {total - len(rows)} more file(s)")
        return "\n".join(rows)

    def build_api_index(self, max_chars: int = 14_000) -> str:
        """Compact cheat-sheet of public signatures, so agents know exact APIs without spending turns
        reading files. Per-file results are cached by mtime and size."""
        sections: list[str] = []
        used = 0
        for rel, size in self._walk():
            ext = rel.rsplit(".", 1)[-1].lower()
            if ext not in CODE_EXTENSIONS or size > _MAX_TEXT_BYTES or _TEST_PATH_RE.search(rel):
                continue
            try:
                block = self._signatures(rel, ext, size)
            except (ValueError, OSError):
                continue
            if not block:
                continue
            if used + len(block) > max_chars:
                sections.append("... [API index capped; use search_in_files or read_file for more]")
                break
            sections.append(block)
            used += len(block) + 2
        return "\n\n".join(sections)

    def _signatures(self, rel: str, ext: str, size: int) -> str:
        stamp = 0
        if rel not in self.staged and self.root:
            stamp = os.stat(self.root / rel).st_mtime_ns
            cached = self._signature_cache.get(rel)
            if cached and cached[:2] == (stamp, size):
                return cached[2]
        header, sigs = extract_signatures(self.load_text(rel).text, ext)
        block = f"### {rel}{header}\n" + "\n".join(sigs[:35]) if sigs else ""
        if stamp:
            self._signature_cache[rel] = (stamp, size, block)
        return block

    async def run_command(
        self,
        command: str,
        timeout_sec: int = 120,
        max_output_chars: int = 14_000,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> dict[str, Any]:
        """Run a shell command in the project folder with a timeout, cancellation and bounded output.

        Output printed before a timeout is preserved. stdin is closed so prompts fail instead of hanging."""
        if not self.root or not self.root.exists():
            raise RuntimeError("No project folder selected.")
        cmd = command.strip()
        if not cmd:
            raise ValueError("Empty command.")
        if reason := blocked_reason(cmd, self.root):
            raise ValueError(f"Blocked {reason}. Only run commands that work inside the project folder.")
        if reason := command_problem(cmd, self.root, self.user_text):
            raise ValueError(f"Blocked: {reason}.")
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")

        logs_before = self._scratch_logs()
        res = await self._run_process(cmd, "", _build_fresh_env(), timeout_sec, max_output_chars, cancel_event)
        if absorbed := self._absorb_new_scratch_logs(logs_before):
            res["stdout"] = clip_middle(f"{res['stdout']}\n{absorbed}".strip(), max_output_chars)
        return {"command": cmd, **res}

    async def run_script(
        self,
        language: str,
        code: str,
        timeout_sec: int = 120,
        max_output_chars: int = 14_000,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> dict[str, Any]:
        """Run inline code that may only work with files inside the project folder. See orchestrator/guards."""
        if not self.root or not self.root.exists():
            raise RuntimeError("No project folder selected.")
        if language not in SCRIPT_LANGUAGES:
            raise ValueError(f"Scripts can be written in: {', '.join(SCRIPT_LANGUAGES)}.")
        if not code.strip():
            raise ValueError("Empty script.")
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")
        env = _build_fresh_env()
        with tempfile.TemporaryDirectory(prefix="orchestrator_", ignore_cleanup_errors=True) as temp:
            env.update(TEMP=temp, TMP=temp, TMPDIR=temp)
            if language == "python":  # The base interpreter, so scripts cannot see this app's own packages
                python = str(Path(sys.base_prefix) / "python.exe") if os.name == "nt" else sys._base_executable
                args = [python, "-I", "-X", "utf8", str(_GUARDS_DIR / "python_guard.py"), str(self.root), temp]
            else:
                system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
                args = [str(system / "WindowsPowerShell" / "v1.0" / "powershell.exe"), "-NoProfile", "-NonInteractive"]
                args += ["-ExecutionPolicy", "Bypass", "-File", str(_GUARDS_DIR / "powershell_guard.ps1"), str(self.root)]
            res = await self._run_process(
                [*args, CONTROL_FILES], code, env, timeout_sec, max_output_chars, cancel_event
            )
        return {"command": f"{language} script", **res}

    async def _run_process(
        self,
        command: str | list[str],
        stdin: str,
        env: dict[str, str],
        timeout_sec: int,
        max_output_chars: int,
        cancel_event: Optional[asyncio.Event],
    ) -> dict[str, Any]:
        """Run a shell command, or a program given as a list, and return its exit code and bounded output."""
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("NO_COLOR", "1")
        platform_args: dict[str, Any] = (
            {"creationflags": _NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        )
        start = time.perf_counter()
        platform_args |= {"cwd": str(self.root), "env": env}
        platform_args |= {"stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE}
        if isinstance(command, str):
            proc = await asyncio.create_subprocess_shell(command, stdin=asyncio.subprocess.DEVNULL, **platform_args)
        else:
            proc = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE, **platform_args)
            proc.stdin.write(stdin.encode("utf-8", "replace"))
            proc.stdin.close()
        out, err = _OutputTail(max_output_chars), _OutputTail(max_output_chars)

        async def pump(stream: Any, sink: _OutputTail) -> None:
            while data := await stream.read(65_536):
                sink.feed(data)

        readers = [asyncio.create_task(pump(proc.stdout, out)), asyncio.create_task(pump(proc.stderr, err))]
        exited = asyncio.create_task(proc.wait())
        waiting: set[asyncio.Task[Any]] = {exited}
        if cancel_event is not None:
            waiting.add(asyncio.create_task(cancel_event.wait()))
        timed_out = False
        try:
            done, _ = await asyncio.wait(
                waiting, timeout=max(5, int(timeout_sec)), return_when=asyncio.FIRST_COMPLETED
            )
            if exited not in done:
                if done:
                    raise asyncio.CancelledError("Run stopped by user")
                timed_out = True
                await _kill_process_tree(proc)
            # A background child may still hold the pipes open, so never wait for EOF indefinitely
            await asyncio.wait(readers, timeout=2.0)
        except asyncio.CancelledError:
            await _kill_process_tree(proc)
            raise
        finally:
            for task in (*waiting, *readers):
                task.cancel()
            await asyncio.gather(*waiting, *readers, return_exceptions=True)

        elapsed = round(time.perf_counter() - start, 2)
        stdout, stderr = out.text(), err.text()
        if timed_out:
            stderr = f"{stderr}\nCommand timed out after {elapsed}s and was terminated.".strip()
        return {
            "exit_code": -1 if timed_out else int(proc.returncode or 0),
            "timed_out": timed_out,
            "elapsed_sec": elapsed,
            "stdout": clip_middle(stdout, max_output_chars),
            "stderr": clip_middle(stderr, max_output_chars // 2),
        }


CODE_EXTENSIONS = {"java", "py", "ts", "tsx", "js", "jsx", "cs", "go", "rs", "kt"}
_TEST_PATH_RE = re.compile(r"(?:^|/)(?:tests?|__tests__)/|(?:^|/)test_[^/]*$|[._]test\.[^/]*$|\.spec\.[^/]*$", re.I)
_TS_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:abstract\s+)?"
    r"(?:class|interface|type|enum|function)\s+\w+[^\n{]*"
    r"|^export\s+const\s+\w+[^\n{]*"
)
_NATIVE_PREFIXES = ("func ", "type ", "pub fn ", "pub async fn ", "pub struct ", "pub enum ", "pub trait ", "impl ")


def extract_signatures(text: str, ext: str) -> tuple[str, list[str]]:
    """Return (header suffix, indented signature lines) for one source file."""
    if ext == "py":
        return "", _python_signatures(text)
    if ext in {"java", "cs", "kt"}:
        return _jvm_signatures(text)
    if ext in {"go", "rs"}:
        rows = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(_NATIVE_PREFIXES)]
    else:
        rows = [ln.strip() for ln in text.splitlines() if _TS_RE.match(ln)]
    return "", [f"  {row.rstrip('{').strip()[:220]}" for row in rows]


def _python_signatures(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return [f"  {ln.strip()[:220]}" for ln in text.splitlines() if re.match(r"\s*(?:async\s+)?(?:def|class)\s", ln)]

    def render(fn: ast.FunctionDef | ast.AsyncFunctionDef, pad: str) -> str:
        prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
        returns = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
        return f"{pad}{prefix} {fn.name}({ast.unparse(fn.args)}){returns}"[:260]

    sigs: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                sigs.append(render(node, "  "))
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            sigs.append(f"  class {node.name}({bases})" if bases else f"  class {node.name}")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == "__init__" or not item.name.startswith("_"):
                        sigs.append(render(item, "    "))
                elif isinstance(item, ast.AnnAssign):
                    sigs.append(f"    {ast.unparse(item.target)}: {ast.unparse(item.annotation)}"[:160])
    return sigs


def _jvm_signatures(text: str) -> tuple[str, list[str]]:
    lines = [ln.strip() for ln in text.splitlines()]
    comment = ("//", "/*", "*")
    header = ""
    sigs: list[str] = []
    i = 0
    expect_constants = False
    while i < len(lines):
        ln = lines[i]
        i += 1
        if not ln or ln.startswith((*comment, "@")):
            continue
        if ln.startswith("package "):
            header = f" ({ln})"
            continue
        if expect_constants:
            expect_constants = False
            joined = ln
            while not re.search(r"[;}]", joined) and i < len(lines) and len(joined) < 600:
                if not lines[i].startswith(comment):
                    joined += " " + lines[i]
                i += 1
            if constants := re.split(r"[;}]", joined)[0].strip():
                sigs.append(f"  // constants: {constants[:240]}")
            continue
        if not ln.startswith(("public ", "interface ", "enum ", "record ")) or ln.endswith(";") or "=" in ln.split("(")[0]:
            continue
        joined = ln
        while joined.count("(") > joined.count(")") and i < len(lines) and len(joined) < 800:
            if not lines[i].startswith(comment):
                joined += " " + lines[i]
            i += 1
        expect_constants = " enum " in f" {joined} " and "}" not in joined
        joined = re.sub(r"\s+", " ", joined).rstrip("{").strip()
        if len(joined) <= 360:
            sigs.append(f"  {joined}")
    return header, sigs


def compute_unified_diff(
    before: str,
    after: str,
    from_label: str = "Previous Iteration",
    to_label: str = "Revised Iteration",
) -> str:
    """Generate a clean unified diff string between two text versions."""
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(), after.splitlines(), fromfile=from_label, tofile=to_label, n=3, lineterm=""
        )
    )
