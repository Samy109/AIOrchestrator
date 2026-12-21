"""Safe project folder management, disk file writing, tree inspection, and diffs."""
from __future__ import annotations

import asyncio
import difflib
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from .models import FileArtifact

_ENV_SUMMARY_CACHE: Optional[str] = None
_ENV_CACHE_TS: float = 0.0
_ENV_CACHE_TTL_SEC: float = 60.0


def _build_fresh_env() -> dict[str, str]:
    """Return a copy of os.environ with Windows Machine+User registry PATH/toolchain vars merged in."""
    env = os.environ.copy()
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

_BLOCKED_SCAN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bdir\b[^\n&|;]*\/s\b[^\n&|;]*[a-z]:\\", re.IGNORECASE),
        "whole-drive recursive 'dir /s' scan",
    ),
    (
        re.compile(r"\bdir\b[^\n&|;]*[a-z]:\\[^\n&|;]*\/s\b", re.IGNORECASE),
        "whole-drive recursive 'dir /s' scan",
    ),
    (
        re.compile(r"\bwhere\b[^\n&|;]*\/r\s+[\"\']?[a-z]:\\", re.IGNORECASE),
        "whole-drive recursive 'where /r' scan",
    ),
    (
        re.compile(
            r"\b(?:get-childitem|gci|ls)\b[^\n&|;]*-r(?:ecurse)?\b[^\n&|;]*[a-z]:\\",
            re.IGNORECASE,
        ),
        "whole-drive recursive PowerShell scan",
    ),
    (
        re.compile(r"\bfind\s+(?:/(?:\s|$)|~(?:\s|$))", re.IGNORECASE),
        "root/home recursive 'find' scan",
    ),
)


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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        raw = (completed.stdout or "").strip() or (completed.stderr or "").strip()
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
        return first_line[:120] if first_line else f"available ({path})"
    except Exception:
        return f"available ({path})"


def detect_host_environment(force_refresh: bool = False) -> str:
    """Detect OS, shell, and installed build toolchains (refreshing Windows registry PATH)."""
    global _ENV_SUMMARY_CACHE, _ENV_CACHE_TS
    now = time.monotonic()
    if (
        _ENV_SUMMARY_CACHE is not None
        and not force_refresh
        and (now - _ENV_CACHE_TS) < _ENV_CACHE_TTL_SEC
    ):
        return _ENV_SUMMARY_CACHE

    env = _build_fresh_env()
    search_path = env.get("PATH")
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

    installed: list[str] = []
    missing: list[str] = []
    for label, exe, ver_args in probes:
        ver = _probe_tool_version(exe, ver_args, env)
        if ver:
            installed.append(f"- `{label}`: {ver}")
        else:
            missing.append(label)

    java_home = env.get("JAVA_HOME", "").strip()
    lines = [
        f"- **OS**: {sys_name} {sys_rel}".strip(),
        f"- **Shell (`run_command`)**: {shell_desc}",
    ]
    if java_home:
        lines.append(f"- **`JAVA_HOME`**: `{java_home}`")
    lines.append("- **Installed on PATH**:")
    lines.extend(f"  {item}" for item in installed) if installed else lines.append("  - (none detected)")
    if missing:
        lines.append(f"- **NOT on PATH**: {', '.join(f'`{m}`' for m in missing)}")

    _ENV_SUMMARY_CACHE = "\n".join(lines)
    _ENV_CACHE_TS = now
    return _ENV_SUMMARY_CACHE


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
            )
            await asyncio.wait_for(killer.communicate(), timeout=5.0)
        except Exception:
            pass
    if proc.returncode is None:
        try:
            proc.kill()
        except Exception:
            pass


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

    def edit_file(self, relative_path: str, target_text: str, replacement_text: str) -> tuple[str, int]:
        """Atomically replace exact target_text with replacement_text inside an existing file."""
        target = self._safe_resolve(relative_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {relative_path}")
        if not target_text:
            raise ValueError("'target' must be a non-empty string.")
        original = target.read_text(encoding="utf-8", errors="replace")
        if target_text not in original:
            raise ValueError(
                f"Target snippet not found in '{relative_path}'. Call read_file to verify exact text and whitespace."
            )
        updated = original.replace(target_text, replacement_text, 1)
        self._atomic_write(target, updated)
        return updated, 1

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

    def read_file(
        self,
        relative_path: str,
        max_chars: int = 120_000,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        numbered: bool = False,
    ) -> str:
        target = self._safe_resolve(relative_path)
        if not target.exists() or not target.is_file():
            return ""
        text = target.read_text(encoding="utf-8", errors="replace")
        if start_line is not None or end_line is not None or numbered:
            lines = text.splitlines()
            s = max(1, int(start_line or 1))
            e = min(len(lines), int(end_line or len(lines)))
            sliced = lines[s - 1 : e]
            if numbered:
                text = "\n".join(f"{idx}: {ln}" for idx, ln in enumerate(sliced, start=s))
            else:
                text = "\n".join(sliced)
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

    def cleanup_scratch_logs(self) -> list[str]:
        """Remove stray root-level temporary redirect logs (e.g. tc.log, compile.log, t.log)
        so the project folder stays clean and spotless."""
        if not self.root or not self.root.exists():
            return []
        scratch_names = {
            "tc.log",
            "t.log",
            "compile.log",
            "test.log",
            "tests.log",
            "build.log",
            "mvn.log",
            "out.log",
            "err.log",
            "stderr.log",
            "stdout.log",
            "tmp.log",
            "temp.log",
            "output.log",
        }
        removed: list[str] = []
        for child in self.root.iterdir():
            if child.is_file() and child.name.lower() in scratch_names:
                try:
                    child.unlink()
                    removed.append(child.name)
                except OSError:
                    continue
        return removed

    def tree_summary(self, max_files: int = 200) -> str:
        files = self.list_files(max_files=max_files)
        if not files:
            return "(empty project folder)"
        return "\n".join(f"- {f['path']} ({f['size']} bytes)" for f in files)

    def build_api_index(self, max_files: int = 120, max_chars: int = 14_000) -> str:
        """Build a compact, multi-line-aware cheat-sheet of public types, enum constants,
        constructors, and method signatures across existing source files so agents have exact
        parameter lists on Turn 1 without burning turns reading models."""
        files = self.list_files(max_files=max_files)
        if not files:
            return "(no source files yet)"

        code_exts = {"java", "py", "ts", "tsx", "js", "jsx", "cs", "go", "rs", "kt"}
        py_re = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+\w+[^:]*:")
        ts_re = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:class|interface|type|enum|function)\s+\w+[^\n{]*")

        sections: list[str] = []
        total_len = 0

        for f in files:
            rel = str(f["path"])
            ext = str(f["ext"]).lower()
            if ext not in code_exts or "/test/" in rel or rel.startswith("test"):
                continue
            try:
                text = self.read_file(rel, max_chars=40_000)
            except Exception:
                continue

            sigs: list[str] = []
            pkg_line = ""
            lines = text.splitlines()
            i = 0
            in_enum = False
            enum_constants_captured = False

            while i < len(lines):
                raw_ln = lines[i]
                ln = raw_ln.strip()
                i += 1
                if not ln or ln.startswith(("//", "*", "/*", "#", "@", "return ", "if ", "for ", "while ", "switch ", "new ")):
                    continue
                if ext == "java" and ln.startswith("package "):
                    pkg_line = ln
                    continue

                if ext in {"java", "cs", "kt"}:
                    # Capture enum constants block right after `public enum Foo {`
                    if in_enum and not enum_constants_captured:
                        buf = [ln]
                        while ";" not in buf[-1] and "}" not in buf[-1] and i < len(lines) and len(buf) < 8:
                            nxt = lines[i].strip()
                            i += 1
                            if nxt and not nxt.startswith(("//", "/*", "*")):
                                buf.append(nxt)
                        const_line = re.sub(r"\s+", " ", " ".join(buf)).split(";")[0].rstrip("}").strip()
                        if const_line:
                            sigs.append(f"  // constants: {const_line[:240]}")
                        enum_constants_captured = True
                        continue

                    if (
                        ln.startswith(("public ", "interface ", "enum ", "record "))
                        and not ln.endswith(";")
                        and "=" not in ln.split("(")[0]
                    ):
                        # Join multi-line signatures (e.g. constructors with many params) until `)` or `{`
                        buf = [ln]
                        while (
                            "(" in " ".join(buf)
                            and " ".join(buf).count("(") > " ".join(buf).count(")")
                            and i < len(lines)
                            and len(buf) < 16
                        ):
                            nxt = lines[i].strip()
                            i += 1
                            if nxt and not nxt.startswith(("//", "/*", "*")):
                                buf.append(nxt)
                        joined = re.sub(r"\s+", " ", " ".join(buf)).rstrip("{").strip()
                        if " enum " in f" {joined} ":
                            in_enum = True
                            enum_constants_captured = False
                        if len(joined) <= 360:
                            sigs.append(f"  {joined}")
                elif ext == "py" and py_re.match(raw_ln):
                    sigs.append(f"  {ln[:220]}")
                elif ext in {"ts", "tsx", "js", "jsx"} and ts_re.match(raw_ln):
                    sigs.append(f"  {ln.rstrip('{').strip()[:220]}")
                elif ext in {"go", "rs"} and ln.startswith(("func ", "type ", "pub fn ", "pub struct ", "pub enum ", "pub trait ")):
                    sigs.append(f"  {ln.rstrip('{').strip()[:220]}")

            if sigs:
                header = f"### {rel}" + (f" ({pkg_line})" if pkg_line else "")
                block = header + "\n" + "\n".join(sigs[:35])
                if total_len + len(block) > max_chars:
                    sections.append("... [API index capped; use search_in_files or read_file for more]")
                    break
                sections.append(block)
                total_len += len(block) + 2

        return "\n\n".join(sections) if sections else "(no source symbols indexed yet)"

    async def run_command(
        self,
        command: str,
        timeout_sec: int = 120,
        max_output_chars: int = 14_000,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> dict[str, Any]:
        """Run a build/test command strictly inside the project folder with timeout, cancel, and output cap."""
        if not self.root or not self.root.exists():
            raise RuntimeError("No project folder selected.")
        cmd = command.strip()
        if not cmd:
            raise ValueError("Empty command.")

        low = cmd.lower()
        blocked_patterns = (
            "rm -rf /",
            "rm -rf ~",
            "format ",
            "shutdown",
            "restart-computer",
            "del /s /q c:\\",
            "rd /s /q c:\\",
            "rmdir /s /q c:\\",
        )
        for bad in blocked_patterns:
            if bad in low:
                raise ValueError(f"Blocked unsafe command pattern: '{bad}'")

        for pattern, reason in _BLOCKED_SCAN_PATTERNS:
            if pattern.search(cmd):
                raise ValueError(
                    f"Blocked {reason}. Only run commands inside the project folder; "
                    "use the Host Environment section to see installed tools instead of scanning drives."
                )

        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Run stopped by user")

        start = time.perf_counter()
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(self.root),
            env=_build_fresh_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        out_b = b""
        err_b = b""

        comm_task = asyncio.create_task(proc.communicate())
        cancel_task: Optional[asyncio.Task[bool]] = (
            asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        )
        wait_set: set[asyncio.Task[Any]] = {comm_task}
        if cancel_task is not None:
            wait_set.add(cancel_task)

        try:
            done, _ = await asyncio.wait(
                wait_set,
                timeout=max(5, int(timeout_sec)),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task is not None and cancel_task in done:
                await _kill_process_tree(proc)
                comm_task.cancel()
                try:
                    await asyncio.wait_for(comm_task, timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
                raise asyncio.CancelledError("Run stopped by user")

            if comm_task in done:
                out_b, err_b = comm_task.result()
            else:
                timed_out = True
                await _kill_process_tree(proc)
                try:
                    out_b, err_b = await asyncio.wait_for(comm_task, timeout=5.0)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    comm_task.cancel()
                    out_b, err_b = b"", b""
        except asyncio.CancelledError:
            await _kill_process_tree(proc)
            if not comm_task.done():
                comm_task.cancel()
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except asyncio.CancelledError:
                    pass

        elapsed = round(time.perf_counter() - start, 2)
        stdout = out_b.decode("utf-8", errors="replace")
        stderr = err_b.decode("utf-8", errors="replace")
        if timed_out and not stderr.strip():
            stderr = f"Command timed out after {elapsed}s and was terminated."

        def _clip(text: str, limit: int) -> str:
            if len(text) <= limit:
                return text
            # Bias 75% to the tail where compiler errors and JUnit/pytest failure summaries live
            head = limit // 4
            tail = limit - head
            return text[:head] + "\n... [earlier output truncated] ...\n" + text[-tail:]

        return {
            "command": cmd,
            "cwd": str(self.root),
            "exit_code": -1 if timed_out else int(proc.returncode or 0),
            "timed_out": timed_out,
            "elapsed_sec": elapsed,
            "stdout": _clip(stdout, max_output_chars),
            "stderr": _clip(stderr, max_output_chars // 2),
        }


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
