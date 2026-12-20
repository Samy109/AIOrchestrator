"""Desktop entrypoint for AI Orchestrator Studio (Native Windows App)."""
from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path


def _ensure_stdio() -> None:
    """When launched via pythonw.exe (no console), sys.stdout/stderr are None.
    Uvicorn/NiceGUI expect valid streams with .isatty(), so redirect to a log file."""
    if sys.stdout is None or sys.stderr is None:
        log_dir = Path(__file__).resolve().parent / "data"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "studio.log", "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file


def main() -> None:
    multiprocessing.freeze_support()
    _ensure_stdio()
    from ui.app import run_studio

    run_studio(reload=False)


if __name__ in {"__main__", "__mp_main__"}:
    main()
