"""Local JSON persistence for orchestrator settings, presets, and run history."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from .models import OrchestratorConfig, RunState

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CONFIG_FILE = DATA_DIR / "config.json"
RUNS_DIR = DATA_DIR / "runs"

log = logging.getLogger(__name__)


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> OrchestratorConfig:
    _ensure_dirs()
    if not CONFIG_FILE.exists():
        cfg = OrchestratorConfig()
        save_config(cfg)
        return cfg
    try:
        raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return OrchestratorConfig.model_validate(raw)
    except Exception:
        # Keep the unreadable file: the next save would otherwise destroy the user's settings
        backup = CONFIG_FILE.with_suffix(".json.bad")
        log.exception("Unreadable config; backing it up to %s", backup)
        try:
            os.replace(CONFIG_FILE, backup)
        except OSError:
            pass
        return OrchestratorConfig()


def replace_with_retry(tmp: Path, target: Path) -> None:
    """os.replace, retried briefly: on Windows an antivirus or editor can hold the target open."""
    for attempt in range(6):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 5:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.02 * 2**attempt)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically via a sibling temp file + os.replace to prevent truncated JSON."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    replace_with_retry(tmp, path)


def save_config(config: OrchestratorConfig) -> None:
    _ensure_dirs()
    _atomic_write_text(CONFIG_FILE, config.model_dump_json(indent=2))


def add_recent_folder(config: OrchestratorConfig, folder: str) -> None:
    norm = str(Path(folder).resolve())
    config.last_project_folder = norm
    recents = [f for f in config.recent_folders if f.lower() != norm.lower()]
    recents.insert(0, norm)
    config.recent_folders = recents[:10]
    save_config(config)


def save_run(state: RunState) -> None:
    """Checkpoint a run. A failed save is logged, never allowed to kill the run itself."""
    if not state.run_id:
        return
    try:
        _ensure_dirs()
        _atomic_write_text(RUNS_DIR / f"{state.run_id}.json", state.model_dump_json())
    except OSError:
        log.exception("Could not save run %s", state.run_id)


def load_run(run_id: str) -> Optional[RunState]:
    _ensure_dirs()
    path = RUNS_DIR / f"{run_id}.json"
    if not path.exists():
        return None
    try:
        return RunState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        log.exception("Could not load run %s", run_id)
        return None


def list_runs(limit: int = 20) -> list[dict[str, str]]:
    _ensure_dirs()
    items: list[dict[str, str]] = []
    files = sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[:limit]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            plan = data.get("plan") or {}
            items.append(
                {
                    "run_id": data.get("run_id", p.stem),
                    "title": plan.get("title") or (data.get("prompt", "")[:60] or "Untitled Run"),
                    "status": data.get("status", "idle"),
                    "project_folder": data.get("project_folder", ""),
                    "created_at": data.get("created_at", ""),
                }
            )
        except Exception:
            continue
    return items
