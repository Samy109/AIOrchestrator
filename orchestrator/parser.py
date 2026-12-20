"""Resilient parsers for structured JSON plans, QA/Review verdicts, and file blocks."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from .models import DesignPlan, DesignTask, FileArtifact, QAVerdict, ReviewVerdict

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
FILE_BLOCK_RE = re.compile(
    r"```file:([^\r\n`]+)\r?\n(.*?)```",
    re.DOTALL,
)
# Also support ```lang:path/to/file.ext as a fallback if a model uses e.g. ```python:app/main.py
ALT_FILE_BLOCK_RE = re.compile(
    r"```([a-zA-Z0-9_+-]+):([^\s`]+)\r?\n(.*?)```",
    re.DOTALL,
)


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the last valid JSON object from fenced blocks or raw text."""
    # 1. Try fenced JSON blocks (prefer last one since models reason first)
    matches = JSON_BLOCK_RE.findall(text)
    for raw in reversed(matches):
        parsed = _try_parse_json(raw)
        if isinstance(parsed, dict):
            return parsed

    # 2. Fallback: find outermost braces from the end
    end_idx = text.rfind("}")
    while end_idx != -1:
        start_idx = text.rfind("{", 0, end_idx)
        # Walk backwards trying candidate opening braces
        candidates = [m.start() for m in re.finditer(r"\{", text[:end_idx])]
        for s in candidates:
            parsed = _try_parse_json(text[s : end_idx + 1])
            if isinstance(parsed, dict):
                return parsed
        end_idx = text.rfind("}", 0, end_idx)
    return None


def _try_parse_json(raw: str) -> Optional[Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw.strip())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def parse_design_plan(text: str, cycle: int = 1) -> DesignPlan:
    data = extract_json_object(text)
    if data and isinstance(data.get("tasks"), list) and len(data["tasks"]) > 0:
        tasks: list[DesignTask] = []
        for idx, raw_t in enumerate(data["tasks"], start=1):
            if not isinstance(raw_t, dict):
                continue
            tid = str(raw_t.get("id") or f"T{idx}")
            title = str(raw_t.get("title") or f"Task {idx}")
            desc = str(raw_t.get("description") or title)
            criteria = [str(c) for c in (raw_t.get("acceptance_criteria") or []) if str(c).strip()]
            files = [str(f).strip() for f in (raw_t.get("target_files") or []) if str(f).strip()]
            tasks.append(
                DesignTask(
                    id=tid,
                    title=title,
                    description=desc,
                    acceptance_criteria=criteria,
                    target_files=files,
                )
            )
        if tasks:
            return DesignPlan(
                title=str(data.get("title") or "Design Plan"),
                summary=str(data.get("summary") or ""),
                architecture=str(data.get("architecture") or ""),
                tasks=tasks,
                cycle=cycle,
            )

    # Graceful fallback if a smaller model didn't emit strict JSON
    return DesignPlan(
        title="Design Plan",
        summary=text[:400].strip(),
        architecture="Generated from Director narrative response.",
        tasks=[
            DesignTask(
                id="T1",
                title="Implement Full Design",
                description=text.strip(),
                acceptance_criteria=[
                    "Directly and completely satisfies the user's request",
                    "Accurate, coherent, and free of placeholders",
                ],
                target_files=[],
            )
        ],
        cycle=cycle,
    )


def parse_qa_verdict(text: str, iteration: int = 1) -> QAVerdict:
    data = extract_json_object(text)
    if data is not None and "passed" in data:
        passed = bool(data.get("passed"))
        score = int(data.get("score", 90 if passed else 55) or 0)
        issues = [str(i) for i in (data.get("issues") or []) if str(i).strip()]
        return QAVerdict(
            passed=passed,
            score=max(0, min(100, score)),
            summary=str(data.get("summary") or ("QA Passed" if passed else "QA Failed")),
            issues=issues,
            fix_instructions=str(data.get("fix_instructions") or ""),
            iteration=iteration,
        )

    # Heuristic fallback
    upper = text.upper()
    passed = ("PASS" in upper) and ("FAIL" not in upper.split("PASS")[0][-40:])
    return QAVerdict(
        passed=passed,
        score=85 if passed else 55,
        summary="Parsed from QA narrative response.",
        issues=[] if passed else ["See QA notes for required improvements."],
        fix_instructions="" if passed else text[-1200:],
        iteration=iteration,
    )


def parse_review_verdict(text: str, cycle: int = 1) -> ReviewVerdict:
    data = extract_json_object(text)
    if data is not None and "approved" in data:
        approved = bool(data.get("approved"))
        score = int(data.get("score", 92 if approved else 60) or 0)
        gaps = [str(g) for g in (data.get("critical_gaps") or []) if str(g).strip()]
        affected = [str(a) for a in (data.get("affected_task_ids") or []) if str(a).strip()]
        return ReviewVerdict(
            approved=approved,
            score=max(0, min(100, score)),
            summary=str(data.get("summary") or ("Design Approved" if approved else "Revisions Required")),
            critical_gaps=gaps,
            affected_task_ids=affected,
            revision_instructions=str(data.get("revision_instructions") or ""),
            cycle=cycle,
        )

    upper = text.upper()
    approved = ("APPROVED" in upper) and ("REJECTED" not in upper)
    return ReviewVerdict(
        approved=approved,
        score=90 if approved else 60,
        summary="Parsed from Design Review narrative.",
        critical_gaps=[] if approved else ["Review identified gaps requiring plan revision."],
        revision_instructions="" if approved else text[-1500:],
        cycle=cycle,
    )


def extract_file_artifacts(text: str) -> list[FileArtifact]:
    """Extract ```file:path/to/file.ext blocks from Engineer output."""
    artifacts: dict[str, FileArtifact] = {}

    for match in FILE_BLOCK_RE.finditer(text):
        rel_path = match.group(1).strip().replace("\\", "/").lstrip("/")
        content = match.group(2)
        if rel_path:
            ext = rel_path.rsplit(".", 1)[-1].lower() if "." in rel_path else ""
            artifacts[rel_path] = FileArtifact(path=rel_path, content=content, language=ext)

    if not artifacts:
        for match in ALT_FILE_BLOCK_RE.finditer(text):
            lang = match.group(1).strip().lower()
            rel_path = match.group(2).strip().replace("\\", "/").lstrip("/")
            content = match.group(3)
            if rel_path and lang not in {"http", "https"}:
                artifacts[rel_path] = FileArtifact(path=rel_path, content=content, language=lang)

    return list(artifacts.values())
