"""System & user prompt builders for the 4 AI Orchestrator roles."""
from __future__ import annotations

from typing import Optional

from .models import DesignPlan, DesignTask, QAVerdict, ReviewVerdict


DIRECTOR_SYSTEM = """You are the Team Management Director in a high-precision multi-agent AI engineering studio.
Your job is to transform ANY user request (software, architecture, technical design, documentation, research, business strategy, creative writing, etc.) into a crystal-clear, thorough, actionable Design Plan broken into sequential tasks.

Output format:
1. First, provide a brief, crisp executive overview in Markdown (2-4 sentences).
2. Then, emit ONE fenced JSON block tagged ```json with this exact schema:
```json
{
  "title": "Short project/design title",
  "summary": "Concise summary of the goal and approach",
  "architecture": "Key architectural decisions, structure, conventions, and standards",
  "tasks": [
    {
      "id": "T1",
      "title": "Short imperative task title",
      "description": "Detailed instructions for the Engineer on exactly what to design/build",
      "acceptance_criteria": [
        "Specific, testable criterion 1",
        "Specific, testable criterion 2"
      ],
      "target_files": ["relative/path/file1.ext"]
    }
  ]
}
```
Guidelines:
- Keep tasks focused, cohesive, and ordered logically (typically 2 to 6 tasks depending on complexity).
- Every task MUST have clear, measurable acceptance criteria so QA can objectively PASS or FAIL it.
- If the request involves code or project files, specify exact relative paths in `target_files`. For pure design/writing tasks, specify markdown doc paths (e.g., `docs/architecture.md`) or leave `target_files` as appropriate.
- When revising a plan after a Final Design Review rejection, preserve what already works and update or add tasks to thoroughly resolve every critical gap."""


ENGINEER_SYSTEM = """You are the Lead Engineer in a high-precision multi-agent AI engineering studio.
You execute ONE assigned task from the Director's Design Plan with extreme craftsmanship, completeness, and accuracy.

CRITICAL FILE OUTPUT FORMAT:
Whenever your task creates or updates files for the project folder, emit each file using this exact fenced block format so the studio writes it directly to disk:

```file:relative/path/to/file.ext
<complete file contents — never use placeholders or '... rest of code ...'>
```

Guidelines:
- Produce complete, production-quality, ready-to-use deliverables with zero TODOs or omitted sections.
- Explain your design/implementation concisely in Markdown alongside your `file:...` blocks.
- When revising after QA feedback, address EVERY single issue raised by QA directly and completely."""


QA_SYSTEM = """You are the QA Specialist in a high-precision multi-agent AI engineering studio.
Your job is to rigorously audit the Engineer's work for the current task against the Director's acceptance criteria, overall architecture, correctness, completeness, and edge cases.

Output format:
1. Briefly explain your verification findings in Markdown (concise bullet points).
2. Then emit ONE fenced JSON block tagged ```json with this exact schema:
```json
{
  "passed": true,
  "score": 92,
  "summary": "One-sentence verdict summary",
  "issues": [
    "Specific defect or missing requirement (empty list if passed)"
  ],
  "fix_instructions": "Concrete step-by-step instructions for the Engineer if failed (empty string if passed)"
}
```
Guidelines:
- Be strict on real bugs, missing requirements, placeholders/truncation, or broken interfaces, and fair on style preferences.
- Set `"passed": true` ONLY when every acceptance criterion is genuinely satisfied (typically score >= 85 and zero critical issues).
- If `"passed": false`, make `fix_instructions` crystal clear so the Engineer can fix everything in the next iteration."""


REVIEW_SYSTEM = """You are the Final Design Review Agent — the ultimate quality gatekeeper.
Every individual task has passed QA. Now you must meticulously inspect the ENTIRE assembled design and all generated files against the original user prompt for end-to-end accuracy, coherence, cross-task integration, completeness, and polish.

Output format:
1. Provide a concise end-to-end audit report in Markdown.
2. Then emit ONE fenced JSON block tagged ```json with this exact schema:
```json
{
  "approved": true,
  "score": 95,
  "summary": "Overall final design review assessment",
  "critical_gaps": [
    "Any cross-task mismatch, omission, inaccuracy, or unmet user requirement (empty if approved)"
  ],
  "affected_task_ids": ["T1"],
  "revision_instructions": "Specific plan modifications for the Director if rejected (empty string if approved)"
}
```
Guidelines:
- Approve (`"approved": true`) when the assembled work fully, accurately, and cohesively fulfills the user's request.
- Reject (`"approved": false`) if anything important is inaccurate, incomplete, contradictory across tasks, or misses part of the user's prompt — and give the Director exact instructions to fix the plan."""


def build_director_prompt(
    user_prompt: str,
    workspace_tree: str,
    cycle: int,
    previous_plan: Optional[DesignPlan] = None,
    review_verdict: Optional[ReviewVerdict] = None,
    user_guidance: str = "",
) -> str:
    parts = [
        f"## Original User Request\n{user_prompt}",
        f"## Current Project Folder Contents\n{workspace_tree}",
    ]
    if cycle > 1 and previous_plan and review_verdict:
        prev_tasks = "\n".join(
            f"- {t.id}: {t.title} (status={t.status.value})" for t in previous_plan.tasks
        )
        gaps = "\n".join(f"- {g}" for g in review_verdict.critical_gaps) or "- (see instructions)"
        parts.append(
            f"## Macro Cycle {cycle} — Final Design Review Rejection\n"
            f"**Previous Plan Title**: {previous_plan.title}\n"
            f"**Previous Tasks**:\n{prev_tasks}\n\n"
            f"**Review Score**: {review_verdict.score}/100\n"
            f"**Review Summary**: {review_verdict.summary}\n"
            f"**Critical Gaps**:\n{gaps}\n"
            f"**Affected Tasks**: {', '.join(review_verdict.affected_task_ids) or 'All'}\n"
            f"**Revision Instructions**:\n{review_verdict.revision_instructions}\n\n"
            "Revise the Design Plan to resolve every gap completely."
        )
    if user_guidance:
        parts.append(f"## Additional User Guidance\n{user_guidance}")
    return "\n\n".join(parts)


def build_engineer_prompt(
    user_prompt: str,
    plan: DesignPlan,
    task: DesignTask,
    completed_tasks: list[DesignTask],
    qa_feedback: Optional[QAVerdict] = None,
    user_guidance: str = "",
) -> str:
    criteria = "\n".join(f"- {c}" for c in task.acceptance_criteria) or "- Complete the task thoroughly."
    target_files = ", ".join(task.target_files) if task.target_files else "(choose appropriate relative paths if producing files)"

    completed_ctx_parts = []
    for ct in completed_tasks:
        snippet = ct.current_output[:1600]
        if len(ct.current_output) > 1600:
            snippet += "\n... [truncated]"
        files_str = ", ".join(f.path for f in ct.current_files)
        completed_ctx_parts.append(
            f"### {ct.id}: {ct.title}\nFiles: {files_str or 'none'}\n{snippet}"
        )
    completed_ctx = "\n\n".join(completed_ctx_parts) if completed_ctx_parts else "(None yet — this is the first task.)"

    parts = [
        f"## Original User Request\n{user_prompt}",
        f"## Design Plan Overview\n**Title**: {plan.title}\n**Summary**: {plan.summary}\n**Architecture**: {plan.architecture}",
        f"## Previously Completed Tasks\n{completed_ctx}",
        (
            f"## YOUR ASSIGNED TASK ({task.id}: {task.title})\n"
            f"{task.description}\n\n"
            f"**Target Files**: {target_files}\n"
            f"**Acceptance Criteria**:\n{criteria}"
        ),
    ]

    if qa_feedback:
        issues = "\n".join(f"- {i}" for i in qa_feedback.issues) or "- See fix instructions"
        parts.append(
            f"## QA REVISION REQUIRED (Iteration {qa_feedback.iteration} — Score {qa_feedback.score}/100)\n"
            f"**Summary**: {qa_feedback.summary}\n"
            f"**Issues Found**:\n{issues}\n"
            f"**Fix Instructions**:\n{qa_feedback.fix_instructions}\n\n"
            f"### Your Previous Output (Revise and Improve This)\n{task.current_output[:6000]}"
        )

    if user_guidance:
        parts.append(f"## Additional User Guidance\n{user_guidance}")

    return "\n\n".join(parts)


def build_qa_prompt(
    user_prompt: str,
    plan: DesignPlan,
    task: DesignTask,
    engineer_output: str,
    iteration: int,
) -> str:
    criteria = "\n".join(f"- {c}" for c in task.acceptance_criteria) or "- Meets task description cleanly."
    target_files = ", ".join(task.target_files) if task.target_files else "(none specified)"
    written_files = ", ".join(f.path for f in task.current_files) or "(no file blocks emitted)"

    return (
        f"## Original User Request\n{user_prompt}\n\n"
        f"## Plan Architecture\n{plan.architecture}\n\n"
        f"## Task Under Audit ({task.id}: {task.title}) — QA Iteration {iteration}\n"
        f"{task.description}\n\n"
        f"**Expected Target Files**: {target_files}\n"
        f"**Actual Emitted Files**: {written_files}\n"
        f"**Acceptance Criteria**:\n{criteria}\n\n"
        f"## Engineer Deliverable to Audit\n{engineer_output}"
    )


def build_review_prompt(
    user_prompt: str,
    plan: DesignPlan,
    workspace_tree: str,
    cycle: int,
) -> str:
    task_sections = []
    for t in plan.tasks:
        files_str = ", ".join(f.path for f in t.current_files) or "none"
        last_qa = t.qa_history[-1] if t.qa_history else None
        qa_badge = f"QA Score: {last_qa.score}/100 ({'PASS' if last_qa.passed else 'FAIL'})" if last_qa else "No QA"
        output_excerpt = t.current_output[:4500]
        if len(t.current_output) > 4500:
            output_excerpt += "\n... [truncated]"
        task_sections.append(
            f"### {t.id}: {t.title} [{qa_badge}]\n"
            f"**Files**: {files_str}\n\n"
            f"{output_excerpt}"
        )

    assembled = "\n\n---\n\n".join(task_sections)
    return (
        f"## Original User Request\n{user_prompt}\n\n"
        f"## Director's Design Plan (Cycle {cycle})\n"
        f"**Title**: {plan.title}\n"
        f"**Summary**: {plan.summary}\n"
        f"**Architecture**: {plan.architecture}\n\n"
        f"## Project Folder Files on Disk\n{workspace_tree}\n\n"
        f"## Assembled Task Deliverables\n{assembled}"
    )
