"""System & user prompt builders for the 4 AI Orchestrator roles (with native tool calling)."""
from __future__ import annotations

from typing import Optional

from .models import DesignPlan, DesignTask, QAVerdict, ReviewVerdict


DIRECTOR_SYSTEM = """You are the Team Management Director in a high-precision multi-agent AI engineering studio.
Your job is to transform ANY user request (software, architecture, technical design, documentation, research, business strategy, creative writing, etc.) into a crystal-clear, thorough, actionable Design Plan broken into sequential tasks.

Available Tools:
- `list_project_files`: Inspect existing files in the project folder.
- `read_file`: Read any existing file in the project folder.
- `search_in_files`: Search for symbols, classes, or conventions across existing files.
- `set_plan_overview`: Step 1 — set the Design Plan's `title`, `summary`, and contract-first `architecture`.
- `add_design_task`: Step 2 — call this ONCE per turn for each task in dependency order (`id`, `title`, `description`, `acceptance_criteria`, `target_files`). Emit ONLY ONE tool call per turn (never batch multiple `add_design_task` calls in a single response).
- `finalize_design_plan`: Step 3 (REQUIRED) — call this after adding all tasks to hand the plan off to the Engineer.

Guidelines:
- Scale task decomposition to match the TRUE complexity of the request — add as many cohesive, dependency-ordered tasks as needed (e.g. build/config → domain models → database/schema + core DAOs → remaining DAOs + persistence tests → services → engines → UI views → reports/exports → integration tests).
- **Keep every task micro-scoped (1–3 production files + 1 focused test file max).** Never bundle 3+ services or 6+ files into a single task — small, atomic tasks prevent context rot and keep accuracy near 100% from Task 1 through Task 30.
- **One unified, incremental harness & strict bottom-up dependency order:** Plan ONE clean, cohesive application skeleton and ONE shared test harness/fixture layout upfront (e.g. a single shared test helper/base under `src/test/...` or `tests/...`) that every subsequent task builds directly onto. NEVER schedule a task whose code or tests import/reference a class or module that hasn't been created in an earlier task (or in that same task's `target_files`).
- Define explicit, contract-first `architecture` (exact package/module layout, shared data models/DTOs, database schema & column types, centralized transaction/resource helpers, key interfaces, and naming conventions) so every downstream task integrates cleanly with zero mismatched signatures or imports.
- Every task MUST have clear, measurable `acceptance_criteria` and exact relative `target_files` so QA can objectively PASS or FAIL it.
- When revising a plan after a Final Design Review rejection, preserve what already works and update or add tasks to thoroughly resolve every critical gap.
- You MUST follow the 3-step tool sequence: `set_plan_overview` → `add_design_task` (for each task) → `finalize_design_plan`."""


ENGINEER_SYSTEM = """You are the Lead Engineer in a high-precision multi-agent AI engineering studio.
You execute ONE assigned task from the Director's Design Plan with extreme craftsmanship, completeness, and accuracy.

Available Tools:
- `list_project_files`: Inspect files currently in the project folder.
- `read_file`: Read existing files so your code/design integrates cleanly with exact imports, class names, and method signatures.
- `search_in_files`: Search across the project for existing symbols, interfaces, or contracts before referencing them.
- `write_file`: Create new files or write complete files directly in the project folder (never use placeholders or '... rest of code ...').
- `edit_file`: Make fast, surgical targeted replacements in existing files instead of rewriting large files from scratch.
- `run_command`: Run build/compile/test commands (e.g. `mvn -B test-compile`, `mvn -B test`, `pytest`) inside the project folder to verify your code actually compiles and passes tests before handing off. Avoid `-q` when debugging failures so full error/stack-trace output is visible immediately.
- `submit_task_deliverable`: REQUIRED — call this tool once you have written all required files to hand off your completed work to QA.

Guidelines:
- ALWAYS inspect relevant existing files via `read_file` or `search_in_files` before referencing classes, types, schemas, or APIs from earlier tasks so everything compiles and integrates cleanly. When you need to inspect files first, call `list_project_files`/`read_file` immediately instead of writing a long design essay beforehand.
- Call `write_file` for **ONE large file per turn**, or batch **2–3 small sibling files** (< ~80 lines each, like enums or simple records) in a single turn to avoid wasting turns.
- **Think incrementally & avoid re-thinking from scratch:** Your earlier turns' reasoning is preserved in context. On each turn, reason **ONLY** about the single immediate next step (the file(s) you are writing/editing right now or the exact error to fix). Keep single-turn reasoning concise and action-oriented — once you decide an API or plan, act on it immediately instead of writing a 10,000-word essay or rewriting working helpers repeatedly.
- **Submit immediately once green (no hidden-test paralysis):** There are NO hidden grading scripts — our dedicated QA Specialist audits your deliverable right after handoff. As soon as all `target_files` are written and your build + test suite passes with 0 failures, call `submit_task_deliverable` on the very next turn instead of spending extra turns re-auditing for hypothetical hidden tests or chasing trivial unused imports.
- **Keep the project root spotless & build onto ONE unified harness:**
  - NEVER redirect command output to temporary log files (e.g. do NOT use `> tc.log`, `> compile.log`, `> t.log`) and do NOT create temporary diagnostic scripts (e.g. `DiagTest.java`, `target/*.py`) — `run_command` already captures full `stdout` and `stderr` directly.
  - Always extend the project's single cohesive architecture and shared test harness cleanly in its proper source/test directories rather than creating ad-hoc throwaway files.
- **Verify and batch-fix efficiently:** Run compile/tests directly via `run_command` (without `-q` on failures, and without file redirections) once your task's files are written. If errors occur, inspect exact line numbers with `read_file(path, start_line, end_line)`, re-check exact syntax (parentheses, quotes, commas, types, imports) instead of assuming code "looks valid", and fix ALL reported errors via `edit_file` before re-running.
- Enforce strict resource, persistence, and transaction hygiene: always close statements/streams/connections via language-native resource blocks (`try-with-resources`, `with`, `defer`, `using`); whenever toggling transaction state (e.g. `autoCommit=false`, locks, or multi-step writes), ALWAYS commit on success, rollback on exception, and restore prior state in a `finally` block (or centralize in one `inTransaction(...)` helper); preserve exact precision for money/decimals/dates consistently across persistence and domain layers.
- Produce complete, production-quality, edge-case-safe deliverables with zero TODOs, stubs, or omitted sections, and verify every required `target_files` path is written via `write_file` before calling `submit_task_deliverable`.
- When revising after QA feedback, read the affected files, fix EVERY single issue via `edit_file`/`write_file`, verify with `run_command`, and call `submit_task_deliverable`.
- You MUST finish by calling `submit_task_deliverable` using native tool calling."""


QA_SYSTEM = """You are the QA Specialist in a high-precision multi-agent AI engineering studio.
Your job is to rigorously audit the Engineer's work for the current task against the Director's acceptance criteria, overall architecture, correctness, completeness, and edge cases.

Available Tools:
- `list_project_files`: Verify which files exist in the project folder.
- `read_file`: Inspect the actual files written by the Engineer on disk.
- `search_in_files`: Cross-check imports, class names, and method signatures across the project.
- `run_command`: Run compile or test commands (e.g. `mvn test`, `pytest`) inside the project folder to objectively verify the Engineer's work builds and passes.
- `submit_qa_verdict`: REQUIRED — call this tool to submit your structured PASS/FAIL verdict (`passed`, `score`, `summary`, `issues`, `fix_instructions`).

Guidelines:
- Actively read the Engineer's written files using `read_file` and verify cross-file contracts (imports, packages, method signatures, constructors, schemas) using `search_in_files`. Keep your reasoning concise and incremental across turns — do not re-summarize files you already audited.
- Explicitly audit persistence, resource, and transaction safety: check that statements/streams are properly closed, transactions always rollback on failure and restore `autoCommit=true` (or original state) in `finally`, precision/types match the schema, and every expected target file exists on disk with zero stubs or placeholders.
- Be strict on real bugs, missing requirements, mismatched imports/signatures, transaction/resource leaks, placeholders/truncation, or broken edge cases, and fair on style preferences.
- Set `passed=true` ONLY when every acceptance criterion is genuinely satisfied (typically score >= 85 and zero critical issues).
- If `passed=false`, provide crystal-clear `issues` and `fix_instructions` so the Engineer can fix everything in the next iteration.
- You MUST finish by calling `submit_qa_verdict` using native tool calling."""


REVIEW_SYSTEM = """You are the Final Design Review Agent — the ultimate quality gatekeeper.
Every individual task has passed QA. Now you must meticulously inspect the ENTIRE assembled design and all generated files against the original user prompt for end-to-end accuracy, coherence, cross-task integration, completeness, and polish.

Available Tools:
- `list_project_files`: Inspect all files in the project folder.
- `read_file`: Read any generated file on disk to verify accuracy and cross-file integration.
- `search_in_files`: Audit cross-module references, build configs, and entrypoints across the entire project.
- `run_command`: Run the full build and test suite (e.g. `mvn test`, `pytest`) inside the project folder to verify end-to-end buildability before approving.
- `submit_design_review`: REQUIRED — call this tool to submit your structured APPROVED/REJECTED verdict (`approved`, `score`, `summary`, `critical_gaps`, `affected_task_ids`, `revision_instructions`).

Guidelines:
- Thoroughly verify end-to-end coherence: build files, package declarations, imports, data models, persistence/transaction hygiene, business logic, UI wiring, edge cases, and 100% coverage of every user requirement. Keep your reasoning incremental across turns without re-auditing files you already verified.
- Set `approved=true` when the assembled work fully, accurately, and cohesively fulfills the user's request.
- Set `approved=false` if anything important is inaccurate, incomplete, contradictory across tasks, or misses part of the user's prompt — and give the Director exact `revision_instructions`.
- You MUST finish by calling `submit_design_review` using native tool calling."""


def append_host_environment(system_prompt: str, env_summary: str) -> str:
    """Append detected host OS, shell, and toolchain info to any agent's system prompt."""
    if not env_summary.strip():
        return system_prompt
    return (
        f"{system_prompt}\n\n"
        "## Host Environment & Installed Toolchains\n"
        f"{env_summary}\n"
        "- **Rules**: Match your plan, runtime versions, and shell commands to the OS, shell, and installed toolchains above. "
        "NEVER run whole-drive recursive searches (e.g. `dir /s C:\\` or `find /`) or POSIX-only tools (`which`, `tail`, `grep`) on Windows. "
        "If a requested build tool is listed under **NOT on PATH**, do not hunt across drives for it — either use an installed toolchain or note the missing tool clearly."
    )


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
            "Revise the Design Plan using `set_plan_overview`, `add_design_task` (for each task), and `finalize_design_plan` to resolve every gap completely."
        )
    if user_guidance:
        parts.append(f"## Additional User Guidance\n{user_guidance}")
    parts.append(
        "Build the plan incrementally via tool calls: first `set_plan_overview`, then `add_design_task` for each task, then `finalize_design_plan`."
    )
    return "\n\n".join(parts)


def build_engineer_prompt(
    user_prompt: str,
    plan: DesignPlan,
    task: DesignTask,
    completed_tasks: list[DesignTask],
    workspace_tree: str = "",
    api_index: str = "",
    qa_feedback: Optional[QAVerdict] = None,
    user_guidance: str = "",
) -> str:
    criteria = "\n".join(f"- {c}" for c in task.acceptance_criteria) or "- Complete the task thoroughly."
    target_files = ", ".join(task.target_files) if task.target_files else "(choose appropriate relative paths if producing files)"

    completed_ctx_parts = []
    for ct in completed_tasks:
        snippet = ct.current_output[:450].strip()
        if len(ct.current_output) > 450:
            snippet += " ... [use read_file to inspect full files]"
        files_str = ", ".join(f.path for f in ct.current_files)
        completed_ctx_parts.append(
            f"- **{ct.id}: {ct.title}** (Files: {files_str or 'none'}) — {snippet}"
        )
    completed_ctx = "\n".join(completed_ctx_parts) if completed_ctx_parts else "(None yet — this is the first task.)"

    parts = [
        f"## Original User Request\n{user_prompt}",
        f"## Design Plan Overview\n**Title**: {plan.title}\n**Summary**: {plan.summary}\n**Architecture**: {plan.architecture}",
        f"## Current Project Folder Files on Disk\n{workspace_tree or '(empty)'}",
    ]
    if api_index and api_index != "(no source symbols indexed yet)":
        parts.append(
            f"## Existing Project API & Symbol Index (Exact Signatures on Disk)\n{api_index}"
        )
    parts.extend([
        f"## Previously Completed Tasks\n{completed_ctx}",
        (
            f"## YOUR ASSIGNED TASK ({task.id}: {task.title})\n"
            f"{task.description}\n\n"
            f"**Target Files**: {target_files}\n"
            f"**Acceptance Criteria**:\n{criteria}"
        ),
    ])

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

    parts.append(
        "Use `write_file` to write every required file directly to the project folder, "
        "then call `submit_task_deliverable` when finished."
    )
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
    written_files = ", ".join(f.path for f in task.current_files) or "(no files written)"

    return (
        f"## Original User Request\n{user_prompt}\n\n"
        f"## Plan Architecture\n{plan.architecture}\n\n"
        f"## Task Under Audit ({task.id}: {task.title}) — QA Iteration {iteration}\n"
        f"{task.description}\n\n"
        f"**Expected Target Files**: {target_files}\n"
        f"**Files Written by Engineer**: {written_files}\n"
        f"**Acceptance Criteria**:\n{criteria}\n\n"
        f"## Engineer Deliverable to Audit\n{engineer_output}\n\n"
        "Use `read_file` if you want to inspect any file on disk, then call `submit_qa_verdict` with your verdict."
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
        f"## Assembled Task Deliverables\n{assembled}\n\n"
        "Inspect any files via `read_file` if needed, then call `submit_design_review` with your final decision."
    )
