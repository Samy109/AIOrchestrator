"""OpenAI/Ollama-compatible JSON Schema tool definitions for all 4 agent roles."""
from __future__ import annotations

from typing import Any

from .models import AgentRole
from .workspace import SCRIPT_LANGUAGES

TOOL_LIST_FILES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_project_files",
        "description": "List all files currently inside the user's selected project folder.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

TOOL_READ_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read the contents of a file inside the project folder with 1-based line numbers "
            "(optional start_line/end_line to inspect exact stack-trace lines cleanly)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the file inside the project folder (e.g. 'src/main.py').",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-based starting line number.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-based ending line number (inclusive).",
                },
            },
            "required": ["path"],
        },
    },
}

TOOL_SEARCH_FILES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_in_files",
        "description": "Search for a symbol, class name, method signature, or text across all files in the project folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive literal text (not a regex) to search for (e.g. 'AccountService' or 'ProjectionEngine').",
                }
            },
            "required": ["query"],
        },
    },
}

TOOL_WRITE_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Create a new file or completely overwrite a file inside the project folder. "
            "Always provide full, runnable file contents with no placeholders."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the file to write (e.g. 'src/app.py').",
                },
                "content": {
                    "type": "string",
                    "description": "Complete text content of the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

TOOL_EDIT_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": (
            "Make a fast, surgical edit to an existing file by replacing an exact target snippet "
            "with replacement text — much faster and safer than rewriting large files with write_file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path of the existing file to edit.",
                },
                "target": {
                    "type": "string",
                    "description": "Exact raw existing text snippet to replace (do NOT include line number prefixes from read_file).",
                },
                "replacement": {
                    "type": "string",
                    "description": "Exact replacement text.",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every occurrence. Default false: the target must then be unique in the file.",
                },
            },
            "required": ["path", "target", "replacement"],
        },
    },
}

TOOL_RUN_COMMAND: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Execute a build, compile, lint, or test shell command strictly inside the project folder "
            "with the tools this project uses. "
            "Uses the host shell shown in Host Environment (cmd.exe on Windows, /bin/sh on POSIX). "
            "Never run whole-drive recursive searches or scan outside the project folder. "
            "Returns exit_code, timed_out, elapsed_sec, stdout, and stderr."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command (matching the host OS/shell) to run inside the project folder.",
                },
            },
            "required": ["command"],
        },
    },
}

TOOL_SET_PLAN_OVERVIEW: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_plan_overview",
        "description": "Set the overarching title, executive summary, and contract-first architecture for the Design Plan.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Short descriptive title for the design or project.",
                },
                "summary": {
                    "type": "string",
                    "description": "Concise executive summary of the goal and approach.",
                },
                "architecture": {
                    "type": "string",
                    "description": (
                        "For software, start with LIBRARIES: one line per major part, including the visual theme of any "
                        "interface, naming the library and version or 'own code', and why. Then package/module layout, "
                        "shared data models, database schema, interfaces, and conventions."
                    ),
                },
            },
            "required": ["title", "summary", "architecture"],
        },
    },
}

TOOL_ADD_DESIGN_TASK: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "add_design_task",
        "description": "Add one concrete, dependency-ordered task to the Design Plan. Call once per task.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Short task ID such as 'T1', 'T2', 'T3'."},
                "title": {"type": "string", "description": "Short imperative task title."},
                "description": {
                    "type": "string",
                    "description": "Detailed instructions for the Engineer on exactly what to build or design.",
                },
                "acceptance_criteria": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific, testable criteria QA will verify.",
                },
                "target_files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Expected relative file paths to create or update for this task.",
                },
            },
            "required": ["id", "title", "description", "acceptance_criteria", "target_files"],
        },
    },
}

TOOL_FINALIZE_DESIGN_PLAN: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "finalize_design_plan",
        "description": "Finalize the Design Plan after calling set_plan_overview and add_design_task for every task.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

TOOL_SUBMIT_TASK_DELIVERABLE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_task_deliverable",
        "description": (
            "Finalize and hand off the completed task to QA after writing all required files via write_file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise summary of what was implemented or revised for this task.",
                },
                "deliverable_markdown": {
                    "type": "string",
                    "description": "Full Markdown documentation, design explanation, or notes for this task.",
                },
            },
            "required": ["summary", "deliverable_markdown"],
        },
    },
}

TOOL_SUBMIT_QA_VERDICT: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_qa_verdict",
        "description": "Submit the structured PASS or FAIL QA audit verdict for the current task.",
        "parameters": {
            "type": "object",
            "properties": {
                "passed": {
                    "type": "boolean",
                    "description": "True if every acceptance criterion is met and there is no concrete defect.",
                },
                "score": {
                    "type": "integer",
                    "description": "Quality score from 0 to 100.",
                },
                "summary": {
                    "type": "string",
                    "description": "Short summary of the QA audit, plus any minor notes that did not affect the verdict.",
                },
                "issues": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Defects that make this a FAIL. Each names the requirement it breaks and what goes wrong for the user (empty array if passed).",
                },
                "fix_instructions": {
                    "type": "string",
                    "description": "Concrete step-by-step fix instructions for the Engineer (empty string if passed).",
                },
            },
            "required": ["passed", "score", "summary", "issues", "fix_instructions"],
        },
    },
}

TOOL_SUBMIT_DESIGN_REVIEW: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_design_review",
        "description": "Submit the Final Design Review APPROVED or REJECTED audit verdict.",
        "parameters": {
            "type": "object",
            "properties": {
                "approved": {
                    "type": "boolean",
                    "description": "True if the complete assembled design accurately and fully satisfies the prompt.",
                },
                "score": {
                    "type": "integer",
                    "description": "Overall end-to-end quality score from 0 to 100.",
                },
                "summary": {
                    "type": "string",
                    "description": "Overall assessment of the assembled design and files.",
                },
                "critical_gaps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of critical omissions, bugs, or mismatches (empty array if approved).",
                },
                "affected_task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Task IDs that need revision if rejected (empty array if approved).",
                },
                "revision_instructions": {
                    "type": "string",
                    "description": "Exact plan revision instructions for the Director if rejected.",
                },
            },
            "required": [
                "approved",
                "score",
                "summary",
                "critical_gaps",
                "affected_task_ids",
                "revision_instructions",
            ],
        },
    },
}


TOOL_LOOKUP_PACKAGE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "lookup_package",
        "description": "Get the current versions of a library from its official registry. Use it before pinning a version.",
        "parameters": {
            "type": "object",
            "properties": {
                "registry": {"type": "string", "enum": ["maven", "npm", "pypi"]},
                "name": {"type": "string", "description": "Exact name: 'group:artifact' for maven, 'name' or '@scope/name' for npm, 'name' for pypi."},
            },
            "required": ["registry", "name"],
        },
    },
}

TOOL_RESEARCH: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "research",
        "description": (
            "Ask one short question about a public library, API or concept. Answers come from the offline programming "
            "reference or the web. Never include private data, file paths or code from the project."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "One specific question, at most 200 characters."},
            },
            "required": ["question"],
        },
    },
}

TOOL_READ_SOURCE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_source",
        "description": "Ask a question about one whole page: a source id from an earlier research answer, or a link the user gave.",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "A source id such as 'S1', or a link copied exactly from the user's request."},
                "question": {"type": "string", "description": "What to find on that page."},
            },
            "required": ["source", "question"],
        },
    },
}

# QA and Review never get these, so their verdicts stay independent of outside text
LOOKUP_ROLES = (AgentRole.DIRECTOR, AgentRole.ENGINEER)
RESEARCH_TOOLS = [TOOL_RESEARCH, TOOL_READ_SOURCE]

TOOL_RUN_SCRIPT: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_script",
        "description": (
            "Run a short inline script against the project's files, without saving it to a file: counting, comparing, "
            "extracting, checking data or bulk edits. It starts in the project folder and cannot use the network, start "
            "programs or leave that folder. Builds and tests go through run_command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": list(SCRIPT_LANGUAGES)},
                "code": {"type": "string", "description": "The script itself, with normal quotes and line breaks. Print what you need."},
            },
            "required": ["language", "code"],
        },
    },
}

ROLE_TOOLS: dict[AgentRole, list[dict[str, Any]]] = {
    AgentRole.DIRECTOR: [
        TOOL_LIST_FILES,
        TOOL_READ_FILE,
        TOOL_SEARCH_FILES,
        TOOL_SET_PLAN_OVERVIEW,
        TOOL_ADD_DESIGN_TASK,
        TOOL_FINALIZE_DESIGN_PLAN,
    ],
    AgentRole.ENGINEER: [
        TOOL_LIST_FILES,
        TOOL_READ_FILE,
        TOOL_SEARCH_FILES,
        TOOL_WRITE_FILE,
        TOOL_EDIT_FILE,
        TOOL_RUN_COMMAND,
        TOOL_RUN_SCRIPT,
        TOOL_SUBMIT_TASK_DELIVERABLE,
    ],
    AgentRole.QA: [
        TOOL_LIST_FILES,
        TOOL_READ_FILE,
        TOOL_SEARCH_FILES,
        TOOL_RUN_COMMAND,
        TOOL_RUN_SCRIPT,
        TOOL_SUBMIT_QA_VERDICT,
    ],
    AgentRole.REVIEW: [
        TOOL_LIST_FILES,
        TOOL_READ_FILE,
        TOOL_SEARCH_FILES,
        TOOL_RUN_COMMAND,
        TOOL_RUN_SCRIPT,
        TOOL_SUBMIT_DESIGN_REVIEW,
    ],
}

ROLE_COMPLETION_TOOL: dict[AgentRole, str] = {
    AgentRole.DIRECTOR: "finalize_design_plan",
    AgentRole.ENGINEER: "submit_task_deliverable",
    AgentRole.QA: "submit_qa_verdict",
    AgentRole.REVIEW: "submit_design_review",
}
