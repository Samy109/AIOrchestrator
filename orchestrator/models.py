"""Pydantic data models for the AI Orchestrator."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AgentRole(str, Enum):
    DIRECTOR = "director"
    ENGINEER = "engineer"
    QA = "qa"
    REVIEW = "review"


ROLE_META: dict[AgentRole, dict[str, str]] = {
    AgentRole.DIRECTOR: {
        "label": "Team Director",
        "description": "Writes & revises the overarching design plan and task breakdown",
        "color": "var(--role-director)",
        "icon": "architecture",
    },
    AgentRole.ENGINEER: {
        "label": "Lead Engineer",
        "description": "Implements each task thoroughly and writes deliverables & project files",
        "color": "var(--role-engineer)",
        "icon": "code",
    },
    AgentRole.QA: {
        "label": "QA Specialist",
        "description": "Audits each task against acceptance criteria with PASS / FAIL feedback",
        "color": "var(--role-qa)",
        "icon": "verified",
    },
    AgentRole.REVIEW: {
        "label": "Design Review",
        "description": "Meticulously validates the complete assembled design end-to-end",
        "color": "var(--role-review)",
        "icon": "workspace_premium",
    },
}


CONTEXT_PRESETS: list[tuple[str, int]] = [
    ("4K", 4096),
    ("8K", 8192),
    ("16K", 16384),
    ("32K", 32768),
    ("64K", 65536),
    ("128K", 131072),
    ("256K", 262144),
]


THEMES = ("system", "light", "dark")


THINK_OPTIONS: dict[str, str] = {
    "": "Model default",
    "off": "Off (fastest)",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
}


class TaskStatus(str, Enum):
    PENDING = "pending"
    ENGINEERING = "engineering"
    QA_REVIEW = "qa_review"
    REVISING = "revising"
    PASSED = "passed"
    UNVERIFIED = "unverified"  # QA loop limit reached without a PASS
    NEEDS_REVISION = "needs_revision"


DONE_STATUSES = frozenset({TaskStatus.PASSED, TaskStatus.UNVERIFIED})


class RunStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"
    ERROR = "error"


class RoleConfig(BaseModel):
    model: str = ""
    num_ctx: int = 16384
    temperature: float = 0.35
    keep_alive: str = "10m"
    think: str = ""  # "" = model default, else "off", "low", "medium", "high"
    system_prompt_override: str = ""


def default_role_configs() -> dict[AgentRole, RoleConfig]:
    # Equal num_ctx everywhere: Ollama reloads a model whenever its context size changes
    return {
        AgentRole.DIRECTOR: RoleConfig(model="", num_ctx=32768, temperature=0.4),
        AgentRole.ENGINEER: RoleConfig(model="", num_ctx=32768, temperature=0.3),
        AgentRole.QA: RoleConfig(model="", num_ctx=32768, temperature=0.2),
        AgentRole.REVIEW: RoleConfig(model="", num_ctx=32768, temperature=0.2),
    }


class OrchestratorConfig(BaseModel):
    ollama_url: str = "http://localhost:11434"
    max_qa_loops: int = 5
    max_macro_cycles: int = 3
    max_tool_failures: int = 3
    fallback_model: str = ""  # Empty = auto-pick another installed model
    unload_on_model_switch: bool = True
    write_files_to_disk: bool = True
    allow_shell_commands: bool = True
    command_timeout_sec: int = 120
    online_lookups: bool = True  # Package versions, plus web search once a key is saved
    audio_enabled: bool = True
    audio_volume: float = 0.35
    theme: str = "system"  # "system", "light" or "dark"
    last_project_folder: str = ""
    recent_folders: list[str] = Field(default_factory=list)
    roles: dict[AgentRole, RoleConfig] = Field(default_factory=default_role_configs)

    @model_validator(mode="before")
    @classmethod
    def _migrate_theme(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "theme" not in data and "dark_mode" in data:
                data = {**data, "theme": "dark" if data["dark_mode"] else "light"}
            elif data.get("theme", "system") not in THEMES:
                data = {**data, "theme": "system"}
        return data

    def context_reload_models(self) -> list[str]:
        """Models shared by roles with different num_ctx, which Ollama must reload at every handoff."""
        sizes: dict[str, set[int]] = {}
        for rc in self.roles.values():
            if rc.model:
                sizes.setdefault(rc.model, set()).add(rc.num_ctx)
        return [model for model, ctx in sizes.items() if len(ctx) > 1]

    def reconcile_models(self, models: list[OllamaModelInfo]) -> bool:
        """Point roles at installed models, replacing unassigned or deleted ones.

        The replacement is the first model that supports tool calling (never an embedding model).
        Call only with a list Ollama actually returned. An empty list changes nothing.
        Returns True if anything changed."""
        if not models:
            return False
        installed = [m.name for m in models]
        default = next((m.name for m in models if m.supports_tools), installed[0])
        changed = False
        for rc in self.roles.values():
            if rc.model not in installed:
                rc.model = default
                changed = True
        if self.fallback_model and self.fallback_model not in installed:
            self.fallback_model = ""  # Back to auto-pick
            changed = True
        return changed


class OllamaModelInfo(BaseModel):
    name: str
    size_bytes: int = 0
    parameter_size: str = ""
    quantization: str = ""
    family: str = ""
    context_length: Optional[int] = None
    capabilities: list[str] = Field(default_factory=list)

    @property
    def supports_tools(self) -> bool:
        """True unless Ollama says otherwise (older servers report no capabilities)."""
        return not self.capabilities or "tools" in self.capabilities

    @property
    def size_gb(self) -> str:
        if self.size_bytes <= 0:
            return ""
        return f"{self.size_bytes / (1024 ** 3):.1f} GB"

    @property
    def badge(self) -> str:
        parts = [p for p in [self.parameter_size, self.quantization, self.size_gb] if p]
        if self.context_length:
            parts.append(f"max {self.context_length // 1024}K ctx")
        return " · ".join(parts)


class FileArtifact(BaseModel):
    path: str
    content: str
    language: str = ""


class QAVerdict(BaseModel):
    passed: bool
    score: int = 0
    summary: str = ""
    issues: list[str] = Field(default_factory=list)
    fix_instructions: str = ""
    iteration: int = 1
    timestamp: str = Field(default_factory=utc_now_iso)


class ReviewVerdict(BaseModel):
    approved: bool
    score: int = 0
    summary: str = ""
    critical_gaps: list[str] = Field(default_factory=list)
    revision_instructions: str = ""
    affected_task_ids: list[str] = Field(default_factory=list)
    cycle: int = 1
    timestamp: str = Field(default_factory=utc_now_iso)


class TaskRevision(BaseModel):
    iteration: int
    cycle: int
    output_markdown: str
    files: list[FileArtifact] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    qa_verdict: Optional[QAVerdict] = None
    timestamp: str = Field(default_factory=utc_now_iso)


class DesignTask(BaseModel):
    id: str
    title: str
    description: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    qa_iteration: int = 0
    current_output: str = ""
    current_files: list[FileArtifact] = Field(default_factory=list)
    revisions: list[TaskRevision] = Field(default_factory=list)
    qa_history: list[QAVerdict] = Field(default_factory=list)


class DesignPlan(BaseModel):
    title: str = ""
    summary: str = ""
    architecture: str = ""
    tasks: list[DesignTask] = Field(default_factory=list)
    cycle: int = 1
    plan_finalized: bool = False

    @property
    def is_ready(self) -> bool:
        """Finalized by the Director (saves from before the flag count once any task has run)."""
        return bool(self.tasks) and (
            self.plan_finalized
            or any(t.status != TaskStatus.PENDING or t.current_output for t in self.tasks)
        )


class TelemetrySnapshot(BaseModel):
    active_role: Optional[AgentRole] = None
    active_model: str = ""
    fallback_from_model: str = ""
    tool_strikes: int = 0
    active_tool: str = ""
    phase: str = "idle"  # idle, loading_model, thinking, generating, calling_tool, fallback_switch, paused, completed, error
    tokens_per_sec: float = 0.0
    tps_history: list[float] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0  # Whole role step
    turn_completion_tokens: int = 0  # Current turn only (what sits in the context window)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    num_ctx: int = 16384
    ttft_ms: float = 0.0
    load_duration_ms: float = 0.0
    elapsed_sec: float = 0.0


class FeedEntry(BaseModel):
    id: str
    role: AgentRole
    model: str
    title: str
    summary: str
    content: str
    thinking: str = ""
    cycle: int = 1
    task_id: Optional[str] = None
    iteration: int = 1
    verdict: Optional[str] = None  # PASS, FAIL, APPROVED, REJECTED
    tokens_per_sec: float = 0.0
    tokens: int = 0
    elapsed_sec: float = 0.0
    timestamp: str = Field(default_factory=utc_now_iso)


class LookupRecord(BaseModel):
    question: str
    sources: str


class RunState(BaseModel):
    run_id: str = ""
    prompt: str = ""
    project_folder: str = ""
    status: RunStatus = RunStatus.IDLE
    macro_cycle: int = 0
    active_role: Optional[AgentRole] = None
    active_task_id: Optional[str] = None
    active_task_index: int = -1
    plan: Optional[DesignPlan] = None
    prior_plan: Optional[DesignPlan] = None  # Last finalized plan while the Director drafts a revision
    guidance: list[str] = Field(default_factory=list)  # Everything the user injected during the run
    lookups: list[LookupRecord] = Field(default_factory=list)  # Outside sources the agents used
    working_commands: list[str] = Field(default_factory=list)  # Recent build/test commands that succeeded
    review_history: list[ReviewVerdict] = Field(default_factory=list)
    feed: list[FeedEntry] = Field(default_factory=list)
    telemetry: TelemetrySnapshot = Field(default_factory=TelemetrySnapshot)
    live_stream_text: str = ""
    live_thinking_text: str = ""
    live_stream_title: str = ""
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @property
    def approved(self) -> bool:
        return bool(self.review_history) and self.review_history[-1].approved
