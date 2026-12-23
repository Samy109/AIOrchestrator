"""Real-time telemetry strip with tok/s readout, SVG sparkline, context usage, and run counters."""
from __future__ import annotations

from nicegui import ui

from orchestrator.models import ROLE_META, TelemetrySnapshot

from ..theme import ACCENT, BAD, GOOD, MUTED, WARN, fmt_duration, pill

_MONO = "font-family:var(--font-mono);font-variant-numeric:tabular-nums;"


def _sparkline(values: list[float], color: str) -> str:
    w, h = 148, 30
    if len(values) < 2:
        body = (
            f'<line x1="0" y1="{h - 4}" x2="{w}" y2="{h - 4}" stroke="currentColor" '
            f'stroke-opacity="0.3" stroke-width="1.5" stroke-dasharray="3 3"/>'
        )
    else:
        peak = max(max(values), 1.0)
        step = w / (len(values) - 1)
        line = " ".join(f"{i * step:.1f},{h - 3 - v / peak * (h - 6):.1f}" for i, v in enumerate(values))
        body = (
            f'<polygon points="0,{h} {line} {w},{h}" fill="currentColor" fill-opacity="0.15"/>'
            f'<polyline points="{line}" fill="none" stroke="currentColor" stroke-width="1.75" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="color:{color}" aria-hidden="true">{body}</svg>'


def _stat(label: str, value: str) -> str:
    return (
        f'<div><div style="font-size:0.75rem;color:var(--text-muted);">{label}</div>'
        f'<div style="{_MONO}font-size:0.88rem;font-weight:600;">{value}</div></div>'
    )


def _phase(t: TelemetrySnapshot) -> tuple[str, str]:
    label, color = {
        "idle": ("Idle", MUTED),
        "loading_model": ("Loading model", WARN),
        "thinking": ("Thinking", WARN),
        "generating": ("Writing", GOOD),
        "calling_tool": (f"Running {t.active_tool or 'tool'}", ACCENT),
        "fallback_switch": (f"Fallback to {t.active_model}", WARN),
        "paused": ("Paused", WARN),
        "completed": ("Complete", GOOD),
        "error": ("Error", BAD),
    }.get(t.phase, (t.phase.replace("_", " ").capitalize(), MUTED))
    if t.tool_strikes > 0 and t.phase not in ("idle", "completed", "error"):
        label += f" (tool strike {t.tool_strikes})"
    return label, color


class TelemetryBar:
    """Compact, live-updating telemetry strip."""

    def __init__(self) -> None:
        self.container = ui.html("", sanitize=False).classes("w-full")

    def update(self, t: TelemetrySnapshot) -> None:
        color = ROLE_META[t.active_role]["color"] if t.active_role else ACCENT
        used, limit = t.prompt_tokens + t.turn_completion_tokens, max(t.num_ctx, 1)
        percent = min(100.0, used / limit * 100.0)
        bar = GOOD if percent < 70 else WARN if percent < 90 else BAD
        first_token = "–"
        if t.ttft_ms > 0:
            first_token = f"{t.ttft_ms / 1000:.2f}s" if t.ttft_ms >= 1000 else f"{int(t.ttft_ms)}ms"

        self.container.content = f"""
        <div class="studio-card" style="padding:10px 18px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px 28px;">
          <div style="display:flex;align-items:center;gap:16px;">
            <div style="{_MONO}font-size:1.35rem;font-weight:600;min-width:7.2em;">{t.tokens_per_sec:.1f}<span style="font-size:0.75rem;font-weight:400;color:var(--text-muted);"> tok/s</span></div>
            {_sparkline(t.tps_history, color)}
          </div>
          <div style="flex:1;min-width:210px;max-width:320px;">
            <div style="display:flex;justify-content:space-between;gap:12px;font-size:0.75rem;color:var(--text-muted);margin-bottom:5px;">
              <span>Context</span><span style="{_MONO}">{used:,} / {limit:,}</span>
            </div>
            <div style="height:6px;background:var(--bg-hover);border-radius:999px;overflow:hidden;">
              <div style="height:100%;width:{percent:.1f}%;background:{bar};border-radius:999px;transition:width 0.3s ease;"></div>
            </div>
          </div>
          <div style="display:flex;gap:24px;flex-wrap:wrap;">
            {_stat("Step tokens", f"{t.completion_tokens:,}")}
            {_stat("Run tokens", f"{t.total_prompt_tokens + t.total_completion_tokens:,}")}
            {_stat("First token", first_token)}
            {_stat("Elapsed", fmt_duration(t.elapsed_sec) if t.elapsed_sec else "–")}
          </div>
          {pill(*_phase(t), dot=True)}
        </div>
        """
