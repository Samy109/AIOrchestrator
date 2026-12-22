"""Real-time telemetry HUD with tok/s readout, SVG sparkline, context usage, and TTFT."""
from __future__ import annotations

import html

from nicegui import ui

from orchestrator.models import ROLE_META, TelemetrySnapshot


def _build_sparkline_svg(values: list[float], color: str) -> str:
    w, h = 148, 30
    if len(values) < 2:
        return (
            f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<line x1="0" y1="{h - 4}" x2="{w}" y2="{h - 4}" stroke="{color}" '
            f'stroke-opacity="0.25" stroke-width="1.5" stroke-dasharray="3 3"/></svg>'
        )
    vmax = max(max(values), 1.0)
    vmin = 0.0
    span = max(vmax - vmin, 1.0)
    step = w / (len(values) - 1)
    pts = []
    for i, v in enumerate(values):
        x = i * step
        y = h - 3 - ((v - vmin) / span) * (h - 6)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"0,{h} {poly} {w},{h}"
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<polygon points="{area}" fill="{color}" fill-opacity="0.16"/>'
        f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        f"</svg>"
    )


class TelemetryBar:
    """Compact, live-updating telemetry strip."""

    def __init__(self) -> None:
        self.container = ui.html("", sanitize=False).classes("w-full")

    def update(self, t: TelemetrySnapshot) -> None:
        color = ROLE_META[t.active_role]["color"] if t.active_role else "#06b6d4"

        phase_map = {
            "idle": ("Idle", "#64748b"),
            "loading_model": ("Loading Model into VRAM...", "#a855f7"),
            "thinking": ("Reasoning / Thinking...", "#f59e0b"),
            "generating": ("Streaming Tokens", "#10b981"),
            "calling_tool": (f"Tool: {t.active_tool or 'calling...'}", "#06b6d4"),
            "fallback_switch": (f"Fallback → {t.active_model}", "#f97316"),
            "paused": ("Paused", "#f59e0b"),
            "completed": ("Complete", "#10b981"),
            "error": ("Error", "#f43f5e"),
        }
        phase_label, phase_color = phase_map.get(t.phase, (t.phase.title(), "#64748b"))
        if t.tool_strikes > 0 and t.phase not in ("idle", "completed", "error"):
            phase_label = f"{phase_label} (Tool Strike {t.tool_strikes})"

        ctx_used = t.prompt_tokens + t.turn_completion_tokens
        ctx_limit = max(t.num_ctx, 1)
        ctx_pct = min(100.0, (ctx_used / ctx_limit) * 100.0)
        ctx_bar_color = "#10b981" if ctx_pct < 70 else ("#f59e0b" if ctx_pct < 90 else "#f43f5e")

        total_tokens = t.total_prompt_tokens + t.total_completion_tokens
        ttft_str = f"{t.ttft_ms / 1000:.2f}s" if t.ttft_ms >= 1000 else f"{int(t.ttft_ms)}ms"
        spark = _build_sparkline_svg(t.tps_history, color)

        self.container.content = f"""
        <div class="studio-card" style="padding:10px 16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;">
          <!-- Speed & Sparkline -->
          <div style="display:flex;align-items:center;gap:14px;">
            <div>
              <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-muted);">Speed</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:1.12rem;font-weight:700;color:{color};">
                {t.tokens_per_sec:.1f} <span style="font-size:0.72rem;font-weight:500;color:var(--text-muted);">tok/s</span>
              </div>
            </div>
            {spark}
          </div>

          <!-- Context Usage -->
          <div style="min-width:170px;">
            <div style="display:flex;justify-content:space-between;font-size:0.68rem;color:var(--text-muted);margin-bottom:4px;">
              <span style="text-transform:uppercase;letter-spacing:0.06em;">Context Window</span>
              <span style="font-family:'JetBrains Mono',monospace;">{ctx_used:,} / {ctx_limit:,}</span>
            </div>
            <div style="height:6px;background:var(--bg-elevated);border-radius:999px;overflow:hidden;">
              <div style="height:100%;width:{ctx_pct:.1f}%;background:{ctx_bar_color};border-radius:999px;transition:width 0.3s ease;"></div>
            </div>
          </div>

          <!-- Counters -->
          <div style="display:flex;align-items:center;gap:18px;flex-wrap:wrap;">
            <div>
              <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-muted);">Step Tokens</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;font-weight:600;color:var(--text-primary);">{t.completion_tokens:,}</div>
            </div>
            <div>
              <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-muted);">Run Total</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;font-weight:600;color:var(--text-primary);">{total_tokens:,}</div>
            </div>
            <div>
              <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-muted);">TTFT</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;font-weight:600;color:var(--text-primary);">{ttft_str}</div>
            </div>
            <div>
              <div style="font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-muted);">Elapsed</div>
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;font-weight:600;color:var(--text-primary);">{t.elapsed_sec:.1f}s</div>
            </div>
          </div>

          <!-- Phase Pill -->
          <div style="display:inline-flex;align-items:center;gap:7px;padding:4px 11px;border-radius:999px;
                      background:{phase_color}1c;border:1px solid {phase_color}44;">
            <span style="width:7px;height:7px;border-radius:999px;background:{phase_color};"></span>
            <span style="font-size:0.75rem;font-weight:600;color:{phase_color};">{html.escape(phase_label)}</span>
          </div>
        </div>
        """
