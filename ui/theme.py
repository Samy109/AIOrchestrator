"""Studio theme: color tokens for light and dark, shared styles, and small HTML helpers."""
from __future__ import annotations

import html

# Page background per theme; the native window paints this before the page loads
CANVAS = {"light": "#f3f4f1", "dark": "#121412"}

# Semantic colors. Each resolves to a readable shade in both themes.
ACCENT = "var(--accent)"
GOOD = "var(--good)"
WARN = "var(--warn)"
BAD = "var(--bad)"
MUTED = "var(--text-muted)"

SCORE_COLORS = {True: GOOD, False: BAD}


def tint(color: str, percent: int = 14) -> str:
    """A translucent wash of a theme color."""
    return f"color-mix(in srgb, {color} {percent}%, transparent)"


def pill(text: str, color: str = "", dot: bool = False) -> str:
    """HTML for a small status pill. The text is escaped."""
    style = f' style="--c:{color}"' if color else ""
    marker = '<span class="studio-dot"></span>' if dot else ""
    return f'<span class="studio-pill"{style}>{marker}{html.escape(text)}</span>'


def fmt_duration(seconds: float) -> str:
    total = int(seconds)
    hours, minutes, secs = total // 3600, total % 3600 // 60, total % 60
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{seconds:.1f}s"


STUDIO_CSS = (
    """
<style>
  :root {
    color-scheme: light;
    --bg-canvas: """
    + CANVAS["light"]
    + """;
    --bg-surface: #ffffff;
    --bg-elevated: #f7f8f5;
    --bg-hover: #e8eae4;
    --border-subtle: rgba(24, 32, 22, 0.12);
    --border-strong: rgba(24, 32, 22, 0.26);
    --text-primary: #191e18;
    --text-secondary: #434b41;
    --text-muted: #5f685c;
    --code-bg: #f6f7f4;
    --accent: #276b3f;
    --on-accent: #ffffff;
    --good: #276b3f;
    --warn: #805900;
    --bad: #b0342a;
    --role-director: #88398f;
    --role-engineer: #a14a14;
    --role-qa: #766000;
    --role-review: #ab2c52;
    --font-ui: 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif;
    --font-mono: 'Cascadia Mono', 'Cascadia Code', Consolas, ui-monospace, monospace;
  }

  body.body--dark {
    color-scheme: dark;
    --bg-canvas: """
    + CANVAS["dark"]
    + """;
    --bg-surface: #1a1d1a;
    --bg-elevated: #222622;
    --bg-hover: #2c312b;
    --border-subtle: rgba(230, 240, 226, 0.10);
    --border-strong: rgba(230, 240, 226, 0.24);
    --text-primary: #ebeee8;
    --text-secondary: #bcc3b8;
    --text-muted: #949d90;
    --code-bg: #151815;
    --accent: #84c78e;
    --on-accent: #0f1810;
    --good: #84c78e;
    --warn: #e2b552;
    --bad: #f08a7b;
    --role-director: #d6a0da;
    --role-engineer: #e79f6b;
    --role-qa: #d9c25f;
    --role-review: #f0929f;
  }

  /* Quasar components follow the same tokens (NiceGUI sets these inline, hence !important) */
  body {
    --q-primary: var(--accent) !important;
    --q-secondary: var(--text-secondary) !important;
    --q-accent: var(--accent) !important;
    --q-positive: var(--good) !important;
    --q-negative: var(--bad) !important;
    --q-warning: var(--warn) !important;
    --q-info: var(--text-primary) !important;
    --q-dark: var(--bg-surface) !important;
    --q-dark-page: var(--bg-canvas) !important;
    font-family: var(--font-ui);
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary);
  }
  /* This layer is the one whose !important rules beat Quasar's */
  @layer overrides {
    .bg-primary, .bg-positive, .bg-negative, .bg-warning { color: var(--on-accent) !important; }
    .bg-info { color: var(--bg-canvas) !important; }
    /* Ordinary buttons stay neutral, so the accent marks only the main action */
    .q-btn--flat.text-primary, .q-btn--outline.text-primary { color: var(--text-primary) !important; }
    .studio-segment .q-btn { color: var(--text-muted) !important; }
    .studio-segment .q-btn.is-active { color: var(--accent) !important; }
  }
  .q-btn { text-transform: none; letter-spacing: 0; font-weight: 600; border-radius: 8px; }
  .q-btn--round { border-radius: 50%; }
  .q-btn__content { flex-wrap: nowrap; }
  .q-btn .q-icon { font-size: 18px; }
  .q-btn .on-left { margin-right: 7px; }
  .q-btn--outline::before { border-color: var(--border-strong) !important; }
  .q-tab { text-transform: none; letter-spacing: 0; border-radius: 8px 8px 0 0; }
  .q-tab__label { font-weight: 600; }
  .q-field--outlined .q-field__control { border-radius: 8px; }
  .q-field--outlined .q-field__control:before { border-color: var(--border-strong) !important; }
  .q-menu { border: 1px solid var(--border-subtle); border-radius: 8px; }
  .q-tooltip { background: var(--text-primary); color: var(--bg-canvas); font-size: 12px; }
  .q-btn:focus-visible, .q-tab:focus-visible, [tabindex="0"]:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  code, pre, .font-mono { font-family: var(--font-mono) !important; }
  .font-mono { font-variant-numeric: tabular-nums; }

  .studio-header {
    background: var(--bg-surface);
    border-bottom: 1px solid var(--border-subtle);
    color: var(--text-primary);
  }
  .studio-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    box-shadow: none;
  }
  .studio-card-elevated {
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    box-shadow: none;
  }
  .studio-border { border-color: var(--border-subtle) !important; }
  .studio-scroll { display: block; overflow-y: auto; overscroll-behavior: contain; }
  .studio-row { border-radius: 7px; cursor: pointer; }
  .studio-row:hover { background: var(--bg-hover); }
  .studio-row-selected, .studio-row-selected:hover {
    background: color-mix(in srgb, var(--accent) 16%, transparent);
    color: var(--accent);
  }
  .studio-clickable { cursor: pointer; transition: border-color 0.15s ease; }
  .studio-clickable:hover { border-color: var(--border-strong) !important; }

  .text-studio-primary { color: var(--text-primary); }
  .text-studio-secondary { color: var(--text-secondary); }
  .text-studio-muted { color: var(--text-muted); }
  .text-studio-accent { color: var(--accent); }
  .text-studio-good { color: var(--good); }
  .text-studio-warn { color: var(--warn); }
  .text-studio-bad { color: var(--bad); }

  .studio-heading { font-size: 0.8rem; font-weight: 600; color: var(--text-secondary); }

  .studio-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
    color: var(--c, var(--text-secondary));
    background: color-mix(in srgb, var(--c, var(--text-muted)) 15%, transparent);
  }
  .studio-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
    background: var(--c, currentColor);
  }

  /* Theme switch: three joined buttons, the active one filled */
  .studio-segment { background: var(--bg-elevated); border-radius: 9px; padding: 2px; gap: 2px; }
  .studio-segment .q-btn { border-radius: 7px; padding: 3px 8px; }
  .studio-segment .q-btn.is-active { background: var(--bg-surface); box-shadow: 0 0 0 1px var(--border-subtle); }

  /* The prompt box grows with its text, up to a limit that keeps the workspace on screen */
  .studio-prompt textarea { max-height: 200px; overflow-y: auto !important; }
  .studio-prompt-summary {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
    overflow: hidden;
  }

  /* Active agent card */
  @keyframes agentPulse {
    0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--c) 40%, transparent); }
    70%, 100% { box-shadow: 0 0 0 7px transparent; }
  }
  .agent-node { border: 1px solid var(--border-subtle); border-radius: 9px; }
  .agent-node-active {
    border-color: var(--c) !important;
    background: color-mix(in srgb, var(--c) 11%, transparent);
    animation: agentPulse 2.2s infinite ease-out;
  }

  @keyframes cursorBlink {
    0%, 49% { opacity: 1; }
    50%, 100% { opacity: 0; }
  }
  .stream-live > :last-child pre::after {
    content: '';
    display: inline-block;
    width: 7px;
    height: 1em;
    margin-left: 3px;
    border-radius: 1px;
    vertical-align: text-bottom;
    background: var(--accent);
    animation: cursorBlink 1s infinite;
  }

  /* Live text panes. Each follows new text until the reader scrolls up. */
  .studio-follow { overflow-y: auto; overscroll-behavior: contain; padding: 12px 16px; outline: none; }
  .studio-follow pre {
    margin: 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    font-size: 0.8rem;
    line-height: 1.6;
    color: var(--text-primary);
  }
  .studio-follow.is-quiet pre { color: var(--text-secondary); }
  .studio-follow .turn-mark { color: var(--warn); font-weight: 600; }

  .studio-markdown { color: var(--text-primary); line-height: 1.65; font-size: 0.92rem; }
  .studio-markdown h1, .studio-markdown h2, .studio-markdown h3 {
    font-weight: 600;
    line-height: 1.3;
    margin-top: 1.1em;
    margin-bottom: 0.45em;
    color: var(--text-primary);
  }
  .studio-markdown h1 { font-size: 1.35rem; }
  .studio-markdown h2 { font-size: 1.15rem; }
  .studio-markdown h3 { font-size: 1rem; }
  .studio-markdown a { color: var(--accent); }
  .studio-markdown pre {
    background: var(--code-bg) !important;
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 12px 14px;
    overflow-x: auto;
    font-size: 0.83rem;
  }
  .studio-markdown code {
    background: var(--bg-elevated);
    padding: 2px 5px;
    border-radius: 5px;
    font-size: 0.85em;
  }
  .studio-markdown pre code { background: transparent; padding: 0; }

  /* Code colors from the studio palette instead of the Pygments defaults */
  .codehilite span { color: inherit !important; font-weight: 400 !important; background: none !important; border: 0 !important; }
  .codehilite span[class^="k"], .codehilite span.nt, .codehilite span.ow { color: var(--role-director) !important; }
  .codehilite span[class^="s"] { color: var(--good) !important; }
  .codehilite span[class^="m"], .codehilite span.il { color: var(--role-engineer) !important; }
  .codehilite span.nc, .codehilite span.nf, .codehilite span.nd, .codehilite span.na { color: var(--role-qa) !important; }
  .codehilite span[class^="c"] { color: var(--text-muted) !important; font-style: italic; }

  .diff-container {
    font-family: var(--font-mono);
    font-size: 0.8rem;
    line-height: 1.5;
    background: var(--code-bg);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    overflow-x: auto;
    padding: 10px 0;
  }
  .diff-line { padding: 1px 14px; white-space: pre; width: max-content; min-width: 100%; }
  .diff-add { background: color-mix(in srgb, var(--good) 14%, transparent); color: var(--good); }
  .diff-del { background: color-mix(in srgb, var(--bad) 14%, transparent); color: var(--bad); }
  .diff-hunk { background: var(--bg-elevated); color: var(--text-muted); font-weight: 600; }

  .console-selectable { user-select: text !important; -webkit-user-select: text !important; cursor: text; }

  ::-webkit-scrollbar { width: 9px; height: 9px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 999px;
    border: 2px solid transparent;
    background-clip: padding-box;
  }
  ::selection { background: color-mix(in srgb, var(--accent) 32%, transparent); }

  @media (prefers-reduced-motion: reduce) {
    .agent-node-active, .stream-live > :last-child pre::after { animation: none; }
  }
</style>
"""
)

# Reports the theme actually showing (System resolves in the browser), so the title bar can match it
THEME_WATCH_JS = """
<script>
document.addEventListener('DOMContentLoaded', () => {
  let last = null;
  const report = () => {
    const dark = document.body.classList.contains('body--dark');
    if (dark === last || !window.emitEvent) return;
    last = dark;
    emitEvent('studio_theme', dark);
  };
  new MutationObserver(report).observe(document.body, {attributes: true, attributeFilter: ['class']});
  const wait = setInterval(() => { report(); if (last !== null) clearInterval(wait); }, 200);
});
</script>
"""

# A link an agent wrote can carry data in its address, so the full address is shown before anything opens
LINK_GUARD_JS = """
<script>
document.addEventListener('click', (event) => {
  const link = event.target.closest('.studio-markdown a[href]');
  if (link && !link.getAttribute('href').startsWith('#') && !confirm('Open this link from an agent?\\n\\n' + link.href)) {
    event.preventDefault();
    event.stopPropagation();
  }
}, true);
</script>
"""
