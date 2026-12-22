"""Studio theme CSS, dark/light tokens, and smooth animations."""
from __future__ import annotations

STUDIO_CSS = """
<!-- Loaded without blocking, so the studio opens instantly offline with system fonts -->
<link rel="stylesheet" media="print" onload="this.media='all'"
  href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap">
<style>
  :root {
    --bg-canvas: #f8fafc;
    --bg-surface: #ffffff;
    --bg-elevated: #f1f5f9;
    --border-subtle: rgba(15, 23, 42, 0.09);
    --border-strong: rgba(15, 23, 42, 0.16);
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --code-bg: #f1f5f9;
    --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  }

  body.body--dark {
    --bg-canvas: #090d16;
    --bg-surface: #111827;
    --bg-elevated: #1a2335;
    --border-subtle: rgba(148, 163, 184, 0.12);
    --border-strong: rgba(148, 163, 184, 0.24);
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --code-bg: #0d1321;
    --shadow-card: 0 4px 20px rgba(0, 0, 0, 0.35);
  }

  body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary);
    transition: background-color 0.2s ease, color 0.2s ease;
  }

  code, pre, .font-mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
  }

  .studio-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    box-shadow: var(--shadow-card);
    transition: border-color 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;
  }

  .studio-card-elevated {
    background-color: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
  }

  .studio-border {
    border-color: var(--border-subtle) !important;
  }

  .text-studio-primary { color: var(--text-primary); }
  .text-studio-secondary { color: var(--text-secondary); }
  .text-studio-muted { color: var(--text-muted); }

  /* Active agent node pulse */
  @keyframes pulseRing {
    0% { box-shadow: 0 0 0 0 var(--pulse-color, rgba(139, 92, 246, 0.45)); }
    70% { box-shadow: 0 0 0 8px rgba(139, 92, 246, 0); }
    100% { box-shadow: 0 0 0 0 rgba(139, 92, 246, 0); }
  }

  .agent-node-active {
    animation: pulseRing 2s infinite cubic-bezier(0.4, 0, 0.6, 1);
  }

  /* Streaming cursor blink */
  @keyframes cursorBlink {
    0%, 49% { opacity: 1; }
    50%, 100% { opacity: 0; }
  }
  .stream-cursor {
    display: inline-block;
    width: 8px;
    height: 15px;
    background: #06b6d4;
    border-radius: 2px;
    margin-left: 4px;
    vertical-align: middle;
    animation: cursorBlink 0.9s infinite;
  }
  .stream-cursor-think {
    display: inline-block;
    width: 7px;
    height: 13px;
    background: #f59e0b;
    border-radius: 2px;
    margin-left: 4px;
    vertical-align: middle;
    animation: cursorBlink 0.9s infinite;
  }

  /* Markdown polish */
  .studio-markdown {
    color: var(--text-primary);
    line-height: 1.65;
    font-size: 0.92rem;
  }
  .studio-markdown h1, .studio-markdown h2, .studio-markdown h3 {
    font-weight: 600;
    margin-top: 1.1em;
    margin-bottom: 0.45em;
    color: var(--text-primary);
  }
  .studio-markdown pre {
    background: var(--code-bg) !important;
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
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
  .studio-markdown pre code {
    background: transparent;
    padding: 0;
  }

  /* Diff viewer styling */
  .diff-container {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.5;
    background: var(--code-bg);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    overflow-x: auto;
    padding: 10px 0;
  }
  .diff-line {
    padding: 1px 14px;
    white-space: pre;
  }
  .diff-add { background: rgba(16, 185, 129, 0.14); color: #10b981; }
  .diff-del { background: rgba(244, 63, 94, 0.14); color: #f43f5e; }
  .diff-hunk { background: rgba(59, 130, 246, 0.12); color: #3b82f6; font-weight: 600; }

  .console-selectable {
    user-select: text !important;
    -webkit-user-select: text !important;
    cursor: text;
    outline: none;
  }
  .console-selectable:focus {
    box-shadow: inset 0 0 0 1px rgba(6, 182, 212, 0.45);
    border-radius: 10px;
  }

  /* Subtle scrollbars */
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.28);
    border-radius: 999px;
  }
  ::-webkit-scrollbar-thumb:hover {
    background: rgba(148, 163, 184, 0.48);
  }
</style>
"""
