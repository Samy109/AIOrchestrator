# AI Orchestrator — Local Ollama Studio

A 100% Python native desktop studio for orchestrating **local Ollama models** across a 4-agent engineering team: **Team Director**, **Lead Engineer**, **QA Specialist**, and **Final Design Review**.

## How It Works

```mermaid
flowchart LR
    Start(["User Prompt & Folder"]) --> Director["1. Director: Plan & Tasks"]
    Director --> Engineer["2. Engineer: Build & Write Files"]
    Engineer --> QA["3. QA: Audit Task"]
    QA -- "FAIL: Revise" --> Engineer
    QA -- "PASS" --> Next{"More Tasks?"}
    Next -- "Yes" --> Engineer
    Next -- "No" --> Review["4. Design Review: Full Audit"]
    Review -- "REJECTED: Replan" --> Director
    Review -- "APPROVED" --> Done(["Complete Deliverable"])
```

## Features

- **Native Ollama Tool Calling & 3-Strike Fallback**: Every role uses strict native Ollama tool calling (`set_plan_overview`, `add_design_task`, `finalize_design_plan`, `write_file`, `edit_file`, line-numbered `read_file`, `search_in_files`, `list_project_files`, sandboxed `run_command` for live builds/tests, `submit_task_deliverable`, `submit_qa_verdict`, `submit_design_review`). If a model fails tool calling 3 times, the harness automatically switches to a fallback model to complete that step.
- **Self-Correcting Local LLM Harness**: Built-in real-time verbatim repetition-loop breaker, redundant re-read loop guard, graceful final-turn tool lock, automatic context-window budget trimming (preserving `system` + `user` messages), `read_file` path-suggestion hints, universal resume from any task/state, and automatic VRAM model unloading between role switches (dual-GPU friendly).
- **Per-Role Local Model & Context Limit (`num_ctx`) Control**: Assign any locally installed Ollama model to each role, set custom context limits (`4K`–`256K` presets or custom values), temperature, `keep_alive`, and optional custom system prompts.
- **Full Real-Time Streaming & Telemetry**: Always-visible live **Thinking / Reasoning** stream, live output & tool console (with `Ctrl+A` / `Ctrl+C` and one-click Copy buttons), rolling `tok/s` readout & sparkline, context window usage bar, TTFT, elapsed time, and VRAM status.
- **Visual Pipeline & Task Tracker**: Animated 4-node workflow bar showing active models and loop counters (`Cycle`, `Task`, `Engineer ↔ QA Loop`), paired with the Director's interactive task plan sidebar.
- **Project Folder Creation & Direct Disk Writes**: Browse or create a target project folder (with native Windows OS folder picker), automatically write generated files safely inside it, and inspect them in the live **Project Files** explorer.
- **Engineer ↔ QA Revision Diffs**: Color-coded unified diffs across iterations and macro cycles alongside the QA feedback that triggered each revision.
- **Desktop Polish**: Native Windows desktop window (`pywebview` + `NiceGUI`), Dark/Light theme toggle, synthesized Web Audio studio chimes, run history persistence, and one-click `.md` / `.json` export.

## Quick Start (Windows)

1. Install [Python 3.11+](https://www.python.org/) and [Ollama](https://ollama.com/) (with at least one local model pulled, e.g. `ollama pull qwen2.5-coder:14b`).
2. Double-click **`Launch_AI_Orchestrator.bat`** — on first launch it automatically creates `.venv`, installs dependencies, and opens the native desktop app.

### Manual Launch
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```
