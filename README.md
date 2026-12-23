# AI Orchestrator

A native desktop studio, written in Python, for orchestrating **local Ollama models** across a 4-agent engineering team: **Team Director**, **Lead Engineer**, **QA Specialist**, and **Final Design Review**.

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

- **Native Ollama Tool Calling & 3-Strike Fallback**: Every role uses strict native Ollama tool calling (`set_plan_overview`, `add_design_task`, `finalize_design_plan`, `write_file`, `edit_file`, line-numbered `read_file`, `search_in_files`, `list_project_files`, `run_command` for live builds/tests, `submit_task_deliverable`, `submit_qa_verdict`, `submit_design_review`). If a model fails tool calling 3 times, the harness automatically switches to a fallback model to complete that step.
- **Targeted replanning**: When the final review rejects a build, the Director adds only what has to change. Finished tasks stay done.
- **Self-Correcting Local LLM Harness**: Built-in real-time verbatim repetition-loop breaker, redundant re-read loop guard, graceful final-turn tool lock, automatic context-window budget trimming (preserving `system` + `user` messages), `read_file` path-suggestion hints, universal resume from any task/state, and automatic VRAM model unloading between role switches (dual-GPU friendly).
- **Per-Role Local Model & Context Limit (`num_ctx`) Control**: Assign any locally installed Ollama model to each role, set custom context limits (`4K`–`256K` presets or custom values, used in full), temperature, `keep_alive`, thinking level, and optional custom system prompts.
- **Full Real-Time Streaming & Telemetry**: Live **Thinking** and **Output** panes that follow new text until you scroll up (with `Ctrl+A` / `Ctrl+C` and Copy buttons), rolling `tok/s` readout & sparkline, context window usage bar, TTFT, elapsed time, and VRAM status.
- **Visual Pipeline & Task Tracker**: Animated 4-node workflow bar showing active models, cycle, task and revision counts, paired with the Director's interactive task plan sidebar.
- **Project Folder Creation & Direct Disk Writes**: Browse or create a target project folder (with native Windows OS folder picker), automatically write generated files safely inside it, and inspect them in the live **Project Files** explorer.
- **Engineer ↔ QA Revision Diffs**: Color-coded unified diffs across iterations and macro cycles alongside the QA feedback that triggered each revision.
- **Light, Dark or System theme**: Pick one in the top bar. The Windows title bar follows it, and System follows Windows.
- **Native Windows app**: `pywebview` + `NiceGUI` window with system fonts and no web requests of its own, optional sounds, run history, and `.md` / `.json` export.

## Quick Start (Windows)

1. Install [Python 3.11+](https://www.python.org/) and [Ollama](https://ollama.com/) (with at least one local model pulled, e.g. `ollama pull qwen2.5-coder:14b`).
2. Double-click **`Launch_AI_Orchestrator.bat`** — on first launch it automatically creates `.venv`, installs dependencies, and opens the native desktop app.

### Manual Launch
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Getting the Most Speed

- **Give roles that share a model the same context limit.** Ollama reloads a model whenever `num_ctx` changes, so a mismatch means a full reload at every Engineer ↔ QA handoff. The app warns you when this happens.
- **Size the context to what you need.** A larger `num_ctx` takes VRAM away from the model itself, and whatever no longer fits runs from much slower system RAM. `ollama ps` shows the split.
- **Check where the time goes.** Each entry in the *Handoffs and verdicts* list reports its turns, model time, prompt processing and model loading.
- **Keep NVIDIA clocks up when a model does not fit in VRAM.** While part of a model runs on the CPU, the driver sees a mostly idle GPU and cuts its clocks. On two RTX 4070 Ti SUPERs, a 95B model sank to 12 tok/s within 35 seconds of each reply; with clocks locked it held 40. `GPU_Full_Speed.bat` locks the clocks near their stock maximum and installs a startup task that reapplies this after restarts and sleep. It asks for admin rights; run it again and choose 2 to remove the task and restore the defaults. Expect higher idle power while it is on.
- **Lower Thinking for routine roles** in *Settings* if you accept less reasoning there. The default leaves it to the model.

## Safety

`run_command` runs with your own user account inside the project folder. It blocks a few classic destructive commands, but it is **not a sandbox**: turn it off in *Settings* if you do not trust the model or the prompt.

## Tests

```bash
.venv\Scripts\python -m unittest
```
