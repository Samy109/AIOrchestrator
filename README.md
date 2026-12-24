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
- **Online lookups with prompt-injection protection**: The Director and Engineer can check current package versions, search the web and read pages. See [Lookups](#lookups).
- **Offline programming reference**: Download official docs from DevDocs or add your own books, and agents search them without a connection. Docs for the language or tool a question names are searched first.
- **Engineer ↔ QA Revision Diffs**: Color-coded unified diffs across iterations and macro cycles alongside the QA feedback that triggered each revision.
- **Light, Dark or System theme**: Pick one in the top bar. The Windows title bar follows it, and System follows Windows.
- **Native Windows app**: `pywebview` + `NiceGUI` window with system fonts, optional sounds, run history, and `.md` / `.json` export.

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

## Lookups

Everything is under *Settings > Lookups*, and one switch turns off all online access.

| Source | Needs | What agents get |
| --- | --- | --- |
| Package versions (Maven Central, npm, PyPI) | Nothing | Version numbers and dates only, with a warning for very new packages |
| Web search and pages | A [Tavily key](https://app.tavily.com) (1,000 free searches a month) or an [Ollama key](https://ollama.com/settings/keys) with paid credits | A short answer written by the isolated reader |
| Offline docs ([DevDocs](https://devdocs.io)) and your own books | A download, or files in the books folder | The same |

Questions go to the search service your key belongs to. The key is encrypted for your Windows account and never written to `config.json`.

### How prompt injection is contained

A web page can contain text written to take over an AI. No filter catches all of it, so the design assumes some gets through and limits what it can do:

1. **Agents never see outside text.** A separate model call reads it, with no tools, no project files and no history. It can only fill in a short form.
2. **Text is checked on the way in and out.** Hidden characters and forged chat markup are removed. Pages and answers that address an AI are dropped, and the live view says so.
3. **Agents cannot leak through lookups.** They open numbered search results or links you wrote, never an address of their own. Questions containing paths, keys, email addresses or your user name are refused.
4. **QA and Design Review have no lookups**, so they judge the work without outside influence.
5. **Strict rules apply in code, not in prompts,** in every run. `run_command` accepts only local build, test and project-file commands. `run_script` runs inline Python and PowerShell that can work with the project's files but is stopped if it goes online, starts another program or leaves the folder. Agents cannot add package repositories, or write Git hooks, editor tasks and similar files unless you ask for them by name.
6. **Commands receive no secrets** from your environment, and the app window cannot load anything from the internet.

Every source used is listed in the exported design.

## Safety

Commands run with your own user account. The rules above make misuse much harder, but this is **not a sandbox**: code that agents write into the project runs when it is built or tested, and it can use the network. The limits on inline scripts stop straying and known tricks, not code built to break out of its own process. A page can also simply be wrong, and packages from official registries can be malicious. Turn commands off in *Settings*, or use a virtual machine, for work you do not trust.

## License

[MIT](LICENSE).
