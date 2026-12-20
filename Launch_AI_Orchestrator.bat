@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    title AI Orchestrator - First Time Setup
    echo Setting up AI Orchestrator desktop app...
    python -m venv .venv
    if errorlevel 1 (
        echo [Error] Could not create virtual environment. Ensure Python is installed and on PATH.
        pause
        exit /b 1
    )
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [Error] Dependency installation failed.
        pause
        exit /b 1
    )
)

start "" ".venv\Scripts\pythonw.exe" main.py
endlocal
