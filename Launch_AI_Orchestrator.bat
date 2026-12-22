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
)

rem Install when requirements changed, or when an earlier install was interrupted
fc /b requirements.txt ".venv\requirements.installed" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        ".venv\Scripts\python.exe" -c "import nicegui, webview, httpx, pydantic" >nul 2>&1
        if errorlevel 1 (
            echo [Error] Dependency installation failed.
            pause
            exit /b 1
        )
    ) else (
        copy /y requirements.txt ".venv\requirements.installed" >nul
    )
)

start "" ".venv\Scripts\pythonw.exe" main.py
endlocal
