@echo off
setlocal EnableDelayedExpansion
title AI Orchestrator - GPU Full Speed
rem Stops the NVIDIA driver from dropping clocks while a model is split between GPU and CPU.
rem Usage: GPU_Full_Speed.bat [on^|off]. Stays within stock clocks. A restart restores the defaults.

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [Error] nvidia-smi was not found. This needs an NVIDIA GPU and driver.
    pause
    exit /b 1
)

set "MODE=%~1"
if not defined MODE (
    echo   1. Full speed: keep GPU clocks high
    echo   2. Default: let the driver manage clocks
    choice /c 12 /n /m "Choose 1 or 2: "
    if errorlevel 2 (set "MODE=off") else (set "MODE=on")
)

net session >nul 2>&1
if errorlevel 1 (
    echo Asking for administrator rights...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -ArgumentList '%MODE%' -Verb RunAs"
    exit /b
)

set "FAILED="
for /f "tokens=1-3 delims=, " %%a in ('nvidia-smi --query-gpu^=index^,clocks.max.graphics^,clocks.max.memory --format^=csv^,noheader^,nounits') do (
    if /i "%MODE%"=="off" (
        nvidia-smi -i %%a -rgc || set "FAILED=1"
        nvidia-smi -i %%a -rmc || set "FAILED=1"
    ) else (
        set /a "GMIN=%%b*75/100", "MMIN=%%c*90/100"
        nvidia-smi -i %%a -lgc !GMIN!,%%b || set "FAILED=1"
        nvidia-smi -i %%a -lmc !MMIN!,%%c || set "FAILED=1"
    )
)

echo.
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv
echo.
if defined FAILED (echo [Warning] At least one setting was refused; see the messages above.) else (echo Done.)
pause
