@echo off
title AI Orchestrator - GPU Full Speed
rem Keeps NVIDIA clocks high, also after restarts. Usage: GPU_Full_Speed.bat [on^|off]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\gpu_full_speed.ps1" %1
if errorlevel 1 pause
