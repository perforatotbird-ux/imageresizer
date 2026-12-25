@echo off
rem Create a ZIP backup of the application in .\backups\
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" tools\backup_app.py --verify %*
) else (
    python tools\backup_app.py --verify %*
)
if errorlevel 1 pause
