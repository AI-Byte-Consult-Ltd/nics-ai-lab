@echo off
rem NICS Trading nightly self-learning cycle (download -> learn -> compare -> keep the better model).
rem Needs NICS_DATA_URL and NICS_DATA_KEY set once with setx (see docs/laptop-guide-ru.md).
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
git pull --ff-only origin main >> logs\self_learn.txt 2>&1
venv\Scripts\python.exe scripts\self_learn.py %* >> logs\self_learn.txt 2>&1
