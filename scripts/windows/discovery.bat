@echo off
rem Self-research on a rule: the lab forms hypotheses itself, tests them on later history, keeps every result
rem (research, nothing is sent to trading). Default rule: close beyond the 20-bar channel. Add --rule all for all five.
rem Result: experiments\research\discovery_<rule>_last.txt and hypothesis_ledger.jsonl; summary goes to the private dashboard.
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
chcp 65001 >nul
git pull --ff-only origin main
venv\Scripts\python.exe scripts\discovery_research.py %*
pause
