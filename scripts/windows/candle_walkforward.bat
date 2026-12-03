@echo off
rem NICS Trading as its own trader, honest check week by week: for each of the last 4 full weeks a
rem fresh model is trained only on what was known before that week. Several trainings: hours.
rem Result: experiments\trading\nics-trading-nano\shadow\candle_walkforward_last.txt
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
git pull --ff-only origin main >> logs\candle_trader.txt 2>&1
venv\Scripts\python.exe scripts\candle_trader.py walkforward %* >> logs\candle_trader.txt 2>&1
type experiments\trading\nics-trading-nano\shadow\candle_walkforward_last.txt
