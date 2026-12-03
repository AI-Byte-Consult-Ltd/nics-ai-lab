@echo off
rem NICS Trading as its own trader: learn on every candle (long and short, same stop and take),
rem mirrored charts, scanner trades with outcomes; then the release gate on fresh data.
rem Shadow only. Result: experiments\trading\nics-trading-nano\shadow\candle_trader_last.txt
cd /d "%~dp0\..\.."
set PYTHONIOENCODING=utf-8
if not exist logs mkdir logs
git pull --ff-only origin main >> logs\candle_trader.txt 2>&1
venv\Scripts\python.exe scripts\candle_trader.py train %* >> logs\candle_trader.txt 2>&1
type experiments\trading\nics-trading-nano\shadow\candle_trader_last.txt
