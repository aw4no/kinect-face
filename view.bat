@echo off
cd /d "%~dp0viewer"
start "" http://localhost:8765/
"%~dp0.venv\Scripts\python" -m http.server 8765
