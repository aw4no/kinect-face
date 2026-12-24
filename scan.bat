@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo. & echo Python packages are not installed yet: run setup.bat first. & echo. & pause & exit /b 1)
.venv\Scripts\python -m kinectface.capture %*
echo.
echo ---- Scanner closed. Read the lines above, then press a key. ----
pause >nul
