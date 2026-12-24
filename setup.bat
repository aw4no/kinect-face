@echo off
cd /d "%~dp0"
echo Setting up Kinect Face (needs 64-bit Python 3.10, 3.11 or 3.12)...
set PY=
for %%v in (3.12 3.11 3.10) do if not defined PY (py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v)
if not defined PY (echo Could not find Python 3.10-3.12. Install 64-bit Python 3.12 from python.org and tick "Add to PATH". & pause & exit /b 1)
%PY% -m venv .venv || (pause & exit /b 1)
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
echo.
echo Done. Plug in the Kinect and run scan.bat. No Kinect yet? Run demo.bat to test everything.
pause
