@echo off
setlocal
cd /d "%~dp0"
title Kinect Face setup
echo.
echo  KINECT FACE - setup
echo  ===================
echo.

rem ---- 1. Python 3.10-3.12, 64-bit (installed for you if it's missing)
set PY=
for %%v in (3.12 3.11 3.10) do if not defined PY (py -%%v -c "import struct,sys; sys.exit(0 if struct.calcsize('P')==8 else 1)" >nul 2>&1 && set PY=py -%%v)
if defined PY goto :have_python
echo  Python 3.12 isn't installed. Installing it now with winget (Windows' own installer)...
winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
for %%v in (3.12) do if not defined PY (py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v)
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PY goto :have_python
echo.
echo  Couldn't install Python automatically. Get 64-bit Python 3.12 from https://www.python.org/downloads/
echo  (tick "Add python.exe to PATH"), then run setup.bat again.
pause
exit /b 1
:have_python
echo  [OK] Python found.

rem ---- 2. the Kinect for Windows SDK 2.0
if exist "%SystemRoot%\System32\Kinect20.dll" (
  echo  [OK] Kinect for Windows SDK 2.0 found.
) else (
  echo  [!!] The Kinect for Windows SDK 2.0 isn't installed. Opening Microsoft's download page:
  echo       install KinectSDK-v2.0_1409-Setup.exe, then run setup.bat again.
  start "" "https://www.microsoft.com/en-us/download/details.aspx?id=44561"
)

rem ---- 3. the packages, in a private folder (.venv) so nothing else on your PC is touched
if not exist .venv\Scripts\python.exe (
  echo  Making the private Python folder...
  %PY% -m venv .venv || (echo  Couldn't create .venv & pause & exit /b 1)
)
echo  Installing packages (first time: a few minutes)...
.venv\Scripts\python -m pip install --upgrade pip -q
.venv\Scripts\python -m pip install -r requirements.txt -q || (echo  Package install failed - check your internet and run setup.bat again. & pause & exit /b 1)
echo  [OK] Packages installed.

rem ---- 4. a "Kinect Face" shortcut on the desktop and in the Start menu
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$w=New-Object -ComObject WScript.Shell; foreach($d in @([Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs'))){" ^
  "$s=$w.CreateShortcut((Join-Path $d 'Kinect Face.lnk')); $s.TargetPath=(Join-Path '%~dp0' '.venv\Scripts\pythonw.exe');" ^
  "$s.Arguments='-m kinectface.app'; $s.WorkingDirectory='%~dp0'.TrimEnd('\'); $s.IconLocation=(Join-Path '%~dp0' 'viewer\icon.ico'); $s.Description='Kinect Face'; $s.Save()}" >nul 2>&1
echo  [OK] "Kinect Face" shortcut added to your desktop and Start menu.
echo.
echo  All set. Open Kinect Face from the desktop. No Kinect yet? demo.bat builds a test head.
echo.
pause
start "" ".venv\Scripts\pythonw.exe" -m kinectface.app
