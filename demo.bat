@echo off
cd /d "%~dp0"
echo Making a fake Kinect spin of a test head and building it (no Kinect needed, 3-5 min)...
.venv\Scripts\python tests\synth.py scans\demo-synthetic --seconds 20
.venv\Scripts\python -m kinectface.recon scans\demo-synthetic
pause
