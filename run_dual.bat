@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found in %~dp0
    pause
    exit /b 1
)
echo Starting Dual-Model Webcam Detection (press 'q' or Esc in the camera window to quit)...
".venv\Scripts\python.exe" -u "test_webcam_dual.py" %*
if errorlevel 1 (
    echo.
    echo [ERROR] Script exited with an error.
    pause
)
