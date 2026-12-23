@echo off
cd /d "%~dp0"
echo ============================================================
echo Setting up Python virtual environment (.venv)...
echo ============================================================

where uv >nul 2>nul
if %errorlevel% equ 0 (
    uv venv .venv --python 3.12 --seed
    if errorlevel 1 uv venv .venv --seed
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
) else (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create .venv. Please install Python 3.10-3.12.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Ensure Python 3.10-3.12, Git, and internet access are available.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Environment is ready!
echo Run the detector using: run_dual.bat
echo Or from terminal:       .\.venv\Scripts\python.exe test_webcam_dual.py
pause
