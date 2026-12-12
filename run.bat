@echo off
REM ============================================================
REM  Customer Churn Prediction - one-click launcher (Windows)
REM  1) creates a virtual environment  2) installs packages
REM  3) trains the models (first run)   4) opens the dashboard
REM ============================================================
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.9+ from https://www.python.org ^(tick "Add Python to PATH"^).
    pause
    exit /b 1
)

if not exist ".venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 goto :error
)
call .venv\Scripts\activate.bat

if not exist ".venv\.deps_installed" (
    echo Installing packages ^(first run only, 2-5 minutes^)...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 goto :error
    echo done> ".venv\.deps_installed"
)

if not exist "models\churn_model.joblib" (
    echo Training the models...
    python run.py
    if errorlevel 1 goto :error
)

echo Opening the dashboard in your browser (close this window to stop it)...
python run.py --skip-train
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Something went wrong - read the messages above.
pause
exit /b 1
