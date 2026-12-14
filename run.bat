@echo off
REM ==========================================================
REM  AI Heart Disease Prediction System - one-click launcher
REM  Developed by Najeeb ul Rehman, Abdul Moez and Usman
REM  Supervised by Sir Asif
REM  Requires Python 3.12 or newer on PATH.
REM ==========================================================
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1

REM Rebuild the virtual environment if it is missing or was copied from another PC
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import django, sklearn, pandas, rest_framework" >nul 2>&1
    if errorlevel 1 (
        echo Existing .venv is broken or from another computer - rebuilding it...
        rmdir /s /q .venv
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment and installing packages...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)

".venv\Scripts\python.exe" manage.py migrate || goto :error
if not exist "Machine_Learning\synthetic_heart_500.csv" (
    echo Generating the 500-patient synthetic dataset...
    ".venv\Scripts\python.exe" manage.py generate_synthetic || goto :error
)
if not exist "ml_models\heart_model.joblib" (
    echo Training the AI model, please wait about 20 seconds...
    ".venv\Scripts\python.exe" manage.py train_model || goto :error
)
".venv\Scripts\python.exe" manage.py seed_demo
echo.
echo Open http://127.0.0.1:8000 in your browser.  Press CTRL+C to stop.
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" manage.py runserver 127.0.0.1:8000
goto :eof

:error
echo.
echo Something went wrong. Make sure Python 3.12 or newer is installed and on PATH.
pause
