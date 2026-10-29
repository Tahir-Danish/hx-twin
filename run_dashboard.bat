@echo off
rem Starts the hx-twin dashboard with the project's own Python environment (.venv).
rem Double-click this file; keep the window open while presenting, close it (or press Ctrl+C) to stop.
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo The project environment .venv was not found. Set it up once with:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip install -r requirements.txt
    echo     .venv\Scripts\pip install -e .
    pause
    exit /b 1
)

if not exist "results\test\replay_A.parquet" (
    echo The replay files in results\test are missing. Create them once with:
    echo     .venv\Scripts\python scripts\build_dataset.py
    echo     .venv\Scripts\python scripts\fit_reference.py
    echo     .venv\Scripts\python scripts\run_twin.py
    echo     .venv\Scripts\python scripts\evaluate_test.py
    pause
    exit /b 1
)

".venv\Scripts\streamlit.exe" run app\streamlit_app.py
pause
