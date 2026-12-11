@echo off
rem Double-click to start the app. It opens in your browser (usually http://localhost:8501)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The Python environment is missing. Running setup first...
    call setup.bat
    if errorlevel 1 exit /b 1
)

rem Models are already downloaded by setup.bat, so never wait on the network.
rem If you change a model name in the sidebar, run: .venv\Scripts\python scripts\download_models.py
set HF_HUB_OFFLINE=1
set TRANSFORMERS_VERBOSITY=error
set PYTHONIOENCODING=utf-8

rem Use port 8501, or the next free one if something else is already using it.
set PORT=8501
for /f "usebackq delims=" %%p in (`".venv\Scripts\python.exe" scripts\free_port.py`) do set PORT=%%p

echo Starting the app at http://localhost:%PORT% (loading models takes about a minute)...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port %PORT%
pause
