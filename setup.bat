@echo off
rem One-time setup: creates .venv, installs packages, downloads models.
rem   setup.bat        CPU version of PyTorch (works on any PC)
rem   setup.bat gpu    NVIDIA GPU version (needs an NVIDIA driver from 2023 or newer)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment in .venv ...
    python -m venv .venv || (echo Python was not found. Install Python 3.11+ from python.org & exit /b 1)
)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip

if /i "%1"=="gpu" (
    %PY% -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu126 || exit /b 1
) else (
    %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
)
%PY% -m pip install -r requirements.txt || exit /b 1

echo Downloading models (about 1.5 GB, retries automatically)...
%PY% scripts\download_models.py || exit /b 1

%PY% -c "import torch; print('GPU available:', torch.cuda.is_available())"
echo Setup complete. Start the app with run_app.bat
