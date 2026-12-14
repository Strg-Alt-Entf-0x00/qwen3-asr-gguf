@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "HF_HUB_DISABLE_XET=1"

where py >nul 2>nul
if errorlevel 1 (
    echo ERROR: Install Python 3.10 or newer with the Python launcher.
    exit /b 1
)

py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo ERROR: Python 3.10 or newer is required.
    exit /b 1
)

set "DOWNLOADER_DIR=%PROJECT_ROOT%\tools-py\qwen3_asr_models_downloader"
set "PYTHONPYCACHEPREFIX=%DOWNLOADER_DIR%\.pycache"
set "VENV_DIR=%DOWNLOADER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON%" (
    py -3 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Could not create the Python virtual environment.
        exit /b 1
    )
)

"%PYTHON%" -c "import sys, huggingface_hub; version=tuple(map(int, huggingface_hub.__version__.split('.')[:2])); sys.exit(0 if (0, 26) <= version < (1, 0) else 1)" >nul 2>&1
if errorlevel 1 (
    "%PYTHON%" -m pip install --upgrade -r "%DOWNLOADER_DIR%\requirements.txt"
    if errorlevel 1 exit /b 1
)

"%PYTHON%" "%DOWNLOADER_DIR%\qwen3_asr_download_models.py" %*
exit /b %errorlevel%
