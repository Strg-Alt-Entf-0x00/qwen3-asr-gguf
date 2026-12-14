@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"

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

set "CONVERTER_DIR=%PROJECT_ROOT%\tools-py\qwen3_asr_models_converter"
set "PYTHONPYCACHEPREFIX=%CONVERTER_DIR%\.pycache"
set "VENV_DIR=%CONVERTER_DIR%\.venv"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"

if not exist "%PYTHON%" (
    py -3 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Could not create the Python virtual environment.
        exit /b 1
    )
)

"%PYTHON%" -c "import torch, numpy, safetensors, tqdm, gguf" >nul 2>&1
if errorlevel 1 (
    "%PYTHON%" -m pip install --upgrade -r "%CONVERTER_DIR%\requirements.txt"
    if errorlevel 1 exit /b 1
)

if not exist "%CONVERTER_DIR%\qwen3_asr_convert_hf_to_gguf.py" (
    echo ERROR: Bundled Python GGUF converter is missing.
    exit /b 1
)

"%PYTHON%" "%CONVERTER_DIR%\qwen3_asr_convert_models.py" %*
exit /b %errorlevel%
