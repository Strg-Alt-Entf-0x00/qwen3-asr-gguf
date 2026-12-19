$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$referenceRoot = Join-Path $projectRoot ".builds\benchmark-deps\references\qwen3-asr-official"
$environmentRoot = Join-Path $projectRoot ".builds\benchmark-deps\official-python"

if (-not (Test-Path -LiteralPath (Join-Path $referenceRoot "pyproject.toml") -PathType Leaf)) {
    throw "Fetch the pinned official reference first with benchmarks\fetch_reference_sources.ps1."
}

$pythonCommand = Get-Command python -ErrorAction Stop
if (-not (Test-Path -LiteralPath (Join-Path $environmentRoot "Scripts\python.exe") -PathType Leaf)) {
    & $pythonCommand.Source -m venv --system-site-packages $environmentRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the isolated official-reference Python environment."
    }
}

$environmentPython = Join-Path $environmentRoot "Scripts\python.exe"
& $environmentPython -m pip install $referenceRoot
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the pinned official Qwen3-ASR Python reference."
}

& $environmentPython -c "import torch, qwen_asr; print('Python reference ready; torch=' + torch.__version__ + '; cuda=' + str(torch.cuda.is_available()))"
if ($LASTEXITCODE -ne 0) {
    throw "The official Qwen3-ASR Python reference failed its import check."
}

Write-Output "Reference Python: $environmentPython"
