param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [Parameter(Mandatory = $true)]
    [string]$CorpusPath,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath,
    [ValidateNotNullOrEmpty()]
    [string]$LanguageConfig = "en_us",
    [switch]$AllLanguageConfigs,
    [ValidateSet("CPU", "CUDA", "VULKAN")]
    [string]$Backend = "CUDA",
    [ValidateRange(1, 1024)]
    [int]$Threads = 4,
    [ValidateRange(0, 1000000)]
    [int]$Limit = 0,
    [ValidateRange(0, 1000)]
    [int]$Warmups = 2,
    [string]$CudaArchitectures = "86"
)

$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false
$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot ".builds\benchmark-deps\references\qwen3-asr-cpp"
$manifestPath = Join-Path $PSScriptRoot "reference-sources.json"
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$sourcePin = $manifest.sources | Where-Object { $_.name -eq "qwen3-asr-cpp" }
if (-not $sourcePin) {
    throw "Pinned qwen3-asr.cpp source is missing from $manifestPath."
}

$actualCommit = (& git -C $sourceRoot rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0 -or $actualCommit.Trim() -ne $sourcePin.commit) {
    throw "Fetch the pinned qwen3-asr.cpp source before running this benchmark."
}
$workingTree = (& git -C $sourceRoot status --porcelain --untracked-files=all)
if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrWhiteSpace(($workingTree -join ""))) {
    throw "The pinned qwen3-asr.cpp checkout must be clean."
}
$submoduleStatus = (& git -C $sourceRoot submodule status --recursive)
if ($LASTEXITCODE -ne 0 -or @($submoduleStatus | Where-Object { $_ -match '^[+-U]' }).Count -gt 0) {
    throw "Initialize all pinned qwen3-asr.cpp submodules before benchmarking."
}

if (-not [System.IO.Path]::IsPathRooted($ModelPath)) {
    $ModelPath = Join-Path $projectRoot $ModelPath
}
if (-not [System.IO.Path]::IsPathRooted($CorpusPath)) {
    $CorpusPath = Join-Path $projectRoot $CorpusPath
}
if (-not [System.IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = Join-Path $projectRoot $OutputPath
}
$model = (Resolve-Path -LiteralPath $ModelPath -ErrorAction Stop).Path
$corpus = (Resolve-Path -LiteralPath $CorpusPath -ErrorAction Stop).Path
$output = [System.IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $output) {
    throw "Refusing to overwrite benchmark output: $output"
}
if (-not (Test-Path -LiteralPath (Split-Path -Parent $output) -PathType Container)) {
    throw "Benchmark output directory does not exist: $(Split-Path -Parent $output)"
}

$backendSuffix = $Backend.ToLowerInvariant()
$buildDirectory = Join-Path $projectRoot ".builds\benchmark-deps\builds\qwen3-asr-cpp-$backendSuffix"
$logsDirectory = Join-Path $projectRoot ".logs"
New-Item -ItemType Directory -Force $buildDirectory, $logsDirectory | Out-Null
$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_upstream-cpp_$backendSuffix.log"
$buildLog = Join-Path $logsDirectory "${timestamp}_build_upstream-cpp_$backendSuffix.log"
$runLog = Join-Path $logsDirectory "${timestamp}_run_upstream-cpp_$backendSuffix.log"

$configureArguments = @(
    "-S", (Join-Path $PSScriptRoot "upstream-cpp"),
    "-B", $buildDirectory,
    "-DQWEN3_ASR_CPP_SOURCE_DIR=$sourceRoot",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DQWEN3_ASR_TEST=OFF",
    "-DQWEN3_ASR_TIMING=OFF",
    "-DGGML_NATIVE=OFF"
)
if ($Backend -eq "CUDA") {
    if ([string]::IsNullOrWhiteSpace($CudaArchitectures)) {
        throw "-CudaArchitectures must not be empty for CUDA builds."
    }
    $configureArguments += @(
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
    )
} elseif ($Backend -eq "VULKAN") {
    $configureArguments += "-DGGML_VULKAN=ON"
}

Write-Output "Configuring pinned upstream C++ benchmark ($Backend)..."
& cmake @configureArguments *> $configureLog
if ($LASTEXITCODE -ne 0) {
    Get-Content -LiteralPath $configureLog -Tail 100
    throw "Upstream C++ benchmark configure failed; see $configureLog"
}

Write-Output "Building upstream C++ benchmark..."
& cmake --build $buildDirectory --config Release --target benchmark_qwen3_asr_upstream --parallel *> $buildLog
if ($LASTEXITCODE -ne 0) {
    Get-Content -LiteralPath $buildLog -Tail 120
    throw "Upstream C++ benchmark build failed; see $buildLog"
}

$executable = Join-Path $buildDirectory "Release\benchmark_qwen3_asr_upstream.exe"
if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw "Built upstream benchmark executable is missing: $executable"
}
$runArguments = @(
    "--model", $model,
    "--corpus", $corpus,
    "--output", $output
)
if ($AllLanguageConfigs) {
    $runArguments += "--all-language-configs"
} else {
    $runArguments += @(
        "--language-config", $LanguageConfig
    )
}
$runArguments += @(
    "--threads", "$Threads",
    "--warmups", "$Warmups"
)
if ($Limit -gt 0) {
    $runArguments += @("--limit", "$Limit")
}

Write-Output "Running pinned upstream C++ benchmark..."
Push-Location $projectRoot
try {
    & $executable @runArguments *> $runLog
    $runExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($runExitCode -ne 0) {
    Get-Content -LiteralPath $runLog -Tail 120
    throw "Upstream C++ benchmark failed; see $runLog"
}

Write-Output "Upstream C++ benchmark completed: $output"
