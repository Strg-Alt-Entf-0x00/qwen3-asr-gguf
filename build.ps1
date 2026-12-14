param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [ValidateSet("CPU", "CUDA", "VULKAN")]
    [string]$Backend = "CPU",
    [string]$CudaArchitectures,
    [string]$ModelPath,
    [string]$AlignerModelPath,
    [string]$ModelTestAudioPath,
    [string]$ModelTestTranscript,
    [ValidateRange(0.0, 1.0)]
    [double]$ModelTestMaxWer = 0.20,
    [string]$Target,
    [switch]$RunTarget,
    [string[]]$TargetArguments = @(),
    [switch]$Install,
    [switch]$Package
)

$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

if ($RunTarget -and [string]::IsNullOrWhiteSpace($Target)) {
    throw "-RunTarget requires -Target."
}
if ($Install -and $Target) {
    throw "-Install cannot be combined with -Target."
}
if ($Package -and $Target) {
    throw "-Package cannot be combined with -Target."
}
if ((-not [string]::IsNullOrWhiteSpace($ModelPath) -or
        -not [string]::IsNullOrWhiteSpace($AlignerModelPath)) -and -not $Package) {
    throw "-ModelPath and -AlignerModelPath require -Package."
}
$hasModelTestAudio = -not [string]::IsNullOrWhiteSpace($ModelTestAudioPath)
$hasModelTestTranscript = -not [string]::IsNullOrWhiteSpace($ModelTestTranscript)
if ($hasModelTestAudio -xor $hasModelTestTranscript) {
    throw "-ModelTestAudioPath and -ModelTestTranscript must be provided together."
}
if ($hasModelTestAudio -and (-not $Package -or [string]::IsNullOrWhiteSpace($ModelPath))) {
    throw "Model integration testing requires -Package and -ModelPath."
}
if (-not [string]::IsNullOrWhiteSpace($CudaArchitectures) -and $Backend -ne "CUDA") {
    throw "-CudaArchitectures can only be used with -Backend CUDA."
}

$projectRoot = $PSScriptRoot
$configurationName = $Configuration.ToLowerInvariant()
$backendName = $Backend.ToLowerInvariant()
$profileName = $backendName
if (-not [string]::IsNullOrWhiteSpace($CudaArchitectures)) {
    $architectureLabel = $CudaArchitectures -replace '[^a-zA-Z0-9]+', '-'
    $profileName = "$backendName-sm$architectureLabel"
}
$buildName = if ($Backend -eq "CPU") { $configurationName } else { "$profileName-$configurationName" }
$buildDirectory = Join-Path $projectRoot ".builds\$buildName"
$logsDirectory = Join-Path $projectRoot ".logs"
$installPrefix = $null
$archivePath = $null
if ($Package) {
    $installPrefix = Join-Path $projectRoot ".dist\install-$profileName-$configurationName"
    if (Test-Path -LiteralPath $installPrefix) {
        throw "Package install prefix already exists; refusing to overwrite: $installPrefix"
    }
    $projectVersionLine = Select-String -Path (Join-Path $projectRoot "CMakeLists.txt") `
        -Pattern '^project\(qwen3-asr-gguf VERSION ([0-9.]+)'
    if (-not $projectVersionLine) {
        throw "Could not determine the project version for the release package."
    }
    $projectVersion = $projectVersionLine.Matches[0].Groups[1].Value
    $archiveConfigurationSuffix = if ($Configuration -eq "Debug") { "-debug" } else { "" }
    $archiveName = "qwen3-asr-gguf-$projectVersion-$profileName$archiveConfigurationSuffix.zip"
    $archivePath = Join-Path $projectRoot ".dist\$archiveName"
    if (Test-Path -LiteralPath $archivePath) {
        throw "Release archive already exists; refusing to overwrite: $archivePath"
    }
}
$buildType = $Backend.ToUpperInvariant()
New-Item -ItemType Directory -Force $buildDirectory, $logsDirectory | Out-Null

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_$buildType.log"
$buildStage = if ($Target) { "build-$Target" } else { "build" }
$buildLog = Join-Path $logsDirectory "${timestamp}_${buildStage}_$buildType.log"
$testLog = Join-Path $logsDirectory "${timestamp}_ctest_$buildType.log"

$configureArguments = @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DQWEN3_ASR_BACKEND=$Backend",
    "-DBUILD_TESTING=ON",
    "-DQWEN3_ASR_BUILD_TESTS=ON"
)
if (-not [string]::IsNullOrWhiteSpace($CudaArchitectures)) {
    $configureArguments += "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
}

Write-Output "Configuring $Configuration $Backend build..."
& cmake @configureArguments *> $configureLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $configureLog -Tail 100
    throw "CMake configure failed; see $configureLog"
}

Write-Output "Building project..."
$buildArguments = @("--build", $buildDirectory, "--config", $Configuration, "--parallel")
if ($Target) {
    $buildArguments += @("--target", $Target)
}
& cmake @buildArguments *> $buildLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $buildLog -Tail 120
    throw "Build failed; see $buildLog"
}

if (-not $Target) {
    Write-Output "Running CTest..."
    & ctest --test-dir $buildDirectory --build-config $Configuration --output-on-failure *> $testLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $testLog -Tail 120
        throw "CTest failed; see $testLog"
    }
}

if ($Install -or $Package) {
    if (-not $Package) {
        $installPrefix = Join-Path $projectRoot ".builds\install-$backendName-$configurationName"
    }
    $installLog = Join-Path $logsDirectory "${timestamp}_install_$buildType.log"
    Write-Output "Installing qwen3_asr component..."
    & cmake --install $buildDirectory --config $Configuration --component qwen3_asr --prefix $installPrefix *> $installLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $installLog -Tail 120
        throw "Install failed; see $installLog"
    }
}

if ($Package) {
    $consumerBuildDirectory = Join-Path $projectRoot ".builds\package-consumer-$profileName-$configurationName"
    $consumerConfigureLog = Join-Path $logsDirectory "${timestamp}_package-configure_$buildType.log"
    $consumerBuildLog = Join-Path $logsDirectory "${timestamp}_package-build_$buildType.log"
    $consumerTestLog = Join-Path $logsDirectory "${timestamp}_package-ctest_$buildType.log"
    $consumerConfigureArguments = @(
        "-S", (Join-Path $projectRoot "tests\package_consumer"),
        "-B", $consumerBuildDirectory,
        "-DCMAKE_PREFIX_PATH=$installPrefix"
    )
    if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
        $modelPathValue = if ([System.IO.Path]::IsPathRooted($ModelPath)) {
            $ModelPath
        } else {
            Join-Path $projectRoot $ModelPath
        }
        $modelPathValue = (Resolve-Path -LiteralPath $modelPathValue -ErrorAction Stop).Path
        $consumerConfigureArguments += "-DQWEN3_ASR_TEST_MODEL=$modelPathValue"
    }
    if (-not [string]::IsNullOrWhiteSpace($AlignerModelPath)) {
        $alignerModelPathValue = if ([System.IO.Path]::IsPathRooted($AlignerModelPath)) {
            $AlignerModelPath
        } else {
            Join-Path $projectRoot $AlignerModelPath
        }
        $alignerModelPathValue = (Resolve-Path -LiteralPath $alignerModelPathValue -ErrorAction Stop).Path
        $consumerConfigureArguments += "-DQWEN3_ASR_TEST_ALIGNER_MODEL=$alignerModelPathValue"
    }
    if ($hasModelTestAudio) {
        $modelTestAudioPathValue = if ([System.IO.Path]::IsPathRooted($ModelTestAudioPath)) {
            $ModelTestAudioPath
        } else {
            Join-Path $projectRoot $ModelTestAudioPath
        }
        $modelTestAudioPathValue = (Resolve-Path -LiteralPath $modelTestAudioPathValue -ErrorAction Stop).Path
        $consumerConfigureArguments += "-DQWEN3_ASR_TEST_AUDIO=$modelTestAudioPathValue"
        $consumerConfigureArguments += "-DQWEN3_ASR_TEST_TRANSCRIPT=$ModelTestTranscript"
        $werLimit = $ModelTestMaxWer.ToString([System.Globalization.CultureInfo]::InvariantCulture)
        $consumerConfigureArguments += "-DQWEN3_ASR_TEST_MAX_WER=$werLimit"
    }

    Write-Output "Configuring installed-package consumer..."
    & cmake @consumerConfigureArguments *> $consumerConfigureLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerConfigureLog -Tail 100
        throw "Package consumer configure failed; see $consumerConfigureLog"
    }

    Write-Output "Building installed-package consumer..."
    & cmake --build $consumerBuildDirectory --config $Configuration --parallel *> $consumerBuildLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerBuildLog -Tail 100
        throw "Package consumer build failed; see $consumerBuildLog"
    }

    Write-Output "Testing installed package..."
    & ctest --test-dir $consumerBuildDirectory --build-config $Configuration --output-on-failure *> $consumerTestLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerTestLog -Tail 100
        throw "Package consumer test failed; see $consumerTestLog"
    }

    $temporaryArchivePath = Join-Path $projectRoot ".dist\.$archiveName.$timestamp.tmp.zip"
    try {
        Compress-Archive -Path (Join-Path $installPrefix "*") `
            -DestinationPath $temporaryArchivePath -ErrorAction Stop
        [System.IO.File]::Move($temporaryArchivePath, $archivePath)
    } catch {
        if (Test-Path -LiteralPath $temporaryArchivePath) {
            Remove-Item -LiteralPath $temporaryArchivePath -Force -ErrorAction SilentlyContinue
        }
        throw
    }
    Write-Output "Release package: $archivePath"
}

if ($RunTarget) {
    $executables = @(Get-ChildItem -LiteralPath $buildDirectory -Filter "$Target.exe" -File -Recurse)
    $expectedExecutables = @($executables | Where-Object {
        $_.FullName -match [regex]::Escape("\$Configuration\")
    })
    if ($expectedExecutables.Count -eq 1) {
        $executable = $expectedExecutables[0]
    } elseif ($executables.Count -eq 1) {
        $executable = $executables[0]
    } else {
        throw "Could not uniquely locate the built executable for target '$Target'."
    }

    $runLog = Join-Path $logsDirectory "${timestamp}_run-${Target}_$buildType.log"
    Push-Location $projectRoot
    try {
        & $executable.FullName @TargetArguments *> $runLog
        $targetExitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    if ($targetExitCode -ne 0) {
        Get-Content $runLog -Tail 120
        throw "Target '$Target' failed; see $runLog"
    }
}

Write-Output "Build and requested checks passed."
Write-Output "Logs: $logsDirectory"
