param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [ValidateSet("CPU", "CUDA", "VULKAN")]
    [string]$Backend = "CPU",
    [switch]$NativeCpu,
    [switch]$Benchmarks,
    [switch]$BuildReferenceTests,
    [string]$ReferenceModelPath,
    [string]$ReferenceAudioPath,
    [string]$ReferenceTranscriptPath,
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
if ($NativeCpu -and $Backend -ne "CPU") {
    throw "-NativeCpu can only be used with -Backend CPU."
}
$hasReferenceModel = -not [string]::IsNullOrWhiteSpace($ReferenceModelPath)
$hasReferenceAudio = -not [string]::IsNullOrWhiteSpace($ReferenceAudioPath)
$hasReferenceTranscript = -not [string]::IsNullOrWhiteSpace($ReferenceTranscriptPath)
$hasReferenceInputs = $hasReferenceModel -or $hasReferenceAudio -or $hasReferenceTranscript
if ($BuildReferenceTests -and
    (-not $hasReferenceModel -or -not $hasReferenceAudio -or -not $hasReferenceTranscript)) {
    throw "-BuildReferenceTests requires -ReferenceModelPath, -ReferenceAudioPath, and -ReferenceTranscriptPath."
}
if ($hasReferenceInputs -and -not $BuildReferenceTests) {
    throw "Reference test paths require -BuildReferenceTests."
}

$projectRoot = $PSScriptRoot
$configurationName = $Configuration
$backendName = $Backend.ToLowerInvariant()
$profileName = $backendName
$buildName = $Backend
if ($NativeCpu) {
    $profileName = "$backendName-native"
    $buildName = "$Backend-native"
}
if (-not [string]::IsNullOrWhiteSpace($CudaArchitectures)) {
    $architectureLabel = $CudaArchitectures -replace '[^a-zA-Z0-9]+', '-'
    $profileName = "$backendName-sm$architectureLabel"
    $buildName = "$Backend-sm$architectureLabel"
}
$buildDirectory = Join-Path (Join-Path $projectRoot '.builds') (Join-Path $buildName $configurationName)
$logsDirectory = Join-Path $projectRoot ".logs"
$installPrefix = $null
$archivePath = $null
if ($Package) {
    $ggmlVersionLine = Select-String -Path (Join-Path $projectRoot "CMakeLists.txt") `
        -Pattern '^set\(QWEN3_ASR_GGML_VERSION "([0-9.]+)"\)'
    if (-not $ggmlVersionLine) {
        throw "Could not determine the GGML version for the release package."
    }
    $ggmlVersion = $ggmlVersionLine.Matches[0].Groups[1].Value
    $installProfileName = "$buildName-ggml-v$ggmlVersion"
    $packageProfileName = "$profileName-ggml-v$ggmlVersion"
    $installPrefix = Join-Path (Join-Path $projectRoot '.dist') (Join-Path $installProfileName $configurationName)
    if (Test-Path -LiteralPath $installPrefix) {
        throw "Package install prefix already exists; refusing to overwrite it: $installPrefix"
    }
    $projectVersionLine = Select-String -Path (Join-Path $projectRoot "CMakeLists.txt") `
        -Pattern '^project\(qwen3-asr-gguf VERSION ([0-9.]+)'
    if (-not $projectVersionLine) {
        throw "Could not determine the project version for the release package."
    }
    $projectVersion = $projectVersionLine.Matches[0].Groups[1].Value
    $archiveConfigurationSuffix = if ($Configuration -eq "Debug") { "-debug" } else { "" }
    $archiveName = "qwen3-asr-gguf-$projectVersion-$packageProfileName$archiveConfigurationSuffix.zip"
    $archivePath = Join-Path (Join-Path (Join-Path $projectRoot '.dist') 'packages') $archiveName
    if (Test-Path -LiteralPath $archivePath) {
        throw "Release package already exists; refusing to overwrite it: $archivePath"
    }
}
$buildType = $Backend.ToUpperInvariant()
New-Item -ItemType Directory -Force $buildDirectory, $logsDirectory | Out-Null
if ($Package) {
    New-Item -ItemType Directory -Force (
        Join-Path (Join-Path $projectRoot '.dist') 'packages'
    ) | Out-Null
}

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$masterLog = Join-Path $logsDirectory "${timestamp}_build.log"
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_$buildType.log"
$buildStage = if ($Target) { "build-$Target" } else { "build" }
$buildLog = Join-Path $logsDirectory "${timestamp}_${buildStage}_$buildType.log"
$testLog = Join-Path $logsDirectory "${timestamp}_ctest_$buildType.log"
$script:BuildStage = "build"
$script:LogWriter = New-Object System.IO.StreamWriter(
    $masterLog, $false, (New-Object System.Text.UTF8Encoding($false)))
$script:LogWriter.AutoFlush = $true

function Write-BuildLog {
    param(
        [string]$Message,
        [string]$Level = "INFO ",
        [string]$Stage = $script:BuildStage
    )

    $now = [DateTimeOffset]::Now
    $line = "[$($now.ToString('yyyy-MM-dd'))] [$($now.ToString('HH:mm:ss.fffzzz'))] " +
        "[$($Level.PadRight(5))] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    [Console]::Out.WriteLine($Message)
}

function Repair-StaleCMakeCache {
    param([string[]]$Arguments, [string]$Stage)

    $buildPath = $null
    $sourcePath = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }
    $buildPath = [System.IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [System.IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    if (-not $buildPath.StartsWith($projectPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }
    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    if (($cachedSource -and [System.IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')) -ne $sourcePath) -or
        ($cachedBuild -and [System.IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')) -cne $buildPath)) {
        Write-BuildLog -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'." -Level "WARN " -Stage $Stage
        Remove-Item -LiteralPath $buildPath -Recurse -Force -ErrorAction Stop
    }
}

Write-BuildLog -Message "Qwen3 ASR build started; configuration=$Configuration; backend=$Backend; package=$Package; log=$masterLog" -Level "START" -Stage "build"
trap {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    if ($script:LogWriter) {
        $script:LogWriter.WriteLine("[ERROR] $($_.Exception.Message)")
        $script:LogWriter.Dispose()
    }
    exit 1
}

$configureArguments = @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DQWEN3_ASR_BACKEND=$Backend",
    "-DQWEN3_ASR_NATIVE_CPU=$($NativeCpu.IsPresent)",
    "-DQWEN3_ASR_BUILD_REFERENCE_TESTS=$($BuildReferenceTests.IsPresent)",
    "-DQWEN3_ASR_BUILD_BENCHMARKS=$($Benchmarks.IsPresent)",
    "-DBUILD_TESTING=ON",
    "-DQWEN3_ASR_BUILD_TESTS=ON"
)
if ($BuildReferenceTests) {
    foreach ($referenceInput in @(
        @{ Name = "QWEN3_ASR_REFERENCE_MODEL"; Path = $ReferenceModelPath },
        @{ Name = "QWEN3_ASR_REFERENCE_AUDIO"; Path = $ReferenceAudioPath },
        @{ Name = "QWEN3_ASR_REFERENCE_TRANSCRIPT"; Path = $ReferenceTranscriptPath }
    )) {
        $referencePath = if ([System.IO.Path]::IsPathRooted($referenceInput.Path)) {
            $referenceInput.Path
        } else {
            Join-Path $projectRoot $referenceInput.Path
        }
        if (-not (Test-Path -LiteralPath $referencePath -PathType Leaf)) {
            throw "Reference test input must be an existing file: $referencePath"
        }
        $referencePath = (Resolve-Path -LiteralPath $referencePath -ErrorAction Stop).Path
        $configureArguments += "-D$($referenceInput.Name)=$referencePath"
    }
}
if (-not [string]::IsNullOrWhiteSpace($CudaArchitectures)) {
    $configureArguments += "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
}

Write-Output "Configuring $Configuration $Backend build..."
$script:BuildStage = "cmake"
Repair-StaleCMakeCache -Arguments $configureArguments -Stage "cmake"
Write-BuildLog -Message "Running CMake configure; detailed output: $configureLog" -Stage "cmake"
& cmake @configureArguments *> $configureLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $configureLog -Tail 100
    throw "CMake configure failed; see $configureLog"
}
Write-BuildLog -Message "Configure completed successfully [exit=0]" -Level "SUCCESS" -Stage "cmake"

Write-Output "Building project..."
$script:BuildStage = "compile"
Write-BuildLog -Message "Running CMake build; detailed output: $buildLog" -Stage "compile"
$buildArguments = @("--build", $buildDirectory, "--config", $Configuration, "--parallel")
if ($Target) {
    $buildArguments += @("--target", $Target)
}
& cmake @buildArguments *> $buildLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $buildLog -Tail 120
    throw "Build failed; see $buildLog"
}
Write-BuildLog -Message "Build completed successfully [exit=0]" -Level "SUCCESS" -Stage "compile"

if (-not $Target) {
    Write-Output "Running CTest..."
    $script:BuildStage = "test"
    Write-BuildLog -Message "Running CTest; detailed output: $testLog" -Stage "test"
    & ctest --test-dir $buildDirectory --build-config $Configuration --output-on-failure *> $testLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $testLog -Tail 120
        throw "CTest failed; see $testLog"
    }
    Write-BuildLog -Message "CTest completed successfully [exit=0]" -Level "SUCCESS" -Stage "test"
}

if ($Install -or $Package) {
    if (-not $Package) {
        $installPrefix = Join-Path (Join-Path $projectRoot '.dist') (Join-Path $buildName $configurationName)
    }
    $installLog = Join-Path $logsDirectory "${timestamp}_install_$buildType.log"
    Write-Output "Installing qwen3_asr component..."
    $script:BuildStage = "install"
    Write-BuildLog -Message "Installing qwen3_asr component; detailed output: $installLog" -Stage "install"
    & cmake --install $buildDirectory --config $Configuration --component qwen3_asr --prefix $installPrefix *> $installLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $installLog -Tail 120
        throw "Install failed; see $installLog"
    }
    Write-BuildLog -Message "Install completed successfully [exit=0]" -Level "SUCCESS" -Stage "install"
}

if ($Package) {
    $consumerBuildDirectory = Join-Path (
        Join-Path (Join-Path $projectRoot '.builds') 'package-consumer'
    ) (Join-Path $buildName $configurationName)
    $consumerConfigureLog = Join-Path $logsDirectory "${timestamp}_package-configure_$buildType.log"
    $consumerBuildLog = Join-Path $logsDirectory "${timestamp}_package-build_$buildType.log"
    $consumerTestLog = Join-Path $logsDirectory "${timestamp}_package-ctest_$buildType.log"
    $consumerConfigureArguments = @(
        "-S", (Join-Path $projectRoot "tests\package-consumer"),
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
    $script:BuildStage = "package-configure"
    Repair-StaleCMakeCache -Arguments $consumerConfigureArguments -Stage "package-configure"
    Write-BuildLog -Message "Configuring installed-package consumer; detailed output: $consumerConfigureLog" -Stage "package-configure"
    & cmake @consumerConfigureArguments *> $consumerConfigureLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerConfigureLog -Tail 100
        throw "Package consumer configure failed; see $consumerConfigureLog"
    }
    Write-BuildLog -Message "Package consumer configure completed successfully [exit=0]" -Level "SUCCESS" -Stage "package-configure"

    Write-Output "Building installed-package consumer..."
    $script:BuildStage = "package-build"
    Write-BuildLog -Message "Building installed-package consumer; detailed output: $consumerBuildLog" -Stage "package-build"
    & cmake --build $consumerBuildDirectory --config $Configuration --parallel *> $consumerBuildLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerBuildLog -Tail 100
        throw "Package consumer build failed; see $consumerBuildLog"
    }
    Write-BuildLog -Message "Package consumer build completed successfully [exit=0]" -Level "SUCCESS" -Stage "package-build"

    Write-Output "Testing installed package..."
    $script:BuildStage = "package-test"
    Write-BuildLog -Message "Testing installed package; detailed output: $consumerTestLog" -Stage "package-test"
    & ctest --test-dir $consumerBuildDirectory --build-config $Configuration --output-on-failure *> $consumerTestLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerTestLog -Tail 100
        throw "Package consumer test failed; see $consumerTestLog"
    }
    Write-BuildLog -Message "Package consumer tests completed successfully [exit=0]" -Level "SUCCESS" -Stage "package-test"

    $temporaryArchivePath = Join-Path (
        Join-Path (Join-Path $projectRoot '.dist') 'packages'
    ) ".$archiveName.$timestamp.tmp.zip"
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
    Write-BuildLog -Message "Release package created: $archivePath" -Level "SUCCESS" -Stage "package"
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
    $script:BuildStage = "run"
    Write-BuildLog -Message "Running target '$Target'; detailed output: $runLog" -Stage "run"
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
    Write-BuildLog -Message "Target '$Target' completed successfully [exit=0]" -Level "SUCCESS" -Stage "run"
}

Write-BuildLog -Message "Build and requested checks passed." -Level "SUCCESS" -Stage "build"
Write-BuildLog -Message "Logs: $logsDirectory" -Stage "build"
$script:LogWriter.Dispose()
