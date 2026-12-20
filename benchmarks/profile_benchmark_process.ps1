param(
    [Parameter(Mandatory = $true)]
    [string]$Executable,
    [Parameter(Mandatory = $true)]
    [string[]]$Arguments,
    [Parameter(Mandatory = $true)]
    [string]$ResultsPath,
    [Parameter(Mandatory = $true)]
    [string]$ProfilePath,
    [ValidateRange(100, 10000)]
    [int]$SampleIntervalMs = 250,
    [string]$WorkingDirectory = (Get-Location).Path
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

function ConvertTo-CommandLineArgument([string]$Value) {
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') {
        return $Value
    }

    $builder = New-Object System.Text.StringBuilder
    [void]$builder.Append('"')
    $backslashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') {
            $backslashes++
        } elseif ($character -eq '"') {
            [void]$builder.Append([char]92, ($backslashes * 2) + 1)
            [void]$builder.Append('"')
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) {
                [void]$builder.Append([char]92, $backslashes)
                $backslashes = 0
            }
            [void]$builder.Append($character)
        }
    }
    if ($backslashes -gt 0) {
        [void]$builder.Append([char]92, $backslashes * 2)
    }
    [void]$builder.Append('"')
    return $builder.ToString()
}

function Get-GpuSample([string]$NvidiaSmiPath) {
    $query = & $NvidiaSmiPath `
        --id=0 `
        --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw `
        --format=csv,noheader,nounits 2>&1
    if ($LASTEXITCODE -ne 0) {
        return [pscustomobject]@{
            Sample = $null
            Error = ($query -join " ").Trim()
        }
    }

    $parts = @("$query" -split ",")
    if ($parts.Count -ne 4) {
        return [pscustomobject]@{
            Sample = $null
            Error = "Unexpected nvidia-smi sample: $query"
        }
    }

    return [pscustomobject]@{
        Sample = [pscustomobject]@{
            memory_used_mib = [double]$parts[0].Trim()
            gpu_utilization_percent = [double]$parts[1].Trim()
            temperature_celsius = [double]$parts[2].Trim()
            power_watts = if ($parts[3].Trim() -eq "[Not Supported]") {
                $null
            } else {
                [double]$parts[3].Trim()
            }
        }
        Error = $null
    }
}

function Get-ProcessTreeIds([int]$RootProcessId) {
    $processIds = New-Object 'System.Collections.Generic.HashSet[int]'
    $pending = New-Object 'System.Collections.Generic.Queue[int]'
    $pending.Enqueue($RootProcessId)
    while ($pending.Count -gt 0) {
        $parentId = $pending.Dequeue()
        if (-not $processIds.Add($parentId)) {
            continue
        }
        $children = Get-CimInstance -ClassName Win32_Process `
            -Filter "ParentProcessId = $parentId" -ErrorAction Stop
        foreach ($child in $children) {
            $pending.Enqueue([int]$child.ProcessId)
        }
    }
    return @($processIds)
}

$resolvedWorkingDirectory = (
    Resolve-Path -LiteralPath $WorkingDirectory -ErrorAction Stop
).Path
if (-not [System.IO.Path]::IsPathRooted($Executable)) {
    $Executable = Join-Path $resolvedWorkingDirectory $Executable
}
if (-not [System.IO.Path]::IsPathRooted($ResultsPath)) {
    $ResultsPath = Join-Path $resolvedWorkingDirectory $ResultsPath
}
if (-not [System.IO.Path]::IsPathRooted($ProfilePath)) {
    $ProfilePath = Join-Path $resolvedWorkingDirectory $ProfilePath
}
$Executable = [System.IO.Path]::GetFullPath($Executable)
$ResultsPath = [System.IO.Path]::GetFullPath($ResultsPath)
$ProfilePath = [System.IO.Path]::GetFullPath($ProfilePath)
$WorkingDirectory = $resolvedWorkingDirectory

if (Test-Path -LiteralPath $ProfilePath) {
    throw "Refusing to overwrite benchmark profile: $ProfilePath"
}
if (Test-Path -LiteralPath $ResultsPath) {
    throw "Refusing to overwrite benchmark results: $ResultsPath"
}
if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) {
    throw "Benchmark executable does not exist: $Executable"
}
$resultsDirectory = Split-Path -Parent ([System.IO.Path]::GetFullPath($ResultsPath))
$profileDirectory = Split-Path -Parent ([System.IO.Path]::GetFullPath($ProfilePath))
if (-not (Test-Path -LiteralPath $resultsDirectory -PathType Container)) {
    throw "Results directory does not exist: $resultsDirectory"
}
if (-not (Test-Path -LiteralPath $profileDirectory -PathType Container)) {
    throw "Profile directory does not exist: $profileDirectory"
}

$gpuTool = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$gpuSamples = New-Object System.Collections.Generic.List[object]
$gpuErrors = New-Object System.Collections.Generic.List[string]
$gpuBaseline = $null
if ($gpuTool) {
    $baselineResult = Get-GpuSample $gpuTool.Source
    if ($baselineResult.Error) {
        $gpuErrors.Add($baselineResult.Error)
    } else {
        $gpuBaseline = $baselineResult.Sample
        $gpuSamples.Add($baselineResult.Sample)
    }
}

$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = (Resolve-Path -LiteralPath $Executable -ErrorAction Stop).Path
$startInfo.Arguments = (($Arguments | ForEach-Object {
    ConvertTo-CommandLineArgument $_
}) -join " ")
$startInfo.WorkingDirectory = (Resolve-Path -LiteralPath $WorkingDirectory -ErrorAction Stop).Path
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true

$process = New-Object System.Diagnostics.Process
$process.StartInfo = $startInfo
$clock = [System.Diagnostics.Stopwatch]::StartNew()
if (-not $process.Start()) {
    throw "Could not start benchmark process: $Executable"
}
$stdoutTask = $process.StandardOutput.ReadToEndAsync()
$stderrTask = $process.StandardError.ReadToEndAsync()
$peakWorkingSet = [long]0
$peakPrivateBytes = [long]0
$cpuTimeByProcess = @{}
$lastGpuSample = [System.Diagnostics.Stopwatch]::StartNew()
while (-not $process.HasExited) {
    $currentWorkingSet = [long]0
    $currentPrivateBytes = [long]0
    try {
        $process.Refresh()
        $currentIds = Get-ProcessTreeIds $process.Id
        foreach ($currentId in $currentIds) {
            $trackedProcess = Get-Process -Id $currentId -ErrorAction SilentlyContinue
            if ($trackedProcess) {
                $currentWorkingSet += $trackedProcess.WorkingSet64
                $currentPrivateBytes += $trackedProcess.PrivateMemorySize64
                $cpuTimeByProcess[[int]$currentId] =
                    $trackedProcess.TotalProcessorTime.TotalMilliseconds
            }
        }
        $peakWorkingSet = [math]::Max($peakWorkingSet, $currentWorkingSet)
        $peakPrivateBytes = [math]::Max($peakPrivateBytes, $currentPrivateBytes)
    } catch [System.InvalidOperationException] {
        if (-not $process.HasExited) {
            throw
        }
    }

    if ($gpuTool -and $lastGpuSample.ElapsedMilliseconds -ge 1000) {
        $sampleResult = Get-GpuSample $gpuTool.Source
        if ($sampleResult.Error) {
            $gpuErrors.Add($sampleResult.Error)
        } else {
            $gpuSamples.Add($sampleResult.Sample)
        }
        $lastGpuSample.Restart()
    }
    Start-Sleep -Milliseconds $SampleIntervalMs
}
$process.WaitForExit()
$clock.Stop()
$process.Refresh()
$stdout = $stdoutTask.GetAwaiter().GetResult()
$stderr = $stderrTask.GetAwaiter().GetResult()
$exitCode = $process.ExitCode
$cpuTimeByProcess[$process.Id] = $process.TotalProcessorTime.TotalMilliseconds
$cpuTimeMs = ($cpuTimeByProcess.Values | Measure-Object -Sum).Sum
$processId = $process.Id
$process.Dispose()

$firstResult = $null
if (Test-Path -LiteralPath $ResultsPath -PathType Leaf) {
    $firstLine = Get-Content -LiteralPath $ResultsPath -TotalCount 1
    if ($firstLine) {
        $firstResult = $firstLine | ConvertFrom-Json
    }
}

$gpuPeak = $null
$gpuUtilizationPeak = $null
$gpuTemperaturePeak = $null
$gpuPowerPeak = $null
if ($gpuSamples.Count -gt 0) {
    $gpuPeak = ($gpuSamples | Measure-Object -Property memory_used_mib -Maximum).Maximum
    $gpuUtilizationPeak = (
        $gpuSamples | Measure-Object -Property gpu_utilization_percent -Maximum
    ).Maximum
    $gpuTemperaturePeak = (
        $gpuSamples | Measure-Object -Property temperature_celsius -Maximum
    ).Maximum
    $supportedPowerSamples = @($gpuSamples | Where-Object { $null -ne $_.power_watts })
    if ($supportedPowerSamples.Count -gt 0) {
        $gpuPowerPeak = (
            $supportedPowerSamples | Measure-Object -Property power_watts -Maximum
        ).Maximum
    }
}

$logicalProcessors = [Environment]::ProcessorCount
$profile = [ordered]@{
    executable = $startInfo.FileName
    arguments = $Arguments
    process_id = $processId
    exit_code = $exitCode
    process_wall_time_ms = $clock.Elapsed.TotalMilliseconds
    process_cpu_time_ms = $cpuTimeMs
    process_cpu_percent_of_machine = if ($clock.Elapsed.TotalMilliseconds -gt 0) {
        $cpuTimeMs / $clock.Elapsed.TotalMilliseconds / $logicalProcessors * 100.0
    } else {
        $null
    }
    peak_working_set_bytes = $peakWorkingSet
    peak_private_bytes = $peakPrivateBytes
    process_memory_sampling_interval_ms = $SampleIntervalMs
    first_result_status = if ($firstResult) { $firstResult.status } else { $null }
    model_load_ms = if ($firstResult) { $firstResult.model_load_ms } else { $null }
    warmup_ms = if ($firstResult) { $firstResult.warmup_ms } else { $null }
    first_sample_elapsed_ms = if ($firstResult) { $firstResult.elapsed_ms } else { $null }
    first_sample_inference_ms = if ($firstResult) { $firstResult.inference_ms } else { $null }
    gpu_sampling_interval_ms = 1000
    gpu_telemetry_available = ($gpuSamples.Count -gt 0)
    gpu_baseline_memory_mib = if ($gpuBaseline) { $gpuBaseline.memory_used_mib } else { $null }
    gpu_peak_memory_mib = $gpuPeak
    gpu_peak_memory_delta_mib = if ($gpuBaseline -and $null -ne $gpuPeak) {
        $gpuPeak - $gpuBaseline.memory_used_mib
    } else {
        $null
    }
    gpu_peak_utilization_percent = $gpuUtilizationPeak
    gpu_peak_temperature_celsius = $gpuTemperaturePeak
    gpu_peak_power_watts = $gpuPowerPeak
    gpu_monitor_errors = @($gpuErrors)
    stdout = $stdout.Trim()
    stderr = $stderr.Trim()
}

$profile | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $ProfilePath -Encoding UTF8
Write-Output "Process profile: $ProfilePath"
if ($exitCode -ne 0) {
    Write-Error "Benchmark process failed with exit code $exitCode. Profile was saved."
    exit $exitCode
}
