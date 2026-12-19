$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$manifestPath = Join-Path $PSScriptRoot "reference-sources.json"
$destinationRoot = Join-Path $projectRoot ".builds\benchmark-deps\references"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is required to fetch benchmark reference sources."
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.schema_version -ne 1 -or -not $manifest.sources) {
    throw "Unsupported or empty benchmark reference manifest: $manifestPath"
}

New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null

foreach ($source in $manifest.sources) {
    if ($source.commit -notmatch '^[0-9a-f]{40}$') {
        throw "Invalid pinned commit for '$($source.name)'."
    }

    $targetPath = Join-Path $destinationRoot $source.directory
    if (Test-Path -LiteralPath $targetPath) {
        $actualCommit = (& git -C $targetPath rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -ne 0) {
            throw "Reference destination exists but is not a Git checkout: $targetPath"
        }
        $actualCommit = $actualCommit.Trim()
        $actualRemote = (& git -C $targetPath remote get-url origin 2>$null)
        if ($LASTEXITCODE -ne 0) {
            throw "Could not read the Git remote for benchmark reference '$($source.name)'."
        }
        $actualRemote = $actualRemote.Trim()
        if ($actualCommit -ne $source.commit -or $actualRemote -ne $source.repository) {
            throw "Existing benchmark reference '$($source.name)' is not at its pinned source. Move it aside before fetching again: $targetPath"
        }
        if ($source.submodules) {
            & git -C $targetPath submodule update --init --recursive
            if ($LASTEXITCODE -ne 0) {
                throw "Could not fetch submodules for benchmark reference '$($source.name)'."
            }
        }
        $workingTree = (& git -C $targetPath status --porcelain --untracked-files=all)
        if ($LASTEXITCODE -ne 0) {
            throw "Could not inspect benchmark reference '$($source.name)'."
        }
        if (-not [string]::IsNullOrWhiteSpace(($workingTree -join ""))) {
            throw "Existing benchmark reference '$($source.name)' is not a clean checkout of its pinned source. Move it aside before fetching again: $targetPath"
        }
        Write-Output "Already present at pinned commit: $($source.name) ($($source.commit))"
        continue
    }

    $temporaryPath = Join-Path $destinationRoot (
        ".$($source.directory).$([Guid]::NewGuid().ToString('N')).tmp"
    )
    try {
        Write-Output "Fetching $($source.name) at $($source.commit)..."
        & git clone --filter=blob:none --no-checkout --no-tags `
            --single-branch --branch $source.branch `
            $source.repository $temporaryPath
        if ($LASTEXITCODE -ne 0) {
            throw "Git clone failed for benchmark reference '$($source.name)'."
        }

        & git -C $temporaryPath fetch --depth 1 origin $source.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not fetch pinned commit $($source.commit) for '$($source.name)'."
        }

        & git -C $temporaryPath checkout --detach $source.commit
        if ($LASTEXITCODE -ne 0) {
            throw "Could not check out pinned commit $($source.commit) for '$($source.name)'."
        }

        if ($source.submodules) {
            & git -C $temporaryPath submodule update --init --recursive
            if ($LASTEXITCODE -ne 0) {
                throw "Could not fetch submodules for benchmark reference '$($source.name)'."
            }
        }

        $actualCommit = (& git -C $temporaryPath rev-parse HEAD).Trim()
        if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $source.commit) {
            throw "Fetched benchmark reference '$($source.name)' does not match the pinned commit."
        }

        Move-Item -LiteralPath $temporaryPath -Destination $targetPath
        Write-Output "Ready: $targetPath"
    } finally {
        if (Test-Path -LiteralPath $temporaryPath) {
            Remove-Item -LiteralPath $temporaryPath -Recurse -Force
        }
    }
}
