param([switch]$TrainModels)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'storage.ps1')
$previousEnvironment = Enter-EvaluationStorage
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    Write-Output "Started $(Get-Date -Format o)"
    Write-Output "Evaluation temporary files: $env:TEMP"
    Write-Output "CUDA cache: $env:CUDA_CACHE_PATH"
    & python -B -u (Join-Path $PSScriptRoot 'fetch_realsr.py')
    if ($LASTEXITCODE -ne 0) {
        throw "RealSR download or extraction failed with exit code $LASTEXITCODE."
    }
    & (Join-Path $PSScriptRoot 'run.ps1') -DataRoot (Join-Path $PSScriptRoot 'data/RealSR_V3_x2') -TrainModels:$TrainModels
    Write-Output "Finished $(Get-Date -Format o)"
} finally {
    Pop-Location
    Exit-EvaluationStorage $previousEnvironment
}
