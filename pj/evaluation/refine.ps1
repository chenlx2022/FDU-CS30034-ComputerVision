param(
    [Parameter(Mandatory)]
    [ValidateSet('base', 'global', 'spatial')]
    [string]$Variant,
    [ValidateRange(0, 2147483647)]
    [int]$Seed = 43,
    [string]$Device = 'cuda',
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'storage.ps1')
$previousEnvironment = Enter-EvaluationStorage
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $original = 'realsr_v3_x2_seed42'
    $manifest = Join-Path $PSScriptRoot "manifests/$original.json"
    $data = Join-Path $PSScriptRoot 'data/RealSR_V3_x2'
    $parentRun = Join-Path $PSScriptRoot "runs/$original/base"
    $runId = "realsr_v3_x2_refine_seed$Seed"
    $run = Join-Path $PSScriptRoot "runs/$runId/$Variant"
    $logs = New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot "logs/$runId")
    # Different variants can run independently. Hold this variant's lock until training exits.
    $lock = [IO.File]::Open((Join-Path $logs.FullName "$Variant.lock"),
        [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        & $Python -B -m evaluation.prepare_refinement --base-run $parentRun --manifest $manifest --run-dir $run --variant $Variant --seed $Seed
        if ($LASTEXITCODE -ne 0) { throw 'Could not initialize or verify the refinement run.' }
        $config = Join-Path $run 'refinement.json'
        & $Python -B -u -m sr.train --config $config --manifest $manifest --data-root $data --variant $Variant --device $Device --run-dir $run --resume 2>&1 |
            Tee-Object -FilePath (Join-Path $logs.FullName "$Variant.log") -Append
        if ($LASTEXITCODE -ne 0) { throw "Refinement failed. See $($logs.FullName)/$Variant.log." }
    } finally {
        $lock.Dispose()
    }
} finally {
    Pop-Location
    Exit-EvaluationStorage $previousEnvironment
}
