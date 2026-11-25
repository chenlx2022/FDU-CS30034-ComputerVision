param(
    [Parameter(Mandatory)]
    [string]$DataRoot,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
    [string]$RunId = 'realsr_v3_x2_seed42',
    [string]$Config,
    [string]$Python = 'python',
    [string]$Device = 'cuda',
    [switch]$TrainModels,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. (Join-Path $PSScriptRoot 'storage.ps1')
$project = Split-Path -Parent $PSScriptRoot
$data = (Resolve-Path -LiteralPath $DataRoot).Path
$evaluationPrefix = $PSScriptRoot + [IO.Path]::DirectorySeparatorChar
if (-not $data.StartsWith($evaluationPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Place the evaluation input data under pj/evaluation first.'
}
$sourceConfig = if ($Config) { (Resolve-Path -LiteralPath $Config).Path } else { Join-Path $project 'configs/default.json' }
$root = if ($Smoke) { Join-Path $PSScriptRoot 'smoke' } else { $PSScriptRoot }
$smokeRoot = (Join-Path $PSScriptRoot 'smoke') + [IO.Path]::DirectorySeparatorChar
if ($data.StartsWith($smokeRoot, [StringComparison]::OrdinalIgnoreCase) -ne $Smoke.IsPresent) {
    throw 'Smoke input must be under evaluation/smoke and requires -Smoke.'
}

$logs = Join-Path $root "logs/$RunId"
$manifest = Join-Path $root "manifests/$RunId.json"
$results = Join-Path $root "results/$RunId"
$runs = Join-Path $root "runs/$RunId"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$frozenConfig = Join-Path $logs 'config.json'
if (-not (Test-Path -LiteralPath $frozenConfig)) {
    Copy-Item -LiteralPath $sourceConfig -Destination $frozenConfig
}
if ((Get-FileHash -LiteralPath $sourceConfig).Hash -ne (Get-FileHash -LiteralPath $frozenConfig).Hash) {
    throw 'This run ID uses a different config. Choose a new -RunId or pass the original config.'
}
$settings = Get-Content -LiteralPath $frozenConfig -Raw -Encoding UTF8 | ConvertFrom-Json
$seed = [string]$settings.training.seed

function Invoke-Stage([string]$Name, [string[]]$Arguments) {
    Write-Host "[$Name]"
    & $Python -B -u @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $logs "$Name.log") -Append
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE. See $logs/$Name.log."
    }
}

$previousEnvironment = Enter-EvaluationStorage
Push-Location -LiteralPath $project
try {
    if (-not (Test-Path -LiteralPath $manifest)) {
        Invoke-Stage 'prepare' @('-m', 'sr.prepare', '--data-root', $data, '--output', $manifest, '--seed', '42')
    }
    $evaluationArgs = @('-m', 'sr.evaluate', '--manifest', $manifest, '--data-root', $data,
        '--device', $Device, '--split', 'test')
    $baseline = Join-Path $results 'bicubic'
    if (-not (Test-Path -LiteralPath (Join-Path $baseline 'summary.json'))) {
        Invoke-Stage 'evaluate_bicubic' ($evaluationArgs + @('--bicubic', '--config', $frozenConfig, '--output', $baseline))
    }
    if ($TrainModels) {
        $outputs = @($baseline)
        foreach ($variant in @('base', 'spatial', 'mean', 'global')) {
            $destination = Join-Path $results $variant
            if (-not (Test-Path -LiteralPath (Join-Path $destination 'summary.json'))) {
                $run = Join-Path $runs $variant
                $trainArgs = @('-m', 'sr.train', '--manifest', $manifest, '--data-root', $data,
                    '--config', $frozenConfig, '--variant', $variant, '--seed', $seed, '--device', $Device, '--run-dir', $run)
                if (Test-Path -LiteralPath (Join-Path $run 'checkpoints/last.pt')) {
                    $trainArgs += '--resume'
                }
                Invoke-Stage "train_$variant" $trainArgs
                Invoke-Stage "evaluate_$variant" ($evaluationArgs + @('--checkpoint',
                        (Join-Path $run 'checkpoints/best.pt'), '--output', $destination))
            }
            $outputs += $destination
        }
        $comparison = Join-Path $results 'comparison'
        if (-not (Test-Path -LiteralPath (Join-Path $comparison 'comparison.json'))) {
            Invoke-Stage 'summarize' (@('-m', 'sr.summarize', '--output', $comparison, '--evaluations') + $outputs)
        }
    }
    Write-Host "Results saved in $results"
} finally {
    Pop-Location
    Exit-EvaluationStorage $previousEnvironment
}
