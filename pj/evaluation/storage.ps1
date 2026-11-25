function Enter-EvaluationStorage {
    $root = (Get-Item -LiteralPath $PSScriptRoot).FullName
    if ([IO.Path]::GetPathRoot($root) -ne 'D:\') {
        throw "Evaluation storage must be on D: $root"
    }

    $runtime = Join-Path $root '.runtime'
    $temp = Join-Path $runtime 'tmp'
    $paths = [ordered]@{
        TEMP = $temp
        TMP = $temp
        TMPDIR = $temp
        XDG_CACHE_HOME = (Join-Path $runtime 'cache')
        PIP_CACHE_DIR = (Join-Path $runtime 'pip')
        UV_CACHE_DIR = (Join-Path $runtime 'uv')
        MPLCONFIGDIR = (Join-Path $runtime 'matplotlib')
        CUDA_CACHE_PATH = (Join-Path $runtime 'cuda')
        TORCH_HOME = (Join-Path $runtime 'torch')
        TORCHINDUCTOR_CACHE_DIR = (Join-Path $runtime 'torchinductor')
        TRITON_CACHE_DIR = (Join-Path $runtime 'triton')
    }
    foreach ($path in @($runtime) + @($paths.Values | Select-Object -Unique)) {
        $folder = New-Item -ItemType Directory -Path $path -Force
        if ($folder.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Evaluation storage should be a regular directory: $path"
        }
    }
    $paths.PYTHONPATH = Join-Path $root '.deps'
    $paths.PYTHONNOUSERSITE = '1'
    $paths.PYTHONDONTWRITEBYTECODE = '1'
    $paths.PSModuleAnalysisCachePath = Join-Path $runtime 'PSModuleAnalysisCache'

    $previous = @{}
    foreach ($name in $paths.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $paths[$name], 'Process')
    }
    return $previous
}

function Exit-EvaluationStorage([hashtable]$Previous) {
    foreach ($name in $Previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $Previous[$name], 'Process')
    }
}
