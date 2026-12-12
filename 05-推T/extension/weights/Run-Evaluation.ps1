param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Upstream,
    [Parameter(Mandatory)][string]$Root,
    [ValidateSet('development','confirmation')][string]$Split = 'development',
    [ValidateRange(1,30)][int]$Shards = 6
)

$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path -LiteralPath $Python).Path
$Upstream = (Resolve-Path -LiteralPath $Upstream).Path
$Root = (Resolve-Path -LiteralPath $Root).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$keys = @('baseline', 'uniform-300', 'targeted-300', 'uniform-900', 'targeted-900')
if ($Split -eq 'confirmation') {
    $selected = (Get-Content -LiteralPath (Join-Path $Root 'selection.json') -Encoding UTF8 -Raw | ConvertFrom-Json).selected
    if (-not $selected) { throw 'No checkpoint passed the development threshold.' }
    $keys = @('baseline', $selected)
}
$evaluator = Join-Path $PSScriptRoot 'eval_weights.py'
$logRoot = Join-Path $Root "$Split-logs"
New-Item -ItemType Directory -Force $logRoot | Out-Null
$jobs = for ($shard = 0; $shard -lt $Shards; $shard++) {
    $options = @(
        ('"{0}"' -f $evaluator), '--upstream', ('"{0}"' -f $Upstream),
        '--root', ('"{0}"' -f $Root), '--split', $Split,
        '--shard', "$shard", '--shards', "$Shards", '--weights'
    ) + $keys
    $launch = @{
        FilePath = $Python
        ArgumentList = $options
        PassThru = $true
        WindowStyle = 'Hidden'
        RedirectStandardOutput = Join-Path $logRoot "$shard.log"
        RedirectStandardError = Join-Path $logRoot "$shard.err.log"
    }
    Start-Process @launch
}
$jobs | Wait-Process
$failed = @($jobs | Where-Object { $_.ExitCode -ne 0 })
if ($failed.Count) { throw "$($failed.Count) evaluator processes failed. See $logRoot" }

