param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Upstream,
    [Parameter(Mandatory)][string]$Probe,
    [Parameter(Mandatory)][string]$Prior,
    [Parameter(Mandatory)][string]$Output,
    [int[]]$Shards = (0..7)
)

$ErrorActionPreference = 'Stop'
$Python = (Resolve-Path -LiteralPath $Python).Path
$Upstream = (Resolve-Path -LiteralPath $Upstream).Path
$Probe = (Resolve-Path -LiteralPath $Probe).Path
$Prior = (Resolve-Path -LiteralPath $Prior).Path
New-Item -ItemType Directory -Force $Output | Out-Null
$Output = (Resolve-Path -LiteralPath $Output).Path
$logRoot = Join-Path $Output 'logs'
New-Item -ItemType Directory -Force $logRoot | Out-Null
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$entry = Join-Path $PSScriptRoot 'extend_probes.py'
$jobs = foreach ($shard in $Shards) {
    $options = @(('"{0}"' -f $entry), '--upstream', ('"{0}"' -f $Upstream),
                 '--prior', ('"{0}"' -f $Prior), '--probe', ('"{0}"' -f $Probe), '--output', ('"{0}"' -f $Output),
                 '--shard', "$shard")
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
if (@($jobs | Where-Object { $_.ExitCode -ne 0 }).Count) {
    throw "A probe process failed. See $logRoot"
}

