param(
    [ValidateSet('Check', 'Prepare', 'Run', 'Demo')]
    [string]$Mode = 'Check'
)

$ErrorActionPreference = 'Stop'
$workRoot = if ($env:PJ7_WORK_ROOT) { $env:PJ7_WORK_ROOT } else { '/tmp/pj7' }
$prefix = @"
set -e
source $workRoot/envs/act-pusht/bin/activate
cd "$PSScriptRoot/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

"@
$root = Join-Path $PSScriptRoot 'runs/reference_recipe_20261129'
switch ($Mode) {
    'Check' {
        $sourceLast = "$workRoot/runs/act_pusht_reference_seed0_20261129_40k/train_metrics.csv"
        $sourceMarker = Join-Path $PSScriptRoot '../act-pusht-main/outputs/local_20261129/train_seed0_40k/completed.json'
        if (Test-Path -LiteralPath $sourceMarker) {
            Get-Content -LiteralPath $sourceMarker -Raw
        } else {
            & wsl.exe -d PJ7-Ubuntu-22.04 --exec tail -n 1 $sourceLast
        }
        $statePath = Join-Path $root 'state.json'
        if (Test-Path -LiteralPath $statePath) {
            $raw = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8
            $raw
            $state = $raw | ConvertFrom-Json
            if ($state.phase -eq 'training') {
                $progress = Join-Path $PSScriptRoot ("runs/reference166_human_seed{0}_20261129_40k/progress.json" -f $state.seed)
                if (Test-Path -LiteralPath $progress) {
                    Get-Content -LiteralPath $progress -Raw
                }
            }
        }
        return
    }
    'Prepare' { $action = 'python -u finish_reference_act.py --prepare-only' }
    'Run' { $action = 'python -u finish_reference_act.py --wait-for-reference' }
    'Demo' {
        if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'current_reference_policy.json'))) {
            throw 'The new experiment has not finished. Use -Mode Check to see its status.'
        }
        $url = 'http://localhost:7861/live'
        $health = 'http://localhost:7861/health'
        try {
            $response = Invoke-RestMethod -Uri $health -TimeoutSec 2
            if ($response.ready) { Start-Process $url; return }
        } catch { }
        $command = $prefix + 'python -u demo_reference_act.py'
        $job = Start-Job -ArgumentList $command -ScriptBlock {
            param($script)
            & wsl.exe -d PJ7-Ubuntu-22.04 --exec bash -lc $script
        }
        $ready = $false
        for ($attempt = 0; $attempt -lt 30 -and $job.State -eq 'Running'; $attempt++) {
            Start-Sleep -Seconds 1
            try {
                $response = Invoke-RestMethod -Uri $health -TimeoutSec 1
                if ($response.ready) {
                    $ready = $true
                    Start-Process $url
                    break
                }
            } catch { }
        }
        if (-not $ready) {
            Receive-Job -Job $job
            if ($job.State -eq 'Running') { Stop-Job -Job $job }
            Remove-Job -Job $job
            throw 'The demo server did not start. Check the output above.'
        }
        Receive-Job -Job $job -Wait -AutoRemoveJob
        return
    }
}

$awake = $false
if ($Mode -eq 'Run') {
    # Hold an idle-sleep request for this process only. Display sleep and the
    # user's persistent Windows power plan are unaffected.
    Add-Type @'
using System.Runtime.InteropServices;
public static class PjActTrainingPower {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint executionState);
}
'@
    $awake = [PjActTrainingPower]::SetThreadExecutionState([uint32]2147483649) -ne 0
    if (-not $awake) { Write-Warning 'Could not prevent idle sleep. Keep the computer awake while it trains.' }
}
try {
    & wsl.exe -d PJ7-Ubuntu-22.04 --exec bash -lc ($prefix + $action)
    if ($LASTEXITCODE -ne 0) {
        throw "ACT Push-T command failed with exit code $LASTEXITCODE"
    }
} finally {
    if ($awake) { [void][PjActTrainingPower]::SetThreadExecutionState([uint32]2147483648) }
}
