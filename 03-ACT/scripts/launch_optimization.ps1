[CmdletBinding()]
param([string]$Python = "")
$ErrorActionPreference = "Stop"
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
if (-not $Python) { $Python = Join-Path $projectRoot '.venv-repro/Scripts/python.exe' }
$Python = [IO.Path]::GetFullPath($Python)
Set-Location -LiteralPath $projectRoot
foreach ($phase in @('screen', 'replicate', 'final')) {
    Write-Output "Starting phase: $phase"
    & $Python scripts/run_optimization.py --stage $phase
    if ($LASTEXITCODE -ne 0) { throw "Optimization phase failed: $phase (exit $LASTEXITCODE). Inspect optimization/status.json and job logs." }
}
& $Python scripts/summarize_optimization.py
if ($LASTEXITCODE -ne 0) { throw 'Experiment completed but report generation failed; inspect outputs before retrying.' }
Write-Output 'Optimization and measured report generation completed.'
