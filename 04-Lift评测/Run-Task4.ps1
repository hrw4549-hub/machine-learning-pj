[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Task3Root,
    [Parameter(Mandatory=$true)][string]$Output,
    [switch]$Resume
)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$pjArguments=@((Join-Path $PSScriptRoot 'scripts/run_reproduction.py'), '--project', $Task3Root, '--output', $Output)
if($Resume){$pjArguments+='--resume'}
& $Python @pjArguments
if($LASTEXITCODE -ne 0){throw 'Reproduction stopped. Check status.json and the preserved attempt log.'}
