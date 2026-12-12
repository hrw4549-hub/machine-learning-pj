[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$Venv = ".venv-repro",
    [Alias("Eval")][switch]$WithEval
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
if ([IO.Path]::IsPathRooted($Venv)) {
    $venvPath = [IO.Path]::GetFullPath($Venv)
} else {
    $venvPath = [IO.Path]::GetFullPath((Join-Path $projectRoot $Venv))
}
if (-not $venvPath.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw "Choose a new virtual-environment directory inside this project."
}
$venvPython = Join-Path $venvPath "Scripts/python.exe"
$markerPath = Join-Path $venvPath "pj7-setup.json"
$requirementsPath = Join-Path $projectRoot $(if ($WithEval) { "requirements-eval.txt" } else { "requirements-train.txt" })

function Invoke-CheckedPython {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE. Installation stopped."
    }
}

$versionCheck = @'
import struct, sys
if sys.version_info[:2] != (3, 9) or struct.calcsize('P') != 8:
    raise SystemExit('This reproduction recipe requires 64-bit CPython 3.9 (measured: 3.9.21).')
print('Base interpreter:', sys.executable, sys.version.split()[0])
'@
Invoke-CheckedPython -Executable $Python -Arguments @("-c", $versionCheck)

if (Test-Path -LiteralPath $venvPath) {
    if (-not (Test-Path -LiteralPath $markerPath) -or -not (Test-Path -LiteralPath $venvPython)) {
        throw "Existing directory is not a PJ7-created reproduction environment. Use a new -Venv path; nothing was overwritten."
    }
    $marker = Get-Content -LiteralPath $markerPath -Raw | ConvertFrom-Json
    if ($marker.schema -ne 1 -or $marker.python_minor -ne "3.9" -or $marker.cuda -ne "12.6") {
        throw "Existing environment marker does not match this recipe. Use a new -Venv path."
    }
    $venvConfig = Get-Content -LiteralPath (Join-Path $venvPath "pyvenv.cfg") -Raw
    if ($venvConfig -notmatch '(?im)^include-system-site-packages\s*=\s*false\s*$') {
        throw "Inherited system packages are forbidden in this reproduction environment. Use a new -Venv path."
    }
    Invoke-CheckedPython -Executable $venvPython -Arguments @("-c", $versionCheck)
} else {
    Invoke-CheckedPython -Executable $Python -Arguments @("-m", "venv", $venvPath)
    @{ schema = 1; python_minor = "3.9"; cuda = "12.6" } |
        ConvertTo-Json | Set-Content -LiteralPath $markerPath -Encoding UTF8
}

# Resume a partial install only if every already-present pinned package matches.
$checkPins = @'
import importlib.metadata as metadata
from pathlib import Path
import sys
def pins(path):
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.split('#', 1)[0].strip()
        if line.startswith('-r '):
            yield from pins(Path(path).parent / line[3:].strip())
        elif '==' in line:
            yield line.split('==', 1)
mismatches = []
for name, wanted in pins(sys.argv[1]):
    try:
        actual = metadata.version(name)
    except metadata.PackageNotFoundError:
        continue
    if actual != wanted:
        mismatches.append(f'{name}: installed {actual}, required {wanted}')
if mismatches:
    raise SystemExit('Refusing to replace mismatched installed packages. Choose a new -Venv path.\n' + '\n'.join(mismatches))
'@
Invoke-CheckedPython -Executable $venvPython -Arguments @("-c", $checkPins, $requirementsPath)
Invoke-CheckedPython -Executable $venvPython -Arguments @("-m", "pip", "install", "pip==24.3.1")
Invoke-CheckedPython -Executable $venvPython -Arguments @("-m", "pip", "install",
    "torch==2.6.0+cu126", "torchvision==0.21.0+cu126", "--index-url", "https://download.pytorch.org/whl/cu126")
Invoke-CheckedPython -Executable $venvPython -Arguments @("-m", "pip", "install", "-r", $requirementsPath)
Invoke-CheckedPython -Executable $venvPython -Arguments @("-m", "pip", "check")
Invoke-CheckedPython -Executable $venvPython -Arguments @("-c", $checkPins, $requirementsPath)

$verifyRuntime = @'
import torch, torchvision, h5py, numpy, IPython, matplotlib
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__)
print('CUDA runtime:', torch.version.cuda, 'available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. The supplied training config requires an NVIDIA CUDA device.')
if not torch.cuda.is_bf16_supported():
    raise SystemExit('This GPU does not support the configured bfloat16 AMP. Use a separately recorded amp=false configuration.')
print('GPU:', torch.cuda.get_device_name(0))
'@
Invoke-CheckedPython -Executable $venvPython -Arguments @("-c", $verifyRuntime)
if ($WithEval) {
    Invoke-CheckedPython -Executable $venvPython -Arguments @((Join-Path $PSScriptRoot "fix_windows_robosuite.py"))
    Invoke-CheckedPython -Executable $venvPython -Arguments @("-c", "import mujoco, robosuite; print('mujoco:', mujoco.__version__, 'robosuite:', robosuite.__version__)")
}
Write-Output "Setup imports and package consistency checks passed: $venvPython"
Write-Output "Next: prepare inputs, run unit tests, then run training or closed-loop evaluation from the project root."
