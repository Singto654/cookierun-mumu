# Creates .venv and installs the bot's Python packages.
#   powershell -ExecutionPolicy Bypass -File .\install.ps1              # learning AI on CPU
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Gpu nvidia  # NVIDIA (CUDA)
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Gpu amd     # AMD (DirectML)
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 -Gpu none    # no learning AI
param(
    [ValidateSet("cpu", "nvidia", "amd", "none")]
    [string]$Gpu = "cpu"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Supported = @("3.12", "3.11", "3.13")     # 3.12 first: torch-directml (AMD) supports it

# PyTorch has files ~155 characters deep inside .venv and Windows stops at 260 characters
# unless long paths are enabled. A deep folder used to leave a half-installed torch behind.
$here = (Get-Location).Path
$longPaths = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction SilentlyContinue).LongPathsEnabled
if ($Gpu -ne "none" -and $longPaths -ne 1 -and $here.Length -gt 90) {
    Write-Host "This folder path is too long for PyTorch ($($here.Length) characters, max 90):"
    Write-Host "  $here"
    Write-Host "Move the folder somewhere short, e.g. C:\cookierun-mumu, and run install.ps1 again."
    Write-Host "(Or use -Gpu none to skip PyTorch; the rule-based AI still works.)"
    exit 1
}

# Version of a Python interpreter ("3.12"), or $null if it does not run.
function Get-PyVersion([string]$exe, [string[]]$pre) {
    try {
        $v = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return ([string]$v).Trim() }
    } catch { }
    return $null
}

# Every place Python is usually installed: per-user, all-users, the py launcher, PATH.
$found = @()
foreach ($ver in $Supported) {
    $n = $ver.Replace(".", "")
    foreach ($exe in @("$env:LOCALAPPDATA\Programs\Python\Python$n\python.exe",
                       "$env:ProgramFiles\Python$n\python.exe")) {
        if (Test-Path $exe) { $found += ,@($exe, @()) }
    }
}
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($ver in $Supported) { $found += ,@("py", @("-$ver")) }
}
$cmd = Get-Command python -ErrorAction SilentlyContinue
if ($cmd -and $cmd.Source -notlike "*WindowsApps*") { $found += ,@($cmd.Source, @()) }

$py = $null; $pyArgs = @()
foreach ($c in $found) {
    $v = Get-PyVersion $c[0] $c[1]
    if ($v -and ($Supported -contains $v)) { $py = $c[0]; $pyArgs = $c[1]; break }
    if ($v) { Write-Host "Skipping Python $v at $($c[0]) (need 3.11 - 3.13)" }
}
if (-not $py) {
    Write-Host "Python 3.11 - 3.13 not found. Install it first, then open a new PowerShell:"
    Write-Host "  winget install -e --id Python.Python.3.12"
    exit 1
}
Write-Host "Using Python $(Get-PyVersion $py $pyArgs): $py $pyArgs"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $py @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "Could not create .venv"; exit 1 }
}
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed"; exit 1 }

# optional fast capture for the AI mode - a failure here is not fatal
& $venvPy -m pip install -r requirements-ai.txt
if ($LASTEXITCODE -ne 0) { Write-Host "dxcam not installed (AI mode will use slower GDI capture)" }

# PyTorch for the self-learning AI, matched to the graphics card
switch ($Gpu) {
    "cpu"    { & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu }
    "nvidia" { & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cu128 }
    "amd"    { & $venvPy -m pip install torch-directml }
    "none"   { Write-Host "Skipping PyTorch (learning AI disabled; rule-based AI still works)" }
}
if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch install failed (rule-based AI still works)" }

& $venvPy main.py --gpu-info
Write-Host "Done. Start the bot with start.bat or: .\.venv\Scripts\python.exe main.py"
