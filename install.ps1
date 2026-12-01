# Creates .venv and installs the bot's Python packages. Easiest: double-click install.bat.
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

# Program Files is read-only for normal users: .venv, logs and settings could not be written,
# and an install run as administrator would still break when start.bat runs as a normal user.
$pf = @($env:ProgramFiles, ${env:ProgramFiles(x86)}) | Where-Object { $_ }
$inPf = [bool]($pf | Where-Object { $here.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) })
if ($inPf -or "$here\" -like "*\Program Files\*" -or "$here\" -like "*\Program Files (x86)\*") {
    Write-Host "This folder is inside Program Files, where Windows blocks the bot from saving files:"
    Write-Host "  $here"
    Write-Host "Move the whole folder to C:\cookierun-mumu, then double-click install.bat there."
    exit 1
}
$probe = Join-Path $here ".write_test"
try { [IO.File]::WriteAllText($probe, "ok"); Remove-Item -LiteralPath $probe -Force }
catch {
    Write-Host "Cannot write to this folder: $here"
    Write-Host "Move the whole folder to C:\cookierun-mumu, then double-click install.bat there."
    exit 1
}

# Files from a downloaded ZIP carry a "from the internet" mark that makes Windows warn
# every time start.bat is opened; clear it on the program's own files.
Get-ChildItem -LiteralPath $here -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notlike "*\.venv\*" -and $_.FullName -notlike "*\data\*" } |
    Unblock-File -ErrorAction SilentlyContinue

$longPaths = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction SilentlyContinue).LongPathsEnabled
if ($Gpu -ne "none" -and $longPaths -ne 1 -and $here.Length -gt 90) {
    Write-Host "This folder path is too long for PyTorch ($($here.Length) characters, max 90):"
    Write-Host "  $here"
    Write-Host "Move the folder somewhere short, e.g. C:\cookierun-mumu, and run install.bat again."
    Write-Host "(Or choose 4 = skip the learning AI; the rule-based AI still works.)"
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
# Returns @(exe, args) of the first supported one, or $null.
function Find-Python {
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
    foreach ($c in $found) {
        $v = Get-PyVersion $c[0] $c[1]
        if ($v -and ($Supported -contains $v)) { return ,$c }
        if ($v) { Write-Host "Skipping Python $v at $($c[0]) (need 3.11 - 3.13)" }
    }
    return $null
}

# Python 3.12 for this Windows user only (no administrator needed): winget if the computer has
# it, otherwise the official installer from python.org, run only if it is signed by the PSF.
function Install-Python {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Installing Python 3.12 with winget..."
        & winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        return
    }
    $url = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
    $file = Join-Path $env:TEMP "python-3.12.10-amd64.exe"
    Write-Host "Downloading Python 3.12 from python.org (about 26 MB)..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -Uri $url -OutFile $file -UseBasicParsing
    $sig = Get-AuthenticodeSignature $file
    if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notlike "*Python Software Foundation*") {
        Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
        throw "the downloaded installer is not signed by the Python Software Foundation"
    }
    Write-Host "Installing Python 3.12 (takes about a minute)..."
    Start-Process -FilePath $file -ArgumentList "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_launcher=1" -Wait
    Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
}

$pick = Find-Python
if (-not $pick) {
    Write-Host ""
    Write-Host "Python 3.11 - 3.13 is not installed on this computer."
    $ans = Read-Host "Install Python 3.12 now? [Y/N]"
    if ($ans -match "^\s*[Yy]") {
        try { Install-Python } catch { Write-Host "Automatic Python install failed: $_" }
        $pick = Find-Python
    }
}
if (-not $pick) {
    Write-Host ""
    Write-Host "Python is still missing. Install it yourself, then double-click install.bat again:"
    Write-Host "  https://www.python.org/downloads/release/python-31210/"
    Write-Host "  (Windows installer 64-bit; tick 'Add python.exe to PATH')"
    exit 1
}
$py = $pick[0]; $pyArgs = $pick[1]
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
