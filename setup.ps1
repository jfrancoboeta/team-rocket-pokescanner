# PokeScanner one-command setup (Windows PowerShell)
#
#   .\setup.ps1               # venv + dependencies + data download (asks first) + checks
#   .\setup.ps1 -Training     # also download the optional YOLO training data
#   .\setup.ps1 -Yes          # don't ask before downloading
#   .\setup.ps1 -NoVenv       # install into the current Python instead of .venv
#
# If script execution is blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
param([switch]$NoVenv, [switch]$Training, [switch]$Yes)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($NoVenv) {
    $py = "py"
} else {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        Write-Host "==> Creating virtual environment (.venv)"
        py -m venv .venv
    }
    $py = ".\.venv\Scripts\python.exe"
}

Write-Host "==> [1/3] Installing dependencies (CUDA PyTorch is ~3 GB, this takes a while)"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "==> [2/3] Data bundle"
$dataArgs = @()
if ($Training) { $dataArgs += "--training" }
if ($Yes) { $dataArgs += "--yes" }
& $py scripts\setup\install_data.py @dataArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Setup stopped: the card data is required. Re-run .\setup.ps1 when you're ready to download it."
    exit 1
}

Write-Host "==> [3/3] Checking setup"
& $py scripts\setup\check_setup.py

if (-not $NoVenv) {
    Write-Host ""
    Write-Host "Activate the environment in new terminals with:  .\.venv\Scripts\Activate.ps1"
    Write-Host "Then run:  py main.py"
}
