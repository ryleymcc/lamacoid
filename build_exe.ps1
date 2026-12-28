$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
}

Push-Location $PSScriptRoot
try {
    & $python -m PyInstaller --noconfirm --clean LamacoidGenerator.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
    Write-Host "Built dist\LamacoidGenerator.exe"
} finally {
    Pop-Location
}
