param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Create it with 'py -3.12 -m venv .venv' and run 'pip install -e .[dev]'."
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "Starting SPACECRAFT AI FastAPI backend on http://$BindHost`:$Port ..." -ForegroundColor Cyan
    & $PythonExe "scripts\run_api.py" --host $BindHost --port $Port
}
finally {
    Pop-Location
}
