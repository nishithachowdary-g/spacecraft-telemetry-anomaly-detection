param(
    [string]$BindHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$BackendScript = Join-Path $PSScriptRoot "start_backend.ps1"
$FrontendScript = Join-Path $PSScriptRoot "start_frontend.ps1"

if (-not (Test-Path $BackendScript) -or -not (Test-Path $FrontendScript)) {
    Write-Error "Startup scripts missing under $PSScriptRoot."
    exit 1
}

Write-Host "Launching SPACECRAFT AI Backend and Frontend in separate windows..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", $BackendScript, "-BindHost", $BindHost, "-Port", $BackendPort
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", $FrontendScript, "-Port", $FrontendPort
Write-Host "Backend:  http://$BindHost`:$BackendPort/docs" -ForegroundColor Green
Write-Host "Frontend: http://localhost:$FrontendPort" -ForegroundColor Green
