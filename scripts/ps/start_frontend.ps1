param(
    [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js / npm is not installed or not in PATH."
    exit 1
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Error "frontend\node_modules not found. Run 'npm --prefix frontend install' first."
    exit 1
}

Push-Location $FrontendDir
try {
    Write-Host "Starting SPACECRAFT AI Vite frontend on http://localhost:$Port ..." -ForegroundColor Cyan
    npm run dev -- --port $Port
}
finally {
    Pop-Location
}
