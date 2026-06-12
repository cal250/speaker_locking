# Serve the MQTT dashboard on HTTP (does not open a browser).
param(
    [string]$BindHost = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $repoRoot
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

if (-not (Test-Path ".\venv\Scripts\python.exe")) {
    throw "venv not found. Run from repo root after creating venv."
}

$argsList = @("scripts\serve_dashboard.py")
if ($BindHost) { $argsList += @("--host", $BindHost) }
if ($Port -gt 0) { $argsList += @("--port", $Port) }

Write-Host "Starting dashboard HTTP server (no browser)..."
& .\venv\Scripts\python.exe @argsList
