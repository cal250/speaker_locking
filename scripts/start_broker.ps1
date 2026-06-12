# Start Mosquitto so ESP8266 can reach it on the LAN (not only 127.0.0.1).
# Run PowerShell as Administrator for best results.
param(
    [switch]$UseService
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path $PSScriptRoot -Parent
$assessmentConf = Join-Path $repoRoot "config\mosquitto_assessment.conf"
$mosquittoExe = "C:\Program Files\mosquitto\mosquitto.exe"

function Test-LanMqtt {
    netstat -an | Select-String "0\.0\.0\.0:1883"
}

if ($UseService) {
    powershell -ExecutionPolicy Bypass -File (Join-Path $repoRoot "config\setup_mosquitto.ps1")
    exit $LASTEXITCODE
}

if (-not (Test-Path $mosquittoExe)) {
    throw "Mosquitto not found at $mosquittoExe"
}

$localhostOnly = netstat -an | Select-String "127\.0\.0\.1:1883\s+.*LISTENING"
$lanListening = Test-LanMqtt

if ($lanListening) {
    Write-Host "MQTT already listening on 0.0.0.0:1883 (ESP can reach broker on LAN)"
    netstat -an | Select-String "1883|9001"
    exit 0
}

if ($localhostOnly) {
    Write-Host "WARNING: Mosquitto is localhost-only (127.0.0.1:1883)."
    Write-Host "         ESP8266 cannot use 127.0.0.1 — it needs your PC LAN IP on port 1883."
}

Write-Host "Stopping Windows Mosquitto service (localhost-only binding)..."
Stop-Service mosquitto -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

Write-Host "Starting Mosquitto with LAN listeners from $assessmentConf"
Start-Process -FilePath $mosquittoExe -ArgumentList @("-c", $assessmentConf, "-v") -WindowStyle Minimized
Start-Sleep -Seconds 2

if (Test-LanMqtt) {
    Write-Host "Broker ready on LAN port 1883 and WebSocket 9001."
    netstat -an | Select-String "1883|9001"
} else {
    Write-Host "Broker still not on 0.0.0.0:1883."
    Write-Host "Run this script in an Administrator PowerShell, or run:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File config\setup_mosquitto.ps1"
}
