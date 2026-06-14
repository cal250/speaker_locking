# Validation demo: same as run_tracking.ps1 but highlights evidence logging.
param(
    [string]$Broker = "",
    [int]$CameraIndex = -1
)
Set-Location $PSScriptRoot\..
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

if (-not $Broker) {
    $Broker = & .\venv\Scripts\python.exe -c "from src.config import get_mqtt_broker_lan_ip; print(get_mqtt_broker_lan_ip())"
    $Broker = $Broker.Trim()
}

$cameraArgs = @()
if ($CameraIndex -ge 0) {
    $cameraArgs = @("--camera-index", $CameraIndex)
}

Write-Host ""
Write-Host "=== VALIDATION DEMO ===" -ForegroundColor Cyan
Write-Host "Evidence JSONL -> logs\evidence_*.jsonl"
Write-Host "Protocol:       python scripts\validation_demo.py"
Write-Host "Report:         python scripts\generate_evidence_report.py --output logs\validation_report.md"
Write-Host ""
Write-Host "Scenarios: (A) lock  (B) other faces  (C) occlusion  (D) move across frame"
Write-Host "MQTT broker: $Broker"
Write-Host ""

python addons/mqtt_servo_tracking/recognize_mqtt.py `
    --mqtt-broker $Broker `
    --mqtt-topic bankai/sambonzakura/movement `
    --mqtt-status-topic bankai/sambonzakura/status `
    --provider auto `
    --evidence-snapshot-frames 10 `
    @cameraArgs

Write-Host ""
Write-Host "Generating evidence report..." -ForegroundColor Cyan
python scripts\generate_evidence_report.py --output logs\validation_report.md
Write-Host "Done. See logs\validation_report.md" -ForegroundColor Green
