# Activity 3: face lock + MQTT tracking (use PC LAN IP for ESP8266).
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

Write-Host "MQTT broker: $Broker (auto-detected from Ethernet in config/face_locking.json)"

python addons/mqtt_servo_tracking/recognize_mqtt.py `
    --mqtt-broker $Broker `
    --mqtt-topic bankai/sambonzakura/movement `
    --mqtt-status-topic bankai/sambonzakura/status `
    --provider auto `
    @cameraArgs
