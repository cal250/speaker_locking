# Activity 4: flash ESP8266 firmware (set Wi-Fi + broker IP in .ino first).
param(
    [Parameter(Mandatory = $true)]
    [string]$Port,
    [string]$Fqbn = "esp8266:esp8266:nodemcuv2"
)
Set-Location $PSScriptRoot\..
powershell -ExecutionPolicy Bypass -File addons/mqtt_servo_tracking/esp8266/upload.ps1 -Port $Port -Fqbn $Fqbn
