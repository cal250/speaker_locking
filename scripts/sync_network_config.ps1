# Sync MQTT broker IP from the active Ethernet adapter into config + ESP firmware.
param(
    [string]$InterfaceAlias = "Ethernet"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $repoRoot

$ip = $null
try {
    $ip = Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias $InterfaceAlias -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "169.254*" } |
        Select-Object -First 1 -ExpandProperty IPAddress
} catch {
    $ip = $null
}

if (-not $ip) {
    throw "No IPv4 found on interface '$InterfaceAlias'. Check adapter name in Windows network settings."
}

Write-Host "Detected $InterfaceAlias IP: $ip"

$cfgPath = Join-Path $repoRoot "config\face_locking.json"
$cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
$cfg.mqtt_network_interface = $InterfaceAlias
$cfg.mqtt_broker_lan_ip = $ip
$cfg | ConvertTo-Json -Depth 6 | Set-Content $cfgPath -Encoding UTF8
Write-Host "Updated $cfgPath"

$inoPath = Join-Path $repoRoot "addons\mqtt_servo_tracking\esp8266\face_tracker_servo\face_tracker_servo.ino"
$ino = Get-Content $inoPath -Raw
$ino = $ino -replace 'const char\* MQTT_SERVER = "[^"]*";', "const char* MQTT_SERVER = `"$ip`";"
Set-Content $inoPath $ino -Encoding UTF8 -NoNewline
Write-Host "Updated ESP firmware MQTT_SERVER in $inoPath"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. powershell -ExecutionPolicy Bypass -File scripts\start_broker.ps1"
Write-Host "  2. Re-flash ESP8266 (Wi-Fi + broker IP): scripts\flash_esp8266.ps1 -Port COMx"
Write-Host "  3. ESP must reach $ip on port 1883 (same LAN or routed subnet)"
