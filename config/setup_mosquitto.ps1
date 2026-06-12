# Apply FaceLocking Mosquitto listeners (1883 MQTT + 9001 WebSockets).
# Run PowerShell as Administrator:
#   powershell -ExecutionPolicy Bypass -File config\setup_mosquitto.ps1

$ErrorActionPreference = "Stop"
$mosquittoConf = "C:\Program Files\mosquitto\mosquitto.conf"
$snippetPath = Join-Path $PSScriptRoot "mosquitto_assessment.conf"
$marker = "# FaceLocking assessment listeners"

if (-not (Test-Path $mosquittoConf)) {
    throw "Mosquitto config not found at $mosquittoConf. Install Mosquitto first."
}

$existing = Get-Content $mosquittoConf -Raw
if ($existing -notmatch [regex]::Escape($marker)) {
    $snippet = Get-Content $snippetPath -Raw
    Add-Content -Path $mosquittoConf -Value "`n$marker`n$snippet"
    Write-Host "Appended FaceLocking listener block to $mosquittoConf"
} else {
    Write-Host "FaceLocking listener block already present in $mosquittoConf"
}

Restart-Service mosquitto
Write-Host "Mosquitto service restarted."

Write-Host "`nOpen Windows Firewall for assessment ports (private network):"
netsh advfirewall firewall add rule name="FaceLocking MQTT 1883" dir=in action=allow protocol=TCP localport=1883 profile=private 2>$null
netsh advfirewall firewall add rule name="FaceLocking MQTT WS 9001" dir=in action=allow protocol=TCP localport=9001 profile=private 2>$null

Write-Host "`nListening ports:"
netstat -an | Select-String "1883|9001"
