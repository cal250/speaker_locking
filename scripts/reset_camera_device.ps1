# Reset Wed Camera (or configured camera_name) in Windows Device Manager stack.
param(
    [string]$CameraName = "Wed Camera"
)

Write-Host "Looking for camera: $CameraName"
$devices = Get-PnpDevice -FriendlyName $CameraName -ErrorAction SilentlyContinue
if (-not $devices) {
    Write-Host "No device named '$CameraName' found."
    Write-Host "Connected camera-class devices:"
    Get-PnpDevice -Class Camera -ErrorAction SilentlyContinue | Format-Table Status, FriendlyName
    exit 1
}

$devices | Format-Table Status, FriendlyName, InstanceId
Write-Host "Disabling and re-enabling camera..."
foreach ($dev in $devices) {
    Disable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
foreach ($dev in $devices) {
    Enable-PnpDevice -InstanceId $dev.InstanceId -Confirm:$false -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2

Write-Host "Current status:"
Get-PnpDevice -FriendlyName $CameraName -ErrorAction SilentlyContinue | Format-Table Status, FriendlyName
Write-Host "Now run: python -m src.camera"
