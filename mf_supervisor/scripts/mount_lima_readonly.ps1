#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Simple NFS mount protocol for lima_data (read-only on the server side).

Remote:  10.4.2.4:/lima_data
Local:   L:\

Does NOT change anything on the server. Only mounts locally for reading.
#>

$ErrorActionPreference = "Continue"
$Server = "10.4.2.4"
$Export = "/lima_data"
$Drive  = "L:"
$MountExe = "$env:SystemRoot\System32\mount.exe"
$UmountExe = "$env:SystemRoot\System32\umount.exe"

function Step($n, $msg) {
    Write-Host ""
    Write-Host "=== [$n] $msg ===" -ForegroundColor Cyan
}

Step 1 "Local NFS services"
Get-Service NfsRdr, NfsClnt | Format-Table Name, Status, StartType -AutoSize
if ((Get-Service NfsRdr).Status -ne "Running") {
    Start-Service NfsRdr
}
if ((Get-Service NfsClnt).Status -ne "Running") {
    Start-Service NfsClnt
}
Get-Service NfsRdr, NfsClnt | Format-Table Name, Status -AutoSize

Step 2 "TCP reachability (read-only probe)"
foreach ($port in 111, 2049) {
    $ok = Test-NetConnection -ComputerName $Server -Port $port -WarningAction SilentlyContinue
    Write-Host ("port {0}: {1}" -f $port, $ok.TcpTestSucceeded)
}

Step 3 "Clear stale local mount letter if any"
if (Test-Path $Drive) {
    & $UmountExe -f $Drive 2>$null
}
& $MountExe

Step 4 "Mount NFS (anon, local only)"
# Same form that worked previously:
#   mount -o anon 10.4.2.4:/lima_data L:
& $MountExe -o anon "${Server}:${Export}" $Drive
Write-Host "mount exit=$LASTEXITCODE"
& $MountExe

Step 5 "Smoke list (read-only)"
if (Test-Path $Drive) {
    Write-Host "OK: $Drive is present"
    Get-ChildItem $Drive -ErrorAction SilentlyContinue |
        Select-Object -First 30 Name, Mode, LastWriteTime |
        Format-Table -AutoSize
    Write-Host "Looking for day5 folders..."
    Get-ChildItem $Drive -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match "day5_bayes" } |
        Format-Table Name, Mode, LastWriteTime -AutoSize
} else {
    Write-Host "FAIL: $Drive not mounted. Windows NFS client still broken for this session."
    Write-Host "Next safe option: Docker read-only NFS pull (local copy only)."
}
