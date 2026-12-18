#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Windows equivalent of Linux fstab:

    10.4.2.4:/lima_data /lima_data nfs nofail,noac 0 0

  Remote export stays read/used as-is (this script does not change the server).
  Locally:
    1) mount NFS to drive letter L:   (Windows NFS needs a letter)
    2) expose it as C:\lima_data      (same name as on Linux)

Run (PowerShell Admin):
  cd C:\Users\kupriianenko\Desktop\mf_supervised_lab
  .\scripts\setup_lima_nfs.ps1
#>

$ErrorActionPreference = "Continue"
$NfsServer = "10.4.2.4"
$NfsExport = "/lima_data"
$DriveLetter = "L"
$Drive = "${DriveLetter}:"
$LocalName = "C:\lima_data"
$MountExe = Join-Path $env:SystemRoot "System32\mount.exe"
$UmountExe = Join-Path $env:SystemRoot "System32\umount.exe"

Write-Host "=== lima_data NFS setup ==="
Write-Host "remote : ${NfsServer}:${NfsExport}"
Write-Host "letter : $Drive\   (Windows NFS mount point)"
Write-Host "name   : $LocalName  (same name as Linux /lima_data)"

if (-not (Test-Path $MountExe)) {
    Write-Error "mount.exe missing. Install 'Client for NFS', reboot, re-run."
    exit 1
}

# Keep features if present; do not uninstall/reinstall here.
foreach ($feat in @("ServicesForNFS-ClientOnly", "ClientForNFS-Infrastructure")) {
    try {
        $st = Get-WindowsOptionalFeature -Online -FeatureName $feat -ErrorAction SilentlyContinue
        if ($st -and $st.State -ne "Enabled") {
            Write-Host "Enabling $feat ..."
            Enable-WindowsOptionalFeature -Online -FeatureName $feat -All -NoRestart | Out-Null
        }
    } catch {
        Write-Host "feature $feat : $_"
    }
}

# Local NFS stack
if ((Get-Service NfsRdr).Status -ne "Running") { Start-Service NfsRdr }
if ((Get-Service NfsClnt).Status -ne "Running") {
    Start-Service NfsClnt
    if ((Get-Service NfsClnt).Status -ne "Running") {
        Write-Error "NfsClnt is not running. Fix Client for NFS first, then re-run."
        exit 1
    }
}

# Drop only local stale letter (does not touch server export)
& $UmountExe -f $Drive 2>$null | Out-Null

# Linux nofail+noac ~ soft mount + nolock + anon on Windows Client for NFS
Write-Host "Mounting ${NfsServer}:${NfsExport} -> $Drive ..."
& $MountExe -o "anon,nolock,mtype=soft" "${NfsServer}:${NfsExport}" $Drive
if ($LASTEXITCODE -ne 0) {
    Write-Host "unix-style failed ($LASTEXITCODE), trying UNC..."
    & $MountExe -o "anon,nolock,mtype=soft" "\\${NfsServer}\lima_data" $Drive
}
if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$Drive\")) {
    Write-Error "NFS mount failed (exit=$LASTEXITCODE). Server export untouched. Client still cannot attach."
    & $MountExe
    exit 1
}

Write-Host "OK mount:"
& $MountExe

# Same local name as Linux: C:\lima_data -> L:\
# Junction to NFS is forbidden; directory symlink often works for apps.
if (Test-Path $LocalName) {
    $item = Get-Item $LocalName -Force
    if ($item.Attributes.ToString() -match "ReparsePoint") {
        cmd /c "rmdir `"$LocalName`"" | Out-Null
    } elseif ($item.PSIsContainer -and @(Get-ChildItem $LocalName -Force).Count -eq 0) {
        Remove-Item $LocalName -Force
    } else {
        Write-Host "WARN: $LocalName exists and is not an empty link. Leaving it. Use $Drive\ directly."
        $LocalName = "$Drive\"
    }
}
if ($LocalName -eq "C:\lima_data") {
    cmd /c "mklink /D `"C:\lima_data`" `"$Drive\`""
    if ($LASTEXITCODE -ne 0) {
        Write-Host "symlink C:\lima_data failed; apps should use $Drive\"
        $LocalName = "$Drive\"
    }
}

Write-Host ""
Write-Host "Smoke list:"
Get-ChildItem $LocalName -ErrorAction SilentlyContinue | Select-Object -First 15 Name, Length, LastWriteTime | Format-Table -AutoSize

Write-Host ""
Write-Host "Set pilatus_config.yml:"
Write-Host "  image_path: /lima_data"
Write-Host "  remote_root: /lima_data"
Write-Host "  local_root: $([regex]::Escape($LocalName))"
Write-Host ""
Write-Host "Done. SAXS files on the share appear here under the lima_data name."
