# Sync mf_supervised_lab (supervisor) -> portable\MF\project
# Does NOT rebuild runtime. Does NOT modify the lab source tree.
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Lab = Join-Path (Split-Path $Root -Parent) "mf_supervised_lab"
if (-not (Test-Path (Join-Path $Lab "helper.py"))) {
  throw "Supervisor lab not found: $Lab"
}

$Dst = Join-Path $Root "portable\MF\project"
New-Item -ItemType Directory -Force -Path $Dst | Out-Null

$files = @(
  "helper.py", "ocean.py", "ocean_usb_worker.py", "response_device.py", "status_window.py",
  "mocks.py", "sample_config.yml", "mf_heads.example.json", "pilatus_config.yml",
  "pilatus_detector.py", "requirements.txt", "environment.yml", "hw_check.py",
  "tools_plot_unc_trajectory.py", "table.csv",
  "supervised_check.ipynb", "closed_loop_run.ipynb",
  "closed_loop_dual_run.ipynb", "closed_loop_saxs_run.ipynb",
  "README.md", "HANDOFF.md", "КАК_ЗАПУСТИТЬ.txt"
)
foreach ($f in $files) {
  $s = Join-Path $Lab $f
  if (Test-Path $s) {
    Copy-Item $s (Join-Path $Dst $f) -Force
  }
}

$ex = Join-Path $Dst "mf_heads.example.json"
$heads = Join-Path $Dst "mf_heads.json"
if ((Test-Path $ex) -and -not (Test-Path $heads)) {
  Copy-Item $ex $heads -Force
}

foreach ($dir in @(
  "device_supervisor", "supervised", "closed_loop",
  "tests", "tests_supervisor", "hub", "docs", "examples", "scripts"
)) {
  $s = Join-Path $Lab $dir
  if (Test-Path $s) {
    robocopy $s (Join-Path $Dst $dir) /E /XD __pycache__ .ipynb_checkpoints /NFL /NDL /NJH /NJS /nc /ns /np | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed for $dir RC=$LASTEXITCODE" }
  }
}

$legacy = Join-Path $Dst "проверка.ipynb"
if (Test-Path $legacy) { Remove-Item $legacy -Force }

New-Item -ItemType Directory -Force -Path (Join-Path $Dst "logs"), (Join-Path $Dst "scans"), (Join-Path $Dst "campaign_runs") | Out-Null
@(
  "PORTABLE SUPERVISOR PROJECT",
  "Source: $Lab",
  "Synced: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
  "Main notebook: closed_loop_run.ipynb",
  "Also: supervised_check.ipynb"
) | Set-Content -Path (Join-Path $Dst "SOURCE.txt") -Encoding UTF8

Write-Host "Synced supervisor lab -> $Dst"
Write-Host "Main notebook: closed_loop_run.ipynb"
