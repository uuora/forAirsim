$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$program = Join-Path $root '.venv\python.exe'
$folder = Join-Path $root 'reports\g4_formal_20261223'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_ffff'
$log = Join-Path $folder "worker_$stamp.log"
$err = Join-Path $folder "worker_$stamp.err"
$worker = Start-Process -FilePath $program -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -ArgumentList '-u -B -X utf8 python\run_g4_formal.py --airsim' `
    -RedirectStandardOutput $log -RedirectStandardError $err
[pscustomobject]@{ProcessId=$worker.Id; Progress=(Join-Path $folder 'progress.json'); Log=$log; Errors=$err}
