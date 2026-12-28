param(
    [ValidateSet('start', 'resume', 'stop', 'check')][string]$Action = 'start',
    [string]$BatchFolder = 'reports/g4_small_field_360_v1'
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$folder = [IO.Path]::GetFullPath($BatchFolder, $project)
$python = Join-Path $project '.venv/python.exe'
$entry = Join-Path $project 'python/run_g4_small_field_360.py'
$stopFile = Join-Path $folder 'stop.request'
$workerFile = Join-Path $folder 'worker.json'
if ($Action -eq 'check') {
    & $python -B $entry check $folder
    exit $LASTEXITCODE
}
if ($Action -eq 'stop') {
    if (-not (Test-Path -LiteralPath $workerFile)) { throw 'No recorded worker' }
    New-Item -ItemType File -Path $stopFile -Force | Out-Null
    return
}
if ($Action -eq 'start' -and (Test-Path -LiteralPath $folder)) {
    throw 'Batch directory already exists. Use resume.'
}
if ($Action -eq 'resume' -and -not (Test-Path -LiteralPath (Join-Path $folder 'campaign.json'))) {
    throw 'No campaign ledger to resume'
}
if ($Action -eq 'resume' -and (Test-Path -LiteralPath $workerFile)) {
    $owner = Get-Content -Raw -LiteralPath $workerFile | ConvertFrom-Json
    $prior = Get-Process -Id $owner.pid -ErrorAction SilentlyContinue
    if ($prior -and $prior.StartTime.ToUniversalTime().ToString('o') -eq $owner.started) {
        throw 'Worker is still active'
    }
}
New-Item -ItemType Directory -Path $folder -Force | Out-Null
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$stdout = Join-Path $folder "worker_$stamp.out.log"
$stderr = Join-Path $folder "worker_$stamp.err.log"
$process = Start-Process -FilePath $python -ArgumentList @('-B', '-u', ('"{0}"' -f $entry), 'run', ('"{0}"' -f $folder)) -WorkingDirectory $project -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
$receipt = @{pid=$process.Id; started=$process.StartTime.ToUniversalTime().ToString('o'); stdout=$stdout; stderr=$stderr}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $workerFile -Encoding utf8
$receipt | ConvertTo-Json
