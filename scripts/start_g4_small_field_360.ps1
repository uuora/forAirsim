param(
    [ValidateSet('start', 'pilot', 'resume', 'stop', 'status', 'check')][string]$Action = 'start',
    [string]$BatchFolder = 'reports/g4_small_field_360_speed20_20261229'
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$folder = [IO.Path]::GetFullPath($BatchFolder)
$python = Join-Path $project '.venv/python.exe'
$entry = Join-Path $project 'python/run_g4_small_field_360.py'
$stopFile = Join-Path $folder 'stop.request'
$workerFile = Join-Path $folder 'worker.json'
$ledger = Join-Path $folder 'campaign.json'
$workerAlive = $false
if (Test-Path -LiteralPath $workerFile) {
    $owner = Get-Content -Raw -LiteralPath $workerFile -Encoding utf8 | ConvertFrom-Json
    $prior = Get-Process -Id $owner.pid -ErrorAction SilentlyContinue
    if ($prior) {
        $workerAlive = $prior.StartTime.ToUniversalTime().Ticks -eq ([datetime]$owner.started).ToUniversalTime().Ticks
    }
}
if ($Action -eq 'status') {
    if (-not (Test-Path -LiteralPath $ledger)) { throw 'Campaign ledger is not available yet' }
    $book = Get-Content -Raw -LiteralPath $ledger -Encoding utf8 | ConvertFrom-Json
    $entries = @($book.results.PSObject.Properties | ForEach-Object { $_.Value })
    $closed = @($entries | Where-Object { $_.status -notin @('running', 'needs_reconciliation') })
    $unresolved = @($entries | Where-Object { $_.status -in @('running', 'needs_reconciliation') })
    $passed = @($closed | Where-Object { $_.status -eq 'passed' })
    $mean = ($closed | Measure-Object -Property host_wall_s -Average).Average
    $eta = if ($mean -and $workerAlive -and $owner.action -eq 'run') {
        (Get-Date).AddSeconds((360 - $closed.Count) * $mean).ToString('yyyy-MM-dd HH:mm:ss zzz')
    }
    [PSCustomObject]@{
        Planned = 360
        Completed = $closed.Count
        Passed = $passed.Count
        Failed = $closed.Count - $passed.Count
        WorkerAlive = $workerAlive
        WorkerPid = $owner.pid
        Mode = $owner.action
        StopRequested = Test-Path -LiteralPath $stopFile
        ActiveOrUnresolved = @($unresolved | ForEach-Object { $_.experiment_id })
        EstimatedFinishLocal = $eta
        Finished = $book.finished
        FinalAudit = Test-Path -LiteralPath (Join-Path $folder 'final_audit.json')
        Stdout = $owner.stdout
        Stderr = $owner.stderr
    } | ConvertTo-Json
    return
}
if ($Action -eq 'check') {
    if ($workerAlive) { throw 'Worker is still active. Use status.' }
    & $python -B $entry check $folder
    exit $LASTEXITCODE
}
if ($Action -eq 'stop') {
    if (-not (Test-Path -LiteralPath $workerFile)) { throw 'No recorded worker' }
    New-Item -ItemType File -Path $stopFile -Force | Out-Null
    return
}
if ($Action -in @('start', 'pilot') -and (Test-Path -LiteralPath $folder)) {
    throw 'Batch directory already exists. Use resume.'
}
if ($Action -eq 'resume' -and -not (Test-Path -LiteralPath $ledger)) {
    throw 'No campaign ledger to resume'
}
if ($Action -eq 'resume') {
    if ($workerAlive) { throw 'Worker is still active' }
    $book = Get-Content -Raw -LiteralPath $ledger -Encoding utf8 | ConvertFrom-Json
    if ($book.finished) { throw 'Campaign is already complete. Use check.' }
}
New-Item -ItemType Directory -Path $folder -Force | Out-Null
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$stdout = Join-Path $folder "worker_$stamp.out.log"
$stderr = Join-Path $folder "worker_$stamp.err.log"
$mode = if ($Action -eq 'pilot') { 'pilot' } else { 'run' }
$process = Start-Process -FilePath $python -ArgumentList @('-B', '-u', ('"{0}"' -f $entry), $mode, ('"{0}"' -f $folder)) -WorkingDirectory $project -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
$receipt = @{pid=$process.Id; action=$mode; started=$process.StartTime.ToUniversalTime().ToString('o'); stdout=$stdout; stderr=$stderr}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $workerFile -Encoding utf8
$receipt | ConvertTo-Json
