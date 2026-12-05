$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
$starter = Join-Path $PSScriptRoot 'start_peakcut.ps1'
$exporter = Join-Path $PSScriptRoot 'export_finished_clips.py'
$source = Join-Path $repo 'data\users\u_local'
$clipRoot = Join-Path (Split-Path -Parent $repo) 'PeakCut-Clips'
$ready = Join-Path $clipRoot 'ready'
$viral = Join-Path $clipRoot 'viral'
$log = Join-Path $repo 'logs\clip-export.log'
$ownCreator = $env:PEAKCUT_OWN_CREATOR
$localSettings = Join-Path $PSScriptRoot 'clip-export.local.ps1'
if (Test-Path -LiteralPath $localSettings) { . $localSettings }

if (-not (Test-Path -LiteralPath $python)) { throw "PeakCut Python environment not found: $python" }
if (-not (Test-Path -LiteralPath $starter)) { throw "PeakCut launcher not found: $starter" }
New-Item -ItemType Directory -Force -Path $ready, $viral, (Split-Path -Parent $log) | Out-Null

# Run a watcher in the background. Passing explicit paths keeps all output on D:.
$exportArgs = @(
    '-u', "`"$exporter`"", '--source-root', "`"$source`"", '--destination', "`"$ready`"",
    '--include-video-jobs', '--viral-destination', "`"$viral`"", '--own-creator', $ownCreator,
    '--require-censor-version', '1',
    '--watch', '--interval-seconds', '60', '--log-file', "`"$log`""
)
Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList $exportArgs -WorkingDirectory $repo | Out-Null

& $starter
