$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
$stdout = Join-Path $repo 'data\peakcut-server.stdout.log'
$stderr = Join-Path $repo 'data\peakcut-server.stderr.log'
$serverTask = 'PeakCut Twitch Auto Watch'
$url = 'http://127.0.0.1:8765/app'

function Test-PeakCutPort {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $result = $client.BeginConnect('127.0.0.1', 8765, $null, $null)
        if (-not $result.AsyncWaitHandle.WaitOne(400)) { return $false }
        $client.EndConnect($result)
        return $true
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

try {
    if (-not (Test-PeakCutPort)) {
        $started = $false
        try {
            Start-ScheduledTask -TaskName $serverTask -ErrorAction Stop
            $started = $true
        } catch {
            if (-not (Test-Path -LiteralPath $python)) { throw "PeakCut Python environment is missing: $python" }
            Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList @('-u', '-m', 'studio.server') `
                -WorkingDirectory $repo -RedirectStandardOutput $stdout -RedirectStandardError $stderr | Out-Null
            $started = $true
        }
        $ready = $false
        for ($attempt = 0; $attempt -lt 90; $attempt++) {
            if (Test-PeakCutPort) { $ready = $true; break }
            Start-Sleep -Seconds 1
        }
        if (-not $ready) {
            throw "PeakCut's background task did not open localhost port 8765 in time. Check the task named '$serverTask'."
        }
    }

    Start-Process -FilePath $url
} catch {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show($_.Exception.Message, 'PeakCut could not start', 'OK', 'Error') | Out-Null
    exit 1
}
