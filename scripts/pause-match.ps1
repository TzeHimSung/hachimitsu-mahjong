<#
.SYNOPSIS
    Gracefully drain and stop the running background Hachimitsu match process on Windows.

.DESCRIPTION
    Signals the background hachimitsu match-once process via its idempotent drain
    control file so it stops admitting new rooms, completes the current room (including
    ELO settlement and replay archiving), and exits cleanly. By default, blocks in the
    foreground streaming new log lines until the background process exits.

.EXAMPLE
    # Request graceful drain and wait until the current room finishes
    .\scripts\pause-match.ps1

    # Request graceful drain and return immediately
    .\scripts\pause-match.ps1 -NoWait

    # Wait at most 10 minutes (does NOT kill the background bot on timeout)
    .\scripts\pause-match.ps1 -TimeoutSec 600

    # Force-terminate immediately (abandons in-progress room)
    .\scripts\pause-match.ps1 -Force
#>
param(
    [switch]$NoWait,
    [int]$TimeoutSec = 0,
    [int]$PollSec = 2,
    [switch]$Force,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
Usage: .\scripts\pause-match.ps1 [options]

Options:
  -NoWait            Write the drain control file and return immediately without waiting.
  -TimeoutSec <N>    Max seconds to wait before returning (0 = unlimited; default: 0).
                     On timeout, returns exit code 124 without killing the background bot.
  -PollSec <N>       Log/status polling interval in seconds (default: 2, min: 1).
  -Force             Force-terminate the background process immediately (abandons current room).
  -Help              Show this help message.
"@
    exit 0
}

if ($TimeoutSec -lt 0) {
    [Console]::Error.WriteLine("ERROR: -TimeoutSec must be >= 0.")
    exit 2
}
if ($PollSec -lt 1) {
    [Console]::Error.WriteLine("ERROR: -PollSec must be >= 1.")
    exit 2
}

$rootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$stateDir = Join-Path $rootDir "logs\match\state"
$stateFile = Join-Path $stateDir "current.state"

function Read-StateFile {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $map
    }
    foreach ($rawLine in [System.IO.File]::ReadAllLines($Path, [System.Text.Encoding]::UTF8)) {
        $line = $rawLine.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith("#")) { continue }
        $idx = $line.IndexOf("=")
        if ($idx -gt 0) {
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1)
            $map[$k] = $v
        }
    }
    return $map
}

function Get-TrackedProcess {
    param([hashtable]$State)
    if (-not $State.ContainsKey("PID")) { return $null }
    $procId = 0
    if (-not [int]::TryParse($State["PID"], [ref]$procId) -or $procId -le 0) {
        return $null
    }
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($null -eq $proc) { return $null }
    try {
        if ($proc.HasExited) { return $null }
        if ($State.ContainsKey("PROCESS_NAME") -and -not [string]::IsNullOrWhiteSpace($State["PROCESS_NAME"])) {
            if ($proc.ProcessName -ne $State["PROCESS_NAME"]) { return $null }
        }
        if ($State.ContainsKey("START_TIME_TICKS") -and -not [string]::IsNullOrWhiteSpace($State["START_TIME_TICKS"])) {
            $expectedTicks = 0L
            if ([long]::TryParse($State["START_TIME_TICKS"], [ref]$expectedTicks)) {
                $actualTicks = $proc.StartTime.ToUniversalTime().Ticks
                if ([Math]::Abs($actualTicks - $expectedTicks) -gt [TimeSpan]::FromSeconds(2).Ticks) {
                    return $null
                }
            }
        }
        # Eagerly open the OS process handle while running so ExitCode stays readable after exit.
        try { $null = $proc.Handle } catch { }
        return $proc
    } catch {
        return $null
    }
}

function Get-FileLengthShared {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path) -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return 0L
    }
    try {
        $info = New-Object System.IO.FileInfo($Path)
        return $info.Length
    } catch {
        return 0L
    }
}

function Read-NewLogLinesShared {
    param([string]$Path, [long]$Offset)
    $result = @{ Lines = @(); NextOffset = $Offset }
    if ([string]::IsNullOrWhiteSpace($Path) -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $result
    }
    $fs = $null
    $sr = $null
    try {
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $fs = New-Object System.IO.FileStream($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        $curOffset = $Offset
        if ($curOffset -gt $fs.Length) {
            $curOffset = 0L
        }
        [void]$fs.Seek($curOffset, [System.IO.SeekOrigin]::Begin)
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $false)
        $lines = New-Object System.Collections.Generic.List[string]
        while ($null -ne ($line = $sr.ReadLine())) {
            $lines.Add($line)
        }
        $result.Lines = $lines.ToArray()
        $result.NextOffset = $fs.Position
        return $result
    } catch {
        return $result
    } finally {
        if ($null -ne $sr) { $sr.Dispose() }
        if ($null -ne $fs) { $fs.Dispose() }
    }
}

function Read-LogTailShared {
    param([string]$Path, [int]$MaxLines = 15)
    if ([string]::IsNullOrWhiteSpace($Path) -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return @()
    }
    $fs = $null
    $sr = $null
    try {
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $fs = New-Object System.IO.FileStream($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8, $true)
        $all = New-Object System.Collections.Generic.List[string]
        while ($null -ne ($line = $sr.ReadLine())) {
            $all.Add($line)
        }
        if ($all.Count -le $MaxLines) {
            return $all.ToArray()
        }
        return $all.GetRange($all.Count - $MaxLines, $MaxLines).ToArray()
    } catch {
        return @()
    } finally {
        if ($null -ne $sr) { $sr.Dispose() }
        if ($null -ne $fs) { $fs.Dispose() }
    }
}

if (-not (Test-Path -LiteralPath $stateFile -PathType Leaf)) {
    Write-Host "No running background match session found." -ForegroundColor Yellow
    exit 0
}

$state = Read-StateFile $stateFile
$procId = $state["PID"]
$drainFile = $state["DRAIN_FILE"]
$logFile = $state["LOG_FILE"]

$proc = Get-TrackedProcess $state
if ($null -eq $proc) {
    Write-Host "Background match process (PID $procId) is already stopped." -ForegroundColor Yellow
    if (-not [string]::IsNullOrWhiteSpace($logFile) -and (Test-Path -LiteralPath $logFile -PathType Leaf)) {
        Write-Host "Log file: $logFile"
        $tail = Read-LogTailShared -Path $logFile -MaxLines 10
        if ($tail.Count -gt 0) {
            Write-Host "--- Recent log lines ---" -ForegroundColor DarkGray
            foreach ($l in $tail) { Write-Host $l }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($drainFile)) {
        Remove-Item -LiteralPath $drainFile -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
    exit 0
}

if ($Force) {
    Write-Host "Force-stopping background match process (PID $($proc.Id))..." -ForegroundColor Yellow
    try {
        Stop-Process -Id $proc.Id -Force -ErrorAction Stop
    } catch {
        $proc.Refresh()
        if (-not $proc.HasExited) { throw }
    }
    if (-not $proc.HasExited) {
        [void]$proc.WaitForExit(5000)
    }
    if (-not [string]::IsNullOrWhiteSpace($drainFile)) {
        Remove-Item -LiteralPath $drainFile -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
    Write-Host "Background match process (PID $($proc.Id)) terminated." -ForegroundColor Green
    if (-not [string]::IsNullOrWhiteSpace($logFile)) {
        Write-Host "Log file: $logFile"
    }
    exit 0
}

if ([string]::IsNullOrWhiteSpace($drainFile)) {
    [Console]::Error.WriteLine("ERROR: State file $stateFile does not contain DRAIN_FILE; cannot request graceful drain.")
    exit 1
}

# Capture current log position right before triggering drain so the drain log line is displayed
[long]$logOffset = Get-FileLengthShared -Path $logFile
$alreadyRequested = Test-Path -LiteralPath $drainFile -PathType Leaf

$drainDir = Split-Path -Parent $drainFile
if (-not (Test-Path -LiteralPath $drainDir)) {
    New-Item -ItemType Directory -Path $drainDir -Force | Out-Null
}
if (-not $alreadyRequested) {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $payload = "requested_at=$((Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK'))`n"
    [System.IO.File]::WriteAllText($drainFile, $payload, $utf8NoBom)
    Write-Host "Drain requested for background match process (PID $($proc.Id))." -ForegroundColor Cyan
} else {
    Write-Host "Drain was already requested for background match process (PID $($proc.Id))." -ForegroundColor Cyan
}

if ($NoWait) {
    Write-Host "The bot will finish the current room (and replay archive) and exit cleanly."
    if (-not [string]::IsNullOrWhiteSpace($logFile)) {
        Write-Host "Log file: $logFile"
    }
    exit 0
}

Write-Host "Waiting for the current room and replay archive to finish..."
Write-Host "Tip: Press Ctrl+C to stop waiting; the background bot will continue draining safely." -ForegroundColor DarkGray

$startWait = [DateTime]::UtcNow
$lastActivity = $startWait
$pollMs = $PollSec * 1000

while ($true) {
    $proc.Refresh()
    $readRes = Read-NewLogLinesShared -Path $logFile -Offset $logOffset
    $logOffset = $readRes.NextOffset
    if ($readRes.Lines.Count -gt 0) {
        foreach ($l in $readRes.Lines) { Write-Host $l }
        $lastActivity = [DateTime]::UtcNow
    }
    if ($proc.HasExited) {
        break
    }

    $nowUtc = [DateTime]::UtcNow
    $elapsedSec = [int][Math]::Floor(($nowUtc - $startWait).TotalSeconds)
    if ($TimeoutSec -gt 0 -and $elapsedSec -ge $TimeoutSec) {
        Write-Host "Timed out after ${TimeoutSec}s while waiting for PID $($proc.Id)." -ForegroundColor Yellow
        Write-Host "The background process was NOT killed and is still draining. Log: $logFile" -ForegroundColor Yellow
        exit 124
    }
    if (($nowUtc - $lastActivity).TotalSeconds -ge 20) {
        Write-Host ("[{0}] Still waiting for PID {1} to finish current room (elapsed {2}s)..." -f (Get-Date -Format "HH:mm:ss"), $proc.Id, $elapsedSec) -ForegroundColor DarkGray
        $lastActivity = $nowUtc
    }

    # Sleep in short slices for responsive exit detection and Ctrl+C handling
    $slept = 0
    while ($slept -lt $pollMs) {
        $step = [Math]::Min(500, $pollMs - $slept)
        Start-Sleep -Milliseconds $step
        $slept += $step
        $proc.Refresh()
        if ($proc.HasExited) { break }
    }
}

# Flush final log output after process exit
Start-Sleep -Milliseconds 200
$finalRes = Read-NewLogLinesShared -Path $logFile -Offset $logOffset
foreach ($l in $finalRes.Lines) { Write-Host $l }

$exitCode = 0
try {
    $exitCode = $proc.ExitCode
} catch {
    $exitCode = 0
}

Remove-Item -LiteralPath $drainFile -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue

if ($exitCode -eq 0) {
    Write-Host "Background match process (PID $($proc.Id)) paused and exited cleanly (exit code 0)." -ForegroundColor Green
} else {
    Write-Host "Background match process (PID $($proc.Id)) exited with code $exitCode." -ForegroundColor Yellow
}
if (-not [string]::IsNullOrWhiteSpace($logFile)) {
    Write-Host "Log file: $logFile"
}
exit $exitCode
