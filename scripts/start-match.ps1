<#
.SYNOPSIS
    Start Hachimitsu public matchmaking (match-once) in a detached background process on Windows.

.DESCRIPTION
    Launches bin\hachimitsu.exe match-once without occupying the foreground terminal,
    detached from the caller console so foreground Ctrl+C or closing the terminal
    will not interrupt the running match. Records runtime metadata in
    logs\match\state\current.state so scripts\pause-match.ps1 can gracefully drain
    and wait for the current room to finish.

.EXAMPLE
    # Default RL champion model, unlimited rooms until settled ELO >= 1750
    .\scripts\start-match.ps1 -TargetElo 1750

    # Play at most 10 rooms with target ELO 1800
    .\scripts\start-match.ps1 -Rooms 10 -TargetElo 1800

    # Play unlimited rooms until paused via pause-match.ps1
    .\scripts\start-match.ps1 -Rooms 0

    # Override strategy to pure math V8 for 5 rooms
    .\scripts\start-match.ps1 -Strategy math -Rooms 5
#>
param(
    [Alias("Games")]
    [Nullable[int]]$Rooms = $null,
    [Alias("Elo")]
    [int]$TargetElo = 0,
    [ValidateSet("rl", "math", "tsumogiri")]
    [string]$Strategy = "rl",
    [string]$Model = "",
    [string]$OrtProvider = "",
    [ValidateSet("env", "direct")]
    [string]$Route = "env",
    [string]$TraceDir = "logs\trace",
    [string]$ReplayDir = "logs\replays",
    [string]$LogFile = "",
    [string]$Binary = "",
    [switch]$Build,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
Usage: .\scripts\start-match.ps1 [options]

Options:
  -Rooms <N>           Max sequential public match rooms to play (alias: -Games).
                       0 = unlimited. Omit while setting -TargetElo > 0 for unlimited
                       rooms until target ELO is reached; omit both for 1 room.
  -TargetElo <N>       Stop matchmaking once settled ELO >= N (alias: -TargetELO, -Elo). 0 disables.
  -Strategy <name>     Decision strategy: rl (default), math, or tsumogiri.
  -Model <path>        ONNX Actor model path (default for rl: models\rl_champion.onnx).
  -OrtProvider <name>  ONNX Runtime provider: cpu, auto, openvino, openvino-gpu, openvino-cpu, cuda.
  -Route <env|direct>  HTTP transport route (default: env).
  -TraceDir <dir>      Local timing trace directory (default: logs\trace; "" disables).
  -ReplayDir <dir>     Post-room replay archive directory (default: logs\replays; "" disables).
  -LogFile <path>      Combined stdout/stderr log file (default: logs\match\match-YYYYMMDD-HHMMSS.log).
  -Binary <path>       Custom hachimitsu binary path (default: bin\hachimitsu.exe).
  -Build               Force rebuild of bin\hachimitsu.exe before starting.
  -Help                Show this help message.

Environment:
  MAJIANG_TOKEN        Required global token (falls back to .env in repo root if unset).
"@
    exit 0
}

if ($null -ne $Rooms -and $Rooms -lt 0) {
    [Console]::Error.WriteLine("ERROR: -Rooms must be >= 0.")
    exit 2
}
if ($TargetElo -lt 0) {
    [Console]::Error.WriteLine("ERROR: -TargetElo must be >= 0.")
    exit 2
}
if (-not [string]::IsNullOrWhiteSpace($OrtProvider)) {
    $validProviders = @("cpu", "auto", "openvino", "openvino-gpu", "openvino-cpu", "cuda")
    if ($validProviders -notcontains $OrtProvider.Trim().ToLowerInvariant()) {
        [Console]::Error.WriteLine("ERROR: -OrtProvider must be one of: $($validProviders -join ', ').")
        exit 2
    }
}

$rootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$stateDir = Join-Path $rootDir "logs\match\state"
$stateFile = Join-Path $stateDir "current.state"

function Resolve-RepoPath {
    param([string]$Root, [string]$PathValue)
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        return [System.IO.Path]::GetFullPath($PathValue)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $Root $PathValue))
}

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

function Write-StateFileAtomic {
    param([string]$Path, [System.Collections.Specialized.OrderedDictionary]$Data)
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $lines = New-Object System.Collections.Generic.List[string]
    foreach ($key in $Data.Keys) {
        $val = [string]$Data[$key]
        $val = $val.Replace("`r", "").Replace("`n", "")
        $lines.Add("$key=$val")
    }
    $tmpPath = "$Path.tmp.$PID"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($tmpPath, $lines.ToArray(), $utf8NoBom)
    Move-Item -LiteralPath $tmpPath -Destination $Path -Force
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
        return $proc
    } catch {
        return $null
    }
}

function Read-TokenFromDotEnv {
    param([string]$EnvFile)
    if (-not (Test-Path -LiteralPath $EnvFile -PathType Leaf)) {
        return ""
    }
    foreach ($rawLine in [System.IO.File]::ReadAllLines($EnvFile, [System.Text.Encoding]::UTF8)) {
        $line = $rawLine.Trim()
        if ($line.Length -eq 0 -or $line.StartsWith("#")) { continue }
        if ($line -match '^(?:export\s+)?MAJIANG_TOKEN\s*=\s*(.*)$') {
            $val = $Matches[1].Trim()
            if (($val.Length -ge 2) -and (
                ($val.StartsWith('"') -and $val.EndsWith('"')) -or
                ($val.StartsWith("'") -and $val.EndsWith("'"))
            )) {
                $val = $val.Substring(1, $val.Length - 2)
            }
            return $val.Trim()
        }
    }
    return ""
}

function Read-LogTailShared {
    param([string]$Path, [int]$MaxLines = 30)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return @() }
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

function Quote-WinArg {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    for ($i = 0; $i -lt $Arg.Length; $i++) {
        $ch = $Arg[$i]
        if ($ch -eq '\') {
            $backslashes++
        } elseif ($ch -eq '"') {
            [void]$sb.Append('\', $backslashes * 2 + 1)
            [void]$sb.Append('"')
            $backslashes = 0
        } else {
            if ($backslashes -gt 0) {
                [void]$sb.Append('\', $backslashes)
                $backslashes = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($backslashes -gt 0) {
        [void]$sb.Append('\', $backslashes * 2)
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

if (-not ("HachimitsuBgLauncherV2" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

public sealed class HachimitsuLaunchedProcess : IDisposable {
    private const uint WAIT_OBJECT_0 = 0x00000000;
    private IntPtr _hProcess;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetExitCodeProcess(IntPtr hProcess, out uint lpExitCode);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    public int Pid { get; private set; }
    public long StartTimeTicks { get; private set; }

    public HachimitsuLaunchedProcess(int pid, IntPtr hProcess, long startTimeTicks) {
        Pid = pid;
        _hProcess = hProcess;
        StartTimeTicks = startTimeTicks;
    }

    public bool WaitForExit(int timeoutMs) {
        if (_hProcess == IntPtr.Zero) { return true; }
        uint wait = timeoutMs < 0 ? 0xFFFFFFFFu : (uint)timeoutMs;
        return WaitForSingleObject(_hProcess, wait) == WAIT_OBJECT_0;
    }

    public int GetExitCode() {
        if (_hProcess == IntPtr.Zero) { return 1; }
        uint code;
        if (!GetExitCodeProcess(_hProcess, out code)) {
            return 1;
        }
        return unchecked((int)code);
    }

    public void Dispose() {
        if (_hProcess != IntPtr.Zero) {
            CloseHandle(_hProcess);
            _hProcess = IntPtr.Zero;
        }
    }
}

public static class HachimitsuBgLauncherV2 {
    private const uint GENERIC_READ = 0x80000000;
    private const uint FILE_APPEND_DATA = 0x00000004;
    private const uint FILE_SHARE_READ = 0x00000001;
    private const uint FILE_SHARE_WRITE = 0x00000002;
    private const uint FILE_SHARE_DELETE = 0x00000004;
    private const uint OPEN_EXISTING = 3;
    private const uint OPEN_ALWAYS = 4;
    private const uint FILE_ATTRIBUTE_NORMAL = 0x00000080;
    private const int STARTF_USESTDHANDLES = 0x00000100;
    private const uint CREATE_NEW_PROCESS_GROUP = 0x00000200;
    private const uint EXTENDED_STARTUPINFO_PRESENT = 0x00080000;
    private const uint CREATE_NO_WINDOW = 0x08000000;
    private static readonly IntPtr PROC_THREAD_ATTRIBUTE_HANDLE_LIST = new IntPtr(0x00020002);
    private static readonly IntPtr INVALID_HANDLE_VALUE = new IntPtr(-1);

    [StructLayout(LayoutKind.Sequential)]
    private struct SECURITY_ATTRIBUTES {
        public int nLength;
        public IntPtr lpSecurityDescriptor;
        public bool bInheritHandle;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO {
        public int cb;
        public string lpReserved;
        public string lpDesktop;
        public string lpTitle;
        public int dwX;
        public int dwY;
        public int dwXSize;
        public int dwYSize;
        public int dwXCountChars;
        public int dwYCountChars;
        public int dwFillAttribute;
        public int dwFlags;
        public short wShowWindow;
        public short cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFOEX {
        public STARTUPINFO StartupInfo;
        public IntPtr lpAttributeList;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION {
        public IntPtr hProcess;
        public IntPtr hThread;
        public int dwProcessId;
        public int dwThreadId;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateFileW(
        string lpFileName,
        uint dwDesiredAccess,
        uint dwShareMode,
        ref SECURITY_ATTRIBUTES lpSecurityAttributes,
        uint dwCreationDisposition,
        uint dwFlagsAndAttributes,
        IntPtr hTemplateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool InitializeProcThreadAttributeList(
        IntPtr lpAttributeList,
        int dwAttributeCount,
        int dwFlags,
        ref IntPtr lpSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool UpdateProcThreadAttribute(
        IntPtr lpAttributeList,
        uint dwFlags,
        IntPtr Attribute,
        IntPtr lpValue,
        IntPtr cbSize,
        IntPtr lpPreviousValue,
        IntPtr lpReturnSize);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void DeleteProcThreadAttributeList(IntPtr lpAttributeList);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool CreateProcessW(
        string lpApplicationName,
        StringBuilder lpCommandLine,
        IntPtr lpProcessAttributes,
        IntPtr lpThreadAttributes,
        bool bInheritHandles,
        uint dwCreationFlags,
        IntPtr lpEnvironment,
        string lpCurrentDirectory,
        ref STARTUPINFOEX lpStartupInfo,
        out PROCESS_INFORMATION lpProcessInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetProcessTimes(
        IntPtr hProcess,
        out long lpCreationTime,
        out long lpExitTime,
        out long lpKernelTime,
        out long lpUserTime);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    public static HachimitsuLaunchedProcess StartDetached(string exePath, string commandLine, string workingDir, string logPath) {
        SECURITY_ATTRIBUTES sa = new SECURITY_ATTRIBUTES();
        sa.nLength = Marshal.SizeOf(typeof(SECURITY_ATTRIBUTES));
        sa.lpSecurityDescriptor = IntPtr.Zero;
        sa.bInheritHandle = true;

        IntPtr hNull = INVALID_HANDLE_VALUE;
        IntPtr hLog = INVALID_HANDLE_VALUE;
        IntPtr attrList = IntPtr.Zero;
        bool attrListInit = false;
        GCHandle handlesPin = new GCHandle();
        PROCESS_INFORMATION pi = new PROCESS_INFORMATION();
        bool transferredProcessHandle = false;

        try {
            hNull = CreateFileW(
                "NUL",
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                ref sa,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                IntPtr.Zero);
            if (hNull == INVALID_HANDLE_VALUE) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Failed to open NUL for stdin");
            }

            hLog = CreateFileW(
                logPath,
                FILE_APPEND_DATA,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                ref sa,
                OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                IntPtr.Zero);
            if (hLog == INVALID_HANDLE_VALUE) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Failed to open log file: " + logPath);
            }

            // Restrict handle inheritance strictly to [hNull, hLog] so caller pipes are never leaked.
            IntPtr listSize = IntPtr.Zero;
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref listSize);
            if (listSize == IntPtr.Zero) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList(size) failed");
            }
            attrList = Marshal.AllocHGlobal(listSize);
            if (!InitializeProcThreadAttributeList(attrList, 1, 0, ref listSize)) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "InitializeProcThreadAttributeList failed");
            }
            attrListInit = true;

            IntPtr[] inheritHandles = new IntPtr[] { hNull, hLog };
            handlesPin = GCHandle.Alloc(inheritHandles, GCHandleType.Pinned);
            if (!UpdateProcThreadAttribute(
                attrList,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handlesPin.AddrOfPinnedObject(),
                new IntPtr(inheritHandles.Length * IntPtr.Size),
                IntPtr.Zero,
                IntPtr.Zero)) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "UpdateProcThreadAttribute(HANDLE_LIST) failed");
            }

            STARTUPINFOEX siEx = new STARTUPINFOEX();
            siEx.StartupInfo.cb = Marshal.SizeOf(typeof(STARTUPINFOEX));
            siEx.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            siEx.StartupInfo.hStdInput = hNull;
            siEx.StartupInfo.hStdOutput = hLog;
            siEx.StartupInfo.hStdError = hLog;
            siEx.lpAttributeList = attrList;

            StringBuilder cmd = new StringBuilder(commandLine);
            uint flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT;
            bool ok = CreateProcessW(
                exePath,
                cmd,
                IntPtr.Zero,
                IntPtr.Zero,
                true,
                flags,
                IntPtr.Zero,
                workingDir,
                ref siEx,
                out pi);
            if (!ok) {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateProcessW failed for: " + exePath);
            }

            long startTicks = 0;
            long ct, et, kt, ut;
            if (GetProcessTimes(pi.hProcess, out ct, out et, out kt, out ut)) {
                startTicks = DateTime.FromFileTimeUtc(ct).Ticks;
            }

            transferredProcessHandle = true;
            return new HachimitsuLaunchedProcess(pi.dwProcessId, pi.hProcess, startTicks);
        } finally {
            if (pi.hThread != IntPtr.Zero) { CloseHandle(pi.hThread); }
            if (!transferredProcessHandle && pi.hProcess != IntPtr.Zero) { CloseHandle(pi.hProcess); }
            if (attrListInit) { DeleteProcThreadAttributeList(attrList); }
            if (attrList != IntPtr.Zero) { Marshal.FreeHGlobal(attrList); }
            if (handlesPin.IsAllocated) { handlesPin.Free(); }
            if (hLog != INVALID_HANDLE_VALUE) { CloseHandle(hLog); }
            if (hNull != INVALID_HANDLE_VALUE) { CloseHandle(hNull); }
        }
    }
}
"@
}

# 1. Single-instance guard
if (Test-Path -LiteralPath $stateFile -PathType Leaf) {
    $existing = Read-StateFile $stateFile
    $running = Get-TrackedProcess $existing
    if ($null -ne $running) {
        Write-Host "A background match process is already running:" -ForegroundColor Yellow
        Write-Host "  PID:        $($running.Id)"
        Write-Host "  Strategy:   $($existing['STRATEGY'])"
        Write-Host "  Rooms:      $($existing['ROOMS'])"
        Write-Host "  Target ELO: $($existing['TARGET_ELO'])"
        Write-Host "  Log file:   $($existing['LOG_FILE'])"
        Write-Host "Run '.\scripts\pause-match.ps1' to drain and stop it before starting a new session." -ForegroundColor Yellow
        exit 1
    }
    if ($existing.ContainsKey("DRAIN_FILE") -and -not [string]::IsNullOrWhiteSpace($existing["DRAIN_FILE"])) {
        Remove-Item -LiteralPath $existing["DRAIN_FILE"] -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
}

# 2. Validate strategy & model
$resolvedModel = ""
if ($Strategy -eq "rl") {
    if ([string]::IsNullOrWhiteSpace($Model)) {
        $Model = "models\rl_champion.onnx"
    }
    $resolvedModel = Resolve-RepoPath $rootDir $Model
    if (-not (Test-Path -LiteralPath $resolvedModel -PathType Leaf)) {
        [Console]::Error.WriteLine(("ERROR: RL model file not found: {0}`nProvide an ONNX model via -Model <path>, place the champion weights at models\rl_champion.onnx, or use -Strategy math." -f $resolvedModel))
        exit 1
    }
} elseif (-not [string]::IsNullOrWhiteSpace($Model)) {
    [Console]::Error.WriteLine("ERROR: -Model can only be specified when -Strategy is 'rl'.")
    exit 2
}

# 3. Resolve MAJIANG_TOKEN (env first, then .env fallback; never printed or written to args/state)
$origToken = $env:MAJIANG_TOKEN
$tokenWasSet = -not [string]::IsNullOrWhiteSpace($origToken)
$resolvedToken = if ($tokenWasSet) { $origToken.Trim() } else { Read-TokenFromDotEnv (Join-Path $rootDir ".env") }
if ([string]::IsNullOrWhiteSpace($resolvedToken)) {
    [Console]::Error.WriteLine('ERROR: MAJIANG_TOKEN is not set. Set $env:MAJIANG_TOKEN = "<your-global-token>" or define MAJIANG_TOKEN in .env.')
    exit 1
}

# 4. Resolve and build binary if needed
$isDefaultBin = [string]::IsNullOrWhiteSpace($Binary)
$binPath = if ($isDefaultBin) { Join-Path $rootDir "bin\hachimitsu.exe" } else { Resolve-RepoPath $rootDir $Binary }

if ($isDefaultBin) {
    $needBuild = $Build.IsPresent -or (-not (Test-Path -LiteralPath $binPath -PathType Leaf))
    if (-not $needBuild) {
        $helpOut = (& $binPath --help 2>&1 | Out-String)
        if ($LASTEXITCODE -ne 0 -or $helpOut -notmatch '--drain-file') {
            Write-Host "Existing bin\hachimitsu.exe is outdated (missing --drain-file); rebuilding..." -ForegroundColor Yellow
            $needBuild = $true
        }
    }
    if ($needBuild) {
        $binDir = Split-Path -Parent $binPath
        if (-not (Test-Path -LiteralPath $binDir)) {
            New-Item -ItemType Directory -Path $binDir -Force | Out-Null
        }
        Write-Host "Building bin\hachimitsu.exe..." -ForegroundColor Cyan
        Push-Location $rootDir
        try {
            & go build -trimpath -o $binPath ./cmd/hachimitsu
            if ($LASTEXITCODE -ne 0) {
                throw "go build failed with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    }
} else {
    if (-not (Test-Path -LiteralPath $binPath -PathType Leaf)) {
        [Console]::Error.WriteLine("ERROR: Specified binary not found: $binPath")
        exit 1
    }
    $helpOut = (& $binPath --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0 -or $helpOut -notmatch '--drain-file') {
        [Console]::Error.WriteLine("ERROR: Specified binary does not support --drain-file: $binPath")
        exit 1
    }
}

# 5. Prepare directories, log path, and unique drain file path
$now = Get-Date
$stamp = $now.ToString("yyyyMMdd-HHmmss")
$randHex = ([guid]::NewGuid().ToString("N")).Substring(0, 8)
$runId = "$stamp-$randHex"

$resolvedLog = if ([string]::IsNullOrWhiteSpace($LogFile)) {
    Join-Path $rootDir "logs\match\match-$stamp.log"
} else {
    Resolve-RepoPath $rootDir $LogFile
}
$drainFile = Join-Path $stateDir "run-$runId.drain"

$resolvedTrace = if ([string]::IsNullOrWhiteSpace($TraceDir)) { "" } else { Resolve-RepoPath $rootDir $TraceDir }
$resolvedReplay = if ([string]::IsNullOrWhiteSpace($ReplayDir)) { "" } else { Resolve-RepoPath $rootDir $ReplayDir }

foreach ($d in @($stateDir, (Split-Path -Parent $resolvedLog), $resolvedTrace, $resolvedReplay)) {
    if (-not [string]::IsNullOrWhiteSpace($d) -and -not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# 6. Assemble hachimitsu arguments (preserving resolveMatchRooms semantics)
$cliArgs = New-Object System.Collections.Generic.List[string]
$cliArgs.Add("match-once")
$cliArgs.Add("--strategy")
$cliArgs.Add($Strategy)
if ($Strategy -eq "rl") {
    $cliArgs.Add("--model")
    $cliArgs.Add($resolvedModel)
}
if (-not [string]::IsNullOrWhiteSpace($OrtProvider)) {
    $cliArgs.Add("--ort-provider")
    $cliArgs.Add($OrtProvider.Trim())
}
if ($null -ne $Rooms) {
    $cliArgs.Add("--rooms")
    $cliArgs.Add([string]$Rooms)
}
if ($TargetElo -gt 0) {
    $cliArgs.Add("--target-elo")
    $cliArgs.Add([string]$TargetElo)
}
$cliArgs.Add("--route")
$cliArgs.Add($Route)
if (-not [string]::IsNullOrWhiteSpace($resolvedTrace)) {
    $cliArgs.Add("--trace-dir")
    $cliArgs.Add($resolvedTrace)
}
if (-not [string]::IsNullOrWhiteSpace($resolvedReplay)) {
    $cliArgs.Add("--replay-dir")
    $cliArgs.Add($resolvedReplay)
}
$cliArgs.Add("--drain-file")
$cliArgs.Add($drainFile)

$effectiveRoomsDisplay = if ($null -ne $Rooms) {
    if ($Rooms -eq 0) { "unlimited" } else { [string]$Rooms }
} elseif ($TargetElo -gt 0) {
    "unlimited (auto via target-elo)"
} else {
    "1 (default)"
}

$quotedParts = New-Object System.Collections.Generic.List[string]
$quotedParts.Add((Quote-WinArg $binPath))
foreach ($a in $cliArgs) {
    $quotedParts.Add((Quote-WinArg $a))
}
$commandLine = [string]::Join(" ", $quotedParts.ToArray())

# 7. Launch detached background process
$launched = $null
try {
    if (-not $tokenWasSet) {
        $env:MAJIANG_TOKEN = $resolvedToken
    }
    $launched = [HachimitsuBgLauncherV2]::StartDetached($binPath, $commandLine, $rootDir, $resolvedLog)
} finally {
    if (-not $tokenWasSet) {
        if ($null -eq $origToken) {
            Remove-Item Env:MAJIANG_TOKEN -ErrorAction SilentlyContinue
        } else {
            $env:MAJIANG_TOKEN = $origToken
        }
    }
}

try {
    $childPid = $launched.Pid
    $startTicks = if ($launched.StartTimeTicks -gt 0) { [string]$launched.StartTimeTicks } else { "" }
    $procName = [System.IO.Path]::GetFileNameWithoutExtension($binPath)
    $childProc = Get-Process -Id $childPid -ErrorAction SilentlyContinue
    if ($null -ne $childProc) {
        try {
            if ([string]::IsNullOrWhiteSpace($startTicks)) {
                $startTicks = [string]$childProc.StartTime.ToUniversalTime().Ticks
            }
            $procName = $childProc.ProcessName
        } catch { }
    }

    $state = [ordered]@{
        PID              = [string]$childPid
        PROCESS_NAME     = $procName
        START_TIME_TICKS = $startTicks
        RUN_ID           = $runId
        DRAIN_FILE       = $drainFile
        LOG_FILE         = $resolvedLog
        TRACE_DIR        = $resolvedTrace
        REPLAY_DIR       = $resolvedReplay
        STRATEGY         = $Strategy
        MODEL            = $resolvedModel
        ROOMS            = $effectiveRoomsDisplay
        TARGET_ELO       = [string]$TargetElo
        ROUTE            = $Route
        ORT_PROVIDER     = $OrtProvider.Trim()
        STARTED_AT       = $now.ToString("yyyy-MM-ddTHH:mm:ssK")
    }
    Write-StateFileAtomic -Path $stateFile -Data $state

    # 8. Startup health check (1.5s) using direct Win32 process handle (zero exit-code race)
    $exitedEarly = $launched.WaitForExit(1500)
    if ($exitedEarly) {
        Start-Sleep -Milliseconds 150
        Remove-Item -LiteralPath $drainFile -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
        $tail = Read-LogTailShared -Path $resolvedLog -MaxLines 30
        $code = $launched.GetExitCode()
        if ($code -eq 0) {
            Write-Host "Background match process exited cleanly during startup (exit code 0)." -ForegroundColor Yellow
            if ($tail.Count -gt 0) {
                Write-Host "--- Log output ($resolvedLog) ---" -ForegroundColor DarkGray
                foreach ($l in $tail) { Write-Host $l }
            }
            exit 0
        } else {
            Write-Host "ERROR: Background match process exited early (exit code $code)." -ForegroundColor Red
            if ($tail.Count -gt 0) {
                Write-Host "--- Log output ($resolvedLog) ---" -ForegroundColor DarkGray
                foreach ($l in $tail) { Write-Host $l }
            }
            exit $code
        }
    }
} finally {
    if ($null -ne $launched) { $launched.Dispose() }
}

Write-Host "Started Hachimitsu matchmaking in background." -ForegroundColor Green
Write-Host "  PID:        $childPid"
Write-Host "  Strategy:   $Strategy"
if ($Strategy -eq "rl") {
    Write-Host "  Model:      $resolvedModel"
}
Write-Host "  Rooms:      $effectiveRoomsDisplay"
Write-Host "  Target ELO: $(if ($TargetElo -gt 0) { $TargetElo } else { 'off' })"
Write-Host "  Route:      $Route"
if (-not [string]::IsNullOrWhiteSpace($resolvedTrace)) {
    Write-Host "  Trace dir:  $resolvedTrace"
}
if (-not [string]::IsNullOrWhiteSpace($resolvedReplay)) {
    Write-Host "  Replay dir: $resolvedReplay"
}
Write-Host "  Log file:   $resolvedLog"
Write-Host ""
Write-Host "Follow logs:  Get-Content -LiteralPath `"$resolvedLog`" -Wait" -ForegroundColor Cyan
Write-Host "Graceful stop: .\scripts\pause-match.ps1" -ForegroundColor Cyan
exit 0
