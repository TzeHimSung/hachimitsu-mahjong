[CmdletBinding()]
param(
    [string]$LocalDir = 'logs/window-acceptance',
    [string]$PrivateDir = 'logs/private-acceptance',
    [string]$HistoricalCsv,
    [Parameter(Mandatory)][string]$OutputDir,
    [switch]$RequireETagGate
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$argsList = @('run', './scripts/studysummary', '-local', [IO.Path]::GetFullPath($LocalDir),
    '-private', [IO.Path]::GetFullPath($PrivateDir), '-out', [IO.Path]::GetFullPath($OutputDir))
if ($HistoricalCsv) { $argsList += @('-historical', [IO.Path]::GetFullPath($HistoricalCsv)) }
if ($RequireETagGate) { $argsList += '-require-pass' }
Push-Location -LiteralPath $root
try {
    go @argsList
    if ($LASTEXITCODE -ne 0) { throw 'Study summary failed or the required local ETag gate did not pass.' }
} finally {
    Pop-Location
}
