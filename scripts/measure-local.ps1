[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('baseline','off','etag')][string]$Build,
    [Parameter(Mandatory)][string]$RunDir,
    [ValidateSet(1,10)][int[]]$Tables = @(1,10),
    [ValidateRange(1,30)][int]$Cycles = 20
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$out = [IO.Path]::GetFullPath($RunDir)
$null = [IO.Directory]::CreateDirectory($out)
$work = $root
$goArgs = @('test','-count=1','-timeout=5m','-v','-run','^TestMeasureWindowBudget$')
if ($Build -eq 'baseline') {
    $work = Join-Path $out 'baseline-src'
    $zip = Join-Path $out 'baseline-src.zip'
    if (Test-Path -LiteralPath $work) { throw 'Choose a new run directory for the baseline.' }
    git -C $root archive --format=zip -o $zip 73262b7
    if ($LASTEXITCODE -ne 0) { throw 'Cannot extract baseline.' }
    Expand-Archive -LiteralPath $zip -DestinationPath $work
    $key = Join-Path $work 'internal/bot/budget_fixture_test.go'
    $mapping = @{Replace=@{$key=(Join-Path $root 'internal/bot/budget_fixture_test.go')}}
    $overlay = Join-Path $out 'fixture-overlay.json'
    [IO.File]::WriteAllText($overlay,($mapping | ConvertTo-Json -Depth 3))
    $goArgs += "-overlay=$overlay"
}
$oldEnv = @{}
foreach ($key in 'HACHIMITSU_BUDGET_CACHE','HACHIMITSU_BUDGET_CYCLES','HACHIMITSU_BUDGET_TABLES','HACHIMITSU_BUDGET_DIR') {
    $oldEnv[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
}
$env:HACHIMITSU_BUDGET_CACHE = if ($Build -eq 'etag') {'etag'} else {'off'}
$env:HACHIMITSU_BUDGET_CYCLES = "$Cycles"
Push-Location -LiteralPath $work
try {
    foreach ($m in $Tables) {
        $env:HACHIMITSU_BUDGET_TABLES = "$m"
        $env:HACHIMITSU_BUDGET_DIR = Join-Path $out "$Build-$m"
        go @goArgs ./internal/bot
        if ($LASTEXITCODE -ne 0) { throw "Measurement failed for $Build, M=$m. Preserve this attempt." }
    }
} finally {
    Pop-Location
    foreach ($key in $oldEnv.Keys) { [Environment]::SetEnvironmentVariable($key,$oldEnv[$key],'Process') }
}
