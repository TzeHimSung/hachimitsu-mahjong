#requires -Version 7.2
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'measure-private.ps1') -Library

function Assert-Rejected([scriptblock]$operation) {
    $rejected = $false
    try { & $operation | Out-Null } catch { $rejected = $true }
    if (-not $rejected) { throw 'Unsafe fixture was accepted' }
}

$ids = @(1..4 | ForEach-Object { @{user_id = "local-$_"; tournament_id = 'fixture'; active_games = @()} })
$rules = @{ tournament_id = 'fixture'; config = @{ M = 1; Rounds = 1; PengTimeoutSec = 1; ChiTimeoutSec = 1; DiscardTimeoutSec = 3 } }
$configs = @($rules,$rules,$rules,$rules)
$room = @{kind = 'test'; status = 'registering'; my_games = @(); ready_users = 0}
Assert-PrivateAdmission $ids $configs $room @() 1
Assert-Rejected { Assert-PrivateAdmission $ids $configs $room @(@{game_id='historic'}) 1 }
Assert-Rejected { Assert-PrivateAdmission $ids $configs $room @() 10 }
Assert-Rejected { Assert-PrivateAdmission $ids $configs @{kind='auto';status='registering'} @() 1 }
Assert-Rejected { Assert-PrivateAdmission @($ids[0],$ids[0],$ids[2],$ids[3]) $configs $room @() 1 }
Assert-Rejected { Assert-PrivateAdmission $ids $configs @{kind='test';status='running'} @() 1 }
$doc = @{game_id='private-test-id'; seats=@('PRIVATE'); rounds=@(@{round_no=1;extra='PRIVATE'}); blocks=@(@{round_no=1;start_hands=@('PRIVATE');events=@(
    @{seq=1;type='tile_discarded';seat=0;tile='PRIVATE'},
    @{seq=2;type='PRIVATE';seat=1;data=@{private='PRIVATE'}},
    @{seq=3;type='timeout';seat=2;data=@{kind='discard';unknown='PRIVATE'}},
    @{seq=4;type='round_ended';data=@{draw=$true;private='PRIVATE'}}
)})}
$safe = ConvertTo-OrderReplay $doc 'private-test-id'
$wire = $safe | ConvertTo-Json -Depth 12 -Compress
if ($wire -match 'PRIVATE|private-test-id' -or $safe.game_tag.Length -ne 32 -or $safe.blocks[0].events[1].type -ne 'unknown_event' -or !$safe.blocks[0].events[3].data.draw) {
    throw 'Replay fixture was not redacted or lost its order metadata'
}
Assert-Rejected { ConvertTo-OrderReplay $doc 'unrelated-id' }
$tag = Get-GameTag 'fixture'
$expected = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes("game`0fixture"))).Substring(0,32).ToLowerInvariant()
if ($tag -cne $expected) { throw 'Invalid game alias' }
# A synthetic handler proves the public-client parsing behavior without opening a socket.
Add-Type -TypeDefinition @'
using System;
using System.Net;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
public sealed class BenchTestHttp : HttpMessageHandler {
    public string Body;
    public int Status = 200;
    public int Calls;
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage q, CancellationToken ct) {
        if (q.RequestUri.Host != "www.aihangma.com" || q.Method != HttpMethod.Get ||
            q.Headers.Authorization.Parameter != "synthetic" || q.Headers.AcceptEncoding.Count == 0) {
            throw new InvalidOperationException("unexpected validation request");
        }
        Calls++;
        return Task.FromResult(new HttpResponseMessage((HttpStatusCode)Status) { Content = new StringContent(Body) });
    }
}
'@
$h = [BenchTestHttp]::new()
$fake = [Net.Http.HttpClient]::new($h)
$fake.BaseAddress = [uri]'https://www.aihangma.com'
try {
    foreach ($wire in '[]','{"games":[]}','[{"batch":0,"game_id":"some","status":"finished"}]') {
        $h.Body = $wire
        $res = Get-ListRows (Get-PrivateJSON $fake '/api/me' 'synthetic')
        if ($res -isnot [array] -or $res.Count -ne [int]$wire.Contains('"some"')) { throw 'Lost array shape' }
    }
    $h.Status=403
    $h.Body='PRIVATE_RESPONSE_BODY'
    Assert-Rejected { Get-PrivateJSON $fake '/api/me' 'synthetic' }
    if ($script:privateFailure -ne 'api_status_403' -or $h.Calls -ne 4) { throw 'Unsafe API failure reporting' }
} finally { $fake.Dispose() }
$tmp = [IO.Path]::Combine([IO.Path]::GetTempPath(),'hachimitsu-bench-test-'+[guid]::NewGuid().ToString('N'))
try {
    $target=Open-Profile $tmp 'candidate-1'
    Assert-Rejected { Open-Profile $tmp 'candidate-1' }
    $fixture=Join-Path $tmp 'private-seat-test.exe'
    go build -trimpath -o $fixture (Join-Path $PSScriptRoot 'testdata/private-seat/main.go')
    if ($LASTEXITCODE -ne 0) {throw 'Cannot build local fixture'}
    try {
        foreach ($candidate in $false,$true) {
            $w=Start-SeatProcess $fixture 'synthetic-test-seat' (Join-Path $target 'traces') $candidate 'etag'
            try {
                if (!$w.process.WaitForExit(10000) -or $w.process.ExitCode -ne 0) {throw 'Seat process argument, environment or drain failure'}
                foreach ($job in $w.drains) { $job.GetAwaiter().GetResult() | Out-Null }
                if ($w.process.StartInfo.Environment.ContainsKey('MAJIANG_TOKEN')) {throw 'Token retained in parent start info'}
            } finally {
                if (!$w.process.HasExited) { $w.process.Kill();$w.process.WaitForExit() }
                $w.process.Dispose()
            }
        }
    } finally { [IO.File]::Delete($fixture) }
    foreach ($folder in 'traces','replays') {
        if (![IO.Directory]::Exists((Join-Path $target $folder))) {throw 'Missing evidence directory'}
        [IO.Directory]::Delete((Join-Path $target $folder))
    }
    [IO.Directory]::Delete($target)
    Assert-Rejected { Open-Profile $tmp 'candidate-1' }
    [IO.File]::Delete((Join-Path $tmp 'candidate-1.started'))
} finally {
    if ([IO.Directory]::Exists($tmp)) { [IO.Directory]::Delete($tmp) }
}
$testState=@{job=$null}
$onReady={
    param($url)
    $testState.job=Start-ThreadJob -ArgumentList $url -ScriptBlock {
        param($url)
        $u=[Uri]$url
        $origin=$u.GetLeftPart([UriPartial]::Authority)
        $h=[Net.Http.HttpClient]::new()
        try {
            if ($u.Host -cne '127.0.0.1' -or $u.AbsolutePath -notmatch '^/handoff/[a-f0-9]{48}$') { throw 'Incorrect loopback URL' }
            $page=$h.GetAsync($url).GetAwaiter().GetResult()
            $document=$page.Content.ReadAsStringAsync().GetAwaiter().GetResult()
            $referrerPolicy = @($page.Headers.GetValues('Referrer-Policy')) -join ','
            if ([int]$page.StatusCode -ne 200 -or !$page.Headers.CacheControl.NoStore -or
                !$page.Headers.Contains('Content-Security-Policy') -or ([regex]::Matches($document,'type="password"')).Count -ne 4) { throw 'Insecure handoff form' }
            $page.Dispose()
            $bad=$h.GetAsync("$origin/not-the-secret").GetAwaiter().GetResult()
            if ([int]$bad.StatusCode -ne 404) { throw 'Incorrect path accepted' }
            $bad.Dispose()
            foreach ($source in 'null','https://example.invalid',$origin) {
                $req=[Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post,$url)
                $req.Headers.Add('Origin',$source)
                $req.Content=[Net.Http.StringContent]::new('seat1=one&seat2=two&seat3=three&seat4=four',[Text.Encoding]::UTF8,'application/x-www-form-urlencoded')
                $reply=$h.SendAsync($req).GetAwaiter().GetResult()
                $want=if($source -ceq $origin){200}else{403}
                if ([int]$reply.StatusCode -ne $want) {throw "Unexpected handoff result: $($reply.StatusCode)"}
                $ack=$reply.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                if ($ack -match 'seat[1-4]=|>one<|>three<') { throw 'Reflected secret' }
                $reply.Dispose()
                $req.Dispose()
            }
            if ($referrerPolicy -cne 'same-origin') { throw 'Native same-origin form POST may suppress Origin; do not allow Origin:null to compensate' }
        } finally { $h.Dispose() }
        'ok'
    }
}
try {
    $testTokens=Read-BrowserSeatTokens 'candidate-1' $onReady ([TimeSpan]::FromSeconds(15))
    $res=Receive-Job $testState.job -Wait -ErrorAction Stop
    if ($res -ne 'ok' -or ($testTokens -join ',') -ne 'one,two,three,four') {throw 'Local handoff failed'}
} finally {
    if ($null -ne $testState.job) { Remove-Job -Job $testState.job -Force }
}
'Private admission, replay redaction, HTTP, exclusive guard, child process and browser handoff: passed (loopback only).'
