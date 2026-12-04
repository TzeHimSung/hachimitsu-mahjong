#requires -Version 7.2
<#
Run with pwsh (for -Form, use pwsh -STA). The four seat tokens are never arguments.
Only authenticated player GETs are used here. Ready and gameplay belong to the
four private-only bot processes. A permanent per-profile marker prevents reruns.
#>
[CmdletBinding(DefaultParameterSetName='Live')]
param(
    [Parameter(Mandatory,ParameterSetName='Live')][ValidateSet('candidate-1','baseline-10','candidate-10')][string]$Profile,
    [Parameter(Mandatory,ParameterSetName='Live')][string]$StudyDir,
    [Parameter(Mandatory,ParameterSetName='Live')][string]$BaselineExe,
    [Parameter(Mandatory,ParameterSetName='Live')][string]$CandidateExe,
    [Parameter(ParameterSetName='Live')][ValidateSet('off','etag')][string]$Cache='off',
    [Parameter(ParameterSetName='Live')][switch]$Form,
    [Parameter(ParameterSetName='Live')][switch]$BrowserForm,
    [Parameter(Mandatory,ParameterSetName='Library')][switch]$Library
)

function Stop-Private([string]$reason) {
    $script:privateFailure = $reason
    throw [InvalidOperationException]::new('Private study stopped')
}

function Get-GameTag([string]$id) {
    $bytes = [Text.Encoding]::UTF8.GetBytes(('game' + [char]0 + $id))
    return [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes),0,16).ToLowerInvariant()
}

function Get-ListRows($reply) {
    if ($reply -is [Collections.IDictionary]) {
        if (!$reply.Contains('games')) { Stop-Private 'listing_shape' }
        $reply = $reply.games
    }
    if ($reply -isnot [array]) { Stop-Private 'listing_shape' }
    return ,$reply
}

function Assert-PrivateAdmission($identities, $rules, $room, $games, [int]$m) {
    if ($identities.Count -ne 4 -or $rules.Count -ne 4) { Stop-Private 'four_seats_required' }
    $users = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $id = $identities[0].tournament_id
    foreach ($me in $identities) {
        if ([string]::IsNullOrWhiteSpace($me.user_id) -or !$users.Add($me.user_id) -or [string]::IsNullOrWhiteSpace($id) -or
            $me.tournament_id -cne $id -or $me.active_games.Count -gt 0) { Stop-Private 'distinct_scoped_idle_seats_required' }
    }
    foreach ($r in $rules) {
        if (($r.tournament_id -and $r.tournament_id -cne $id) -or $r.config.M -ne $m -or $r.config.Rounds -ne 1 -or
            $r.config.PengTimeoutSec -ne 1 -or $r.config.ChiTimeoutSec -ne 1 -or $r.config.DiscardTimeoutSec -ne 3) {
            Stop-Private 'room_rules_mismatch'
        }
    }
    # Some live room details omit Kind. Like the bot, require both a scoped
    # identity and the test/auto-only listing; auto rooms do not issue seat tokens.
    foreach ($kind in @($room.kind,$room.config.Kind)) {
        if ($kind -and $kind -cne 'test') { Stop-Private 'not_a_test_room' }
    }
    if ($room.status -cne 'registering' -or $room.my_games.Count -gt 0 -or
        ($room.ready_users -and $room.ready_users -ne 0) -or $games.Count -ne 0) { Stop-Private 'room_not_fresh' }
}

function ConvertTo-OrderReplay($doc,[string]$expected) {
    if ([string]::IsNullOrEmpty($expected) -or $doc.game_id -cne $expected) { Stop-Private 'replay_identity_mismatch' }
    if ($doc.blocks -isnot [array] -or !$doc.blocks.Count) { Stop-Private 'replay_blocks_missing' }
    $allowed = @('game_started','round_started','tile_drawn','tile_discarded','pass','timeout','chi','peng','gang','hu','round_ended','game_ended')
    $rounds = @(foreach ($r in $doc.rounds) {
        if ($null -ne $r.round_no) { [ordered]@{round_no=[int]$r.round_no} }
    })
    $blocks = @(foreach ($b in $doc.blocks) {
        if ($b.events -isnot [array]) { Stop-Private 'replay_events_missing' }
        $events = @(foreach ($e in $b.events) {
            if ($null -eq $e.seq) { Stop-Private 'replay_event_missing_seq' }
            $type = if ($allowed -ccontains $e.type) { $e.type } else { 'unknown_event' }
            $clean = [ordered]@{seq=[long]$e.seq;type=$type}
            if ($null -ne $e.seat) {
                $s = [int]$e.seat
                if ($s -lt -1 -or $s -gt 3) { Stop-Private 'invalid_replay_seat' }
                $clean.seat = $s
            }
            if ($type -ceq 'timeout') {
                $kind = if (@('response','discard') -ccontains $e.data.kind) { $e.data.kind } else { 'unknown' }
                $clean.data = @{kind=$kind}
            }
            if ($type -ceq 'round_ended' -and $e.data.draw -is [bool]) { $clean.data = @{draw=$e.data.draw} }
            $clean
        })
        $block = [ordered]@{events=$events}
        if ($null -ne $b.round_no) { $block.round_no = [int]$b.round_no }
        $block
    })
    return [ordered]@{game_tag=(Get-GameTag $expected);blocks=$blocks;rounds=$rounds}
}

function Send-HandoffPage($response,[int]$code,[string]$html) {
    $response.StatusCode = $code
    $response.KeepAlive = $false
    $response.ContentType = 'text/html; charset=utf-8'
    $response.Headers['Cache-Control'] = 'no-store, max-age=0'
    $response.Headers['Pragma'] = 'no-cache'
    # Native form POSTs need the same-origin Origin header. Suppress referral
    # to every other origin without forcing Chromium to serialize Origin:null.
    $response.Headers['Referrer-Policy'] = 'same-origin'
    $response.Headers['X-Frame-Options'] = 'DENY'
    $response.Headers['X-Content-Type-Options'] = 'nosniff'
    $response.Headers['Content-Security-Policy'] = "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    $bytes = [Text.Encoding]::UTF8.GetBytes($html)
    $response.ContentLength64 = $bytes.Length
    try { $response.OutputStream.Write($bytes,0,$bytes.Length) } finally { $response.Close() }
}

function ConvertFrom-HandoffBody([byte[]]$body) {
    foreach ($b in $body) { if ($b -lt 0x21 -or $b -gt 0x7e) { return $null } }
    $fields = [Web.HttpUtility]::ParseQueryString([Text.Encoding]::ASCII.GetString($body))
    if ($fields.Count -ne 4) { return $null }
    $distinct = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $result = foreach ($s in 1..4) {
        $values = $fields.GetValues("seat$s")
        if ($null -eq $values -or $values.Count -ne 1) { return $null }
        $value = $values[0]
        if (!$value -or $value.Length -gt 2048 -or $value -match '[\x00-\x20\x7f]' -or !$distinct.Add($value)) { return $null }
        $value
    }
    return ,$result
}

function Read-BrowserSeatTokens([string]$name, [scriptblock]$onReady, [TimeSpan]$timeout=[TimeSpan]::FromMinutes(10)) {
    $secret = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(24)).ToLowerInvariant()
    $path = "/handoff/$secret"
    $http = [Net.HttpListener]::new()
    try {
        # Register a numeric loopback prefix before announcing its URL. If a port
        # is claimed between selection and registration, fail without prompting.
        $pick = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
        try { $pick.Start(); $port = $pick.LocalEndpoint.Port } finally { $pick.Stop() }
        $authority = "127.0.0.1:$port"
        $origin = "http://$authority"
        $http.Prefixes.Add("$origin/")
        $http.Start()
        $title = [Net.WebUtility]::HtmlEncode("Hachimitsu private bench: $name")
        $inputs = (1..4 | ForEach-Object { '<label for="s{0}">Seat {0} token</label><input id="s{0}" type="password" name="seat{0}" maxlength="2048" required autocomplete="off" spellcheck="false">' -f $_ }) -join ''
        $page = '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{0}</title><style>body{{font:16px system-ui,sans-serif;max-width:32rem;margin:3rem auto;padding:0 1rem;color:#182620;background:#f8faf9}}h1{{font-size:1.35rem}}label,input{{display:block}}label{{margin:1rem 0 .35rem}}input{{box-sizing:border-box;width:100%;font:inherit;padding:.55rem}}button{{font:inherit;margin:1.2rem 0;padding:.5rem .85rem}}</style><h1>{0}</h1><form method="post" action="{1}" autocomplete="off">{2}<button type="submit">Validate and run</button></form>' -f $title,$path,$inputs
        if ($onReady) { & $onReady "$origin$path" | Out-Null } else { [Console]::WriteLine("One-time private handoff: $origin$path") }
        $elapsed = [Diagnostics.Stopwatch]::StartNew()
        while ($elapsed.Elapsed -lt $timeout) {
            $left = $timeout-$elapsed.Elapsed
            try { $ctx = $http.GetContextAsync().WaitAsync($left).GetAwaiter().GetResult() } catch { Stop-Private 'browser_handoff_timeout' }
            $req = $ctx.Request
            if (![Net.IPAddress]::IsLoopback($req.RemoteEndPoint.Address) -or $req.Headers['Host'] -cne $authority -or $req.RawUrl -cne $path) {
                Send-HandoffPage $ctx.Response 404 'Not found.'
                continue
            }
            if ($req.HttpMethod -ceq 'GET') {
                Send-HandoffPage $ctx.Response 200 $page
                continue
            }
            if ($req.HttpMethod -cne 'POST' -or $req.Headers['Origin'] -cne $origin -or
                ($req.Headers['Sec-Fetch-Site'] -and $req.Headers['Sec-Fetch-Site'] -cne 'same-origin')) {
                Send-HandoffPage $ctx.Response 403 'Request rejected.'
                continue
            }
            if ($req.ContentType -notmatch '^application/x-www-form-urlencoded(?:;\s*charset=utf-8)?$' -or
                $req.Headers['Transfer-Encoding'] -or $req.ContentLength64 -le 0 -or $req.ContentLength64 -gt 16384) {
                Send-HandoffPage $ctx.Response 400 'Invalid form.'
                continue
            }
            $body = [byte[]]::new([int]$req.ContentLength64)
            try {
                $n = 0
                $bodyClock = [Diagnostics.Stopwatch]::StartNew()
                while ($n -lt $body.Length) {
                    $remaining = [TimeSpan]::FromSeconds(5)-$bodyClock.Elapsed
                    if ($remaining.Ticks -le 0) { break }
                    try { $k = $req.InputStream.ReadAsync($body,$n,$body.Length-$n).WaitAsync($remaining).GetAwaiter().GetResult() } catch { break }
                    if (!$k) { break }
                    $n += $k
                }
                $tokens = $null
                if ($n -eq $body.Length) { $tokens = ConvertFrom-HandoffBody $body }
            } finally { [Array]::Clear($body,0,$body.Length) }
            if ($null -eq $tokens -or $tokens.Count -ne 4) {
                Send-HandoffPage $ctx.Response 400 'Invalid form. Return to the handoff page and enter four distinct tokens.'
                continue
            }
            Send-HandoffPage $ctx.Response 200 '<!doctype html><title>Private handoff complete</title><p>Private handoff complete. This one-time endpoint is closed.</p>'
            return ,$tokens
        }
        Stop-Private 'browser_handoff_timeout'
    } finally { $http.Close() }
}

function Read-SeatTokens([string]$name,[bool]$formMode) {
    if (!$formMode) {
        $tokens = @(foreach ($i in 1..4) {
            $s = Read-Host "Private seat $i token" -AsSecureString
            try { [Net.NetworkCredential]::new('',$s).Password.Trim() } finally { $s.Dispose() }
        })
        return ,$tokens
    }
    if (!$IsWindows -or [Threading.Thread]::CurrentThread.ApartmentState -ne 'STA') { Stop-Private 'form_requires_windows_pwsh_sta' }
    Add-Type -AssemblyName System.Windows.Forms
    $form = [Windows.Forms.Form]::new()
    try {
        $form.Text = "Hachimitsu private bench: $name"
        $form.StartPosition = 'CenterScreen'
        $form.FormBorderStyle = 'FixedDialog'
        $form.MaximizeBox = $false
        $form.ClientSize = [Drawing.Size]::new(486,226)
        $boxes = @(foreach ($i in 1..4) {
            $label = [Windows.Forms.Label]::new()
            $label.Text = "Seat $i token"
            $label.AutoSize = $true
            $label.Location = [Drawing.Point]::new(12, (19+38*($i-1)))
            $form.Controls.Add($label)
            $box = [Windows.Forms.TextBox]::new()
            $box.AccessibleName = "Seat $i token"
            $box.UseSystemPasswordChar = $true
            $box.Width = 350
            $box.TabIndex = $i-1
            $box.Location = [Drawing.Point]::new(122,(15+38*($i-1)))
            $form.Controls.Add($box)
            $box
        })
        $go = [Windows.Forms.Button]::new()
        $go.Text = 'Validate and run'
        $go.AccessibleName = 'Validate and run'
        $go.Size = [Drawing.Size]::new(133,32)
        $go.Location = [Drawing.Point]::new(237,174)
        $go.DialogResult = 'OK'
        $form.Controls.Add($go)
        $form.AcceptButton = $go
        $cancel = [Windows.Forms.Button]::new()
        $cancel.Text = 'Cancel'
        $cancel.Size = [Drawing.Size]::new(90,32)
        $cancel.Location = [Drawing.Point]::new(381,174)
        $cancel.DialogResult = 'Cancel'
        $form.Controls.Add($cancel)
        $form.CancelButton = $cancel
        $form.Add_Shown({ $boxes[0].Select() })
        if ($form.ShowDialog() -ne 'OK') { Stop-Private 'input_canceled' }
        $tokens = @($boxes | ForEach-Object { $_.Text.Trim() })
        foreach ($box in $boxes) { $box.Clear() }
        return ,$tokens
    } finally { $form.Dispose() }
}

function New-PrivateHttp {
    $handler = [Net.Http.SocketsHttpHandler]::new()
    $handler.UseCookies = $false
    $handler.AllowAutoRedirect = $false
    $handler.AutomaticDecompression = [Net.DecompressionMethods]::GZip
    $client = [Net.Http.HttpClient]::new($handler)
    $client.BaseAddress = [Uri]'https://www.aihangma.com'
    $client.Timeout = [TimeSpan]::FromSeconds(20)
    $client.MaxResponseContentBufferSize = 16MB
    return $client
}

function Get-PrivateJSON($client,[string]$path,[string]$token) {
    if (!$path.StartsWith('/api/',[StringComparison]::Ordinal)) { Stop-Private 'invalid_api_path' }
    for ($i=0;$i -lt 3;$i++) {
        # All test-room data endpoints, including retries, share this pace.
        if ($path.StartsWith('/api/test-rooms/',[StringComparison]::Ordinal)) { Start-Sleep -Milliseconds 300 }
        $req = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Get,$path)
        $res = $null
        try {
            $req.Version = [version]'2.0'
            $req.VersionPolicy = [Net.Http.HttpVersionPolicy]::RequestVersionOrLower
            $req.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer',$token)
            $req.Headers.AcceptEncoding.ParseAdd('gzip')
            $req.Headers.UserAgent.ParseAdd('hachimitsu-private-bench/1')
            try { $res = $client.SendAsync($req).GetAwaiter().GetResult() }
            catch {
                if ($i -eq 2) { Stop-Private 'api_transport_failure' }
                Start-Sleep -Seconds ($i+1)
                continue
            }
            $status = [int]$res.StatusCode
            if ($status -eq 200) {
                $body = $res.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                try { $value = ConvertFrom-Json -InputObject $body -AsHashtable -NoEnumerate -Depth 96 -ErrorAction Stop }
                catch { Stop-Private 'invalid_api_json' }
                return ,$value
            }
            if (@(429,502,503,504) -notcontains $status -or $i -eq 2) { Stop-Private "api_status_$status" }
            $delay = [double]($i+1)
            $retry = $res.Headers.RetryAfter
            if ($retry -and $null -ne $retry.Delta) { $delay=[Math]::Max($delay,$retry.Delta.TotalSeconds) }
            if ($retry -and $null -ne $retry.Date) { $delay=[Math]::Max($delay,($retry.Date-[DateTimeOffset]::UtcNow).TotalSeconds) }
            if ($delay -gt 30) { Stop-Private 'api_backpressure' }
        } finally {
            if ($null -ne $res) { $res.Dispose() }
            $req.Dispose()
        }
        Start-Sleep -Milliseconds ([int][Math]::Ceiling(1000*$delay))
    }
}

function Write-StudyJSON([string]$path,$record) {
    $json=ConvertTo-Json -InputObject $record -Depth 24 -Compress
    [IO.File]::WriteAllText($path,$json,[Text.UTF8Encoding]::new($false))
}

function Open-Profile([string]$study,[string]$profileName) {
    [void][IO.Directory]::CreateDirectory($study)
    $target = Join-Path $study $profileName
    if (Test-Path -LiteralPath $target) { Stop-Private 'profile_already_exists' }
    # CreateNew is the exclusivity boundary, including simultaneous launches.
    $guard = [IO.File]::Open((Join-Path $study "$profileName.started"), [IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    $guard.Dispose()
    if (Test-Path -LiteralPath $target) { Stop-Private 'profile_already_exists' }
    [void][IO.Directory]::CreateDirectory($target)
    [void][IO.Directory]::CreateDirectory((Join-Path $target 'traces'))
    [void][IO.Directory]::CreateDirectory((Join-Path $target 'replays'))
    return $target
}

function Start-SeatProcess([string]$exe,[string]$token,[string]$traces,[bool]$candidate,[string]$cacheMode) {
    $info=[Diagnostics.ProcessStartInfo]::new($exe)
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.WindowStyle='Hidden'
    $info.RedirectStandardOutput=$true
    $info.RedirectStandardError=$true
    foreach ($arg in @('test-room','--poll-mode','adaptive','--route','env','--trace-dir',$traces)) { $info.ArgumentList.Add($arg) }
    if ($candidate) {
        $info.ArgumentList.Add('--state-cache')
        $info.ArgumentList.Add($cacheMode)
    }
    $info.Environment['MAJIANG_TOKEN']=$token
    $p=[Diagnostics.Process]::new()
    $p.StartInfo=$info
    try {
        if (!$p.Start()) { Stop-Private 'client_launch_failed' }
        # Discard streams, do not accumulate plaintext operational logs in a file.
        $out=$p.StandardOutput.BaseStream.CopyToAsync([IO.Stream]::Null)
        $err=$p.StandardError.BaseStream.CopyToAsync([IO.Stream]::Null)
        return @{process=$p;drains=@($out,$err)}
    } catch {
        try { if (!$p.HasExited) { $p.Kill(); $p.WaitForExit() } } catch {}
        $p.Dispose()
        throw
    } finally { [void]$info.Environment.Remove('MAJIANG_TOKEN') }
}

if ($Library) { return }
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$script:privateFailure='unexpected_failure'
$stage='setup'
$outputDir=$null
$tokens=$null
$http=$null
$workers=[Collections.Generic.List[object]]::new()
$code=1
$report=[ordered]@{profile=$Profile;started=[DateTimeOffset]::UtcNow.ToString('o');state='preflight';cache=$Cache;exits=@();replays=0}
try {
    $candidate=$Profile -ne 'baseline-10'
    if (!$candidate -and $Cache -ne 'off') { Stop-Private 'baseline_requires_cache_off' }
    $m=if ($Profile -eq 'candidate-1') {1} else {10}
    $study=[IO.Path]::GetFullPath($StudyDir)
    if ((Test-Path -LiteralPath (Join-Path $study $Profile)) -or (Test-Path -LiteralPath (Join-Path $study "$Profile.started"))) { Stop-Private 'profile_already_exists' }
    $exePath=if ($candidate) {$CandidateExe} else {$BaselineExe}
    $exe=(Get-Item -LiteralPath $exePath -ErrorAction Stop).FullName
    $report.binary_sha256=(Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    $stage='seat_input'
    if ($BrowserForm -and $Form) { Stop-Private 'choose_one_input_method' }
    if ($BrowserForm) { $tokens=Read-BrowserSeatTokens $Profile } else { $tokens=Read-SeatTokens $Profile $Form.IsPresent }
    $unique=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($t in $tokens) {
        if ([string]::IsNullOrWhiteSpace($t) -or !$unique.Add($t)) { Stop-Private 'four_distinct_tokens_required' }
    }
    if ($unique.Count -ne 4) { Stop-Private 'four_distinct_tokens_required' }
    $unique.Clear()
    $stage='read_only_preflight'
    $http=New-PrivateHttp
    $ids=@(foreach ($t in $tokens) { Get-PrivateJSON $http '/api/me' $t })
    $roomId=[string]$ids[0].tournament_id
    if ([string]::IsNullOrWhiteSpace($roomId)) { Stop-Private 'scoped_tokens_required' }
    $escaped=[Uri]::EscapeDataString($roomId)
    $rules=@(foreach ($t in $tokens) { Get-PrivateJSON $http '/api/tournaments/me/rules' $t })
    $room=Get-PrivateJSON $http "/api/tournaments/$escaped" $tokens[0]
    $listPath="/api/test-rooms/$escaped/games"
    $games=Get-ListRows (Get-PrivateJSON $http $listPath $tokens[0])
    Assert-PrivateAdmission $ids $rules $room $games $m

    $stage='client_launch'
    $outputDir=Open-Profile $study $Profile
    $status=Join-Path $outputDir 'run-status.json'
    $traces=Join-Path $outputDir 'traces'
    Write-StudyJSON (Join-Path $outputDir 'budget-config.json') ([ordered]@{tables=$m;fresh_private=$true;peng_timeout_sec=1;chi_timeout_sec=1;discard_timeout_sec=3})
    $report.state='playing'
    Write-StudyJSON $status $report
    foreach ($t in $tokens) { $workers.Add((Start-SeatProcess $exe $t $traces $candidate $Cache)) }
    $stage='private_play'
    $watch=[Diagnostics.Stopwatch]::StartNew()
    while (@($workers | Where-Object { !$_.process.HasExited }).Count) {
        if ($watch.Elapsed.TotalMinutes -gt 15) { Stop-Private 'private_play_timeout' }
        Start-Sleep -Milliseconds 250
    }
    $report.exits=@(foreach ($w in $workers) {
        foreach ($drain in $w.drains) { $drain.GetAwaiter().GetResult() | Out-Null }
        $w.process.ExitCode
    })
    $stage='replay_collection'
    $report.state='collecting'
    Write-StudyJSON $status $report
    $watch.Restart()
    do {
        $rows=Get-ListRows (Get-PrivateJSON $http $listPath $tokens[0])
        $complete=$rows.Count -eq $m -and @($rows | Where-Object { $_.status -cne 'finished' }).Count -eq 0
        if ($complete) { break }
        if ($rows.Count -gt $m -or $watch.Elapsed.TotalSeconds -gt 30) { Stop-Private 'missing_or_unexpected_finished_games' }
        Start-Sleep -Seconds 1
    } while ($true)
    $gameIds=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $batches=[Collections.Generic.HashSet[int]]::new()
    foreach ($row in $rows) {
        $batch=0
        if ([string]::IsNullOrWhiteSpace($row.game_id) -or !$gameIds.Add($row.game_id) -or
            ![int]::TryParse([string]$row.batch,[ref]$batch) -or $batch -lt 0 -or !$batches.Add($batch)) { Stop-Private 'nonunique_game_or_batch' }
        $raw=Get-PrivateJSON $http "$listPath/$batch/events" $tokens[0]
        $order=ConvertTo-OrderReplay $raw $row.game_id
        $name='game-'+$order.game_tag+'.json'
        Write-StudyJSON (Join-Path (Join-Path $outputDir 'replays') $name) $order
        $report.replays++
    }
    if (@($report.exits | Where-Object { $_ -ne 0 }).Count) { Stop-Private 'nonzero_bot_exit' }
    $report.state='complete'
    $code=0
} catch {
    $report.state='failed'
    $report.stage=$stage
    $report.reason=$script:privateFailure
    [Console]::Error.WriteLine("Private bench stopped ($stage, $script:privateFailure); no automatic rerun.")
} finally {
    foreach ($w in $workers) {
        try {
            if (!$w.process.HasExited) { $w.process.Kill(); $w.process.WaitForExit() }
            foreach ($drain in $w.drains) { $drain.GetAwaiter().GetResult() | Out-Null }
        } catch {} finally { $w.process.Dispose() }
    }
    if ($http) { $http.Dispose() }
    if ($tokens) { [Array]::Clear($tokens,0,$tokens.Length) }
    if ($outputDir) {
        $report.completed=[DateTimeOffset]::UtcNow.ToString('o')
        Write-StudyJSON (Join-Path $outputDir 'run-status.json') $report
    }
}
if ($code -eq 0) { [Console]::WriteLine("Private bench complete: $Profile ($($report.replays) redacted replays).") }
exit $code
