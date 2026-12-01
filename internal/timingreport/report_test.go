package timingreport

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

var epoch = time.Date(2026, 4, 5, 6, 0, 0, 0, time.UTC)
var table = timing.GameTag("private-raw-game")

func instant(ms int) time.Time { return epoch.Add(time.Duration(ms) * time.Millisecond) }

func measure(kind, op, phase string, seat, seq, cycle, ms int) timing.Event {
	return timing.Event{Kind: kind, Op: op, Outcome: "eligible", Seat: seat, Phase: phase,
		Game: table, Round: 1, Seq: int64(seq), Cycle: uint64(cycle), At: instant(ms)}
}

func sent(op, phase string, seat, seq, cycle, observed, submit, ack int) timing.Event {
	e := measure("action", op, phase, seat, seq, cycle, ack)
	e.Outcome, e.ObservedAt, e.SubmittedAt = "ok", instant(observed), instant(submit)
	e.US = map[string]int64{"action": int64(ack-submit) * 1000, "wake_to_ack": int64(ack-observed) * 1000}
	return e
}

type traceOptions struct {
	noEnd, jump bool
	dropped     uint64
}

func traceFile(t *testing.T, dir, name, run, host string, opt traceOptions, events ...timing.Event) {
	t.Helper()
	f, err := os.Create(filepath.Join(dir, name+".jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	enc := json.NewEncoder(f)
	stamp := func(e timing.Event) {
		e.Run, e.Host, e.Version = run, host, 1
		e.MonoUS = e.At.Sub(epoch).Microseconds()
		if opt.jump && e.Kind != "start" {
			e.MonoUS += 6000
		}
		if err := enc.Encode(e); err != nil {
			t.Fatal(err)
		}
	}
	stamp(timing.Event{Kind: "start", Seat: -1, At: epoch})
	for _, e := range events {
		stamp(e)
	}
	if !opt.noEnd {
		stamp(timing.Event{Kind: "end", Seat: -1, At: instant(2000), Dropped: opt.dropped})
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func replayFile(t *testing.T, dir, content string) string {
	t.Helper()
	path := filepath.Join(dir, "official.json")
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

const replay = `{"game_id":"private-raw-game","blocks":[{"round_no":1,"events":[
{"seq":10,"type":"tile_drawn","seat":0},
{"seq":11,"type":"tile_discarded","seat":0,"tile":"same"},
{"seq":12,"type":"pass","seat":1},
{"seq":13,"type":"timeout","data":{"kind":"response"}},
{"seq":14,"type":"pass","seat":1},
{"seq":15,"type":"tile_drawn","seat":1},
{"seq":16,"type":"tile_discarded","seat":1,"tile":"same"},
{"seq":17,"type":"pass","seat":0},
{"seq":18,"type":"tile_drawn","seat":2},
{"seq":19,"type":"tile_discarded","seat":2,"tile":"same"},
{"seq":20,"type":"timeout","seat":2,"data":{"kind":"discard"}},
{"seq":21,"type":"pass","seat":3},
{"seq":22,"type":"round_ended","data":{"draw":true}}]}],"rounds":[{"round_no":1}]}`

func actors() (a, b []timing.Event) {
	a = []timing.Event{
		sent("discard", "draw", 0, 10, 1, 2, 10, 100), // The discard ACK comes AFTER both observations.
		measure("observe", "pass", "response_chi", 0, 16, 8, 120),
		sent("pass", "response_chi", 0, 16, 8, 120, 123, 130),
	}
	b = []timing.Event{
		measure("observe", "pass", "response_peng", 1, 11, 1, 15),
		measure("observe", "pass", "response_peng", 1, 11, 2, 18),
		sent("pass", "response_peng", 1, 11, 2, 18, 20, 28),
		measure("observe", "pass", "response_chi", 1, 13, 3, 60),
		sent("pass", "response_chi", 1, 13, 3, 60, 61, 70),
		sent("discard", "draw", 1, 15, 4, 105, 110, 135),
	}
	return
}

func output(t *testing.T, dir, replay string) string {
	t.Helper()
	var out bytes.Buffer
	if err := Write(&out, dir, replay); err != nil {
		t.Fatal(err)
	}
	return out.String()
}

func contains(t *testing.T, s string, wants ...string) {
	t.Helper()
	for _, want := range wants {
		if !strings.Contains(s, want) {
			t.Errorf("missing %q in:\n%s", want, s)
		}
	}
}

func TestCrossSeatUsesSequencePhaseAndFirstEligibleObservation(t *testing.T) {
	dir := t.TempDir()
	a, b := actors()
	traceFile(t, dir, "trace-a", "run-private-one", "one-host", traceOptions{}, a...)
	traceFile(t, dir, "trace-b", "run-private-two", "one-host", traceOptions{}, b...)
	for _, doc := range []string{replay, strings.Replace(replay, `"game_id":"private-raw-game"`, `"game_tag":"`+table+`"`, 1)} {
		s := output(t, dir, replayFile(t, dir, doc))
		if !strings.Contains(s, "not a server-confirmed acceptance phase") || strings.Contains(s, "have a verified phase") {
			t.Error("a generic pass provides no server-confirmed phase")
		}
		contains(t, s, "Matched explicit passes: 3/4", "Server auto-discards: 1", "drawn rounds: 1", "claims: 0",
			"| 1 | 11 | 12 | 0 | 1 | response_peng | 5.000 | 5.000 | 8.000 | 18.000 |",
			"| 1 | 11 | 14 | 0 | 1 | response_chi | 50.000 | 1.000 | 9.000 | 60.000 |",
			"| 1 | 16 | 17 | 1 | 0 | response_chi | 10.000 | 3.000 | 7.000 | 20.000 |")
		for _, stage := range []string{"discard_submit_to_observe", "observe_to_pass_submit", "pass_submit_to_ack", "discard_submit_to_pass_ack"} {
			contains(t, s, "| response_peng | "+stage+" | 1 |", "| response_chi | "+stage+" | 2 |")
		}
		for _, private := range []string{"one-host", "run-private", "private-raw-game", table, "\"tile\""} {
			if strings.Contains(s, private) {
				t.Errorf("report exposed private source value %q", private)
			}
		}
	}
}

func TestNoDiscardRetryGuessOrForeignPhaseBound(t *testing.T) {
	t.Run("duplicate discard across cycles", func(t *testing.T) {
		dir := t.TempDir()
		a, b := actors()
		dup := a[0]
		dup.Cycle = 2
		a = append(a, dup)
		traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
		traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
		contains(t, output(t, dir, replayFile(t, dir, replay)), "Matched explicit passes: 1/4", "ambiguous")
	})
	t.Run("foreign observation cannot bound local peng pass", func(t *testing.T) {
		dir := t.TempDir()
		a, b := actors()
		traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
		traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b[:3]...)
		traceFile(t, dir, "trace-foreign", "other", "different-host", traceOptions{}, b[3])
		contains(t, output(t, dir, replayFile(t, dir, replay)), "Matched explicit passes: 0/4", "ambiguous")
	})
}

func TestReplayedPassWithMissingSeatAndOutOfOrderSequence(t *testing.T) {
	dir := t.TempDir()
	a, b := actors()
	traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
	withoutSeat := strings.Replace(replay, `"seq":17,"type":"pass","seat":0`, `"seq":17,"type":"pass"`, 1)
	contains(t, output(t, dir, replayFile(t, dir, withoutSeat)), "Matched explicit passes: 2/4", "replay gap or invalid sequence")
	duplicated := strings.Replace(replay, `"seq":13,"type":"timeout"`, `"seq":12,"type":"timeout"`, 1)
	contains(t, output(t, dir, replayFile(t, dir, duplicated)), "Matched explicit passes: 0/4", "invalid round sequences: 1")
}

func TestInitialDealerDiscardFromSnapshotZero(t *testing.T) {
	for _, tc := range []struct {
		name         string
		round, seq   int
		prefix, want string
	}{
		{"direct opening discard", 1, 1, "", "1/1"},
		{"replay starts after one", 1, 2, "", "0/1"},
		{"not the opening round", 2, 1, "", "0/1"},
		{"earlier block already started stream", 1, 1, `{"round_no":2,"events":[{"seq":80,"type":"round_started"}]},`, "0/1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			discard := sent("discard", "draw", 0, 0, 1, 5, 10, 22)
			observed := measure("observe", "pass", "response_peng", 2, tc.seq, 1, 20)
			pass := sent("pass", "response_peng", 2, tc.seq, 1, 20, 25, 32)
			discard.Round, observed.Round, pass.Round = tc.round, tc.round, tc.round
			traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, discard)
			traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, observed, pass)
			doc := fmt.Sprintf(`{"game_tag":"%s","blocks":[%s{"round_no":%d,"events":[{"seq":%d,"type":"tile_discarded","seat":0},{"seq":%d,"type":"pass","seat":2}]}]}`, table, tc.prefix, tc.round, tc.seq, tc.seq+1)
			s := output(t, dir, replayFile(t, dir, doc))
			contains(t, s, "Matched explicit passes: "+tc.want)
			if tc.want == "1/1" {
				contains(t, s, "| 1 | 1 | 2 | 0 | 2 | response_peng | 10.000 | 5.000 | 7.000 | 22.000 |")
			}
		})
	}
}

func TestMissingAndUnsafeLinksAreCountedNotFabricated(t *testing.T) {
	for _, tc := range []struct {
		name, host, reason string
		opts               traceOptions
		change             func([]timing.Event) []timing.Event
		replay             func(string) string
		matches            int
	}{
		{name: "different host", host: "two-hosts", reason: "different or unknown host"},
		{name: "unknown host", reason: "different or unknown host"},
		{name: "clock jump", host: "one", opts: traceOptions{jump: true}, reason: "unstable wall clock"},
		{name: "lost detail", host: "one", opts: traceOptions{dropped: 1}, reason: "incomplete trace"},
		{name: "no footer", host: "one", opts: traceOptions{noEnd: true}, reason: "incomplete trace"},
		{name: "game mismatch", host: "one", replay: func(s string) string { return strings.Replace(s, "private-raw-game", "another-private-id", 1) }, reason: "game absent from traces"},
		{name: "missing observation", host: "one", change: func(es []timing.Event) []timing.Event { return es[2:] }, matches: 2, reason: "missing eligible observation"},
		{name: "negative interval", host: "one", change: func(es []timing.Event) []timing.Event { es[0].At = instant(9); return es }, matches: 2, reason: "negative or invalid ordering"},
		{name: "duplicate local pass", host: "one", change: func(es []timing.Event) []timing.Event { return append(es, es[2]) }, matches: 2, reason: "ambiguous"},
		{name: "uncertain only", host: "one", change: func(es []timing.Event) []timing.Event { es[2].Outcome = "uncertain"; return es }, matches: 2, reason: "no acknowledged pass"},
		{name: "gap", host: "one", replay: func(s string) string {
			return strings.Replace(s, `{"seq":13,"type":"timeout","data":{"kind":"response"}},`, "", 1)
		}, matches: 2, reason: "replay gap or invalid sequence"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			a, b := actors()
			if tc.change != nil {
				b = tc.change(b)
			}
			traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
			traceFile(t, dir, "trace-b", "b", tc.host, tc.opts, b...)
			doc := replay
			if tc.replay != nil {
				doc = tc.replay(doc)
			}
			s := output(t, dir, replayFile(t, dir, doc))
			contains(t, s, "Matched explicit passes: "+string(rune('0'+tc.matches))+"/4", tc.reason)
		})
	}
}

func TestRejectsAmbiguousServerEventsAndDuplicateTrace(t *testing.T) {
	dir := t.TempDir()
	a, b := actors()
	traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
	// The same seat passed twice, but no later local snapshot bounds its first submission.
	b = b[:3]
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
	s := output(t, dir, replayFile(t, dir, replay))
	contains(t, s, "Matched explicit passes: 0/4", "ambiguous")
	traceFile(t, dir, "trace-copy", "a", "one", traceOptions{}, a...)
	s = output(t, dir, replayFile(t, dir, replay))
	contains(t, s, "duplicate-run files: 2", "Matched explicit passes: 0/4")
}

func TestLocalTablesPrivacyCompletenessAndP99(t *testing.T) {
	dir := t.TempDir()
	var events []timing.Event
	for i := 1; i <= 100; i++ {
		reused := i != 1
		events = append(events, timing.Event{Kind: "http", Op: "state.full", Outcome: "ok", At: instant(i), Reused: &reused, Method: "secret-method", US: map[string]int64{"total": int64(i) * 1000}})
	}
	for i := 1; i <= 7; i++ {
		events = append(events, sent("pass", "response_peng", 2, i, i, 110, 111, 111+i))
	}
	last := &events[len(events)-1]
	last.RootCycle, last.PreviousCycle = 2, 6
	last.US["prior_action"], last.US["continuation_wait"] = 1100, 2200
	fail := sent("pass", "response_chi", 2, 50, 99, 90, 91, 900)
	fail.Outcome = "limited"
	fail.Status = 429
	events = append(events, timing.Event{Kind: "http", Op: "me", Outcome: "api", At: instant(30), Code: "TOKEN_NOT_SCOPED", Status: 403})
	events = append(events, fail, timing.Event{Kind: "http", Op: "secret-person", Outcome: "secret-token", At: instant(16),
		Code: "secret-code", US: map[string]int64{"secret-stage": 999}})
	traceFile(t, dir, "trace-a", "secret-run", "secret-host", traceOptions{}, events...)
	if err := os.WriteFile(filepath.Join(dir, "trace-b.jsonl"), []byte("{not-json: secret-content}"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "another.jsonl"), []byte("secret unrelated file"), 0600); err != nil {
		t.Fatal(err)
	}
	s := output(t, dir, "")
	contains(t, s, "| http | me | api | 403 | TOKEN_NOT_SCOPED | 1 |")
	contains(t, s, "Trace files: 2", "malformed files: 1", "No replay", "## Local stage distributions", "## Other outcomes and errors",
		"## Cold vs reused", "cold", "reused", "## Five slowest successful passes", "approximate", "P99", "429", "| http | state.full | ok | total | 100 |", "schedule", "local_other")
	if strings.Contains(s, "secret") {
		t.Error("report disclosed untrusted input")
	}
	start, _, _ := strings.Cut(s, "## Five slowest successful passes")
	top := strings.TrimPrefix(s, start+"## Five slowest successful passes")
	top, _, _ = strings.Cut(top, "\n## ")
	contains(t, s, "| action | pass | ok | prior_action | 1 |", "| action | pass | ok | continuation_wait | 1 |")
	contains(t, top, "Root cycle | Previous cycle", "prior_action", "continuation_wait", "1.100", "2.200", "| 7 | 2 | 6 |")
	if rows := strings.Count(top, "response_peng"); rows != 5 {
		t.Fatalf("top rows=%d, want 5: %s", rows, top)
	}
}

func TestMissingReplaySummarizesAndInvalidInputIsPrivate(t *testing.T) {
	dir := t.TempDir()
	traceFile(t, dir, "plain", "private-run", "", traceOptions{})
	contains(t, output(t, dir, filepath.Join(dir, "private-missing-replay")), "Trace files: 1", "No replay")
	var out bytes.Buffer
	path := replayFile(t, dir, `{"game_id":"private-syntax",broken`)
	err := Write(&out, dir, path)
	if err == nil || strings.Contains(err.Error(), "private") || strings.Contains(out.String(), "private-syntax") {
		t.Fatalf("unsafe error: %v", err)
	}
}

func TestStateAndRecoveryMetadataDoNotInvalidateTheRun(t *testing.T) {
	dir := t.TempDir()
	a, b := actors()
	a = append(a,
		timing.Event{Kind: "state", Op: "state.full", Outcome: "snapshot", At: instant(198)},
		timing.Event{Kind: "recovery", Op: "state.delta", Outcome: "gap", At: instant(199)},
		timing.Event{Kind: "wake", Op: "sse", At: instant(200), US: map[string]int64{"schedule": 1300}},
	)
	traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
	contains(t, output(t, dir, replayFile(t, dir, replay)), "Matched explicit passes: 3/4", "malformed files: 0",
		"| state | state.full | snapshot | 1 |", "| recovery | state.delta | gap | 1 |", "| wake | sse | selected | schedule | 1 |")
}

func TestSchedulerDiagnosticsRemainCompatibleAndRedacted(t *testing.T) {
	dir := t.TempDir()
	ts := time.Now().UTC()
	rows := []timing.Event{
		{Kind: "scheduler", Op: "sse.stale", Count: 7, At: ts, Route: "direct", PollMode: "adaptive"},
		{Kind: "scheduler", Op: "sse.covered", Count: 3, At: ts, Route: "fake-secret", PollMode: "fake-secret"},
		{Kind: "scheduler", Op: "probe.armed", Count: 1, At: ts},
		{Kind: "wake", Op: "phase_probe", At: ts}, {Kind: "wake", Op: "phase_retry", At: ts},
	}
	traceFile(t, dir, "trace-a", "run", "host", traceOptions{}, rows...)
	s := output(t, dir, "")
	contains(t, s, "complete and lossless: 1", "stale 7", "covered in flight 3", "boundary checks 1", "second checks 1", "direct", "adaptive")
	if strings.Contains(s, "fake-secret") {
		t.Fatal("copied unknown policy label")
	}
}

func TestUnresolvedResponseTimerIsNotAPhaseMatch(t *testing.T) {
	dir := t.TempDir()
	a, b := actors()
	// Only the other seat explicitly passed before the fixed response timer.
	doc := strings.Replace(replay, `"seq":12,"type":"pass","seat":1`, `"seq":12,"type":"pass","seat":2`, 1)
	traceFile(t, dir, "trace-a", "a", "one", traceOptions{}, a...)
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b[:3]...)
	contains(t, output(t, dir, replayFile(t, dir, doc)), "Matched explicit passes: 0/4", "unresolved response phase boundary")
	// An older observation labelled chi cannot move an otherwise verified observation ahead of its actual response interval.
	b = []timing.Event{measure("observe", "pass", "response_chi", 1, 11, 1, 16), b[3], b[4]}
	traceFile(t, dir, "trace-b", "b", "one", traceOptions{}, b...)
	contains(t, output(t, dir, replayFile(t, dir, doc)), "Matched explicit passes: 1/4", "| 1 | 11 | 14 | 0 | 1 | response_chi | 50.000 | 1.000 | 9.000 | 60.000 |")
}

func TestSlowPassWorkerSelectionUsesItsOwnRootWake(t *testing.T) {
	dir := t.TempDir()
	root := timing.Event{Kind: "wake", Game: table, Op: "sse", Cycle: 2, At: instant(31), Count: 3, FirstSeq: 0, LastSeq: 7}
	last := timing.Event{Kind: "wake", Game: table, Op: "resync", Cycle: 5, At: instant(100)}
	pass := sent("pass", "response_peng", 1, 11, 5, 44, 105, 120)
	pass.RootCycle = 2
	pass.Source = "sse"
	pass.Count = 3
	pass.FirstSeq = 0
	pass.LastSeq = 7
	pass.US["wake_to_ack"] = 119000
	traceFile(t, dir, "trace-foreign", "foreign", "one", traceOptions{}, root)
	for _, tc := range []struct {
		name   string
		events []timing.Event
		want   string
	}{
		{"present", []timing.Event{root, last, pass}, "89.000"},
		{"missing", []timing.Event{last, pass}, "-"},
		{"ambiguous", []timing.Event{root, root, last, pass}, "-"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			traceFile(t, dir, "trace-own", "own", "one", traceOptions{}, tc.events...)
			s := output(t, dir, "")
			contains(t, s, "buffered notices | first seq | last seq | wake_to_ack | worker_selected_to_ack",
				"| sse | 3 | 0 | 7 | 119.000 | "+tc.want+" |", "can precede an actionable state")
		})
	}
}
