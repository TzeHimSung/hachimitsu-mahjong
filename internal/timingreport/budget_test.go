package timingreport

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func TestRecoveryDiagnosticsAndUnanchoredDiscardTimer(t *testing.T) {
	dir := t.TempDir()
	traceFile(t, dir, "trace-one", "a", "one", traceOptions{},
		timing.Event{Kind: "scheduler", Op: "state.regressed", Count: 2, At: instant(1)},
		timing.Event{Kind: "scheduler", Op: "state.unknown_round", Count: 3, At: instant(2)})
	s := output(t, dir, "")
	contains(t, s, "regressed 2", "unknown round 3")
	p := replayFile(t, dir, `{"game_id":"fixture","blocks":[{"round_no":1,"events":[
	{"seq":1,"type":"tile_discarded","seat":0},{"seq":2,"type":"pass","seat":1},
	{"seq":3,"type":"tile_drawn","seat":1},{"seq":4,"type":"hu","seat":1},
	{"seq":5,"type":"timeout","seat":1,"data":{"kind":"discard"}}]}]}`)
	r, err := loadReplay(p)
	if err != nil {
		t.Fatal(err)
	}
	if w := r.rounds[1].windows[0]; w.unsafe || w.auto || r.auto != 0 || r.unanchoredAuto != 1 {
		t.Fatalf("ambiguous timeout contaminated previous discard: window=%+v auto=%d unknown=%d", w, r.auto, r.unanchoredAuto)
	}
}

const causalReplay = `{"game_id":"private-raw-game","blocks":[{"round_no":1,"events":[
{"seq":1,"type":"tile_discarded","seat":0},{"seq":2,"type":"pass","seat":2},
{"seq":3,"type":"pass","seat":3},{"seq":4,"type":"pass","seat":1},
{"seq":5,"type":"tile_drawn","seat":1},{"seq":6,"type":"tile_discarded","seat":1},
{"seq":7,"type":"round_ended","data":{"draw":true}}]}]}`

func budgetFixture(t *testing.T, fresh bool) (string, Options) {
	t.Helper()
	dir := t.TempDir()
	var bySeat [4][]timing.Event
	for i := range bySeat {
		bySeat[i] = []timing.Event{{Kind: "http", Op: "ready", Method: "POST", Status: 200, Outcome: "ok", Attempt: 1, At: instant(5 + i), US: map[string]int64{"total": 2000}}}
	}
	add := func(seat, seq, cycle, first, submit, ack int, phase, op string) {
		bySeat[seat] = append(bySeat[seat], measure("observe", op, phase, seat, seq, cycle, first), sent(op, phase, seat, seq, cycle, first, submit, ack))
	}
	add(0, 0, 1, 30, 45, 70, "draw", "discard")
	add(2, 1, 1, 100, 107, 132, "response_peng", "pass")
	add(3, 2, 1, 160, 170, 200, "response_peng", "pass")
	add(1, 3, 1, 1150, 1160, 1190, "response_chi", "pass")
	add(1, 5, 2, 2120, 2130, 2170, "draw", "discard")
	for i, es := range bySeat {
		es = append(es, timing.Event{Kind: "end", At: instant(3000)})
		traceFile(t, dir, fmt.Sprintf("trace-%d", i), fmt.Sprintf("run-%d", i), "one-host", traceOptions{noEnd: true}, es...)
	}
	rep := filepath.Join(dir, "replays")
	if err := os.Mkdir(rep, 0700); err != nil {
		t.Fatal(err)
	}
	replayFile(t, rep, causalReplay)
	setup := filepath.Join(dir, "config.json")
	if err := os.WriteFile(setup, []byte(fmt.Sprintf(`{"tables":1,"fresh_private":%t,"peng_timeout_sec":1,"chi_timeout_sec":1,"discard_timeout_sec":3}`, fresh)), 0600); err != nil {
		t.Fatal(err)
	}
	return dir, Options{ReplayDir: rep, BudgetConfig: setup, BudgetCSV: filepath.Join(dir, "budget.csv")}
}

func renderBudget(t *testing.T, dir string, o Options) (string, []map[string]string) {
	t.Helper()
	var buf bytes.Buffer
	if err := WriteWithOptions(&buf, dir, o); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(o.BudgetCSV)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	var result []map[string]string
	for _, row := range rows[1:] {
		m := map[string]string{}
		for i, k := range rows[0] {
			m[k] = row[i]
		}
		result = append(result, m)
	}
	return buf.String(), result
}

func TestPerOpportunityBudgetUsesRealPhaseEvidence(t *testing.T) {
	dir, o := budgetFixture(t, true)
	report, rows := renderBudget(t, dir, o)
	if len(rows) != 5 {
		t.Fatal(rows)
	}
	want := map[string]string{"dealer_opening": "2950.999", "draw": "2885.000", "response_chi": "865.000"}
	for _, row := range rows {
		if x, ok := want[row["phase"]]; ok {
			if row["compute_budget_lower_ms"] != x {
				t.Errorf("%s: got %+v want %s", row["phase"], row, x)
			}
			delete(want, row["phase"])
		}
	}
	if len(want) != 0 {
		t.Error(want)
	}
	contains(t, report, "Observed window budgets", "server deadline is not observed")
	if strings.Contains(report, table) || strings.Contains(report, "private-raw-game") {
		t.Fatal("identity leaked")
	}
}

func TestWeakAnchorsAndDuplicatesCannotManufactureBudgets(t *testing.T) {
	dir, o := budgetFixture(t, false)
	p := filepath.Join(o.ReplayDir, "official.json")
	s := strings.Replace(causalReplay, `"seq":5,"type":"tile_drawn"`, `"seq":5,"type":"peng"`, 1)
	if err := os.WriteFile(p, []byte(s), 0600); err != nil {
		t.Fatal(err)
	}
	_, rows := renderBudget(t, dir, o)
	for _, row := range rows {
		if row["phase"] == "dealer_opening" || row["phase"] == "draw" {
			if row["compute_budget_lower_ms"] != "N/A" {
				t.Fatalf("fabricated %+v", row)
			}
		}
	}
	if err := os.WriteFile(filepath.Join(o.ReplayDir, "duplicate.json"), []byte(s), 0600); err != nil {
		t.Fatal(err)
	}
	o.BudgetCSV = filepath.Join(dir, "duplicate.csv")
	var b bytes.Buffer
	if err := WriteWithOptions(&b, dir, o); err == nil {
		t.Fatal("duplicate replay accepted")
	}
	if _, err := os.Stat(o.BudgetCSV); !os.IsNotExist(err) {
		t.Fatal("duplicate wrote misleading CSV")
	}
}

func rewriteFixtureEvents(t *testing.T, path string, change func(timing.Event) []timing.Event) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var result bytes.Buffer
	enc := json.NewEncoder(&result)
	for _, line := range bytes.Split(bytes.TrimSpace(data), []byte("\n")) {
		var e timing.Event
		if err := json.Unmarshal(line, &e); err != nil {
			t.Fatal(err)
		}
		for _, v := range change(e) {
			if err := enc.Encode(v); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := os.WriteFile(path, result.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestPendingEvidenceCannotProveFullPengWindow(t *testing.T) {
	dir, o := budgetFixture(t, true)
	for _, i := range []int{2, 3} {
		rewriteFixtureEvents(t, filepath.Join(dir, fmt.Sprintf("trace-%d.jsonl", i)), func(e timing.Event) []timing.Event {
			if e.Kind == "observe" && e.Phase == "response_peng" {
				bad := e
				bad.Kind, bad.Op, bad.Outcome = "state", "state.full", "pending"
				return []timing.Event{bad, e}
			}
			return []timing.Event{e}
		})
	}
	_, rows := renderBudget(t, dir, o)
	for _, row := range rows {
		if row["phase"] == "response_chi" || row["phase"] == "draw" {
			if row["compute_budget_lower_ms"] != "N/A" {
				t.Fatalf("unproved peng used: %+v", row)
			}
		}
	}
}

func TestTenReplayDirectoryPoolsOpportunitiesNotTableQuantiles(t *testing.T) {
	dir, o := budgetFixture(t, true)
	cfg := []byte(`{"tables":10,"fresh_private":true,"peng_timeout_sec":1,"chi_timeout_sec":1,"discard_timeout_sec":3}`)
	if err := os.WriteFile(o.BudgetConfig, cfg, 0600); err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		rewriteFixtureEvents(t, filepath.Join(dir, fmt.Sprintf("trace-%d.jsonl", i)), func(e timing.Event) []timing.Event {
			if e.Game == "" {
				return []timing.Event{e}
			}
			rows := []timing.Event{e}
			for j := 1; j < 10; j++ {
				v := e
				v.Game = timing.GameTag(fmt.Sprintf("copy-%d", j))
				v.Cycle += uint64(10 * j)
				rows = append(rows, v)
			}
			return rows
		})
	}
	for j := 1; j < 10; j++ {
		p := filepath.Join(o.ReplayDir, fmt.Sprintf("table-%d.json", j))
		if err := os.WriteFile(p, []byte(strings.Replace(causalReplay, "private-raw-game", fmt.Sprintf("copy-%d", j), 1)), 0600); err != nil {
			t.Fatal(err)
		}
	}
	report, rows := renderBudget(t, dir, o)
	if len(rows) != 50 {
		t.Fatal(len(rows))
	}
	for _, row := range rows {
		if row["compute_budget_lower_ms"] == "N/A" {
			t.Fatalf("cross-table join failed: %#v", row)
		}
	}
	contains(t, report, "Replay tables: 10/10 configured", "response_peng | compute lower bound | 20")
}

func TestObservedUnsubmittedAutoDrawRetainsSnapshotDenominator(t *testing.T) {
	dir, o := budgetFixture(t, true)
	rewriteFixtureEvents(t, filepath.Join(dir, "trace-1.jsonl"), func(e timing.Event) []timing.Event {
		if e.Kind == "action" && e.Phase == "draw" {
			return nil
		}
		return []timing.Event{e}
	})
	s := strings.Replace(causalReplay, `{"seq":7,"type":"round_ended"`, `{"seq":7,"type":"timeout","seat":1,"data":{"kind":"discard"}},{"seq":8,"type":"round_ended"`, 1)
	replayFile(t, o.ReplayDir, s)
	report, rows := renderBudget(t, dir, o)
	for _, r := range rows {
		if r["phase"] == "draw" {
			if r["outcome"] != "auto_discard" || r["snapshot_remaining_lower_ms"] != "2925.000" || r["compute_budget_lower_ms"] != "N/A" {
				t.Fatal(r)
			}
		}
	}
	contains(t, report, "Observed without submit: 1; confirmed auto-discards: 1")
}

func TestSmallAndSignedBudgetDistributions(t *testing.T) {
	q := budgetDistribution([]int64{-5000, 2000})
	if q != "2 | -5.000 | - | - | - | 2.000" {
		t.Fatal(q)
	}
	vals := make([]int64, 20)
	for i := range vals {
		vals[i] = int64(i+1) * 1000
	}
	if q := budgetDistribution(vals); q != "20 | 1.000 | 1.000 | 10.000 | 19.000 | 20.000" {
		t.Fatal(q)
	}
}

func TestConditionalByteCountsDoNotInventZeroForOlderTraces(t *testing.T) {
	dir := t.TempDir()
	e := timing.Event{Kind: "http", Op: "state.full", Outcome: "ok", Status: 200, At: instant(20)}
	traceFile(t, dir, "trace-one", "one", "host", traceOptions{}, e)
	contains(t, output(t, dir, ""), "response-body bytes before decompression: N/A (0/1")
	size, zero := int64(123), int64(0)
	e.ResponseBodyBytes = &size
	hit := e
	hit.Status = 304
	hit.Conditional = true
	hit.ResponseBodyBytes = &zero
	traceFile(t, dir, "trace-one", "one", "host", traceOptions{}, e, hit)
	contains(t, output(t, dir, ""), "conditional requests: 1; HTTP 304: 1", "response-body bytes before decompression: 123 (2/2")
}

func TestReadyUsesTheFirstRequestNotARetry(t *testing.T) {
	dir, o := budgetFixture(t, true)
	p := filepath.Join(dir, "trace-3.jsonl")
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var pieces [][]byte
	for _, line := range bytes.Split(bytes.TrimSpace(data), []byte("\n")) {
		pieces = append(pieces, line)
		var e timing.Event
		if err := json.Unmarshal(line, &e); err != nil {
			t.Fatal(err)
		}
		if e.Op == "ready" {
			e.Attempt = 2
			e.At = instant(1000)
			e.MonoUS = e.At.Sub(epoch).Microseconds()
			b, _ := json.Marshal(e)
			pieces = append(pieces, b)
		}
	}
	if err = os.WriteFile(p, bytes.Join(pieces, []byte("\n")), 0600); err != nil {
		t.Fatal(err)
	}
	_, rows := renderBudget(t, dir, o)
	if rows[0]["phase"] != "dealer_opening" || rows[0]["compute_budget_lower_ms"] != "2950.999" {
		t.Fatal(rows[0])
	}
}

// The raw reference traces are intentionally not checked into the repository.
func TestHistoricalSingleTableReference(t *testing.T) {
	dir := os.Getenv("HACHIMITSU_SINGLE_TABLE_REFERENCE")
	if dir == "" {
		t.Skip("set HACHIMITSU_SINGLE_TABLE_REFERENCE to the 2026-12-04 private trace directory's parent")
	}
	tmp := t.TempDir()
	cfg := filepath.Join(tmp, "config.json")
	if err := os.WriteFile(cfg, []byte(`{"tables":1,"fresh_private":true,"peng_timeout_sec":1,"chi_timeout_sec":1,"discard_timeout_sec":3}`), 0600); err != nil {
		t.Fatal(err)
	}
	o := Options{ReplayPath: filepath.Join(dir, "replay-redacted.json"), BudgetCSV: filepath.Join(tmp, "new.csv"), BudgetConfig: cfg}
	_, rows := renderBudget(t, filepath.Join(dir, "traces"), o)
	x := map[string][]int64{}
	for _, r := range rows {
		if r["compute_budget_lower_ms"] == "N/A" {
			t.Fatalf("excluded historical event: %v", r)
		}
		v, err := strconv.ParseFloat(r["compute_budget_lower_ms"], 64)
		if err != nil {
			t.Fatal(err)
		}
		x[r["phase"]] = append(x[r["phase"]], int64(math.Round(v*1000)))
	}
	for p, n := range map[string]int{"dealer_opening": 1, "draw": 63, "response_peng": 192, "response_chi": 64} {
		t.Logf("%s: %s", p, budgetDistribution(x[p]))
		if len(x[p]) != n {
			t.Fatalf("%s: %d vs %d", p, len(x[p]), n)
		}
	}
}
