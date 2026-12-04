package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

var testPhase = []string{"dealer_opening", "response_peng", "response_chi", "draw"}

func writeFile(t *testing.T, p, contents string) {
	t.Helper()
	if e := os.WriteFile(p, []byte(contents), 0600); e != nil {
		t.Fatal(e)
	}
}
func mockArm(t *testing.T, root, arm string, tables int, timing int) {
	t.Helper()
	p := filepath.Join(root, fmt.Sprintf("%s-%d", arm, tables))
	if err := os.MkdirAll(p, 0700); err != nil {
		t.Fatal(err)
	}
	var csv strings.Builder
	csv.WriteString("table,window,phase,outcome,snapshot_remaining_ms,compute_to_accept_ms,compute_full_rtt_ms,open_to_accept_ms\n")
	for n := range tables {
		for j, phase := range testPhase {
			fmt.Fprintf(&csv, "%d,%d,%s,ok,10.000,1.000,-5.000,%d.000\n", n, j, phase, timing)
		}
	}
	writeFile(t, filepath.Join(p, "opportunities.csv"), csv.String())
	b, h := 200, 0
	if arm == "etag" {
		b, h = 100, 1
	}
	info := map[string]any{"tables": tables, "cycles": 1, "cache": arm, "expected": tables * 4, "network_rtt_ms": 40, "trace_dropped": 0, "state_body_bytes": b, "state_http_reads": 15, "state_304": h, "unmatched": 0, "rejected_or_duplicate": 0, "peak_state_admissions_in_1s": 21}
	if arm == "baseline" {
		info["cache"] = "off"
	}
	raw, _ := json.Marshal(info)
	writeFile(t, filepath.Join(p, "local.json"), string(raw))
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	n := time.Now().UTC()
	rec := func(us int, k, op, result string) {
		t.Helper()
		if e := enc.Encode(map[string]any{"v": 1, "run": "private-run-name", "host": "secret-host", "mono_us": us, "at": n.Add(time.Duration(us) * time.Microsecond), "kind": k, "op": op, "outcome": result, "request_id": us + 1}); e != nil {
			t.Fatal(e)
		}
	}
	rec(0, "start", "", "")
	for i := range 15 {
		rec(1+i*67_000, "gate", "state.full", "ok")
	}
	for i := range 6 {
		rec(945_000+i, "gate", "state.full", "canceled")
	}
	rec(1_100_000, "end", "", "")
	writeFile(t, filepath.Join(p, "trace-one.jsonl"), buf.String())
}

func TestStudyGateSignedSmallSamplesAndMissingArms(t *testing.T) {
	root := t.TempDir()
	local := filepath.Join(root, "local")
	private := filepath.Join(root, "live")
	for _, n := range []int{1, 10} {
		mockArm(t, local, "off", n, 100)
		mockArm(t, local, "etag", n, 109)
		mockArm(t, local, "baseline", n, 100)
	}
	hist := filepath.Join(root, "history.csv")
	writeFile(t, hist, "\ufeffphase,anchor,snapshot_remaining_lower_ms,compute_budget_lower_ms\ndraw,last_ready_request_start,99.125,-13.500\n")
	out := filepath.Join(root, "summary")
	r, err := summarize(local, private, hist, out)
	if err != nil {
		t.Fatal(err)
	}
	if r.Status != "pass" || !r.Eligible {
		t.Fatalf("unexpected decision: %+v", r)
	}
	read := func(name string) []map[string]string {
		f, err := os.Open(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		all, err := csv.NewReader(f).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		var rows []map[string]string
		for _, a := range all[1:] {
			row := map[string]string{}
			for i, v := range a {
				row[all[0][i]] = v
			}
			rows = append(rows, row)
		}
		return rows
	}
	var missing, opening bool
	for _, x := range read("distributions.csv") {
		if x["environment"] == "private" && x["arm"] == "candidate" && x["n"] == "N/A" && x["status"] == "not_measured" {
			missing = true
		}
		if x["environment"] == "private" && x["arm"] == "baseline" && x["phase"] == "dealer_opening" && x["metric"] == "compute_budget_lower_ms" {
			if x["n"] == "1" && x["min_ms"] == "-13.500" && x["p5_ms"] == "N/A" {
				opening = true
			}
		}
	}
	if !missing || !opening {
		t.Fatalf("wrong grouped stats: missing=%v opening=%v", missing, opening)
	}
	for _, x := range read("quality.csv") {
		if x["environment"] == "local" && x["tables"] == "10" {
			if x["accepted_gate_peak_1s"] != "15" || x["fixture_reported_peak_1s"] != "21" || x["gate_waits_excluded"] != "6" {
				t.Fatal(x)
			}
		}
	}
	for _, f := range []string{"distributions.csv", "quality.csv", "etag-gate.json"} {
		b, _ := os.ReadFile(filepath.Join(out, f))
		if strings.Contains(string(b), "private-run-name") || strings.Contains(string(b), "secret-host") {
			t.Fatal("identity leaked")
		}
	}
}

func TestCandidateCannotPassByDroppingHardWindowOrSlowingFirstDraw(t *testing.T) {
	root := t.TempDir()
	for _, n := range []int{1, 10} {
		mockArm(t, root, "off", n, 100)
		mockArm(t, root, "etag", n, 111)
	}
	out := filepath.Join(root, "results")
	v, err := summarize(root, "", "", out)
	if err != nil {
		t.Fatal(err)
	}
	if v.Eligible || v.Status != "fail" {
		t.Fatal("late candidate passed")
	}
	for _, n := range []int{1, 10} {
		p := filepath.Join(root, "etag-"+strconv.Itoa(n), "opportunities.csv")
		raw, _ := os.ReadFile(p)
		f := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(raw), ",111.000", ",100.000")), "\n")
		f[len(f)-1] = f[1] // duplicate replaces an expected id; count remains unchanged.
		writeFile(t, p, strings.Join(f, "\n")+"\n")
	}
	v, err = summarize(root, "", "", out)
	if err != nil {
		t.Fatal(err)
	}
	if v.Eligible || v.Status != "fail" {
		t.Fatal("duplicate replacement passed")
	}
}

func TestIncompleteManifestCannotProveBandwidthSavings(t *testing.T) {
	root := t.TempDir()
	mockArm(t, root, "etag", 1, 100)
	p := filepath.Join(root, "etag-1", "local.json")
	b, _ := os.ReadFile(p)
	var meta map[string]json.RawMessage
	if e := json.Unmarshal(b, &meta); e != nil {
		t.Fatal(e)
	}
	delete(meta, "state_body_bytes")
	b, _ = json.Marshal(meta)
	writeFile(t, p, string(b))
	if _, err := readLocal(root, "etag", 1); err == nil {
		t.Fatal("absent bytes accepted as zero")
	}
}

func TestPrivateExclusionsAreCountedWithoutPublishingUpstreamLabels(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "candidate-1")
	if e := os.MkdirAll(dir, 0700); e != nil {
		t.Fatal(e)
	}
	writeFile(t, filepath.Join(dir, "budget.csv"), "phase,anchor,snapshot_remaining_lower_ms,compute_budget_lower_ms,outcome,evidence,observed_without_submit,exclusion\ndraw,,N/A,N/A,acknowledged,replay_discard,false,preceding chi phase not established\nresponse_peng,,N/A,N/A,unpaired,replay_pass,false,private-untrusted-name\n")
	p, err := readPrivate(root, "candidate", 1, "")
	if err != nil {
		t.Fatal(err)
	}
	if p.quality["missing_chi_evidence"] != 1 || p.quality["other_budget_exclusion"] != 1 || p.matched != 0 {
		t.Fatal(p.quality)
	}
	var b bytes.Buffer
	if e := quality(&b, []*profile{p}); e != nil {
		t.Fatal(e)
	}
	if strings.Contains(b.String(), "private-untrusted-name") || !strings.Contains(b.String(), "missing_chi_evidence") {
		t.Fatal("bad published columns")
	}
}
