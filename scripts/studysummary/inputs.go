package main

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

var phases = []string{"dealer_opening", "draw", "response_peng", "response_chi"}
var localMetrics = []string{"snapshot_remaining_ms", "compute_to_accept_ms", "compute_full_rtt_ms", "open_to_accept_ms"}
var liveMetrics = []string{"snapshot_remaining_lower_ms", "compute_budget_lower_ms"}

type metric struct{ phase, name string }
type windowID struct{ table, window int }
type action struct{ phase, outcome string }
type meta struct {
	Tables       int    `json:"tables"`
	Cycles       int    `json:"cycles"`
	Cache        string `json:"cache"`
	Expected     int    `json:"expected"`
	RTT          int    `json:"network_rtt_ms"`
	Body         int64  `json:"state_body_bytes"`
	HTTP         int    `json:"state_http_reads"`
	Hits         int    `json:"state_304"`
	ReportedPeak int    `json:"peak_state_admissions_in_1s"`
	Unmatched    int    `json:"unmatched"`
	Rejected     int    `json:"rejected_or_duplicate"`
	Dropped      int    `json:"trace_dropped"`
}
type profile struct {
	env, arm, status                   string
	tables                             int
	cfg                                meta
	quality                            map[string]int64
	series                             map[metric][]int64
	keys                               map[windowID]action
	duplicates, badRows, rows, matched int
	trace                              traceStats
}

func makeProfile(env, arm string, n int) *profile {
	return &profile{env: env, arm: arm, status: "not_measured", tables: n, quality: map[string]int64{}, series: map[metric][]int64{}, keys: map[windowID]action{}}
}
func exists(path string) bool { s, e := os.Stat(path); return e == nil && s.Mode().IsRegular() }
func readRows(path string, required []string, f func(func(string) string) error) error {
	h, e := os.Open(path)
	if e != nil {
		return errors.New("cannot open input CSV")
	}
	defer h.Close()
	c := csv.NewReader(h)
	head, e := c.Read()
	if e != nil {
		return errors.New("invalid input CSV header")
	}
	head[0] = strings.TrimPrefix(head[0], "\ufeff")
	columns := map[string]int{}
	for i, k := range head {
		if _, ok := columns[k]; ok {
			return errors.New("duplicate CSV column")
		}
		columns[k] = i
	}
	for _, k := range required {
		if _, ok := columns[k]; !ok {
			return fmt.Errorf("input missing column %s", k)
		}
	}
	for {
		row, err := c.Read()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return errors.New("malformed CSV row")
		}
		get := func(k string) string {
			if i, ok := columns[k]; ok {
				return row[i]
			}
			return ""
		}
		if err = f(get); err != nil {
			return err
		}
	}
}
func addMetric(p *profile, phase, name, raw string) error {
	if raw == "" || raw == "N/A" {
		return nil
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) || math.Abs(v) > 1e12 {
		return errors.New("invalid numeric measurement")
	}
	k := metric{phase, name}
	p.series[k] = append(p.series[k], int64(math.Round(v*1000)))
	return nil
}
func expectedPhase(w int) string {
	if w == 0 {
		return "dealer_opening"
	}
	return []string{"draw", "response_peng", "response_chi"}[w%3]
}

// The fixture writes a row for *each scheduled window*, including misses.
func readLocal(root string, arm string, n int) (*profile, error) {
	p := makeProfile("local", arm, n)
	dir := filepath.Join(root, fmt.Sprintf("%s-%d", arm, n))
	csvPath := filepath.Join(dir, "opportunities.csv")
	metaPath := filepath.Join(dir, "local.json")
	if !exists(csvPath) || !exists(metaPath) {
		if exists(csvPath) || exists(metaPath) {
			p.status = "incomplete"
		}
		return p, nil
	}
	raw, e := os.ReadFile(metaPath)
	var fields map[string]json.RawMessage
	if e != nil || json.Unmarshal(raw, &p.cfg) != nil || json.Unmarshal(raw, &fields) != nil {
		return nil, errors.New("invalid fixture manifest")
	}
	for _, k := range []string{"tables", "cycles", "cache", "expected", "network_rtt_ms", "state_body_bytes", "state_http_reads", "state_304", "peak_state_admissions_in_1s", "unmatched", "rejected_or_duplicate", "trace_dropped"} {
		if len(fields[k]) == 0 || string(fields[k]) == "null" {
			return nil, fmt.Errorf("fixture manifest missing %s", k)
		}
	}
	c := p.cfg
	cache := "off"
	if arm == "etag" {
		cache = "etag"
	}
	if c.Tables != n || c.Cycles < 1 || c.Cycles > 30 || c.Expected != n*(3*c.Cycles+1) || c.Cache != cache || c.RTT <= 0 || c.Body < 0 || c.HTTP < 0 || c.Hits < 0 || c.Hits > c.HTTP || c.ReportedPeak < 0 || c.Unmatched < 0 || c.Rejected < 0 || c.Dropped < 0 {
		return nil, errors.New("inconsistent fixture manifest")
	}
	e = readRows(csvPath, append([]string{"table", "window", "phase", "outcome"}, localMetrics...), func(get func(string) string) error {
		p.rows++
		table, tErr := strconv.Atoi(get("table"))
		w, wErr := strconv.Atoi(get("window"))
		phase := get("phase")
		outcome := get("outcome")
		if tErr != nil || wErr != nil || table < 0 || table >= n || w < 0 || w > 3*c.Cycles || phase != expectedPhase(w) || !slices.Contains([]string{"ok", "unmatched", "missing"}, outcome) {
			p.badRows++
			return nil
		}
		key := windowID{table, w}
		if _, ok := p.keys[key]; ok {
			p.duplicates++
			return nil
		}
		p.keys[key] = action{phase, outcome}
		if outcome != "ok" {
			return nil
		}
		for _, k := range localMetrics {
			if get(k) == "" || get(k) == "N/A" {
				p.badRows++
				return nil
			}
		}
		p.matched++
		for _, k := range localMetrics {
			if err := addMetric(p, phase, k, get(k)); err != nil {
				return err
			}
		}
		return nil
	})
	if e != nil {
		return nil, e
	}
	p.status = "measured"
	p.quality["expected_opportunities"] = int64(c.Expected)
	p.quality["unmatched_fixture"] = int64(c.Unmatched)
	p.quality["rejected_or_duplicate"] = int64(c.Rejected)
	p.quality["state_http_reads"] = int64(c.HTTP)
	p.quality["state_304"] = int64(c.Hits)
	p.quality["state_body_bytes"] = c.Body
	p.quality["byte_samples"] = int64(c.HTTP)
	p.quality["fixture_reported_peak_1s"] = int64(c.ReportedPeak)
	p.quality["manifest_dropped"] = int64(c.Dropped)
	if err := readTraces(dir, p); err != nil {
		return nil, err
	}
	return p, nil
}

type traceStats struct {
	files, complete, peak, admissions, excluded, dropped, reads, hits, conditional, byteSamples, uncertain, actions, acks int
	bytes                                                                                                                 int64
	badClock                                                                                                              bool
}
type event struct {
	Version     int       `json:"v"`
	Run         string    `json:"run"`
	Kind        string    `json:"kind"`
	Op          string    `json:"op"`
	Outcome     string    `json:"outcome"`
	Host        string    `json:"host"`
	At          time.Time `json:"at"`
	Mono        *int64    `json:"mono_us"`
	Dropped     int       `json:"dropped"`
	Status      int       `json:"status"`
	Conditional bool      `json:"conditional"`
	Body        *int64    `json:"response_body_bytes"`
}

func readTraces(root string, p *profile) error {
	dir := root
	if s, e := os.Stat(filepath.Join(root, "traces")); e == nil && s.IsDir() {
		dir = filepath.Join(root, "traces")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "trace-*.jsonl"))
	if len(files) == 0 {
		return nil
	}
	t := &p.trace
	runs := map[string]bool{}
	hosts := map[string]bool{}
	for _, path := range files {
		f, e := os.Open(path)
		if e != nil {
			return errors.New("cannot open trace")
		}
		s := bufio.NewScanner(f)
		s.Buffer(make([]byte, 4096), 1<<20)
		var run, host string
		var start time.Time
		var origin int64
		var ended bool
		var slots []int64
		count := 0
		for s.Scan() {
			var ev event
			if json.Unmarshal(s.Bytes(), &ev) != nil || ev.Version != 1 || ev.Run == "" || ev.Mono == nil || *ev.Mono < 0 || ev.At.IsZero() {
				f.Close()
				return errors.New("invalid trace record")
			}
			count++
			if count == 1 {
				if ev.Kind != "start" || runs[ev.Run] {
					f.Close()
					return errors.New("missing header or duplicate trace")
				}
				run, host, start, origin = ev.Run, ev.Host, ev.At, *ev.Mono
				runs[run] = true
				hosts[host] = true
			}
			if ev.Run != run || ended || count > 1 && ev.Kind == "start" || ev.Host != "" && ev.Host != host {
				f.Close()
				return errors.New("inconsistent trace framing")
			}
			diff := ev.At.Sub(start).Microseconds() - (*ev.Mono - origin)
			if diff > 5000 || diff < -5000 {
				t.badClock = true
			}
			switch ev.Kind {
			case "end":
				ended = true
				t.dropped += ev.Dropped
				if ev.Dropped == 0 {
					t.complete++
				}
			case "gate":
				if ev.Op != "state.full" && ev.Op != "state.delta" {
					continue
				}
				if ev.Outcome == "ok" {
					slots = append(slots, *ev.Mono)
					t.admissions++
				} else {
					t.excluded++
				}
			case "http":
				if ev.Op != "state.full" && ev.Op != "state.delta" {
					continue
				}
				t.reads++
				if ev.Status == 304 {
					t.hits++
				}
				if ev.Conditional {
					t.conditional++
				}
				if ev.Body != nil && *ev.Body >= 0 {
					t.bytes += *ev.Body
					t.byteSamples++
				}
			case "action":
				t.actions++
				if ev.Outcome == "ok" {
					t.acks++
				}
				if ev.Outcome == "uncertain" || ev.Outcome == "uncertain_timeout" || ev.Outcome == "canceled" {
					t.uncertain++
				}
			}
		}
		err := s.Err()
		f.Close()
		if err != nil || count == 0 {
			return errors.New("incomplete trace read")
		}
		t.files++
		slices.Sort(slots)
		left := 0
		// Per process/seat, count actual admissions in the half-open interval
		// (now-1s, now]. Canceled waiters never acquired a state request slot.
		for i, at := range slots {
			for slots[left] <= at-1_000_000 {
				left++
			}
			t.peak = max(t.peak, i-left+1)
		}
	}
	p.quality["accepted_gate_peak_1s"] = int64(t.peak)
	p.quality["actual_admissions"] = int64(t.admissions)
	p.quality["gate_waits_excluded"] = int64(t.excluded)
	p.quality["trace_files"] = int64(t.files)
	p.quality["complete_traces"] = int64(t.complete)
	p.quality["trace_dropped"] = int64(t.dropped)
	p.quality["uncertain_or_canceled_attempts"] = int64(t.uncertain)
	p.quality["action_attempts"] = int64(t.actions)
	p.quality["action_acks"] = int64(t.acks)
	p.quality["trace_unstable_clock"] = 0
	if t.badClock {
		p.quality["trace_unstable_clock"] = 1
	}
	p.quality["known_hosts"] = int64(len(hosts))
	if hosts[""] {
		p.quality["known_hosts"]--
	}
	if p.env == "private" {
		p.quality["state_http_reads"] = int64(t.reads)
		p.quality["state_304"] = int64(t.hits)
		p.quality["conditional_reads"] = int64(t.conditional)
		p.quality["byte_samples"] = int64(t.byteSamples)
		if t.byteSamples > 0 {
			p.quality["state_body_bytes"] = t.bytes
		}
	}
	return nil
}

var timeoutCounts = regexp.MustCompile(`Server auto-discards: ([0-9]+); unanchored discard timeouts: ([0-9]+); response timers \(not auto-discards\): ([0-9]+)`)

var exclusionFields = []string{"missing_peng_evidence", "missing_chi_evidence", "missing_ready_chain", "missing_previous_discard", "unavailable_rtt_or_retry", "other_budget_exclusion"}

func exclusionField(reason string) string {
	switch reason {
	case "preceding peng phase not established":
		return "missing_peng_evidence"
	case "preceding chi phase not established":
		return "missing_chi_evidence"
	case "fresh four-seat ready chain not established":
		return "missing_ready_chain"
	case "ordinary draw lacks continuous previous discard":
		return "missing_previous_discard"
	case "retry or multiple submissions; standalone RTT is incomplete", "missing measured action RTT":
		return "unavailable_rtt_or_retry"
	default:
		return "other_budget_exclusion"
	}
}

func readPrivate(root, arm string, n int, historical string) (*profile, error) {
	p := makeProfile("private", arm, n)
	dir := ""
	path := ""
	legacy := n == 1 && arm == "baseline"
	if legacy {
		if historical == "" || !exists(historical) {
			return p, nil
		}
		path = historical
		dir = filepath.Dir(path)
	} else {
		if root == "" {
			return p, nil
		}
		dir = filepath.Join(root, fmt.Sprintf("%s-%d", arm, n))
		for _, name := range []string{"opportunities.csv", "budget.csv"} {
			one := filepath.Join(dir, name)
			if exists(one) {
				if path != "" {
					return nil, errors.New("ambiguous private budget CSV")
				}
				path = one
			}
		}
		if path == "" {
			return p, nil
		}
	}
	required := append([]string{"phase", "anchor"}, liveMetrics...)
	if !legacy {
		required = append(required, "outcome", "evidence", "observed_without_submit", "exclusion")
	}
	e := readRows(path, required, func(get func(string) string) error {
		p.rows++
		phase := get("phase")
		if legacy && phase == "draw" && (get("anchor") == "last_ready_request_start" || get("anchor") == "last_first_ready_request") {
			phase = "dealer_opening"
		}
		if !legacy {
			if v := get("compute_budget_lower_ms"); v == "" || v == "N/A" {
				p.quality[exclusionField(get("exclusion"))]++
			}
			if get("outcome") == "auto_discard" {
				p.quality["auto_discards"]++
			}
			if get("outcome") == "unpaired" {
				p.quality["unpaired_evidence"]++
			}
			if get("observed_without_submit") == "true" {
				p.quality["observed_without_submit"]++
			}
		}
		if phase == "unclassified_pass" && !legacy {
			return nil
		}
		if !slices.Contains(phases, phase) {
			return errors.New("invalid budget phase")
		}
		for _, k := range liveMetrics {
			if err := addMetric(p, phase, k, get(k)); err != nil {
				return err
			}
		}
		if v := get("compute_budget_lower_ms"); v != "" && v != "N/A" {
			p.matched++
		}
		return nil
	})
	if e != nil {
		return nil, e
	}
	p.status = "measured"
	if !legacy {
		for _, k := range append([]string{"auto_discards", "unpaired_evidence", "observed_without_submit"}, exclusionFields...) {
			p.quality[k] += 0
		}
	}
	if err := readTraces(dir, p); err != nil {
		return nil, err
	}
	for _, name := range []string{"communication-report.md", "timing-report.md", "report.md"} {
		file := filepath.Join(dir, name)
		if !exists(file) {
			continue
		}
		content, err := os.ReadFile(file)
		if err != nil {
			return nil, errors.New("cannot read private timing summary")
		}
		hits := timeoutCounts.FindAllSubmatch(content, -1)
		if len(hits) == 0 {
			continue
		}
		for _, k := range []string{"auto_discards", "unanchored_discard_timeouts", "response_timers"} {
			p.quality[k] = 0
		}
		for _, h := range hits {
			for i, k := range []string{"auto_discards", "unanchored_discard_timeouts", "response_timers"} {
				v, _ := strconv.ParseInt(string(h[i+1]), 10, 64)
				p.quality[k] += v
			}
		}
		break
	}
	return p, nil
}
