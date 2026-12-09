// Package timingreport summarizes local JSONL diagnostics without contacting the platform.
package timingreport

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

const clockToleranceUS = 5_000

var (
	kinds         = strings.Fields("start end http stream gate wait lifecycle wake notice observe action state recovery scheduler")
	ops           = strings.Fields("me warmup.me rules ready match tournament test.games state.full state.delta notify.open notify.first_frame notify.lifetime notify.reconnect action.pass action.discard action.other room.admission warmup startup timer resync sse watermark pass discard phase_probe phase_retry reconnect")
	wakeSources   = strings.Fields("startup sse resync timer phase_probe phase_retry chi_recheck reconnect final_snapshot")
	outcomes      = strings.Fields("ok eligible running closed selected api idle eof canceled deadline timeout rejected limited uncertain uncertain_timeout transport protocol invalid error")
	stateOutcomes = slices.Concat(outcomes, strings.Fields("terminal gap pending snapshot events unchanged ahead short new_discard"))
	stages        = strings.Fields("total acquire dns tcp tls write ttfb body json first_frame lifetime wall schedule queue pace cooldown state_full state_delta backoff prior_action continuation_wait decide local_other action observed_to_submit wake_to_ack wake_to_result")
	passStages    = strings.Fields("schedule queue pace cooldown state_full state_delta backoff prior_action continuation_wait decide local_other action")
)

func label(s string, allowed []string) string {
	if s == "" {
		return "-"
	}
	if slices.Contains(allowed, s) {
		return s
	}
	return "other"
}

type trace struct {
	number                                 int
	run, host                              string
	start, end                             time.Time
	originUS                               int64
	hasEnd, malformed, unstable, duplicate bool
	dropped                                uint64
	detail                                 []timing.Event // Only actions and eligible observations are needed for a cross-seat join.
	ready                                  []timing.Event
}

func (r *trace) complete() bool {
	return !r.start.IsZero() && r.hasEnd && !r.malformed && !r.duplicate && r.dropped == 0
}

type slowPass struct {
	e           timing.Event
	run, game   int
	selectionUS *int64
}
type workerWake struct {
	game      string
	at        time.Time
	mono      int64
	duplicate bool
}
type errorKey struct {
	kind, op, result, code string
	status                 int
}
type localData struct {
	main, net                                   timing.Summary
	errors                                      map[errorKey]int
	slow                                        []slowPass
	games                                       map[string]int
	wakes                                       map[string]int
	scheduler                                   map[string]int
	routes, modes                               map[string]bool
	state                                       map[timing.Group]int
	notices, coalesced, observations, retryHTTP int
	fullGET, conditional, notModified, bodies   int
	responseBytes                               int64
}

func newLocal() *localData {
	return &localData{main: timing.Summary{}, net: timing.Summary{}, errors: map[errorKey]int{}, games: map[string]int{}, wakes: map[string]int{}, state: map[timing.Group]int{}, scheduler: map[string]int{}, routes: map[string]bool{}, modes: map[string]bool{}}
}

func success(s string) bool {
	return s == "ok" || s == "running" || s == "closed" || s == "eligible" || s == "selected"
}

func (d *localData) add(r *trace, e timing.Event) {
	if e.Route == "direct" || e.Route == "env" {
		d.routes[e.Route] = true
	}
	if e.PollMode == "legacy" || e.PollMode == "adaptive" {
		d.modes[e.PollMode] = true
	}
	if e.Kind == "scheduler" {
		switch e.Op {
		case "sse.stale", "sse.covered", "probe.armed", "probe.merged", "state.regressed", "state.unknown_round":
			if e.Count > 0 {
				d.scheduler[e.Op] += e.Count
			}
		}
		return
	}
	if e.Game != "" && d.games[e.Game] == 0 {
		d.games[e.Game] = len(d.games) + 1
	}
	if e.Kind == "observe" {
		d.observations++
		return
	}
	if e.Kind == "notice" {
		d.notices++
		return
	}
	if e.Kind == "state" || e.Kind == "recovery" {
		d.state[timing.Group{Kind: e.Kind, Op: label(e.Op, []string{"state.full", "state.delta"}), Outcome: label(e.Outcome, stateOutcomes)}]++
		return
	}
	if e.Kind == "wake" {
		d.wakes[label(e.Op, wakeSources)]++
		if e.Op == "sse" && e.Count > 1 {
			d.coalesced += e.Count - 1
		}
		e.Outcome = "selected"
	}
	if e.Kind == "http" && e.Attempt > 1 {
		d.retryHTTP++
	}
	if e.Kind == "action" && e.Op == "pass" && e.Outcome == "ok" {
		if us, ok := e.US["wake_to_ack"]; ok && us >= 0 {
			d.slow = append(d.slow, slowPass{e: e, run: r.number, game: d.games[e.Game]})
			sort.SliceStable(d.slow, func(i, j int) bool { return d.slow[i].e.US["wake_to_ack"] > d.slow[j].e.US["wake_to_ack"] })
			d.slow = d.slow[:min(len(d.slow), 5)]
		}
	}
	e.Op, e.Outcome = label(e.Op, ops), label(e.Outcome, outcomes)
	us := make(map[string]int64, len(e.US))
	for k, v := range e.US {
		if slices.Contains(stages, k) && v >= 0 {
			us[k] = v
		}
	}
	e.US = us
	d.main.Add(e)
	if !success(e.Outcome) {
		status := e.Status
		if status < 100 || status > 599 {
			status = 0
		}
		code := timing.SafeCode(e.Code)
		if code == "" {
			code = "-"
		}
		d.errors[errorKey{e.Kind, e.Op, e.Outcome, code, status}]++
	}
	if e.Kind == "http" {
		e.Kind = "unknown"
		if e.Reused != nil {
			if *e.Reused {
				e.Kind = "reused"
			} else {
				e.Kind = "cold"
			}
		}
		d.net.Add(e)
	}
}

func paths(dir string) ([]string, error) {
	files, err := os.ReadDir(dir)
	if err != nil {
		return nil, errors.New("cannot read timing directory")
	}
	var all, preferred []string
	for _, f := range files {
		if !f.Type().IsRegular() || filepath.Ext(f.Name()) != ".jsonl" {
			continue
		}
		path := filepath.Join(dir, f.Name())
		all = append(all, path)
		if strings.HasPrefix(f.Name(), "trace-") {
			preferred = append(preferred, path)
		}
	}
	if len(preferred) > 0 {
		return preferred, nil
	}
	return all, nil
}

func readTrace(path string, n int, seen map[string]*trace, data *localData) *trace {
	r := &trace{number: n}
	f, err := os.Open(path)
	if err != nil {
		r.malformed = true
		return r
	}
	defer f.Close()
	s := bufio.NewScanner(f)
	s.Buffer(make([]byte, 4096), 1<<20)
	wakeAt := map[uint64]workerWake{}
	type stateEvidence struct {
		cycle uint64
		valid bool
	}
	lastFull := map[string]stateEvidence{}
	line := 0
	for s.Scan() {
		line++
		var v struct {
			timing.Event
			Seat *int   `json:"seat"`
			Mono *int64 `json:"mono_us"`
		}
		if json.Unmarshal(s.Bytes(), &v) != nil || v.Version != 1 || v.Run == "" || v.At.IsZero() || v.Mono == nil || *v.Mono < 0 || !slices.Contains(kinds, v.Kind) {
			r.malformed = true
			continue
		}
		e := v.Event
		e.MonoUS = *v.Mono
		e.Seat = -1
		if v.Seat != nil {
			e.Seat = *v.Seat
		}
		if r.run == "" {
			r.run = e.Run
			if prev := seen[r.run]; prev != nil {
				prev.duplicate, r.duplicate = true, true
			} else {
				seen[r.run] = r
			}
		}
		if e.Run != r.run || r.hasEnd {
			r.malformed = true
			continue
		}
		if e.Kind == "start" {
			if line != 1 || !r.start.IsZero() {
				r.malformed = true
				continue
			}
			r.start, r.originUS, r.host = e.At, e.MonoUS, e.Host
			continue
		}
		if r.start.IsZero() || (e.Host != "" && e.Host != r.host) {
			r.malformed = true
		}
		if !r.start.IsZero() {
			elapsed := e.At.Sub(r.start).Microseconds()
			mono := e.MonoUS - r.originUS
			if mono < 0 || elapsed < mono-clockToleranceUS || elapsed-clockToleranceUS > mono {
				r.unstable = true
			}
		}
		if e.Kind == "end" {
			r.hasEnd, r.end, r.dropped = true, e.At, e.Dropped
			continue
		}
		if seen[r.run] != r {
			continue
		} // A copied run must not double-weight local distributions.
		data.add(r, e)
		if e.Kind == "http" && e.Op == "state.full" {
			data.fullGET++
			if e.Conditional {
				data.conditional++
			}
			if e.Status == 304 {
				data.notModified++
			}
			if e.ResponseBodyBytes != nil && *e.ResponseBodyBytes >= 0 {
				data.bodies++
				data.responseBytes += *e.ResponseBodyBytes
			}
		}
		if e.Kind == "http" && e.Op == "ready" {
			r.ready = append(r.ready, e)
		}
		if e.Kind == "wake" && e.Cycle != 0 {
			_, duplicate := wakeAt[e.Cycle]
			wakeAt[e.Cycle] = workerWake{e.Game, e.At, e.MonoUS, duplicate}
		}
		if e.Kind == "state" && e.Op == "state.full" {
			lastFull[e.Game] = stateEvidence{e.Cycle, e.Outcome == "snapshot"}
		}
		if st, known := lastFull[e.Game]; e.Kind == "observe" && known && st.cycle == e.Cycle && !st.valid {
			// Some older workers emitted eligibility for a pending snapshot.
			// Keep the real action attempt, but never use this as opening evidence.
			continue
		}
		if e.Kind == "action" || e.Kind == "observe" {
			r.detail = append(r.detail, e)
		}
	}
	if s.Err() != nil || line == 0 {
		r.malformed = true
	}
	// Only the surviving top five can enter the final table. Discard the
	// per-file wake index once their exact originating selections are known.
	for i := range data.slow {
		p := &data.slow[i]
		if p.run != r.number {
			continue
		}
		root := p.e.RootCycle
		if root == 0 {
			root = p.e.Cycle
		}
		w, ok := wakeAt[root]
		if !ok || w.duplicate || w.game == "" || w.game != p.e.Game || w.at.After(p.e.SubmittedAt) || p.e.MonoUS < w.mono {
			continue
		}
		us := p.e.MonoUS - w.mono
		wall := p.e.At.Sub(w.at).Microseconds()
		if wall >= us-clockToleranceUS && wall-clockToleranceUS <= us {
			p.selectionUS = &us
		}
	}
	return r
}

// Write renders version 1 client traces. An absent replay is not an error:
// local monotonic stage measurements do not require server evidence.
func Write(w io.Writer, dir, replayPath string) error {
	return WriteWithOptions(w, dir, Options{ReplayPath: replayPath})
}

// Options selects replay evidence and optional observed window-budget output.
type Options struct {
	ReplayPath, ReplayDir, BudgetConfig, BudgetCSV string
}

// WriteWithOptions keeps the original trace and replay report, optionally aggregating
// multiple tables and deriving reproducible timing lower bounds from room rules.
func WriteWithOptions(w io.Writer, dir string, opt Options) error {
	if opt.ReplayPath != "" && opt.ReplayDir != "" || opt.BudgetCSV != "" && opt.BudgetConfig == "" {
		return errors.New("select one replay source; budget CSV requires a room config")
	}
	cfg, err := readBudgetConfig(opt.BudgetConfig)
	if err != nil {
		return err
	}
	files, err := paths(dir)
	if err != nil {
		return err
	}
	d := newLocal()
	seen := map[string]*trace{}
	var runs []*trace
	for i, path := range files {
		runs = append(runs, readTrace(path, i+1, seen, d))
	}
	out := bufio.NewWriter(w)
	localReport(out, runs, d)
	fmt.Fprintln(out, "\n## Cross-seat response timing")
	replays, err := loadReplays(opt)
	switch {
	case err != nil:
		fmt.Fprintln(out, "\nInvalid replay; no cross-seat timings were calculated.")
	case len(replays) == 0:
		fmt.Fprintln(out, "\nNo replay available. Explicit server passes and cross-seat latency cannot be verified.")
		if cfg != nil {
			err = errors.New("window budgets require replay evidence")
		}
	default:
		var rows []budgetRow
		covered := 0
		for _, rp := range replays {
			if d.games[rp.game] != 0 {
				covered++
			}
		}
		if cfg != nil {
			fmt.Fprintf(out, "\nTrace-only tables: %d; replay-only tables: %d.\n", len(d.games)-covered, len(replays)-covered)
		}
		for i, rp := range replays {
			if len(replays) > 1 {
				fmt.Fprintf(out, "\n### Table %d\n", i+1)
			}
			idx := indexTraces(rp, runs)
			crossReport(out, rp, idx)
			if cfg != nil {
				fmt.Fprintf(out, "\nTable %d unmapped local events: eligible observations %d; action attempts %d. These are events, not unique windows.\n", i+1, idx.unmappedObservations, idx.unmappedActions)
			}
			if cfg != nil {
				rows = append(rows, tableBudgets(i+1, rp, idx, runs, *cfg, covered == cfg.Tables && len(replays) == cfg.Tables && len(d.games) == cfg.Tables)...)
			}
		}
		if cfg != nil {
			windowReport(out, rows, runs, len(replays), cfg.Tables)
			if opt.BudgetCSV != "" {
				err = writeBudgetCSV(opt.BudgetCSV, rows)
			}
		}
	}
	if out.Flush() != nil {
		return errors.New("cannot write timing report")
	}
	return err
}

func localReport(w io.Writer, runs []*trace, d *localData) {
	var complete, missing, bad, dupes, unstable, unknown int
	var dropped uint64
	for _, r := range runs {
		if r.complete() {
			complete++
		}
		if !r.hasEnd {
			missing++
		}
		if r.malformed {
			bad++
		}
		if r.duplicate {
			dupes++
		}
		if r.unstable {
			unstable++
		}
		if r.host == "" {
			unknown++
		}
		dropped += r.dropped
	}
	fmt.Fprint(w, "# Communication timing report\n\n")
	fmt.Fprintf(w, "Trace files: %d; complete and lossless: %d; missing footer: %d; malformed files: %d; duplicate-run files: %d; reported dropped records: %d.\n\n", len(runs), complete, missing, bad, dupes, dropped)
	fmt.Fprintf(w, "Unstable clocks: %d; missing host tags: %d. Cross-seat comparisons require the same host and wall/monotonic agreement within %.0f ms of each process header.\n\n", unstable, unknown, float64(clockToleranceUS)/1000)
	fmt.Fprintf(w, "Detail coverage: %d table(s), %d eligible observations, %d notification watermarks, %d coalesced notifications, %d HTTP attempts numbered above one. Wakes: startup %d, SSE %d, timer %d, resync %d.\n\n", len(d.games), d.observations, d.notices, d.coalesced, d.retryHTTP, d.wakes["startup"], d.wakes["sse"], d.wakes["timer"], d.wakes["resync"])
	if len(d.routes)+len(d.modes)+len(d.scheduler) > 0 {
		names := func(m map[string]bool) string {
			var a []string
			for k := range m {
				a = append(a, k)
			}
			slices.Sort(a)
			if len(a) == 0 {
				return "not recorded"
			}
			return strings.Join(a, ", ")
		}
		fmt.Fprintf(w, "Routing: %s; polling: %s. Suppressed watermarks: stale %d, covered in flight %d. Window hints armed %d, merged with ordinary reads %d; boundary checks %d, second checks %d, reconnect wakes %d. Hints schedule reads only.\n\n", names(d.routes), names(d.modes), d.scheduler["sse.stale"], d.scheduler["sse.covered"], d.scheduler["probe.armed"], d.scheduler["probe.merged"], d.wakes["phase_probe"], d.wakes["phase_retry"], d.wakes["reconnect"])
		fmt.Fprintf(w, "State anomalies: regressed %d, unknown round %d.\n\n", d.scheduler["state.regressed"], d.scheduler["state.unknown_round"])
	}
	if d.fullGET > 0 {
		body := "N/A"
		if d.bodies > 0 {
			body = fmt.Sprint(d.responseBytes)
		}
		fmt.Fprintf(w, "Full-state requests: %d; conditional requests: %d; HTTP 304: %d; measured response-body bytes before decompression: %s (%d/%d requests instrumented). Bytes exclude headers and TLS.\n\n", d.fullGET, d.conditional, d.notModified, body, d.bodies, d.fullGET)
	}
	if len(d.state) != 0 {
		fmt.Fprint(w, "| Semantic record | Operation | Outcome | Count |\n|---|---|---|---:|\n")
		var lines []string
		for g, n := range d.state {
			lines = append(lines, fmt.Sprintf("| %s | %s | %s | %d |", g.Kind, g.Op, g.Outcome, n))
		}
		slices.Sort(lines)
		for _, line := range lines {
			fmt.Fprintln(w, line)
		}
		fmt.Fprintln(w)
	}
	fmt.Fprintln(w, "Local distributions use available records once per run, even when partial. Units: ms. Percentiles are approximate (logarithmic buckets); maxima are exact to microseconds. P99 is shown only for n >= 100. A dash means not observed, not zero.")
	fmt.Fprint(w, "\n## Local stage distributions\n\nSuccessful/completed outcomes. HTTP total includes observed request phases; do not sum it with its components. TTFB includes network and server waiting, not pure handler time.\n\n")
	metricTable(w, d.main, func(g timing.Group) bool { return success(g.Outcome) }, "Kind")
	fmt.Fprint(w, "\n## Other outcomes and errors\n\n")
	ks := make([]errorKey, 0, len(d.errors))
	for k := range d.errors {
		ks = append(ks, k)
	}
	sort.Slice(ks, func(i, j int) bool {
		a, b := ks[i], ks[j]
		if a.kind != b.kind {
			return a.kind < b.kind
		}
		if a.op != b.op {
			return a.op < b.op
		}
		if a.result != b.result {
			return a.result < b.result
		}
		if a.status != b.status {
			return a.status < b.status
		}
		return a.code < b.code
	})
	if len(ks) == 0 {
		fmt.Fprintln(w, "None recorded.")
	} else {
		fmt.Fprint(w, "| Kind | Operation | Outcome | HTTP status | API code | Count |\n|---|---|---|---:|---|---:|\n")
		for _, k := range ks {
			status := "-"
			if k.status != 0 {
				status = fmt.Sprint(k.status)
			}
			fmt.Fprintf(w, "| %s | %s | %s | %s | %s | %d |\n", k.kind, k.op, k.result, status, k.code, d.errors[k])
		}
		fmt.Fprintln(w)
		metricTable(w, d.main, func(g timing.Group) bool { return !success(g.Outcome) }, "Kind")
	}
	fmt.Fprint(w, "\n## Cold vs reused\n\nHTTP by connection acquisition; unknown means no unambiguous transport hook. Absent DNS/TCP/TLS samples are not zero. Compare the same operation and outcome.\n\n")
	metricTable(w, d.net, func(timing.Group) bool { return true }, "Connection")
	fmt.Fprint(w, "\n## Five slowest successful passes\n\nThe first buffered notice (possibly a stale initial SSE frame) can precede an actionable state. wake_to_ack starts at the first notice or recorded timer/startup/resync wake, not at server window opening. worker_selected_to_ack starts at the exact root-cycle worker selection, using its same-process monotonic stamp. Neither interval measures the server deadline. Explicit retries can include prior action time and the wait between cycles. Run and table numbers are report-local. Times are milliseconds.\n\n")
	fmt.Fprint(w, "| Run | Table | Cycle | Root cycle | Previous cycle | Round | Seat | Phase | Snapshot seq | Wake | buffered notices | first seq | last seq | wake_to_ack | worker_selected_to_ack |")
	for _, k := range passStages {
		fmt.Fprintf(w, " %s |", k)
	}
	fmt.Fprint(w, " Effective read source |\n|---:|---:|---:|---:|---:|---:|---:|---|---:|---|", strings.Repeat("---:|", 5+len(passStages)), "---|\n")
	for _, p := range d.slow {
		e := p.e
		first, last, selected := "-", "-", "-"
		if e.Count > 0 {
			first, last = fmt.Sprint(e.FirstSeq), fmt.Sprint(e.LastSeq)
		}
		if p.selectionUS != nil {
			selected = fmt.Sprintf("%.3f", ms(*p.selectionUS))
		}
		fmt.Fprintf(w, "| %d | %d | %d | %s | %s | %d | %d | %s | %d | %s | %d | %s | %s | %.3f | %s |", p.run, p.game, e.Cycle, optionalCycle(e.RootCycle), optionalCycle(e.PreviousCycle), e.Round, e.Seat, safePhase(e.Phase), e.Seq, label(e.Source, wakeSources), e.Count, first, last, ms(e.US["wake_to_ack"]), selected)
		for _, k := range passStages {
			if us, ok := e.US[k]; ok && us >= 0 {
				fmt.Fprintf(w, " %.3f |", ms(us))
			} else {
				fmt.Fprint(w, " - |")
			}
		}
		effective := "-"
		if e.EffectiveSource != "" {
			effective = label(e.EffectiveSource, wakeSources)
		}
		fmt.Fprintf(w, " %s |\n", effective)
	}
	if len(d.slow) == 0 {
		fmt.Fprintln(w, "\nNo qualifying passes.")
	}
}

func optionalCycle(n uint64) string {
	if n == 0 {
		return "-"
	}
	return fmt.Sprint(n)
}

func ms(us int64) float64       { return float64(us) / 1000 }
func safePhase(s string) string { return label(s, []string{"draw", "response_chi", "response_peng"}) }
func quantiles(s *timing.Stats) string {
	p99 := "-"
	if s.N >= 100 {
		p99 = fmt.Sprintf("%.3f", ms(s.Quantile(99)))
	}
	return fmt.Sprintf("%d | %.3f | %.3f | %s | %.3f |", s.N, ms(s.Quantile(50)), ms(s.Quantile(95)), p99, ms(s.Max))
}
func metricTable(w io.Writer, s timing.Summary, include func(timing.Group) bool, first string) {
	var keys []timing.Group
	for k := range s {
		if include(k) {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := keys[i], keys[j]
		if a.Kind != b.Kind {
			return a.Kind < b.Kind
		}
		if a.Op != b.Op {
			return a.Op < b.Op
		}
		return a.Outcome < b.Outcome
	})
	if len(keys) == 0 {
		fmt.Fprintln(w, "No samples.")
		return
	}
	fmt.Fprintf(w, "| %s | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |\n|---|---|---|---|---:|---:|---:|---:|---:|\n", first)
	for _, k := range keys {
		row := s[k]
		var names []string
		for n := range row.Stages {
			names = append(names, n)
		}
		slices.Sort(names)
		if len(names) == 0 {
			fmt.Fprintf(w, "| %s | %s | %s | (events only) | %d | - | - | - | - |\n", k.Kind, k.Op, k.Outcome, row.N)
		}
		for _, n := range names {
			fmt.Fprintf(w, "| %s | %s | %s | %s | %s\n", k.Kind, k.Op, k.Outcome, n, quantiles(row.Stages[n]))
		}
	}
}
