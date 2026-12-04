// Command studysummary pools individual windows and evaluates the paired local cache gate.
package main

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
)

const na = "N/A"

func milli(v int64) float64                  { return float64(v) / 1000 }
func fmtMS(v int64) string                   { return strconv.FormatFloat(milli(v), 'f', 3, 64) }
func quantile(sorted []int64, pct int) int64 { return sorted[(len(sorted)*pct+99)/100-1] }

type phaseGate struct {
	Phase       string   `json:"phase"`
	Statistic   string   `json:"statistic"`
	OffN        int      `json:"off_n"`
	ETagN       int      `json:"etag_n"`
	OffMS       *float64 `json:"off_ms"`
	ETagMS      *float64 `json:"etag_ms"`
	AllowanceMS *float64 `json:"allowance_ms"`
	Pass        bool     `json:"pass"`
}
type gateProfile struct {
	Tables          int         `json:"tables"`
	Status          string      `json:"status"`
	AssignedWindows int         `json:"assigned_windows"`
	KeysMatch       bool        `json:"keys_match"`
	OutcomesMatch   bool        `json:"outcomes_match"`
	CompleteRuns    bool        `json:"complete_runs"`
	BodiesReduced   bool        `json:"bodies_reduced"`
	RateWithinLimit bool        `json:"rate_within_limit"`
	Real304         bool        `json:"saw_304"`
	OffBodyBytes    *int64      `json:"off_body_bytes"`
	ETagBodyBytes   *int64      `json:"etag_body_bytes"`
	OffPeak         *int        `json:"off_max_admissions_1s"`
	ETagPeak        *int        `json:"etag_max_admissions_1s"`
	Phases          []phaseGate `json:"windows"`
}
type gateResult struct {
	Status   string        `json:"status"`
	Eligible bool          `json:"eligible_for_private_etag"`
	Profiles []gateProfile `json:"local_profiles"`
}

func checkGate(a, b *profile) gateProfile {
	r := gateProfile{Tables: a.tables, Status: "not_measured"}
	if a.status != "measured" || b.status != "measured" {
		return r
	}
	r.Status = "fail"
	r.AssignedWindows = a.cfg.Expected
	r.OffBodyBytes, r.ETagBodyBytes = &a.cfg.Body, &b.cfg.Body
	r.OffPeak, r.ETagPeak = &a.trace.peak, &b.trace.peak
	r.KeysMatch = len(a.keys) == len(b.keys) && len(a.keys) == a.cfg.Expected && a.cfg.Expected == b.cfg.Expected && a.cfg.RTT == b.cfg.RTT
	if r.KeysMatch {
		for k, x := range a.keys {
			if y, ok := b.keys[k]; !ok || x.phase != y.phase {
				r.KeysMatch = false
				break
			}
		}
	}
	r.OutcomesMatch = r.KeysMatch && maps.Equal(a.keys, b.keys)
	clean := func(p *profile) bool {
		return p.duplicates == 0 && p.badRows == 0 && p.matched == p.cfg.Expected && p.rows == p.cfg.Expected && p.cfg.Unmatched == 0 && p.cfg.Rejected == 0 && p.cfg.Dropped == 0 &&
			p.trace.files == 1 && p.trace.complete == p.trace.files && p.trace.dropped == 0 && p.trace.admissions == p.cfg.HTTP && !p.trace.badClock
	}
	r.CompleteRuns = clean(a) && clean(b)
	r.RateWithinLimit = a.trace.admissions > 0 && b.trace.admissions > 0 && a.trace.peak <= 15 && b.trace.peak <= 15
	r.BodiesReduced = b.cfg.Body < a.cfg.Body
	r.Real304 = b.cfg.Hits > 0
	all := true
	for _, phase := range phases {
		k := metric{phase, "open_to_accept_ms"}
		off, on := slices.Clone(a.series[k]), slices.Clone(b.series[k])
		slices.Sort(off)
		slices.Sort(on)
		m := phaseGate{Phase: phase, OffN: len(off), ETagN: len(on), Statistic: "max"}
		if len(off) >= 20 && len(on) >= 20 {
			m.Statistic = "p95"
		}
		if len(off) > 0 && len(on) > 0 {
			x, y := off[len(off)-1], on[len(on)-1]
			if m.Statistic == "p95" {
				x, y = quantile(off, 95), quantile(on, 95)
			}
			tol := max(10.0, float64(x)/10_000)
			xm, ym := milli(x), milli(y)
			m.OffMS, m.ETagMS, m.AllowanceMS = &xm, &ym, &tol
			m.Pass = len(off) == len(on) && y >= 0 && x >= 0 && (y-x <= 10_000 || (y-x)*10 <= x)
		}
		all = all && m.Pass
		r.Phases = append(r.Phases, m)
	}
	if all && r.KeysMatch && r.OutcomesMatch && r.CompleteRuns && r.BodiesReduced && r.RateWithinLimit && r.Real304 {
		r.Status = "pass"
	}
	return r
}

func distributions(out io.Writer, profiles []*profile) error {
	w := csv.NewWriter(out)
	if err := w.Write([]string{"environment", "tables", "arm", "phase", "metric", "status", "n", "min_ms", "p5_ms", "p50_ms", "p95_ms", "max_ms"}); err != nil {
		return err
	}
	for _, p := range profiles {
		metrics := localMetrics
		if p.env == "private" {
			metrics = liveMetrics
		}
		for _, phase := range phases {
			for _, m := range metrics {
				status := p.status
				count, low, high, p5, p50, p95 := na, na, na, na, na, na
				if status == "measured" {
					v := slices.Clone(p.series[metric{phase, m}])
					slices.Sort(v)
					count = strconv.Itoa(len(v))
					if len(v) == 0 {
						status = "no_qualified_samples"
					} else {
						low, high = fmtMS(v[0]), fmtMS(v[len(v)-1])
					}
					if len(v) >= 20 {
						p5, p50, p95 = fmtMS(quantile(v, 5)), fmtMS(quantile(v, 50)), fmtMS(quantile(v, 95))
					}
				}
				if err := w.Write([]string{p.env, strconv.Itoa(p.tables), p.arm, phase, m, status, count, low, p5, p50, p95, high}); err != nil {
					return err
				}
			}
		}
	}
	w.Flush()
	return w.Error()
}
func quality(out io.Writer, profiles []*profile) error {
	w := csv.NewWriter(out)
	fields := []string{"expected_opportunities", "input_evidence_rows", "matched_budget_rows", "unmatched_fixture", "rejected_or_duplicate", "duplicate_assigned_keys", "invalid_assigned_rows", "observed_without_submit", "auto_discards", "unpaired_evidence", "unanchored_discard_timeouts", "response_timers", "uncertain_or_canceled_attempts", "action_attempts", "action_acks", "trace_files", "complete_traces", "known_hosts", "trace_unstable_clock", "trace_dropped", "manifest_dropped", "actual_admissions", "gate_waits_excluded", "accepted_gate_peak_1s", "fixture_reported_peak_1s", "state_http_reads", "conditional_reads", "state_304", "state_body_bytes", "byte_samples"}
	fields = append(fields, exclusionFields...)
	if err := w.Write(append([]string{"environment", "tables", "arm", "status"}, fields...)); err != nil {
		return err
	}
	for _, p := range profiles {
		if p.status == "measured" {
			p.quality["input_evidence_rows"] = int64(p.rows)
			p.quality["matched_budget_rows"] = int64(p.matched)
			if p.env == "local" {
				p.quality["duplicate_assigned_keys"] = int64(p.duplicates)
				p.quality["invalid_assigned_rows"] = int64(p.badRows)
			}
		}
		row := []string{p.env, strconv.Itoa(p.tables), p.arm, p.status}
		for _, f := range fields {
			v := na
			if n, ok := p.quality[f]; ok {
				v = strconv.FormatInt(n, 10)
			}
			row = append(row, v)
		}
		if e := w.Write(row); e != nil {
			return e
		}
	}
	w.Flush()
	return w.Error()
}
func generated(dir, name string, write func(io.Writer) error) error {
	f, err := os.CreateTemp(dir, ".aggregate-*.tmp")
	if err != nil {
		return errors.New("cannot create aggregate file")
	}
	defer os.Remove(f.Name())
	if err := write(f); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return errors.New("cannot finish aggregate file")
	}
	if err = os.Rename(f.Name(), filepath.Join(dir, name)); err != nil {
		return errors.New("cannot publish aggregate file")
	}
	return nil
}
func summarize(local, private, historical, out string) (gateResult, error) {
	res := gateResult{Status: "pass"}
	var profiles []*profile
	for _, n := range []int{1, 10} {
		arms := map[string]*profile{}
		for _, s := range []string{"baseline", "off", "etag"} {
			p, err := readLocal(local, s, n)
			if err != nil {
				return res, fmt.Errorf("local %s/%d: %w", s, n, err)
			}
			profiles = append(profiles, p)
			arms[s] = p
		}
		g := checkGate(arms["off"], arms["etag"])
		res.Profiles = append(res.Profiles, g)
		if g.Status == "fail" {
			res.Status = "fail"
		} else if g.Status == "not_measured" && res.Status == "pass" {
			res.Status = "not_measured"
		}
		for _, s := range []string{"baseline", "candidate"} {
			p, err := readPrivate(private, s, n, historical)
			if err != nil {
				return res, fmt.Errorf("private %s/%d: %w", s, n, err)
			}
			profiles = append(profiles, p)
		}
	}
	res.Eligible = res.Status == "pass"
	if err := os.MkdirAll(out, 0700); err != nil {
		return res, errors.New("cannot make aggregate output directory")
	}
	if err := generated(out, "distributions.csv", func(w io.Writer) error { return distributions(w, profiles) }); err != nil {
		return res, err
	}
	if err := generated(out, "quality.csv", func(w io.Writer) error { return quality(w, profiles) }); err != nil {
		return res, err
	}
	err := generated(out, "etag-gate.json", func(w io.Writer) error { e := json.NewEncoder(w); e.SetIndent("", "  "); return e.Encode(res) })
	return res, err
}
func main() {
	local := flag.String("local", "logs/window-acceptance", "local profile root")
	private := flag.String("private", "logs/private-acceptance", "private profile root")
	historic := flag.String("historical", "", "previous single-table budget CSV")
	out := flag.String("out", "", "directory for the three anonymous summaries")
	required := flag.Bool("require-pass", false, "return failure unless paired local ETag criteria pass")
	flag.Parse()
	if *out == "" || flag.NArg() != 0 {
		flag.Usage()
		os.Exit(2)
	}
	g, err := summarize(*local, *private, *historic, *out)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("Local ETag gate:", g.Status)
	if *required && !g.Eligible {
		os.Exit(1)
	}
}
