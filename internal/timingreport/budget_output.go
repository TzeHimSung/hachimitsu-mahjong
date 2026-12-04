package timingreport

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

func budgetDistribution(values []int64) string {
	if len(values) == 0 {
		return "0 | - | - | - | - | -"
	}
	v := slices.Clone(values)
	slices.Sort(v)
	q := func(p int) string {
		if len(v) < 20 {
			return "-"
		}
		return fmt.Sprintf("%.3f", ms(v[(len(v)*p+99)/100-1]))
	}
	return fmt.Sprintf("%d | %.3f | %s | %s | %s | %.3f", len(v), ms(v[0]), q(5), q(50), q(95), ms(v[len(v)-1]))
}

func windowReport(w io.Writer, rows []budgetRow, runs []*trace, tables, expected int) {
	fmt.Fprint(w, "\n## Observed window budgets (live lower bounds)\n\n")
	fmt.Fprintf(w, "Replay tables: %d/%d configured. Rows pool individual opportunities, not table percentiles. The server deadline is not observed. Room-configured timers and replay-verified causal anchors give a lower bound at the first eligible snapshot. Compute subtracts that submission's full measured POST RTT, not half an RTT. Negative bounds do not prove a timeout. Missing evidence is N/A, not zero. No bound predicts the next request.\n\n", tables, expected)
	fmt.Fprint(w, "| Observed window | Remaining metric (ms) | n | Min | P5 | P50 | P95 | Max |\n|---|---|---:|---:|---:|---:|---:|---:|\n")
	for _, p := range []string{"dealer_opening", "draw", "response_peng", "response_chi"} {
		var snapshot, compute []int64
		for _, r := range rows {
			if r.phase != p {
				continue
			}
			if r.left != nil {
				snapshot = append(snapshot, *r.left)
			}
			if r.compute != nil {
				compute = append(compute, *r.compute)
			}
		}
		fmt.Fprintf(w, "| %s | snapshot lower bound | %s |\n| %s | compute lower bound | %s |\n", p, budgetDistribution(snapshot), p, budgetDistribution(compute))
	}
	fmt.Fprint(w, "\nPercentiles use nearest rank, per opportunity. For n < 20 only the observed range is shown. Unknown windows never observed by a client and not identifiable from the replay cannot be counted as successful or missed. Response timer events are not missed actions.\n\n")
	outcomes := map[string]int{}
	reasons := map[string]int{}
	uncertain, unpaired, notSubmitted, auto := 0, 0, 0, 0
	for _, r := range rows {
		outcomes[r.kind+" / "+r.result]++
		if r.reason != "" {
			reasons[r.reason]++
		}
		if r.result == "unpaired" {
			unpaired++
		}
		if r.noSubmit {
			notSubmitted++
		}
		if r.result == "auto_discard" {
			auto++
		}
	}
	var dropped uint64
	complete := 0
	for _, r := range runs {
		dropped += r.dropped
		if r.complete() {
			complete++
		}
		if r.duplicate {
			continue
		}
		for _, e := range r.detail {
			if e.Kind == "action" && (e.Outcome == "uncertain" || e.Outcome == "uncertain_timeout" || e.Outcome == "canceled") {
				uncertain++
			}
		}
	}
	fmt.Fprintf(w, "Observed without submit: %d; confirmed auto-discards: %d; uncertain/canceled action attempts: %d; unpaired evidence rows: %d; complete trace files: %d/%d; dropped trace records: %d. Replay events and unjoined local observations are separate populations, not an inferred total number of windows.\n\n", notSubmitted, auto, uncertain, unpaired, complete, len(runs), dropped)
	for _, g := range []struct {
		name string
		m    map[string]int
	}{{"Evidence rows", outcomes}, {"Budget exclusions", reasons}} {
		var keys []string
		for k := range g.m {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		if len(keys) == 0 {
			continue
		}
		fmt.Fprintf(w, "| %s | Count |\n|---|---:|\n", g.name)
		for _, k := range keys {
			fmt.Fprintf(w, "| %s | %d |\n", k, g.m[k])
		}
		fmt.Fprintln(w)
	}
}

func writeBudgetCSV(path string, rows []budgetRow) (err error) {
	if !strings.EqualFold(filepath.Ext(path), ".csv") {
		return errors.New("budget CSV path must end in .csv")
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return errors.New("cannot create budget CSV; select a new output path")
	}
	defer func() {
		if e := f.Close(); e != nil && err == nil {
			err = errors.New("cannot close budget CSV")
		}
		if err != nil {
			_ = os.Remove(path)
		}
	}()
	c := csv.NewWriter(f)
	toMS := func(p *int64) string {
		if p == nil {
			return "N/A"
		}
		return fmt.Sprintf("%.3f", ms(*p))
	}
	seq := func(n int64) string {
		if n < 0 {
			return "N/A"
		}
		return strconv.FormatInt(n, 10)
	}
	if err = c.Write([]string{"table", "round", "seat", "evidence", "phase", "server_seq", "snapshot_seq", "cycle", "outcome", "observed_without_submit", "exclusion", "anchor", "anchor_discard_seq", "nominal_ms", "detection_upper_ms", "snapshot_remaining_lower_ms", "measured_post_to_ack_ms", "compute_budget_lower_ms"}); err != nil {
		return errors.New("cannot write budget CSV")
	}
	for _, r := range rows {
		err = c.Write([]string{strconv.Itoa(r.table), strconv.Itoa(r.round), strconv.Itoa(r.seat), r.kind, r.phase, seq(r.server), seq(r.snapshot), optionalCycle(r.cycle), r.result, strconv.FormatBool(r.noSubmit), r.reason, r.anchor, seq(r.anchorSeq), toMS(r.nominal), toMS(r.delay), toMS(r.left), toMS(r.post), toMS(r.compute)})
		if err != nil {
			return errors.New("cannot write budget CSV")
		}
	}
	c.Flush()
	if c.Error() != nil {
		return errors.New("cannot flush budget CSV")
	}
	return nil
}
