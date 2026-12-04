package timingreport

import (
	"encoding/json"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"
)

type budgetConfig struct {
	Tables  int   `json:"tables"`
	Fresh   bool  `json:"fresh_private"`
	Peng    int64 `json:"peng_timeout_sec"`
	Chi     int64 `json:"chi_timeout_sec"`
	Discard int64 `json:"discard_timeout_sec"`
}

func readBudgetConfig(path string) (*budgetConfig, error) {
	if path == "" {
		return nil, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, errors.New("cannot open budget config")
	}
	defer f.Close()
	var cfg budgetConfig
	d := json.NewDecoder(f)
	d.DisallowUnknownFields()
	if d.Decode(&cfg) != nil || d.Decode(new(json.RawMessage)) != io.EOF || cfg.Tables < 1 || cfg.Tables > 16 {
		return nil, errors.New("invalid room budget config")
	}
	available := int64(math.MaxInt64) / int64(time.Second)
	for _, sec := range []int64{cfg.Peng, cfg.Chi, cfg.Discard} {
		if sec < 1 || sec > available {
			return nil, errors.New("room timers must be positive and representable")
		}
		available -= sec
	}
	return &cfg, nil
}

func loadReplays(opt Options) ([]*replayIndex, error) {
	if opt.ReplayDir == "" {
		r, err := loadReplay(opt.ReplayPath)
		if err != nil || r == nil {
			return nil, err
		}
		return []*replayIndex{r}, nil
	}
	files, err := os.ReadDir(opt.ReplayDir)
	if err != nil {
		return nil, errors.New("cannot read replay directory")
	}
	var replays []*replayIndex
	seen := map[string]bool{}
	for _, f := range files {
		if !f.Type().IsRegular() || filepath.Ext(f.Name()) != ".json" {
			continue
		}
		r, err := loadReplay(filepath.Join(opt.ReplayDir, f.Name()))
		if err != nil || r == nil {
			return nil, errors.New("invalid replay in replay directory")
		}
		if seen[r.game] {
			return nil, errors.New("duplicate game in replay directory")
		}
		seen[r.game] = true
		replays = append(replays, r)
	}
	if len(replays) == 0 {
		return nil, errors.New("no replay JSON files in replay directory")
	}
	return replays, nil
}

type budgetAnchor struct {
	at   time.Time
	kind string
	seq  int64
}
type budgetRow struct {
	noSubmit                            bool
	table, round, seat                  int
	server, snapshot, anchorSeq         int64
	cycle                               uint64
	kind, phase, result, reason, anchor string
	nominal, delay, left, post, compute *int64
}

func number(v int64) *int64 { return &v }

func (idx *joinIndex) validInput(t *trial) string {
	if !t.run.complete() {
		return "incomplete trace"
	}
	if t.run.unstable {
		return "unstable wall clock"
	}
	if t.run.host == "" {
		return "different or unknown host"
	}
	if !validSeat(t.e.Seat) || idx.owners[t.e.Seat] != 1 || idx.multipleSeats[t.run] {
		return "ambiguous seat ownership"
	}
	return ""
}

func (idx *joinIndex) discardTrial(w *window) (*trial, string) {
	switch {
	case w.auto:
		return nil, "server auto-discard"
	case w.unsafe || w.round.invalid:
		return nil, "replay gap or invalid sequence"
	case len(idx.actor[w]) > 1:
		return nil, "ambiguous discard"
	case len(idx.actor[w]) == 0:
		return nil, "no acknowledged discard"
	}
	t := idx.actor[w][0]
	if t.e.Outcome != "ok" || w.seq > t.high {
		return nil, "no acknowledged discard"
	}
	if why := idx.validInput(t); why != "" {
		return nil, why
	}
	if why := checkSubmission(t); why != "" {
		return nil, why
	}
	return t, ""
}

// A ready retry might be later than actual opening. The first request from
// each of the four distinct fresh-room seats is the safe earlier endpoint.
func (idx *joinIndex) readyAnchor(runs []*trace, fresh bool) budgetAnchor {
	if !fresh || len(runs) != 4 || len(idx.seats) != 4 {
		return budgetAnchor{}
	}
	host := ""
	var last time.Time
	for _, r := range runs {
		seat, seen := idx.seats[r]
		if !seen || idx.owners[seat] != 1 || idx.multipleSeats[r] || !r.complete() || r.unstable || r.host == "" || host != "" && r.host != host {
			return budgetAnchor{}
		}
		host = r.host
		var first time.Time
		ack := false
		for _, e := range r.ready {
			if e.Method != "POST" {
				continue
			}
			ack = ack || e.Outcome == "ok" && e.Status >= 200 && e.Status < 300
			if e.Attempt != 1 {
				continue
			}
			us, ok := e.US["total"]
			if !ok || us < 0 || us >= math.MaxInt64/int64(time.Microsecond) || !first.IsZero() || e.At.After(r.end) {
				return budgetAnchor{}
			}
			// The duration was rounded down to microseconds by the recorder.
			first = e.At.Add(-time.Duration(us+1) * time.Microsecond)
			if first.Before(r.start.Add(-time.Microsecond)) {
				return budgetAnchor{}
			}
			if first.Before(r.start) {
				first = r.start
			}
		}
		if first.IsZero() || !ack {
			return budgetAnchor{}
		}
		if first.After(last) {
			last = first
		}
	}
	return budgetAnchor{at: last, kind: "last_first_ready_request", seq: -1}
}

type phaseKey struct {
	w     *window
	phase string
}
type phaseEvidence map[phaseKey]*trial

func (idx *joinIndex) evidence() phaseEvidence {
	proof := phaseEvidence{}
	for s, obs := range idx.observations {
		if !response(s.phase) || s.seat == s.w.seat {
			continue
		}
		a, why := idx.discardTrial(s.w)
		if why != "" {
			continue
		}
		for _, o := range obs {
			if idx.validInput(o) != "" || o.run.host != a.run.host || o.e.At.Before(a.e.SubmittedAt) || o.e.At.Before(o.run.start) || o.e.At.After(o.run.end) {
				continue
			}
			k := phaseKey{s.w, s.phase}
			if p := proof[k]; p == nil || o.e.At.Before(p.e.At) || o.e.At.Equal(p.e.At) && o.e.Seq < p.e.Seq {
				proof[k] = o
			}
		}
	}
	return proof
}

func (idx *joinIndex) opening(s slot, obs *trial, cfg budgetConfig, ready budgetAnchor, proof phaseEvidence) (budgetAnchor, string) {
	w := s.w
	if s.phase == "draw" {
		if _, ok := w.round.at[0]; ok && w.round.no == 1 && w.seq == 1 && w.draw == nil {
			if !ready.at.IsZero() {
				return ready, ""
			}
			return budgetAnchor{}, "fresh four-seat ready chain not established"
		}
		d := w.draw
		if d == nil || d.previous == nil || !w.round.continuous(d.previous.seq, w.seq) || d.seq > obs.e.Seq {
			return budgetAnchor{}, "ordinary draw lacks continuous previous discard"
		}
		w = d.previous
	}
	a, why := idx.discardTrial(w)
	if why != "" {
		return budgetAnchor{}, why
	}
	if a.run.host != obs.run.host {
		return budgetAnchor{}, "different or unknown host"
	}
	anchor := budgetAnchor{a.e.SubmittedAt, "discard_submit", w.seq}
	if s.phase == "response_peng" {
		return anchor, ""
	}
	peng := proof[phaseKey{w, "response_peng"}]
	if peng == nil || peng.e.Seq > obs.e.Seq || peng.e.At.After(obs.e.At) {
		return budgetAnchor{}, "preceding peng phase not established"
	}
	anchor.at = anchor.at.Add(time.Duration(cfg.Peng) * time.Second)
	anchor.kind = "discard_plus_peng_window"
	if s.phase == "response_chi" {
		return anchor, ""
	}
	chi := proof[phaseKey{w, "response_chi"}]
	if chi == nil || chi.e.Seq < peng.e.Seq || chi.e.Seq > s.w.draw.seq || chi.e.At.Before(peng.e.At) || chi.e.At.Before(anchor.at) || chi.e.At.After(obs.e.At) {
		return budgetAnchor{}, "preceding chi phase not established"
	}
	anchor.at = anchor.at.Add(time.Duration(cfg.Chi) * time.Second)
	anchor.kind = "previous_discard_plus_both_windows"
	return anchor, ""
}

func (idx *joinIndex) firstEligible(s slot, t *trial) (*trial, string) {
	var first *trial
	nCycle := 0
	for _, o := range idx.observations[s] {
		if idx.validInput(o) != "" || o.e.At.Before(o.run.start) || o.e.At.After(o.run.end) {
			continue
		}
		if t != nil {
			if o.run != t.run || o.e.Cycle > t.e.Cycle || o.e.Seq > t.e.Seq || o.e.At.After(t.e.SubmittedAt) {
				continue
			}
			if o.e.Cycle == t.e.Cycle && o.e.Seq == t.e.Seq {
				nCycle++
			}
		}
		if first == nil || o.e.At.Before(first.e.At) {
			first = o
		}
	}
	if first == nil || t != nil && nCycle != 1 {
		return nil, "missing or ambiguous eligible observation"
	}
	return first, ""
}

func (idx *joinIndex) measureRow(row *budgetRow, s slot, t *trial, obs *trial, cfg budgetConfig, ready budgetAnchor, proof phaseEvidence) {
	sec := cfg.Discard
	if s.phase == "response_peng" {
		sec = cfg.Peng
	} else if s.phase == "response_chi" {
		sec = cfg.Chi
	}
	row.nominal = number(sec * 1_000_000)
	row.snapshot, row.cycle = obs.e.Seq, obs.e.Cycle
	anchor, why := idx.opening(s, obs, cfg, ready, proof)
	if why == "" && anchor.at.After(obs.e.At) {
		why = "anchor later than observation"
	}
	if why != "" {
		row.reason = why
		return
	}
	row.anchor, row.anchorSeq = anchor.kind, anchor.seq
	delay := obs.e.At.Sub(anchor.at).Microseconds()
	row.delay, row.left = number(delay), number(*row.nominal-delay)
	if t == nil {
		return
	}
	if len(idx.attempts[s]) != 1 || t.e.Attempt > 1 {
		row.reason = "retry or multiple submissions; standalone RTT is incomplete"
		return
	}
	post, ok := t.e.US["action"]
	if !ok || post < 0 {
		row.reason = "missing measured action RTT"
		return
	}
	row.post, row.compute = number(post), number(*row.left-post)
}

func slotOutcome(attempts []*trial) string {
	if len(attempts) == 0 {
		return "observed_no_submit"
	}
	for _, t := range attempts {
		if t.e.Outcome == "uncertain" || t.e.Outcome == "uncertain_timeout" || t.e.Outcome == "canceled" {
			return "uncertain"
		}
	}
	for _, t := range attempts {
		if t.e.Outcome == "ok" {
			return "unpaired"
		}
	}
	return "not_acknowledged"
}

func tableBudgets(table int, rp *replayIndex, idx *joinIndex, runs []*trace, cfg budgetConfig, whole bool) []budgetRow {
	ready := idx.readyAnchor(runs, whole && cfg.Fresh)
	proof := idx.evidence()
	seen := map[slot]bool{}
	var out []budgetRow
	base := func(kind, phase string, round, seat int, seq int64) budgetRow {
		return budgetRow{table: table, kind: kind, phase: phase, round: round, seat: seat, server: seq, snapshot: -1, anchorSeq: -1}
	}
	for _, r := range rp.rounds {
		for _, w := range r.windows {
			s := slot{w, w.seat, "draw"}
			seen[s] = true
			phase := "draw"
			if _, ok := r.at[0]; ok && r.no == 1 && w.seq == 1 && w.draw == nil {
				phase = "dealer_opening"
			}
			row := base("replay_discard", phase, r.no, w.seat, w.seq)
			t, why := idx.discardTrial(w)
			if why != "" {
				row.result, row.reason = "unpaired", why
				if len(idx.observations[s]) > 0 && !r.invalid && !w.unsafe {
					row.result = slotOutcome(idx.attempts[s])
					row.noSubmit = len(idx.attempts[s]) == 0
					if obs, msg := idx.firstEligible(s, nil); msg == "" {
						idx.measureRow(&row, s, nil, obs, cfg, ready, proof)
					}
				}
				if w.auto {
					row.result = "auto_discard"
				}
			} else if obs, err := idx.firstEligible(s, t); err != "" {
				row.result, row.reason = "unpaired", err
			} else {
				row.result = "acknowledged"
				idx.measureRow(&row, s, t, obs, cfg, ready, proof)
			}
			out = append(out, row)
		}
	}
	for _, p := range rp.passes {
		row := base("replay_pass", "unclassified_pass", p.round.no, p.seat, p.seq)
		pair, why := idx.pair(p)
		if why != "" {
			row.result, row.reason = "unpaired", why
		} else {
			t := idx.passer[p][0]
			s := slot{p.w, p.seat, pair.phase}
			seen[s] = true
			row.phase, row.result = pair.phase, "acknowledged"
			if idx.validInput(t) != "" {
				row.reason = "missing or ambiguous eligible observation"
			} else {
				idx.measureRow(&row, s, t, pair.first, cfg, ready, proof)
			}
		}
		out = append(out, row)
	}
	for s := range idx.observations {
		if seen[s] {
			continue
		}
		row := base("local_only", s.phase, s.w.round.no, s.seat, -1)
		row.result = slotOutcome(idx.attempts[s])
		row.noSubmit = len(idx.attempts[s]) == 0
		if o, why := idx.firstEligible(s, nil); why != "" {
			row.reason = why
		} else {
			idx.measureRow(&row, s, nil, o, cfg, ready, proof)
			if row.reason == "" {
				row.reason = "no unique acknowledged replay join"
			}
		}
		out = append(out, row)
	}
	for _, d := range rp.drawEvents {
		if d.discard == nil {
			row := base("replay_draw", "draw", d.round.no, d.seat, d.seq)
			row.result, row.reason = "unpaired", "draw without associated discard (win, claim or missing evidence)"
			out = append(out, row)
		}
	}
	slices.SortFunc(out, func(a, b budgetRow) int {
		if a.round != b.round {
			if a.round < b.round {
				return -1
			}
			return 1
		}
		for _, v := range [][2]int64{{a.server, b.server}, {a.snapshot, b.snapshot}, {int64(a.seat), int64(b.seat)}} {
			if v[0] < v[1] {
				return -1
			}
			if v[0] > v[1] {
				return 1
			}
		}
		if a.phase < b.phase {
			return -1
		}
		if a.phase > b.phase {
			return 1
		}
		return 0
	})
	return out
}
