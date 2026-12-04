package timingreport

import (
	"fmt"
	"io"
	"math"
	"slices"
	"sort"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type trial struct {
	run  *trace
	e    timing.Event
	high int64
}
type slot struct {
	w     *window
	seat  int
	phase string
}
type opportunity struct {
	w    *window
	seat int
}
type localOpportunity struct {
	opportunity
	run *trace
}
type runRound struct {
	r           *trace
	round, seat int
}
type joinIndex struct {
	found                                 bool
	actor                                 map[*window][]*trial
	passer                                map[*serverPass][]*trial
	ambiguous                             map[*serverPass]bool
	observations                          map[slot][]*trial
	multipleSeats                         map[*trace]bool
	seats                                 map[*trace]int
	owners                                [4]int
	attempts                              map[slot][]*trial
	unmappedObservations, unmappedActions int
}

func response(phase string) bool { return phase == "response_peng" || phase == "response_chi" }
func validSeat(n int) bool       { return n >= 0 && n < 4 }
func possibleMutation(status string) bool {
	// Only a definitive server rejection/rate limit proves no mutation. Unknown
	// or canceled receipts must not break a tie with an acknowledged submission.
	return status != "rejected" && status != "limited"
}

func indexTraces(rp *replayIndex, runs []*trace) *joinIndex {
	idx := &joinIndex{actor: map[*window][]*trial{}, passer: map[*serverPass][]*trial{},
		ambiguous: map[*serverPass]bool{}, observations: map[slot][]*trial{}, multipleSeats: map[*trace]bool{}, seats: map[*trace]int{}, attempts: map[slot][]*trial{}}
	group := map[runRound][]*trial{}
	slots := map[slot][]*trial{}
	firstChi := map[localOpportunity]int64{}
	byWindow := map[opportunity][]*serverPass{}
	for _, p := range rp.passes {
		key := opportunity{p.w, p.seat}
		byWindow[key] = append(byWindow[key], p)
	}
	for _, r := range runs {
		seat := -1
		seenSeat := [4]bool{}
		for _, e := range r.detail {
			if e.Game != rp.game {
				continue
			}
			idx.found = true
			if !validSeat(e.Seat) {
				if e.Kind == "observe" {
					idx.unmappedObservations++
				} else {
					idx.unmappedActions++
				}
				continue
			}
			if seat != -1 && seat != e.Seat {
				idx.multipleSeats[r] = true
			}
			seat = e.Seat
			idx.seats[r] = seat
			if !seenSeat[seat] {
				idx.owners[seat]++
				seenSeat[seat] = true
			}
			round := rp.rounds[e.Round]
			if round == nil || round.invalid || e.Cycle == 0 {
				if e.Kind == "observe" {
					idx.unmappedObservations++
				} else {
					idx.unmappedActions++
				}
				continue
			}
			t := &trial{r, e, math.MaxInt64}
			var w *window
			switch {
			case e.Op == "discard" && e.Phase == "draw":
				w = round.nextDiscard(e.Seq, e.Seat)
			case e.Op == "pass" && response(e.Phase):
				w = round.at[e.Seq].w
				if w != nil && !round.continuous(w.seq, e.Seq) {
					w = nil
				}
			}
			if e.Kind == "action" {
				if w == nil {
					idx.unmappedActions++
				} else {
					s := slot{w, e.Seat, e.Phase}
					idx.attempts[s] = append(idx.attempts[s], t)
				}
				key := runRound{r, e.Round, e.Seat}
				group[key] = append(group[key], t)
				continue
			}
			if w == nil || e.Outcome != "eligible" {
				idx.unmappedObservations++
				continue
			}
			s := slot{w, e.Seat, e.Phase}
			idx.observations[s] = append(idx.observations[s], t)
			if e.Phase == "response_chi" {
				k := localOpportunity{opportunity{w, e.Seat}, r}
				if seq, ok := firstChi[k]; !ok || e.Seq < seq {
					firstChi[k] = e.Seq
				}
			}
		}
	}
	for _, list := range group {
		sort.SliceStable(list, func(i, j int) bool { return list[i].e.Cycle < list[j].e.Cycle })
		for i, t := range list {
			e := t.e
			for j := i + 1; j < len(list); j++ {
				if list[j].e.Cycle != e.Cycle {
					t.high = list[j].e.Seq
					break
				}
			}
			if !possibleMutation(e.Outcome) {
				continue
			}
			round := rp.rounds[e.Round]
			switch {
			case e.Op == "discard" && e.Phase == "draw":
				if w := round.nextDiscard(e.Seq, e.Seat); w != nil {
					// Count conflicts before applying the next snapshot bound: two
					// accepted submits from the same base must invalidate both.
					idx.actor[w] = append(idx.actor[w], t)
				}
			case e.Op == "pass" && response(e.Phase):
				w := round.at[e.Seq].w
				if w == nil || !round.continuous(w.seq, e.Seq) {
					continue
				}
				s := slot{w, e.Seat, e.Phase}
				slots[s] = append(slots[s], t)
			}
		}
	}
	for s, submits := range slots {
		k := opportunity{s.w, s.seat}
		for _, t := range submits {
			upper := t.high
			if chi, has := firstChi[localOpportunity{k, t.run}]; has && s.phase == "response_peng" {
				upper = min(upper, chi)
			}
			var candidates []*serverPass
			for _, p := range byWindow[k] {
				if p.seq > t.e.Seq && p.seq <= upper {
					candidates = append(candidates, p)
				}
			}
			for _, p := range candidates {
				idx.passer[p] = append(idx.passer[p], t)
				if len(candidates) != 1 || len(submits) != 1 {
					idx.ambiguous[p] = true
				}
			}
		}
	}
	return idx
}

type paired struct {
	p     *serverPass
	phase string
	us    [4]int64
	first *trial
}

var crossStages = []string{"discard_submit_to_observe", "observe_to_pass_submit", "pass_submit_to_ack", "discard_submit_to_pass_ack"}

func checkSubmission(t *trial) string {
	e := t.e
	if e.SubmittedAt.IsZero() || e.ObservedAt.IsZero() {
		return "incomplete trace"
	}
	if e.ObservedAt.Before(t.run.start) || e.SubmittedAt.Before(e.ObservedAt) || e.At.Before(e.SubmittedAt) || e.At.After(t.run.end) {
		return "negative or invalid ordering"
	}
	if us, ok := e.US["action"]; ok {
		wall := e.At.Sub(e.SubmittedAt).Microseconds()
		if us < 0 || wall < us-clockToleranceUS || wall-clockToleranceUS > us {
			return "unstable wall clock"
		}
	}
	return ""
}

func (idx *joinIndex) pair(p *serverPass) (paired, string) {
	w := p.w
	if !idx.found {
		return paired{}, "game absent from traces"
	}
	if p.round.invalid || w == nil || w.unsafe || !validSeat(p.seat) || !validSeat(w.seat) || p.seat == w.seat || !p.round.continuous(w.seq, p.seq) {
		return paired{}, "replay gap or invalid sequence"
	}
	if w.auto {
		return paired{}, "server auto-discard"
	}
	aa, bb := idx.actor[w], idx.passer[p]
	if len(aa) > 1 || len(bb) > 1 || idx.ambiguous[p] {
		return paired{}, "ambiguous submission or server pass"
	}
	if len(aa) == 0 || aa[0].e.Outcome != "ok" || w.seq > aa[0].high {
		return paired{}, "no acknowledged discard"
	}
	if len(bb) == 0 || bb[0].e.Outcome != "ok" {
		return paired{}, "no acknowledged pass"
	}
	a, b := aa[0], bb[0]
	// A generic pass POST does not identify a phase in the replay. A response
	// timer between the submitted snapshot and acceptance invalidates the phase join.
	interval := p.round.at[p.seq].responseInterval
	if p.round.at[b.e.Seq].responseInterval != interval {
		return paired{}, "unresolved response phase boundary"
	}
	if !a.run.complete() || !b.run.complete() {
		return paired{}, "incomplete trace"
	}
	if a.run.unstable || b.run.unstable {
		return paired{}, "unstable wall clock"
	}
	if a.run.host == "" || b.run.host == "" || a.run.host != b.run.host {
		return paired{}, "different or unknown host"
	}
	if a.run == b.run || idx.multipleSeats[a.run] || idx.multipleSeats[b.run] {
		return paired{}, "ambiguous seat ownership"
	}
	for _, t := range []*trial{a, b} {
		if why := checkSubmission(t); why != "" {
			return paired{}, why
		}
	}
	var first *trial
	cycleObservations := 0
	for _, o := range idx.observations[slot{w, p.seat, b.e.Phase}] {
		e := o.e
		if o.run != b.run || e.Cycle > b.e.Cycle || e.Seq > b.e.Seq || e.Seq >= p.seq || p.round.at[e.Seq].responseInterval != interval {
			continue
		}
		if e.Cycle == b.e.Cycle && e.Seq == b.e.Seq {
			cycleObservations++
			if e.At.After(b.e.SubmittedAt) {
				return paired{}, "negative or invalid ordering"
			}
		}
		if !e.At.After(b.e.SubmittedAt) && (first == nil || e.At.Before(first.e.At)) {
			first = o
		}
	}
	if cycleObservations > 1 {
		return paired{}, "ambiguous eligible observation"
	}
	if cycleObservations == 0 || first == nil {
		return paired{}, "missing eligible observation"
	}
	if first.e.At.Before(a.e.SubmittedAt) || first.e.At.Before(b.run.start) {
		return paired{}, "negative or invalid ordering"
	}
	return paired{p, b.e.Phase, [4]int64{
		first.e.At.Sub(a.e.SubmittedAt).Microseconds(), b.e.SubmittedAt.Sub(first.e.At).Microseconds(),
		b.e.At.Sub(b.e.SubmittedAt).Microseconds(), b.e.At.Sub(a.e.SubmittedAt).Microseconds(),
	}, first}, ""
}

func crossReport(w io.Writer, rp *replayIndex, idx *joinIndex) {
	var rows []paired
	why := map[string]int{}
	var perSeat [4][4]timing.Stats
	byPhase := map[string]*[4]timing.Stats{"response_peng": {}, "response_chi": {}}
	var population [4]int
	var all [4]timing.Stats
	for _, p := range rp.passes {
		if validSeat(p.seat) {
			population[p.seat]++
		}
		row, msg := idx.pair(p)
		if msg != "" {
			why[msg]++
			continue
		}
		rows = append(rows, row)
		for n, v := range row.us {
			all[n].Add(v)
			perSeat[p.seat][n].Add(v)
			byPhase[row.phase][n].Add(v)
		}
	}
	fmt.Fprintf(w, "\nMatched explicit passes: %d/%d. Denominator: all explicit server pass events, including excluded windows.\n\n", len(rows), len(rp.passes))
	fmt.Fprintf(w, "Server auto-discards: %d; unanchored discard timeouts: %d; response timers (not auto-discards): %d; tiles drawn: %d; drawn rounds: %d; non-drawn rounds: %d; claims: %d.\n\n", rp.auto, rp.unanchoredAuto, rp.responseTimers, rp.draws, rp.drawn, rp.won, rp.claims)
	invalid := 0
	for _, r := range rp.rounds {
		if r.invalid {
			invalid++
		}
	}
	fmt.Fprintf(w, "Replay sequence gaps: %d; invalid round sequences: %d; unrecognized events/barriers: %d. Joins require a common game, round, ordered discard, responder and locally observed response phase. Timings below start at A's discard SUBMIT, not its ACK. The first interval includes all waiting until B first observed eligibility; it is not server processing time.\n\n", rp.gaps, invalid, rp.unknown)
	if len(why) > 0 {
		fmt.Fprint(w, "| Exclusion (first applicable) | Server passes |\n|---|---:|\n")
		var reasons []string
		for reason := range why {
			reasons = append(reasons, reason)
		}
		slices.Sort(reasons)
		for _, reason := range reasons {
			fmt.Fprintf(w, "| %s | %d |\n", reason, why[reason])
		}
	} else {
		fmt.Fprintln(w, "No exclusions.")
	}
	if len(rows) == 0 {
		fmt.Fprintln(w, "\nNo defensible cross-seat timings.")
		return
	}
	fmt.Fprint(w, "\n| Responder | Stage (ms) | n | P50 | P95 | P99 | Max |\n|---|---|---:|---:|---:|---:|---:|\n")
	for i, n := range crossStages {
		fmt.Fprintf(w, "| All | %s | %s\n", n, quantiles(&all[i]))
	}
	for seat, stats := range perSeat {
		if population[seat] == 0 {
			continue
		}
		for i, n := range crossStages {
			if stats[i].N == 0 {
				fmt.Fprintf(w, "| %d (0/%d) | %s | 0 | - | - | - | - |\n", seat, population[seat], n)
				continue
			}
			fmt.Fprintf(w, "| %d (%d/%d) | %s | %s\n", seat, stats[i].N, population[seat], n, quantiles(&stats[i]))
		}
	}
	fmt.Fprint(w, "\n**By phase observed by B.** The group is B's eligible snapshot before sending, not a server-confirmed acceptance phase: a generic pass carries no window ID, and a silent phase change can occur in flight. Known conflicting boundaries are excluded. Waiting for the preceding peng window can lengthen discard-to-chi observation without increasing network latency.\n\n")
	fmt.Fprint(w, "| B observed phase | Stage (ms) | n | P50 | P95 | P99 | Max |\n|---|---|---:|---:|---:|---:|---:|\n")
	for _, phase := range []string{"response_peng", "response_chi"} {
		for i, n := range crossStages {
			s := &byPhase[phase][i]
			if s.N == 0 {
				fmt.Fprintf(w, "| %s | %s | 0 | - | - | - | - |\n", phase, n)
			} else {
				fmt.Fprintf(w, "| %s | %s | %s\n", phase, n, quantiles(s))
			}
		}
	}
	fmt.Fprint(w, "\nExamples: up to ten slowest verified responses, ordered by discard submit to pass ACK. Each row identifies one public replay event pair, not a player.\n\n")
	fmt.Fprint(w, "| Round | Discard seq | Pass seq | A seat | B seat | B observed phase | Submit to observe | Observe to submit | Pass to ACK | End to end (ms) |\n|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|\n")
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].us[3] > rows[j].us[3] })
	for _, row := range rows[:min(len(rows), 10)] {
		p := row.p
		fmt.Fprintf(w, "| %d | %d | %d | %d | %d | %s | %.3f | %.3f | %.3f | %.3f |\n", p.round.no, p.w.seq, p.seq, p.w.seat, p.seat, row.phase, ms(row.us[0]), ms(row.us[1]), ms(row.us[2]), ms(row.us[3]))
	}
}
