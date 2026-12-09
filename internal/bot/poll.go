package bot

import (
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

// All deadlines are local monotonic read hints. Only Decide on the returned
// snapshot can authorize a POST. The game worker owns this state.
type pollPlan struct {
	fallback, peng              time.Duration
	watchdog, probeAt, lastSeen time.Time
	prior, anchor               decisionKey
	seq                         int64
	high                        int64
	round, seat                 int
	retry                       bool
	credit                      int
	chi                         chiWindow
}

func newPollPlan(fallback, peng time.Duration) *pollPlan {
	return &pollPlan{fallback: fallback, peng: peng, seat: -1}
}

func oneNewDiscard(a, b decisionKey) bool {
	if !a.complete() || !b.complete() || a.round != b.round || a.seat != b.seat || b.seat < 0 || b.seat > 3 || b.round < 1 || b.lastDiscard == "" {
		return false
	}
	added := 0
	for i, n := range b.river {
		d := n - a.river[i]
		if d < 0 || d > 1 {
			return false
		}
		added += d
	}
	return added == 1
}

func (p *pollPlan) reset() {
	p.prior = decisionKey{}
	p.probeAt = time.Time{}
	p.lastSeen = time.Time{}
	p.retry = false
}

func (p *pollPlan) next() (time.Time, string) {
	if due := p.chiDeadline(); !due.IsZero() && !due.After(p.watchdog) {
		return due, "chi_recheck"
	}
	if !p.probeAt.IsZero() && !p.probeAt.After(p.watchdog) {
		if !p.retry {
			return p.probeAt, "phase_probe"
		}
		if p.credit >= 10 {
			return p.probeAt, "phase_retry"
		}
	}
	return p.watchdog, "timer"
}

func (p *pollPlan) observe(st platform.State, start, end time.Time, source string) string {
	return p.observeContext(st, start, end, source, false, false)
}

func (p *pollPlan) observeContext(st platform.State, start, end time.Time, source string, sseHealthy, acted bool) string {
	return p.observeRead(st, start, end, source, sseHealthy, acted, time.Time{}, true)
}

func (p *pollPlan) observeRead(st platform.State, start, end time.Time, source string, sseHealthy, acted bool, matched time.Time, fresh bool) string {
	if !fresh && st.Snapshot != nil && st.Snapshot.Phase == "response_chi" {
		// In particular, do not install a claimed newer round from a short
		// reconnect reply: that would reject the eventual covered old round.
		p.watchdog = end.Add(p.fallback)
		return p.trackChi(st, start, end, matched, source, false)
	}
	if s := st.Snapshot; !st.Pending && !st.Gap && st.Seq >= 0 && s != nil && s.RoundNo > 0 {
		if p.seat >= 0 && s.Seat != p.seat {
			p.reset()
			p.watchdog = end.Add(p.fallback)
			p.chi.suspended = true
			return "state.seat_mismatch"
		}
		if s.Seat >= 0 && s.Seat <= 3 {
			p.seat = s.Seat
		}
	}
	chiEvent := p.trackChi(st, start, end, matched, source, fresh)
	probeEvent := p.observeProbe(st, start, end, source, sseHealthy, acted)
	if p.chi.acked && !p.chi.suspended {
		p.probeAt = time.Time{}
		if probeEvent == "probe.armed" {
			probeEvent = ""
		}
	}
	if chiEvent != "" {
		return chiEvent
	}
	return probeEvent
}

func (p *pollPlan) observeProbe(st platform.State, start, end time.Time, source string, sseHealthy, acted bool) string {
	p.watchdog = end.Add(p.fallback)
	if source == "phase_retry" {
		p.credit = 0
	} else if source != "phase_probe" {
		p.credit = min(10, p.credit+1)
	}
	if st.Snapshot == nil || st.Pending {
		p.reset()
		return ""
	}
	round := st.Snapshot.RoundNo
	if round <= 0 {
		p.reset()
		return "state.unknown_round"
	}
	if round < p.round || round == p.round && st.Seq < p.high {
		p.reset()
		return "state.regressed"
	}
	if round != p.round {
		p.reset()
	}
	p.round, p.high = round, st.Seq

	// Apply SSE-aware adaptive watchdog relief on idle/settled phases only when
	// the live SSE stream is verified healthy; on SSE outage or silent streams,
	// watchdog strictly remains at p.fallback (220ms).
	relaxWatchdog := func() {
		if !sseHealthy {
			return
		}
		s := st.Snapshot
		interval := p.fallback
		switch s.Phase {
		case "settled":
			interval = max(p.fallback, 2500*time.Millisecond)
		case "draw":
			if s.Turn >= 0 && s.Turn <= 3 && s.Turn != s.Seat {
				interval = max(p.fallback, 2000*time.Millisecond)
			}
		case "response_peng":
			if acted {
				interval = max(p.fallback, 1050*time.Millisecond)
			}
		case "response_chi":
			if acted {
				interval = max(p.fallback, 1500*time.Millisecond)
			}
		}
		p.watchdog = end.Add(interval)
	}

	if st.Gap || source == "resync" || source == "reconnect" || start.IsZero() || end.Sub(start) > p.fallback {
		p.reset()
		relaxWatchdog()
		return ""
	}
	k := keyFor(st.Snapshot, platform.Action{})
	maxGap := 2 * p.fallback
	if sseHealthy && source == "sse" {
		// With SSE-healthy idle watchdogs relaxed to 1.5–2.5s, allow SSE-driven reads
		// (where oneNewDiscard strictly proves exact +1 river delta) to arm phase_probe.
		maxGap = max(maxGap, 3*time.Second)
	}
	fresh := !p.lastSeen.IsZero() && st.Seq > p.seq && start.Sub(p.lastSeen) <= maxGap
	newDiscard := fresh && oneNewDiscard(p.prior, k)
	p.prior, p.seq, p.lastSeen = k, st.Seq, end
	if k.phase != "response_peng" || !k.complete() || p.peng <= 0 {
		fulfilled := false
		if k.phase == "response_chi" && k.complete() && !p.probeAt.IsZero() && !end.Before(p.probeAt) && source != "phase_probe" && source != "phase_retry" {
			same := k
			same.phase = p.anchor.phase
			fulfilled = same == p.anchor
		}
		p.probeAt = time.Time{}
		relaxWatchdog()
		if fulfilled {
			return "probe.merged"
		}
		return ""
	}
	if newDiscard {
		p.anchor, p.probeAt, p.retry = k, start.Add(p.peng), false
		relaxWatchdog()
		return "probe.armed"
	}
	if p.probeAt.IsZero() || p.anchor != k {
		p.probeAt = time.Time{}
		relaxWatchdog()
		return ""
	}
	// An ordinary read overlapping the target also paid for the check.
	if end.Before(p.probeAt) {
		relaxWatchdog()
		return ""
	}
	if p.retry {
		p.probeAt = time.Time{}
	} else {
		p.retry = true
		p.probeAt = end.Add(80 * time.Millisecond)
	}
	relaxWatchdog()
	if source != "phase_probe" && source != "phase_retry" {
		return "probe.merged"
	}
	return ""
}

// noteActed relaxes the immediate watchdog after a confirmed discard or pass when SSE is live,
// preventing a wasted 220ms poll right after completing our turn or passing a response window.
func (p *pollPlan) noteActed(phase, action string, sseHealthy bool, now time.Time) {
	if !sseHealthy {
		return
	}
	if action != "discard" && action != "pass" {
		return
	}
	var interval time.Duration
	switch phase {
	case "response_peng":
		interval = max(p.fallback, 1050*time.Millisecond)
	case "response_chi":
		interval = max(p.fallback, 1500*time.Millisecond)
	case "draw":
		interval = max(p.fallback, 2000*time.Millisecond)
	default:
		return
	}
	if target := now.Add(interval); target.After(p.watchdog) {
		p.watchdog = target
	}
}
