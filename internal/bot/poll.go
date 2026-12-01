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
	round                       int
	retry                       bool
	credit                      int
}

func newPollPlan(fallback, peng time.Duration) *pollPlan {
	return &pollPlan{fallback: fallback, peng: peng}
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
	if st.Gap || source == "resync" || source == "reconnect" || start.IsZero() || end.Sub(start) > p.fallback {
		p.reset()
		return ""
	}
	k := keyFor(st.Snapshot, platform.Action{})
	fresh := !p.lastSeen.IsZero() && st.Seq > p.seq && start.Sub(p.lastSeen) <= 2*p.fallback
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
		if fulfilled {
			return "probe.merged"
		}
		return ""
	}
	if newDiscard {
		p.anchor, p.probeAt, p.retry = k, start.Add(p.peng), false
		return "probe.armed"
	}
	if p.probeAt.IsZero() || p.anchor != k {
		p.probeAt = time.Time{}
		return ""
	}
	// An ordinary read overlapping the target also paid for the check.
	if end.Before(p.probeAt) {
		return ""
	}
	if p.retry {
		p.probeAt = time.Time{}
	} else {
		p.retry = true
		p.probeAt = end.Add(80 * time.Millisecond)
	}
	if source != "phase_probe" && source != "phase_retry" {
		return "probe.merged"
	}
	return ""
}
