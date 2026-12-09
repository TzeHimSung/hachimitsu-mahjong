package bot

import (
	"slices"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

type discardIdentity struct {
	round, seat, from, wall int
	tile                    mathai.Tile
	rivers                  string
	meldTiles               [4]int
}

// A read hint, never permission to submit chi. In particular, the timing
// estimate used by the legacy strategy is not evidence of the discard's seat.
func chiCandidate(s *platform.Snapshot) (discardIdentity, bool) {
	var id discardIdentity
	if s == nil || (s.Phase != "response_peng" && s.Phase != "response_chi") || s.Seat < 0 || s.Seat > 3 || s.RoundNo < 1 ||
		s.WallRemaining == nil || *s.WallRemaining < 0 || *s.WallRemaining > 136 || len(s.Discards) != 4 ||
		s.God == nil || !s.God.CatchPlayKnown || s.God.CatchPlay && s.God.GodDiscarderSeat != s.Seat ||
		len(s.HandCounts) != 0 && (len(s.HandCounts) != 4 || s.HandCounts[s.Seat] != len(s.MyHand)) {
		return id, false
	}
	target, err := mathai.ParseTile(s.LastDiscard)
	if err != nil || !target.IsSuited() {
		return id, false
	}
	from := (s.Seat + 3) % 4
	ends := func(seat int) bool { r := s.Discards[seat]; return len(r) > 0 && r[len(r)-1] == s.LastDiscard }
	if !ends(from) || s.LastDiscardSeat != nil && *s.LastDiscardSeat != from {
		return id, false
	}
	if s.LastDiscardSeat == nil {
		for seat := range 4 {
			if seat != from && seat != s.Seat && ends(seat) {
				return id, false
			}
		}
	}
	hand, err := mathai.ParseCounts(s.MyHand)
	if err != nil || !mathai.HasChiOption(&hand, target) {
		return id, false
	}
	melds, _, ok := parsePlatformMelds(s.Melds)
	if !ok || len(s.MyHand) != 13-3*len(melds[s.Seat]) || mathai.CountChiMelds(melds[s.Seat]) >= mathai.MaxChiMelds {
		return id, false
	}
	id.round, id.seat, id.from, id.tile, id.wall = s.RoundNo, s.Seat, from, target, *s.WallRemaining
	for seat, ms := range melds {
		if len(ms) > 4 {
			return id, false
		}
		for _, m := range ms {
			n := 3
			if m.Kind.IsGang() {
				n = 4
			}
			id.meldTiles[seat] += n
			if m.Kind == mathai.MeldAnGang && seat != s.Seat && m.Len == 0 {
				continue
			}
			if int(m.Len) != n {
				return id, false
			}
			if m.Kind == mathai.MeldChi {
				a, b, c := m.Tiles[0], m.Tiles[1], m.Tiles[2]
				lo, hi := min(a, b, c), max(a, b, c)
				if !hi.IsSuited() || lo.Suit() != hi.Suit() || hi-lo != 2 || a == b || a == c || b == c {
					return id, false
				}
			}
			for _, t := range m.Tiles[:n] {
				if m.Kind != mathai.MeldChi && t != m.Tiles[0] {
					return id, false
				}
				hand[t]++
				if hand[t] > 4 {
					return id, false
				}
			}
		}
	}
	// Seat separators and tile IDs form an exact (not hashed) river identity.
	var sig [140]byte
	n := 0
	for _, river := range s.Discards {
		if n+len(river)+1 > len(sig) {
			return id, false
		}
		for _, face := range river {
			t, err := mathai.ParseTile(face)
			if err != nil || hand[t] >= 4 {
				return id, false
			}
			hand[t]++
			sig[n] = byte(t) + 1
			n++
		}
		n++
	}
	id.rivers = string(sig[:n])
	return id, true
}

type chiWindow struct {
	id                      discardIdentity
	first, due              time.Time
	passSeq                 int64
	acked, spent, suspended bool
}

func (p *pollPlan) chiDeadline() time.Time {
	if !p.chi.acked || p.chi.spent || p.chi.suspended {
		return time.Time{}
	}
	return p.chi.due
}

func (p *pollPlan) ackChi(st platform.State, a platform.Action) bool {
	w := &p.chi
	s := st.Snapshot
	if w.acked || w.suspended || w.first.IsZero() || st.Pending || st.Gap || s == nil ||
		s.Phase != "response_peng" || a.Action != "pass" || !slices.Contains(s.RespondingSeats, s.Seat) ||
		st.Seq != p.high || s.RoundNo != p.round {
		return false
	}
	id, ok := chiCandidate(s)
	if !ok || id != w.id {
		return false
	}
	w.acked, w.passSeq, w.due = true, st.Seq, w.first.Add(p.peng)
	p.probeAt = time.Time{} // the more specific obligation replaces this discard's generic probe
	return true
}

func (p *pollPlan) trackChi(st platform.State, start, end, matched time.Time, source string, fresh bool) string {
	w := &p.chi
	if p.peng <= 0 {
		return ""
	}
	if source == "chi_recheck" && w.acked && !start.Before(w.due) {
		// Even an inconclusive result cannot cause a second targeted request.
		// Newer uncovered SSE and mandatory recovery still have their own reads.
		w.spent = true
	}
	s := st.Snapshot
	if s == nil || st.Pending || st.Gap || st.Seq < 0 || s.RoundNo < 1 || s.RoundNo < p.round ||
		s.RoundNo == p.round && st.Seq < p.high {
		w.suspended = true
		return ""
	}
	if s.Phase != "response_peng" {
		if w.first.IsZero() {
			return ""
		}
		known := terminal(st)
		merged := false
		switch s.Phase {
		case "response_chi":
			if !fresh || s.RespondingSeats == nil {
				return ""
			}
			id, ok := chiCandidate(s)
			known = ok
			merged = ok && id == w.id && w.acked && !w.spent && source != "chi_recheck"
		case "draw", "deal", "settled":
			known = s.Seat >= 0 && s.Seat <= 3 && s.WallRemaining != nil && *s.WallRemaining >= 0 &&
				len(s.Discards) == 4 && len(s.Melds) == 4 && (s.Phase != "draw" || s.Turn >= 0 && s.Turn <= 3)
		}
		if known {
			*w = chiWindow{}
			if merged {
				return "chi_recheck.merged"
			}
		} else {
			w.suspended = true
		}
		return ""
	}
	id, ok := chiCandidate(s)
	recovering := source == "reconnect" || source == "resync"
	if !ok || recovering && (w.first.IsZero() || id != w.id) {
		w.suspended = true
		return ""
	}
	if matched.IsZero() || matched.After(end) {
		matched = end
	}
	if w.first.IsZero() || id != w.id {
		*w = chiWindow{id: id, first: matched}
	} else if !w.acked && matched.Before(w.first) {
		w.first = matched
	}
	w.suspended = false
	if w.acked && !w.spent && fresh && st.Seq >= w.passSeq && !start.Before(w.due) {
		w.spent = true
		return "chi_recheck.merged"
	}
	return ""
}
