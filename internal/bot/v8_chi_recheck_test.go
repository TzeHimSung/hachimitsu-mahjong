package bot

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func recheckBoard() *platform.Snapshot {
	s := board(1, "response_peng", 1)
	s.MyHand = strings.Fields("1w 2w 4w 5w 1b 2b 3b 4t 5t 6t 8t 9t 7b")
	s.RespondingSeats = []int{s.Seat}
	s.God = &platform.GodState{GodDiscarderSeat: -1, CatchPlayKnown: true}
	return s
}

func TestV8ChiRecheckEvidence(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func(*platform.Snapshot)
		want bool
	}{
		{"unique upper river", func(*platform.Snapshot) {}, true},
		{"explicit breaks tie", func(s *platform.Snapshot) { i := 0; s.LastDiscardSeat = &i; s.Discards[2] = []string{"3w"} }, true},
		{"conflicting explicit", func(s *platform.Snapshot) { i := 2; s.LastDiscardSeat = &i }, false},
		{"ambiguous not guessed from turn", func(s *platform.Snapshot) { s.Discards[2] = []string{"3w"} }, false},
		{"not upstream", func(s *platform.Snapshot) { s.Discards[3], s.Discards[0] = s.Discards[0], nil }, false},
		{"partial river", func(s *platform.Snapshot) { s.Discards = s.Discards[:1] }, false},
		{"partial melds", func(s *platform.Snapshot) { s.Melds = nil }, false},
		{"unknown meld", func(s *platform.Snapshot) { s.Melds[2] = []json.RawMessage{json.RawMessage(`{"kind":"?"}`)} }, false},
		{"contradictory public meld", func(s *platform.Snapshot) {
			s.Melds[2] = []json.RawMessage{json.RawMessage(`{"kind":"peng","tiles":["1w","2w","3w"]}`)}
		}, false},
		{"bad declared hand size", func(s *platform.Snapshot) { s.HandCounts = []int{13, 9, 13, 13} }, false},
		{"unknown god", func(s *platform.Snapshot) { s.God = nil }, false},
		{"foreign circle", func(s *platform.Snapshot) { s.God.CatchPlay, s.God.GodDiscarderSeat = true, 0 }, false},
		{"own circle", func(s *platform.Snapshot) { s.God.CatchPlay, s.God.GodDiscarderSeat = true, s.Seat }, true},
		{"short hand", func(s *platform.Snapshot) { s.MyHand = s.MyHand[:2] }, false},
		{"no option", func(s *platform.Snapshot) { s.LastDiscard, s.Discards[0][0] = "9w", "9w" }, false},
		{"two chi", func(s *platform.Snapshot) {
			s.Melds[s.Seat] = []json.RawMessage{json.RawMessage(`{"kind":"chi","tiles":["1b","2b","3b"]}`), json.RawMessage(`{"kind":"chi","tiles":["1b","2b","3b"]}`)}
			s.MyHand = s.MyHand[:7]
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := recheckBoard()
			tc.edit(s)
			_, ok := chiCandidate(s)
			if ok != tc.want {
				t.Fatalf("candidate=%v want %v", ok, tc.want)
			}
		})
	}
}

func TestV8ChiRecheckSilentTimerMeldAndLateReceipt(t *testing.T) {
	t0 := time.Unix(1000, 0)
	for _, meld := range []bool{false, true} {
		p := newPollPlan(220*time.Millisecond, time.Second)
		old := board(1, "draw", 0)
		if meld {
			old.Discards[3] = []string{"6b"}
		}
		p.observeContext(platform.State{Seq: 136, Snapshot: old}, t0, t0.Add(40*time.Millisecond), "startup", true, false)
		s := recheckBoard()
		if meld {
			s.Melds[0] = []json.RawMessage{json.RawMessage(`{"kind":"peng","tiles":["6b","6b","6b"]}`)}
		}
		st := platform.State{Seq: 137, Snapshot: s}
		at := t0.Add(500 * time.Millisecond)
		p.observeRead(st, t0.Add(950*time.Millisecond), t0.Add(time.Second), "timer", true, false, at, true)
		if !p.ackChi(st, platform.Action{Action: "pass"}) {
			t.Fatal("did not arm after acknowledged pass")
		}
		due := at.Add(time.Second)
		p.noteActed(s.Phase, "pass", true, t0.Add(1100*time.Millisecond))
		check := func() {
			t.Helper()
			if when, why := p.next(); why != "chi_recheck" || !when.Equal(due) {
				t.Fatalf("when=%s why=%s want=%s", when, why, due)
			}
		}
		check()
		// R5: ACK echo advances the cursor, and the seat disappears from responding_seats.
		st.Seq, s.RespondingSeats = 140, nil
		p.observeRead(st, due.Add(-150*time.Millisecond), due.Add(-100*time.Millisecond), "sse", true, true, time.Time{}, true)
		check()
		// A cached peng response dispatched before the boundary is not a post-boundary observation.
		p.observeRead(st, due.Add(-20*time.Millisecond), due.Add(20*time.Millisecond), "timer", true, true, time.Time{}, true)
		check()
		// Nor is an older read that does not cover the in-flight SSE watermark.
		p.observeRead(st, due, due.Add(40*time.Millisecond), "sse", true, true, time.Time{}, false)
		check()
		// Fresh same-cursor 304 after the deadline pays once, not on each pass echo.
		p.observeRead(st, due.Add(80*time.Millisecond), due.Add(115*time.Millisecond), "timer", true, true, time.Time{}, true)
		if _, why := p.next(); why != "timer" {
			t.Fatalf("duplicate read after merge: %s", why)
		}
		if p.ackChi(st, platform.Action{Action: "pass"}) {
			t.Fatal("ACK echo rearmed paid obligation")
		}
		s.Phase = "response_chi"
		p.observeRead(st, due.Add(120*time.Millisecond), due.Add(135*time.Millisecond), "sse", true, false, time.Time{}, true)
		// A new physical discard of the same face has a distinct ACK and deadline.
		s.Phase, s.RespondingSeats = "response_peng", []int{s.Seat}
		s.Discards[0] = append(s.Discards[0], "3w")
		st.Seq++
		p.observeRead(st, due.Add(170*time.Millisecond), due.Add(185*time.Millisecond), "timer", true, false, time.Time{}, true)
		if !p.ackChi(st, platform.Action{Action: "pass"}) || p.chiDeadline().Equal(due) {
			t.Fatal("second same-face discard lost")
		}
	}
}

func TestV8IncompleteOrForeignPhaseCannotConsumeChiObligation(t *testing.T) {
	t0 := time.Unix(123, 0)
	for _, wrongSeat := range []bool{false, true} {
		p := newPollPlan(220*time.Millisecond, time.Second)
		st := platform.State{Seq: 30, Snapshot: recheckBoard()}
		p.observeContext(st, t0, t0.Add(10*time.Millisecond), "timer", true, false)
		if !p.ackChi(st, platform.Action{Action: "pass"}) {
			t.Fatal("no starting obligation")
		}
		due := p.chiDeadline()
		broken := *st.Snapshot
		broken.Phase = "response_chi"
		if wrongSeat {
			broken.Seat = 3
		} else {
			broken.Melds = nil
		}
		st.Snapshot = &broken
		if why := p.observeContext(st, t0.Add(100*time.Millisecond), t0.Add(110*time.Millisecond), "sse", true, false); why == "chi_recheck.merged" {
			t.Fatalf("unverified phase paid obligation: wrongSeat=%t", wrongSeat)
		}
		st.Snapshot = recheckBoard()
		p.observeContext(st, t0.Add(130*time.Millisecond), t0.Add(140*time.Millisecond), "timer", true, true)
		if !p.chiDeadline().Equal(due) {
			t.Fatalf("obligation lost: wrongSeat=%t", wrongSeat)
		}
	}
}

func TestV8RecoveryAckReusesProofButCannotInventBoundary(t *testing.T) {
	t0 := time.Unix(100, 0)
	st := platform.State{Seq: 40, Snapshot: recheckBoard()}
	p := newPollPlan(220*time.Millisecond, time.Second)
	p.observeContext(st, t0, t0.Add(10*time.Millisecond), "resync", true, false)
	if p.ackChi(st, platform.Action{Action: "pass"}) {
		t.Fatal("unrelated resync invented boundary")
	}
	p.observeContext(st, t0.Add(100*time.Millisecond), t0.Add(120*time.Millisecond), "timer", true, false)
	// The first attempted peng was rejected. A fresh GET confirms the same board
	// and its conservative pass succeeds; it must use the original timestamp.
	p.observeContext(st, t0.Add(200*time.Millisecond), t0.Add(225*time.Millisecond), "resync", true, false)
	if !p.ackChi(st, platform.Action{Action: "pass"}) || !p.chiDeadline().Equal(t0.Add(1120*time.Millisecond)) {
		t.Fatalf("lost same-identity revalidated ACK: %s", p.chiDeadline())
	}
}

func TestV8CatchPlayRequiresWireProof(t *testing.T) {
	for _, tc := range []struct {
		wire string
		want bool
	}{
		{`{}`, false}, {`{"catch_play":null}`, false}, {`{"catch_play":false}`, true},
		{`{"catch_play":true,"god_discarder_seat":1}`, true}, {`{"catch_play":true}`, false},
	} {
		s := recheckBoard()
		if err := json.Unmarshal([]byte(tc.wire), s.God); err != nil {
			t.Fatal(err)
		}
		if _, ok := chiCandidate(s); ok != tc.want {
			t.Fatalf("god=%s eligible=%t want %t", tc.wire, ok, tc.want)
		}
	}
}

func TestV8OnlyFreshKnownRespondersCanFulfillChi(t *testing.T) {
	t0 := time.Unix(100, 0)
	for _, tc := range []struct {
		name       string
		fresh      bool
		responders []int
		want       bool
	}{
		{"uncovered SSE", false, []int{1}, false}, {"missing responders", true, nil, false},
		{"explicitly none", true, []int{}, true}, {"known eligible", true, []int{1}, true},
	} {
		p := newPollPlan(220*time.Millisecond, time.Second)
		st := platform.State{Seq: 40, Snapshot: recheckBoard()}
		p.observeContext(st, t0, t0.Add(10*time.Millisecond), "timer", true, false)
		if !p.ackChi(st, platform.Action{Action: "pass"}) {
			t.Fatal("missing starting ACK")
		}
		due := p.chiDeadline()
		st.Snapshot.Phase, st.Snapshot.RespondingSeats = "response_chi", tc.responders
		why := p.observeRead(st, due, due.Add(time.Millisecond), "sse", true, false, time.Time{}, tc.fresh)
		if (why == "chi_recheck.merged") != tc.want {
			t.Fatalf("%s reported %q", tc.name, why)
		}
		if !tc.want && (!p.chi.acked || p.chi.spent || !p.chi.due.Equal(due)) {
			t.Fatalf("%s lost obligation %+v", tc.name, p.chi)
		}
	}
}

func TestV8InFlightChiCannotConsumePendingReconnect(t *testing.T) {
	t0 := time.Unix(100, 0)
	b := newInbox()
	b.filter = true
	p := newPollPlan(220*time.Millisecond, time.Second)
	st := platform.State{Seq: 40, Snapshot: recheckBoard()}
	p.observeContext(st, t0, t0.Add(10*time.Millisecond), "timer", true, false)
	b.coverRound(st.Seq, st.Snapshot.RoundNo)
	if !p.ackChi(st, platform.Action{Action: "pass"}) {
		t.Fatal("missing starting ACK")
	}
	st.Snapshot.Phase = "response_chi"
	b.offer(40, t0.Add(30*time.Millisecond), true)
	_, fresh := b.readEvidence(st, noticeBatch{})
	if fresh || p.observeRead(st, t0.Add(20*time.Millisecond), t0.Add(40*time.Millisecond), "timer", true, false, time.Time{}, fresh) == "chi_recheck.merged" || !p.chi.acked {
		t.Fatal("in-flight chi consumed mandatory fresh generation")
	}
	<-b.signal
	selected := b.take()
	_, fresh = b.readEvidence(st, selected)
	if !fresh || p.observeRead(st, t0.Add(50*time.Millisecond), t0.Add(60*time.Millisecond), "reconnect", true, false, time.Time{}, fresh) != "chi_recheck.merged" {
		t.Fatal("confirmed reconnect did not satisfy existing obligation")
	}
}

func TestV8UnconfirmedChiRoundCannotPoisonCursorRecovery(t *testing.T) {
	t0 := time.Unix(100, 0)
	p := newPollPlan(220*time.Millisecond, time.Second)
	st := platform.State{Seq: 20, Snapshot: recheckBoard()}
	p.observeContext(st, t0, t0.Add(time.Millisecond), "timer", true, false)
	if !p.ackChi(st, platform.Action{Action: "pass"}) {
		t.Fatal("no starting obligation")
	}
	st.Seq, st.Snapshot.RoundNo, st.Snapshot.Phase = 3, 2, "response_chi"
	st.Snapshot.Melds = nil
	p.observeRead(st, t0.Add(10*time.Millisecond), t0.Add(11*time.Millisecond), "reconnect", true, false, time.Time{}, false)
	st.Seq, st.Snapshot = 30, recheckBoard()
	st.Snapshot.Phase = "response_chi"
	if why := p.observeRead(st, t0.Add(20*time.Millisecond), t0.Add(21*time.Millisecond), "timer", true, false, time.Time{}, true); why != "chi_recheck.merged" {
		t.Fatalf("real round blocked by unverified round claim: %q", why)
	}
}
