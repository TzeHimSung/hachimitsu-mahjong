package mathai

import (
	"math"
	"strings"
	"testing"
)

func passChiP1() SolverParams {
	p := V6SolverParams()
	p.EnablePostMeldGang, p.EnableExactFiniteWall, p.EnableExactCompetingRisk = true, true, true
	p.EnableExactBreakCircleFeed, p.EnableExactPiaoStock, p.UseExactDealerPotential = true, true, true
	p.ExactDealerPotentialVal = .78
	return p
}

func TestPassPengChiEligibility(t *testing.T) {
	p := passChiP1()
	old := NewMathSolverWithParams(p)
	p.EnablePassPengChiOption = true
	s := NewMathSolverWithParams(p)
	v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, Phase: "response_peng", LastDiscardSeat: 3, LastDiscard: mustTile(t, "2w"), DrawnTile: NoTile, WallRemaining: 51, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	v.Discards[3] = []Tile{v.LastDiscard}
	v.Hand = mustHand(t, strings.Fields("1w 2w 2w 3w 4w 7w 白"))
	v.Melds[0] = []Meld{{Kind: MeldChi, Len: 3, Tiles: [4]Tile{9, 10, 11, NoTile}, FromSeat: 3}, {Kind: MeldChi, Len: 3, Tiles: [4]Tile{21, 22, 23, NoTile}, FromSeat: 3}}
	if s.Decide(&v) != old.Decide(&v) {
		t.Fatal("reserved a third chi")
	}
	v.Phase = "response_chi"
	if s.Decide(&v).Kind != ActPass {
		t.Fatal("accepted a third chi")
	}
	v.Melds[0] = nil
	v.Hand = mustHand(t, strings.Fields("1w 2w 2w 3w 4w 7w 1b 2b 3b 4t 5t 6t 白"))
	v.Phase = "response_peng"
	v.CatchPlay = true
	v.GodDiscarderSeat = -1
	if upstreamPair(&v) || s.Decide(&v) != old.Decide(&v) {
		t.Fatal("assumed a chi window with unknown circle owner")
	}
	v.CatchPlay = false
	v.Hand[v.LastDiscard] -= 2
	v.LastDiscard = TileEast
	v.Hand[TileEast] = 2
	if upstreamPair(&v) {
		t.Fatal("honor cannot be eaten")
	}
}

func TestPassPengOnWireUsesOnlyProvenSource(t *testing.T) {
	wall := 51
	p := passChiP1()
	p.EnablePassPengChiOption = true
	solver := NewMathSolverWithParams(p)
	snap := WireSnapshot{Seat: 0, Turn: -1, Dealer: 1, RoundNo: 1, Phase: "response_peng", WallRemaining: &wall, MyHand: strings.Fields("1w 2w 2w 3w 4w 7w 1b 2b 3b 4t 5t 6t 白"), RespondingSeats: []int{0}, LastDiscard: "2w", Discards: [][]string{nil, nil, nil, {"2w"}}}
	a, err := solver.DecideWire(snap, DefaultRuleConfig())
	if err != nil || a.Action != "pass" {
		t.Fatalf("unique upstream discard: %+v %v", a, err)
	}
	snap.Discards[1] = []string{"2w"}
	a, err = solver.DecideWire(snap, DefaultRuleConfig())
	if err != nil || a.Action != "peng" {
		t.Fatalf("ambiguous discard: %+v %v", a, err)
	}
	snap.Discards[3] = nil // unique, but non-upstream: H6 must not alter draw timing
	for _, margin := range []float64{1.6, 1.65, 1.7, 1.75, 1.8, 1.9, 2} {
		p.PengCallMargin = margin
		p.EnablePassPengChiOption = false
		old, _ := NewMathSolverWithParams(p).DecideWire(snap, DefaultRuleConfig())
		p.EnablePassPengChiOption = true
		got, _ := NewMathSolverWithParams(p).DecideWire(snap, DefaultRuleConfig())
		if got.Action != old.Action {
			t.Fatalf("non-upstream draw baseline changed at margin %g: %s -> %s", margin, old.Action, got.Action)
		}
	}
}

func TestPassPengChiBellman(t *testing.T) {
	for _, tc := range []struct {
		name, hand, target string
		draw, peng, chi    float64
		wantPeng           ActionKind
		chiTiles           [2]string
	}{
		{"keep chi", "1w 2w 2w 3w 4w 7w 1b 2b 3b 4t 5t 6t 白", "2w", 7.771427475, 9.419412401, 10.028678932, ActPass, [2]string{"1w", "3w"}},
		{"no second peng margin", "1w 3w 3w 4w 5w 7w 1b 2b 3b 4t 5t 6t 白", "3w", 8.317365955, 9.400802137, 9.265977853, ActPeng, [2]string{"4w", "5w"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := passChiP1()
			v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, WallRemaining: 51, Phase: "response_peng", DrawnTile: NoTile, LastDiscard: mustTile(t, tc.target), LastDiscardSeat: 3, GodDiscarderSeat: -1, Config: DefaultRuleConfig(), Hand: mustHand(t, strings.Fields(tc.hand))}
			v.Discards[3] = []Tile{v.LastDiscard}
			b := BuildBeliefWithParams(&v, &p)
			old := NewMathSolverWithParams(p)
			draw := old.pengPassValue(&v, &b, 0, 0, v.LiveWall(), 0, 0, false, true)
			if math.Abs(draw-tc.draw) > 1e-6 || old.Decide(&v).Kind != ActPeng {
				t.Fatalf("bad frozen witness: draw=%g old=%v", draw, old.Decide(&v))
			}
			// Bracket the two raw EVs with actual production accept/reject decisions.
			for _, which := range []ActionKind{ActPeng, ActChi} {
				for _, eps := range []float64{-1e-6, 1e-6} {
					q := p
					w := v
					if which == ActPeng {
						q.PengCallMargin = tc.peng - draw + eps
					} else {
						q.ChiCallMargin = tc.chi - draw + eps
						w.Phase = "response_chi"
					}
					got := NewMathSolverWithParams(q).Decide(&w).Kind
					if (got == which) != (eps < 0) {
						t.Fatalf("wrong %s EV at epsilon %g: %s", which, eps, got)
					}
				}
			}
			p.EnablePassPengChiOption = true
			s := NewMathSolverWithParams(p)
			if a := s.Decide(&v); a.Kind != tc.wantPeng {
				t.Fatalf("peng window: %v, want %s", a, tc.wantPeng)
			}
			w := v
			w.Phase = "response_chi"
			c := s.Decide(&w)
			if c.Kind != ActChi || c.ChiTiles != [2]Tile{mustTile(t, tc.chiTiles[0]), mustTile(t, tc.chiTiles[1])} {
				t.Fatalf("chi continuation: %v", c)
			}
			if tc.wantPeng == ActPass {
				for _, from := range []int{-1, 0, 1, 2} {
					w := v
					w.LastDiscardSeat = from
					if from >= 0 && from != 3 {
						w.Discards[3] = nil
						w.Discards[from] = []Tile{w.LastDiscard}
					}
					if s.Decide(&w) != old.Decide(&w) {
						t.Fatalf("phantom continuation from seat %d", from)
					}
				}
				w := v
				w.CatchPlay = true
				w.GodDiscarderSeat = 0
				w.ChainCount, w.ChainPiao = 1, 1
				if a := s.Decide(&w); a.Kind != ActPass {
					t.Fatalf("own circle: %+v", a)
				}
				w.Phase = "response_chi"
				if s.Decide(&w).Kind != ActChi {
					t.Fatal("own circle chain lost")
				}
				w.GodDiscarderSeat = 1
				for _, ph := range []string{"response_peng", "response_chi"} {
					w.Phase = ph
					if s.Decide(&w).Kind != ActPass {
						t.Fatal("frozen seat called")
					}
				}
				w = v
				w.WallRemaining = DeadWallTiles
				for _, ph := range []string{"response_peng", "response_chi"} {
					w.Phase = ph
					if a := s.Decide(&w); a.Kind != ActPass {
						t.Fatalf("zero live wall: %v", a)
					}
				}
			}
		})
	}
}

// Drive the rule engine rather than manufacturing the second window. The
// EV witnesses above separately verify which action the policy selects.
type chiWindowProbe struct {
	t          *testing.T
	step, wall int
	hand       Counts
}

func (p *chiWindowProbe) Name() string { return "window-probe" }
func (p *chiWindowProbe) Decide(v *GameView) Action {
	target := Tile(TileWan1 + 1)
	switch p.step {
	case 0:
		if v.Seat != 3 || v.Phase != "draw" || v.DrawnTile != target {
			p.t.Fatalf("unexpected opening: %+v", v)
		}
		p.step++
		return Action{Kind: ActDiscard, Tile: target}
	case 1:
		if v.Seat != 0 || v.Phase != "response_peng" || v.LastDiscard != target {
			p.t.Fatalf("first window: %+v", v)
		}
		p.wall, p.hand = v.LiveWall(), v.Hand
		p.step++
		return Action{Kind: ActPass}
	case 2:
		if v.Seat != 0 || v.Phase != "response_chi" || v.LastDiscard != target || v.LastDiscardSeat != 3 || v.LiveWall() != p.wall || v.Hand != p.hand {
			p.t.Fatalf("changed state before chi: %+v", v)
		}
		p.step++
		return Action{Kind: ActChi, Tile: target, ChiTiles: [2]Tile{TileWan1, TileWan1 + 2}}
	}
	if v.Phase != "draw" {
		return Action{Kind: ActPass}
	}
	if v.DrawnTile != NoTile {
		return Action{Kind: ActDiscard, Tile: v.DrawnTile}
	}
	for d, n := range v.Hand {
		if n > 0 {
			return Action{Kind: ActDiscard, Tile: Tile(d)}
		}
	}
	p.t.Fatal("empty post-meld hand")
	return Action{}
}

func TestPassPengReallyOpensChiWindow(t *testing.T) {
	h := strings.Fields("1w 2w 2w 3w 4w 7w 1b 2b 3b 4t 5t 6t 白")
	var wall [136]Tile
	var remaining Counts
	for d := range remaining {
		remaining[d] = 4
	}
	for i := range wall {
		wall[i] = NoTile
	}
	for i, s := range h {
		d := mustTile(t, s)
		wall[4*i+1] = d
		remaining[d]--
	}
	wall[52] = TileWan1 + 1
	remaining[wall[52]]-- // dealer 3 opens with the third 2w
	next := Tile(0)
	for i, d := range wall {
		if d != NoTile {
			continue
		}
		for remaining[next] == 0 {
			next++
		}
		wall[i] = next
		remaining[next]--
	}
	p := &chiWindowProbe{t: t}
	r := NewSimulator(DefaultRuleConfig()).PlayRoundWithWall([4]Player{p, p, p, p}, wall, 3, 1, [4]int{})
	if p.step != 3 || r.ChiCount[0] != 1 {
		t.Fatalf("step=%d chi=%d", p.step, r.ChiCount[0])
	}
}
