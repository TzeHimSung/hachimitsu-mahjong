package mathai

import (
	"math"
	"testing"
)

// An independent S1 oracle: recover the unclaimed draw value from the W1-off
// backup, then enumerate legal calls with the ordinary (non-suit-cache) evaluator.
func TestV8W1MaskedStandardAtThree(t *testing.T) {
	v := v8Fixture(t, "r7_610")
	h := v.Hand
	h[mustTile(t, "西")]--
	shape := EvaluateHand13(&h, 0)
	if shape.StdShanten != 4 || shape.QiduiShanten != 3 {
		t.Fatalf("archive shape: %+v", shape)
	}
	for _, a1 := range []bool{false, true} {
		p := V7SolverParams()
		p.EnableBranchWiseDrawImp = a1
		b := BuildBeliefWithParams(&v, &p)
		w := v.LiveWall()
		s := NewMathSolverWithParams(p)
		frozen := s.evalV1(&v, &b, &h, 0, 0, w)
		surv, loss := b.turnRisk(w, -1, false)
		draw := (frozen + loss) / surv
		mass, gain := 0., 0.
		masked := 0
		for i := range TileBai {
			if b.Rem[i] == 0 || b.WallProb[i] <= 0 {
				continue
			}
			tile := Tile(i)
			mob := b.WallProb[i] * discardMobility(tile) * p.V1MeldScale
			call := func(opts [][2]Tile, used int, prob float64) {
				best := draw
				for _, opt := range opts {
					post := h
					post[opt[0]]--
					post[opt[1]]--
					for di, n := range post[:TileBai] {
						if n == 0 {
							continue
						}
						child := post
						child[di]--
						sh := EvaluateHand13(&child, 1)
						old := sh.MinShanten < shape.MinShanten || sh.Baotou || sh.MinBTShanten < shape.MinBTShanten
						if !old && sh.StdShanten >= shape.StdShanten && sh.StdBTShanten >= shape.StdBTShanten {
							continue
						}
						if !old {
							masked++
						}
						best = math.Max(best, s.evalV0WithEval(&v, &b, &child, &sh, 1, used, w-4))
					}
				}
				if best > draw {
					mass += prob
					gain += prob * (best - draw)
				}
			}
			if h[i] >= 2 {
				call([][2]Tile{{tile, tile}}, 0, math.Min(.24, 3*mob*b.TableSuitMob[tile.Suit()]))
			}
			call(LegalChiOptions(&h, tile), 1, math.Min(.10, mob*b.LeftSuitMob[tile.Suit()]))
		}
		if mass > .65 {
			gain *= .65 / mass
		}
		want := frozen + surv*gain
		p.EnableS1AtSh3 = true
		wide := NewMathSolverWithParams(p)
		got := wide.evalV1(&v, &b, &h, 0, 0, w)
		if masked == 0 || gain <= 0 || math.Abs(got-want) > 1e-9 {
			t.Errorf("A1=%t masked=%d draw-only=%.12f S1=%.12f want=%.12f", a1, masked, frozen, got, want)
		}
		blocked := b
		clear(blocked.TableSuitMob[:])
		clear(blocked.LeftSuitMob[:])
		if wide.evalV1(&v, &blocked, &h, 0, 0, w) != s.evalV1(&v, &blocked, &h, 0, 0, w) {
			t.Fatal("zero public mobility still gave a claim premium")
		}
		for _, live := range []int{0, 3, 4, 7} {
			if wide.evalV1(&v, &b, &h, 0, 0, live) != s.evalV1(&v, &b, &h, 0, 0, live) {
				t.Fatalf("priced a claim outside the modeled horizon: %d", live)
			}
		}
		wide.Params.EnableV1Shanten3 = false
		s.Params.EnableV1Shanten3 = false
		if wide.evalV1(&v, &b, &h, 0, 0, w) != s.evalV1(&v, &b, &h, 0, 0, w) {
			t.Fatal("W1 bypassed the V1 depth ceiling")
		}
	}
}

func TestV8W3Archive(t *testing.T) {
	for _, tc := range []struct {
		id   string
		kind ActionKind
		tile string
	}{
		{"r8_1303", ActChi, "2b"}, {"r40_598", ActPeng, "6t"},
	} {
		v := v8Fixture(t, tc.id)
		p := V7SolverParams()
		p.EnableBaotouPostMeldGang = true
		s := NewMathSolverWithParams(p)
		a := s.Decide(&v)
		if a.Kind != tc.kind {
			t.Errorf("%s: got %+v, want %v", tc.id, a, tc.kind)
			continue
		}
		kind, c0, c1 := MeldPeng, v.LastDiscard, v.LastDiscard
		if a.Kind == ActChi {
			kind, c0, c1 = MeldChi, a.ChiTiles[0], a.ChiTiles[1]
			if c0 != mustTile(t, "3b") || c1 != mustTile(t, "4b") {
				t.Fatal("wrong chi option", a)
			}
		}
		h := v.Hand
		h[c0]--
		h[c1]--
		post, ok := postMeldView(&v, &h, kind, c0, c1, false, v.LastDiscardSeat)
		if !ok {
			t.Fatal("missing public claim")
		}
		gang := s.Decide(&post)
		if gang.Kind != ActBuGang || gang.Tile != mustTile(t, tc.tile) {
			t.Errorf("%s: continuation %+v", tc.id, gang)
		}
		root, rebuilt := BuildBeliefWithParams(&v, &p), BuildBeliefWithParams(&post, &p)
		want := s.evalGangEV(&post, &root, mustTile(t, tc.tile), false)
		broad := s.evalGangEV(&post, &rebuilt, mustTile(t, tc.tile), false)
		if math.Abs(want-broad) < .01 {
			t.Fatal("fixture must distinguish the beliefs", want, broad)
		}
		for _, old := range []bool{false, true} {
			s.Params.EnableResponsePostMeldGang = old
			val := s.responsePostMeldGang(&v, &root, &h, kind, c0, c1, false, 0)
			if math.Abs(want-val) > 1e-9 {
				t.Fatalf("%s B=%t: raw %g, root %g, rebuilt %g", tc.id, old, val, want, broad)
			}
		}
	}
}

func TestV8W3StrictIsResponseOnly(t *testing.T) {
	// A one-tile perturbation, not an observed decision. The physical
	// post-peng bu remains legal, but leaves sh=1, outside W3.
	v := v8Fixture(t, "r40_598")
	v.Hand[mustTile(t, "4b")]--
	v.Hand[mustTile(t, "1w")]++
	h := v.Hand
	target := v.LastDiscard
	h[target] -= 2
	post, ok := postMeldView(&v, &h, MeldPeng, target, target, false, v.LastDiscardSeat)
	if !ok {
		t.Fatal("unproven peng")
	}
	g := mustTile(t, "6t")
	after := h
	after[g]--
	if e := EvaluateHand13(&after, len(post.Melds[v.Seat])); e.Baotou || e.MinShanten != 1 {
		t.Fatal("expected a nonready successor", e)
	}
	for _, mode := range []struct {
		b, w bool
		want ActionKind
	}{{false, false, ActPass}, {true, false, ActPeng}, {false, true, ActPass}, {true, true, ActPass}} {
		p := V7SolverParams()
		p.EnableResponsePostMeldGang, p.EnableBaotouPostMeldGang = mode.b, mode.w
		s := NewMathSolverWithParams(p)
		if a := s.Decide(&v); a.Kind != mode.want {
			t.Fatalf("B=%t W3=%t: %+v", mode.b, mode.w, a)
		}
		b := BuildBeliefWithParams(&v, &p)
		q := s.responsePostMeldGang(&v, &b, &h, MeldPeng, target, target, false, 0)
		if math.IsInf(q, -1) != (mode.w || !mode.b) {
			t.Fatalf("mode=%+v invalid response EV %g", mode, q)
		}
		if a := s.Decide(&post); a.Kind != ActBuGang || a.Tile != g {
			t.Fatalf("W3 leaked into an actual draw: %+v", a)
		}
	}
}
