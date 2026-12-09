package mathai

import (
	"math"
	"testing"
)

func TestV8BranchDrawArchive(t *testing.T) {
	v := v8Fixture(t, "r7_610")
	p := V7SolverParams()
	for _, tc := range []struct {
		draw, meld bool
		want       string
	}{
		{false, false, "8b"}, {true, false, "西"}, {false, true, "8b"}, {true, true, "西"},
	} {
		p.EnableBranchWiseDrawImp, p.EnableBranchWiseS1Imp = tc.draw, tc.meld
		s := NewMathSolverWithParams(p)
		if a := s.Decide(&v); a.Kind != ActDiscard || a.Tile != mustTile(t, tc.want) {
			t.Errorf("draw=%t meld=%t: %+v, want discard %s", tc.draw, tc.meld, a, tc.want)
		}
	}
}

func TestV8PassDepthArchive(t *testing.T) {
	v := v8Fixture(t, "r16_1217")
	p := V7SolverParams()
	base := NewMathSolverWithParams(p)
	if a := base.Decide(&v); a.Kind != ActChi {
		t.Fatalf("V7 reference: %+v", a)
	}
	p.EnablePassV1AtSh2 = true
	s := NewMathSolverWithParams(p)
	if a := s.Decide(&v); a.Kind != ActPass {
		t.Errorf("depth-matched pass: got %+v", a)
	}
	b := BuildBeliefWithParams(&v, &p)
	open, used := len(v.Melds[v.Seat]), CountChiMelds(v.Melds[v.Seat])
	imm := func(s *MathSolver, wall int, useV1 bool) float64 {
		return s.evalImmediateDraw(&v, &b, &v.Hand, open, used, wall, 0, 0, useV1)
	}
	if val := imm(s, 0, true); val != b.DrawValue {
		t.Errorf("dead wall: %g, want %g", val, b.DrawValue)
	}
	if imm(base, v.LiveWall(), false) != imm(s, v.LiveWall(), false) {
		t.Error("E leaked into a V0 response")
	}
	s.Params.EnableV1MeldAtSh2 = false
	if v0, v1 := imm(base, v.LiveWall(), true), imm(s, v.LiveWall(), true); math.Abs(v0-v1) > 1e-11 {
		t.Errorf("E activated without its meld-side depth: %g != %g", v0, v1)
	}
}

func TestV8S1HonorsProtection(t *testing.T) {
	// A real closed hand after discarding 9w. A2 must not turn off the
	// existing seven-pairs guard merely to admit a standard-meld improvement.
	v := v8Fixture(t, "s1_1248")
	h := v.Hand
	h[mustTile(t, "9w")]--
	eval := func(protect, a2 bool) float64 {
		p := V7SolverParams()
		p.S1ProtectQidui, p.EnableBranchWiseS1Imp = protect, a2
		s := NewMathSolverWithParams(p)
		b := BuildBeliefWithParams(&v, &p)
		return s.evalV1(&v, &b, &h, 0, 0, v.LiveWall())
	}
	if a, b := eval(true, false), eval(true, true); a != b {
		t.Fatalf("A2 bypassed the seven-pairs guard: %g vs %g", a, b)
	}
	a, b := eval(false, false), eval(false, true)
	if math.Abs(a+1.448909147459) > 1e-9 || math.Abs(b+1.429546159895) > 1e-9 {
		t.Fatalf("unprotected S1 branch: %g -> %g", a, b)
	}
}

func TestV8BranchGainChecksOnlyActiveRoutes(t *testing.T) {
	parent := Hand13Eval{StdShanten: 4, QiduiShanten: 3, StdBTShanten: 5, QiduiBTShan: 4}
	for i, change := range []func(*Hand13Eval){
		func(e *Hand13Eval) { e.StdShanten-- }, func(e *Hand13Eval) { e.StdBTShanten-- }, func(e *Hand13Eval) { e.QiduiBTShan-- },
	} {
		child := parent
		change(&child)
		for _, bt := range []bool{false, true} {
			for _, closedQ := range []bool{false, true} {
				want := i == 0 || (bt && (i == 1 || closedQ))
				if parent.branchGain(&child, bt, closedQ) != want {
					t.Fatalf("route=%d bt=%t closed=%t", i, bt, closedQ)
				}
			}
		}
	}
}

func TestV8PassThreeToTwoClock(t *testing.T) {
	v := v8Fixture(t, "e3_563")
	p := V7SolverParams()
	p.EnablePassV1AtSh2 = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	open := len(v.Melds[v.Seat])
	chi := CountChiMelds(v.Melds[v.Seat])
	e := EvaluateHand13(&v.Hand, open)
	if e.MinShanten != 3 {
		t.Fatalf("archive changed: %+v", e)
	}
	// Independent enumeration with full hand evaluation, not the hot suit context.
	// Exactly one actual draw is charged before pricing the retained child.
	wall := v.LiveWall() - 1
	stay := s.evalV1Core(&v, &b, &v.Hand, &e, open, chi, wall)
	sum, mass, refined := 0., 0., 0
	for ti, prob := range b.WallProb {
		if prob <= 0 || v.Hand[ti] >= 4 {
			continue
		}
		value := stay
		h := v.Hand
		h[ti]++
		best, d := math.Inf(-1), NoTile
		for i, n := range h {
			if n == 0 || i == ti || i == TileBai {
				continue
			}
			child := h
			child[i]--
			ce := EvaluateHand13(&child, open)
			if ce.MinShanten >= e.MinShanten && !ce.Baotou && ce.MinBTShanten >= e.MinBTShanten && (open > 0 || ce.QiduiShanten >= e.QiduiShanten) {
				continue
			}
			score := s.evalV0WithEval(&v, &b, &child, &ce, open, chi, wall)
			if s.betterV0Child(score, best) {
				best, d = score, Tile(i)
			}
		}
		if d != NoTile {
			h[d]--
			ce := EvaluateHand13(&h, open)
			if ce.MinShanten == 2 && !ce.Baotou {
				refined++
				value = math.Max(value, s.evalV1(&v, &b, &h, open, chi, wall))
			} else {
				value = math.Max(value, s.evalV1Core(&v, &b, &h, &ce, open, chi, wall))
			}
		}
		sum += prob * value
		mass += prob
	}
	got := s.evalImmediateDraw(&v, &b, &v.Hand, open, chi, v.LiveWall(), 0, 0, true)
	if refined == 0 || math.Abs(got-sum/mass) > 1e-9 {
		t.Fatalf("refined=%d got=%g oracle=%g", refined, got, sum/mass)
	}
}
