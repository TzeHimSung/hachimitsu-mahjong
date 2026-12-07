package mathai

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"
)

func chiArgmaxView(t *testing.T, name string) GameView {
	t.Helper()
	raw, err := os.ReadFile("testdata/v7_chi_argmax.json")
	if err != nil {
		t.Fatal(err)
	}
	var frames map[string]WireSnapshot
	if err := json.Unmarshal(raw, &frames); err != nil {
		t.Fatal(err)
	}
	v, eligible, err := frames[name].DecisionView(DefaultRuleConfig())
	if err != nil || !eligible || v.Hand.Total() != 13 || v.Hand[v.LastDiscard] >= 2 {
		t.Fatalf("not a legal chi-only witness: eligible=%t err=%v hand=%v", eligible, err, v.Hand)
	}
	return v
}

func TestExactChiArgmax(t *testing.T) {
	v := chiArgmaxView(t, "gain")
	opts := LegalChiOptions(&v.Hand, v.LastDiscard)
	wantOpts := [][2]Tile{{TileWan1, TileWan1 + 2}, {TileWan1 + 2, TileWan1 + 3}}
	if !slices.Equal(opts, wantOpts) {
		t.Fatalf("chi options: %v", opts)
	}

	p := V6SolverParams()
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	pass := s.evalImmediateDraw(&v, &b, &v.Hand, 0, 0, v.LiveWall(), 0, 0, p.EnableV1MeldDecision)
	var values [2]float64
	for i := range opts {
		// Score each singleton without a gate; this oracle does not rank the options.
		a, ev := s.bestChiOption(&v, &b, opts[i:i+1], 0, 0, v.LiveWall(), math.Inf(-1), false)
		if a.Kind != ActChi || a.ChiTiles != opts[i] {
			t.Fatalf("failed to score option %v", opts[i])
		}
		values[i] = ev
	}
	margin := p.ChiCallMargin
	if math.Abs(pass-5.810258095062) > 1e-8 || math.Abs(values[0]-7.574025079742) > 1e-8 ||
		math.Abs(values[1]-7.757721775339) > 1e-8 ||
		!(values[0] > pass+margin && values[1] > values[0] && values[1] < values[0]+margin) {
		t.Fatalf("lost counterexample: pass=%g options=%v margin=%g", pass, values, margin)
	}
	t.Logf("pass=%.12f options=%v gap=%.12f margin=%g", pass, values, values[1]-values[0], margin)
	for _, h6 := range []bool{false, true} {
		for i, exact := range []bool{false, true} {
			p.EnablePassPengChiOption, p.EnableExactChiArgmax = h6, exact
			got := NewMathSolverWithParams(p).Decide(&v)
			want := Action{Kind: ActChi, Tile: v.LastDiscard, ChiTiles: opts[i]}
			if got != want {
				t.Errorf("H6=%t exact=%t: got %v, want %v", h6, exact, got, want)
			}
		}
	}
}

func TestExactChiArgmaxBoundaries(t *testing.T) {
	v := chiArgmaxView(t, "tie")
	p := V6SolverParams()
	p.EnableExactChiArgmax = true
	p.ChiCallMargin = 0
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	opts := LegalChiOptions(&v.Hand, v.LastDiscard)
	if len(opts) != 2 {
		t.Fatalf("want two options, got %v", opts)
	}
	score := func(options [][2]Tile, pass float64) (Action, float64) {
		return s.bestChiOption(&v, &b, options, 0, 0, v.LiveWall(), pass, true)
	}
	first, a := score(opts[:1], math.Inf(-1))
	second, bEV := score(opts[1:], math.Inf(-1))
	if first.Kind != ActChi || second.Kind != ActChi || a != bEV || s.Decide(&v) != first {
		t.Fatalf("lost exact equal-EV/first-in-order witness: %v %v, %v %v", first, a, second, bEV)
	}
	if got, ev := score([][2]Tile{opts[1], opts[0]}, math.Inf(-1)); got != second || ev != a {
		t.Fatalf("a tie must keep the first supplied option: %+v", got)
	}
	if got, ev := score(opts, a); got.Kind != ActPass || ev != a {
		t.Fatalf("entry equality must return pass and its value: %+v %g", got, ev)
	}
	if got, ev := score(nil, -12); got.Kind != ActPass || ev != -12 {
		t.Fatalf("empty option set did not preserve pass: %+v %g", got, ev)
	}

	w := chiArgmaxView(t, "discount")
	if s.Decide(&w).Kind != ActPass {
		t.Fatal("below-draw chi accepted at zero margin")
	}
	p.ChiCallMargin = -0.2
	want := Action{Kind: ActChi, Tile: w.LastDiscard, ChiTiles: [2]Tile{TileWan1 + 1, TileWan1 + 3}}
	if got := NewMathSolverWithParams(p).Decide(&w); got != want {
		t.Fatalf("signed entry margin should accept the discounted chi: %+v", got)
	}
}
