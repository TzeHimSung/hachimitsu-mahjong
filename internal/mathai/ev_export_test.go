package mathai

import "testing"

func TestDecideWithEVParityWithDecide(t *testing.T) {
	sim := NewSimulator(DefaultRuleConfig())
	solver := NewFullMathSolver()
	checked := 0
	p := &evParityPlayer{t: t, solver: solver, checked: &checked}
	for seed := uint64(97401); seed < 97405; seed++ {
		sim.PlayMatch([4]Player{p, p, p, p}, seed)
	}
	if checked < 1000 {
		t.Fatalf("expected >= 1000 frames checked, got %d", checked)
	}
	t.Logf("verified DecideWithEV == Decide across %d V8 frames", checked)
}

type evParityPlayer struct {
	t       *testing.T
	solver  *MathSolver
	checked *int
}

func (p *evParityPlayer) Name() string { return "ev_parity" }

func (p *evParityPlayer) Decide(v *GameView) Action {
	*p.checked++
	want := p.solver.Decide(v)
	got := p.solver.DecideWithEV(v)
	if got.Action != want {
		p.t.Fatalf("DecideWithEV mismatch: got %+v want %+v (phase=%s)", got.Action, want, v.Phase)
	}
	return want
}
