package gpubench_test

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func v8DecisionCases(t *testing.T) []mathai.GameView {
	t.Helper()
	raw, err := os.ReadFile("../testdata/v8_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var data map[string]mathai.GameView
	if err := json.Unmarshal(raw, &data); err != nil {
		t.Fatal(err)
	}
	var views []mathai.GameView
	// r32_550 and r1_295 are pre-opponent-draw belief views, not legal
	// decisions for the observing seat. Use real response windows from those
	// same rounds here to cover interactions with D2 and the historical gang.
	for _, k := range []string{"r7_610", "r8_1303", "r40_598", "r1_25", "r1_269", "r16_1217", "r32_527", "r1_278", "s1_1248", "e3_563"} {
		v, ok := data[k]
		if !ok {
			t.Fatal(k)
		}
		views = append(views, v)
		v.Config.YouCaiBiKao = true
		views = append(views, v)
	}
	return views
}

func gpuViews(views []mathai.GameView) []gpubench.GpuView {
	gv := make([]gpubench.GpuView, len(views))
	for i := range views {
		gv[i] = gpubench.ViewToGPU(&views[i])
	}
	return gv
}

type v8Matches struct {
	raw, ties, windows, total int
	maxGap                    float64
}

func (m *v8Matches) check(t *testing.T, name string, eng *gpubench.Engine, p mathai.SolverParams, views []mathai.GameView, gv []gpubench.GpuView) {
	t.Helper()
	a, err := eng.EvalViews(gv, gpubench.ParamsToGPU(p))
	if err != nil || len(a) != len(views) {
		t.Fatalf("%s: GPU views=%d err=%v", name, len(a), err)
	}
	s := mathai.NewMathSolverWithParams(p)
	for i := range views {
		v := &views[i]
		c := s.Decide(v)
		m.total++
		if v.Phase != "draw" {
			m.windows++
		}
		if actionsEqual(c, a[i]) {
			m.raw++
			continue
		}
		if c.Kind == mathai.ActDiscard && a[i].Kind == int32(mathai.ActDiscard) {
			d, ok := s.DiscardValueGap(v, c.Tile, mathai.Tile(a[i].Tile))
			if ok && math.Abs(d) <= 1e-9 {
				m.ties++
				m.maxGap = math.Max(m.maxGap, math.Abs(d))
				continue
			}
			t.Fatalf("%s frame %d discard difference: EV gap=%g comparable=%v CPU=%+v GPU=%+v view=%+v", name, i, d, ok, c, a[i], v)
		}
		t.Fatalf("%s frame %d phase=%s CPU=%+v GPU=%+v view=%+v", name, i, v.Phase, c, a[i], v)
	}
}

// Compare all named policies on the same public frames, not on diverging rollouts.
func TestV8GPUDecisionParity(t *testing.T) {
	eng := openTestEngine(t)
	views := v8DecisionCases(t)
	limit := 320
	if testing.Short() {
		limit = 48
	}
	for y := range 2 {
		cfg := mathai.DefaultRuleConfig()
		cfg.YouCaiBiKao = y == 1
		var vs []mathai.GameView
		var acts []mathai.Action
		p := &recordingPlayer{inner: namedSolver{"v7", mathai.NewV7MathSolver()}, views: &vs, acts: &acts}
		mathai.NewSimulator(cfg).PlayMatch([4]mathai.Player{p, p, p, p}, uint64(800021+17*y))
		// Spread the sample across the whole match, including the final hand.
		n := min(len(vs), limit)
		for i := range n {
			views = append(views, vs[i*len(vs)/n])
		}
	}
	gv := gpuViews(views)
	for _, name := range []string{"v7", "v8_a1", "v8_a2", "v8_a", "v8_b", "v8_c1", "v8_c", "v8_d1", "v8_d2", "v8_d3a", "v8_d3b", "v8_d", "v8_e", "v8_core", "v8_all"} {
		t.Run(name, func(t *testing.T) {
			p := mathai.V7SolverParams()
			if name != "v7" {
				var ok bool
				p, ok = benchpreset.V8(name)
				if !ok {
					t.Fatal(name)
				}
			}
			var m v8Matches
			m.check(t, name, eng, p, views, gv)
			t.Logf("identical %d/%d; response %d/%d; discard ties %d, max gap %.12g", m.raw, m.total, m.windows, m.windows, m.ties, m.maxGap)
		})
	}
}

// C2 is the pre-existing EnableExactGangEval bit. Exercise all 2^10 vectors,
// including C2 by itself, for both rule modes. This is a decision test, not self-play.
func TestV8GPUAllMasks(t *testing.T) {
	if testing.Short() {
		t.Skip("explicit exhaustive RTX decision gate")
	}
	eng := openTestEngine(t)
	views := v8DecisionCases(t)
	gv := gpuViews(views)
	var stats v8Matches
	for mask := range 1 << 10 {
		on := func(bit int) bool { return mask&(1<<bit) != 0 }
		p := mathai.V7SolverParams()
		p.EnableBranchWiseDrawImp, p.EnableBranchWiseS1Imp = on(0), on(1)
		p.EnableResponsePostMeldGang, p.EnableFreeMingGang, p.EnableExactGangEval = on(2), on(3), on(4)
		p.DisableHistoricalGangFanTax, p.EnableExactMeld4Belief, p.CalibrateLive50Fan, p.CalibrateLive50Hazard = on(5), on(6), on(7), on(8)
		p.EnablePassV1AtSh2 = on(9)
		stats.check(t, fmt.Sprintf("mask=%03x", mask), eng, p, views, gv)
	}
	t.Logf("1024 masks; identical %d/%d; response %d/%d; discard ties %d, max gap %.12g", stats.raw, stats.total, stats.windows, stats.windows, stats.ties, stats.maxGap)
}

func TestV8ABIAppendOnly(t *testing.T) {
	var g gpubench.GpuSolverParams
	first := unsafe.Offsetof(g.EnableBranchWiseDrawImp)
	if first != 372 || unsafe.Offsetof(g.EnablePassV1AtSh2) != first+8*4 ||
		unsafe.Offsetof(g.EnableS1AtSh3) != 408 || unsafe.Offsetof(g.EnableV1MeldAndPassAtSh3) != 412 ||
		unsafe.Offsetof(g.EnableBaotouPostMeldGang) != 416 || unsafe.Offsetof(g.SameShantenV1Core) != 420 ||
		unsafe.Offsetof(g.EnableRiverMobility) != 424 || unsafe.Sizeof(g) != 428 || unsafe.Alignof(g) != 4 {
		t.Fatalf("unexpected GPU solver layout: first=%d last=%d bytes=%d alignment=%d", first, unsafe.Offsetof(g.EnableBaotouPostMeldGang), unsafe.Sizeof(g), unsafe.Alignof(g))
	}
}
