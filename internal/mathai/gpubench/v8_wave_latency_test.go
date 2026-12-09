package gpubench_test

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func secondWaveViews(t testing.TB) []mathai.GameView {
	t.Helper()
	var views []mathai.GameView
	var acts []mathai.Action
	p := &recordingPlayer{inner: namedSolver{"v7", mathai.NewV7MathSolver()}, views: &views, acts: &acts}
	for i := range 4 {
		mathai.NewSimulator(mathai.DefaultRuleConfig()).PlayMatch([4]mathai.Player{p, p, p, p}, uint64(500001+17*i))
	}
	if len(views) != 1341 {
		t.Fatalf("frozen corpus changed: %d", len(views))
	}
	return views
}

func TestV8SecondWaveGPUCorpus(t *testing.T) {
	checkV8GPUCorpus(t, "v8_w1", "v8_w2", "v8_w3", "v8_v2sh1", "v8_samesh1", "v8_s2_a1e", "v8_s2_core", "v8_s2_core_d1", "v8_s2_plus_w1", "v8_s2_plus_w2", "v8_s2_plus_w3", "v8_s2_plus_w12", "v8_s2_plus_w123", "v8_s2_plus_w123_d1")
}

func TestV8CandidateGPUCorpus(t *testing.T) {
	checkV8GPUCorpus(t, "v8_cand", "v8_cand_noe")
}

func TestV8ChampionGPUCorpus(t *testing.T) {
	checkV8GPUCorpus(t, "v8")
}

func checkV8GPUCorpus(t *testing.T, names ...string) {
	t.Helper()
	if testing.Short() {
		t.Skip("explicit full-trajectory decision check")
	}
	views := secondWaveViews(t)
	gv, eng := gpuViews(views), openTestEngine(t)
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			p, ok := benchpreset.V8(name)
			if !ok {
				t.Fatal(name)
			}
			var m v8Matches
			m.check(t, name, eng, p, views, gv)
			t.Logf("%d/%d identical; %d responses; %d final-tier discard ties (max gap %.12g)", m.raw, m.total, m.windows, m.ties, m.maxGap)
		})
	}
}

// This times EvalViews including host/device transfers on identical frames;
// it neither generates GPU matches nor estimates playing strength.
func BenchmarkV8SecondWaveGPU1341(b *testing.B) {
	gv := gpuViews(secondWaveViews(b))
	names := []string{"v7", "v8_s2_core", "v8_w1", "v8_w2", "v8_w3", "v8_s2_plus_w123", "v8_v2sh1", "v8_samesh1"}
	dev := make([]gpubench.GpuSolverParams, len(names))
	for i, name := range names {
		p := mathai.V7SolverParams()
		if name != "v7" {
			var ok bool
			p, ok = benchpreset.V8(name)
			if !ok {
				b.Fatal(name)
			}
		}
		dev[i] = gpubench.ParamsToGPU(p)
	}
	eng, err := gpubench.NewEngine(0)
	if err != nil {
		b.Fatal(err)
	}
	defer eng.Close()
	samples := make([][]time.Duration, len(names))
	run := func(k int) time.Duration {
		start := time.Now()
		a, err := eng.EvalViews(gv, dev[k])
		elapsed := time.Since(start)
		if err != nil || len(a) != len(gv) {
			b.Fatalf("%s: %d actions, err=%v", names[k], len(a), err)
		}
		return elapsed
	}
	for k := range names {
		run(k)
	}
	b.ResetTimer()
	for range b.N {
		for r := range 7 {
			for j := range names {
				k := (r + j) % len(names)
				samples[k] = append(samples[k], run(k))
			}
		}
	}
	b.StopTimer()
	for k, name := range names {
		slices.Sort(samples[k])
		b.ReportMetric(float64(samples[k][len(samples[k])/2])/float64(time.Millisecond), fmt.Sprintf("%s-ms/1341frames", name))
	}
}
