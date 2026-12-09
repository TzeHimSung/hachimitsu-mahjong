package mathai_test

import (
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// No race instrumentation. The trajectory is always played by frozen V7;
// a candidate cannot buy lower latency by changing which frames are measured.
func BenchmarkV8DecisionLatency(b *testing.B) {
	benchmarkV8Presets(b, "v8_a", "v8_b", "v8_c", "v8_d", "v8_e", "v8_all")
}

// The second wave uses the same frozen trajectory and rotation as Sprint 1.
func BenchmarkV8SecondWaveLatency(b *testing.B) {
	benchmarkV8Presets(b, "v8_s2_core", "v8_w1", "v8_w2", "v8_w3", "v8_s2_plus_w123", "v8_v2sh1", "v8_samesh1")
}

func BenchmarkV8CandidateLatency(b *testing.B) {
	benchmarkV8Presets(b, "v8_cand", "v8_cand_noe")
}

func BenchmarkV8ChampionDecisionLatency(b *testing.B) {
	v7 := mathai.NewV7MathSolver()
	p99 := benchmarkLatencyAgainst(b, v7, latencyVariant{"v7", v7}, latencyVariant{"v8", mathai.NewFullMathSolver()})
	if p99[1][0] >= 25*time.Millisecond || p99[1][1] >= 20*time.Millisecond {
		b.Fatalf("V8 missed its production CPU budget: draw=%s response=%s", p99[1][0], p99[1][1])
	}
}

func benchmarkV8Presets(b *testing.B, names ...string) {
	b.Helper()
	variants := []latencyVariant{{"v7", mathai.NewV7MathSolver()}}
	for _, name := range names {
		p, ok := benchpreset.V8(name)
		if !ok {
			b.Fatal(name)
		}
		variants = append(variants, latencyVariant{name, mathai.NewMathSolverWithParams(p)})
	}
	benchmarkLatencyAgainst(b, mathai.NewV7MathSolver(), variants...)
}
