package mathai_test

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

type latencyCorpus struct {
	solver *mathai.MathSolver
	views  []mathai.GameView
}

func (p *latencyCorpus) Name() string { return "fixed-corpus" }
func (p *latencyCorpus) Decide(v *mathai.GameView) mathai.Action {
	snap := *v
	for i := range 4 {
		snap.Melds[i] = slices.Clone(v.Melds[i])
		snap.Discards[i] = slices.Clone(v.Discards[i])
	}
	p.views = append(p.views, snap)
	return p.solver.Decide(v)
}

// Run with -run ^$ -bench ^BenchmarkV7DecisionLatency$ -benchtime=1x, without -race.
// All variants see the same legal information. Rotate their order on each
// frame; don't mistake this single-process compute budget for network latency.
func BenchmarkV7DecisionLatency(b *testing.B) {
	p := benchpreset.V7Phase1()
	p.EnableExactMeldBaotou, p.UsePassSh1S1Scale, p.EnableImmDrawTenpaiSwitch, p.EnableTenpaiMeldExactUnion = true, true, true, true
	p.PassSh1S1Scale, p.QiduiFirstStepScale, p.QiduiRateScaleJ2, p.EnableCondWhiteCircle = .25, .85, .50, true
	p.V2ChildTopK = 2
	k2 := mathai.NewMathSolverWithParams(p)
	p.V2ChildTopK = 3
	benchmarkDecisionLatency(b, latencyVariant{"V6", mathai.NewV6MathSolver()}, latencyVariant{"K2", k2}, latencyVariant{"K3", mathai.NewMathSolverWithParams(p)})
}

// Unlike the original all-flags benchmark above, each candidate differs
// from the P1 control by just one experimental setting.
func BenchmarkV7Sprint2DecisionLatency(b *testing.B) {
	p := benchpreset.V7Phase1()
	h6, k2 := p, p
	h6.EnablePassPengChiOption = true
	k2.V2ChildTopK = 2
	benchmarkDecisionLatency(b, latencyVariant{"P1", mathai.NewMathSolverWithParams(p)}, latencyVariant{"H6", mathai.NewMathSolverWithParams(h6)}, latencyVariant{"K2-only", mathai.NewMathSolverWithParams(k2)})
}

func BenchmarkV7CandidateDecisionLatency(b *testing.B) {
	benchmarkDecisionLatency(b, latencyVariant{"V6", mathai.NewV6MathSolver()},
		latencyVariant{"P1", mathai.NewMathSolverWithParams(benchpreset.V7Phase1())},
		latencyVariant{"v7_cand", mathai.NewMathSolverWithParams(benchpreset.V7Candidate())})
}

// Keep the historical V7 budget on its named constructor as the live default changes.
func BenchmarkV7ChampionDecisionLatency(b *testing.B) {
	p99 := benchmarkDecisionLatency(b, latencyVariant{"V6", mathai.NewV6MathSolver()}, latencyVariant{"V7", mathai.NewV7MathSolver()})
	if p99[1][0] >= 25*time.Millisecond || p99[1][1] >= 20*time.Millisecond {
		b.Fatalf("V7 missed its production CPU budget: draw=%s response=%s", p99[1][0], p99[1][1])
	}
}

type latencyVariant struct {
	name   string
	solver *mathai.MathSolver
}

func benchmarkDecisionLatency(b *testing.B, variants ...latencyVariant) [][2]time.Duration {
	return benchmarkLatencyAgainst(b, mathai.NewV6MathSolver(), variants...)
}

func benchmarkLatencyAgainst(b *testing.B, control *mathai.MathSolver, variants ...latencyVariant) [][2]time.Duration {
	c := &latencyCorpus{solver: control}
	for i := range 4 {
		mathai.NewSimulator(mathai.DefaultRuleConfig()).PlayMatch([4]mathai.Player{c, c, c, c}, uint64(500001+17*i))
	}
	samples := make([][2][]time.Duration, len(variants))
	b.ResetTimer()
	for range b.N {
		for i := range c.views {
			v := &c.views[i]
			phase := 0
			if v.Phase != "draw" {
				phase = 1
			}
			for j := range variants {
				k := (i + j) % len(variants)
				start := time.Now()
				variants[k].solver.Decide(v)
				samples[k][phase] = append(samples[k][phase], time.Since(start))
			}
		}
	}
	b.StopTimer()
	p99 := make([][2]time.Duration, len(variants))
	for i, variant := range variants {
		for j, phase := range []string{"draw", "response"} {
			ss := samples[i][j]
			if len(ss) == 0 {
				b.Fatalf("missing %s samples for %s", phase, variant.name)
			}
			slices.Sort(ss)
			for _, percentile := range [...]int{50, 95, 99} {
				value := ss[(percentile*len(ss)-1)/100]
				b.ReportMetric(float64(value)/float64(time.Millisecond), fmt.Sprintf("%s-%s-ms/p%d", variant.name, phase, percentile))
				if percentile == 99 {
					p99[i][j] = value
				}
			}
			b.ReportMetric(float64(len(ss)/b.N), phase+"-frames/corpus")
		}
	}
	return p99
}
