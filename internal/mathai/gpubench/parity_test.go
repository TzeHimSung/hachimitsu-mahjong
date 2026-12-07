package gpubench_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"sync"
	"testing"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func openTestEngine(t *testing.T) *gpubench.Engine {
	t.Helper()
	eng, err := gpubench.NewEngine(0)
	if err != nil {
		t.Fatalf("NewEngine(0) failed: %v", err)
	}
	t.Logf("Initialized GPU Engine: %s", eng.DeviceSummary())
	t.Cleanup(func() { eng.Close() })
	return eng
}

func TestGPUAbiStructSizes(t *testing.T) {
	eng := openTestEngine(t)
	gpuSizes, err := eng.QueryABISizes()
	if err != nil {
		t.Fatalf("QueryABISizes: %v", err)
	}
	goSizes := [6]int32{
		int32(unsafe.Sizeof(gpubench.GpuRuleConfig{})),
		int32(unsafe.Sizeof(gpubench.GpuSolverParams{})),
		int32(unsafe.Sizeof(gpubench.GpuMeld{})),
		int32(unsafe.Sizeof(gpubench.GpuView{})),
		int32(unsafe.Sizeof(gpubench.GpuAction{})),
		int32(unsafe.Sizeof(gpubench.GpuMatchOut{})),
	}
	names := [6]string{"GpuRuleConfig", "GpuSolverParams", "GpuMeld", "GpuView", "GpuAction", "GpuMatchOut"}
	for i := range 6 {
		t.Logf("ABI sizeof(%s): Go=%d CUDA=%d", names[i], goSizes[i], gpuSizes[i])
		if goSizes[i] != gpuSizes[i] {
			t.Errorf("ABI mismatch for %s: Go=%d != CUDA=%d", names[i], goSizes[i], gpuSizes[i])
		}
	}
}

func cpuShuffledDeck(rng *rand.Rand) [136]uint8 {
	var wall [136]uint8
	idx := 0
	for t := range 34 {
		for range 4 {
			wall[idx] = uint8(t)
			idx++
		}
	}
	rng.Shuffle(len(wall), func(i, j int) {
		wall[i], wall[j] = wall[j], wall[i]
	})
	return wall
}

func TestGPUPCGWallBitIdentical(t *testing.T) {
	eng := openTestEngine(t)
	const baseSeed uint64 = 20261206
	const numSeeds = 500
	const rounds = 8

	gpuDecks, err := eng.VerifyPCGDecks(baseSeed, numSeeds, rounds)
	if err != nil {
		t.Fatalf("VerifyPCGDecks: %v", err)
	}
	if len(gpuDecks) != numSeeds*rounds {
		t.Fatalf("got %d decks, want %d", len(gpuDecks), numSeeds*rounds)
	}

	mismatches := 0
	for sIdx := range numSeeds {
		s := baseSeed + uint64(sIdx)
		rng := rand.New(rand.NewPCG(s, s^0x9e3779b97f4a7c15))
		for r := range rounds {
			want := cpuShuffledDeck(rng)
			got := gpuDecks[sIdx*rounds+r]
			if got != want {
				if mismatches < 3 {
					t.Errorf("deck mismatch seedIdx=%d round=%d: first diff got=%v want=%v", sIdx, r, got[:12], want[:12])
				}
				mismatches++
			}
		}
	}
	if mismatches > 0 {
		t.Fatalf("PCG64 wall mismatch in %d/%d decks", mismatches, numSeeds*rounds)
	}
	t.Logf("PASS: %d/%d PCG64 shuffled decks are 100%% bit-identical between Go CPU and RTX 5080!", numSeeds*rounds, numSeeds*rounds)
}

type namedSolver struct {
	name   string
	solver *mathai.MathSolver
}

func (n namedSolver) Name() string                       { return n.name }
func (n namedSolver) Decide(v *mathai.GameView) mathai.Action { return n.solver.Decide(v) }

type recordingPlayer struct {
	inner mathai.Player
	views *[]mathai.GameView
	acts  *[]mathai.Action
}

func (r *recordingPlayer) Name() string { return r.inner.Name() }
func (r *recordingPlayer) Decide(v *mathai.GameView) mathai.Action {
	act := r.inner.Decide(v)
	// Deep copy view slices so later mutations don't alias.
	vc := *v
	for s := range 4 {
		if len(v.Melds[s]) > 0 {
			vc.Melds[s] = append([]mathai.Meld(nil), v.Melds[s]...)
		}
		if len(v.Discards[s]) > 0 {
			vc.Discards[s] = append([]mathai.Tile(nil), v.Discards[s]...)
		}
	}
	*r.views = append(*r.views, vc)
	*r.acts = append(*r.acts, act)
	return act
}

func actionsEqual(a mathai.Action, g gpubench.GpuAction) bool {
	if int32(a.Kind) != g.Kind {
		return false
	}
	switch a.Kind {
	case mathai.ActPass, mathai.ActHu:
		return true
	case mathai.ActDiscard, mathai.ActPeng, mathai.ActAnGang, mathai.ActBuGang, mathai.ActMingGang:
		return int32(a.Tile) == g.Tile
	case mathai.ActChi:
		return int32(a.Tile) == g.Tile && int32(a.ChiTiles[0]) == g.Chi0 && int32(a.ChiTiles[1]) == g.Chi1
	default:
		return true
	}
}

func TestGPUVsCPUDecisionParity(t *testing.T) {
	eng := openTestEngine(t)

	v6All := mathai.V5SolverParams()
	v6All.ExactWinnerDealerBonus = true
	v6All.EnableTenpaiMeldBT = true
	v6All.TenpaiMeldBTScale = 0.70
	v6All.OpenBTLastRateBoost = 0.04
	v6All.CalibrateV0StdSpeed = true
	v6All.QiduiDeadPenalty = true
	v6All.QiduiRateScale = 0.85
	v6All.SmartMeldBonusQidui = true
	v6All.JokerPengBonus = 0.35
	v6All.JokerChiBonus = 0.20
	v6All.BaotouSkipPeng = true
	v6All.CalibrateLive240Hazard = true
	v6All.ProtectTenpaiFeed = true
	v6All.LateUpgradeBTScale = 0.08
	v6All.QiduiDisableAtJ1M0 = true
	v6All.EnableFullTenpaiInV0 = true
	v6All.EnableV1MeldAtSh2 = true
	v6All.EnableExactV2Sh1 = true
	v6All.QiduiScaleJ1Only = true

	cases := []struct {
		name   string
		params mathai.SolverParams
	}{
		{"V4_Frozen", mathai.V4SolverParams()},
		{"V5_Frozen", mathai.V5SolverParams()},
		{"V6_Champion", mathai.V6SolverParams()},
		{"V6_AllFlags", v6All},
	}

	cfg := mathai.DefaultRuleConfig()
	sim := mathai.NewSimulator(cfg)

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var views []mathai.GameView
			var cpuActs []mathai.Action
			baseSolver := namedSolver{name: tc.name, solver: mathai.NewMathSolverWithParams(tc.params)}
			rec := &recordingPlayer{inner: baseSolver, views: &views, acts: &cpuActs}
			players := [4]mathai.Player{rec, rec, rec, rec}

			// Simulate 8 full matches (64 rounds -> ~2,500-3,500 real GameViews covering draw/peng/chi/gang/piao/baotou/qidui)
			for m := range 8 {
				sim.PlayMatch(players, uint64(500001+m*17))
			}

			gviews := make([]gpubench.GpuView, len(views))
			for i := range views {
				gviews[i] = gpubench.ViewToGPU(&views[i])
			}
			gpuActs, err := eng.EvalViews(gviews, gpubench.ParamsToGPU(tc.params))
			if err != nil {
				t.Fatalf("EvalViews: %v", err)
			}

			phaseTotal := map[string]int{}
			phaseMatch := map[string]int{}
			totalMatch := 0
			mismatchLogged := 0
			for i := range views {
				ph := views[i].Phase
				phaseTotal[ph]++
				if actionsEqual(cpuActs[i], gpuActs[i]) {
					phaseMatch[ph]++
					totalMatch++
				} else if mismatchLogged < 15 {
					mismatchLogged++
					t.Logf("  MISMATCH #%d [%s] seat=%d dlr=%d wall=%d bt=%v piao=%d/%d catch=%v last=%d drawn=%d | CPU=%+v GPU=%+v",
						i, ph, views[i].Seat, views[i].Dealer, views[i].WallRemaining,
						views[i].PreDrawBaotou, views[i].ChainCount, views[i].ChainPiao,
						views[i].CatchPlay, views[i].LastDiscard, views[i].DrawnTile,
						cpuActs[i], gpuActs[i])
				}
			}

			pct := 100.0 * float64(totalMatch) / float64(len(views))
			t.Logf("[%s] Decision Parity: %d/%d = %.3f%% (draw=%d/%d, peng=%d/%d, chi=%d/%d)",
				tc.name, totalMatch, len(views), pct,
				phaseMatch["draw"], phaseTotal["draw"],
				phaseMatch["response_peng"], phaseTotal["response_peng"],
				phaseMatch["response_chi"], phaseTotal["response_chi"])
			minPct := 99.5
			if tc.name == "V6_AllFlags" {
				minPct = 99.3
			}
			if pct < minPct {
				t.Errorf("[%s] parity %.3f%% < %.1f%%", tc.name, pct, minPct)
			}
			if phaseTotal["response_peng"] > 0 && float64(phaseMatch["response_peng"])/float64(phaseTotal["response_peng"]) < 0.995 {
				t.Errorf("[%s] peng parity < 99.5%%", tc.name)
			}
			if phaseTotal["response_chi"] > 0 && float64(phaseMatch["response_chi"])/float64(phaseTotal["response_chi"]) < 0.995 {
				t.Errorf("[%s] chi parity < 99.5%%", tc.name)
			}
		})
	}
}

func TestGPUVsCPUMatchDistribution(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping CPU vs GPU match parity test in -short mode")
	}
	eng := openTestEngine(t)
	cfg := mathai.DefaultRuleConfig()
	const seedCount = 250 // 500 matches = 4,000 rounds (fast ~30s CPU, ~3s GPU)
	const baseSeed uint64 = 20261206

	pV5 := mathai.V5SolverParams()
	pV4 := mathai.V4SolverParams()

	// 1. Run GPU raw matches + summary
	gcfg := gpubench.GpuRuleConfig{BaseScore: int32(cfg.BaseScore), Rounds: int32(cfg.Rounds)}
	gA := gpubench.ParamsToGPU(pV5)
	gB := gpubench.ParamsToGPU(pV4)
	gpuOuts, err := eng.RunMatchesBatch(baseSeed+97, 1000003, seedCount, 0, gcfg, [4]gpubench.GpuSolverParams{gA, gB, gA, gB}, 0)
	if err != nil {
		t.Fatalf("RunMatchesBatch: %v", err)
	}
	gpuSum, err := eng.Run2v2Duplicate("V5 vs V4 (GPU 4k parity)", "V5", "V4", gA, gB, cfg, seedCount, baseSeed, 0)
	if err != nil {
		t.Fatalf("Run2v2Duplicate: %v", err)
	}
	t.Log(gpuSum.FormatReport())

	// 2. Run CPU exact same seeds across all CPU cores & count bit-identical 8-round matches!
	workers := runtime.GOMAXPROCS(0)
	jobs := make(chan int, seedCount)
	for sIdx := range seedCount {
		jobs <- sIdx
	}
	close(jobs)

	type cpuAcc struct {
		sumA, sumB                   float64
		winsA, winsB, pengA, chiA    int
		exactMatches, totalMatches   int
	}
	accs := make([]cpuAcc, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func(w int) {
			defer wg.Done()
			sim := mathai.NewSimulator(cfg)
			sA := namedSolver{name: "V5", solver: mathai.NewMathSolverWithParams(pV5)}
			sB := namedSolver{name: "V4", solver: mathai.NewMathSolverWithParams(pV4)}
			var a cpuAcc
			for sIdx := range jobs {
				seed := baseSeed + uint64(sIdx)*1000003 + 97
				for mirror := range 2 {
					var seated [4]mathai.Player
					var isA [4]bool
					if mirror == 0 {
						seated = [4]mathai.Player{sA, sB, sA, sB}
						isA = [4]bool{true, false, true, false}
					} else {
						seated = [4]mathai.Player{sB, sA, sB, sA}
						isA = [4]bool{false, true, false, true}
					}
					ms := sim.PlayMatch(seated, seed)
					gm := gpuOuts[2*sIdx+mirror]
					a.totalMatches++
					if int32(ms.Scores[0]) == gm.Scores[0] && int32(ms.Scores[1]) == gm.Scores[1] &&
						int32(ms.Scores[2]) == gm.Scores[2] && int32(ms.Scores[3]) == gm.Scores[3] {
						a.exactMatches++
					}
					for pos := range 4 {
						if isA[pos] {
							a.sumA += float64(ms.Scores[pos])
						} else {
							a.sumB += float64(ms.Scores[pos])
						}
					}
					for _, rd := range ms.Rounds {
						if rd.Winner >= 0 {
							if isA[rd.Winner] {
								a.winsA++
							} else {
								a.winsB++
							}
						}
						for pos := range 4 {
							if isA[pos] {
								a.pengA += int(rd.PengCount[pos])
								a.chiA += int(rd.ChiCount[pos])
							}
						}
					}
				}
			}
			accs[w] = a
		}(w)
	}
	wg.Wait()
	var cpuSumA, cpuSumB float64
	var cpuWinsA, cpuWinsB, cpuPengA, cpuChiA, exactM, totalM int
	for _, a := range accs {
		cpuSumA += a.sumA
		cpuSumB += a.sumB
		cpuWinsA += a.winsA
		cpuWinsB += a.winsB
		cpuPengA += a.pengA
		cpuChiA += a.chiA
		exactM += a.exactMatches
		totalM += a.totalMatches
	}
	cpuDiff := (cpuSumA - cpuSumB) / float64(seedCount*4)
	cpuAvgA := cpuSumA / float64(seedCount*4)
	exactPct := 100.0 * float64(exactM) / float64(totalM)
	winRateGap := math.Abs(float64(cpuWinsA-gpuSum.A.Wins)) / float64(seedCount*16*2) * 100.0
	pengGap := math.Abs(float64(cpuPengA-gpuSum.A.Pengs)) / float64(seedCount*16*2)
	chiGap := math.Abs(float64(cpuChiA-gpuSum.A.Chis)) / float64(seedCount*16*2)
	t.Logf("Exact 8-round match score identity (CPU == GPU all 4 seats): %d/%d = %.1f%%", exactM, totalM, exactPct)
	t.Logf("CPU 4k: AvgA=%+.3f PairedDiff=%+.3f WinsA=%d WinsB=%d PengA=%d ChiA=%d",
		cpuAvgA, cpuDiff, cpuWinsA, cpuWinsB, cpuPengA, cpuChiA)
	t.Logf("GPU 4k: AvgA=%+.3f PairedDiff=%+.3f WinsA=%d WinsB=%d PengA=%d ChiA=%d | ΔWin%%=%.2f%% ΔPeng/r=%.4f ΔChi/r=%.4f",
		gpuSum.A.AvgScore(), gpuSum.PairedDiff, gpuSum.A.Wins, gpuSum.B.Wins, gpuSum.A.Pengs, gpuSum.A.Chis, winRateGap, pengGap, chiGap)
	if exactPct < 20.0 {
		t.Errorf("Too few exact 8-round score matches (%.1f%% < 20%%) — possible simulator mismatch!", exactPct)
	}
	if winRateGap > 0.6 || pengGap > 0.015 || chiGap > 0.015 {
		t.Errorf("Distribution drift too large: ΔWin%%=%.2f%% ΔPeng/r=%.4f ΔChi/r=%.4f", winRateGap, pengGap, chiGap)
	}
	_ = fmt.Sprintf("")
}

func TestGPUThroughputProfile(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping RTX 5080 throughput benchmark in -short mode")
	}
	eng := openTestEngine(t)
	t.Logf("KernelAttrs: %s", eng.KernelStats())
	cfg := mathai.DefaultRuleConfig()
	pV4 := gpubench.ParamsToGPU(mathai.V4SolverParams())
	pV5 := gpubench.ParamsToGPU(mathai.V5SolverParams())

	// Saturate all 84 SMs of RTX 5080: 84 SMs * 256 threads/SM = 21,504 threads = 10,752 duplicate seeds = 172,032 rounds!
	for _, tc := range []struct {
		name  string
		a, b  gpubench.GpuSolverParams
		seeds int
		batch int
	}{
		{"V4_1seed", pV4, pV4, 1, 8192},
		{"V5_1seed", pV5, pV5, 1, 8192},
		{"V4_8192s_131k", pV4, pV4, 8192, 8192},
		{"V5_8192s_131k", pV5, pV5, 8192, 8192},
	} {
		s, err := eng.Run2v2Duplicate(tc.name, "A", "B", tc.a, tc.b, cfg, tc.seeds, 20261206, tc.batch)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		t.Logf("%-16s seeds=%5d rounds=%6d elapsed=%6.2fs  %8.0f rds/s  ryukyoku=%d winsA=%d winsB=%d",
			tc.name, tc.seeds, s.Rounds, s.Elapsed.Seconds(), s.RoundsPerSec(), s.Ryukyoku, s.A.Wins, s.B.Wins)
	}
}
