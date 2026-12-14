package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

type teamMetrics struct {
	name       string
	matches    int
	rounds     int
	sumScore   float64
	sumRank    float64
	sumPairW   float64
	firsts     int
	wins       int
	sumFan     int
	baotou     int
	piao       int
	doublePiao int
	gangKai    int
	qidui      int
	fourBai    int
	maxFan     int
	bigWin60   int
	bigLoss60  int

	// Stratified counters (per player-round): exact 0 / 1 / 2+ Joker + Dealer / NonDlr
	j0Rounds, j0Wins   int
	j0Delta, j0Fan     int
	j1Rounds, j1Wins   int
	j1Delta, j1Fan     int
	j2Rounds, j2Wins   int
	j2Delta, j2Fan     int
	dlrRounds, dlrWins int
	dlrDelta           int
	nonRounds, nonWins int
	nonDelta           int
}

type match2v2Summary struct {
	gpubench.RoomStats
	title        string
	seedCount    int
	matches      int
	rounds       int
	ryukyoku     int
	elapsed      time.Duration
	a, b         teamMetrics
	pairedDiff   float64 // mean(A - B) per match per seat
	pairedSE     float64 // standard error of (A - B) across duplicate blocks
	tStat        float64
	pValue       float64
	pairWinRateA float64 // A's pairwise win rate strictly vs B seats (head-to-head!)
	h2hElo500    float64
}

// run2v2Duplicate runs seedCount duplicate wall-seeds × 2 mirror matches ([A,B,A,B] & [B,A,B,A]).
// Total matches = seedCount * 2; total rounds = seedCount * 2 * cfg.Rounds.
func run2v2Duplicate(title string, pA, pB mathai.Player, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, workers int) match2v2Summary {
	start := time.Now()
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	// Warm DP table once before spawning goroutines.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	type seedOut struct {
		seedIndex  int
		scores     [2][4]int
		a, b       teamMetrics
		ryukyoku   int
		rounds     int
		h2hWinA    float64
		h2hPairs   int
		blockDiffA float64 // average (A_seat_score - B_seat_score) across the 2 mirror matches
	}

	jobs := make(chan int, min(seedCount, workers*8))
	results := make(chan seedOut, min(seedCount, workers*8))

	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			sim := mathai.NewSimulator(cfg)
			for sIdx := range jobs {
				seed := baseSeed + uint64(sIdx)*1000003 + 97
				out := seedOut{seedIndex: sIdx}
				// Mirror 0: [A, B, A, B] -> A is seats {0, 2}, B is seats {1, 3}
				// Mirror 1: [B, A, B, A] -> A is seats {1, 3}, B is seats {0, 2}
				for mirror := range 2 {
					var seated [4]mathai.Player
					var isA [4]bool
					if mirror == 0 {
						seated = [4]mathai.Player{pA, pB, pA, pB}
						isA = [4]bool{true, false, true, false}
					} else {
						seated = [4]mathai.Player{pB, pA, pB, pA}
						isA = [4]bool{false, true, false, true}
					}
					ms := sim.PlayMatch(seated, seed)
					out.scores[mirror] = ms.Scores

					var sumA, sumB float64
					for pos := range 4 {
						tm := &out.b
						if isA[pos] {
							tm = &out.a
							sumA += float64(ms.Scores[pos])
						} else {
							sumB += float64(ms.Scores[pos])
						}
						tm.matches++
						tm.sumScore += float64(ms.Scores[pos])
						tm.sumRank += ms.Ranks[pos]
						tm.sumPairW += ms.PairEloW[pos]
						if ms.Ranks[pos] == 1.0 {
							tm.firsts++
						}
						if ms.Scores[pos] >= 60 {
							tm.bigWin60++
						} else if ms.Scores[pos] <= -60 {
							tm.bigLoss60++
						}
					}
					// Direct head-to-head pairwise comparisons between the 2 A seats and 2 B seats (4 pairs/match).
					for i := range 4 {
						if !isA[i] {
							continue
						}
						for j := range 4 {
							if isA[j] {
								continue
							}
							out.h2hPairs++
							if ms.Scores[i] > ms.Scores[j] {
								out.h2hWinA += 1.0
							} else if ms.Scores[i] == ms.Scores[j] {
								out.h2hWinA += 0.5
							}
						}
					}
					out.blockDiffA += (sumA - sumB) / 4.0 // per-seat diff averaged across 2 mirrors

					for _, rd := range ms.Rounds {
						out.rounds++
						if rd.Winner < 0 {
							out.ryukyoku++
						}
						for pos := range 4 {
							tm := &out.b
							if isA[pos] {
								tm = &out.a
							}
							tm.rounds++
							d := rd.Delta[pos]
							switch rd.TotalJokers[pos] {
							case 0:
								tm.j0Rounds++
								tm.j0Delta += d
								if rd.Winner == pos {
									tm.j0Wins++
									tm.j0Fan += rd.Fan
								}
							case 1:
								tm.j1Rounds++
								tm.j1Delta += d
								if rd.Winner == pos {
									tm.j1Wins++
									tm.j1Fan += rd.Fan
								}
							default:
								tm.j2Rounds++
								tm.j2Delta += d
								if rd.Winner == pos {
									tm.j2Wins++
									tm.j2Fan += rd.Fan
								}
							}
							if pos == rd.Dealer {
								tm.dlrRounds++
								tm.dlrDelta += d
								if rd.Winner == pos {
									tm.dlrWins++
								}
							} else {
								tm.nonRounds++
								tm.nonDelta += d
								if rd.Winner == pos {
									tm.nonWins++
								}
							}
							if rd.Winner == pos {
								tm.wins++
								tm.sumFan += rd.Fan
								if rd.Fan > tm.maxFan {
									tm.maxFan = rd.Fan
								}
								if rd.IsBaotou {
									tm.baotou++
								}
								if rd.ChainPiao > 0 {
									tm.piao++
									if rd.ChainPiao >= 2 {
										tm.doublePiao++
									}
								}
								if rd.ChainCount > rd.ChainPiao {
									tm.gangKai++
								}
								if rd.IsQidui {
									tm.qidui++
								}
								if rd.IsFourBaiban {
									tm.fourBai++
								}
							}
						}
					}
				}
				results <- out
			}
		}()
	}

	go func() {
		for s := range seedCount {
			jobs <- s
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()

	var sum match2v2Summary
	sum.title = title
	sum.seedCount = seedCount
	sum.a.name = pA.Name()
	sum.b.name = pB.Name()

	diffs := make([]float64, 0, seedCount)
	var h2hWinA float64
	var h2hPairs int
	rooms := gpubench.New2v2Rooms(seedCount)
	for r := range results {
		for lane, scores := range r.scores {
			rooms.AddTable(r.seedIndex, lane, scores)
		}
		mergeTeam(&sum.a, &r.a)
		mergeTeam(&sum.b, &r.b)
		sum.ryukyoku += r.ryukyoku
		sum.rounds += r.rounds
		h2hWinA += r.h2hWinA
		h2hPairs += r.h2hPairs
		diffs = append(diffs, r.blockDiffA)
	}
	sum.RoomStats = rooms.Stats()
	sum.matches = seedCount * 2
	sum.elapsed = time.Since(start)

	if len(diffs) > 0 {
		mean := 0.0
		for _, d := range diffs {
			mean += d
		}
		mean /= float64(len(diffs))
		sum.pairedDiff = mean
		if len(diffs) > 1 {
			v := 0.0
			for _, d := range diffs {
				e := d - mean
				v += e * e
			}
			sum.pairedSE = math.Sqrt(v / float64(len(diffs)*(len(diffs)-1)))
			if sum.pairedSE > 0 {
				sum.tStat = mean / sum.pairedSE
				sum.pValue = math.Erfc(math.Abs(sum.tStat) / math.Sqrt2)
			}
		}
	}
	if h2hPairs > 0 {
		sum.pairWinRateA = h2hWinA / float64(h2hPairs)
		sum.h2hElo500 = mathai.PairwiseEloDiff(sum.pairWinRateA)
	}
	return sum
}

func mergeTeam(dst, src *teamMetrics) {
	dst.matches += src.matches
	dst.rounds += src.rounds
	dst.sumScore += src.sumScore
	dst.sumRank += src.sumRank
	dst.sumPairW += src.sumPairW
	dst.firsts += src.firsts
	dst.wins += src.wins
	dst.sumFan += src.sumFan
	dst.baotou += src.baotou
	dst.piao += src.piao
	dst.doublePiao += src.doublePiao
	dst.gangKai += src.gangKai
	dst.qidui += src.qidui
	dst.fourBai += src.fourBai
	if src.maxFan > dst.maxFan {
		dst.maxFan = src.maxFan
	}
	dst.bigWin60 += src.bigWin60
	dst.bigLoss60 += src.bigLoss60
	dst.j0Rounds += src.j0Rounds
	dst.j0Wins += src.j0Wins
	dst.j0Delta += src.j0Delta
	dst.j0Fan += src.j0Fan
	dst.j1Rounds += src.j1Rounds
	dst.j1Wins += src.j1Wins
	dst.j1Delta += src.j1Delta
	dst.j1Fan += src.j1Fan
	dst.j2Rounds += src.j2Rounds
	dst.j2Wins += src.j2Wins
	dst.j2Delta += src.j2Delta
	dst.j2Fan += src.j2Fan
	dst.dlrRounds += src.dlrRounds
	dst.dlrWins += src.dlrWins
	dst.dlrDelta += src.dlrDelta
	dst.nonRounds += src.nonRounds
	dst.nonWins += src.nonWins
	dst.nonDelta += src.nonDelta
}

func print2v2Summary(s match2v2Summary) {
	rps := float64(s.rounds) / math.Max(s.elapsed.Seconds(), 1e-6)
	fmt.Printf("\n========================================================================================================\n")
	fmt.Printf("%s | %d matches (%d rounds, %d duplicate seeds) | ryukyoku=%.1f%% | elapsed=%v (%.0f rounds/s)\n",
		s.title, s.matches, s.rounds, s.seedCount, float64(s.ryukyoku)/float64(max(s.rounds, 1))*100, s.elapsed.Round(time.Millisecond), rps)
	fmt.Printf("Paired Diff (A - B): %+.3f ± %.3f pts/match  |  t = %+.2f  (p = %.4g)  |  H2H PairW(A vs B) = %.2f%%  (ELO500 = %+.1f)\n",
		s.pairedDiff, s.pairedSE, s.tStat, s.pValue, s.pairWinRateA*100, s.h2hElo500)
	fmt.Print(s.FormatRoomReport())
	fmt.Printf("--------------------------------------------------------------------------------------------------------\n")
	fmt.Printf("%-18s %8s %7s %6s %7s %7s %6s %6s %7s %6s %6s %5s %5s %7s\n",
		"Team", "AvgScore", "AvgRank", "1st%", "PairW%", "Win%", "AvgFan", "BT%", "Piao/2P", "Gang", "7p", "4Bai", "MaxF", ">=60/<=-60")
	for _, tm := range []teamMetrics{s.a, s.b} {
		avgSc := tm.sumScore / float64(max(tm.matches, 1))
		avgRk := tm.sumRank / float64(max(tm.matches, 1))
		firstPct := float64(tm.firsts) / float64(max(tm.matches, 1)) * 100
		pairW := tm.sumPairW / float64(max(3*tm.matches, 1)) * 100
		winPct := float64(tm.wins) / float64(max(tm.rounds, 1)) * 100
		avgFan := 0.0
		btPct := 0.0
		if tm.wins > 0 {
			avgFan = float64(tm.sumFan) / float64(tm.wins)
			btPct = float64(tm.baotou) / float64(tm.wins) * 100
		}
		fmt.Printf("%-18s %+8.3f %7.4f %5.2f%% %6.2f%% %6.2f%% %6.3f %5.1f%% %4d/%-3d %6d %6d %5d %5d %4d/%-4d\n",
			tm.name, avgSc, avgRk, firstPct, pairW, winPct, avgFan, btPct,
			tm.piao, tm.doublePiao, tm.gangKai, tm.qidui, tm.fourBai, tm.maxFan, tm.bigWin60, tm.bigLoss60)
	}
	fmt.Printf("Stratified Breakdown (per player-round):\n")
	for _, tm := range []teamMetrics{s.a, s.b} {
		j0D := float64(tm.j0Delta) / float64(max(tm.j0Rounds, 1))
		j0W := float64(tm.j0Wins) / float64(max(tm.j0Rounds, 1)) * 100
		j1D := float64(tm.j1Delta) / float64(max(tm.j1Rounds, 1))
		j1W := float64(tm.j1Wins) / float64(max(tm.j1Rounds, 1)) * 100
		j2D := float64(tm.j2Delta) / float64(max(tm.j2Rounds, 1))
		j2W := float64(tm.j2Wins) / float64(max(tm.j2Rounds, 1)) * 100
		dD := float64(tm.dlrDelta) / float64(max(tm.dlrRounds, 1))
		dW := float64(tm.dlrWins) / float64(max(tm.dlrRounds, 1)) * 100
		nD := float64(tm.nonDelta) / float64(max(tm.nonRounds, 1))
		nW := float64(tm.nonWins) / float64(max(tm.nonRounds, 1)) * 100
		fmt.Printf("  %-16s | J=0: %+.3f (W %.2f%%) | J=1: %+.3f (W %.2f%%) | J=2+: %+.3f (W %.2f%%) | Dlr: %+.3f (%.2f%%) | Non: %+.3f (%.2f%%)\n",
			tm.name, j0D, j0W, j1D, j1W, j2D, j2W, dD, dW, nD, nW)
	}
}

func presetParams(name string) (mathai.SolverParams, bool) {
	v2 := mathai.V2SolverParams()
	switch name {
	case "v2":
		return v2, true
	case "v2_prune":
		p := v2
		p.PruneDominatedV1 = true
		return p, true
	case "h1_piao":
		p := v2
		p.PruneDominatedV1 = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		return p, true
	case "h1_piao_bold":
		p := v2
		p.PruneDominatedV1 = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.00
		p.PiaoLateMargin = 1.08
		p.PiaoLeadMargin = 1.16
		p.PiaoTrailMargin = 0.96
		p.FrozenHazardRatio = 0.58
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.05
		return p, true
	case "h2_shape":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.30
		return p, true
	case "h2_zeroj":
		p := v2
		p.PruneDominatedV1 = true
		p.ZeroJokerSpeedBoost = true
		p.ZeroJokerBTDamp = 0.80
		return p, true
	case "h2_opp":
		p := v2
		p.PruneDominatedV1 = true
		p.DealerKeepBonusBase = 4.8
		p.OppFanBase = 1.38
		p.OppFanPerJoker = 0.78
		p.OppProgShift = 12.0
		return p, true
	case "h2_all":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.30
		p.ZeroJokerSpeedBoost = true
		p.ZeroJokerBTDamp = 0.80
		p.DealerKeepBonusBase = 4.8
		p.OppFanBase = 1.38
		p.OppFanPerJoker = 0.78
		p.OppProgShift = 12.0
		return p, true
	case "h3_river":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableRiverReading = true
		p.RiverTenpaiWeight = 0.50
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.018
		p.FeedChiScale = 0.011
		return p, true
	case "i2_calm":
		// Calibrate true single-turn opponent hazard (~0.62x of V2's inflated mid-game lam).
		p := v2
		p.PruneDominatedV1 = true
		p.OppHazardScale = 0.62
		p.OppProgShift = 13.8
		return p, true
	case "i2_calm_mod":
		p := v2
		p.PruneDominatedV1 = true
		p.OppHazardScale = 0.75
		p.OppProgShift = 13.3
		return p, true
	case "i2_shape_plus":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.45
		p.ShapeOnBaotou = true
		p.QiduiDeadPenalty = true
		return p, true
	case "i2_meld_tight":
		p := v2
		p.PruneDominatedV1 = true
		p.PengCallMargin = 1.20
		p.ChiCallMargin = 1.50
		return p, true
	case "i2_meld_loose":
		p := v2
		p.PruneDominatedV1 = true
		p.PengCallMargin = -0.35
		p.ChiCallMargin = -0.35
		return p, true
	case "i2_river_zm":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.45
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		return p, true
	case "i2_dealer_hi":
		p := v2
		p.PruneDominatedV1 = true
		p.DealerKeepBonusBase = 5.5
		return p, true
	case "i2_combo_A":
		// Combine calm hazard + piao calibration + shape_plus + zero-mean river!
		p := v2
		p.PruneDominatedV1 = true
		p.OppHazardScale = 0.65
		p.OppProgShift = 13.6
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.03
		p.PiaoLateMargin = 1.15
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.98
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.42
		p.ShapeOnBaotou = true
		p.QiduiDeadPenalty = true
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.45
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		return p, true
	case "i2_combo_B":
		// Stronger high-fan pursuit (calm hazard + shape_plus + tighter low-EV meld calls + piao).
		p := v2
		p.PruneDominatedV1 = true
		p.OppHazardScale = 0.62
		p.OppProgShift = 13.8
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.02
		p.PiaoLateMargin = 1.12
		p.PiaoLeadMargin = 1.22
		p.PiaoTrailMargin = 0.98
		p.FrozenHazardRatio = 0.65
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.08
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.45
		p.ShapeOnBaotou = true
		p.QiduiDeadPenalty = true
		p.PengCallMargin = 0.80
		p.ChiCallMargin = 1.00
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.40
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.012
		p.FeedChiScale = 0.008
		return p, true
	case "s1_v1meld":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.55
		return p, true
	case "s1_v1meld_hi":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.85
		return p, true
	case "s2_tenpai_bt":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableTenpaiMeldBT = true
		p.V1MeldScale = 0.65
		return p, true
	case "s3_sh3_v1":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1Shanten3 = true
		return p, true
	case "s4_tenpai_up":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableTenpaiUpgrade = true
		return p, true
	case "v3_struct":
		// Combine all structural upgrades (S1+S2+S3+S4) + proven Stage 1/2 winners (h1_piao + h2_shape + i2_river_zm + 0-margin melds)!
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.60
		p.EnableTenpaiMeldBT = true
		p.EnableV1Shanten3 = true
		p.EnableTenpaiUpgrade = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.28
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.35
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		p.PengCallMargin = 0.0
		p.ChiCallMargin = 0.0
		return p, true
	case "v3_struct_pure":
		// Structural upgrades S1+S2+S4 + h1_piao + h2_shape (no sh3 slowdown, clean V2 meld margins).
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.60
		p.EnableTenpaiMeldBT = true
		p.EnableTenpaiUpgrade = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.28
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.35
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		return p, true
	case "v3_core":
		// Pure proven winners without S3 (faster): S1 (V1 meld backup) + H2_shape + H1_piao.
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.55
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.30
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		return p, true
	case "v3_clean":
		// All 5 proven positive winners: S1 + S3 (sh=3 V1) + H2_shape + H1_piao + I2_river_zm (no S2, no S4).
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.55
		p.EnableV1Shanten3 = true
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.30
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.35
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		return p, true
	case "v3_clean_m0":
		// Same as v3_clean + 0-margin meld calls (Peng=0.0, Chi=0.0).
		p, _ := presetParams("v3_clean")
		p.PengCallMargin = 0.0
		p.ChiCallMargin = 0.0
		return p, true
	case "i5_free_gang":
		p := v2
		p.PruneDominatedV1 = true
		p.AllowFreeGang = true
		return p, true
	case "i5_exact_tenpai":
		p := v2
		p.PruneDominatedV1 = true
		p.EnableExactTenpaiUp = true
		return p, true
	case "i5_s1_gang_piao":
		// Pure structural synergy (ZERO h2_shape distortion!): S1 (V1 meld backup) + S5 (FreeGang) + H1 (Piao)
		p := v2
		p.PruneDominatedV1 = true
		p.EnableV1MeldBackup = true
		p.V1MeldScale = 0.55
		p.AllowFreeGang = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		return p, true
	case "i5_full_clean":
		// S1 + S3 (sh=3 V1) + S5 (FreeGang) + S6 (ExactTenpaiUp) + H1 (Piao) + I2 (ZeroMeanRiver)
		p, _ := presetParams("i5_s1_gang_piao")
		p.EnableV1Shanten3 = true
		p.EnableExactTenpaiUp = true
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.35
		p.RiverSuitFeedWeight = 0.45
		p.FeedPengScale = 0.013
		p.FeedChiScale = 0.008
		return p, true
	case "s7_same_sh1":
		// S7: Exact same-shanten upgrades inside evalV1 for shanten == 1 (100% pure Bellman DP!)
		p := v2
		p.PruneDominatedV1 = true
		p.SameShantenV1MaxSh = 1
		return p, true
	case "s7_same_sh12":
		// S7+: Exact same-shanten upgrades inside evalV1 for shanten == 1 AND 2!
		p := v2
		p.PruneDominatedV1 = true
		p.SameShantenV1MaxSh = 2
		return p, true
	case "s7_same_sh1_imm":
		// S7 + S8 + S9: same-shanten upgrades in evalV1(sh=1) + evalImmediateDrawV0(sh=1) + MeldEvalTenpaiUp
		p := v2
		p.PruneDominatedV1 = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		p.MeldEvalTenpaiUp = true
		return p, true
	case "s1_qsafe_piao_gang":
		// Fix V3's -158 Qidui bleed: Qidui-protected S1 + S5 (FreeGang) + H1 (Smooth Piao)
		p, _ := presetParams("i5_s1_gang_piao")
		p.S1ProtectQidui = true
		return p, true
	case "v3_s7_combo":
		// Full pure Bellman DP synergy: S7 (same-shanten sh<=2) + S8 + S9 + S5 (FreeGang) + H1 (Smooth Piao) + Qidui-safe S1
		p, _ := presetParams("s1_qsafe_piao_gang")
		p.SameShantenV1MaxSh = 2
		p.SameShantenImmDraw = true
		p.MeldEvalTenpaiUp = true
		return p, true
	case "v3_s7_no_s1":
		// Pure Bellman DP WITHOUT S1 (zero Qidui distortion): S7 (sh<=2) + S8 + S9 + S5 (FreeGang) + H1 (Smooth Piao)
		p := v2
		p.PruneDominatedV1 = true
		p.SameShantenV1MaxSh = 2
		p.SameShantenImmDraw = true
		p.MeldEvalTenpaiUp = true
		p.AllowFreeGang = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		return p, true
	case "v3_s7_sh1_clean":
		// Pure Bellman DP (sh=1 same-shanten only, zero sh=2 Qidui bias): S7(sh=1) + S8 + S9 + S5(FreeGang) + H1(Smooth Piao) + H3(suit-only)
		p := v2
		p.PruneDominatedV1 = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		p.MeldEvalTenpaiUp = true
		p.AllowFreeGang = true
		p.UseSmoothPiaoMargin = true
		p.PiaoBaseMargin = 1.04
		p.PiaoLateMargin = 1.16
		p.PiaoLeadMargin = 1.24
		p.PiaoTrailMargin = 0.99
		p.FrozenHazardRatio = 0.68
		p.DynamicFrozenHazard = true
		p.UpgradeBTLeadMargin = 1.10
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.0
		p.RiverSuitFeedWeight = 0.35
		return p, true
	case "v3":
		return mathai.V3SolverParams(), true
	case "live_style":
		// Empirically modeled live aihangma.com 1600+ opponent profile (from 240 live open-hand rounds):
		// ~74% peng rate, ~38% chi rate, meld-to-piao enabled, fast open-hand tenpai at Turn ~6.5.
		p := mathai.V3SolverParams()
		p.EnableMeldToPiao = true
		p.UseEmpiricalLiveHazard = true
		p.PengCallMargin = -1.6
		p.ChiCallMargin = 0.05
		p.OpenBaotouBoost = 0.025
		return p, true
	case "v4_piao":
		// V4-A only: Meld-to-Piao (Peng/Chi -> discard 白板 -> 财飘爆头 x4)
		p := mathai.V3SolverParams()
		p.EnableMeldToPiao = true
		return p, true
	case "v4_v1meld":
		// V4-B only: Depth-matched exact evalV1 inside decideResponsePeng/Chi
		p := mathai.V3SolverParams()
		p.EnableV1MeldDecision = true
		return p, true
	case "v4_openbt":
		// V4-B2 only: Open-hand Baotou transition acceleration calibration (openMelds>=1 && j>=1)
		p := mathai.V3SolverParams()
		p.OpenBaotouBoost = 0.028
		return p, true
	case "v4_peng_fast":
		// V4-B3: OpenBaotouBoost + 0-margin Peng/Chi + EnableV1MeldDecision
		p := mathai.V3SolverParams()
		p.EnableV1MeldDecision = true
		p.OpenBaotouBoost = 0.028
		p.PengCallMargin = -0.35
		p.ChiCallMargin = 0.05
		return p, true
	case "v4_depth2_sh1":
		// V4-C1: Exact Depth-2 Top-K Bellman DP at shanten == 1 only (fast, Qidui/Gang-safe!)
		p := mathai.V3SolverParams()
		p.Depth2TopK = 3
		p.Depth2MaxSh = 1
		p.Depth2Margin = 2.2
		return p, true
	case "v4_depth2":
		// V4-C2: Exact Depth-2 Top-K Bellman DP at shanten 1..2 (Qidui/Gang-safe!)
		p := mathai.V3SolverParams()
		p.Depth2TopK = 3
		p.Depth2MaxSh = 2
		p.Depth2Margin = 2.2
		return p, true
	case "v4_livehaz":
		// V4-D only: Empirical 240-round live opponent pTenpai/condWin hazard calibration
		p := mathai.V3SolverParams()
		p.UseEmpiricalLiveHazard = true
		return p, true
	case "v4_dyndef":
		// V4-E only: Dynamic self-win-prob-weighted meld-denial defense + suit-activity river posterior
		p := mathai.V3SolverParams()
		p.DynamicDefenseFeed = true
		p.DefenseFeedScale = 1.8
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.0
		p.RiverSuitFeedWeight = 0.35
		return p, true
	case "v4_fast_core":
		// V4-A (Meld-to-Piao) + V4-D (Empirical Live Hazard) + V4-E (Dynamic 0-Joker Defense + Suit River)
		p := mathai.V3SolverParams()
		p.EnableMeldToPiao = true
		p.UseEmpiricalLiveHazard = true
		p.DynamicDefenseFeed = true
		p.DefenseFeedScale = 1.8
		p.EnableRiverReading = true
		p.ZeroMeanRiver = true
		p.RiverTenpaiWeight = 0.0
		p.RiverSuitFeedWeight = 0.35
		return p, true
	case "v4_fast_v1meld":
		// v4_fast_core + V4-B (Depth-matched exact evalV1 meld decisions)
		p, _ := presetParams("v4_fast_core")
		p.EnableV1MeldDecision = true
		return p, true
	case "v4_d2sh1_full":
		// v4_fast_v1meld + V4-C1 (Depth-2 Top-K @ sh=1, Qidui/Gang-safe)
		p, _ := presetParams("v4_fast_v1meld")
		p.Depth2TopK = 3
		p.Depth2MaxSh = 1
		p.Depth2Margin = 2.2
		return p, true
	case "v4_d2sh12_full":
		// v4_fast_v1meld + V4-C2 (Depth-2 Top-K @ sh=1..2, Qidui/Gang-safe)
		p, _ := presetParams("v4_fast_v1meld")
		p.Depth2TopK = 3
		p.Depth2MaxSh = 2
		p.Depth2Margin = 2.2
		return p, true
	case "v4_core_s100":
		p, _ := presetParams("v4_fast_core")
		p.LiveHazProgShift = 10.0
		return p, true
	case "v4_core_s112":
		p, _ := presetParams("v4_fast_core")
		p.LiveHazProgShift = 11.2
		return p, true
	case "v4_v1m_s100":
		p, _ := presetParams("v4_fast_v1meld")
		p.LiveHazProgShift = 10.0
		return p, true
	case "v4_v1m_s112":
		p, _ := presetParams("v4_fast_v1meld")
		p.LiveHazProgShift = 11.2
		return p, true
	case "v4_v1m_s92":
		p, _ := presetParams("v4_fast_v1meld")
		p.LiveHazProgShift = 9.2
		return p, true
	case "v4_v1m_s84":
		p, _ := presetParams("v4_fast_v1meld")
		p.LiveHazProgShift = 8.4
		return p, true
	case "v4":
		return mathai.V4SolverParams(), true
	case "v5":
		return mathai.V5SolverParams(), true
	case "v6":
		return mathai.V6SolverParams(), true
	case "v7", "v7_final":
		return mathai.V7SolverParams(), true
	case "live_style_v2":
		// Empirically calibrated to ALL 1,600 real live rounds (200 tables, 4,800 opponent player-rounds):
		// ~73.5% peng rate, ~41.4% chi rate, meld-to-piao, strong J=1 open-Baotou speed.
		p := mathai.V4SolverParams()
		p.PengCallMargin = -1.4
		p.ChiCallMargin = 0.0
		p.EnableTenpaiMeldBT = true
		p.J1OpenBaotouBoost = 0.022
		return p, true
	case "v5_h1":
		// H1: Own-river & global passed-discard feeding discount + Bayesian WallProb duality
		p := mathai.V4SolverParams()
		p.EnablePassedTileBayes = true
		return p, true
	case "v5_h2":
		// H2: Mahjong world knowledge — exact same/adj1/adj2/suji3 river feeding + kabe WallProb
		p := mathai.V4SolverParams()
		p.EnableSujiKabeReading = true
		return p, true
	case "v5_h3":
		// H3: Strictly zero-mean (mCnt,dCnt)-conditioned river speed reading (lateMidCuts/earlyMid)
		p := mathai.V4SolverParams()
		p.EnableZeroMeanRiverTenpai = true
		p.RiverTenpaiWeight = 0.85
		return p, true
	case "v5_h4":
		// H4: Fix reverse-sign suitMelds (-0.25 depletion) + non-uniform per-seat OppExpJokers[s]
		p := mathai.V4SolverParams()
		p.EnableMeldDepletionSeatJokers = true
		return p, true
	case "v5_h5":
		// H5: Time-inhomogeneous competing-risks hazard SurvFuture[k]/OppLossFuture[k]
		p := mathai.V4SolverParams()
		p.EnableNonHomogeneousHazard = true
		return p, true
	case "v5_h6":
		// H6: Bellman meld-evaluation consistency (Qidui-safe S1 inside evalV1Core + DealerKeepBonus + dynamic feed)
		p := mathai.V4SolverParams()
		p.EnableMeldEvalConsistency = true
		return p, true
	case "v5_h7":
		// H7: J=1 open-Baotou & tenpai upgrade (S2 TenpaiMeldBT + S6 ExactTenpaiUp + targeted J1OpenBaotouBoost)
		p := mathai.V4SolverParams()
		p.EnableTenpaiMeldBT = true
		p.EnableExactTenpaiUp = true
		p.J1OpenBaotouBoost = 0.018
		return p, true
	case "v5_h8":
		// H8: Total-score objective (no single-table lead risk aversion) + SameShantenV1(sh=1) + Dealer dynamic defense
		p := mathai.V4SolverParams()
		p.DisableSingleTableRiskAverse = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		p.ExpandDynamicDefenseToDealer = true
		return p, true
	case "v5_h1_feed":
		// H1b: Pure own-river + global passed-tile feeding safety (without biasing WallProb)
		p := mathai.V4SolverParams()
		p.EnablePassedTileFeedOnly = true
		return p, true
	case "v5_h5_gentle":
		// H5-gentle: Non-homogeneous future hazard with calibrated slope 0.45 (preserves Qidui while boosting J=1/Dealer)
		p := mathai.V4SolverParams()
		p.EnableNonHomogeneousHazard = true
		p.NonHomogSlope = 0.45
		return p, true
	case "v5_h5_centered":
		// H5-centered: Non-homogeneous future hazard with slope 0.65 & mean-centered progShift 10.8
		p := mathai.V4SolverParams()
		p.EnableNonHomogeneousHazard = true
		p.NonHomogSlope = 0.65
		p.LiveHazProgShift = 10.8
		return p, true
	case "v5_combo_core":
		// Stage 2A Core Combo: H8 (t=+2.76) + H2 (Suji/Kabe) + H6 (Bellman meld consistency)
		p := mathai.V4SolverParams()
		p.EnableSujiKabeReading = true
		p.EnableMeldEvalConsistency = true
		p.DisableSingleTableRiskAverse = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		p.ExpandDynamicDefenseToDealer = true
		return p, true
	case "v5_combo_nh":
		// Stage 2A Combo + Gentle Non-Homogeneous Hazard (slope=0.45)
		p, _ := presetParams("v5_combo_core")
		p.EnableNonHomogeneousHazard = true
		p.NonHomogSlope = 0.45
		return p, true
	case "v5_combo_nhc":
		// Stage 2A Full Synergy: Core + Mean-Centered Non-Homogeneous Hazard + Passed-Tile Feeding Safety
		p, _ := presetParams("v5_combo_core")
		p.EnableNonHomogeneousHazard = true
		p.NonHomogSlope = 0.65
		p.LiveHazProgShift = 10.8
		p.EnablePassedTileFeedOnly = true
		return p, true
	case "v5_n1_samesh1":
		// Stage 2B-N1: Pure SameShantenV1(sh=1) + SameShantenImmDraw (isolated from h8)
		p := mathai.V4SolverParams()
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		return p, true
	case "v5_n2_samesh12":
		// Stage 2B-N2: Pure SameShantenV1(sh=1..2) + SameShantenImmDraw + SameShantenV1Core
		p := mathai.V4SolverParams()
		p.SameShantenV1MaxSh = 2
		p.SameShantenImmDraw = true
		p.SameShantenV1Core = true
		return p, true
	case "v5_n3_sh3":
		// Stage 2B-N3: Exact 1-step Bellman evalV1 on shanten == 3 opening hands
		p := mathai.V4SolverParams()
		p.EnableV1Shanten3 = true
		return p, true
	case "v5_n4_s6_only":
		// Stage 2B-N4: Exact 1-step wait-switching upgrade inside evalTenpai13 (narrow waits, no J1OpenBT)
		p := mathai.V4SolverParams()
		p.EnableExactTenpaiUp = true
		return p, true
	case "v5_n5_river_mob":
		// Stage 2B-N5: Mahjong world knowledge — 上家 river Chi mobility & 3-opp river Peng mobility
		p := mathai.V4SolverParams()
		p.EnableRiverMobility = true
		return p, true
	case "v5_n6_norisk":
		// Stage 2B-N6: Pure total-score objective (no single-table Round-8 lead Piao risk aversion)
		p := mathai.V4SolverParams()
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_n7_mscale75":
		// Stage 2B-N7: Calibrated S1 meld mobility (V1MeldScale=0.75) + Bellman meld consistency (H6)
		p := mathai.V4SolverParams()
		p.V1MeldScale = 0.75
		p.EnableMeldEvalConsistency = true
		return p, true
	case "v5_n8_dlrdef":
		// Stage 2C-N8: Isolate ExpandDynamicDefenseToDealer (hot-Dealer river+meld 8x anti-feeding)
		p := mathai.V4SolverParams()
		p.ExpandDynamicDefenseToDealer = true
		return p, true
	case "v5_ens_clean":
		// Stage 2C Clean 5-Pillar Ensemble: S3(sh3 V1) + H2(Suji/Kabe) + N7(MeldConsistency+V1MeldScale=0.75)
		// + S6(ExactTenpaiUp) + H8c(DealerDefense) + N6(TotalScore)
		p := mathai.V4SolverParams()
		p.EnableV1Shanten3 = true
		p.EnableSujiKabeReading = true
		p.EnableMeldEvalConsistency = true
		p.V1MeldScale = 0.75
		p.EnableExactTenpaiUp = true
		p.ExpandDynamicDefenseToDealer = true
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_ens_samesh1":
		// Stage 2C Ensemble + SameShantenV1(sh=1) + SameShantenImmDraw (from H8 winner)
		p, _ := presetParams("v5_ens_clean")
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		return p, true
	case "v5_ens_nh":
		// Stage 2C Ensemble + Mean-Centered Non-Homogeneous Hazard (slope=0.55, shift=10.8)
		p, _ := presetParams("v5_ens_clean")
		p.EnableNonHomogeneousHazard = true
		p.NonHomogSlope = 0.55
		p.LiveHazProgShift = 10.8
		return p, true
	case "v5_loo_no_n7":
		p, _ := presetParams("v5_ens_clean")
		p.EnableMeldEvalConsistency = false
		p.V1MeldScale = 0.55
		return p, true
	case "v5_loo_mscale55":
		p, _ := presetParams("v5_ens_clean")
		p.V1MeldScale = 0.55
		return p, true
	case "v5_loo_no_sh3":
		p, _ := presetParams("v5_ens_clean")
		p.EnableV1Shanten3 = false
		return p, true
	case "v5_loo_no_s6":
		p, _ := presetParams("v5_ens_clean")
		p.EnableExactTenpaiUp = false
		return p, true
	case "v5_loo_no_h2":
		p, _ := presetParams("v5_ens_clean")
		p.EnableSujiKabeReading = false
		return p, true
	case "v5_core_sh3_h2":
		// Pure top pillars without N7/S6: S3(sh3 V1) + H2(Suji/Kabe) + N8(DealerDef) + N6(TotalScore)
		p := mathai.V4SolverParams()
		p.EnableV1Shanten3 = true
		p.EnableSujiKabeReading = true
		p.ExpandDynamicDefenseToDealer = true
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_core_sh3_h2_h6":
		// S3 + H2 + H6(mScale=0.55) + N8 + N6 (no S6, no mScale=0.75)
		p, _ := presetParams("v5_core_sh3_h2")
		p.EnableMeldEvalConsistency = true
		return p, true
	case "v5_core_sh3_h2_s6":
		// S3 + H2 + S6 + N8 + N6 (no N7)
		p, _ := presetParams("v5_core_sh3_h2")
		p.EnableExactTenpaiUp = true
		return p, true
	case "v5_m1_joker_v0":
		// Stage 3A-M1: Exact Joker- & meld-conditioned evalAnalyticalV0 (fixes J=0 overestimation & J=1 cliff)
		p := mathai.V4SolverParams()
		p.EnableJokerConditionedV0 = true
		return p, true
	case "v5_m2_shape_qdead":
		// Stage 3A-M2: Live Shape Quality (0.28) + Qidui Dead-Single Penalty + Dead-Single Live-Swap in evalV1
		p := mathai.V4SolverParams()
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.28
		p.ShapeOnBaotou = true
		p.QiduiDeadPenalty = true
		p.EnableQiduiDeadSwap = true
		return p, true
	case "v5_m3_dealer_exact":
		// Stage 3A-M3: Exact Markov Dealer continuation value (1.25 instead of 3.5, fixes negative lossCost on 25% rounds!)
		p := mathai.V4SolverParams()
		p.DealerKeepBonusBase = 1.25
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_m4_exact_piao":
		// Stage 3A-M4: Exact risk-neutral 财飘 optimal stopping (margin 1.00..1.05, no arbitrary Fan>=8 tax)
		p := mathai.V4SolverParams()
		p.PiaoBaseMargin = 1.00
		p.PiaoLateMargin = 1.05
		p.PiaoLeadMargin = 1.05
		p.DisableSingleTableRiskAverse = true
		p.DisablePiaoFan8Tax = true
		return p, true
	case "v5_m5_exact_gang":
		// Stage 3A-M5: Depth-matched evalV1Core in evalGangEV + zero info tax on free Bu-Gang
		p := mathai.V4SolverParams()
		p.EnableExactGangEval = true
		return p, true
	case "v5_m6_suji_centered":
		// Stage 3A-M6: Mean-preserving Mahjong Suji/Kabe defense (1.22x fresh uncut middle tiles + safe/suji discounts)
		p := mathai.V4SolverParams()
		p.EnableCenteredSujiKabe = true
		return p, true
	case "v5_m1b_joker_v0":
		// Stage 3B-M1b: Refined Joker-conditioned V0 (keeps J=0 & J=2+ gains without J=1 slowdown)
		p := mathai.V4SolverParams()
		p.EnableJokerConditionedV0 = true
		p.JokerV0KeepJ1Baseline = true
		return p, true
	case "v5_m2q_qidui_only":
		// Stage 3B-M2q: Pure Qidui world knowledge (dead-single penalty + live-swap in evalV1, no ShapeWeight)
		p := mathai.V4SolverParams()
		p.QiduiDeadPenalty = true
		p.EnableQiduiDeadSwap = true
		return p, true
	case "v5_m7_dealer_hi":
		// Stage 3B-M7: Stronger Dealer continuation leverage (DealerKeepBonusBase = 5.0 vs 3.5)
		p := mathai.V4SolverParams()
		p.DealerKeepBonusBase = 5.0
		return p, true
	case "v5_cand_A":
		// Stage 3B Clean Multi-Pillar V5 Candidate A:
		// M1b (Joker-conditioned V0) + S3 (sh=3 V1) + M2q (Qidui dead-single swap) + S6 (ExactTenpaiUp)
		// + N8 (DealerDefense) + N6 (TotalScore) — zero feeding dilution, zero V1MeldScale Qidui cliff!
		p := mathai.V4SolverParams()
		p.EnableJokerConditionedV0 = true
		p.JokerV0KeepJ1Baseline = true
		p.EnableV1Shanten3 = true
		p.QiduiDeadPenalty = true
		p.EnableQiduiDeadSwap = true
		p.EnableExactTenpaiUp = true
		p.ExpandDynamicDefenseToDealer = true
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_cand_B":
		// Stage 3B V5 Candidate B: Cand A + DealerKeepBonusBase=5.0 + gentle ShapeQuality(0.20)
		p, _ := presetParams("v5_cand_A")
		p.DealerKeepBonusBase = 5.0
		p.EnableShapeQuality = true
		p.ShapeWeight = 0.20
		p.ShapeOnBaotou = true
		return p, true
	case "v5_smart_qprot":
		// Stage 4-P7: Standalone SmartQiduiProtect (eliminates Std=1/Q=2 S1 cliff while protecting true Qidui)
		p := mathai.V4SolverParams()
		p.SmartQiduiProtect = true
		return p, true
	case "v5_pure_full":
		// Stage 4 Clean Multi-Pillar V5 Ensemble (ALL 6 proven non-distorting positive pillars):
		// S3 (EnableV1Shanten3) + S6 (EnableExactTenpaiUp) + DlrHi (DealerKeepBonusBase=5.0)
		// + H6 (EnableMeldEvalConsistency at mScale=0.55) + N8 (ExpandDynamicDefenseToDealer) + N6 (DisableSingleTableRiskAverse)
		p := mathai.V4SolverParams()
		p.EnableV1Shanten3 = true
		p.EnableExactTenpaiUp = true
		p.DealerKeepBonusBase = 5.0
		p.EnableMeldEvalConsistency = true
		p.ExpandDynamicDefenseToDealer = true
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_pure_full_sq":
		// Stage 4 Clean V5 Ensemble + SmartQiduiProtect
		p, _ := presetParams("v5_pure_full")
		p.SmartQiduiProtect = true
		return p, true
	case "v5_pure_no_s3":
		// Stage 4 LOO: v5_pure_full minus S3 (EnableV1Shanten3)
		p, _ := presetParams("v5_pure_full")
		p.EnableV1Shanten3 = false
		return p, true
	case "v5_pure_no_s6":
		// Stage 4 LOO: v5_pure_full minus S6 (EnableExactTenpaiUp)
		p, _ := presetParams("v5_pure_full")
		p.EnableExactTenpaiUp = false
		return p, true
	case "v5_pure_no_dlr":
		// Stage 4 LOO: v5_pure_full minus DealerKeepBonusBase=5.0 (back to V4 3.5)
		p, _ := presetParams("v5_pure_full")
		p.DealerKeepBonusBase = 3.5
		return p, true
	case "v5_pure_no_h6":
		// Stage 4 LOO: v5_pure_full minus H6 (EnableMeldEvalConsistency)
		p, _ := presetParams("v5_pure_full")
		p.EnableMeldEvalConsistency = false
		return p, true
	case "v5_clean_sq":
		// Stage 5 LOO-Selected 6-Pillar Clean Winner:
		// S3 (EnableV1Shanten3) + S6 (EnableExactTenpaiUp) + H6 (EnableMeldEvalConsistency, mScale=0.55)
		// + SmartQiduiProtect + N8 (ExpandDynamicDefenseToDealer) + N6 (DisableSingleTableRiskAverse)
		p := mathai.V4SolverParams()
		p.EnableV1Shanten3 = true
		p.EnableExactTenpaiUp = true
		p.EnableMeldEvalConsistency = true
		p.SmartQiduiProtect = true
		p.ExpandDynamicDefenseToDealer = true
		p.DisableSingleTableRiskAverse = true
		return p, true
	case "v5_clean_sq_nos6":
		// Stage 5 LOO check of S6 cleanly without DealerKeepBonus=5.0
		p, _ := presetParams("v5_clean_sq")
		p.EnableExactTenpaiUp = false
		return p, true
	case "v5_exact_v2_sh2":
		// Stage 5-P8: Standalone exact depth-matched V2 = T(evalV1) on close shanten==2 discards
		p := mathai.V4SolverParams()
		p.EnableExactV2Sh2 = true
		return p, true
	case "v5_clean_sq_v2":
		// Stage 5 Full Synergy: 6-Pillar Clean Winner + Exact Depth-2 V2 = T(evalV1) on close sh==2
		p, _ := presetParams("v5_clean_sq")
		p.EnableExactV2Sh2 = true
		return p, true
	default:
		if p, ok := v6PresetParams(name); ok {
			return p, true
		}
		if p, ok := v7PresetParams(name); ok {
			return p, true
		}
		return benchpreset.V8(name)
	}
}

func main() {
	mode := flag.String("mode", "2v2", "mode: 2v2 | ablation | cross | v5_stage1 | v5_list | dual_list | 1v3")
	candidate := flag.String("candidate", "v3", "candidate preset name for 2v2/cross/1v3")
	baseline := flag.String("baseline", "v2", "baseline preset name (default frozen v2)")
	opp2 := flag.String("opp2", "live_top_v6", "second opponent preset for dual_list")
	opps1v3 := flag.String("opps", "live_top_v6,live_style_v2,v5", "3 comma-separated opponent presets for 1v3")
	presetList := flag.String("presets", "", "comma-separated preset names for v5_list/dual_list")
	rounds := flag.Int("rounds", 300000, "total rounds (must be multiple of 16)")
	seed := flag.Uint64("seed", 2026120501, "base RNG seed")
	workers := flag.Int("workers", runtime.GOMAXPROCS(0), "parallel worker goroutines")
	ycbk := flag.Bool("youcaibikao", false, "enable YouCaiBiKao rule")
	useGPU := flag.Bool("gpu", false, "run benchmark on CUDA GPU (RTX 5080)")
	gpuDevice := flag.Int("gpu-device", 0, "CUDA GPU device ordinal")
	gpuBatch := flag.Int("gpu-batch", 0, "GPU seeds per kernel launch (0 = auto)")
	candONNX := flag.String("candidate-onnx", "", "path to candidate RL ONNX model (CPU 2v2 / 1v3)")
	baseONNX := flag.String("baseline-onnx", "", "path to baseline RL ONNX model (CPU 2v2)")
	flag.Parse()

	cfg := mathai.DefaultRuleConfig()
	cfg.YouCaiBiKao = *ycbk
	if *useGPU {
		if strings.TrimSpace(*candONNX) != "" || strings.TrimSpace(*baseONNX) != "" {
			fmt.Fprintln(os.Stderr, "-candidate-onnx / -baseline-onnx run on CPU ORT engine; omit -gpu")
			os.Exit(2)
		}
		runGPUMode(*mode, *candidate, *baseline, *opp2, *presetList, *opps1v3, cfg, *rounds, *seed, *gpuDevice, *gpuBatch)
		return
	}
	seedCount := max(1, *rounds/(2*cfg.Rounds))

	var basePlayer mathai.Player
	if pth := strings.TrimSpace(*baseONNX); pth != "" {
		pl, cleanup, err := loadONNXPlayer(pth)
		if err != nil {
			fmt.Fprintf(os.Stderr, "load -baseline-onnx failed: %v\n", err)
			os.Exit(2)
		}
		defer cleanup()
		basePlayer = pl
	} else {
		baseP, ok := presetParams(*baseline)
		if !ok {
			fmt.Fprintf(os.Stderr, "unknown baseline preset %q\n", *baseline)
			os.Exit(2)
		}
		basePlayer = mathai.NewMathPlayer("Base_"+*baseline, mathai.NewMathSolverWithParams(baseP))
	}

	resolveCand := func() (mathai.Player, func()) {
		if pth := strings.TrimSpace(*candONNX); pth != "" {
			pl, cleanup, err := loadONNXPlayer(pth)
			if err != nil {
				fmt.Fprintf(os.Stderr, "load -candidate-onnx failed: %v\n", err)
				os.Exit(2)
			}
			return pl, cleanup
		}
		candP, ok := presetParams(*candidate)
		if !ok {
			fmt.Fprintf(os.Stderr, "unknown candidate preset %q\n", *candidate)
			os.Exit(2)
		}
		return mathai.NewMathPlayer("Cand_"+*candidate, mathai.NewMathSolverWithParams(candP)), func() {}
	}

	switch *mode {
	case "2v2":
		candPlayer, cleanup := resolveCand()
		defer cleanup()
		res := run2v2Duplicate(fmt.Sprintf("2v2 Duplicate: %s vs %s (YCBK=%v)", candPlayer.Name(), basePlayer.Name(), *ycbk),
			candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
		print2v2Summary(res)

	case "1v3":
		candPlayer, cleanup := resolveCand()
		defer cleanup()
		parts := strings.Split(*opps1v3, ",")
		if len(parts) != 3 {
			fmt.Fprintf(os.Stderr, "-opps requires 3 comma-separated presets, got %q\n", *opps1v3)
			os.Exit(2)
		}
		var seated [4]mathai.Player
		seated[0] = candPlayer
		var oppCleanups []func()
		defer func() {
			for _, fn := range oppCleanups {
				fn()
			}
		}()
		for i, raw := range parts {
			name := strings.TrimSpace(raw)
			if strings.HasSuffix(strings.ToLower(name), ".onnx") {
				pl, cl, err := loadONNXPlayer(name)
				if err != nil {
					fmt.Fprintf(os.Stderr, "load 1v3 onnx opponent %q failed: %v\n", name, err)
					os.Exit(2)
				}
				oppCleanups = append(oppCleanups, cl)
				seated[i+1] = pl
				continue
			}
			op, ok := presetParams(name)
			if !ok {
				fmt.Fprintf(os.Stderr, "unknown 1v3 opponent preset %q\n", name)
				os.Exit(2)
			}
			seated[i+1] = mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(op))
		}
		seedCount1v3 := max(1, *rounds/(4*cfg.Rounds))
		res := run1v3RotationalCPU(fmt.Sprintf("1v3 Rotated: %s vs [%s] (YCBK=%v)", candPlayer.Name(), *opps1v3, *ycbk),
			seated, cfg, seedCount1v3, *seed, *workers)
		print1v3CPUSummary(res)

	case "ablation":
		presets := []string{"v2_prune", "h1_piao", "h1_piao_bold", "h2_shape", "h2_zeroj", "h2_opp", "h2_all", "h3_river", "v3"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Ablation [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "iter2":
		presets := []string{"i2_calm", "i2_calm_mod", "i2_shape_plus", "i2_meld_tight", "i2_meld_loose", "i2_river_zm", "i2_dealer_hi", "i2_combo_A", "i2_combo_B"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Iter2 [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "iter3":
		presets := []string{"s1_v1meld", "s1_v1meld_hi", "s2_tenpai_bt", "s3_sh3_v1", "s4_tenpai_up", "v3_struct_pure", "v3_struct"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Iter3 [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "iter4":
		presets := []string{"v3_core", "v3_clean", "v3_clean_m0"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Iter4 [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "iter5":
		presets := []string{"i5_free_gang", "i5_exact_tenpai", "i5_s1_gang_piao", "i5_full_clean"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Iter5 [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "iter6":
		presets := []string{"s7_same_sh1", "s7_same_sh12", "s1_qsafe_piao_gang", "v3_s7_sh1_clean", "v3_s7_no_s1", "v3_s7_combo"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			res := run2v2Duplicate(fmt.Sprintf("Iter6 [%d/%d]: %s vs frozen %s", idx+1, len(presets), name, *baseline),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(res)
		}

	case "v4_ablation":
		// Dual-track V4 component ablation: test every architectural upgrade against BOTH
		// frozen V3 AND empirically calibrated LiveStyleBot!
		presets := []string{"v4_piao", "v4_v1meld", "v4_openbt", "v4_peng_fast", "v4_depth2_sh1", "v4_depth2", "v4_livehaz", "v4_dyndef"}
		liveP, _ := presetParams("live_style")
		liveBot := mathai.NewMathPlayer("LiveStyle", mathai.NewMathSolverWithParams(liveP))
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			r1 := run2v2Duplicate(fmt.Sprintf("V4-Abl [%d/%d] vs frozen %s: %s", idx+1, len(presets), *baseline, name),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(r1)
			r2 := run2v2Duplicate(fmt.Sprintf("V4-Abl [%d/%d] vs LiveStyle: %s", idx+1, len(presets), name),
				candPlayer, liveBot, cfg, seedCount, *seed+50000, *workers)
			print2v2Summary(r2)
		}

	case "v4_stage2":
		presets := []string{"v4_fast_core", "v4_fast_v1meld", "v4_d2sh1_full", "v4_d2sh12_full"}
		liveP, _ := presetParams("live_style")
		liveBot := mathai.NewMathPlayer("LiveStyle", mathai.NewMathSolverWithParams(liveP))
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			r1 := run2v2Duplicate(fmt.Sprintf("V4-S2 [%d/%d] vs frozen %s: %s", idx+1, len(presets), *baseline, name),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(r1)
			r2 := run2v2Duplicate(fmt.Sprintf("V4-S2 [%d/%d] vs LiveStyle: %s", idx+1, len(presets), name),
				candPlayer, liveBot, cfg, seedCount, *seed+50000, *workers)
			print2v2Summary(r2)
		}

	case "v4_stage3":
		// 1) Direct head-to-head: v4_fast_v1meld vs v4_fast_core
		pCore, _ := presetParams("v4_fast_core")
		pV1M, _ := presetParams("v4_fast_v1meld")
		cCore := mathai.NewMathPlayer("v4_fast_core", mathai.NewMathSolverWithParams(pCore))
		cV1M := mathai.NewMathPlayer("v4_fast_v1meld", mathai.NewMathSolverWithParams(pV1M))
		print2v2Summary(run2v2Duplicate("V4-S3 H2H: v4_fast_v1meld vs v4_fast_core", cV1M, cCore, cfg, seedCount, *seed, *workers))
		// 2) Hazard midpoint sensitivity vs frozen V3
		for idx, name := range []string{"v4_core_s100", "v4_fast_core", "v4_core_s112", "v4_v1m_s100", "v4_v1m_s112"} {
			cp, _ := presetParams(name)
			pl := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(cp))
			print2v2Summary(run2v2Duplicate(fmt.Sprintf("V4-S3 [%d/5] vs frozen %s: %s", idx+1, *baseline, name), pl, basePlayer, cfg, seedCount, *seed+10000, *workers))
		}

	case "v4_peak":
		for idx, name := range []string{"v4_v1m_s92", "v4_v1m_s84"} {
			cp, _ := presetParams(name)
			pl := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(cp))
			print2v2Summary(run2v2Duplicate(fmt.Sprintf("V4-Peak [%d/2] vs frozen %s: %s", idx+1, *baseline, name), pl, basePlayer, cfg, seedCount, *seed+10000, *workers))
		}

	case "v4_final":
		// Independent unseen-seed final verification suite for V4 champion:
		// 1) 100,000 rounds (or -rounds) V4 vs frozen V3
		// 2) 32,000 rounds V4 vs LiveStyleBot
		// 3) 16,000 rounds V4 vs frozen V3 under YouCaiBiKao=true
		// 4) 16,000 rounds V4 vs StandardEVBot
		v4Player := mathai.NewMathPlayer("V4_Final", mathai.NewV4MathSolver())
		v3Player := mathai.NewMathPlayer("Frozen_V3", mathai.NewV3MathSolver())
		liveP, _ := presetParams("live_style")
		liveBot := mathai.NewMathPlayer("LiveStyle", mathai.NewMathSolverWithParams(liveP))
		print2v2Summary(run2v2Duplicate("V4 Final [1/4]: V4 vs Frozen V3 (YCBK=false)", v4Player, v3Player, cfg, seedCount, *seed, *workers))
		print2v2Summary(run2v2Duplicate("V4 Final [2/4]: V4 vs LiveStyleBot (YCBK=false)", v4Player, liveBot, cfg, max(1, 32000/(2*cfg.Rounds)), *seed+200000, *workers))
		cfgY := cfg
		cfgY.YouCaiBiKao = true
		print2v2Summary(run2v2Duplicate("V4 Final [3/4]: V4 vs Frozen V3 (YouCaiBiKao=true)", v4Player, v3Player, cfgY, max(1, 16000/(2*cfg.Rounds)), *seed+300000, *workers))
		print2v2Summary(run2v2Duplicate("V4 Final [4/4]: V4 vs StandardEVBot", v4Player, mathai.StandardEVBot{}, cfg, max(1, 16000/(2*cfg.Rounds)), *seed+400000, *workers))

	case "v5_final":
		// Independent unseen-seed final verification suite for locked V5 champion:
		// 1) 300,000 rounds (or -rounds): V5 vs Frozen V4 (YCBK=false)
		// 2) 200,000 rounds: V5 vs LiveStyleV2 (1,600-round empirically calibrated online opponent pool)
		// 3) 40,000 rounds: V5 vs Frozen V4 (YouCaiBiKao=true)
		v5Player := mathai.NewMathPlayer("V5_Final", mathai.NewV5MathSolver())
		v4Player := mathai.NewMathPlayer("Frozen_V4", mathai.NewV4MathSolver())
		liveP, _ := presetParams("live_style_v2")
		liveBot := mathai.NewMathPlayer("LiveStyleV2", mathai.NewMathSolverWithParams(liveP))
		print2v2Summary(run2v2Duplicate("V5 Final [1/3]: V5 vs Frozen V4 (YCBK=false)", v5Player, v4Player, cfg, seedCount, *seed, *workers))
		print2v2Summary(run2v2Duplicate("V5 Final [2/3]: V5 vs LiveStyleV2 (1600-rd Live Pool)", v5Player, liveBot, cfg, max(1, 200000/(2*cfg.Rounds)), *seed+100000, *workers))
		cfgY := cfg
		cfgY.YouCaiBiKao = true
		print2v2Summary(run2v2Duplicate("V5 Final [3/3]: V5 vs Frozen V4 (YouCaiBiKao=true)", v5Player, v4Player, cfgY, max(1, 40000/(2*cfg.Rounds)), *seed+200000, *workers))

	case "v5_stage1":
		// Stage 1: All 8 orthogonal V5 hypotheses, each run at >=200,000 rounds vs frozen V4!
		presets := []string{"v5_h1", "v5_h2", "v5_h3", "v5_h4", "v5_h5", "v5_h6", "v5_h7", "v5_h8"}
		for idx, name := range presets {
			candP, _ := presetParams(name)
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			r := run2v2Duplicate(fmt.Sprintf("V5-S1 [%d/%d] vs frozen %s: %s", idx+1, len(presets), *baseline, name),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(r)
		}

	case "v5_list":
		// Run arbitrary comma-separated preset list against baseline (supports v4, live_style_v2, etc.)
		rawList := strings.Split(*presetList, ",")
		var names []string
		for _, item := range rawList {
			if s := strings.TrimSpace(item); s != "" {
				names = append(names, s)
			}
		}
		for idx, name := range names {
			candP, ok := presetParams(name)
			if !ok {
				fmt.Fprintf(os.Stderr, "unknown preset %q in -presets\n", name)
				os.Exit(2)
			}
			candPlayer := mathai.NewMathPlayer(name, mathai.NewMathSolverWithParams(candP))
			r := run2v2Duplicate(fmt.Sprintf("V5-List [%d/%d] vs %s: %s (YCBK=%v)", idx+1, len(names), *baseline, name, *ycbk),
				candPlayer, basePlayer, cfg, seedCount, *seed, *workers)
			print2v2Summary(r)
		}

	case "cross":
		candP, ok := presetParams(*candidate)
		if !ok {
			fmt.Fprintf(os.Stderr, "unknown candidate preset %q\n", *candidate)
			os.Exit(2)
		}
		candPlayer := mathai.NewMathPlayer("V3_"+*candidate, mathai.NewMathSolverWithParams(candP))
		// 1. vs StandardEVBot
		r1 := run2v2Duplicate("Cross 2v2: V3 vs StandardEVBot", candPlayer, mathai.StandardEVBot{}, cfg, seedCount, *seed, *workers)
		print2v2Summary(r1)
		// 2. vs GreedyShantenBot
		r2 := run2v2Duplicate("Cross 2v2: V3 vs GreedyShantenBot", candPlayer, mathai.GreedyShantenBot{}, cfg, seedCount, *seed+777, *workers)
		print2v2Summary(r2)
		// 3. vs V2 under YouCaiBiKao=true
		cfgY := cfg
		cfgY.YouCaiBiKao = true
		r3 := run2v2Duplicate("Cross 2v2: V3 vs V2 (YouCaiBiKao=true)", candPlayer, basePlayer, cfgY, seedCount, *seed+1555, *workers)
		print2v2Summary(r3)

	default:
		fmt.Fprintf(os.Stderr, "unknown mode %q\n", *mode)
		os.Exit(2)
	}
}
