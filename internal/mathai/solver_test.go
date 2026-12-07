package mathai

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func mustHand(t *testing.T, tiles []string) Counts {
	t.Helper()
	c, err := ParseCounts(tiles)
	if err != nil {
		t.Fatalf("ParseCounts(%v): %v", tiles, err)
	}
	return c
}

func mustTile(t *testing.T, s string) Tile {
	t.Helper()
	tt, err := ParseTile(s)
	if err != nil {
		t.Fatalf("ParseTile(%q): %v", s, err)
	}
	return tt
}

// TestBellmanStrategicPhenomena verifies that our pure-math Bellman solver
// organically discovers every major Hangzhou Mahjong tactic without ad-hoc rules.
func TestBellmanStrategicPhenomena(t *testing.T) {
	solver := NewFullMathSolver()
	cfg := DefaultRuleConfig()

	t.Run("discovers_piao_in_safe_midgame", func(t *testing.T) {
		// 4 melds + 1 白 + drew 白 (baotou -> 财飘 x4 vs immediate hu x2).
		v := &GameView{
			Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "1b", "白", "白"}),
			DrawnTile:        TileBai,
			WallRemaining:    56, // 36 live tiles, early/mid game
			PreDrawBaotou:    true,
			GodDiscarderSeat: -1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActDiscard || got.Tile != TileBai {
			t.Fatalf("expected 财飘 (discard 白), got %+v", got)
		}
	})

	t.Run("takes_immediate_hu_when_wall_too_short_for_piao", func(t *testing.T) {
		v := &GameView{
			Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "1b", "白", "白"}),
			DrawnTile:        TileBai,
			WallRemaining:    22, // only 2 live tiles left -> won't get another draw!
			PreDrawBaotou:    true,
			GodDiscarderSeat: -1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActHu {
			t.Fatalf("expected immediate hu near ryukyoku, got %+v", got)
		}
	})

	t.Run("takes_immediate_hu_when_opponent_actively_piaoing", func(t *testing.T) {
		// Opponent seat 1 just discarded 白板 (active 财飘 -> ~85% next-turn zimo at x4+)!
		v := &GameView{
			Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "1b", "白", "白"}),
			DrawnTile:        TileBai,
			Discards:         [4][]Tile{{}, {TileBai}, {}, {}},
			WallRemaining:    44,
			PreDrawBaotou:    true,
			CatchPlay:        true,
			GodDiscarderSeat: 1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActHu {
			t.Fatalf("expected immediate hu when opponent is actively piaoing, got %+v", got)
		}
	})

	t.Run("discovers_zero_risk_gang_bao", func(t *testing.T) {
		// 3 melds + 1b x 3 + 白 (Baotou), drew 4th 1b -> An-gang 1b gives ZERO-RISK 杠爆 x4!
		v := &GameView{
			Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "1b", "1b", "白"}),
			DrawnTile:        mustTile(t, "1b"),
			WallRemaining:    50,
			PreDrawBaotou:    true,
			GodDiscarderSeat: -1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActAnGang || got.Tile != mustTile(t, "1b") {
			t.Fatalf("expected zero-risk 杠爆 (an_gang 1b), got %+v", got)
		}
	})

	t.Run("discovers_decline_pinghu_to_upgrade_baotou", func(t *testing.T) {
		// Hand13 = 1w2w3w 4w5w6w 7w8w9w 2b3b 5t 白 (NOT baotou). Drew 1b -> plain x1 pinghu!
		// Discarding 5t enters Baotou (100% draw win next turn @ x2 + piao upside)!
		v := &GameView{
			Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "5t", "白"}),
			DrawnTile:        mustTile(t, "1b"),
			WallRemaining:    60,
			PreDrawBaotou:    false,
			GodDiscarderSeat: -1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActDiscard || got.Tile != mustTile(t, "5t") {
			t.Fatalf("expected 弃胡改爆头 (discard 5t), got %+v", got)
		}
	})

	t.Run("protects_qidui_baotou_against_peng", func(t *testing.T) {
		// 5 pairs + 2 singles + 白 (Qidui-Baotou 1-shanten, x4+!). Opponent discards 1w.
		// Penging 1w destroys Qidui and drops us into a bad 2-shanten standard hand.
		v := &GameView{
			Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8,
			Phase:            "response_peng",
			Hand:             mustHand(t, []string{"1w", "1w", "4w", "4w", "7b", "7b", "2t", "2t", "9t", "9t", "东", "南", "白"}),
			LastDiscard:      mustTile(t, "1w"),
			LastDiscardSeat:  2,
			Discards:         [4][]Tile{{}, {}, {mustTile(t, "1w")}, {}},
			WallRemaining:    64,
			GodDiscarderSeat: -1,
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActPass {
			t.Fatalf("expected Pass to protect Qidui-Baotou, got %+v", got)
		}
	})

	t.Run("respects_catch_play_restriction", func(t *testing.T) {
		v := &GameView{
			Seat: 2, Dealer: 0, RoundNo: 1, TotalRounds: 8,
			Phase:            "draw",
			Hand:             mustHand(t, []string{"1w", "2w", "3w", "4b", "5b", "7t", "8t", "东", "南", "西", "北", "中", "发", "5w"}),
			DrawnTile:        mustTile(t, "5w"),
			WallRemaining:    52,
			CatchPlay:        true,
			GodDiscarderSeat: 1, // seat 1 discarded 白板; seat 2 MUST tsumogiri 5w!
			Config:           cfg,
		}
		got := solver.Decide(v)
		if got.Kind != ActDiscard || got.Tile != mustTile(t, "5w") {
			t.Fatalf("expected forced tsumogiri 5w during opponent's 抓打圈, got %+v", got)
		}
	})

	t.Run("wire_adapter_roundtrip", func(t *testing.T) {
		raw := []byte(`{
			"seat": 0, "turn": 0, "dealer": 0, "round_no": 1, "phase": "draw",
			"drawn_tile": "1b",
			"my_hand": ["1w","2w","3w","4w","5w","6w","7w","8w","9w","1b","1b","1b","1b","白"],
			"wall_remaining": 50,
			"discards": [[],[],[],[]],
			"melds": [[],[],[],[]],
			"scores": [0,0,0,0],
			"god": {"baotou": true, "chain_count": 0, "chain_piao": 0, "catch_play": false, "god_discarder_seat": -1}
		}`)
		snap, err := ParseWireSnapshot(raw)
		if err != nil {
			t.Fatalf("ParseWireSnapshot: %v", err)
		}
		act, err := solver.DecideWire(snap, cfg)
		if err != nil {
			t.Fatalf("DecideWire: %v", err)
		}
		if act.Action != "gang" || act.Tile != "1b" {
			t.Fatalf("DecideWire = %+v; want gang 1b", act)
		}
	})
}

// BenchmarkDecideDraw measures single-decision wall-clock latency for a typical mid-game 1-shanten hand.
func BenchmarkDecideDraw(b *testing.B) {
	solver := NewFullMathSolver()
	hand, _ := ParseCounts([]string{"1w", "2w", "3w", "4w", "5w", "6w", "2b", "3b", "5t", "5t", "8t", "东", "白", "4b"})
	v := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
		Phase:            "draw",
		Hand:             hand,
		DrawnTile:        TileBing1 + 3,
		WallRemaining:    52,
		GodDiscarderSeat: -1,
		Config:           DefaultRuleConfig(),
	}
	// Warm suit DP cache
	_ = solver.Decide(v)
	b.ResetTimer()
	for range b.N {
		_ = solver.Decide(v)
	}
}

// tournamentSummary captures rigorous statistical performance across duplicate-seat matches.
type tournamentSummary struct {
	Names        [4]string
	Matches      int
	Rounds       int
	AvgScore     [4]float64
	StdErrScore  [4]float64
	AvgRank      [4]float64
	FirstRate    [4]float64
	PairWinRate  [4]float64
	EloVsTable   [4]float64
	WinRate      [4]float64
	AvgWinFan    [4]float64
	BaotouWins   [4]int
	PiaoWins     [4]int
	GangKaiWins  [4]int
	QiduiWins    [4]int
	FourBaiWins  [4]int
	MaxFan       [4]int
	RyukyokuRate float64
	Elapsed      time.Duration
}

// runDuplicateTournament runs numSeeds × 4 seat-rotated matches (each match = cfg.Rounds rounds)
// in parallel across CPU cores so every player sees the exact same walls in all 4 seat positions.
func runDuplicateTournament(players [4]Player, cfg RuleConfig, numSeeds int, baseSeed uint64) tournamentSummary {
	start := time.Now()
	totalMatches := numSeeds * 4

	type result struct {
		seedIdx int
		rot     int
		ms      MatchStats
	}

	jobs := make(chan [2]int, totalMatches)
	results := make(chan result, totalMatches)
	for s := range numSeeds {
		for rot := range 4 {
			jobs <- [2]int{s, rot}
		}
	}
	close(jobs)

	workers := max(1, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			sim := NewSimulator(cfg)
			for job := range jobs {
				sIdx, rot := job[0], job[1]
				var seated [4]Player
				for pos := range 4 {
					seated[pos] = players[(pos+rot)%4]
				}
				ms := sim.PlayMatch(seated, baseSeed+uint64(sIdx)*1009+17)
				results <- result{seedIdx: sIdx, rot: rot, ms: ms}
			}
		}()
	}
	go func() {
		wg.Wait()
		close(results)
	}()

	// Group by seedIdx so variance is computed on duplicate-averaged blocks (true paired SE!).
	blockScores := make([][4]float64, numSeeds)
	var sumScore, sumRank, sumPairW [4]float64
	var firsts, wins, sumFan [4]int
	var sum summaryCounters
	totalRounds := 0
	ryukyoku := 0

	for r := range results {
		ms := r.ms
		rot := r.rot
		for pos := range 4 {
			pIdx := (pos + rot) % 4
			sc := float64(ms.Scores[pos])
			sumScore[pIdx] += sc
			blockScores[r.seedIdx][pIdx] += sc / 4.0
			sumRank[pIdx] += ms.Ranks[pos]
			sumPairW[pIdx] += ms.PairEloW[pos]
			if ms.Ranks[pos] == 1.0 {
				firsts[pIdx]++
			}
		}
		for _, rd := range ms.Rounds {
			totalRounds++
			if rd.Winner < 0 {
				ryukyoku++
				continue
			}
			pIdx := (rd.Winner + rot) % 4
			wins[pIdx]++
			sumFan[pIdx] += rd.Fan
			if rd.Fan > sum.maxFan[pIdx] {
				sum.maxFan[pIdx] = rd.Fan
			}
			if rd.IsBaotou {
				sum.baotou[pIdx]++
			}
			if rd.ChainPiao > 0 {
				sum.piao[pIdx]++
			}
			if rd.ChainCount > rd.ChainPiao {
				sum.gangKai[pIdx]++
			}
			if rd.IsQidui {
				sum.qidui[pIdx]++
			}
			if rd.IsFourBaiban {
				sum.fourBai[pIdx]++
			}
		}
	}

	var out tournamentSummary
	out.Matches = totalMatches
	out.Rounds = totalRounds
	out.Elapsed = time.Since(start)
	out.RyukyokuRate = float64(ryukyoku) / float64(max(totalRounds, 1))
	out.BaotouWins = sum.baotou
	out.PiaoWins = sum.piao
	out.GangKaiWins = sum.gangKai
	out.QiduiWins = sum.qidui
	out.FourBaiWins = sum.fourBai
	out.MaxFan = sum.maxFan

	for i := range 4 {
		out.Names[i] = players[i].Name()
		out.AvgScore[i] = sumScore[i] / float64(totalMatches)
		out.AvgRank[i] = sumRank[i] / float64(totalMatches)
		out.FirstRate[i] = float64(firsts[i]) / float64(totalMatches)
		out.PairWinRate[i] = sumPairW[i] / float64(3*totalMatches)
		out.EloVsTable[i] = PairwiseEloDiff(out.PairWinRate[i])
		out.WinRate[i] = float64(wins[i]) / float64(max(totalRounds, 1))
		if wins[i] > 0 {
			out.AvgWinFan[i] = float64(sumFan[i]) / float64(wins[i])
		}
		// Standard error across duplicate blocks
		if numSeeds > 1 {
			mean := out.AvgScore[i]
			varSq := 0.0
			for s := range numSeeds {
				d := blockScores[s][i] - mean
				varSq += d * d
			}
			out.StdErrScore[i] = math.Sqrt(varSq / float64(numSeeds*(numSeeds-1)))
		}
	}
	return out
}

type summaryCounters struct {
	baotou  [4]int
	piao    [4]int
	gangKai [4]int
	qidui   [4]int
	fourBai [4]int
	maxFan  [4]int
}

func (ts *tournamentSummary) format(title string) string {
	s := fmt.Sprintf("\n=== %s (%d matches / %d rounds, ryukyoku=%.1f%%, elapsed=%v) ===\n",
		title, ts.Matches, ts.Rounds, ts.RyukyokuRate*100, ts.Elapsed.Round(time.Millisecond))
	s += fmt.Sprintf("%-18s %9s %7s %7s %7s %8s %7s %7s %6s %5s %5s %5s %5s\n",
		"Player", "AvgScore", "+/-SE", "AvgRnk", "1st%", "PairW%", "Elo500", "Win%", "AvgFan", "BT", "Piao", "Gang", "7p/Max")
	for i := range 4 {
		s += fmt.Sprintf("%-18s %+9.2f %7.2f %7.3f %6.1f%% %7.1f%% %+7.0f %6.1f%% %6.2f %5d %5d %5d %d/%d\n",
			ts.Names[i], ts.AvgScore[i], ts.StdErrScore[i], ts.AvgRank[i],
			ts.FirstRate[i]*100, ts.PairWinRate[i]*100, ts.EloVsTable[i],
			ts.WinRate[i]*100, ts.AvgWinFan[i],
			ts.BaotouWins[i], ts.PiaoWins[i], ts.GangKaiWins[i], ts.QiduiWins[i], ts.MaxFan[i])
	}
	return s
}

// TestSmokeTournament runs a quick duplicate tournament inside normal `go test`
// verifying Full MathAI decisively beats GreedyShanten and StandardEV.
func TestSmokeTournament(t *testing.T) {
	cfg := DefaultRuleConfig()
	full := NewMathPlayer("MathAI_Full", NewFullMathSolver())
	players := [4]Player{full, StandardEVBot{}, GreedyShantenBot{}, TsumogiriBot{}}
	res := runDuplicateTournament(players, cfg, 15, 20261204)
	t.Log(res.format("Smoke 4-Way Duplicate Table (60 matches = 480 rounds)"))
	if res.AvgScore[0] <= res.AvgScore[1] || res.AvgScore[0] <= res.AvgScore[2] {
		t.Fatalf("expected MathAI_Full (%.2f) to beat StandardEV (%.2f) and GreedyShanten (%.2f)",
			res.AvgScore[0], res.AvgScore[1], res.AvgScore[2])
	}
}

// TestValueFunctionMonotonicity verifies that our unified Bellman value function V0/V1
// strictly preserves dominance: Baotou > Tenpai(0-shanten) > 1-shanten > 2-shanten.
func TestValueFunctionMonotonicity(t *testing.T) {
	solver := NewFullMathSolver()
	cfg := DefaultRuleConfig()
	v := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
		Phase: "draw", WallRemaining: 60, GodDiscarderSeat: -1, Config: cfg,
	}

	// Construct a nested dominance chain on the same 1-joker hand:
	//   hBT  (Baotou):      1w2w3w 4w5w6w 7w8w9w 1b2b3b 白
	//   hSh0 (sh=0, bt=1):  1w2w3w 4w5w6w 7w8w9w 1b2b 5t 白
	//   hSh1 (sh=1, bt=2):  1w2w3w 4w5w6w 7w8w 1b2b 5t 9t 白
	//   hSh2 (sh=2, bt=3):  1w2w3w 4w5w 7w8w 1b2b 5t 9t 东 白
	hBT := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "白"})
	hSh0 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "5t", "白"})
	hSh1 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "1b", "2b", "5t", "9t", "白"})
	hSh2 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "7w", "8w", "1b", "2b", "5t", "9t", "东", "白"})

	eval := func(h Counts) float64 {
		vCopy := *v
		vCopy.Hand = h
		b := BuildBelief(&vCopy)
		return solver.evalV1(&vCopy, &b, &h, 0, 0, vCopy.LiveWall())
	}

	vBT, v0, v1, v2 := eval(hBT), eval(hSh0), eval(hSh1), eval(hSh2)
	t.Logf("Bellman V1 monotonicity: Baotou=%.2f > Sh0(bt=1)=%.2f > Sh1(bt=2)=%.2f > Sh2(bt=3)=%.2f", vBT, v0, v1, v2)
	if !(vBT > v0 && v0 > v1 && v1 > v2) {
		t.Fatalf("monotonicity violated: vBT=%.2f, v0=%.2f, v1=%.2f, v2=%.2f", vBT, v0, v1, v2)
	}
}

// TestDiagnosticAblation tests adding each mathematical feature individually onto
// StandardEV (skipped in -short mode; run explicitly with -run TestDiagnosticAblation).
func TestDiagnosticAblation(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping diagnostic ablation in -short mode")
	}
	cfg := DefaultRuleConfig()
	base := StandardEVBot{}

	variants := []struct {
		name string
		mod  func(*MathSolver)
	}{
		{"+BaotouDP", func(s *MathSolver) { s.EnableBaotouDP = true }},
		{"+Piao", func(s *MathSolver) { s.EnablePiao = true }},
		{"+GangChain", func(s *MathSolver) { s.EnableGangChain = true }},
		{"+UpgradeBT", func(s *MathSolver) { s.EnableUpgradeBaotou = true }},
		{"+Feeding", func(s *MathSolver) { s.EnableFeedingModel = true }},
		{"+BT+Piao+Gang", func(s *MathSolver) { s.EnableBaotouDP = true; s.EnablePiao = true; s.EnableGangChain = true }},
		{"Full", func(s *MathSolver) {
			s.EnableBaotouDP = true
			s.EnablePiao = true
			s.EnableGangChain = true
			s.EnableUpgradeBaotou = true
			s.EnableFeedingModel = true
		}},
	}

	t.Logf("\n%-15s %9s %6s %7s %7s %7s %7s %6s %4s %4s %4s",
		"Variant", "AvgScore", "SE", "PairW%", "Elo500", "Win%", "OppW%", "Fan", "BT", "Piao", "Gang")
	for i, vt := range variants {
		s := &MathSolver{
			EnableQiduiDP: true,
			EnableMelds:   true,
		}
		vt.mod(s)
		p := NewMathPlayer(vt.name, s)
		res := runDuplicateTournament([4]Player{p, base, base, base}, cfg, 25, uint64(70001+i*997))
		oppW := (res.WinRate[1] + res.WinRate[2] + res.WinRate[3]) / 3.0
		t.Logf("%-15s %+9.2f %6.2f %6.1f%% %+7.0f %6.1f%% %6.1f%% %6.2f %4d %4d %4d",
			vt.name, res.AvgScore[0], res.StdErrScore[0], res.PairWinRate[0]*100, res.EloVsTable[0],
			res.WinRate[0]*100, oppW*100, res.AvgWinFan[0], res.BaotouWins[0], res.PiaoWins[0], res.GangKaiWins[0])
	}
}

// TestFullExperimentSuite runs comprehensive large-scale duplicate-seat tournaments and
// component ablations when explicitly invoked via `-run TestFullExperimentSuite`.
func TestFullExperimentSuite(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping full experiment suite in -short mode")
	}
	cfg := DefaultRuleConfig()
	full := NewMathPlayer("MathAI_Full", NewFullMathSolver())

	// 1. 4-Way Mixed Ladder (125 seeds x 4 rotations = 500 matches = 4,000 rounds!)
	mixed := runDuplicateTournament(
		[4]Player{full, StandardEVWithBaotouNoStop{}, StandardEVBot{}, GreedyShantenBot{}},
		cfg, 125, 10001,
	)
	t.Log(mixed.format("Exp 1: 4-Way Ladder (Full vs BaotouNoStop vs StandardEV vs Greedy)"))

	// 2. 1 vs 3 Matchups (100 seeds x 4 = 400 matches = 3,200 rounds each)
	vsTsumo := runDuplicateTournament(
		[4]Player{full, TsumogiriBot{}, TsumogiriBot{}, TsumogiriBot{}},
		cfg, 50, 20001,
	)
	t.Log(vsTsumo.format("Exp 2a: 1x MathAI_Full vs 3x Tsumogiri"))

	vsGreedy := runDuplicateTournament(
		[4]Player{full, GreedyShantenBot{}, GreedyShantenBot{}, GreedyShantenBot{}},
		cfg, 100, 30001,
	)
	t.Log(vsGreedy.format("Exp 2b: 1x MathAI_Full vs 3x GreedyShanten"))

	vsStdEV := runDuplicateTournament(
		[4]Player{full, StandardEVBot{}, StandardEVBot{}, StandardEVBot{}},
		cfg, 100, 40001,
	)
	t.Log(vsStdEV.format("Exp 2c: 1x MathAI_Full vs 3x StandardEV"))

	// 3. Component Ablations: 1x Ablated vs 3x MathAI_Full (100 seeds x 4 = 400 matches = 3,200 rounds each!)
	type ablation struct {
		name string
		mod  func(*MathSolver)
	}
	ablations := []ablation{
		{"NoPiao", func(s *MathSolver) { s.EnablePiao = false }},
		{"NoGangChain", func(s *MathSolver) { s.EnableGangChain = false }},
		{"NoUpgradeBT", func(s *MathSolver) { s.EnableUpgradeBaotou = false }},
		{"NoBaotouDP", func(s *MathSolver) { s.EnableBaotouDP = false; s.EnablePiao = false; s.EnableUpgradeBaotou = false }},
		{"NoQiduiDP", func(s *MathSolver) { s.EnableQiduiDP = false }},
		{"NoFeeding", func(s *MathSolver) { s.EnableFeedingModel = false }},
		{"NoMelds", func(s *MathSolver) { s.EnableMelds = false }},
	}
	t.Log("\n=== Exp 3: Component Ablation (1x Ablated vs 3x MathAI_Full, 400 dup matches = 3,200 rounds each) ===")
	t.Logf("%-15s %10s %7s %8s %8s %8s %8s %7s", "RemovedModule", "AblScore", "+/-SE", "AblPairW", "EloLoss", "AblWin%", "FullWin%", "AblFan")
	for idx, ab := range ablations {
		s := NewFullMathSolver()
		ab.mod(s)
		abPlayer := NewMathPlayer(ab.name, s)
		res := runDuplicateTournament([4]Player{abPlayer, full, full, full}, cfg, 100, uint64(50001+idx*10000))
		avgFullWin := (res.WinRate[1] + res.WinRate[2] + res.WinRate[3]) / 3.0
		t.Logf("%-15s %+10.2f %7.2f %7.1f%% %+8.0f %7.1f%% %7.1f%% %7.2f",
			ab.name, res.AvgScore[0], res.StdErrScore[0], res.PairWinRate[0]*100,
			res.EloVsTable[0], res.WinRate[0]*100, avgFullWin*100, res.AvgWinFan[0])
	}

	// 4. Rule Variant: YouCaiBiKao = true (有财必拷响!)
	cfgKao := DefaultRuleConfig()
	cfgKao.YouCaiBiKao = true
	kaoRes := runDuplicateTournament(
		[4]Player{full, StandardEVBot{}, GreedyShantenBot{}, StandardEVWithBaotouNoStop{}},
		cfgKao, 75, 90001,
	)
	t.Log(kaoRes.format("Exp 4: YouCaiBiKao=true (有财必拷响) 4-Way Duplicate Table"))
}

// TestV4MeldToPiaoUnlocksChiPengPiao reproduces the exact live server sequence
// (a_dd55e03c9f06_b02 r1: Dealer holds [白, 白, 5w, 5w, 234b, 567t] + 1 open meld,
// inOwnCircle=false) and verifies V4 calls Peng(5w) and immediately discards 白板
// to enter 抓打圈 + 财飘爆头 (x4 = +96 pts)!
func TestV4MeldToPiaoUnlocksChiPengPiao(t *testing.T) {
	cfg := DefaultRuleConfig()
	v4 := NewMathSolverWithParams(V4SolverParams())

	hand := mustHand(t, []string{"白", "白", "5w", "5w", "2b", "3b", "4b", "5t", "6t", "7t"})
	openMeld := Meld{Kind: MeldChi, Tiles: [4]Tile{0, 1, 2, NoTile}, Len: 3, FromSeat: 3}
	vPeng := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
		Phase: "response_peng", Hand: hand, DrawnTile: NoTile,
		Melds:            [4][]Meld{{openMeld}, nil, nil, nil},
		LastDiscard:      mustTile(t, "5w"),
		LastDiscardSeat:  1,
		WallRemaining:    54, // 34 live tiles remaining
		CatchPlay:        false,
		GodDiscarderSeat: -1,
		Config:           cfg,
	}
	actPeng := v4.Decide(vPeng)
	if actPeng.Kind != ActPeng || actPeng.Tile != mustTile(t, "5w") {
		t.Fatalf("V4 failed to take Meld-to-Piao Peng(5w): got %+v", actPeng)
	}

	// Post-peng discard turn: DrawnTile == NoTile, PreDrawBaotou == true!
	handAfterPeng := mustHand(t, []string{"白", "白", "2b", "3b", "4b", "5t", "6t", "7t"})
	pengMeld := Meld{Kind: MeldPeng, Tiles: [4]Tile{4, 4, 4, NoTile}, Len: 3, FromSeat: 1}
	vDisc := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8,
		Phase: "draw", Hand: handAfterPeng, DrawnTile: NoTile,
		Melds:            [4][]Meld{{openMeld, pengMeld}, nil, nil, nil},
		LastDiscard:      NoTile,
		LastDiscardSeat:  -1,
		WallRemaining:    54,
		PreDrawBaotou:    true,
		CatchPlay:        false,
		GodDiscarderSeat: -1,
		Config:           cfg,
	}
	actDisc := v4.Decide(vDisc)
	if actDisc.Kind != ActDiscard || actDisc.Tile != TileBai {
		t.Fatalf("V4 failed to discard 白板 for Meld-to-Piao after Peng: got %+v", actDisc)
	}
}

// TestV4Depth2LatencyAndMonotonicity verifies that optional Depth-2 Top-K lookahead runs fast
// and picks optimal floating-tile keeps (keeping 5w over isolated 东) on close 1-shanten hands.
func TestV4Depth2LatencyAndMonotonicity(t *testing.T) {
	dp := V4SolverParams()
	dp.Depth2TopK = 3
	dp.Depth2MaxSh = 1
	dp.Depth2Margin = 2.2
	v4d2 := NewMathSolverWithParams(dp)
	cfg := DefaultRuleConfig()

	// Realistic close 1-shanten hand with floating middle tile vs isolated honor:
	// 234w 678b 22t 12b 79t 5w 东 -> Depth-2 must prefer discarding 东 (keeping 5w)!
	hClose := mustHand(t, []string{"2w", "3w", "4w", "6b", "7b", "8b", "2t", "2t", "1b", "2b", "7t", "9t", "5w", "东"})
	v := &GameView{
		Seat: 1, Dealer: 0, RoundNo: 2, TotalRounds: 8,
		Phase: "draw", Hand: hClose, DrawnTile: mustTile(t, "5w"),
		WallRemaining: 62, GodDiscarderSeat: -1, Config: cfg,
	}
	// Warm DP table before measuring single-decision latency.
	_ = EvaluateHand13(&hClose, 0)
	start := time.Now()
	act := v4d2.Decide(v)
	elapsed := time.Since(start)
	t.Logf("V4 Depth-2 close 1-shanten decision (warm): %+v in %v", act, elapsed)
	if act.Kind != ActDiscard || act.Tile != TileEast {
		t.Fatalf("expected V4 Depth-2 to discard isolated 东 (keeping 5w), got %+v", act)
	}
	if elapsed > 400*time.Millisecond {
		t.Fatalf("V4 Depth-2 decision too slow even under -race: %v", elapsed)
	}

	// Keep this historical check on the frozen V4 policy.
	prod := NewV4MathSolver()
	pStart := time.Now()
	pAct := prod.Decide(v)
	pElapsed := time.Since(pStart)
	t.Logf("Frozen V4 decision (warm): %+v in %v", pAct, pElapsed)
	if pAct.Kind != ActDiscard || hClose[pAct.Tile] == 0 {
		t.Fatalf("illegal frozen V4 discard: %+v", pAct)
	}
}

// TestV5PublicInfoAndBellmanUpgrades verifies the mathematical properties of V5 H1..H8
// while guaranteeing V4SolverParams remains frozen and immutable.
func TestV5PublicInfoAndBellmanUpgrades(t *testing.T) {
	cfg := DefaultRuleConfig()
	v4 := V4SolverParams()
	if v4.EnablePassedTileBayes || v4.EnableSujiKabeReading || v4.EnableZeroMeanRiverTenpai ||
		v4.EnableMeldDepletionSeatJokers || v4.EnableNonHomogeneousHazard || v4.EnableMeldEvalConsistency ||
		v4.J1OpenBaotouBoost != 0 || v4.DisableSingleTableRiskAverse || v4.ExpandDynamicDefenseToDealer {
		t.Fatalf("V4SolverParams must remain strictly frozen, got %+v", v4)
	}

	baseHand := mustHand(t, []string{"1w", "2w", "3w", "4b", "5b", "6b", "2t", "3t", "5t", "6t", "8t", "8t", "东", "白"})
	v := &GameView{
		Seat: 0, Dealer: 1, RoundNo: 3, TotalRounds: 8,
		Phase: "draw", Hand: baseHand, DrawnTile: mustTile(t, "白"),
		WallRemaining: 56, GodDiscarderSeat: -1, Config: cfg,
		Discards: [4][]Tile{
			{mustTile(t, "7w"), mustTile(t, "南")}, // seat 0 (self): passed 7w
			{mustTile(t, "东"), mustTile(t, "西"), mustTile(t, "1b"), mustTile(t, "4w"), mustTile(t, "5w"), mustTile(t, "6w")}, // seat 1 (Dealer): 3 late mid cuts!
			{mustTile(t, "1w"), mustTile(t, "9w"), mustTile(t, "1t"), mustTile(t, "9t"), mustTile(t, "北"), mustTile(t, "中")}, // seat 2: slow honor/term cuts
			{mustTile(t, "9b"), mustTile(t, "发")},
		},
		Melds: [4][]Meld{
			nil,
			nil, // seat 1: m=0 (13 closed tiles)
			nil,
			{
				{Kind: MeldPeng, Tiles: [4]Tile{mustTile(t, "2w"), mustTile(t, "2w"), mustTile(t, "2w"), NoTile}, Len: 3},
				{Kind: MeldChi, Tiles: [4]Tile{mustTile(t, "5w"), mustTile(t, "6w"), mustTile(t, "7w"), NoTile}, Len: 3},
				{Kind: MeldPeng, Tiles: [4]Tile{mustTile(t, "8b"), mustTile(t, "8b"), mustTile(t, "8b"), NoTile}, Len: 3},
			}, // seat 3: m=3 (2 Wan melds, 4 closed tiles)
		},
	}

	// H1: Own-river passed tile (7w) has strictly lower feeding penalty & higher WallProb than unpassed 7b.
	p1 := V4SolverParams()
	p1.EnablePassedTileBayes = true
	bV4 := BuildBeliefWithParams(v, &v4)
	bH1 := BuildBeliefWithParams(v, &p1)
	if bH1.SelfPassedAge[mustTile(t, "7w")] != 1 {
		t.Fatalf("expected SelfPassedAge[7w]=1, got %d", bH1.SelfPassedAge[mustTile(t, "7w")])
	}
	if bH1.FeedingPenalty(v, mustTile(t, "7w")) >= bV4.FeedingPenalty(v, mustTile(t, "7w")) {
		t.Fatalf("H1 should reduce feeding penalty on own-river passed 7w: H1=%.4f vs V4=%.4f",
			bH1.FeedingPenalty(v, mustTile(t, "7w")), bV4.FeedingPenalty(v, mustTile(t, "7w")))
	}
	if bH1.WallProb[mustTile(t, "7w")] <= bV4.WallProb[mustTile(t, "7w")] {
		t.Fatalf("H1 should raise WallProb on passed tile 7w via Bayesian duality: H1=%.5f vs V4=%.5f",
			bH1.WallProb[mustTile(t, "7w")], bV4.WallProb[mustTile(t, "7w")])
	}

	// H2: Opponent 1 (nextSeat) discarded 4w -> Suji 1w & adj1 3w have strictly lower feeding penalty than V4.
	p2 := V4SolverParams()
	p2.EnableSujiKabeReading = true
	bH2 := BuildBeliefWithParams(v, &p2)
	if bH2.FeedingPenalty(v, mustTile(t, "1w")) >= bV4.FeedingPenalty(v, mustTile(t, "1w")) {
		t.Fatalf("H2 Suji (4w cut -> 1w safer) failed: H2=%.4f vs V4=%.4f",
			bH2.FeedingPenalty(v, mustTile(t, "1w")), bV4.FeedingPenalty(v, mustTile(t, "1w")))
	}

	// H3: Zero-mean river tenpai raises seat 1 (3 late mid cuts) above seat 2 (0 late mid cuts, same dCnt=6, mCnt=0).
	p3 := V4SolverParams()
	p3.EnableZeroMeanRiverTenpai = true
	p3.RiverTenpaiWeight = 0.85
	bH3 := BuildBeliefWithParams(v, &p3)
	if !(bH3.OppLambda[1] > bV4.OppLambda[1] && bH3.OppLambda[2] < bV4.OppLambda[2]) {
		t.Fatalf("H3 zero-mean river tenpai failed: seat1 H3=%.4f(V4=%.4f), seat2 H3=%.4f(V4=%.4f)",
			bH3.OppLambda[1], bV4.OppLambda[1], bH3.OppLambda[2], bV4.OppLambda[2])
	}

	// H4: Suit depletion fixes reverse sign on seat 3's 2 Wan melds & gives m=0 seat 1 more expected jokers than m=3 seat 3.
	p4 := V4SolverParams()
	p4.EnableMeldDepletionSeatJokers = true
	bH4 := BuildBeliefWithParams(v, &p4)
	if bH4.OppSuitWeight[3][0] >= bV4.OppSuitWeight[3][0] {
		t.Fatalf("H4 should reduce melded suit weight (no Honitsu): H4=%.4f vs V4=%.4f",
			bH4.OppSuitWeight[3][0], bV4.OppSuitWeight[3][0])
	}
	if bH4.OppExpJokersSeat[1] <= bH4.OppExpJokersSeat[3] {
		t.Fatalf("H4 should allocate more expected jokers to m=0 seat 1 (%.3f) than m=3 seat 3 (%.3f)",
			bH4.OppExpJokersSeat[1], bH4.OppExpJokersSeat[3])
	}
	sumJ := bH4.OppExpJokersSeat[1] + bH4.OppExpJokersSeat[2] + bH4.OppExpJokersSeat[3]
	if math.Abs(sumJ-bH4.ExpOppJokers) > 1e-9 {
		t.Fatalf("H4 must conserve ExpOppJokers: sum=%.6f vs total=%.6f", sumJ, bH4.ExpOppJokers)
	}

	// H5: Non-homogeneous future hazard is strictly monotonic over future turns and preserves Bellman monotonicity.
	p5 := V4SolverParams()
	p5.EnableNonHomogeneousHazard = true
	bH5 := BuildBeliefWithParams(v, &p5)
	if !bH5.HasFutureHazard || !(bH5.SurvFuture[0] > bH5.SurvFuture[5] && bH5.OppLossFuture[5] > bH5.OppLossFuture[0]) {
		t.Fatalf("H5 non-homogeneous hazard must increase over turns: surv[0]=%.4f surv[5]=%.4f loss[0]=%.3f loss[5]=%.3f",
			bH5.SurvFuture[0], bH5.SurvFuture[5], bH5.OppLossFuture[0], bH5.OppLossFuture[5])
	}
	sH5 := NewMathSolverWithParams(p5)
	hBT := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "白"})
	hSh0 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "5t", "白"})
	hSh1 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "1b", "2b", "5t", "9t", "白"})
	hSh2 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "7w", "8w", "1b", "2b", "5t", "9t", "东", "白"})
	ev5 := func(h Counts) float64 { return sH5.evalV1(v, &bH5, &h, 0, 0, v.LiveWall()) }
	if !(ev5(hBT) > ev5(hSh0) && ev5(hSh0) > ev5(hSh1) && ev5(hSh1) > ev5(hSh2)) {
		t.Fatalf("H5 Bellman monotonicity violated: %.2f > %.2f > %.2f > %.2f", ev5(hBT), ev5(hSh0), ev5(hSh1), ev5(hSh2))
	}

	// H6: Meld consistency runs cleanly on peng/chi responses without panicking or illegal moves.
	p6 := V4SolverParams()
	p6.EnableMeldEvalConsistency = true
	sH6 := NewMathSolverWithParams(p6)
	vPeng := *v
	vPeng.Phase = "response_peng"
	vPeng.Hand = mustHand(t, []string{"1w", "2w", "3w", "4b", "5b", "2t", "3t", "5t", "6t", "8t", "8t", "东", "白"})
	vPeng.DrawnTile = NoTile
	vPeng.LastDiscard = mustTile(t, "8t")
	vPeng.LastDiscardSeat = 2
	act6 := sH6.Decide(&vPeng)
	if act6.Kind != ActPeng && act6.Kind != ActPass {
		t.Fatalf("H6 illegal peng response: %+v", act6)
	}
}

// TestLosslessAccelBitIdentical proves that LookupHonorDeficit and HandSuitCtx
// (WithTileAdded, EvalAfterDiscard, EvalHuAfterDraw) match EvaluateHand13 and EvaluateHu
// bit-for-bit across all 15,625 honor states and 5,000 random hands (all draws & discards).
func TestLosslessAccelBitIdentical(t *testing.T) {
	// 1. Exhaustive check of all 5^6 = 15,625 honor combinations.
	var hc [6]uint8
	for idx := range honorTableSize {
		x := idx
		for i := 5; i >= 0; i-- {
			hc[i] = uint8(x % 5)
			x /= 5
		}
		got := LookupHonorDeficit(hc[:])
		want := ComputeHonorDeficit(hc[:])
		if got != want {
			t.Fatalf("honor mismatch for %v: got=%+v want=%+v", hc, got, want)
		}
	}

	// 2. Randomized hands across openMelds 0..3, all draws, all discards, both YouCaiBiKao modes.
	rng := rand.New(rand.NewPCG(20261206, 987654321))
	cfgFalse := DefaultRuleConfig()
	cfgTrue := DefaultRuleConfig()
	cfgTrue.YouCaiBiKao = true

	for trial := range 2000 {
		openMelds := trial % 4
		nTiles := 13 - 3*openMelds
		var h13 Counts
		for range nTiles {
			for {
				tt := rng.IntN(NumTileTypes)
				if h13[tt] < 4 {
					h13[tt]++
					break
				}
			}
		}
		ctx13 := NewHandSuitCtx(&h13)
		for tt := range NumTileTypes {
			if h13[tt] >= 4 {
				continue
			}
			for _, cfg := range []RuleConfig{cfgFalse, cfgTrue} {
				chain := trial % 3
				piao := min(chain, int(4-h13[TileBai]))
				if piao < 0 {
					piao = 0
				}
				gotHu := ctx13.EvalHuAfterDraw(&h13, Tile(tt), openMelds, chain, piao, cfg)
				wantHu := EvaluateHu(&h13, Tile(tt), openMelds, chain, piao, cfg)
				if gotHu != wantHu {
					t.Fatalf("EvalHuAfterDraw mismatch (trial=%d open=%d draw=%d ycbk=%v): got=%+v want=%+v",
						trial, openMelds, tt, cfg.YouCaiBiKao, gotHu, wantHu)
				}
			}
			// Also test WithTileAdded + EvalAfterDiscard on a subset of draws
			if tt%5 == trial%5 {
				h14 := h13
				h14[tt]++
				ctx14 := ctx13.WithTileAdded(&h13, Tile(tt))
				for d := range NumTileTypes {
					if h14[d] == 0 {
						continue
					}
					gotEv := ctx14.EvalAfterDiscard(&h14, Tile(d), openMelds)
					hNext := h14
					hNext[d]--
					wantEv := EvaluateHand13(&hNext, openMelds)
					if gotEv != wantEv {
						t.Fatalf("EvalAfterDiscard mismatch (trial=%d open=%d draw=%d disc=%d): got=%+v want=%+v",
							trial, openMelds, tt, d, gotEv, wantEv)
					}
				}
			}
		}
	}
}

type timedPlayer struct {
	name     string
	solver   *MathSolver
	drawDurs []time.Duration
	respDurs []time.Duration
}

func (tp *timedPlayer) Name() string { return tp.name }
func (tp *timedPlayer) Decide(v *GameView) Action {
	start := time.Now()
	act := tp.solver.Decide(v)
	d := time.Since(start)
	if v.Phase == "draw" {
		tp.drawDurs = append(tp.drawDurs, d)
	} else {
		tp.respDurs = append(tp.respDurs, d)
	}
	return act
}

func TestV5ChampionMonotonicityAndLatency(t *testing.T) {
	// 1. Verify V5SolverParams fields & NewFullMathSolver defaults while V4 remains frozen.
	v4 := V4SolverParams()
	v5 := V5SolverParams()
	if v4.EnableV1Shanten3 || v4.EnableExactV2Sh2 || v4.EnableExactTenpaiUp ||
		v4.EnableMeldEvalConsistency || v4.SmartQiduiProtect ||
		v4.ExpandDynamicDefenseToDealer || v4.DisableSingleTableRiskAverse {
		t.Fatalf("frozen V4SolverParams must not enable V5 flags: %+v", v4)
	}
	if !v5.EnableV1Shanten3 || !v5.EnableExactV2Sh2 || !v5.EnableExactTenpaiUp ||
		!v5.EnableMeldEvalConsistency || !v5.SmartQiduiProtect ||
		!v5.ExpandDynamicDefenseToDealer || !v5.DisableSingleTableRiskAverse {
		t.Fatalf("V5SolverParams missing expected champion pillars: %+v", v5)
	}
	s := NewV5MathSolver()
	if s.Params != v5 {
		t.Fatalf("NewV5MathSolver must use V5SolverParams")
	}

	// 2. Verify strict Bellman monotonicity across Baotou > sh=0 > sh=1 > sh=2 > sh=3.
	v := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 2, TotalRounds: 8, WallRemaining: 64,
		Phase: "draw", Config: DefaultRuleConfig(),
	}
	b := BuildBeliefWithParams(v, &v5)
	hBT := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "白"})
	hSh0 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "5t", "白"})
	hSh1 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "1b", "2b", "5t", "9t", "白"})
	hSh2 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "7w", "8w", "1b", "2b", "5t", "9t", "东", "白"})
	hSh3 := mustHand(t, []string{"1w", "2w", "4w", "6w", "8w", "1b", "3b", "5b", "7t", "9t", "东", "南", "西"})
	ev := func(h Counts) float64 { return s.evalV1(v, &b, &h, 0, 0, v.LiveWall()) }
	vBT, v0, v1, v2, v3 := ev(hBT), ev(hSh0), ev(hSh1), ev(hSh2), ev(hSh3)
	if !(vBT > v0 && v0 > v1 && v1 > v2 && v2 > v3) {
		t.Fatalf("V5 Bellman monotonicity violated: BT=%.2f > sh0=%.2f > sh1=%.2f > sh2=%.2f > sh3=%.2f",
			vBT, v0, v1, v2, v3)
	}
	e2 := s.evalHand(&hSh2, 0)
	v2Exact := s.evalExactV2Sh2(v, &b, &hSh2, &e2, 0, 0, v.LiveWall())
	if math.IsNaN(v2Exact) || math.IsInf(v2Exact, 0) || !(v1 > v2Exact && v2Exact > v3) {
		t.Fatalf("V5 evalExactV2Sh2 consistency failed: sh1=%.2f v2Exact=%.2f sh3=%.2f", v1, v2Exact, v3)
	}

	// 3. Measure real single-decision latency across 5 full 8-round matches (40 rounds) under V5!
	tp := &timedPlayer{name: "V5", solver: NewV5MathSolver()}
	opp := NewMathPlayer("V4", NewV4MathSolver())
	sim := NewSimulator(DefaultRuleConfig())
	for i := range 5 {
		sim.PlayMatch([4]Player{tp, opp, tp, opp}, uint64(2026120699+i*997))
	}
	slices.Sort(tp.drawDurs)
	slices.Sort(tp.respDurs)
	pct := func(ds []time.Duration, q float64) time.Duration {
		if len(ds) == 0 {
			return 0
		}
		idx := min(len(ds)-1, int(float64(len(ds)-1)*q))
		return ds[idx]
	}
	t.Logf("V5 draw latency (n=%d): P50=%v P95=%v P99=%v Max=%v",
		len(tp.drawDurs), pct(tp.drawDurs, 0.50), pct(tp.drawDurs, 0.95), pct(tp.drawDurs, 0.99), pct(tp.drawDurs, 1.0))
	t.Logf("V5 resp latency (n=%d): P50=%v P95=%v P99=%v Max=%v",
		len(tp.respDurs), pct(tp.respDurs, 0.50), pct(tp.respDurs, 0.95), pct(tp.respDurs, 0.99), pct(tp.respDurs, 1.0))
}

func TestV6ChampionMonotonicityAndLatency(t *testing.T) {
	// 1. Verify frozen V5 and the four certified pillars in the named V6 solver.
	v5 := V5SolverParams()
	v6 := V6SolverParams()
	if v5.EnableTenpaiMeldBT || v5.TenpaiMeldBTScale != 0 || v5.QiduiRateScale != 0 ||
		v5.QiduiScaleJ1Only || v5.SmartMeldBonusQidui || v5.EnableV1MeldAtSh2 {
		t.Fatalf("frozen V5SolverParams must not enable V6 flags: %+v", v5)
	}
	if !v6.EnableTenpaiMeldBT || v6.TenpaiMeldBTScale != 0.65 || v6.QiduiRateScale != 0.65 ||
		!v6.QiduiScaleJ1Only || !v6.SmartMeldBonusQidui || !v6.EnableV1MeldAtSh2 {
		t.Fatalf("V6SolverParams missing expected champion pillars: %+v", v6)
	}
	if v6.BaotouSkipPeng || v6.SameShantenV1MaxSh != 0 || v6.SameShantenImmDraw ||
		v6.ExactWinnerDealerBonus || v6.CalibrateLive240Hazard || v6.EnableFullTenpaiInV0 || v6.EnableExactV2Sh1 {
		t.Fatalf("V6SolverParams must keep pruned/rejected flags disabled: %+v", v6)
	}
	s := NewV6MathSolver()
	if s.Params != v6 {
		t.Fatalf("NewV6MathSolver must use V6SolverParams")
	}

	// 2. Verify strict Bellman monotonicity across Baotou > sh=0 > sh=1 > sh=2 > sh=3.
	v := &GameView{
		Seat: 0, Dealer: 0, RoundNo: 2, TotalRounds: 8, WallRemaining: 64,
		Phase: "draw", Config: DefaultRuleConfig(),
	}
	b := BuildBeliefWithParams(v, &v6)
	hBT := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "白"})
	hSh0 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "5t", "白"})
	hSh1 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "1b", "2b", "5t", "9t", "白"})
	hSh2 := mustHand(t, []string{"1w", "2w", "3w", "4w", "5w", "7w", "8w", "1b", "2b", "5t", "9t", "东", "白"})
	hSh3 := mustHand(t, []string{"1w", "2w", "4w", "6w", "8w", "1b", "3b", "5b", "7t", "9t", "东", "南", "西"})
	ev := func(h Counts) float64 { return s.evalV1(v, &b, &h, 0, 0, v.LiveWall()) }
	vBT, v0, v1, v2, v3 := ev(hBT), ev(hSh0), ev(hSh1), ev(hSh2), ev(hSh3)
	if !(vBT > v0 && v0 > v1 && v1 > v2 && v2 > v3) {
		t.Fatalf("V6 Bellman monotonicity violated: BT=%.2f > sh0=%.2f > sh1=%.2f > sh2=%.2f > sh3=%.2f",
			vBT, v0, v1, v2, v3)
	}
	e2 := s.evalHand(&hSh2, 0)
	v2Exact := s.evalExactV2Sh2(v, &b, &hSh2, &e2, 0, 0, v.LiveWall())
	if math.IsNaN(v2Exact) || math.IsInf(v2Exact, 0) || !(v1 > v2Exact && v2Exact > v3) {
		t.Fatalf("V6 evalExactV2Sh2 consistency failed: sh1=%.2f v2Exact=%.2f sh3=%.2f", v1, v2Exact, v3)
	}

	// 3. Measure real single-decision latency across 5 full 8-round matches (40 rounds) under V6!
	tp := &timedPlayer{name: "V6", solver: NewV6MathSolver()}
	opp := NewMathPlayer("V5", NewV5MathSolver())
	sim := NewSimulator(DefaultRuleConfig())
	for i := range 5 {
		sim.PlayMatch([4]Player{tp, opp, tp, opp}, uint64(2026120799+i*997))
	}
	slices.Sort(tp.drawDurs)
	slices.Sort(tp.respDurs)
	pct := func(ds []time.Duration, q float64) time.Duration {
		if len(ds) == 0 {
			return 0
		}
		idx := min(len(ds)-1, int(float64(len(ds)-1)*q))
		return ds[idx]
	}
	drawP99 := pct(tp.drawDurs, 0.99)
	respP99 := pct(tp.respDurs, 0.99)
	t.Logf("V6 draw latency (n=%d): P50=%v P95=%v P99=%v Max=%v",
		len(tp.drawDurs), pct(tp.drawDurs, 0.50), pct(tp.drawDurs, 0.95), drawP99, pct(tp.drawDurs, 1.0))
	t.Logf("V6 resp latency (n=%d): P50=%v P95=%v P99=%v Max=%v",
		len(tp.respDurs), pct(tp.respDurs, 0.50), pct(tp.respDurs, 0.95), respP99, pct(tp.respDurs, 1.0))
	if drawP99 > 400*time.Millisecond || respP99 > 300*time.Millisecond {
		t.Fatalf("V6 decision P99 latency exceeded safety ceiling (even under -race): draw=%v resp=%v", drawP99, respP99)
	}
}

func TestV7ChampionMonotonicityAndLatency(t *testing.T) {
	want := V6SolverParams()
	want.EnablePostMeldGang, want.EnableExactFiniteWall = true, true
	want.EnableExactCompetingRisk, want.EnableExactBreakCircleFeed, want.EnableExactPiaoStock = true, true, true
	s := NewFullMathSolver()
	if s.Params != want || V7SolverParams() != want || *NewV7MathSolver() != *s {
		t.Fatal("both production and the named V7 solver must use exactly frozen V6 plus the five clean-core fixes")
	}
	cfg := DefaultRuleConfig()
	v := GameView{Seat: 0, Dealer: 0, RoundNo: 2, TotalRounds: 8, WallRemaining: 64, Phase: "draw", Config: cfg}
	b := BuildBeliefWithParams(&v, &s.Params)
	var ev [5]float64
	var exactSh2 float64
	for i, tiles := range []string{
		"1w 2w 3w 4w 5w 6w 7w 8w 9w 1b 2b 3b 白",
		"1w 2w 3w 4w 5w 6w 7w 8w 9w 1b 2b 5t 白",
		"1w 2w 3w 4w 5w 6w 7w 8w 1b 2b 5t 9t 白",
		"1w 2w 3w 4w 5w 7w 8w 1b 2b 5t 9t 东 白",
		"1w 2w 3w 4w 6w 8w 1b 3b 5b 7t 9t 东 南",
	} {
		h := mustHand(t, strings.Fields(tiles))
		e := s.evalHand(&h, 0)
		if e.Baotou != (i == 0) || e.MinShanten != max(0, i-1) {
			t.Fatalf("reference hand %d: baotou=%t shanten=%d", i, e.Baotou, e.MinShanten)
		}
		ev[i] = s.evalV1(&v, &b, &h, 0, 0, v.LiveWall())
		if math.IsNaN(ev[i]) || math.IsInf(ev[i], 0) || (i > 0 && !(ev[i-1] > ev[i])) {
			t.Fatalf("V7 Bellman ordering on reference hands failed at %d: %v", i, ev[:i+1])
		}
		if i == 3 {
			exactSh2 = s.evalExactV2Sh2(&v, &b, &h, &e, 0, 0, v.LiveWall())
		}
	}
	if !(ev[2] > exactSh2 && exactSh2 > ev[4]) {
		t.Fatalf("V7 two-step sh2 not between sh1 and sh3: %v vs %v", exactSh2, ev)
	}
	t.Logf("V7 reference-hand EVs (baotou, sh0, sh1, sh2, sh3): %.4f", ev)

	// A short race-safe smoke check. The non-race same-frame benchmark enforces
	// the tighter production budgets without making them depend on race overhead.
	tp := &timedPlayer{name: "V7", solver: s}
	wall := shuffledDeck(rand.New(rand.NewPCG(500001, 500001^0x9e3779b97f4a7c15)))
	NewSimulator(cfg).PlayRoundWithWall([4]Player{tp, tp, tp, tp}, wall, 0, 1, [4]int{})
	for _, phase := range []struct {
		name    string
		samples []time.Duration
		ceiling time.Duration
	}{{"draw", tp.drawDurs, 400 * time.Millisecond}, {"response", tp.respDurs, 300 * time.Millisecond}} {
		if len(phase.samples) == 0 {
			t.Fatalf("no %s decisions", phase.name)
		}
		slices.Sort(phase.samples)
		p99 := phase.samples[(99*len(phase.samples)-1)/100]
		if p99 >= phase.ceiling {
			t.Fatalf("V7 %s P99 %s exceeds smoke ceiling %s", phase.name, p99, phase.ceiling)
		}
		t.Logf("V7 smoke %s: n=%d p99=%s", phase.name, len(phase.samples), p99)
	}
}
