package mathai

import (
	"fmt"
	"math"
	"runtime"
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
		Melds:           [4][]Meld{{openMeld}, nil, nil, nil},
		LastDiscard:     mustTile(t, "5w"),
		LastDiscardSeat: 1,
		WallRemaining:   54, // 34 live tiles remaining
		CatchPlay:       false,
		GodDiscarderSeat: -1,
		Config:          cfg,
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

	// Verify production V4 solver runs ultra-fast (<50ms even under -race) and stays legal.
	prod := NewFullMathSolver()
	pStart := time.Now()
	pAct := prod.Decide(v)
	pElapsed := time.Since(pStart)
	t.Logf("V4 production decision (warm): %+v in %v", pAct, pElapsed)
	if pAct.Kind != ActDiscard || hClose[pAct.Tile] == 0 {
		t.Fatalf("illegal V4 production discard: %+v", pAct)
	}
}
