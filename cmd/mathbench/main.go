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
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/version"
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
	j0Delta            int
	j1Rounds, j1Wins   int
	j1Delta            int
	j2Rounds, j2Wins   int
	j2Delta            int
	dlrRounds, dlrWins int
	dlrDelta           int
	nonRounds, nonWins int
	nonDelta           int
}

type selfPlaySummary struct {
	title     string
	seedCount int
	matches   int
	rounds    int
	ryukyoku  int
	elapsed   time.Duration
	stats     teamMetrics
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
	pairedDiff   float64
	pairedSE     float64
	tStat        float64
	pValue       float64
	pairWinRateA float64
	h2hElo500    float64
}

func recordSeatMatch(tm *teamMetrics, ms *mathai.MatchStats, pos int) {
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

func recordSeatRound(tm *teamMetrics, rd *mathai.RoundStats, pos int) {
	tm.rounds++
	d := rd.Delta[pos]
	switch rd.TotalJokers[pos] {
	case 0:
		tm.j0Rounds++
		tm.j0Delta += d
		if rd.Winner == pos {
			tm.j0Wins++
		}
	case 1:
		tm.j1Rounds++
		tm.j1Delta += d
		if rd.Winner == pos {
			tm.j1Wins++
		}
	default:
		tm.j2Rounds++
		tm.j2Delta += d
		if rd.Winner == pos {
			tm.j2Wins++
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
	dst.j1Rounds += src.j1Rounds
	dst.j1Wins += src.j1Wins
	dst.j1Delta += src.j1Delta
	dst.j2Rounds += src.j2Rounds
	dst.j2Wins += src.j2Wins
	dst.j2Delta += src.j2Delta
	dst.dlrRounds += src.dlrRounds
	dst.dlrWins += src.dlrWins
	dst.dlrDelta += src.dlrDelta
	dst.nonRounds += src.nonRounds
	dst.nonWins += src.nonWins
	dst.nonDelta += src.nonDelta
}

func runSelfPlayCPU(title string, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, workers int) selfPlaySummary {
	start := time.Now()
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	type seedOut struct {
		stats    teamMetrics
		ryukyoku int
		rounds   int
	}

	jobs := make(chan int, min(seedCount, workers*8))
	results := make(chan seedOut, min(seedCount, workers*8))

	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			sim := mathai.NewSimulator(cfg)
			p := mathai.NewMathPlayer("V8", mathai.NewMathSolver())
			seated := [4]mathai.Player{p, p, p, p}
			for sIdx := range jobs {
				seed := baseSeed + uint64(sIdx)*1000003 + 97
				ms := sim.PlayMatch(seated, seed)
				var out seedOut
				for pos := range 4 {
					recordSeatMatch(&out.stats, &ms, pos)
				}
				for i := range ms.Rounds {
					rd := &ms.Rounds[i]
					out.rounds++
					if rd.Winner < 0 {
						out.ryukyoku++
					}
					for pos := range 4 {
						recordSeatRound(&out.stats, rd, pos)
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

	sum := selfPlaySummary{
		title:     title,
		seedCount: seedCount,
		matches:   seedCount,
		stats:     teamMetrics{name: "V8-SelfPlay"},
	}
	for r := range results {
		mergeTeam(&sum.stats, &r.stats)
		sum.ryukyoku += r.ryukyoku
		sum.rounds += r.rounds
	}
	sum.elapsed = time.Since(start)
	return sum
}

func run2v2DuplicateCPU(title string, newA, newB func() mathai.Player, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, workers int) match2v2Summary {
	start := time.Now()
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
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
		blockDiffA float64
	}

	jobs := make(chan int, min(seedCount, workers*8))
	results := make(chan seedOut, min(seedCount, workers*8))

	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			sim := mathai.NewSimulator(cfg)
			pA := wrapPublicView(newA())
			pB := wrapPublicView(newB())
			for sIdx := range jobs {
				seed := baseSeed + uint64(sIdx)*1000003 + 97
				out := seedOut{seedIndex: sIdx}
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
						recordSeatMatch(tm, &ms, pos)
					}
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
					out.blockDiffA += (sumA - sumB) / 4.0

					for i := range ms.Rounds {
						rd := &ms.Rounds[i]
						out.rounds++
						if rd.Winner < 0 {
							out.ryukyoku++
						}
						for pos := range 4 {
							tm := &out.b
							if isA[pos] {
								tm = &out.a
							}
							recordSeatRound(tm, rd, pos)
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
	sum.a.name = newA().Name()
	sum.b.name = newB().Name()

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

func printTeamRows(teams []teamMetrics) {
	fmt.Printf("%-18s %8s %7s %6s %7s %7s %6s %6s %7s %6s %6s %5s %5s %7s\n",
		"Team", "AvgScore", "AvgRank", "1st%", "PairW%", "Win%", "AvgFan", "BT%", "Piao/2P", "Gang", "7p", "4Bai", "MaxF", ">=60/<=-60")
	for _, tm := range teams {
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
	for _, tm := range teams {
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

func printSelfPlaySummary(s selfPlaySummary) {
	rps := float64(s.rounds) / math.Max(s.elapsed.Seconds(), 1e-6)
	fmt.Printf("\n========================================================================================================\n")
	fmt.Printf("%s | %d matches (%d rounds, %d seeds) | ryukyoku=%.1f%% | elapsed=%v (%.0f rounds/s)\n",
		s.title, s.matches, s.rounds, s.seedCount, float64(s.ryukyoku)/float64(max(s.rounds, 1))*100, s.elapsed.Round(time.Millisecond), rps)
	fmt.Printf("--------------------------------------------------------------------------------------------------------\n")
	printTeamRows([]teamMetrics{s.stats})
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
	printTeamRows([]teamMetrics{s.a, s.b})
}

func main() {
	showVersion := flag.Bool("version", false, "print version and exit")
	mode := flag.String("mode", "selfplay", "simulation mode: selfplay | 2v2 | 1v3")
	opponent := flag.String("opponent", "", "2v2 opponent: greedy | tsumogiri | v8 | opp_shiye | opp_youmiya | opp_aaa")
	baseline := flag.String("baseline", "", "alias for -opponent in CPU 2v2 mode (e.g. v8)")
	candONNX := flag.String("candidate-onnx", "", "path to candidate RL ONNX model (CPU 2v2 / 1v3)")
	baseONNX := flag.String("baseline-onnx", "", "path to baseline RL ONNX model (CPU 2v2)")
	opps1v3 := flag.String("opps", "opp_shiye,opp_youmiya,opp_aaa", "3 comma-separated presets or .onnx paths for CPU 1v3")
	rounds := flag.Int("rounds", 16000, "target total rounds")
	seed := flag.Uint64("seed", 2026120501, "base deterministic seed")
	workers := flag.Int("workers", runtime.GOMAXPROCS(0), "CPU worker goroutines")
	ycbk := flag.Bool("youcaibikao", false, "enable 有财必考 rule variant")
	useGPU := flag.Bool("gpu", false, "run on GPU (NVIDIA CUDA or Intel SYCL/Level-Zero) via internal/mathai/gpubench")
	gpuDevice := flag.Int("gpu-device", 0, "GPU device ordinal")
	gpuBatch := flag.Int("gpu-batch", 0, "seeds per GPU kernel chunk (0 = auto)")
	ortProvider := flag.String("ort-provider", "", "ONNX Runtime execution provider for -candidate-onnx/-baseline-onnx (cpu, auto, openvino, openvino-gpu, openvino-cpu, cuda)")
	shuffleSeats := flag.Bool("shuffle-seats", true, "deterministically reshuffle relative opponent order and candidate seat per table inside 10-table 1v3 rooms")
	flag.Parse()

	if *showVersion {
		fmt.Printf("mathbench %s\n", version.Version)
		return
	}

	cfg := mathai.DefaultRuleConfig()
	cfg.YouCaiBiKao = *ycbk
	ruleLabel := "Std"
	if *ycbk {
		ruleLabel = "YouCaiBiKao"
	}

	modeName := strings.ToLower(strings.TrimSpace(*mode))
	oppName := strings.ToLower(strings.TrimSpace(*opponent))
	if oppName == "" {
		oppName = strings.ToLower(strings.TrimSpace(*baseline))
	}
	if oppName == "" {
		if *useGPU {
			oppName = "tsumogiri"
		} else {
			oppName = "greedy"
		}
	}

	if *useGPU {
		if strings.TrimSpace(*candONNX) != "" || strings.TrimSpace(*baseONNX) != "" {
			fmt.Fprintln(os.Stderr, "-candidate-onnx / -baseline-onnx run on CPU ORT engine; omit -gpu")
			os.Exit(2)
		}
		eng, err := gpubench.NewEngine(*gpuDevice)
		if err != nil {
			fmt.Fprintf(os.Stderr, "GPU init failed: %v\n", err)
			os.Exit(1)
		}
		defer eng.Close()
		fmt.Printf("GPU: %s\nKernels: %s\n", eng.DeviceSummary(), eng.KernelStats())

		switch modeName {
		case "selfplay":
			seeds := max(1, *rounds/cfg.Rounds)
			title := fmt.Sprintf("V8 4x Self-Play (%s)", ruleLabel)
			sum, err := eng.RunSelfPlay(title, cfg, seeds, *seed, *gpuBatch)
			if err != nil {
				fmt.Fprintf(os.Stderr, "GPU selfplay failed: %v\n", err)
				os.Exit(1)
			}
			fmt.Print(sum.FormatReport())
		case "2v2":
			var polB gpubench.PolicyKind
			var nameB string
			switch oppName {
			case "tsumogiri":
				polB = gpubench.PolicyTsumogiri
				nameB = "Tsumogiri"
			case "v8":
				polB = gpubench.PolicyV8
				nameB = "V8"
			default:
				fmt.Fprintf(os.Stderr, "unsupported GPU -opponent %q (supported on GPU: tsumogiri, v8; use CPU for greedy)\n", oppName)
				os.Exit(2)
			}
			seeds := max(1, *rounds/(2*cfg.Rounds))
			title := fmt.Sprintf("V8 vs %s (%s)", nameB, ruleLabel)
			sum, err := eng.Run2v2Duplicate(title, "V8", nameB, polB, cfg, seeds, *seed, *gpuBatch)
			if err != nil {
				fmt.Fprintf(os.Stderr, "GPU 2v2 failed: %v\n", err)
				os.Exit(1)
			}
			fmt.Print(sum.FormatReport())
		default:
			fmt.Fprintf(os.Stderr, "unknown -mode %q (expected selfplay or 2v2)\n", *mode)
			os.Exit(2)
		}
		return
	}

	switch modeName {
	case "selfplay":
		seeds := max(1, *rounds/cfg.Rounds)
		title := fmt.Sprintf("[CPU] V8 4x Self-Play (%s)", ruleLabel)
		sum := runSelfPlayCPU(title, cfg, seeds, *seed, *workers)
		printSelfPlaySummary(sum)
	case "2v2":
		var newA func() mathai.Player
		var labelA string
		if pth := strings.TrimSpace(*candONNX); pth != "" {
			pl, cleanup, err := loadONNXPlayer(pth, *ortProvider)
			if err != nil {
				fmt.Fprintf(os.Stderr, "load -candidate-onnx failed: %v\n", err)
				os.Exit(2)
			}
			defer cleanup()
			newA = func() mathai.Player { return pl }
			labelA = pl.Name()
		} else {
			newA = func() mathai.Player { return mathai.NewMathPlayer("V8", mathai.NewMathSolver()) }
			labelA = "V8"
		}

		var newB func() mathai.Player
		var labelB string
		if pth := strings.TrimSpace(*baseONNX); pth != "" {
			pl, cleanup, err := loadONNXPlayer(pth, *ortProvider)
			if err != nil {
				fmt.Fprintf(os.Stderr, "load -baseline-onnx failed: %v\n", err)
				os.Exit(2)
			}
			defer cleanup()
			newB = func() mathai.Player { return pl }
			labelB = pl.Name()
		} else {
			pl, ok := benchpreset.ResolvePlayer(oppName)
			if !ok {
				fmt.Fprintf(os.Stderr, "unknown -opponent/-baseline %q\n", oppName)
				os.Exit(2)
			}
			labelB = pl.Name()
			if oppName == "v8" && strings.TrimSpace(*candONNX) == "" {
				labelB = "V8-Clone"
			}
			nameCapture := oppName
			newB = func() mathai.Player {
				p, _ := benchpreset.ResolvePlayer(nameCapture)
				return p
			}
		}
		seeds := max(1, *rounds/(2*cfg.Rounds))
		title := fmt.Sprintf("2v2 Duplicate: %s vs %s (YCBK=%v)", labelA, labelB, *ycbk)
		sum := run2v2DuplicateCPU(title, newA, newB, cfg, seeds, *seed, *workers)
		print2v2Summary(sum)
	case "1v3":
		var candPlayer mathai.Player
		if pth := strings.TrimSpace(*candONNX); pth != "" {
			pl, cleanup, err := loadONNXPlayer(pth, *ortProvider)
			if err != nil {
				fmt.Fprintf(os.Stderr, "load -candidate-onnx failed: %v\n", err)
				os.Exit(2)
			}
			defer cleanup()
			candPlayer = pl
		} else {
			candPlayer = mathai.NewMathPlayer("V8", mathai.NewMathSolver())
		}
		parts := strings.Split(*opps1v3, ",")
		if len(parts) != 3 {
			fmt.Fprintf(os.Stderr, "-opps requires 3 comma-separated presets or .onnx paths, got %q\n", *opps1v3)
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
				pl, cl, err := loadONNXPlayer(name, *ortProvider)
				if err != nil {
					fmt.Fprintf(os.Stderr, "load 1v3 onnx opponent %q failed: %v\n", name, err)
					os.Exit(2)
				}
				oppCleanups = append(oppCleanups, cl)
				seated[i+1] = pl
				continue
			}
			pl, ok := benchpreset.ResolvePlayer(strings.ToLower(name))
			if !ok {
				fmt.Fprintf(os.Stderr, "unknown 1v3 opponent preset %q\n", name)
				os.Exit(2)
			}
			seated[i+1] = pl
		}
		seedCount1v3 := max(1, *rounds/(4*cfg.Rounds))
		title := fmt.Sprintf("1v3 Rotated: %s vs [%s] (YCBK=%v)", candPlayer.Name(), *opps1v3, *ycbk)
		res := run1v3RotationalCPU(title, seated, cfg, seedCount1v3, *seed, *workers, *shuffleSeats)
		print1v3CPUSummary(res)
	default:
		fmt.Fprintf(os.Stderr, "unknown -mode %q (expected selfplay, 2v2, or 1v3)\n", *mode)
		os.Exit(2)
	}
}
