package gpubench

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// TeamStats holds aggregated per-team performance and behavioral fingerprint metrics.
type TeamStats struct {
	Name       string
	SeatMatch  int // total seat-matches (e.g. 2v2: 4 * numSeeds; 1v3 candidate: 4 * numSeeds)
	Rounds     int // total table rounds
	SumScore   float64
	SumRank    float64
	SumPairW   float64
	Firsts     int
	Wins       int
	FanSum     int
	BTWins     int
	QiduiWins  int
	Piao1      int
	Piao2      int
	Gangs      int
	FourBai    int
	MaxFan     int
	Pengs      int
	Chis       int
	WinTurnSum int
	BigWin60   int
	BigLoss60  int

	// Stratified by total jokers (0, 1, 2+) and dealer/non-dealer
	JCount   [3]int
	JWin     [3]int
	JScore   [3]int
	DlrCnt   int
	DlrWin   int
	DlrScore int
	NonCnt   int
	NonWin   int
	NonScore int
}

func (t *TeamStats) AvgScore() float64 {
	if t.SeatMatch == 0 {
		return 0
	}
	return t.SumScore / float64(t.SeatMatch)
}

func (t *TeamStats) AvgRank() float64 {
	if t.SeatMatch == 0 {
		return 0
	}
	return t.SumRank / float64(t.SeatMatch)
}

func (t *TeamStats) WinRatePerSeatRound() float64 {
	denom := t.JCount[0] + t.JCount[1] + t.JCount[2]
	if denom == 0 {
		return 0
	}
	return 100.0 * float64(t.Wins) / float64(denom)
}

func (t *TeamStats) AvgFan() float64 {
	if t.Wins == 0 {
		return 0
	}
	return float64(t.FanSum) / float64(t.Wins)
}

func (t *TeamStats) BTRate() float64 {
	if t.Wins == 0 {
		return 0
	}
	return 100.0 * float64(t.BTWins) / float64(t.Wins)
}

func (t *TeamStats) QiduiRate() float64 {
	if t.Wins == 0 {
		return 0
	}
	return 100.0 * float64(t.QiduiWins) / float64(t.Wins)
}

func (t *TeamStats) AvgWinDraw() float64 {
	if t.Wins == 0 {
		return 0
	}
	return float64(t.WinTurnSum) / float64(t.Wins)
}

func (t *TeamStats) PengPerSeatRound() float64 {
	denom := t.JCount[0] + t.JCount[1] + t.JCount[2]
	if denom == 0 {
		return 0
	}
	return float64(t.Pengs) / float64(denom)
}

func (t *TeamStats) ChiPerSeatRound() float64 {
	denom := t.JCount[0] + t.JCount[1] + t.JCount[2]
	if denom == 0 {
		return 0
	}
	return float64(t.Chis) / float64(denom)
}

func (t *TeamStats) GangPerSeatRound() float64 {
	denom := t.JCount[0] + t.JCount[1] + t.JCount[2]
	if denom == 0 {
		return 0
	}
	return float64(t.Gangs) / float64(denom)
}

func (t *TeamStats) addSeat(m *GpuMatchOut, seat int) {
	t.SeatMatch++
	sc := m.Scores[seat]
	t.SumScore += float64(sc)
	t.SumRank += float64(m.Ranks[seat])
	t.SumPairW += float64(m.PairW[seat])
	if m.Ranks[seat] == 1.0 {
		t.Firsts++
	}
	if sc >= 60 {
		t.BigWin60++
	} else if sc <= -60 {
		t.BigLoss60++
	}
	t.Wins += int(m.Wins[seat])
	t.FanSum += int(m.FanSum[seat])
	t.BTWins += int(m.BTWins[seat])
	t.QiduiWins += int(m.QiduiWins[seat])
	t.Piao1 += int(m.Piao1[seat])
	t.Piao2 += int(m.Piao2[seat])
	t.Gangs += int(m.Gangs[seat])
	t.FourBai += int(m.FourBai[seat])
	if int(m.MaxFan[seat]) > t.MaxFan {
		t.MaxFan = int(m.MaxFan[seat])
	}
	t.Pengs += int(m.Pengs[seat])
	t.Chis += int(m.Chis[seat])
	t.WinTurnSum += int(m.WinTurnSum[seat])
	for j := range 3 {
		t.JCount[j] += int(m.JCount[seat][j])
		t.JWin[j] += int(m.JWin[seat][j])
		t.JScore[j] += int(m.JScore[seat][j])
	}
	t.DlrCnt += int(m.DlrCnt[seat])
	t.DlrWin += int(m.DlrWin[seat])
	t.DlrScore += int(m.DlrScore[seat])
	t.NonCnt += int(m.NonCnt[seat])
	t.NonWin += int(m.NonWin[seat])
	t.NonScore += int(m.NonScore[seat])
}

// Summary2v2 holds complete statistical results for a 2v2 duplicate GPU benchmark.
type Summary2v2 struct {
	RoomStats
	Title        string
	SeedCount    int
	Matches      int
	Rounds       int
	Ryukyoku     int
	Elapsed      time.Duration
	A, B         TeamStats
	PairedDiff   float64
	PairedSE     float64
	TStat        float64
	PValue       float64
	PairWinRateA float64
	H2HElo500    float64
}

func (s Summary2v2) RoundsPerSec() float64 {
	if s.Elapsed <= 0 {
		return 0
	}
	return float64(s.Rounds) / s.Elapsed.Seconds()
}

func (s Summary2v2) FormatReport() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "\n================================================================================\n")
	fmt.Fprintf(&sb, " [RTX 5080 GPU] %s\n", s.Title)
	fmt.Fprintf(&sb, " Duplicate seeds=%d (%d matches, %d rounds, ryukyoku=%.2f%%) in %.2fs (%.0f rounds/s)\n",
		s.SeedCount, s.Matches, s.Rounds, 100.0*float64(s.Ryukyoku)/float64(max(1, s.Rounds)),
		s.Elapsed.Seconds(), s.RoundsPerSec())
	fmt.Fprintf(&sb, "--------------------------------------------------------------------------------\n")
	printTeam := func(t TeamStats) {
		fmt.Fprintf(&sb, " %-26s AvgSc=%+7.2f  Rank=%.3f  1st=%4.1f%%  Win=%5.2f%%  Fan=%.2f  BT=%4.1f%%  7p=%4.1f%%  Piao=%d(2P:%d)  Gang=%.3f  Peng=%.3f  Chi=%.3f  WDraw=%.2f  MaxF=%d\n",
			t.Name, t.AvgScore(), t.AvgRank(),
			100.0*float64(t.Firsts)/float64(max(1, t.SeatMatch)),
			t.WinRatePerSeatRound(), t.AvgFan(), t.BTRate(), t.QiduiRate(),
			t.Piao1, t.Piao2, t.GangPerSeatRound(), t.PengPerSeatRound(), t.ChiPerSeatRound(),
			t.AvgWinDraw(), t.MaxFan)
	}
	printTeam(s.A)
	printTeam(s.B)
	fmt.Fprintf(&sb, "--------------------------------------------------------------------------------\n")
	fmt.Fprintf(&sb, " Paired Diff (%s - %s) = %+.3f ± %.3f pts/match  |  t = %+.2f  p = %.4g  |  H2H PairW = %.2f%%  ELO500 = %+.1f\n",
		s.A.Name, s.B.Name, s.PairedDiff, s.PairedSE, s.TStat, s.PValue, 100.0*s.PairWinRateA, s.H2HElo500)
	sb.WriteString(s.FormatRoomReport())
	fmt.Fprintf(&sb, " Stratified Δ(A - B) per seat-round:\n")
	for j, lbl := range []string{"TotJ=0", "TotJ=1", "TotJ=2+"} {
		aAvg := float64(s.A.JScore[j]) / float64(max(1, s.A.JCount[j]))
		bAvg := float64(s.B.JScore[j]) / float64(max(1, s.B.JCount[j]))
		aW := 100.0 * float64(s.A.JWin[j]) / float64(max(1, s.A.JCount[j]))
		bW := 100.0 * float64(s.B.JWin[j]) / float64(max(1, s.B.JCount[j]))
		fmt.Fprintf(&sb, "   %-7s: A=%+6.3f(W=%5.2f%%)  B=%+6.3f(W=%5.2f%%)  Δ=%+6.3f pts/rd (n=%d)\n",
			lbl, aAvg, aW, bAvg, bW, aAvg-bAvg, s.A.JCount[j])
	}
	aDlr := float64(s.A.DlrScore) / float64(max(1, s.A.DlrCnt))
	bDlr := float64(s.B.DlrScore) / float64(max(1, s.B.DlrCnt))
	aNon := float64(s.A.NonScore) / float64(max(1, s.A.NonCnt))
	bNon := float64(s.B.NonScore) / float64(max(1, s.B.NonCnt))
	fmt.Fprintf(&sb, "   Dealer : A=%+6.3f(W=%5.2f%%)  B=%+6.3f(W=%5.2f%%)  Δ=%+6.3f pts/rd\n",
		aDlr, 100.0*float64(s.A.DlrWin)/float64(max(1, s.A.DlrCnt)),
		bDlr, 100.0*float64(s.B.DlrWin)/float64(max(1, s.B.DlrCnt)), aDlr-bDlr)
	fmt.Fprintf(&sb, "   NonDlr : A=%+6.3f(W=%5.2f%%)  B=%+6.3f(W=%5.2f%%)  Δ=%+6.3f pts/rd\n",
		aNon, 100.0*float64(s.A.NonWin)/float64(max(1, s.A.NonCnt)),
		bNon, 100.0*float64(s.B.NonWin)/float64(max(1, s.B.NonCnt)), aNon-bNon)
	fmt.Fprintf(&sb, "================================================================================\n")
	return sb.String()
}

// Run2v2Duplicate runs seedCount duplicate pairs (2*seedCount matches, 2*seedCount*cfg.Rounds rounds) on RTX 5080.
// Uses the exact same seed sequence as cmd/mathbench CPU: baseSeed + uint64(sIdx)*1000003 + 97.
func (e *Engine) Run2v2Duplicate(title, nameA, nameB string, pA, pB GpuSolverParams, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, batchSeeds int) (Summary2v2, error) {
	start := time.Now()
	gcfg := GpuRuleConfig{
		BaseScore:   int32(max(1, cfg.BaseScore)),
		Rounds:      int32(max(1, cfg.Rounds)),
		YouCaiBiKao: b2i(cfg.YouCaiBiKao),
	}
	params4 := [4]GpuSolverParams{pA, pB, pA, pB}
	outs, err := e.RunMatchesBatch(baseSeed+97, 1000003, seedCount, 0, gcfg, params4, batchSeeds)
	if err != nil {
		return Summary2v2{}, err
	}

	var sum Summary2v2
	sum.Title = title
	sum.SeedCount = seedCount
	sum.Matches = seedCount * 2
	sum.Rounds = sum.Matches * int(gcfg.Rounds)
	sum.A.Name = nameA
	sum.B.Name = nameB
	sum.A.Rounds = sum.Rounds
	sum.B.Rounds = sum.Rounds

	var sumDiff, sumDiffSq float64
	var h2hWinA float64
	h2hPairs := 0
	rooms := New2v2Rooms(seedCount)

	for sIdx := range seedCount {
		m0 := &outs[2*sIdx]
		m1 := &outs[2*sIdx+1]
		sum.Ryukyoku += int(m0.Ryukyoku + m1.Ryukyoku)

		var blockDiff float64
		for mirror, m := range []*GpuMatchOut{m0, m1} {
			rooms.addGPUMatch(sIdx, mirror, m)
			var isA [4]bool
			if mirror == 0 {
				isA = [4]bool{true, false, true, false}
			} else {
				isA = [4]bool{false, true, false, true}
			}
			var sumA, sumB float64
			for pos := range 4 {
				if isA[pos] {
					sum.A.addSeat(m, pos)
					sumA += float64(m.Scores[pos])
				} else {
					sum.B.addSeat(m, pos)
					sumB += float64(m.Scores[pos])
				}
			}
			for i := range 4 {
				if !isA[i] {
					continue
				}
				for j := range 4 {
					if isA[j] {
						continue
					}
					h2hPairs++
					if m.Scores[i] > m.Scores[j] {
						h2hWinA += 1.0
					} else if m.Scores[i] == m.Scores[j] {
						h2hWinA += 0.5
					}
				}
			}
			blockDiff += (sumA - sumB) / 4.0
		}
		sumDiff += blockDiff
		sumDiffSq += blockDiff * blockDiff
	}

	sum.RoomStats = rooms.Stats()
	sum.Elapsed = time.Since(start)
	n := float64(seedCount)
	mean := sumDiff / n
	variance := 0.0
	if seedCount > 1 {
		variance = (sumDiffSq - n*mean*mean) / (n - 1.0)
		if variance < 0 {
			variance = 0
		}
	}
	se := math.Sqrt(variance / n)
	tStat := 0.0
	pVal := 1.0
	if se > 1e-9 {
		tStat = mean / se
		pVal = math.Erfc(math.Abs(tStat) / math.Sqrt2)
	}
	sum.PairedDiff = mean
	sum.PairedSE = se
	sum.TStat = tStat
	sum.PValue = pVal
	if h2hPairs > 0 {
		sum.PairWinRateA = h2hWinA / float64(h2hPairs)
		p := math.Min(0.9999, math.Max(0.0001, sum.PairWinRateA))
		sum.H2HElo500 = 500.0 * math.Log10(p/(1.0-p))
	}
	return sum, nil
}

// Summary1v3 holds complete statistical results for a 1v3 4-seat rotated mixed-table GPU benchmark.
type Summary1v3 struct {
	RoomStats
	Title     string
	SeedCount int
	Matches   int
	Rounds    int
	Ryukyoku  int
	Elapsed   time.Duration
	Players   [4]TeamStats // Players[0] = Candidate; Players[1..3] = 3 diverse opponents
	CandDiff  float64      // mean(CandidateScore - avgOppScore) per match
	CandSE    float64
	TStat     float64
	PValue    float64
	CandPairW float64 // Candidate pairwise win rate vs the 3 opponents (in [0, 1])
	Elo500    float64
}

func (s Summary1v3) RoundsPerSec() float64 {
	if s.Elapsed <= 0 {
		return 0
	}
	return float64(s.Rounds) / s.Elapsed.Seconds()
}

func (s Summary1v3) FormatReport() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "\n================================================================================\n")
	fmt.Fprintf(&sb, " [RTX 5080 GPU 1v3 Mixed Table] %s\n", s.Title)
	fmt.Fprintf(&sb, " Rotated seeds=%d (%d matches, %d rounds, ryukyoku=%.2f%%) in %.2fs (%.0f rounds/s)\n",
		s.SeedCount, s.Matches, s.Rounds, 100.0*float64(s.Ryukyoku)/float64(max(1, s.Rounds)),
		s.Elapsed.Seconds(), s.RoundsPerSec())
	fmt.Fprintf(&sb, "--------------------------------------------------------------------------------\n")
	for i := range 4 {
		t := s.Players[i]
		tag := "OPP"
		if i == 0 {
			tag = "CAND"
		}
		fmt.Fprintf(&sb, " [%4s] %-22s AvgSc=%+7.2f  Rank=%.3f  1st=%4.1f%%  Win=%5.2f%%  Fan=%.2f  BT=%4.1f%%  7p=%4.1f%%  Peng=%.3f  Chi=%.3f  WDraw=%.2f\n",
			tag, t.Name, t.AvgScore(), t.AvgRank(),
			100.0*float64(t.Firsts)/float64(max(1, t.SeatMatch)),
			t.WinRatePerSeatRound(), t.AvgFan(), t.BTRate(), t.QiduiRate(),
			t.PengPerSeatRound(), t.ChiPerSeatRound(), t.AvgWinDraw())
	}
	fmt.Fprintf(&sb, "--------------------------------------------------------------------------------\n")
	fmt.Fprintf(&sb, " Candidate (%s) vs Field Mean = %+.3f ± %.3f pts/match  |  t = %+.2f  p = %.4g  |  PairW = %.2f%%  ELO500 = %+.1f\n",
		s.Players[0].Name, s.CandDiff, s.CandSE, s.TStat, s.PValue, 100.0*s.CandPairW, s.Elo500)
	sb.WriteString(s.FormatRoomReport())
	fmt.Fprintf(&sb, "================================================================================\n")
	return sb.String()
}

// Run1v3Rotational runs seedCount 4-seat rotated blocks (4*seedCount matches, 4*seedCount*cfg.Rounds rounds).
// params[0] is the candidate; params[1..3] are 3 potentially distinct opponents.
func (e *Engine) Run1v3Rotational(title string, names [4]string, params [4]GpuSolverParams, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, batchSeeds int) (Summary1v3, error) {
	start := time.Now()
	gcfg := GpuRuleConfig{
		BaseScore:   int32(max(1, cfg.BaseScore)),
		Rounds:      int32(max(1, cfg.Rounds)),
		YouCaiBiKao: b2i(cfg.YouCaiBiKao),
	}
	outs, err := e.RunMatchesBatch(baseSeed+97, 1000003, seedCount, 1, gcfg, params, batchSeeds)
	if err != nil {
		return Summary1v3{}, err
	}

	var sum Summary1v3
	sum.Title = title
	sum.SeedCount = seedCount
	sum.Matches = seedCount * 4
	sum.Rounds = sum.Matches * int(gcfg.Rounds)
	for i := range 4 {
		sum.Players[i].Name = names[i]
		sum.Players[i].Rounds = sum.Rounds
	}

	var sumDiff, sumDiffSq float64
	var candPairW float64
	candPairs := 0
	rooms := new1v3Rooms(seedCount)

	for sIdx := range seedCount {
		var blockDiff float64
		for lane := range 4 {
			m := &outs[4*sIdx+lane]
			rooms.addGPUMatch(sIdx, lane, m)
			sum.Ryukyoku += int(m.Ryukyoku)
			// In mode=1: params[offset] sits at seat (lane + offset) % 4
			candSeat := lane
			candScore := float64(m.Scores[candSeat])
			var oppSum float64
			for offset := range 4 {
				seat := (lane + offset) & 3
				sum.Players[offset].addSeat(m, seat)
				if offset > 0 {
					oppSum += float64(m.Scores[seat])
				}
			}
			// Since zero-sum table: oppSum == -candScore, cand - avgOpp = (4/3)*candScore
			blockDiff += (candScore - oppSum/3.0) / 4.0
			candPairW += float64(m.PairW[candSeat])
			candPairs += 3
		}
		sumDiff += blockDiff
		sumDiffSq += blockDiff * blockDiff
	}

	sum.RoomStats = rooms.Stats()
	sum.Elapsed = time.Since(start)
	n := float64(seedCount)
	mean := sumDiff / n
	variance := 0.0
	if seedCount > 1 {
		variance = (sumDiffSq - n*mean*mean) / (n - 1.0)
		if variance < 0 {
			variance = 0
		}
	}
	se := math.Sqrt(variance / n)
	tStat := 0.0
	pVal := 1.0
	if se > 1e-9 {
		tStat = mean / se
		pVal = math.Erfc(math.Abs(tStat) / math.Sqrt2)
	}
	sum.CandDiff = mean
	sum.CandSE = se
	sum.TStat = tStat
	sum.PValue = pVal
	if candPairs > 0 {
		sum.CandPairW = candPairW / float64(candPairs)
		p := math.Min(0.9999, math.Max(0.0001, sum.CandPairW))
		sum.Elo500 = 500.0 * math.Log10(p/(1.0-p))
	}
	return sum, nil
}

func (r *RoomAccumulator) addGPUMatch(seed, lane int, m *GpuMatchOut) {
	var scores [4]int
	for i, score := range m.Scores {
		scores[i] = int(score)
	}
	r.AddTable(seed, lane, scores)
}
