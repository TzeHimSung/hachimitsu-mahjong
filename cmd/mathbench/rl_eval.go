package main

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlinfer"
)

// publicViewPlayer masks opponent concealed-gang (MeldAnGang) tile identities
// to Len=0 before delegating to inner, matching internal/rlenv.MatchEnv.PublicView
// and live aihangma.com server visibility without modifying internal/mathai.
type publicViewPlayer struct {
	inner mathai.Player
}

func wrapPublicView(p mathai.Player) mathai.Player {
	if p == nil {
		return nil
	}
	if _, ok := p.(*publicViewPlayer); ok {
		return p
	}
	return &publicViewPlayer{inner: p}
}

func (p *publicViewPlayer) Name() string { return p.inner.Name() }

func (p *publicViewPlayer) Decide(v *mathai.GameView) mathai.Action {
	cp := maskOpponentAnGangs(v)
	return p.inner.Decide(&cp)
}

func maskOpponentAnGangs(v *mathai.GameView) mathai.GameView {
	cp := *v
	s := cp.Seat
	for seat := range 4 {
		if seat == s {
			continue
		}
		hasExposedAn := false
		for _, m := range cp.Melds[seat] {
			if m.Kind == mathai.MeldAnGang && m.Len > 0 {
				hasExposedAn = true
				break
			}
		}
		if !hasExposedAn {
			continue
		}
		masked := make([]mathai.Meld, len(cp.Melds[seat]))
		copy(masked, cp.Melds[seat])
		for i := range masked {
			if masked[i].Kind == mathai.MeldAnGang {
				masked[i].Tiles = [4]mathai.Tile{}
				masked[i].Len = 0
			}
		}
		cp.Melds[seat] = masked
	}
	return cp
}

var oppPerms6 = [6][3]int{
	{1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2}, {3, 2, 1},
}

// tableSeatSchedule returns the mapping seatOf[playerID] -> absolute seat (0..3)
// for a given (baseSeed, seedIdx, lane). It depends strictly on (baseSeed, seedIdx, lane)
// so compared candidate policies share identical seatings and wall seeds. Across
// lanes 0..3 every player visits all four absolute seats once (exact 4-seat duplicate).
func tableSeatSchedule(baseSeed uint64, sIdx, lane int, shuffleSeats bool) (seatOf [4]int) {
	oppOrd := [3]int{1, 2, 3}
	candShift := 0
	if shuffleSeats {
		x := baseSeed ^ (uint64(sIdx) * 0x9e3779b97f4a7c15) ^ 0xbf58476d1ce4e5b9
		x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
		x = (x ^ (x >> 27)) * 0x94d049bb133111eb
		x = x ^ (x >> 31)
		oppOrd = oppPerms6[x%6]
		candShift = int((x >> 8) & 3)
	}
	candSeat := (lane + candShift) & 3
	seatOf[0] = candSeat
	for k := range 3 {
		seatOf[oppOrd[k]] = (candSeat + k + 1) & 3
	}
	return seatOf
}

func loadONNXPlayer(path string, provider string) (mathai.Player, func(), error) {
	eng, err := rlinfer.NewEngine(path, rlinfer.Options{
		IntraOpThreads: 1,
		InterOpThreads: 1,
		Provider:       strings.TrimSpace(provider),
	})
	if err != nil {
		return nil, nil, err
	}
	name := "RL_" + strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	return rlinfer.NewRLPlayer(name, eng), eng.Close, nil
}

type match1v3CPUSummary struct {
	gpubench.RoomStats
	title        string
	shuffleSeats bool
	seedCount    int
	matches   int
	rounds    int
	ryukyoku  int
	elapsed   time.Duration
	players   [4]teamMetrics
	candDiff  float64
	candSE    float64
	tStat     float64
	pValue    float64
	candPairW float64
	elo500    float64
}

// run1v3RotationalCPU runs seedCount 4-seat rotated blocks (4*seedCount matches)
// with players[0] as candidate and players[1..3] as 3 diverse opponents. All
// controllers are wrapped with maskOpponentAnGangs so CPU evaluation matches live
// visibility. When shuffleSeats is true, each table deterministically shuffles
// relative opponent order and candidate starting seat across the 10-table room
// while accumulating room totals strictly by player identity.
func run1v3RotationalCPU(title string, players [4]mathai.Player, cfg mathai.RuleConfig, seedCount int, baseSeed uint64, workers int, shuffleSeats bool) match1v3CPUSummary {
	start := time.Now()
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	var maskedPlayers [4]mathai.Player
	for i := range 4 {
		maskedPlayers[i] = wrapPublicView(players[i])
	}
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	type seedOut struct {
		seedIndex int
		scores    [4][4]int
		teams     [4]teamMetrics
		ryukyoku  int
		rounds    int
		candPairW float64
		candPairs int
		blockDiff float64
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
				for lane := range 4 {
					seatOf := tableSeatSchedule(baseSeed, sIdx, lane, shuffleSeats)
					var seated [4]mathai.Player
					for pid := range 4 {
						seated[seatOf[pid]] = maskedPlayers[pid]
					}
					ms := sim.PlayMatch(seated, seed)
					// Map scores back to canonical identity slots expected by RoomAccumulator:
					// candidate (pid=0) at lane, opponent pid at (lane+pid)&3 across all 10 tables.
					for pid := range 4 {
						out.scores[lane][(lane+pid)&3] = ms.Scores[seatOf[pid]]
					}

					candSeat := seatOf[0]
					candScore := float64(ms.Scores[candSeat])
					var oppSum float64
					for pid := range 4 {
						seat := seatOf[pid]
						tm := &out.teams[pid]
						tm.matches++
						tm.sumScore += float64(ms.Scores[seat])
						tm.sumRank += ms.Ranks[seat]
						tm.sumPairW += ms.PairEloW[seat]
						if ms.Ranks[seat] == 1.0 {
							tm.firsts++
						}
						if pid > 0 {
							oppSum += float64(ms.Scores[seat])
						}
					}
					out.blockDiff += (candScore - oppSum/3.0) / 4.0
					out.candPairW += ms.PairEloW[candSeat]
					out.candPairs += 3

					for _, rd := range ms.Rounds {
						out.rounds++
						if rd.Winner < 0 {
							out.ryukyoku++
						}
						for pid := range 4 {
							seat := seatOf[pid]
							tm := &out.teams[pid]
							tm.rounds++
							if rd.Winner == seat {
								tm.wins++
								tm.sumFan += rd.Fan
								if rd.IsBaotou {
									tm.baotou++
								}
								if rd.IsQidui {
									tm.qidui++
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
		for sIdx := range seedCount {
			jobs <- sIdx
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()

	var sum match1v3CPUSummary
	sum.title = title
	sum.shuffleSeats = shuffleSeats
	sum.seedCount = seedCount
	sum.matches = seedCount * 4
	for i := range 4 {
		sum.players[i].name = players[i].Name()
	}

	rooms := gpubench.New1v3Rooms(seedCount)
	var sumDiff, sumDiffSq, candPairW float64
	candPairs := 0

	for r := range results {
		sum.rounds += r.rounds
		sum.ryukyoku += r.ryukyoku
		for lane := range 4 {
			rooms.AddTable(r.seedIndex, lane, r.scores[lane])
		}
		for i := range 4 {
			sum.players[i].matches += r.teams[i].matches
			sum.players[i].rounds += r.teams[i].rounds
			sum.players[i].sumScore += r.teams[i].sumScore
			sum.players[i].sumRank += r.teams[i].sumRank
			sum.players[i].sumPairW += r.teams[i].sumPairW
			sum.players[i].firsts += r.teams[i].firsts
			sum.players[i].wins += r.teams[i].wins
			sum.players[i].sumFan += r.teams[i].sumFan
			sum.players[i].baotou += r.teams[i].baotou
			sum.players[i].qidui += r.teams[i].qidui
		}
		sumDiff += r.blockDiff
		sumDiffSq += r.blockDiff * r.blockDiff
		candPairW += r.candPairW
		candPairs += r.candPairs
	}

	sum.RoomStats = rooms.Stats()
	sum.elapsed = time.Since(start)
	n := float64(seedCount)
	mean := sumDiff / n
	variance := 0.0
	if seedCount > 1 {
		variance = math.Max(0, (sumDiffSq-n*mean*mean)/(n-1.0))
	}
	se := math.Sqrt(variance / n)
	tStat, pVal := 0.0, 1.0
	if se > 1e-9 {
		tStat = mean / se
		pVal = math.Erfc(math.Abs(tStat) / math.Sqrt2)
	}
	sum.candDiff = mean
	sum.candSE = se
	sum.tStat = tStat
	sum.pValue = pVal
	if candPairs > 0 {
		sum.candPairW = candPairW / float64(candPairs)
		p := math.Min(0.9999, math.Max(0.0001, sum.candPairW))
		sum.elo500 = 500.0 * math.Log10(p/(1.0-p))
	}
	return sum
}

func print1v3CPUSummary(s match1v3CPUSummary) {
	fmt.Printf("\n================================================================================\n")
	fmt.Printf(" [CPU 1v3 Mixed Table] %s\n", s.title)
	fmt.Printf(" Rotated seeds=%d (%d matches, %d rounds, ryukyoku=%.2f%%, masked_angang=true, shuffle_seats=%v) in %.2fs (%.0f rounds/s)\n",
		s.seedCount, s.matches, s.rounds, 100.0*float64(s.ryukyoku)/float64(max(1, s.rounds)), s.shuffleSeats,
		s.elapsed.Seconds(), float64(s.rounds)/math.Max(s.elapsed.Seconds(), 1e-6))
	fmt.Printf("--------------------------------------------------------------------------------\n")
	for i := range 4 {
		t := s.players[i]
		tag := "OPP"
		if i == 0 {
			tag = "CAND"
		}
		avgSc := t.sumScore / float64(max(1, t.matches))
		avgRk := t.sumRank / float64(max(1, t.matches))
		firstPct := 100.0 * float64(t.firsts) / float64(max(1, t.matches))
		winPct := 100.0 * float64(t.wins) / float64(max(1, t.rounds))
		avgFan := float64(t.sumFan) / float64(max(1, t.wins))
		btPct := 100.0 * float64(t.baotou) / float64(max(1, t.wins))
		qPct := 100.0 * float64(t.qidui) / float64(max(1, t.wins))
		fmt.Printf(" [%4s] %-22s AvgSc=%+7.2f  Rank=%.3f  1st=%4.1f%%  Win=%5.2f%%  Fan=%.2f  BT=%4.1f%%  7p=%4.1f%%\n",
			tag, t.name, avgSc, avgRk, firstPct, winPct, avgFan, btPct, qPct)
	}
	fmt.Printf("--------------------------------------------------------------------------------\n")
	fmt.Printf(" Candidate (%s) vs Field Mean = %+.3f ± %.3f pts/match  |  t = %+.2f  p = %.4g  |  PairW = %.2f%%  ELO500 = %+.1f\n",
		s.players[0].name, s.candDiff, s.candSE, s.tStat, s.pValue, 100.0*s.candPairW, s.elo500)
	fmt.Print(s.FormatRoomReport())
	fmt.Printf("================================================================================\n")
}
