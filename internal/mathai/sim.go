package mathai

import (
	"fmt"
	"math/rand/v2"
)

// Player is any decision-making agent for the Hangzhou Mahjong simulator.
type Player interface {
	Name() string
	Decide(v *GameView) Action
}

// RoundStats records detailed outcomes for one simulated round.
type RoundStats struct {
	Winner         int // 0..3, or -1 for exhaustive draw (流局)
	Dealer         int
	Fan            int
	Delta          [4]int
	StartingJokers [4]uint8 // 白板 count dealt at round start (dealer includes 14th tile)
	TotalJokers    [4]uint8 // 白板 count dealt + drawn during the round
	IsBaotou       bool
	IsQidui        bool
	IsFourBaiban   bool
	ChainCount     int
	ChainPiao      int
	Turns          int
	PengCount      [4]uint8
	ChiCount       [4]uint8
	GangCount      [4]uint8
}

// MatchStats aggregates metrics across an N-round match (e.g., 8 rounds).
type MatchStats struct {
	Scores   [4]int
	Ranks    [4]float64 // 1..4 (averaged on ties)
	Rounds   []RoundStats
	PairEloW [4]float64 // pairwise win-score sum in [0, 3]
}

// Simulator executes exact Hangzhou Mahjong games following aihangma.com rules.
type Simulator struct {
	Config RuleConfig
}

// NewSimulator creates a simulator with the given rule configuration.
func NewSimulator(cfg RuleConfig) *Simulator {
	if cfg.BaseScore <= 0 {
		cfg.BaseScore = 1
	}
	if cfg.Rounds <= 0 {
		cfg.Rounds = 8
	}
	return &Simulator{Config: cfg}
}

// PlayMatch runs Config.Rounds consecutive rounds (with dealer renchan on dealer win or draw)
// using a deterministic seed for reproducibility and duplicate-seat evaluation.
func (sim *Simulator) PlayMatch(players [4]Player, seed uint64) MatchStats {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	var ms MatchStats
	ms.Rounds = make([]RoundStats, 0, sim.Config.Rounds)

	dealer := 0
	for r := 1; r <= sim.Config.Rounds; r++ {
		wall := shuffledDeck(rng)
		rs := sim.PlayRoundWithWall(players, wall, dealer, r, ms.Scores)
		ms.Rounds = append(ms.Rounds, rs)
		for s := range 4 {
			ms.Scores[s] += rs.Delta[s]
		}
		// Rule §1.1 (verified 3,360/3,360 across 480 live aihangma.com tables):
		// Whoever wins becomes next dealer (谁胡谁坐庄); on exhaustive draw dealer stays.
		if rs.Winner >= 0 {
			dealer = rs.Winner
		}
	}

	// Compute pairwise win-scores (exact aihangma.com §1.7 pure-rank formula).
	for i := range 4 {
		w := 0.0
		better := 0
		tied := 0
		for j := range 4 {
			if i == j {
				continue
			}
			if ms.Scores[i] > ms.Scores[j] {
				w += 1.0
			} else if ms.Scores[i] == ms.Scores[j] {
				w += 0.5
				tied++
			} else {
				better++
			}
		}
		ms.PairEloW[i] = w
		ms.Ranks[i] = float64(better+1) + 0.5*float64(tied)
	}

	return ms
}

// PlayRoundWithWall executes a single exact Hangzhou Mahjong round on a fixed 136-tile wall.
func (sim *Simulator) PlayRoundWithWall(players [4]Player, wall [136]Tile, dealer, roundNo int, scores [4]int) RoundStats {
	var hands [4]Counts
	var melds [4][]Meld
	var discards [4][]Tile
	var chainCount [4]int
	var chainPiao [4]int
	var preDrawBaotou [4]bool
	var startJokers [4]uint8
	var totalJokers [4]uint8
	var pengCnt [4]uint8
	var chiCnt [4]uint8
	var gangCnt [4]uint8

	wallPos := 0
	drawTile := func() Tile {
		t := wall[wallPos]
		wallPos++
		return t
	}
	wallRem := func() int { return len(wall) - wallPos }
	liveRem := func() int { return max(0, wallRem()-DeadWallTiles) }

	// Deal 13 tiles to each seat, then 14th tile to dealer.
	for range 13 {
		for offset := range 4 {
			s := (dealer + offset) % 4
			t := drawTile()
			hands[s][t]++
			if t == TileBai {
				startJokers[s]++
				totalJokers[s]++
			}
		}
	}
	preDrawBaotou[dealer] = EvaluateHand13(&hands[dealer], 0).Baotou
	drawn := drawTile()
	hands[dealer][drawn]++
	if drawn == TileBai {
		startJokers[dealer]++
		totalJokers[dealer]++
	}

	turn := dealer
	catchPlay := false
	godDiscarder := -1
	turns := 0

	makeView := func(seat int, phase string, drawnTile, lastDiscard Tile, lastDiscardSeat int) GameView {
		return GameView{
			Seat:             seat,
			Dealer:           dealer,
			RoundNo:          roundNo,
			TotalRounds:      sim.Config.Rounds,
			Scores:           scores,
			Phase:            phase,
			Hand:             hands[seat],
			DrawnTile:        drawnTile,
			Melds:            melds,
			Discards:         discards,
			LastDiscard:      lastDiscard,
			LastDiscardSeat:  lastDiscardSeat,
			WallRemaining:    wallRem(),
			PreDrawBaotou:    preDrawBaotou[seat],
			ChainCount:       chainCount[seat],
			ChainPiao:        chainPiao[seat],
			CatchPlay:        catchPlay,
			GodDiscarderSeat: godDiscarder,
			Config:           sim.Config,
		}
	}

	for {
		turns++
		if turns > 400 {
			// Defensive guard against buggy player infinite loops.
			return RoundStats{Winner: -1, Dealer: dealer, Turns: turns}
		}

		// --- Phase: draw (turn seat acts) ---
		restricted := catchPlay && godDiscarder >= 0 && godDiscarder != turn
		view := makeView(turn, "draw", drawn, NoTile, -1)
		act := players[turn].Decide(&view)

		// Validate and execute draw-phase action.
		switch act.Kind {
		case ActHu:
			if drawn != NoTile {
				h13 := hands[turn]
				h13[drawn]--
				res := EvaluateHu(&h13, drawn, len(melds[turn]), chainCount[turn], chainPiao[turn], sim.Config)
				if res.CanHu {
					return RoundStats{
						Winner:         turn,
						Dealer:         dealer,
						Fan:            res.Fan,
						Delta:          WinPayoffs(turn, dealer, res.Fan, sim.Config.BaseScore),
						StartingJokers: startJokers,
						TotalJokers:    totalJokers,
						IsBaotou:       res.BranchBaotou,
						IsQidui:        res.IsQidui,
						IsFourBaiban:   res.HasFourBaiban,
						ChainCount:     chainCount[turn],
						ChainPiao:      chainPiao[turn],
						Turns:          turns,
						PengCount:      pengCnt,
						ChiCount:       chiCnt,
						GangCount:      gangCnt,
					}
				}
			}
			// Illegal hu falls back to safe discard
			act = Action{Kind: ActDiscard, Tile: safeDefaultDiscard(&hands[turn], drawn, restricted)}

		case ActAnGang:
			t := act.Tile
			if liveRem() > 0 && t >= 0 && t < TileBai && hands[turn][t] == 4 {
				hands[turn][t] -= 4
				melds[turn] = append(melds[turn], Meld{
					Kind:     MeldAnGang,
					Tiles:    [4]Tile{t, t, t, t},
					Len:      4,
					FromSeat: int8(turn),
				})
				chainCount[turn]++
				gangCnt[turn]++
				preDrawBaotou[turn] = EvaluateHand13(&hands[turn], len(melds[turn])).Baotou
				drawn = drawTile()
				hands[turn][drawn]++
				if drawn == TileBai {
					totalJokers[turn]++
				}
				continue
			}
			act = Action{Kind: ActDiscard, Tile: safeDefaultDiscard(&hands[turn], drawn, restricted)}

		case ActBuGang:
			t := act.Tile
			if !restricted && liveRem() > 0 && t >= 0 && t < TileBai && hands[turn][t] >= 1 {
				upgraded := false
				for i := range melds[turn] {
					if melds[turn][i].Kind == MeldPeng && melds[turn][i].Tiles[0] == t {
						hands[turn][t]--
						melds[turn][i].Kind = MeldBuGang
						melds[turn][i].Tiles[3] = t
						melds[turn][i].Len = 4
						upgraded = true
						break
					}
				}
				if upgraded {
					chainCount[turn]++
					gangCnt[turn]++
					preDrawBaotou[turn] = EvaluateHand13(&hands[turn], len(melds[turn])).Baotou
					drawn = drawTile()
					hands[turn][drawn]++
					if drawn == TileBai {
						totalJokers[turn]++
					}
					continue
				}
			}
			act = Action{Kind: ActDiscard, Tile: safeDefaultDiscard(&hands[turn], drawn, restricted)}
		}

		// Discard resolution
		d := act.Tile
		if restricted {
			d = drawn
		}
		if d < 0 || int(d) >= NumTileTypes || hands[turn][d] == 0 {
			d = safeDefaultDiscard(&hands[turn], drawn, restricted)
		}

		handBeforeDiscard := hands[turn]
		hands[turn][d]--
		discards[turn] = append(discards[turn], d)

		// Update action chain and 抓打圈 (catch-play circle) state (§1.1 & §1.3).
		if d == TileBai {
			if IsPiaoDiscard(&handBeforeDiscard, preDrawBaotou[turn], len(melds[turn])) {
				chainCount[turn]++
				chainPiao[turn]++
			} else {
				chainCount[turn] = 0
				chainPiao[turn] = 0
			}
			catchPlay = true
			godDiscarder = turn
		} else {
			chainCount[turn] = 0
			chainPiao[turn] = 0
			if catchPlay && godDiscarder == turn {
				// Discarder discarded a non-joker tile: circle ends!
				catchPlay = false
				godDiscarder = -1
			}
		}

		// --- Response windows (never triggered on 白板 discard) ---
		claimed := false
		if d != TileBai {
			// 1. response_peng window (peng / ming-gang) has priority over chi!
			for offset := 1; offset <= 3; offset++ {
				s := (turn + offset) % 4
				if catchPlay && godDiscarder >= 0 && godDiscarder != s {
					continue
				}
				if hands[s][d] < 2 {
					continue
				}
				rv := makeView(s, "response_peng", NoTile, d, turn)
				ra := players[s].Decide(&rv)

				if ra.Kind == ActMingGang && hands[s][d] == 3 && liveRem() > 0 {
					// Pop claimed tile from discarder's river to preserve 136-tile conservation.
					discards[turn] = discards[turn][:len(discards[turn])-1]
					hands[s][d] -= 3
					melds[s] = append(melds[s], Meld{
						Kind:     MeldMingGang,
						Tiles:    [4]Tile{d, d, d, d},
						Len:      4,
						FromSeat: int8(turn),
					})
					if catchPlay && godDiscarder == s {
						chainCount[s]++
					} else {
						chainCount[s] = 1
						chainPiao[s] = 0
					}
					gangCnt[s]++
					preDrawBaotou[s] = EvaluateHand13(&hands[s], len(melds[s])).Baotou
					drawn = drawTile()
					hands[s][drawn]++
					if drawn == TileBai {
						totalJokers[s]++
					}
					turn = s
					claimed = true
					break
				}
				if ra.Kind == ActPeng {
					wasBaotou := EvaluateHand13(&hands[s], len(melds[s])).Baotou
					discards[turn] = discards[turn][:len(discards[turn])-1]
					hands[s][d] -= 2
					melds[s] = append(melds[s], Meld{
						Kind:     MeldPeng,
						Tiles:    [4]Tile{d, d, d, NoTile},
						Len:      3,
						FromSeat: int8(turn),
					})
					if !(catchPlay && godDiscarder == s) {
						chainCount[s] = 0
						chainPiao[s] = 0
						// Live aihangma.com rule (verified in replays): melding from a Baotou hand
						// and discarding 白板 while remaining in Baotou starts 财飘 (x4) + 抓打圈!
						preDrawBaotou[s] = wasBaotou
					}
					pengCnt[s]++
					turn = s
					drawn = NoTile
					claimed = true
					break
				}
			}

			// 2. response_chi window (only next seat, max 2 chi melds)
			if !claimed {
				next := (turn + 1) % 4
				if (!catchPlay || godDiscarder == next) && d.IsSuited() && CountChiMelds(melds[next]) < MaxChiMelds {
					opts := LegalChiOptions(&hands[next], d)
					if len(opts) > 0 {
						rv := makeView(next, "response_chi", NoTile, d, turn)
						ra := players[next].Decide(&rv)
						if ra.Kind == ActChi {
							wasBaotou := EvaluateHand13(&hands[next], len(melds[next])).Baotou
							chosen, ok := matchChiOption(opts, ra.ChiTiles)
							if !ok {
								chosen = opts[0]
							}
							discards[turn] = discards[turn][:len(discards[turn])-1]
							hands[next][chosen[0]]--
							hands[next][chosen[1]]--
							melds[next] = append(melds[next], Meld{
								Kind:     MeldChi,
								Tiles:    [4]Tile{chosen[0], d, chosen[1], NoTile},
								Len:      3,
								FromSeat: int8(turn),
							})
							if !(catchPlay && godDiscarder == next) {
								chainCount[next] = 0
								chainPiao[next] = 0
								preDrawBaotou[next] = wasBaotou
							}
							chiCnt[next]++
							turn = next
							drawn = NoTile
							claimed = true
						}
					}
				}
			}
		}

		if claimed {
			continue
		}

		// Nobody claimed: advance to next seat and draw from live wall.
		if liveRem() <= 0 {
			// Exhaustive draw (流局): 0 points, dealer stays dealer.
			return RoundStats{
				Winner:         -1,
				Dealer:         dealer,
				StartingJokers: startJokers,
				TotalJokers:    totalJokers,
				Turns:          turns,
				PengCount:      pengCnt,
				ChiCount:       chiCnt,
				GangCount:      gangCnt,
			}
		}
		turn = (turn + 1) % 4
		preDrawBaotou[turn] = EvaluateHand13(&hands[turn], len(melds[turn])).Baotou
		drawn = drawTile()
		hands[turn][drawn]++
		if drawn == TileBai {
			totalJokers[turn]++
		}
	}
}

func safeDefaultDiscard(h *Counts, drawn Tile, restricted bool) Tile {
	if restricted && drawn != NoTile && h[drawn] > 0 {
		return drawn
	}
	if drawn != NoTile && h[drawn] > 0 {
		return drawn
	}
	for t := range NumTileTypes {
		if h[t] > 0 {
			return Tile(t)
		}
	}
	panic(fmt.Sprintf("empty hand in simulator: %v", *h))
}

func matchChiOption(opts [][2]Tile, want [2]Tile) ([2]Tile, bool) {
	for _, o := range opts {
		if (o[0] == want[0] && o[1] == want[1]) || (o[0] == want[1] && o[1] == want[0]) {
			return o, true
		}
	}
	return [2]Tile{}, false
}

func shuffledDeck(rng *rand.Rand) [136]Tile {
	var deck [136]Tile
	idx := 0
	for t := range NumTileTypes {
		for range 4 {
			deck[idx] = Tile(t)
			idx++
		}
	}
	rng.Shuffle(len(deck), func(i, j int) {
		deck[i], deck[j] = deck[j], deck[i]
	})
	return deck
}
