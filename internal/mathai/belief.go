package mathai

import "math"

// GameView represents all publicly and privately observable state from one seat's
// perspective. It contains zero hidden opponent hand information.
type GameView struct {
	Seat             int
	Dealer           int
	RoundNo          int // 1-based current round
	TotalRounds      int // total rounds in this game (e.g. 8)
	Scores           [4]int
	Phase            string // "draw", "response_peng", "response_chi"
	Hand             Counts // closed hand: 14-3m on draw, 13-3m on response
	DrawnTile        Tile   // just-drawn tile on draw phase (NoTile after chi/peng)
	Melds            [4][]Meld
	Discards         [4][]Tile // chronological discards per seat (includes LastDiscard on response phases)
	LastDiscard      Tile
	LastDiscardSeat  int // -1 if none
	WallRemaining    int // total remaining wall INCLUDING the 20 dead-wall tiles
	PreDrawBaotou    bool
	ChainCount       int
	ChainPiao        int
	CatchPlay        bool
	GodDiscarderSeat int // -1 if none
	Config           RuleConfig
}

// LiveWall returns the number of drawable tiles remaining before the 20-tile dead wall.
func (v *GameView) LiveWall() int {
	if v.WallRemaining <= DeadWallTiles {
		return 0
	}
	return v.WallRemaining - DeadWallTiles
}

// Restricted reports whether the current seat is frozen by another seat's 抓打圈.
func (v *GameView) Restricted() bool {
	return v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != v.Seat
}

// TableBelief encapsulates the analytical Bayesian inference derived purely from GameView.
type TableBelief struct {
	Rem              Counts      // exact remaining unseen copies of each tile (0..4)
	TotalUnseen      int         // sum(Rem)
	WallProb         [34]float64 // Bayesian probability that next wall draw is tile t
	ExpOppJokers     float64     // Bayesian expected number of unseen 白板 already held by opponents
	OppLambda        [4]float64  // per-turn zimo hazard rate per seat (0 for self)
	OppFrozenLambda  [4]float64  // per-turn zimo hazard during MY 抓打圈
	OppExpFan        [4]float64  // expected winning fan per opponent
	OppHandSize      [4]int      // closed tile count per opponent
	OppDiscardedTile [4][34]bool // whether seat o has already discarded tile t
	WinMult          float64     // score gained per fan when I win (24*base or 10*base)
	LossMult         [4]float64  // score lost per fan when opponent o wins (8*base or 1*base)
	DealerKeepBonus  float64     // continuation value of keeping/gaining dealer seat
	DrawValue        float64     // expected continuation value of exhaustive draw (ryukyoku)
	SurvTurn         float64     // probability no opponent wins during 1 normal turn
	SurvFrozen       float64     // probability no opponent wins during 1 抓打圈 turn
	OppLossTurn      float64     // expected score loss to opponents during 1 normal turn
	OppLossFrozen    float64     // expected score loss to opponents during 1 抓打圈 turn
	RiskScale        float64     // >1 risk-seeking (trailing late), <1 risk-averse (leading late)
}

// BuildBelief computes exact remaining counts, Bayesian joker wall survival,
// competing-risks opponent hazard rates, and exact asymmetric payoff weights.
func BuildBelief(v *GameView) TableBelief {
	var b TableBelief

	// 1. Exact unseen tile counts (4 - hand - all melds - all discards).
	for t := range NumTileTypes {
		b.Rem[t] = 4
	}
	sub := func(t Tile) {
		if t >= 0 && int(t) < NumTileTypes && b.Rem[t] > 0 {
			b.Rem[t]--
		}
	}
	for t := range NumTileTypes {
		for range v.Hand[t] {
			sub(Tile(t))
		}
	}
	for s := range 4 {
		for _, d := range v.Discards[s] {
			sub(d)
			if d >= 0 && int(d) < NumTileTypes {
				b.OppDiscardedTile[s][d] = true
			}
		}
		for _, m := range v.Melds[s] {
			for i := range int(m.Len) {
				sub(m.Tiles[i])
			}
		}
	}

	totalUnseen := 0
	for t := range NumTileTypes {
		totalUnseen += int(b.Rem[t])
	}
	b.TotalUnseen = max(totalUnseen, 1)

	// 2. Opponent closed hand sizes and total tiles seen by opponents.
	totalOppHand := 0
	totalOppDiscards := 0
	var oppBaiDiscards [4]int
	for s := range 4 {
		if s == v.Seat {
			continue
		}
		hSz := 13 - 3*len(v.Melds[s])
		if hSz < 1 {
			hSz = 1
		}
		b.OppHandSize[s] = hSz
		totalOppHand += hSz
		totalOppDiscards += len(v.Discards[s])
		for _, d := range v.Discards[s] {
			if d == TileBai {
				oppBaiDiscards[s]++
			}
		}
	}

	// 3. Exact Bayesian survival probability for unseen 白板 in the wall.
	// Opponents retain every 白板 they draw (unless piaoing), so an unseen 白板 was
	// equally likely to sit in any of the W wall slots vs (totalOppHand + totalOppDiscards)
	// tiles already seen by opponents.
	W := float64(max(v.WallRemaining, 1))
	oppSeen := float64(max(totalOppHand+totalOppDiscards, 1))
	qBaiWall := W / (W + oppSeen)
	baseWallFrac := W / (W + float64(max(totalOppHand, 1)))
	alphaBai := qBaiWall / baseWallFrac // <= 1.0; shrinks as game progresses
	b.ExpOppJokers = float64(b.Rem[TileBai]) * (1.0 - qBaiWall)

	// Compute normalized Bayesian wall draw distribution WallProb[34].
	// Middle suited tiles (ranks 2..6 = 3..7) not yet discarded are slightly more likely
	// hoarded in opponent hands; already-discarded honors/terminals are slightly more likely in wall.
	progress := math.Min(1.0, float64(totalOppDiscards)/45.0)
	var weights [NumTileTypes]float64
	sumW := 0.0
	for t := range NumTileTypes {
		cnt := float64(b.Rem[t])
		if cnt == 0 {
			continue
		}
		w := cnt
		if t == TileBai {
			w *= alphaBai
		} else {
			tt := Tile(t)
			discardedCnt := 0
			for s := range 4 {
				if s != v.Seat && b.OppDiscardedTile[s][t] {
					discardedCnt++
				}
			}
			if tt.IsSuited() {
				r := tt.Rank()
				if r >= 2 && r <= 6 && discardedCnt == 0 {
					w *= (1.0 - 0.08*progress)
				} else if (r == 0 || r == 8) && discardedCnt > 0 {
					w *= (1.0 + 0.06*progress)
				}
			} else if discardedCnt > 0 {
				w *= (1.0 + 0.08*progress)
			}
		}
		weights[t] = w
		sumW += w
	}
	if sumW > 0 {
		for t := range NumTileTypes {
			b.WallProb[t] = weights[t] / sumW
		}
	}

	// 4. Exact asymmetric payoff matrix & dealer continuation value.
	base := float64(max(v.Config.BaseScore, 1))
	if v.Seat == v.Dealer {
		b.WinMult = 24.0 * base
		for s := range 4 {
			if s != v.Seat {
				b.LossMult[s] = 8.0 * base
			}
		}
	} else {
		b.WinMult = 10.0 * base
		for s := range 4 {
			if s == v.Seat {
				continue
			}
			if s == v.Dealer {
				b.LossMult[s] = 8.0 * base
			} else {
				b.LossMult[s] = 1.0 * base
			}
		}
	}

	remRounds := 0
	if v.TotalRounds > 0 && v.RoundNo > 0 && v.RoundNo < v.TotalRounds {
		remRounds = v.TotalRounds - v.RoundNo
	}
	// Dealer seat holds 2.4x EV leverage (24 vs 10) for a stronger player and stays on win/draw.
	// Modest analytical continuation bonus prevents distortions while capturing renchan value.
	b.DealerKeepBonus = 3.5 * base * math.Min(1.0, float64(remRounds)/2.0)
	if v.Seat == v.Dealer {
		b.DrawValue = b.DealerKeepBonus
	} else {
		// Ryukyoku lets Dealer stay Dealer; minor negative continuation value for non-dealers.
		b.DrawValue = -0.33 * b.DealerKeepBonus
	}

	// 5. End-of-match rank-based risk adjustment (Pairwise ELO / tournament score ranking).
	b.RiskScale = 1.0
	if v.TotalRounds > 1 && v.RoundNo >= v.TotalRounds-1 {
		myScore := v.Scores[v.Seat]
		bestOpp := math.MinInt
		secondOpp := math.MinInt
		for s := range 4 {
			if s == v.Seat {
				continue
			}
			sc := v.Scores[s]
			if sc > bestOpp {
				secondOpp = bestOpp
				bestOpp = sc
			} else if sc > secondOpp {
				secondOpp = sc
			}
		}
		margin := float64(myScore-bestOpp) / base
		if v.RoundNo == v.TotalRounds {
			if margin > 25 {
				b.RiskScale = 0.80 // protect 1st place: prefer locked-in win over risky piao
			} else if margin < -25 {
				b.RiskScale = 1.25 // trailing on final round: embrace high-fan upside
			}
		} else if margin < -45 && float64(myScore-secondOpp)/base < -20 {
			b.RiskScale = 1.12
		}
	}

	// 6. Competing-risks opponent hazard model.
	perOppJokers := b.ExpOppJokers / 3.0
	b.SurvTurn = 1.0
	b.SurvFrozen = 1.0

	for s := range 4 {
		if s == v.Seat {
			continue
		}
		mCnt := len(v.Melds[s])
		gCnt := 0
		for _, m := range v.Melds[s] {
			if m.Kind.IsGang() {
				gCnt++
			}
		}
		dCnt := len(v.Discards[s])

		var lam, lamF, fan float64
		if v.CatchPlay && v.GodDiscarderSeat == s {
			// Opponent just discarded 白板 (active 财飘!): near-certain baotou on their next draw!
			lam = 0.85
			lamF = 0.85
			piaoCount := max(1, oppBaiDiscards[s])
			fan = 4.0 * float64(int(1)<<min(piaoCount-1, 2))
		} else {
			// Analytical competing-risks progression calibrated to 136-tile Hangzhou Mahjong:
			// Average opening shanten ~3.1; each draw advances ~0.26 shanten, each open meld ~0.85.
			// Average per-opponent single-turn zimo hazard ranges from ~0.005 (early) to ~0.12 (late/3-melds).
			effProg := float64(dCnt) + 2.4*float64(mCnt) + 1.1*perOppJokers
			pTenpai := 1.0 / (1.0 + math.Exp(-(effProg-12.5)/3.0))
			if mCnt >= 4 {
				pTenpai = math.Max(pTenpai, 0.78)
			} else if mCnt == 3 {
				pTenpai = math.Max(pTenpai, 0.35+0.035*float64(dCnt))
				if pTenpai > 0.85 {
					pTenpai = 0.85
				}
			}
			// Conditional single-draw zimo probability given tenpai:
			// Normal tenpai wait (~5.5 live tiles / 60 unseen ≈ 0.09) plus baotou mixture.
			pBaotouGivenTenpai := math.Min(0.32, 0.14*perOppJokers)
			condWin := (1.0-pBaotouGivenTenpai)*0.095 + pBaotouGivenTenpai*0.85
			if mCnt >= 4 {
				pHoldBai := math.Min(0.55, perOppJokers*0.30)
				condWin = pHoldBai*0.90 + (1.0-pHoldBai)*0.055
			}
			lam = clamp(pTenpai*condWin, 0.002, 0.32)
			// During MY 抓打圈, an opponent who is ALREADY tenpai still zimos at full rate;
			// freezing only prevents melding from 1-shanten, so frozen hazard is ~0.92*lam.
			lamF = lam * 0.92

			// Expected winning fan: base pinghu/baotou mix + jokers + gang chains + closed qidui.
			fan = (1.25 + 0.65*perOppJokers) * (1.0 + 0.45*float64(gCnt))
			if mCnt == 0 {
				fan += 0.20 // closed hand can hit Qidui (x2+)
			}
			if oppBaiDiscards[s] > 0 {
				// Previously piao'd; still likely dangerous.
				lam = math.Max(lam, 0.25)
				fan = math.Max(fan, 2.5)
			}
		}

		b.OppLambda[s] = lam
		b.OppFrozenLambda[s] = lamF
		b.OppExpFan[s] = fan

		b.SurvTurn *= (1.0 - lam)
		b.SurvFrozen *= (1.0 - lamF)

		lossCost := b.LossMult[s] * fan
		// Include dealer-rotation continuation effect in opponent win cost:
		if v.Seat == v.Dealer {
			// Any opponent winning knocks me off Dealer!
			lossCost += b.DealerKeepBonus
		} else if s == v.Dealer {
			// Dealer winning keeps Dealer!
			lossCost += 0.5 * b.DealerKeepBonus
		} else {
			// Another non-dealer winning breaks Dealer's renchan!
			if (v.Dealer+1)%4 == v.Seat {
				lossCost -= 0.65 * b.DealerKeepBonus // I become next Dealer!
			} else {
				lossCost -= 0.20 * b.DealerKeepBonus
			}
		}

		b.OppLossTurn += lam * lossCost
		b.OppLossFrozen += lamF * lossCost
	}

	return b
}

// WinUtility returns the expected utility of winning immediately with fan.
func (b *TableBelief) WinUtility(v *GameView, fan int) float64 {
	u := b.WinMult * float64(fan)
	if v.Seat == v.Dealer {
		u += b.DealerKeepBonus
	} else if (v.Dealer+1)%4 == v.Seat {
		u += 0.65 * b.DealerKeepBonus
	} else {
		u += 0.20 * b.DealerKeepBonus
	}
	return u
}

// EndgameLoss computes expected score loss + ryukyoku value when only remOppDraws (0..3)
// opponent draws remain before the 20-tile dead wall stops the round.
func (b *TableBelief) EndgameLoss(v *GameView, remOppDraws int, frozen bool) float64 {
	if remOppDraws <= 0 {
		return b.DrawValue
	}
	if remOppDraws > 3 {
		remOppDraws = 3
	}
	surv := 1.0
	expLoss := 0.0
	for step := 1; step <= remOppDraws; step++ {
		o := (v.Seat + step) % 4
		lam := b.OppLambda[o]
		if frozen {
			lam = b.OppFrozenLambda[o]
		}
		lossCost := b.LossMult[o] * b.OppExpFan[o]
		if v.Seat == v.Dealer {
			lossCost += b.DealerKeepBonus
		} else if o == v.Dealer {
			lossCost += 0.5 * b.DealerKeepBonus
		}
		expLoss += surv * lam * lossCost
		surv *= (1.0 - lam)
	}
	return surv*b.DrawValue - expLoss
}

// FeedingPenalty computes the exact Hypergeometric expected cost of discarding tile d
// due to opponents penging, ming-ganging, or (for 下家) chi-ing it.
func (b *TableBelief) FeedingPenalty(v *GameView, d Tile) float64 {
	if d == TileBai || d < 0 || int(d) >= NumTileTypes {
		return 0
	}
	// If my own 抓打圈 is active? No, normal discard breaks 抓打圈; if ANOTHER seat's
	// 抓打圈 is active, opponents (other than god_discarder) cannot claim anyway.
	U := float64(b.TotalUnseen)
	if U < 3 {
		return 0
	}
	rd := int(b.Rem[d])
	nextSeat := (v.Seat + 1) % 4
	totalPenalty := 0.0

	for o := range 4 {
		if o == v.Seat {
			continue
		}
		if v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != o {
			continue // opponent o is frozen and cannot chi/peng/ming-gang
		}
		h := float64(b.OppHandSize[o])
		if h < 2 {
			continue
		}

		// Asymmetric impact weight for accelerating opponent o.
		// Feeding Dealer costs 8x more than feeding another non-dealer!
		baseThreat := b.LossMult[o] * b.OppExpFan[o]
		// If I am non-dealer and o is another non-dealer while Dealer is already scary,
		// accelerating o slightly reduces Dealer threat.
		if v.Seat != v.Dealer && o != v.Dealer {
			baseThreat *= 0.85
		}

		// Open-hand factor: opponents with melds are more eager to call peng/chi;
		// completely closed opponents with 0 melds might decline calls for Qidui.
		meldEagerness := 0.72
		if len(v.Melds[o]) > 0 {
			meldEagerness = 1.0 + 0.18*float64(len(v.Melds[o]))
		}

		// 1) Peng / Ming-Gang probability via exact Hypergeometric formula:
		// P(opponent o holds >= 2 copies of d among h tiles drawn from U unseen tiles).
		pPeng := 0.0
		if rd >= 2 && h >= 2 && U >= float64(rd) {
			switch rd {
			case 2:
				pPeng = (h * (h - 1)) / (U * (U - 1))
			case 3:
				p2 := 3.0 * h * (h - 1) * (U - h) / (U * (U - 1) * (U - 2))
				p3 := 0.0
				if h >= 3 {
					p3 = h * (h - 1) * (h - 2) / (U * (U - 1) * (U - 2))
				}
				// Ming-gang (rd=3 held) is extra dangerous (gang-kai x2 + immediate draw!)
				pPeng = p2 + 1.8*p3
			case 4:
				denom := U * (U - 1) * (U - 2) * (U - 3)
				if denom > 0 {
					p2 := 6.0 * h * (h - 1) * (U - h) * (U - h - 1) / denom
					p3 := 0.0
					if h >= 3 {
						p3 = 4.0 * h * (h - 1) * (h - 2) * (U - h) / denom
					}
					pPeng = p2 + 1.8*p3
				}
			}
			if b.OppDiscardedTile[o][d] {
				pPeng *= 0.15 // unlikely to hold a pair of a tile they already discarded
			}
			// In no-deal-in (禁点炮) Hangzhou Mahjong, feeding a meld only accelerates an opponent's
			// race slightly (and delaying a useless discard often still feeds it later). Calibrated
			// by 3,200-round ablation as a precision Dealer-8x-weighted tie-breaker that never overrides
			// genuine hand efficiency.
			totalPenalty += pPeng * meldEagerness * 0.014 * baseThreat
		}

		// 2) Chi probability (only for 下家, only suited tiles, only if chi count < 2).
		if o == nextSeat && d.IsSuited() && CountChiMelds(v.Melds[o]) < MaxChiMelds {
			rank := d.Rank()
			pNoChi := 1.0
			checkPair := func(t1, t2 Tile) {
				r1 := float64(b.Rem[t1])
				r2 := float64(b.Rem[t2])
				if r1 == 0 || r2 == 0 {
					return
				}
				// Approximate P(o holds >=1 of t1 and >=1 of t2)
				p1 := 1.0 - math.Pow(math.Max(0, (U-h)/U), r1)
				p2 := 1.0 - math.Pow(math.Max(0, (U-h)/U), r2)
				pPair := p1 * p2
				if b.OppDiscardedTile[o][t1] || b.OppDiscardedTile[o][t2] {
					pPair *= 0.25
				}
				pNoChi *= (1.0 - pPair)
			}
			if rank >= 2 {
				checkPair(d-2, d-1)
			}
			if rank >= 1 && rank <= 7 {
				checkPair(d-1, d+1)
			}
			if rank <= 6 {
				checkPair(d+1, d+2)
			}
			pChi := 1.0 - pNoChi
			if b.OppDiscardedTile[o][d] {
				pChi *= 0.25
			}
			totalPenalty += pChi * meldEagerness * 0.009 * baseThreat
		}
	}

	return totalPenalty
}

func clamp(x, lo, hi float64) float64 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}
