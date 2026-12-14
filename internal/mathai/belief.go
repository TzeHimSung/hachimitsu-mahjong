package mathai

import "math"

// Pure-mathematical V8 belief & hazard calibration constants.
const (
	frozenHazardRatio   = 0.68
	dealerKeepBonusBase = 3.5
	oppFanBase          = 1.25
	oppFanPerJoker      = 0.65
	liveHazProgShift    = 10.2
	riverSuitFeedWeight = 0.35
	feedPengScale       = 0.014
	feedChiScale        = 0.009
)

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
	Rem               Counts        // exact remaining unseen copies of each tile (0..4)
	TotalUnseen       int           // sum(Rem)
	WallProb          [34]float64   // Bayesian probability that next wall draw is tile t
	ExpOppJokers      float64       // Bayesian expected number of unseen 白板 already held by opponents
	OppLambda         [4]float64    // per-turn zimo hazard rate per seat (0 for self)
	OppFrozenLambda   [4]float64    // per-turn zimo hazard during MY 抓打圈
	OppExpFan         [4]float64    // expected winning fan per opponent on ordinary draws
	oppFrozenFanDelta [4]float64    // historical-gang fan delta restored on prospective frozen turns
	OppHandSize       [4]int        // closed tile count per opponent
	OppDiscardedTile  [4][34]bool   // whether seat o has already discarded tile t
	OppLateMidCuts    [4]int        // middle tiles (3..7) cut in opponent's last 3 discards
	OppSuitWeight     [4][4]float64 // zero-mean river-inferred suit activity weight for feeding defense
	WinMult           float64       // score gained per fan when I win (24*base or 10*base)
	LossMult          [4]float64    // score lost per fan when opponent o wins (8*base or 1*base)
	DealerKeepBonus   float64       // continuation value of keeping/gaining dealer seat
	DrawValue         float64       // expected continuation value of exhaustive draw (流局)
	SurvTurn          float64       // probability no opponent wins during 1 normal turn
	SurvFrozen        float64       // probability no opponent wins during 1 抓打圈 turn
	OppLossTurn       float64       // expected score loss to opponents during 1 normal turn
	OppLossFrozen     float64       // expected score loss to opponents during 1 抓打圈 turn
	RiskScale         float64       // >1 risk-seeking when trailing late in a match
}

// BuildBelief computes exact remaining counts, Bayesian joker wall survival,
// ordered competing-risks opponent hazard rates, river suit activity weights,
// and exact asymmetric payoff weights for the V8 solver.
func BuildBelief(v *GameView) TableBelief {
	var b TableBelief
	for s := range 4 {
		for su := range 4 {
			b.OppSuitWeight[s][su] = 1.0
		}
	}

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
	W := float64(max(v.WallRemaining, 1))
	oppSeen := float64(max(totalOppHand+totalOppDiscards, 1))
	qBaiWall := W / (W + oppSeen)
	baseWallFrac := W / (W + float64(max(totalOppHand, 1)))
	alphaBai := qBaiWall / baseWallFrac
	b.ExpOppJokers = float64(b.Rem[TileBai]) * (1.0 - qBaiWall)

	// Normalized Bayesian wall draw distribution WallProb[34].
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
	b.DealerKeepBonus = dealerKeepBonusBase * base * math.Min(1.0, float64(remRounds)/2.0)
	if v.Seat == v.Dealer {
		b.DrawValue = b.DealerKeepBonus
	} else {
		b.DrawValue = -0.33 * b.DealerKeepBonus
	}

	// 5. End-of-match trailing risk adjustment (single-table lead risk aversion disabled).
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
			if margin < -25 {
				b.RiskScale = 1.25
			}
		} else if margin < -45 && float64(myScore-secondOpp)/base < -20 {
			b.RiskScale = 1.12
		}
	}

	// 6. Ordered competing-risks opponent hazard model.
	perOppJokers := b.ExpOppJokers / 3.0
	b.SurvTurn = 1.0
	b.SurvFrozen = 1.0

	for i := range 4 {
		s := (v.Seat + i) % 4
		if s == v.Seat {
			continue
		}
		mCnt := len(v.Melds[s])
		gCnt := 0
		var suitMelds [4]int
		for _, m := range v.Melds[s] {
			if m.Kind.IsGang() {
				gCnt++
			}
			if m.Len > 0 && m.Tiles[0] >= 0 && int(m.Tiles[0]) < NumTileTypes {
				suitMelds[m.Tiles[0].Suit()]++
			}
		}
		dCnt := len(v.Discards[s])

		// Public river suit-activity posterior and late-middle-cut counter.
		if dCnt > 0 {
			var suitDisc [4]int
			suitedDiscTotal := 0
			lateMidCuts := 0
			recentStart := max(0, dCnt-3)
			for idx, dt := range v.Discards[s] {
				if dt < 0 || int(dt) >= NumTileTypes {
					continue
				}
				su := dt.Suit()
				suitDisc[su]++
				if su < 3 {
					suitedDiscTotal++
					rk := dt.Rank()
					if idx >= recentStart && rk >= 2 && rk <= 6 {
						lateMidCuts++
					}
				}
			}
			b.OppLateMidCuts[s] = lateMidCuts
			denom := float64(suitedDiscTotal) + 4.5
			for su := range 3 {
				frac := (float64(suitDisc[su]) + 1.5) / denom
				w := 1.0 + riverSuitFeedWeight*1.8*(1.0/3.0-frac) + riverSuitFeedWeight*0.30*float64(suitMelds[su])
				b.OppSuitWeight[s][su] = clamp(w, 0.60, 1.40)
			}
			hw := 1.0
			if suitDisc[3] >= 3 && mCnt >= 1 {
				hw -= 0.22 * riverSuitFeedWeight
			} else if dCnt >= 6 && suitDisc[3] == 0 {
				hw += 0.15 * riverSuitFeedWeight
			}
			b.OppSuitWeight[s][3] = clamp(hw, 0.70, 1.30)
		}

		var lam, lamF, fan float64
		if v.CatchPlay && v.GodDiscarderSeat == s {
			// Active opponent 财飘: near-certain baotou on next draw.
			lam = 0.85
			lamF = 0.85
			piaoCount := max(1, oppBaiDiscards[s])
			fan = 4.0 * float64(int(1)<<min(piaoCount-1, 2))
		} else {
			effProg := float64(dCnt) + 2.75*float64(mCnt) + 1.1*perOppJokers
			pTenpai := 1.0 / (1.0 + math.Exp(-(effProg-liveHazProgShift)/2.7))
			if mCnt >= 4 {
				pTenpai = math.Max(pTenpai, 0.80)
			} else if mCnt == 3 {
				pTenpai = math.Max(pTenpai, 0.40+0.040*float64(dCnt))
				if pTenpai > 0.88 {
					pTenpai = 0.88
				}
			}

			pBaotouGivenTenpai := math.Min(0.32, 0.14*perOppJokers)
			baseCond := 0.105
			if mCnt == 2 {
				baseCond = 0.125
			} else if mCnt >= 3 {
				baseCond = 0.165
			}
			condWin := (1.0-pBaotouGivenTenpai)*baseCond + pBaotouGivenTenpai*0.85
			if mCnt >= 4 {
				pHoldBai := math.Min(0.55, perOppJokers*0.30)
				condWin = pHoldBai*0.90 + (1.0-pHoldBai)*0.055
			}
			lam = clamp(pTenpai*condWin, 0.002, 0.32)

			// Dynamic frozen-circle hazard during MY 抓打圈.
			freezeMult := clamp(frozenHazardRatio+(1.0-frozenHazardRatio)*pTenpai*0.65, frozenHazardRatio, 0.94)
			lamF = lam * freezeMult

			// D1: remove historical-gang fan surcharge on ordinary draws while
			// preserving the original frozen-circle fan via oppFrozenFanDelta.
			ordinary := !v.CatchPlay && oppBaiDiscards[s] == 0
			historical := 1.0 + 0.45*float64(gCnt)
			fan = (oppFanBase + oppFanPerJoker*perOppJokers) * historical
			if ordinary {
				legacy := fan
				fan = oppFanBase + oppFanPerJoker*perOppJokers
				b.oppFrozenFanDelta[s] = legacy - fan
			}
			if mCnt == 0 {
				fan += 0.20
			}
			if oppBaiDiscards[s] > 0 {
				lam = math.Max(lam, 0.25)
				fan = math.Max(fan, 2.5)
			}
		}

		b.OppLambda[s] = lam
		b.OppFrozenLambda[s] = lamF
		b.OppExpFan[s] = fan

		lossCost := b.opponentWinCost(v, s, fan)
		frozenCost := lossCost + b.LossMult[s]*b.oppFrozenFanDelta[s]
		b.OppLossTurn += b.SurvTurn * lam * lossCost
		b.OppLossFrozen += b.SurvFrozen * lamF * frozenCost
		b.SurvTurn *= (1.0 - lam)
		b.SurvFrozen *= (1.0 - lamF)
	}

	return b
}

// TurnRisk returns survival probability and expected opponent loss across one rotation.
func (b *TableBelief) TurnRisk(frozen bool) (float64, float64) {
	if frozen {
		return b.SurvFrozen, b.OppLossFrozen
	}
	return b.SurvTurn, b.OppLossTurn
}

func (b *TableBelief) opponentDrawRisk(s int, frozen bool) (lam, fan float64) {
	if frozen {
		return b.OppFrozenLambda[s], b.OppExpFan[s] + b.oppFrozenFanDelta[s]
	}
	return b.OppLambda[s], b.OppExpFan[s]
}

func (b *TableBelief) opponentWinCost(v *GameView, o int, fan float64) float64 {
	loss := b.LossMult[o] * fan
	switch {
	case v.Seat == v.Dealer:
		return loss + b.DealerKeepBonus
	case o == v.Dealer:
		return loss + 0.5*b.DealerKeepBonus
	case (v.Dealer+1)%4 == v.Seat:
		return loss - 0.65*b.DealerKeepBonus
	default:
		return loss - 0.20*b.DealerKeepBonus
	}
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
		lam, fan := b.opponentDrawRisk(o, frozen)
		lossCost := b.opponentWinCost(v, o, fan)
		expLoss += surv * lam * lossCost
		surv *= (1.0 - lam)
	}
	return surv*b.DrawValue - expLoss
}

// FeedingPenaltyDynamic computes the Hypergeometric expected cost of discarding tile d
// due to opponents penging, ming-ganging, or (for 下家) chi-ing it, scaled by selfDefenseMult.
func (b *TableBelief) FeedingPenaltyDynamic(v *GameView, d Tile, selfDefenseMult float64) float64 {
	if d == TileBai || d < 0 || int(d) >= NumTileTypes || selfDefenseMult <= 0 {
		return 0
	}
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
		// Breaking our own circle allows opponents to claim this non-white discard.
		if v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != o && v.GodDiscarderSeat != v.Seat {
			continue
		}
		h := float64(b.OppHandSize[o])
		if h < 2 {
			continue
		}

		baseThreat := b.LossMult[o] * b.OppExpFan[o]
		if v.Seat != v.Dealer && o != v.Dealer {
			baseThreat *= 0.85
		}

		mCnt := len(v.Melds[o])
		meldEagerness := 0.72
		if mCnt > 0 {
			meldEagerness = 1.0 + 0.18*float64(mCnt)
			if mCnt == 2 {
				meldEagerness *= 1.35
			} else if mCnt >= 3 {
				meldEagerness *= 1.65
			}
		}
		if o == v.Dealer && selfDefenseMult > 1.0 && (mCnt >= 2 || b.OppLateMidCuts[o] >= 2) {
			meldEagerness *= 1.25
		}

		// 1) Peng / Ming-Gang probability via exact Hypergeometric formula.
		if rd >= 2 && h >= 2 && U >= float64(rd) {
			pPeng := 0.0
			switch rd {
			case 2:
				pPeng = (h * (h - 1)) / (U * (U - 1))
			case 3:
				p2 := 3.0 * h * (h - 1) * (U - h) / (U * (U - 1) * (U - 2))
				p3 := 0.0
				if h >= 3 {
					p3 = h * (h - 1) * (h - 2) / (U * (U - 1) * (U - 2))
				}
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
				pPeng *= 0.15
			}
			suitW := b.OppSuitWeight[o][d.Suit()]
			totalPenalty += pPeng * meldEagerness * suitW * feedPengScale * baseThreat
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
			suitW := b.OppSuitWeight[o][d.Suit()]
			totalPenalty += pChi * meldEagerness * suitW * feedChiScale * baseThreat
		}
	}

	return totalPenalty * selfDefenseMult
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
