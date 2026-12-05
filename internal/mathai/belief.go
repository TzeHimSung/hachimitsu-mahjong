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
	OppSuitWeight    [4][4]float64
	WinMult          float64     // score gained per fan when I win (24*base or 10*base)
	LossMult         [4]float64  // score lost per fan when opponent o wins (8*base or 1*base)
	DealerKeepBonus  float64     // continuation value of keeping/gaining dealer seat
	DrawValue        float64     // expected continuation value of exhaustive draw (ryukyoku)
	SurvTurn         float64     // probability no opponent wins during 1 normal turn
	SurvFrozen       float64     // probability no opponent wins during 1 抓打圈 turn
	OppLossTurn      float64     // expected score loss to opponents during 1 normal turn
	OppLossFrozen    float64     // expected score loss to opponents during 1 抓打圈 turn
	RiskScale        float64     // >1 risk-seeking (trailing late), <1 risk-averse (leading late)
	params           SolverParams
}

// BuildBelief computes exact remaining counts, Bayesian joker wall survival,
// competing-risks opponent hazard rates, and exact asymmetric payoff weights
// using V2 default parameters (preserving existing test compatibility).
func BuildBelief(v *GameView) TableBelief {
	p := V2SolverParams()
	return BuildBeliefWithParams(v, &p)
}

// BuildBeliefWithParams computes TableBelief parameterized by SolverParams.
func BuildBeliefWithParams(v *GameView, p *SolverParams) TableBelief {
	var b TableBelief
	if p == nil {
		dp := V2SolverParams()
		p = &dp
	}
	b.params = *p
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
	dealerBase := p.DealerKeepBonusBase
	if dealerBase <= 0 {
		dealerBase = 3.5
	}
	b.DealerKeepBonus = dealerBase * base * math.Min(1.0, float64(remRounds)/2.0)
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
		chiCnt := 0
		var suitMelds [4]int
		for _, m := range v.Melds[s] {
			if m.Kind.IsGang() {
				gCnt++
			}
			if m.Kind == MeldChi {
				chiCnt++
			}
			if m.Len > 0 && m.Tiles[0] >= 0 && int(m.Tiles[0]) < NumTileTypes {
				suitMelds[m.Tiles[0].Suit()]++
			}
		}
		dCnt := len(v.Discards[s])

		// Optional Bayesian river-reading features (Problem 3: zero-ML public river inference).
		riverSignal := 0.0
		var lateMidCuts int
		if p.EnableRiverReading && dCnt > 0 {
			var suitDisc [4]int
			suitedDiscTotal := 0
			earlyHonorTerm := 0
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
					if idx < 4 && (rk == 0 || rk == 8) {
						earlyHonorTerm++
					}
					if idx >= recentStart && rk >= 2 && rk <= 6 {
						lateMidCuts++
					}
				} else if idx < 4 {
					earlyHonorTerm++
				}
			}
			// Suit activity posterior for FeedingPenalty:
			// discarding heavily from suit su lowers posterior concentration in su;
			// melding in suit su raises posterior concentration in su.
			if p.RiverSuitFeedWeight > 0 {
				denom := float64(suitedDiscTotal) + 4.5
				for su := range 3 {
					frac := (float64(suitDisc[su]) + 1.5) / denom
					w := 1.0 + p.RiverSuitFeedWeight*1.8*(1.0/3.0-frac) + p.RiverSuitFeedWeight*0.30*float64(suitMelds[su])
					b.OppSuitWeight[s][su] = clamp(w, 0.65, 1.40)
				}
				// Honor activity: opponents who already dumped >=3 honors and opened melds hold fewer honor pairs.
				hw := 1.0
				if suitDisc[3] >= 3 && mCnt >= 1 {
					hw -= 0.22 * p.RiverSuitFeedWeight
				} else if dCnt >= 6 && suitDisc[3] == 0 {
					hw += 0.15 * p.RiverSuitFeedWeight
				}
				b.OppSuitWeight[s][3] = clamp(hw, 0.70, 1.30)
			}
			// Hand-progression log-odds shift from river discards:
			if p.RiverTenpaiWeight > 0 {
				if p.ZeroMeanRiver {
					// Zero-centered relative signal: negative when opponent is still dumping
					// honors/terminals late (slow hand), positive when cutting middle tiles late.
					if dCnt >= 5 {
						if lateMidCuts >= 2 {
							riverSignal += 0.50 * p.RiverTenpaiWeight * float64(lateMidCuts-1)
						} else if lateMidCuts == 0 && mCnt == 0 {
							riverSignal -= 0.65 * p.RiverTenpaiWeight
						}
					}
					if chiCnt >= MaxChiMelds && mCnt == 2 {
						riverSignal -= 0.45 * p.RiverTenpaiWeight
					}
					if gCnt > 0 {
						riverSignal += 0.35 * p.RiverTenpaiWeight
					}
				} else {
					if dCnt >= 5 && lateMidCuts >= 2 {
						riverSignal += 0.65 * p.RiverTenpaiWeight * float64(lateMidCuts)
					}
					if dCnt >= 5 && earlyHonorTerm >= 3 && lateMidCuts >= 1 {
						riverSignal += 0.55 * p.RiverTenpaiWeight
					}
					if chiCnt >= MaxChiMelds && mCnt == 2 {
						riverSignal -= 0.40 * p.RiverTenpaiWeight
					}
					if gCnt > 0 {
						riverSignal += 0.45 * p.RiverTenpaiWeight
					}
				}
			}
		}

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
			progShift := p.OppProgShift
			if progShift <= 0 {
				progShift = 12.5
			}
			meldProgWeight := 2.4
			progTemp := 3.0
			if p.UseEmpiricalLiveHazard {
				// Fitted directly to 240 real live open-hand rounds on aihangma.com:
				// d=4..7 m=0 -> tp 21%, d=8..11 m=0 -> tp 56.5%, d=4..7 m=2 -> tp 58.1%, d=8..11 m=3 -> tp 85.2%.
				progShift = 10.6
				if p.LiveHazProgShift > 0 {
					progShift = p.LiveHazProgShift
				}
				meldProgWeight = 2.75
				progTemp = 2.7
			}
			effProg := float64(dCnt) + meldProgWeight*float64(mCnt) + 1.1*perOppJokers + riverSignal
			pTenpai := 1.0 / (1.0 + math.Exp(-(effProg-progShift)/progTemp))
			if mCnt >= 4 {
				pTenpai = math.Max(pTenpai, 0.80)
			} else if mCnt == 3 {
				pTenpai = math.Max(pTenpai, 0.40+0.040*float64(dCnt))
				if pTenpai > 0.88 {
					pTenpai = 0.88
				}
			}
			// Conditional single-draw zimo probability given tenpai:
			// Normal tenpai wait (~5.5 live tiles / 60 unseen ≈ 0.09) plus baotou mixture.
			pBaotouGivenTenpai := math.Min(0.32, 0.14*perOppJokers)
			condWin := (1.0-pBaotouGivenTenpai)*0.095 + pBaotouGivenTenpai*0.85
			if p.UseEmpiricalLiveHazard {
				// Empirical win|tenpai rises modestly with melds (more Baotou & wide waits on fast hands)
				// while remaining smoothly bounded to avoid Dealer panic.
				baseCond := 0.105
				if mCnt == 2 {
					baseCond = 0.125
				} else if mCnt >= 3 {
					baseCond = 0.165
				}
				condWin = (1.0-pBaotouGivenTenpai)*baseCond + pBaotouGivenTenpai*0.85
			}
			if mCnt >= 4 {
				pHoldBai := math.Min(0.55, perOppJokers*0.30)
				condWin = pHoldBai*0.90 + (1.0-pHoldBai)*0.055
			}
			hazScale := p.OppHazardScale
			if hazScale <= 0 {
				hazScale = 1.0
			}
			lam = clamp(pTenpai*condWin*hazScale, 0.002, 0.32)

			// Frozen-circle hazard during MY 抓打圈:
			frozenRatio := p.FrozenHazardRatio
			if frozenRatio <= 0 {
				frozenRatio = 0.92
			}
			if p.DynamicFrozenHazard {
				// Non-tenpai opponents are completely blocked from melding or improving during 抓打圈,
				// whereas already-tenpai opponents can still zimo on 1 draw (without gang-kai or wait switch).
				freezeMult := clamp(frozenRatio+(1.0-frozenRatio)*pTenpai*0.65, frozenRatio, 0.94)
				lamF = lam * freezeMult
			} else {
				lamF = lam * frozenRatio
			}

			// Expected winning fan: base pinghu/baotou mix + jokers + gang chains + closed qidui.
			fanBase := p.OppFanBase
			if fanBase <= 0 {
				fanBase = 1.25
			}
			fanPerJ := p.OppFanPerJoker
			if fanPerJ <= 0 {
				fanPerJ = 0.65
			}
			fan = (fanBase + fanPerJ*perOppJokers) * (1.0 + 0.45*float64(gCnt))
			if mCnt == 0 {
				fan += 0.20 // closed hand can hit Qidui (x2+)
				if p.EnableRiverReading && !p.ZeroMeanRiver && dCnt >= 7 && lateMidCuts >= 2 {
					fan += 0.18 // closed hand cutting middle tiles late carries elevated Qidui/Baotou threat
				}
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
	return b.FeedingPenaltyDynamic(v, d, 1.0)
}

// FeedingPenaltyDynamic scales meld-feeding risk by selfDefenseMult (higher when our own hand
// is slow / 0-joker, lower when we are tenpai/strong) and optionally amplifies the high-hazard
// m=1->2 and m=2->3 opponent meld transitions observed in live play.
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
		if v.Seat != v.Dealer && o != v.Dealer {
			baseThreat *= 0.85
		}

		// Open-hand factor: opponents with melds are more eager to call peng/chi;
		// in DynamicDefenseFeed mode, emphasize the steep m=2 -> m=3 hazard jump.
		mCnt := len(v.Melds[o])
		meldEagerness := 0.72
		if mCnt > 0 {
			meldEagerness = 1.0 + 0.18*float64(mCnt)
			if b.params.DynamicDefenseFeed {
				if mCnt == 2 {
					meldEagerness *= 1.35
				} else if mCnt >= 3 {
					meldEagerness *= 1.65
				}
			}
		}

		// 1) Peng / Ming-Gang probability via exact Hypergeometric formula:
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
			pengScale := b.params.FeedPengScale
			if pengScale <= 0 {
				pengScale = 0.014
			}
			suitW := b.OppSuitWeight[o][d.Suit()]
			totalPenalty += pPeng * meldEagerness * suitW * pengScale * baseThreat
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
			chiScale := b.params.FeedChiScale
			if chiScale <= 0 {
				chiScale = 0.009
			}
			suitW := b.OppSuitWeight[o][d.Suit()]
			totalPenalty += pChi * meldEagerness * suitW * chiScale * baseThreat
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
