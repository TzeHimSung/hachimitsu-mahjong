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
	Rem               Counts        // exact remaining unseen copies of each tile (0..4)
	TotalUnseen       int           // sum(Rem)
	WallProb          [34]float64   // Bayesian probability that next wall draw is tile t
	ExpOppJokers      float64       // Bayesian expected number of unseen 白板 already held by opponents
	OppLambda         [4]float64    // per-turn zimo hazard rate per seat (0 for self)
	OppFrozenLambda   [4]float64    // per-turn zimo hazard during MY 抓打圈
	OppExpFan         [4]float64    // expected winning fan per opponent
	oppFrozenFanDelta [4]float64    // ordinary fan probes do not also retune prospective frozen payouts
	bare              *bareRotation // only allocated for an observable, non-circle-owner bare opponent
	OppHandSize       [4]int        // closed tile count per opponent
	OppDiscardedTile  [4][34]bool   // whether seat o has already discarded tile t
	OppDiscardedEarly [4][34]bool   // whether seat o discarded tile t within first 4 discards (idx < 4)
	SelfPassedAge     [34]int8      // turns since v.Seat discarded tile t (-1 if never)
	GlobalPassedAge   [34]int8      // min turns since any seat discarded tile t (-1 if never)
	OtherPassedAge    [4][34]int8   // min turns since any seat s != o discarded tile t (-1 if never)
	OppExpJokersSeat  [4]float64    // per-seat Bayesian expected unseen 白板 held
	OppLateMidCuts    [4]int        // middle tiles (3..7) cut in opponent's last 3 discards
	OppSuitWeight     [4][4]float64
	LeftSuitMob       [4]float64  // 上家 river-inferred discard mobility per suit (for our Chi!)
	TableSuitMob      [4]float64  // 3-opponent river-inferred discard mobility per suit (for our Peng!)
	WinMult           float64     // score gained per fan when I win (24*base or 10*base)
	LossMult          [4]float64  // score lost per fan when opponent o wins (8*base or 1*base)
	DealerKeepBonus   float64     // continuation value of keeping/gaining dealer seat
	DrawValue         float64     // expected continuation value of exhaustive draw (ryukyoku)
	SurvTurn          float64     // probability no opponent wins during 1 normal turn
	SurvFrozen        float64     // probability no opponent wins during 1 抓打圈 turn
	OppLossTurn       float64     // expected score loss to opponents during 1 normal turn
	OppLossFrozen     float64     // expected score loss to opponents during 1 抓打圈 turn
	SurvFuture        [20]float64 // non-homogeneous survival prob at future turn offset k=0..19
	OppLossFuture     [20]float64 // non-homogeneous opponent loss at future turn offset k=0..19
	HasFutureHazard   bool        // true when EnableNonHomogeneousHazard is active
	RiskScale         float64     // >1 risk-seeking (trailing late), <1 risk-averse (leading late)
	params            SolverParams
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
	for su := range 4 {
		b.LeftSuitMob[su] = 1.0
		b.TableSuitMob[su] = 1.0
	}

	// 1. Exact unseen tile counts (4 - hand - all melds - all discards)
	// plus chronological passed-tile & early-discard tracking for V5 river reading.
	for t := range NumTileTypes {
		b.Rem[t] = 4
		b.SelfPassedAge[t] = -1
		b.GlobalPassedAge[t] = -1
		for s := range 4 {
			b.OtherPassedAge[s][t] = -1
		}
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
	isRespPhase := v.Phase == "response_peng" || v.Phase == "response_chi"
	for s := range 4 {
		dLen := len(v.Discards[s])
		for idx, d := range v.Discards[s] {
			sub(d)
			if d >= 0 && int(d) < NumTileTypes {
				b.OppDiscardedTile[s][d] = true
				if idx < 4 {
					b.OppDiscardedEarly[s][d] = true
				}
				// On response_peng/chi, LastDiscard is still pending claim and has not been passed yet.
				if isRespPhase && s == v.LastDiscardSeat && idx == dLen-1 {
					continue
				}
				age := int8(min(dLen-1-idx, 120))
				if s == v.Seat && (b.SelfPassedAge[d] < 0 || age < b.SelfPassedAge[d]) {
					b.SelfPassedAge[d] = age
				}
				if b.GlobalPassedAge[d] < 0 || age < b.GlobalPassedAge[d] {
					b.GlobalPassedAge[d] = age
				}
				for o := range 4 {
					if o != s && (b.OtherPassedAge[o][d] < 0 || age < b.OtherPassedAge[o][d]) {
						b.OtherPassedAge[o][d] = age
					}
				}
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
				// V5-H2 / M6: Kabe (wall) duality — visible 4-of-a-kind wall adjacent to t prevents
				// opponent sequence hoarding around t, raising posterior wall survival.
				if p.EnableSujiKabeReading || p.EnableCenteredSujiKabe {
					leftKabe := r >= 1 && b.Rem[t-1] == 0
					rightKabe := r <= 7 && b.Rem[t+1] == 0
					if leftKabe && rightKabe {
						w *= (1.0 + 0.14*progress)
					} else if leftKabe || rightKabe {
						w *= (1.0 + 0.08*progress)
					}
				}
			} else if discardedCnt > 0 {
				w *= (1.0 + 0.08*progress)
			}
			// V5-H1: Passed-discard wall duality — a tile already discarded and un-peng'd across
			// the table is far less likely held as an opponent pair, hence more likely in the wall.
			if p.EnablePassedTileBayes && b.GlobalPassedAge[t] >= 0 {
				if b.GlobalPassedAge[t] <= 2 {
					w *= (1.0 + 0.18*progress)
				} else {
					w *= (1.0 + 0.12*progress)
				}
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
	if p.UseExactDealerPotential {
		// Absolute next-hand value, relative to being a nondealer. Zero is a valid experiment.
		b.DealerKeepBonus, b.DrawValue = 0, 0
		if remRounds > 0 {
			b.DealerKeepBonus = p.ExactDealerPotentialVal * base
			if v.Seat == v.Dealer {
				b.DrawValue = b.DealerKeepBonus
			}
		}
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
			if margin > 25 && !p.DisableSingleTableRiskAverse {
				b.RiskScale = 0.80 // protect 1st place: prefer locked-in win over risky piao
			} else if margin < -25 {
				b.RiskScale = 1.25 // trailing on final round: embrace high-fan upside
			}
		} else if margin < -45 && float64(myScore-secondOpp)/base < -20 {
			b.RiskScale = 1.12
		}
	}

	// 6. Competing-risks opponent hazard model.
	// V5-H4: Non-uniform per-seat expected Jokers calibrated to 1,600 live rounds
	// (m=0: 0.561, m=1: 0.489, m=2: 0.424, m=3: 0.383) vs uniform ExpOppJokers/3.
	if p.EnableMeldDepletionSeatJokers {
		avgOppDisc := float64(totalOppDiscards) / 3.0
		var jW [4]float64
		sumJW := 0.0
		for s := range 4 {
			if s == v.Seat {
				continue
			}
			mc := len(v.Melds[s])
			var mw float64
			switch {
			case mc == 0:
				mw = 1.15
			case mc == 1:
				mw = 1.00
			case mc == 2:
				mw = 0.87
			case mc == 3:
				mw = 0.78
			default:
				mw = 0.60
			}
			drawAdj := clamp(1.0+0.015*(float64(len(v.Discards[s]))-avgOppDisc), 0.88, 1.12)
			jW[s] = mw * drawAdj
			sumJW += jW[s]
		}
		for s := range 4 {
			if s != v.Seat && sumJW > 0 {
				b.OppExpJokersSeat[s] = b.ExpOppJokers * (jW[s] / sumJW)
			}
		}
	} else {
		perOppJ := b.ExpOppJokers / 3.0
		for s := range 4 {
			if s != v.Seat {
				b.OppExpJokersSeat[s] = perOppJ
			}
		}
	}
	var bare meld4Posterior
	if p.EnableExactMeld4Belief {
		singles, mask := 0, uint8(0)
		for s, h := range b.OppHandSize {
			if h == 1 {
				singles++
				if !v.CatchPlay || v.GodDiscarderSeat != s {
					mask |= 1 << s
				}
			}
		}
		if mask != 0 {
			bare = meld4Stock(&b.Rem, v.WallRemaining, totalOppHand, totalOppDiscards, singles)
			b.bare = &bareRotation{mask: mask, rootLive: v.LiveWall()}
			b.bare.populate(&b.Rem, v.WallRemaining, totalOppHand, totalOppDiscards, singles, v.Config.YouCaiBiKao, bare)
			// Opponents' bare nonwhite pairs use exchangeability. Our own draw
			// model retains its existing public river weights conditional on nonwhite.
			j := int(b.Rem[TileBai])
			b.ExpOppJokers = float64(j) - float64(v.WallRemaining)*bare.wall
			for s, h := range b.OppHandSize {
				switch {
				case h == 1:
					b.OppExpJokersSeat[s] = bare.held
				case h > 1:
					b.OppExpJokersSeat[s] = bare.otherPerSlot * float64(h)
				}
			}
			if delta := b.WallProb[TileBai]; j > 0 && delta != bare.wall {
				if delta < 1 {
					scale := (1 - bare.wall) / (1 - delta)
					for t := range TileBai {
						b.WallProb[t] *= scale
					}
				}
				b.WallProb[TileBai] = bare.wall
			}
		}
	}
	b.SurvTurn = 1.0
	b.SurvFrozen = 1.0
	ordered := p.EnableExactCompetingRisk || b.bare != nil && b.bare.mask&(b.bare.mask-1) != 0

	// State saved per opponent for V5-H5 non-homogeneous future hazard projection.
	var (
		nhBaseEffProg [4]float64
		nhProgShift   [4]float64
		nhProgTemp    [4]float64
		nhCondWin     [4]float64
		nhLossCost    [4]float64
		nhHazScale    [4]float64
		nhMCnt        [4]int
		nhDCnt        [4]int
		nhActivePiao  [4]bool
		nhBare        [4]bool
		nhLive50      [4]bool
	)

	for i := range 4 {
		s := i
		if ordered {
			s = (v.Seat + i) % 4
		}
		if s == v.Seat {
			continue
		}
		perOppJokers := b.OppExpJokersSeat[s]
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

		// Optional Bayesian river-reading features (zero-ML public river inference).
		riverSignal := 0.0
		var lateMidCuts, earlyMidCuts int
		if (p.EnableRiverReading || p.EnableZeroMeanRiverTenpai || p.ExpandDynamicDefenseToDealer) && dCnt > 0 {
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
					if idx < 4 {
						if rk == 0 || rk == 8 {
							earlyHonorTerm++
						} else if rk >= 2 && rk <= 6 {
							earlyMidCuts++
						}
					}
					if idx >= recentStart && rk >= 2 && rk <= 6 {
						lateMidCuts++
					}
				} else if idx < 4 {
					earlyHonorTerm++
				}
			}
			b.OppLateMidCuts[s] = lateMidCuts
			// Suit activity posterior for FeedingPenalty:
			// discarding heavily from suit su lowers posterior concentration in su.
			// V5-H4 fixes the reverse-sign suitMelds bug: Hangzhou Mahjong has NO Honitsu,
			// so open melds in suit su DEPLETE that suit from the opponent's hand (-22%..-45% empirical claims).
			if p.EnableRiverReading && p.RiverSuitFeedWeight > 0 {
				denom := float64(suitedDiscTotal) + 4.5
				meldCoef := 0.30
				if p.EnableMeldDepletionSeatJokers {
					meldCoef = -0.25
				}
				for su := range 3 {
					frac := (float64(suitDisc[su]) + 1.5) / denom
					w := 1.0 + p.RiverSuitFeedWeight*1.8*(1.0/3.0-frac) + p.RiverSuitFeedWeight*meldCoef*float64(suitMelds[su])
					b.OppSuitWeight[s][su] = clamp(w, 0.60, 1.40)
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
			if p.EnableZeroMeanRiverTenpai {
				// V5-H3: Strictly zero-mean (mCnt, dCnt)-conditioned river speed reading
				// calibrated directly to 1,600 live rounds (lateMidCuts>=2 raises win rate 1.6x..7.6x).
				w := p.RiverTenpaiWeight
				if w <= 0 {
					w = 0.85
				}
				if dCnt >= 4 && dCnt < 6 {
					if lateMidCuts >= 2 {
						riverSignal += 1.25 * w
					} else if lateMidCuts == 0 {
						riverSignal -= 0.12 * w
					}
				} else if dCnt >= 6 {
					if lateMidCuts >= 2 {
						riverSignal += 0.95 * w
					} else if lateMidCuts == 1 {
						riverSignal += 0.05 * w
					} else {
						riverSignal -= 0.65 * w
					}
					if earlyMidCuts >= 1 {
						riverSignal += 0.30 * w
					} else {
						riverSignal -= 0.18 * w
					}
				}
				if chiCnt >= MaxChiMelds && mCnt == 2 {
					riverSignal -= 0.40 * w
				}
				if gCnt >= 1 {
					riverSignal += 0.40 * w
				}
				riverSignal = clamp(riverSignal, -1.6, 2.0)
			} else if p.EnableRiverReading && p.RiverTenpaiWeight > 0 {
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
			if p.EnableCondWhiteCircle && dCnt <= 2 && mCnt == 0 && oppBaiDiscards[s] == 1 && earlyRiver(v, s, dCnt) {
				// Symmetric prior over a real piao and an ordinary early white discard.
				// The ordinary component's 1% hazard and 1.25 fan are hypotheses.
				const q, normal = 0.5, 0.01
				eventCost := q*lam*fan + (1-q)*normal*1.25
				lam = q*lam + (1-q)*normal
				lamF, fan = lam, eventCost/lam
			}
			nhActivePiao[s] = true
			nhCondWin[s] = 0.25
			nhHazScale[s] = 1.0
			nhProgShift[s] = 10.2
			nhProgTemp[s] = 2.7
			nhBaseEffProg[s] = float64(dCnt) + 2.75*float64(mCnt) + 1.1*perOppJokers + riverSignal
			nhMCnt[s] = mCnt
			nhDCnt[s] = dCnt
		} else if p.EnableExactMeld4Belief && mCnt >= 4 {
			lam, fan = bare.risk(v.Config.YouCaiBiKao, v.LiveWall())
			// Forced tsumogiri cannot break an existing wait. A double-white
			// draw can still legally piao while discarding the just-drawn white.
			lamF = lam
			nhBare[s] = true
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
			if p.CalibrateLive240Hazard {
				// V6-D: Fitted directly to 240 live tables (1,920 rounds) fast daytime pool:
				// m=0: d3-5=0.90%, d6-8=3.79%, d9-11=7.34%
				// m=1: d3-5=2.20%, d6-8=6.59%, d9-11=9.86%
				// m=2: d3-5=4.35%, d6-8=8.31%, d9-11=11.10%
				// m=3: d3-5=6.38%, d6-8=14.38%, d9-11=19.20%
				progShift = 9.4
				if p.LiveHazProgShift > 0 {
					progShift = p.LiveHazProgShift
				}
				meldProgWeight = 2.90
				progTemp = 2.5
			} else if p.UseEmpiricalLiveHazard {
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
			if p.CalibrateLive240Hazard {
				baseCond := 0.105
				if mCnt == 1 {
					baseCond = 0.120
				} else if mCnt == 2 {
					baseCond = 0.145
				} else if mCnt >= 3 {
					baseCond = 0.210
				}
				condWin = (1.0-pBaotouGivenTenpai)*baseCond + pBaotouGivenTenpai*0.85
			} else if p.UseEmpiricalLiveHazard {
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
			nhBaseEffProg[s] = effProg
			nhProgShift[s] = progShift
			nhProgTemp[s] = progTemp
			nhCondWin[s] = condWin
			nhHazScale[s] = hazScale
			nhMCnt[s] = mCnt
			nhDCnt[s] = dCnt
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
			ordinary := !v.CatchPlay && oppBaiDiscards[s] == 0
			historical, closed := 1.0+0.45*float64(gCnt), .20
			fan = (fanBase + fanPerJ*perOppJokers) * historical
			if ordinary && (p.DisableHistoricalGangFanTax || (mCnt < 4 && p.CalibrateLive50Fan)) {
				legacy := fan
				if p.CalibrateLive50Fan && mCnt < 4 {
					fanBase, fanPerJ, closed = 1.05, .52, .12
				}
				if p.DisableHistoricalGangFanTax {
					historical = 1
				}
				fan = (fanBase + fanPerJ*perOppJokers) * historical
				b.oppFrozenFanDelta[s] = legacy - fan
				if mCnt == 0 {
					b.oppFrozenFanDelta[s] += .20 - closed
				}
			}
			if mCnt == 0 {
				fan += closed // closed hand can hit Qidui (x2+)
				if p.EnableRiverReading && !p.ZeroMeanRiver && dCnt >= 7 && lateMidCuts >= 2 {
					fan += 0.18 // closed hand cutting middle tiles late carries elevated Qidui/Baotou threat
				}
			}
			if oppBaiDiscards[s] > 0 {
				// Previously piao'd; still likely dangerous.
				lam = math.Max(lam, 0.25)
				fan = math.Max(fan, 2.5)
			}
			if ordinary && mCnt < 4 && p.CalibrateLive50Hazard {
				// A candidate empirical *collection* model for ordinary draws,
				// not a rule or a recalibration of prospective frozen draws.
				nhLive50[s] = true
				nhBaseEffProg[s] = float64(dCnt) + 2.20*float64(mCnt) + 1.1*perOppJokers + riverSignal
				nhProgShift[s], nhProgTemp[s] = 9.8, 2.35
				nhCondWin[s] = (1-pBaotouGivenTenpai)*[4]float64{.108, .102, .102, .112}[mCnt] + pBaotouGivenTenpai*.78
				tp := 1 / (1 + math.Exp(-(nhBaseEffProg[s]-9.8)/2.35))
				if mCnt == 3 {
					tp = math.Max(tp, math.Min(.88, .45+.035*float64(dCnt)))
				}
				lam = clamp(tp*nhCondWin[s]*hazScale, .002, .32)
			}
		}

		b.OppLambda[s] = lam
		b.OppFrozenLambda[s] = lamF
		b.OppExpFan[s] = fan

		lossCost := b.opponentWinCost(v, s, fan, true)
		frozenCost := lossCost + b.LossMult[s]*b.oppFrozenFanDelta[s]
		nhLossCost[s] = lossCost
		if nhBare[s] {
			// OppLambda asks about this seat's next draw. A full rotation also
			// consumes the earlier seats' tiles before testing a return for piao.
			lam, fan = b.bare.at((v.Seat+1)&3, s, v.LiveWall())
			lamF = lam
			lossCost = b.opponentWinCost(v, s, fan, true)
			frozenCost = lossCost
		}
		if ordered {
			b.OppLossTurn += b.SurvTurn * lam * lossCost
			b.OppLossFrozen += b.SurvFrozen * lamF * frozenCost
		} else {
			b.OppLossTurn += lam * lossCost
			b.OppLossFrozen += lamF * frozenCost
		}
		b.SurvTurn *= (1.0 - lam)
		b.SurvFrozen *= (1.0 - lamF)
	}

	// V5-N5: Mahjong river-mobility reading — 上家 suit-dumping raises our Chi availability;
	// 3-opponent suit/honor dumping raises our Peng availability (strictly zero-mean centered!).
	if p.EnableRiverMobility {
		leftSeat := (v.Seat + 3) % 4
		var suitDiscSeat [4][4]int
		var suitedTot [4]int
		for s := range 4 {
			if s == v.Seat {
				continue
			}
			for _, dt := range v.Discards[s] {
				if dt >= 0 && int(dt) < NumTileTypes {
					su := dt.Suit()
					suitDiscSeat[s][su]++
					if su < 3 {
						suitedTot[s]++
					}
				}
			}
		}
		// Left opponent (上家) Chi mobility per suited suit:
		lDen := float64(suitedTot[leftSeat]) + 4.5
		for su := range 3 {
			frac := (float64(suitDiscSeat[leftSeat][su]) + 1.5) / lDen
			b.LeftSuitMob[su] = clamp(1.0+0.85*(frac-1.0/3.0), 0.72, 1.35)
		}
		// All 3 opponents Peng mobility per suited suit & honors:
		var totSuit [3]int
		totSuitedAll := 0
		totHonorAll := 0
		for s := range 4 {
			if s == v.Seat {
				continue
			}
			for su := range 3 {
				totSuit[su] += suitDiscSeat[s][su]
			}
			totSuitedAll += suitedTot[s]
			totHonorAll += suitDiscSeat[s][3]
		}
		tDen := float64(totSuitedAll) + 9.0
		for su := range 3 {
			frac := (float64(totSuit[su]) + 3.0) / tDen
			b.TableSuitMob[su] = clamp(1.0+0.75*(frac-1.0/3.0), 0.78, 1.28)
		}
		if totalOppDiscards >= 6 {
			hRate := float64(totHonorAll) / float64(totalOppDiscards)
			b.TableSuitMob[3] = clamp(1.0+0.60*(hRate-0.22), 0.82, 1.22)
		}
	}

	// V5-H5: Precompute time-inhomogeneous future hazard schedule SurvFuture[k], OppLossFuture[k]
	// so Markov chains integrate realistic rising mid/late-game opponent danger instead of freezing Turn-3 hazard.
	slope := p.NonHomogSlope
	if slope <= 0 {
		slope = 1.15
	}
	futureSeat := func(s, k, live int) (lamK, cost float64) {
		if nhBare[s] {
			var fan float64
			lamK, fan = b.bare.at((v.Seat+1)&3, s, live)
			return lamK, b.opponentWinCost(v, s, fan, true)
		}
		if k == 0 {
			return b.OppLambda[s], nhLossCost[s]
		}
		advance := float64(k) * slope
		effK := nhBaseEffProg[s] + advance
		pTPk := 1.0 / (1.0 + math.Exp(-(effK-nhProgShift[s])/nhProgTemp[s]))
		if nhMCnt[s] >= 4 {
			pTPk = math.Max(pTPk, .80)
		} else if nhMCnt[s] == 3 {
			if nhLive50[s] {
				pTPk = math.Max(pTPk, math.Min(.88, .45+.035*(float64(nhDCnt[s])+advance)))
			} else {
				pTPk = math.Max(pTPk, math.Min(.88, .40+.040*float64(nhDCnt[s]+k)))
			}
		}
		lamK = clamp(pTPk*nhCondWin[s]*nhHazScale[s], .002, .32)
		if oppBaiDiscards[s] > 0 || nhActivePiao[s] {
			lamK = math.Max(lamK, .25)
		}
		return lamK, nhLossCost[s]
	}
	if p.EnableNonHomogeneousHazard {
		b.HasFutureHazard = true
		b.SurvFuture[0] = b.SurvTurn
		b.OppLossFuture[0] = b.OppLossTurn
		for k := 1; k < len(b.SurvFuture); k++ {
			survK := 1.0
			lossK := 0.0
			for i := range 4 {
				s := i
				if ordered {
					s = (v.Seat + i) % 4
				}
				if s == v.Seat {
					continue
				}
				lamK, cost := futureSeat(s, k, v.LiveWall()-4*k)
				if ordered {
					lossK += survK * lamK * cost
				} else {
					lossK += lamK * cost
				}
				survK *= (1.0 - lamK)
			}
			b.SurvFuture[k] = survK
			b.OppLossFuture[k] = lossK
		}
	}
	if b.bare != nil {
		for mode := 0; mode <= 2; mode++ {
			if mode == 2 && !b.HasFutureHazard {
				break
			}
			for w := 4; w <= 6; w++ {
				sv, ls := 1., 0.
				k := 0
				if mode == 2 {
					k = min(19, max(0, (v.LiveWall()-w)/4))
				}
				for i := range 4 {
					s := i
					if ordered {
						s = (v.Seat + i) & 3
					}
					if s == v.Seat {
						continue
					}
					lam, cost := futureSeat(s, k, w)
					// Other seats retain the original independent hazard assumption.
					if mode == 1 && !nhBare[s] {
						lam = b.OppFrozenLambda[s]
						cost = nhLossCost[s] + b.LossMult[s]*b.oppFrozenFanDelta[s]
					}
					if ordered {
						ls += sv * lam * cost
					} else {
						ls += lam * cost
					}
					sv *= 1 - lam
				}
				b.bare.edge[mode][w-4] = turnEstimate{sv, ls}
			}
		}
	}

	return b
}

type meld4Posterior struct {
	held, wall, otherPerSlot           float64 // white marginals: one bare seat, one wall slot, one ordinary hand slot
	doubleWhite, plainWhite, plainPair float64 // disjoint joint draw events
}

// meld4Stock distributes the at most four physical whites over labeled slots.
// One ordinary hand slot has V7 retention odds (H+D)/H against a wall slot;
// the fourth-meld selection likelihood ratio of 16 is a hypothesis, not a rule.
func meld4Stock(rem *Counts, wall, hand, discards, singles int) (p meld4Posterior) {
	if hand < singles || singles <= 0 || wall <= 0 {
		return
	}
	other, j := hand-singles, int(rem[TileBai])
	rho := float64(hand+discards) / float64(hand)
	z, sameColor := 0.0, 0.0
	pwBare := 1.0
	for a := 0; a <= min(singles, j); a++ {
		pref := chooseStock(singles, a) * pwBare
		pwOther := 1.0
		for b := 0; b <= min(other, j-a); b++ {
			c := j - a - b
			w := pref * chooseStock(other, b) * pwOther * chooseStock(wall, c)
			z += w
			x, y := float64(a)/float64(singles), float64(c)/float64(wall)
			p.held += w * x
			p.wall += w * y
			p.otherPerSlot += w * float64(b)
			p.doubleWhite += w * x * y
			p.plainWhite += w * (1 - x) * y
			sameColor += w * (1 - x) * (1 - y)
			pwOther *= rho
		}
		pwBare *= 16 * rho
	}
	if z == 0 {
		return meld4Posterior{}
	}
	p.held /= z
	p.wall /= z
	p.doubleWhite /= z
	p.plainWhite /= z
	if other > 0 {
		p.otherPerSlot /= z * float64(other)
	}
	n, pairs := 0, 0
	for t := range TileBai {
		r := int(rem[t])
		n += r
		pairs += r * (r - 1)
	}
	if n >= 2 {
		p.plainPair = sameColor / z * float64(pairs) / float64(n*(n-1))
	}
	return
}

func (p meld4Posterior) risk(ycbk bool, liveBeforeDraw int) (lambda, fan float64) {
	if liveBeforeDraw <= 0 {
		return 0, 0
	}
	bt := p.held
	if liveBeforeDraw-1 >= 4 {
		// With exactly one tile held, only Bai+Bai can discard Bai and remain
		// baotou. Test the spec's 90% collection hypothesis only on that event.
		bt -= .10 * p.doubleWhite
	}
	plain := p.plainPair
	// An ordinary pair completed by a drawn white has no chain/baotou exemption.
	if !ycbk {
		plain += p.plainWhite
	}
	lambda = bt + plain
	if lambda > 0 {
		fan = (2*bt + plain) / lambda
	}
	return
}

func (b *TableBelief) opponentDrawRisk(first, s, live int, frozen bool) (lam, fan float64) {
	if b.bare != nil && b.bare.mask&(1<<s) != 0 {
		return b.bare.at(first, s, live)
	}
	if frozen {
		return b.OppFrozenLambda[s], b.OppExpFan[s] + b.oppFrozenFanDelta[s]
	}
	return b.OppLambda[s], b.OppExpFan[s]
}

// Claimed tiles leave the river, but are still public evidence of a previous discard.
func earlyRiver(v *GameView, seat, discards int) bool {
	for o, melds := range v.Melds {
		if o == seat {
			continue
		}
		for _, m := range melds {
			if int(m.FromSeat) == seat && m.Kind != MeldAnGang {
				discards++
			}
		}
	}
	return discards <= 2
}

// The old tail evaluator omitted the clockwise nondealer bonus. Preserve it only
// in frozen modes; the ordered-risk model uses the same payout on every horizon.
func (b *TableBelief) opponentWinCost(v *GameView, o int, fan float64, fullRotation bool) float64 {
	loss := b.LossMult[o] * fan
	switch {
	case b.params.UseExactDealerPotential:
		return loss
	case v.Seat == v.Dealer:
		return loss + b.DealerKeepBonus
	case b.params.ExactWinnerDealerBonus:
		return loss + .33*b.DealerKeepBonus
	case o == v.Dealer:
		return loss + .5*b.DealerKeepBonus
	case !fullRotation:
		return loss
	case (v.Dealer+1)%4 == v.Seat:
		return loss - .65*b.DealerKeepBonus
	default:
		return loss - .20*b.DealerKeepBonus
	}
}

// WinUtility returns the expected utility of winning immediately with fan.
func (b *TableBelief) WinUtility(v *GameView, fan int) float64 {
	u := b.WinMult * float64(fan)
	if b.params.UseExactDealerPotential || b.params.ExactWinnerDealerBonus {
		// V6-0: Whoever wins becomes next dealer (谁胡谁坐庄) -> full DealerKeepBonus for ALL seats!
		u += b.DealerKeepBonus
	} else if v.Seat == v.Dealer {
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
		lam, fan := b.opponentDrawRisk((v.Seat+1)&3, o, remOppDraws, frozen)
		lossCost := b.opponentWinCost(v, o, fan, b.params.EnableExactCompetingRisk)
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
		if v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != o &&
			!(b.params.EnableExactBreakCircleFeed && v.GodDiscarderSeat == v.Seat) {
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
		if b.params.ExpandDynamicDefenseToDealer && o == v.Dealer && selfDefenseMult > 1.0 && (mCnt >= 2 || b.OppLateMidCuts[o] >= 2) {
			meldEagerness *= 1.25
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
			sujiKabe := b.params.EnableSujiKabeReading || b.params.EnableCenteredSujiKabe
			if b.OppDiscardedTile[o][d] {
				if sujiKabe {
					pPeng *= 0.04 // 1,600-round empirical: 0.03% vs 3.25% (~108x drop)
				} else {
					pPeng *= 0.15
				}
			} else if (b.params.EnablePassedTileBayes || b.params.EnablePassedTileFeedOnly) && b.OtherPassedAge[o][d] >= 0 {
				// 1,600-round empirical: passed tile drops peng rate from 11.45% to 0.45%..1.23%!
				age := b.OtherPassedAge[o][d]
				if age <= 1 {
					pPeng *= 0.12
				} else if age <= 3 {
					pPeng *= 0.22
				} else {
					pPeng *= 0.30
				}
			}
			if sujiKabe && d.IsSuited() {
				rk := d.Rank()
				adj1Early := (rk >= 1 && b.OppDiscardedEarly[o][d-1]) || (rk <= 7 && b.OppDiscardedEarly[o][d+1])
				adj1 := (rk >= 1 && b.OppDiscardedTile[o][d-1]) || (rk <= 7 && b.OppDiscardedTile[o][d+1])
				adj2 := (rk >= 2 && b.OppDiscardedTile[o][d-2]) || (rk <= 6 && b.OppDiscardedTile[o][d+2])
				if adj1Early {
					pPeng *= 0.55
				} else if adj1 {
					pPeng *= 0.62 // 1,600-round empirical: -47.7%
				} else if adj2 {
					pPeng *= 0.85 // 1,600-round empirical: -17.2%
				} else if b.params.EnableCenteredSujiKabe && !b.OppDiscardedTile[o][d] && rk >= 2 && rk <= 6 && rd >= 2 {
					pPeng *= 1.22 // mean-preserving uplift on fresh uncut middle tiles (3..7)
				}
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
			checkPair := func(t1, t2, suji Tile) {
				r1 := float64(b.Rem[t1])
				r2 := float64(b.Rem[t2])
				if r1 == 0 || r2 == 0 {
					return
				}
				p1 := 1.0 - math.Pow(math.Max(0, (U-h)/U), r1)
				p2 := 1.0 - math.Pow(math.Max(0, (U-h)/U), r2)
				pPair := p1 * p2
				if b.params.EnableSujiKabeReading || b.params.EnableCenteredSujiKabe {
					if b.OppDiscardedEarly[o][t1] || b.OppDiscardedEarly[o][t2] {
						pPair *= 0.14
					} else if b.OppDiscardedTile[o][t1] || b.OppDiscardedTile[o][t2] {
						pPair *= 0.20
					}
					if suji != NoTile && b.OppDiscardedTile[o][suji] {
						pPair *= 0.55 // classic Mahjong Suji (d±3): -50.6% empirical chi rate!
					}
				} else if b.OppDiscardedTile[o][t1] || b.OppDiscardedTile[o][t2] {
					pPair *= 0.25
				}
				pNoChi *= (1.0 - pPair)
			}
			if rank >= 2 {
				suji := NoTile
				if rank >= 3 {
					suji = d - 3
				}
				checkPair(d-2, d-1, suji)
			}
			if rank >= 1 && rank <= 7 {
				checkPair(d-1, d+1, NoTile)
			}
			if rank <= 6 {
				suji := NoTile
				if rank <= 5 {
					suji = d + 3
				}
				checkPair(d+1, d+2, suji)
			}
			pChi := 1.0 - pNoChi
			if b.OppDiscardedTile[o][d] {
				if b.params.EnableSujiKabeReading || b.params.EnableCenteredSujiKabe {
					pChi *= 0.08 // 1,600-round empirical: 0.41% vs 14.42% (35x drop)
				} else {
					pChi *= 0.25
				}
			} else if b.params.EnableCenteredSujiKabe && rank >= 2 && rank <= 6 && rd >= 2 {
				hasNearCut := (rank >= 1 && b.OppDiscardedTile[o][d-1]) || (rank <= 7 && b.OppDiscardedTile[o][d+1]) ||
					(rank >= 3 && b.OppDiscardedTile[o][d-3]) || (rank <= 5 && b.OppDiscardedTile[o][d+3])
				if !hasNearCut {
					pChi *= 1.20 // mean-preserving uplift on fresh uncut middle tiles for 下家 chi
				}
			} else if b.params.EnablePassedTileBayes || b.params.EnablePassedTileFeedOnly {
				if b.SelfPassedAge[d] >= 0 {
					// Own-river passed tile directly tested nextSeat's chi (11.34% -> 2.09%..3.01%)!
					if b.SelfPassedAge[d] <= 2 {
						pChi *= 0.25
					} else {
						pChi *= 0.38
					}
				} else if b.GlobalPassedAge[d] >= 0 {
					pChi *= 0.72
				}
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
