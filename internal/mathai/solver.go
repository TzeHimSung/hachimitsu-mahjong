package mathai

import "math"

// Pure-mathematical V8 solver calibration constants.
const (
	piaoBaseMargin    = 1.04
	piaoLateMargin    = 1.16
	piaoTrailMargin   = 0.99
	piaoFan8Tax       = 0.14
	pengCallMargin    = 0.15
	chiCallMargin     = 0.20
	v1MeldScale       = 0.55
	defenseFeedScale  = 1.8
	tenpaiMeldBTScale = 0.65
	qiduiRateScale    = 0.65
)

// MathSolver implements the pure-mathematical (zero-ML) V8 Bellman DP +
// Optimal Stopping solver for Hangzhou Mahjong.
//
// Core mathematical architecture:
//   - V0(H13, w): unified, monotonic base continuation value function:
//   - Baotou  -> exact closed-form Baotou value (evalBaotouFast) / recursive stopping (evalBaotou13)
//   - 0-shan  -> exact finite-horizon absorbing Markov chain (evalTenpai13) with S2 meld-BT & S6 wait-switch
//   - sh >= 1 -> 4-branch absorbing Markov chain (Std, Std-BT, Qidui, Qidui-BT)
//   - V1(H13, w) = T(V0): exact 1-step Bellman backup over unseen wall draws (+ S1 meld calls)
//     with branch-wise draw improvements (A1) up to shanten 3.
//   - V2(H13, w) = T(V1): exact depth-matched 2-step Bellman contraction on close shanten-2 discards.
//   - Response windows compare Pass (T_draw with sh=2 pass V1, E) against Peng/Chi/Ming-Gang
//     and same-belief ready post-claim gangs (W3) at matched Bellman depth.
type MathSolver struct {
	// postGangSource carries verified wire discard-source evidence for
	// response-window post-claim gang evaluation: 0 = trust view.LastDiscardSeat,
	// -1 = unproved (forbid post-claim gang), 1..4 = verified seat+1.
	postGangSource int8
}

// NewMathSolver returns a pure-mathematical V8 Hangzhou Mahjong solver.
func NewMathSolver() *MathSolver {
	return &MathSolver{}
}

// Decide chooses the mathematically optimal legal Action for the given GameView.
func (s *MathSolver) Decide(v *GameView) Action {
	b := BuildBelief(v)
	switch v.Phase {
	case "draw":
		return s.decideDraw(v, &b)
	case "response_peng":
		return s.decideResponsePeng(v, &b)
	case "response_chi":
		return s.decideResponseChi(v, &b)
	default:
		return Action{Kind: ActPass}
	}
}

// decideDraw evaluates all legal actions on our turn:
//   - hu (if legal)
//   - an-gang / bu-gang (if liveWall > 0; post-meld gang also allowed; an-gang allowed when restricted)
//   - discard(d) including 财飘 (piao) and 弃胡改爆头 (baotou upgrade)
func (s *MathSolver) decideDraw(v *GameView, b *TableBelief) Action {
	return s.decideDrawWithEV(v, b, nil)
}

func (s *MathSolver) decideDrawWithEV(v *GameView, b *TableBelief, evOut *ActionEVResult) Action {
	openMelds := len(v.Melds[v.Seat])
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	liveWall := v.LiveWall()
	restricted := v.Restricted()

	bestAct := Action{Kind: ActDiscard, Tile: fallbackDiscard(v)}
	bestVal := math.Inf(-1)

	// 1. Evaluate immediate Hu (only legal when we actually drew a tile).
	canHu := false
	var huRes HuResult
	if v.DrawnTile != NoTile {
		hand13 := v.Hand
		hand13[v.DrawnTile]--
		huRes = EvaluateHu(&hand13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config)
		if huRes.CanHu {
			canHu = true
			huVal := b.WinUtility(v, huRes.Fan)
			if evOut != nil {
				evOut.HuEV = huVal
				evOut.HuSet = true
			}
			if huVal > bestVal {
				bestVal = huVal
				bestAct = Action{Kind: ActHu}
			}
		}
	}

	// 2. Evaluate legal An-Gangs and Bu-Gangs (including post-claim discard turn).
	postMeld := v.DrawnTile == NoTile && openMelds > 0 &&
		v.Hand.Total() == 14-3*openMelds &&
		(v.Melds[v.Seat][openMelds-1].Kind == MeldChi || v.Melds[v.Seat][openMelds-1].Kind == MeldPeng)
	if liveWall > 0 && (v.DrawnTile != NoTile || postMeld) {
		for _, gTile := range LegalAnGangs(&v.Hand) {
			val := s.evalGang(v, b, gTile, true, false)
			if evOut != nil && gTile >= 0 && gTile < TileBai {
				evOut.SelfGangEV[gTile] = val
				evOut.SelfGangSet[gTile] = true
			}
			if val > bestVal {
				bestVal = val
				bestAct = Action{Kind: ActAnGang, Tile: gTile}
			}
		}
		if !restricted {
			for _, gTile := range LegalBuGangs(&v.Hand, v.Melds[v.Seat]) {
				val := s.evalGang(v, b, gTile, false, false)
				if evOut != nil && gTile >= 0 && gTile < TileBai {
					evOut.SelfGangEV[gTile] = val
					evOut.SelfGangSet[gTile] = true
				}
				if val > bestVal {
					bestVal = val
					bestAct = Action{Kind: ActBuGang, Tile: gTile}
				}
			}
		}
	}

	// 3. Evaluate legal discards.
	if restricted {
		if v.DrawnTile != NoTile {
			d := v.DrawnTile
			val, _ := s.evalDiscardEVDetailed(v, b, d, openMelds, chiUsed, liveWall, canHu, huRes, false, 1.0)
			if evOut != nil && d >= 0 && int(d) < NumTileTypes {
				evOut.DiscardEV[d] = val
				evOut.DiscardSet[d] = true
			}
			if val > bestVal {
				bestVal = val
				bestAct = Action{Kind: ActDiscard, Tile: d}
			}
		}
		return bestAct
	}

	// Pre-scan candidate discards for lossless V1 pruning, dynamic defense, and exact V2(sh=2).
	var candEval [TileBai]Hand13Eval
	var candV1 [TileBai]float64
	var candFeed [TileBai]float64
	var candPruned [TileBai]bool
	bestStdSh, bestBTSh, bestQSh, bestQBTSh, bestMinSh := 99, 99, 99, 99, 99
	if !canHu {
		ctx14 := NewHandSuitCtx(&v.Hand)
		for t := range TileBai {
			if v.Hand[t] == 0 {
				continue
			}
			ev := ctx14.EvalAfterDiscard(&v.Hand, Tile(t), openMelds)
			candEval[t] = ev
			if ev.StdShanten < bestStdSh {
				bestStdSh = ev.StdShanten
			}
			if ev.StdBTShanten < bestBTSh {
				bestBTSh = ev.StdBTShanten
			}
			if ev.QiduiShanten < bestQSh {
				bestQSh = ev.QiduiShanten
			}
			if ev.QiduiBTShan < bestQBTSh {
				bestQBTSh = ev.QiduiBTShan
			}
			if ev.MinShanten < bestMinSh {
				bestMinSh = ev.MinShanten
			}
		}
	}

	// Self-win-probability-weighted meld-denial defense multiplier.
	selfDefMult := 1.0
	if !canHu {
		if bestMinSh == 0 || bestBTSh == 0 || v.Hand[TileBai] >= 2 {
			selfDefMult = 0.85
		} else if bestMinSh >= 2 && v.Hand[TileBai] == 0 {
			oppDisc := 0
			for o := range 4 {
				if o != v.Seat {
					oppDisc += len(v.Discards[o])
				}
			}
			prog := clamp(float64(oppDisc)/36.0, 0.25, 1.0)
			selfDefMult = 1.0 + defenseFeedScale*prog
		} else if v.Seat != v.Dealer &&
			(len(v.Melds[v.Dealer]) >= 2 || b.OppLateMidCuts[v.Dealer] >= 2) &&
			((v.Hand[TileBai] == 0 && bestMinSh >= 1) || (v.Hand[TileBai] == 1 && bestMinSh >= 3)) {
			selfDefMult = 1.35
		}
	}

	bestDiscVal := math.Inf(-1)
	for t := range NumTileTypes {
		if v.Hand[t] == 0 {
			continue
		}
		d := Tile(t)
		skipV1 := false
		if !canHu && t < TileBai && bestStdSh >= 1 {
			ev := candEval[t]
			worseStd := ev.StdShanten > bestStdSh && ev.StdBTShanten > bestBTSh
			worseQ := openMelds > 0 || (ev.QiduiShanten > bestQSh && ev.QiduiBTShan > bestQBTSh)
			if worseStd && worseQ {
				skipV1 = true
			}
		}
		val, feed := s.evalDiscardEVDetailed(v, b, d, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, selfDefMult)
		if evOut != nil {
			evOut.DiscardEV[t] = val
			evOut.DiscardSet[t] = true
		}
		if t < TileBai {
			candV1[t] = val
			candFeed[t] = feed
			candPruned[t] = skipV1
			if val > bestDiscVal {
				bestDiscVal = val
			}
		}
		if val > bestVal {
			bestVal = val
			bestAct = Action{Kind: ActDiscard, Tile: d}
		}
	}

	// Exact Depth-2 Bellman contraction V2 = T(evalV1) on close shanten==2 discards.
	qiduiDom := openMelds == 0 && bestQSh <= 2
	if bestMinSh == 2 && !canHu && !qiduiDom && bestAct.Kind == ActDiscard && bestAct.Tile < TileBai && candEval[bestAct.Tile].MinShanten == 2 {
		margin := 1.5 * float64(max(v.Config.BaseScore, 1))
		var closeTiles [TileBai]int
		nClose := 0
		for t := range TileBai {
			if v.Hand[t] == 0 || candPruned[t] || candEval[t].MinShanten != 2 {
				continue
			}
			if candV1[t] >= bestDiscVal-margin {
				closeTiles[nClose] = t
				nClose++
			}
		}
		if nClose >= 2 {
			for i := 1; i < nClose; i++ {
				key := closeTiles[i]
				j := i - 1
				for j >= 0 && candV1[closeTiles[j]] < candV1[key] {
					closeTiles[j+1] = closeTiles[j]
					j--
				}
				closeTiles[j+1] = key
			}
			k := min(nClose, 3)
			bestV2 := math.Inf(-1)
			bestV2Tile := bestAct.Tile
			var v2ExactVals [TileBai]float64
			for i := range k {
				t := closeTiles[i]
				h13 := v.Hand
				h13[t]--
				ev := candEval[t]
				v2 := s.evalExactV2Sh2(v, b, &h13, &ev, openMelds, chiUsed, liveWall) - candFeed[t]
				v2ExactVals[i] = v2
				if v2 > bestV2 {
					bestV2 = v2
					bestV2Tile = Tile(t)
				}
			}
			if evOut != nil {
				recordV2Overrides(evOut, closeTiles[:k], v2ExactVals[:k])
			}
			bestAct = Action{Kind: ActDiscard, Tile: bestV2Tile}
		}
	}

	return bestAct
}

func fallbackDiscard(v *GameView) Tile {
	if v.DrawnTile != NoTile && v.Hand[v.DrawnTile] > 0 {
		return v.DrawnTile
	}
	for t := range TileBai {
		if v.Hand[t] > 0 {
			return Tile(t)
		}
	}
	return TileBai
}

func (s *MathSolver) evalDiscardEVDetailed(v *GameView, b *TableBelief, d Tile, openMelds, chiUsed, liveWall int, canHu bool, huRes HuResult, skipV1 bool, selfDefMult float64) (float64, float64) {
	h13 := v.Hand
	h13[d]--

	// Case A: Discarding 白板 (TileBai).
	if d == TileBai {
		preBT := v.PreDrawBaotou || (v.CatchPlay && v.GodDiscarderSeat == v.Seat)
		if IsPiaoDiscard(&v.Hand, preBT, openMelds) {
			if liveWall < 4 {
				return b.EndgameLoss(v, liveWall, true), 0
			}
			piaoEV := s.evalBaotou13(v, b, &h13, openMelds, v.ChainCount+1, v.ChainPiao+1, liveWall, true, 2)
			if canHu {
				huVal := b.WinUtility(v, huRes.Fan)
				minMargin := piaoBaseMargin
				if liveWall < 28 {
					tLate := float64(28-liveWall) / 24.0
					minMargin += tLate * (piaoLateMargin - piaoBaseMargin)
				}
				if huRes.Fan >= 8 {
					minMargin += piaoFan8Tax
				}
				if b.RiskScale > 1.1 {
					minMargin = math.Min(minMargin, piaoTrailMargin)
				}
				if piaoEV < huVal*minMargin {
					return huVal - 1.0, 0
				}
			}
			return piaoEV, 0
		}
		// Never voluntarily discard a non-piao 白板 unless forced.
		return s.evalV0(v, b, &h13, openMelds, chiUsed, liveWall) - 25.0, 0
	}

	// Case B: Already winning — only consider declining Hu when discarding d immediately enters Baotou (弃胡改爆头).
	if canHu {
		e13 := EvaluateHand13(&h13, openMelds)
		if !e13.Baotou || liveWall < 4 {
			return math.Inf(-1), 0
		}
		btVal := s.evalBaotou13(v, b, &h13, openMelds, 0, 0, liveWall, false, 2)
		feed := b.FeedingPenaltyDynamic(v, d, selfDefMult)
		btVal -= feed
		return btVal, feed
	}

	// Case C: Normal discard via unified Bellman operator V1 = T(V0) (or fast V0 for strictly dominated discards).
	var val float64
	if skipV1 {
		val = s.evalV0(v, b, &h13, openMelds, chiUsed, liveWall)
	} else {
		val = s.evalV1(v, b, &h13, openMelds, chiUsed, liveWall)
	}
	feed := b.FeedingPenaltyDynamic(v, d, selfDefMult)
	val -= feed
	return val, feed
}

// evalGang computes exact expected value of an-gang / bu-gang over all 34
// immediate replacement draws (zero opponent turns, no 抢杠胡).
func (s *MathSolver) evalGang(v *GameView, b *TableBelief, gTile Tile, isAnGang, readyOnly bool) float64 {
	liveWall := v.LiveWall()
	if liveWall <= 0 {
		return math.Inf(-1)
	}

	hAfter := v.Hand
	newOpenMelds := len(v.Melds[v.Seat])
	if isAnGang {
		hAfter[gTile] -= 4
		newOpenMelds++
	} else {
		hAfter[gTile]--
	}

	eAfter := EvaluateHand13(&hAfter, newOpenMelds)
	if !eAfter.Baotou {
		if readyOnly && eAfter.MinShanten > 0 {
			return math.Inf(-1)
		}
		if isAnGang && len(v.Melds[v.Seat]) == 0 {
			qGuard := 1
			if eAfter.MinShanten > 0 {
				qGuard = 2
			}
			for d := range TileBai {
				if v.Hand[d] == 0 {
					continue
				}
				h13 := v.Hand
				h13[d]--
				if EvaluateHand13(&h13, 0).QiduiShanten <= qGuard {
					return math.Inf(-1)
				}
			}
		}
	}
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	value := s.gangReplacementEV(v, b, hAfter, eAfter, newOpenMelds, chiUsed, v.ChainCount+1, v.ChainPiao, true)
	if !eAfter.Baotou && eAfter.MinShanten > 0 {
		value -= 0.15 * float64(max(v.Config.BaseScore, 1))
	}
	return value
}

// gangReplacementEV averages optimal continuation over the immediate replacement draw.
// Only the immediate replacement draw inherits the gang chain; a declined win loses it.
func (s *MathSolver) gangReplacementEV(v *GameView, b *TableBelief, hAfter Counts, eAfter Hand13Eval, newOpenMelds, chiUsed, newChain, newPiao int, allowPiao bool) float64 {
	remWall := v.LiveWall() - 1
	ctxAfter := NewHandSuitCtx(&hAfter)
	if eAfter.Baotou {
		expVal, sumP := 0.0, 0.0
		for t := range NumTileTypes {
			pt := b.WallProb[t]
			if pt <= 0 || hAfter[t] >= 4 {
				continue
			}
			tt := Tile(t)
			huRes := ctxAfter.EvalHuAfterDraw(&hAfter, tt, newOpenMelds, newChain, newPiao, v.Config)
			val := b.WinUtility(v, huRes.Fan)
			if allowPiao && remWall >= 4 && (tt == TileBai || hAfter[TileBai] >= 2) {
				h14 := hAfter
				h14[tt]++
				if IsPiaoDiscard(&h14, true, newOpenMelds) {
					hP := h14
					hP[TileBai]--
					pVal := s.evalBaotouStock(v, b, &hP, newOpenMelds, newChain+1, newPiao+1, remWall, true, 1, whiteDraw(tt))
					if pVal > val {
						val = pVal
					}
				}
			}
			expVal += pt * val
			sumP += pt
		}
		if sumP > 0 {
			return expVal / sumP
		}
		return expVal
	}

	expVal, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hAfter[t] >= 4 {
			continue
		}
		tt := Tile(t)
		bestT := math.Inf(-1)
		huRes := ctxAfter.EvalHuAfterDraw(&hAfter, tt, newOpenMelds, newChain, newPiao, v.Config)
		if huRes.CanHu {
			bestT = b.WinUtility(v, huRes.Fan)
		}
		if !huRes.CanHu || huRes.Fan <= 2 {
			h14 := hAfter
			h14[tt]++
			if dv := s.bestDiscardV0(v, b, &h14, newOpenMelds, chiUsed, remWall); dv > bestT {
				bestT = dv
			}
		}
		expVal += pt * bestT
		sumP += pt
	}
	if sumP > 0 {
		expVal /= sumP
	}
	return expVal
}

// evalBaotou13 computes the exact recursive Bellman value of a 13-tile Baotou hand.
func (s *MathSolver) evalBaotou13(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chainCount, chainPiao, liveWall int, frozen bool, depth int) float64 {
	return s.evalBaotouStock(v, b, hand13, openMelds, chainCount, chainPiao, liveWall, frozen, depth, 0)
}

func whiteDraw(t Tile) int {
	if t == TileBai {
		return 1
	}
	return 0
}

func (s *MathSolver) evalBaotouStock(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chainCount, chainPiao, liveWall int, frozen bool, depth, usedBai int) float64 {
	if liveWall < 4 {
		return b.EndgameLoss(v, liveWall, frozen)
	}
	surv, oppLoss := b.TurnRisk(frozen)

	nextWall := liveWall - 4
	expDrawVal, sumP := 0.0, 0.0
	ctx13 := NewHandSuitCtx(hand13)

	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if t == TileBai {
			r := int(b.Rem[TileBai])
			if r <= usedBai {
				continue
			}
			if usedBai > 0 {
				pt *= float64(r-usedBai) / float64(r)
			}
		}
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		tt := Tile(t)
		huRes := ctx13.EvalHuAfterDraw(hand13, tt, openMelds, chainCount, chainPiao, v.Config)
		val := b.WinUtility(v, huRes.Fan)

		// Zero-risk Gang-Bao opportunity on drawing 4th copy of a triplet.
		if nextWall > 0 && tt != TileBai && hand13[tt] == 3 {
			hG := *hand13
			hG[tt] -= 3
			if EvaluateHand13(&hG, openMelds+1).StdBaotou {
				stdFan := (1 << (chainCount + 1)) * 2
				if int(hG[TileBai])+chainPiao == 4 {
					stdFan *= 2
				}
				if gVal := b.WinUtility(v, stdFan); gVal > val {
					val = gVal
				}
			}
		}

		// Recursive 财飘 opportunity with physical white-tile stock depletion.
		if depth > 0 && nextWall >= 4 && (tt == TileBai || hand13[TileBai] >= 2) {
			h14 := *hand13
			h14[tt]++
			if IsPiaoDiscard(&h14, true, openMelds) {
				hP := h14
				hP[TileBai]--
				pVal := s.evalBaotouStock(v, b, &hP, openMelds, chainCount+1, chainPiao+1, nextWall, true, depth-1, usedBai+whiteDraw(tt))
				if pVal > val {
					val = pVal
				}
			}
		}

		expDrawVal += pt * val
		sumP += pt
	}
	if sumP > 0 {
		expDrawVal /= sumP
	}
	return surv*expDrawVal - oppLoss
}

// evalTenpai13 computes the exact finite-horizon absorbing Markov chain value of a
// 0-shanten (non-Baotou) hand, including exact fan per draw, S2 meld-to-Baotou,
// and S6 exact wait-switching upgrades.
func (s *MathSolver) evalTenpai13(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int, checkUpgrade bool) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}

	pWin, sumWinVal := 0.0, 0.0
	sumWinValTake := 0.0
	pUp, sumUpVal := 0.0, 0.0
	canUpgradeBT := checkUpgrade && e.MinBTShanten == 1 && T >= 2
	midWall := max(4, liveWall-4*min(T-1, 2))
	sumP := 0.0
	ctx13 := NewHandSuitCtx(hand13)

	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		huRes := ctx13.EvalHuAfterDraw(hand13, tt, openMelds, 0, 0, v.Config)
		if huRes.CanHu {
			wVal := b.WinUtility(v, huRes.Fan)
			sumWinValTake += pt * wVal
			if checkUpgrade && liveWall >= 8 && (hand13[TileBai] > 0 || tt == TileBai) {
				if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok && btVal > wVal {
					wVal = btVal
				}
			}
			pWin += pt
			sumWinVal += pt * wVal
		} else if canUpgradeBT && (tt == TileBai || isTileRelevant(hand13, tt)) {
			if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok {
				pUp += pt
				sumUpVal += pt * btVal
			}
		}
	}
	if sumP > 0 && sumP < 0.999 {
		inv := 1.0 / sumP
		pWin *= inv
		sumWinVal *= inv
		sumWinValTake *= inv
		pUp *= inv
		sumUpVal *= inv
	}

	pTake := pWin // Last personal draw cannot spend a future draw on a wait switch.
	// S2: Opponent discard peng/chi directly into Baotou from 0-shanten.
	if canUpgradeBT && hand13[TileBai] > 0 {
		for t := range TileBai {
			if b.Rem[t] == 0 {
				continue
			}
			tt := Tile(t)
			pt := b.WallProb[t]
			if pt <= 0 {
				continue
			}
			mob := discardMobility(tt)
			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				if btVal, ok := s.bestBaotouDiscardFrom14(v, b, &hPeng, openMelds+1, midWall); ok {
					pM := math.Min(0.24, 3.0*pt*mob*tenpaiMeldBTScale)
					pUp += pM
					sumUpVal += pM * btVal
				}
			}
			if chiUsed < MaxChiMelds && HasChiOption(hand13, tt) {
				if btVal, ok := s.bestChiBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok {
					pM := math.Min(0.12, pt*mob*tenpaiMeldBTScale)
					pUp += pM
					sumUpVal += pM * btVal
				}
			}
		}
	}

	// S6: Exact 1-step wait-expansion check for narrow non-Baotou tenpai waits.
	if checkUpgrade && pWin < 0.095 && T >= 3 {
		curStatic := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, midWall, false)
		for t := range TileBai {
			pt := b.WallProb[t]
			if pt <= 0 || hand13[t] >= 4 || !isTileRelevant(hand13, Tile(t)) {
				continue
			}
			tt := Tile(t)
			if ctx13.EvalHuAfterDraw(hand13, tt, openMelds, 0, 0, v.Config).CanHu {
				continue
			}
			if canUpgradeBT {
				if _, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok {
					continue
				}
			}
			bestSwitch := s.bestStaticWaitSwitch(v, b, hand13, &ctx13, tt, openMelds, chiUsed, midWall, curStatic)
			if bestSwitch > curStatic+0.5 {
				pUp += pt
				sumUpVal += pt * bestSwitch
			}
		}
	}

	// Normalize combined exit probability so pWin + pUp never exceeds 0.98.
	pExit := pWin + pUp
	if pExit > 0.98 {
		sc := 0.98 / pExit
		pExit = 0.98
		sumWinVal *= sc
		sumUpVal *= sc
	}

	val := 0.0
	reach := 1.0
	surv, oppLoss := b.SurvTurn, b.OppLossTurn
	for k := 1; k <= T; k++ {
		if k < T {
			val += reach * (surv*(sumWinVal+sumUpVal) - oppLoss)
			reach *= surv * (1.0 - pExit)
		} else {
			val += reach * (surv*sumWinValTake - oppLoss)
			reach *= surv * (1 - pTake)
		}
	}
	val += reach * b.EndgameLoss(v, liveWall-4*T, false)
	return val
}

func (s *MathSolver) bestStaticWaitSwitch(v *GameView, b *TableBelief, h *Counts, ctx *HandSuitCtx, t Tile, open, chi, wall int, best float64) float64 {
	h14 := *h
	h14[t]++
	c14 := ctx.WithTileAdded(h, t)
	for d := range TileBai {
		if h14[d] == 0 || Tile(d) == t {
			continue
		}
		en := c14.EvalAfterDiscard(&h14, Tile(d), open)
		if en.MinShanten != 0 {
			continue
		}
		hn := h14
		hn[d]--
		if x := s.evalTenpai13(v, b, &hn, &en, open, chi, wall, false); x > best {
			best = x
		}
	}
	return best
}

// evalBaotouFast is an O(1) closed-form approximation of evalBaotou13 used inside deep inner loops.
func (s *MathSolver) evalBaotouFast(v *GameView, b *TableBelief, e *Hand13Eval, openMelds, liveWall int) float64 {
	if liveWall < 4 {
		return b.EndgameLoss(v, liveWall, false)
	}
	fan := 2.0
	if e.QiduiBaotou && openMelds == 0 {
		qFan := float64(int(1) << (2 + min(e.Quads, 3)))
		if qFan > fan {
			fan = qFan
		}
	}
	if e.Jokers == 4 {
		fan *= 2.0
	}
	pBai := b.WallProb[TileBai]
	piaoBoost := 1.0
	if liveWall >= 8 {
		piaoBoost += 0.85 * pBai
		if e.Jokers >= 2 {
			piaoBoost += 0.14
		}
	}
	winUtil := b.WinMult*fan*piaoBoost + (b.WinUtility(v, 1) - b.WinMult)
	surv, oppLoss := b.TurnRisk(false)
	return surv*winUtil - oppLoss
}

func (s *MathSolver) bestBaotouUpgrade(v *GameView, b *TableBelief, hand13 *Counts, draw Tile, openMelds, remWall int) (float64, bool) {
	h14 := *hand13
	h14[draw]++
	return s.bestBaotouDiscardFrom14(v, b, &h14, openMelds, remWall)
}

func (s *MathSolver) bestBaotouDiscardFrom14(v *GameView, b *TableBelief, h14 *Counts, openMelds, remWall int) (float64, bool) {
	if h14[TileBai] == 0 {
		return 0, false
	}
	ctx14 := NewHandSuitCtx(h14)
	best := math.Inf(-1)
	found := false
	for d := range TileBai {
		if h14[d] == 0 {
			continue
		}
		ev := ctx14.EvalAfterDiscard(h14, Tile(d), openMelds)
		if ev.Baotou {
			val := s.evalBaotouFast(v, b, &ev, openMelds, remWall)
			if val > best {
				best = val
				found = true
			}
		}
	}
	return best, found
}

func (s *MathSolver) bestChiBaotouUpgrade(v *GameView, b *TableBelief, hand13 *Counts, target Tile, openMelds, remWall int) (float64, bool) {
	if !target.IsSuited() || hand13[TileBai] == 0 {
		return 0, false
	}
	rk := target.Rank()
	best := math.Inf(-1)
	found := false
	tryPair := func(c0, c1 Tile) {
		if hand13[c0] == 0 || hand13[c1] == 0 {
			return
		}
		hChi := *hand13
		hChi[c0]--
		hChi[c1]--
		if val, ok := s.bestBaotouDiscardFrom14(v, b, &hChi, openMelds+1, remWall); ok && val > best {
			best = val
			found = true
		}
	}
	if rk >= 2 {
		tryPair(target-2, target-1)
	}
	if rk >= 1 && rk <= 7 {
		tryPair(target-1, target+1)
	}
	if rk <= 6 {
		tryPair(target+1, target+2)
	}
	return best, found
}

// evalV0 is the unified, strictly scale-consistent base value function V0(H13, liveWall).
func (s *MathSolver) evalV0(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall int) float64 {
	e := EvaluateHand13(hand13, openMelds)
	return s.evalV0WithEval(v, b, hand13, &e, openMelds, chiUsed, liveWall)
}

func (s *MathSolver) evalV0WithEval(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if e.Baotou {
		return s.evalBaotouFast(v, b, e, openMelds, liveWall)
	}
	if e.MinShanten == 0 {
		vTenpai := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, false)
		if e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
			if vBT := s.evalBaotouBranchOnly(v, b, hand13, e, openMelds, chiUsed, liveWall); vBT > vTenpai {
				return vBT
			}
		}
		return vTenpai
	}
	return s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, liveWall)
}

// evalV1 applies one exact Bellman backup V1 = T(V0) to any 13-tile hand up to shanten 3,
// including Qidui-safe S1 opponent-discard meld transitions at shanten 1..2.
func (s *MathSolver) evalV1(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall int) float64 {
	e := EvaluateHand13(hand13, openMelds)
	if e.Baotou {
		return s.evalBaotou13(v, b, hand13, openMelds, 0, 0, liveWall, false, 2)
	}
	if e.MinShanten == 0 {
		vTenpai := s.evalTenpai13(v, b, hand13, &e, openMelds, chiUsed, liveWall, true)
		if e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
			if vBT := s.evalBaotouBranchOnly(v, b, hand13, &e, openMelds, chiUsed, liveWall); vBT > vTenpai {
				return vBT
			}
		}
		return vTenpai
	}

	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if T == 1 {
		return b.SurvTurn*b.EndgameLoss(v, liveWall-4, false) - b.OppLossTurn
	}
	if e.MinShanten > 3 {
		return s.evalAnalyticalV0(v, b, hand13, &e, openMelds, chiUsed, liveWall)
	}

	nextWall := liveWall - 4
	baseStay := s.evalAnalyticalV0(v, b, hand13, &e, openMelds, chiUsed, nextWall)
	checkQidui := openMelds == 0
	ctx13 := NewHandSuitCtx(hand13)

	expDraw := 0.0
	sumP := 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		valT := baseStay

		if isTileRelevant(hand13, tt) {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				en := ctx14.EvalAfterDiscard(&h14, Tile(d), openMelds)
				imp := e.branchGain(&en, checkQidui) ||
					en.MinShanten < e.MinShanten ||
					en.Baotou || en.MinBTShanten < e.MinBTShanten ||
					(checkQidui && en.QiduiShanten < e.QiduiShanten)
				if !imp {
					continue
				}
				hNext := h14
				hNext[d]--
				if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall); vn > valT {
					valT = vn
				}
			}
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	// S1: Qidui-safe opponent-discard meld transitions (3-opp peng + left-opp chi) for shanten 1..2.
	expNext := expDraw
	qiduiProtected := checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten
	if e.MinShanten <= 2 && !qiduiProtected {
		pClaim, claimVal := 0.0, 0.0
		for t := range TileBai {
			if b.Rem[t] == 0 {
				continue
			}
			pt := b.WallProb[t]
			if pt <= 0 {
				continue
			}
			tt := Tile(t)
			mob := discardMobility(tt)

			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				ctxPeng := NewHandSuitCtx(&hPeng)
				bestM := expDraw
				for d := range TileBai {
					if hPeng[d] == 0 {
						continue
					}
					en := ctxPeng.EvalAfterDiscard(&hPeng, Tile(d), openMelds+1)
					if en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten {
						hNext := hPeng
						hNext[d]--
						if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); vn > bestM {
							bestM = vn
						}
					}
				}
				if bestM > expDraw {
					pm := math.Min(0.24, 3.0*pt*mob*v1MeldScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}

			if chiUsed < MaxChiMelds && tt.IsSuited() && HasChiOption(hand13, tt) {
				rk := tt.Rank()
				bestM := expDraw
				evalChiPair := func(c0, c1 Tile) {
					if hand13[c0] == 0 || hand13[c1] == 0 {
						return
					}
					hChi := *hand13
					hChi[c0]--
					hChi[c1]--
					ctxChi := NewHandSuitCtx(&hChi)
					for d := range TileBai {
						if hChi[d] == 0 {
							continue
						}
						en := ctxChi.EvalAfterDiscard(&hChi, Tile(d), openMelds+1)
						if en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten {
							hNext := hChi
							hNext[d]--
							if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed+1, nextWall); vn > bestM {
								bestM = vn
							}
						}
					}
				}
				if rk >= 2 {
					evalChiPair(tt-2, tt-1)
				}
				if rk >= 1 && rk <= 7 {
					evalChiPair(tt-1, tt+1)
				}
				if rk <= 6 {
					evalChiPair(tt+1, tt+2)
				}
				if bestM > expDraw {
					pm := math.Min(0.10, pt*mob*v1MeldScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}
		}
		if pClaim > 0 {
			if pClaim > 0.65 {
				sc := 0.65 / pClaim
				pClaim = 0.65
				claimVal *= sc
			}
			expNext = claimVal + (1.0-pClaim)*expDraw
		}
	}

	return b.SurvTurn*expNext - b.OppLossTurn
}

// evalV1Core computes a fast, depth-matched 1->0 Bellman backup (including H6
// Qidui-safe S1 meld transitions) for response-window evaluation.
func (s *MathSolver) evalV1Core(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	if e.Baotou {
		return s.evalBaotouFast(v, b, e, openMelds, liveWall)
	}
	if e.MinShanten == 0 {
		checkUp := e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TileBai] > 0)
		vTenpai := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, checkUp)
		if e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
			if vBT := s.evalBaotouBranchOnly(v, b, hand13, e, openMelds, chiUsed, liveWall); vBT > vTenpai {
				return vBT
			}
		}
		return vTenpai
	}
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if T == 1 {
		return b.SurvTurn*b.EndgameLoss(v, liveWall-4, false) - b.OppLossTurn
	}
	if e.MinShanten > 1 {
		return s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, liveWall)
	}

	nextWall := liveWall - 4
	baseStay := s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, nextWall)
	checkQidui := openMelds == 0
	ctx13 := NewHandSuitCtx(hand13)
	expDraw, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		valT := baseStay
		if isTileRelevant(hand13, tt) {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				en := ctx14.EvalAfterDiscard(&h14, Tile(d), openMelds)
				imp := e.branchGain(&en, checkQidui) ||
					en.MinShanten == 0 ||
					en.Baotou || en.MinBTShanten < e.MinBTShanten ||
					(checkQidui && en.QiduiShanten < e.QiduiShanten)
				if !imp {
					continue
				}
				hNext := h14
				hNext[d]--
				if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall); vn > valT {
					valT = vn
				}
			}
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	// H6: Qidui-safe S1 opponent-discard meld transitions inside evalV1Core(sh=1).
	expNext := expDraw
	qiduiProtected := checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten
	if !qiduiProtected {
		pClaim, claimVal := 0.0, 0.0
		for t := range TileBai {
			if b.Rem[t] == 0 {
				continue
			}
			pt := b.WallProb[t]
			if pt <= 0 {
				continue
			}
			tt := Tile(t)
			mob := discardMobility(tt)
			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				ctxPeng := NewHandSuitCtx(&hPeng)
				bestM := expDraw
				for d := range TileBai {
					if hPeng[d] == 0 {
						continue
					}
					en := ctxPeng.EvalAfterDiscard(&hPeng, Tile(d), openMelds+1)
					if en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten {
						hNext := hPeng
						hNext[d]--
						if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); vn > bestM {
							bestM = vn
						}
					}
				}
				if bestM > expDraw {
					pm := math.Min(0.24, 3.0*pt*mob*v1MeldScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}
			if chiUsed < MaxChiMelds && tt.IsSuited() && HasChiOption(hand13, tt) {
				rk := tt.Rank()
				bestM := expDraw
				evalChiPair := func(c0, c1 Tile) {
					if hand13[c0] == 0 || hand13[c1] == 0 {
						return
					}
					hChi := *hand13
					hChi[c0]--
					hChi[c1]--
					ctxChi := NewHandSuitCtx(&hChi)
					for d := range TileBai {
						if hChi[d] == 0 {
							continue
						}
						en := ctxChi.EvalAfterDiscard(&hChi, Tile(d), openMelds+1)
						if en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten {
							hNext := hChi
							hNext[d]--
							if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed+1, nextWall); vn > bestM {
								bestM = vn
							}
						}
					}
				}
				if rk >= 2 {
					evalChiPair(tt-2, tt-1)
				}
				if rk >= 1 && rk <= 7 {
					evalChiPair(tt-1, tt+1)
				}
				if rk <= 6 {
					evalChiPair(tt+1, tt+2)
				}
				if bestM > expDraw {
					pm := math.Min(0.10, pt*mob*v1MeldScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}
		}
		if pClaim > 0 {
			if pClaim > 0.65 {
				sc := 0.65 / pClaim
				pClaim = 0.65
				claimVal *= sc
			}
			expNext = claimVal + (1.0-pClaim)*expDraw
		}
	}
	return b.SurvTurn*expNext - b.OppLossTurn
}

// betterV0Child orders surrogate V0 shortlists consistently between FP64 CPU and FP32 GPU.
func betterV0Child(challenger, incumbent float64) bool {
	return challenger > incumbent && challenger-incumbent > 0x1p-20*math.Max(1, math.Abs(challenger))
}

// v2DrawChild picks the top V0-ranked improving discard after drawing tt and refines it via evalV1.
func (s *MathSolver) v2DrawChild(v *GameView, b *TableBelief, h *Counts, e *Hand13Eval, ctx *HandSuitCtx, tt Tile, open, chi, wall int, checkQ bool, stay float64) float64 {
	h14 := *h
	h14[tt]++
	c14 := ctx.WithTileAdded(h, tt)
	bestD := NoTile
	bestScore := math.Inf(-1)
	for d := range TileBai {
		if h14[d] == 0 || Tile(d) == tt {
			continue
		}
		en := c14.EvalAfterDiscard(&h14, Tile(d), open)
		if !(e.branchGain(&en, checkQ) ||
			en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten || (checkQ && en.QiduiShanten < e.QiduiShanten)) {
			continue
		}
		hn := h14
		hn[d]--
		score := s.evalV0WithEval(v, b, &hn, &en, open, chi, wall)
		if bestD == NoTile || betterV0Child(score, bestScore) {
			bestD, bestScore = Tile(d), score
		}
	}
	if bestD != NoTile {
		hn := h14
		hn[bestD]--
		if score := s.evalV1(v, b, &hn, open, chi, wall); score > stay {
			stay = score
		}
	}
	return stay
}

// evalExactV2Sh2 computes the exact depth-matched 2-step Bellman contraction V2 = T(evalV1)
// for a 2-shanten hand.
func (s *MathSolver) evalExactV2Sh2(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 1 || e.MinShanten != 2 {
		return s.evalV1(v, b, hand13, openMelds, chiUsed, liveWall)
	}
	nextWall := liveWall - 4
	checkQidui := openMelds == 0
	ctx13 := NewHandSuitCtx(hand13)
	baseStay := s.evalV1(v, b, hand13, openMelds, chiUsed, nextWall)

	expDraw, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		valT := baseStay
		if isTileRelevant(hand13, tt) {
			valT = s.v2DrawChild(v, b, hand13, e, &ctx13, tt, openMelds, chiUsed, nextWall, checkQidui, baseStay)
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	expNext := expDraw
	qiduiProtected := checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten
	if !qiduiProtected {
		pClaim, claimVal := 0.0, 0.0
		for t := range TileBai {
			if b.Rem[t] == 0 {
				continue
			}
			pt := b.WallProb[t]
			if pt <= 0 {
				continue
			}
			tt := Tile(t)
			mob := discardMobility(tt)
			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				ctxPeng := NewHandSuitCtx(&hPeng)
				bestMD := -1
				bestMV0 := math.Inf(-1)
				for d := range TileBai {
					if hPeng[d] == 0 {
						continue
					}
					en := ctxPeng.EvalAfterDiscard(&hPeng, Tile(d), openMelds+1)
					if en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten {
						hNext := hPeng
						hNext[d]--
						if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); betterV0Child(v0, bestMV0) {
							bestMV0 = v0
							bestMD = d
						}
					}
				}
				if bestMD >= 0 {
					hNext := hPeng
					hNext[bestMD]--
					if v1 := s.evalV1(v, b, &hNext, openMelds+1, chiUsed, nextWall); v1 > expDraw {
						pm := math.Min(0.24, 3.0*pt*mob*v1MeldScale)
						pClaim += pm
						claimVal += pm * v1
					}
				}
			}
			if chiUsed < MaxChiMelds && tt.IsSuited() && HasChiOption(hand13, tt) {
				rk := tt.Rank()
				bestM := expDraw
				evalChiPair := func(c0, c1 Tile) {
					if hand13[c0] == 0 || hand13[c1] == 0 {
						return
					}
					hChi := *hand13
					hChi[c0]--
					hChi[c1]--
					ctxChi := NewHandSuitCtx(&hChi)
					bestMD := -1
					bestMV0 := math.Inf(-1)
					for d := range TileBai {
						if hChi[d] == 0 {
							continue
						}
						en := ctxChi.EvalAfterDiscard(&hChi, Tile(d), openMelds+1)
						if en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten {
							hNext := hChi
							hNext[d]--
							if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed+1, nextWall); betterV0Child(v0, bestMV0) {
								bestMV0 = v0
								bestMD = d
							}
						}
					}
					if bestMD >= 0 {
						hNext := hChi
						hNext[bestMD]--
						if v1 := s.evalV1(v, b, &hNext, openMelds+1, chiUsed+1, nextWall); v1 > bestM {
							bestM = v1
						}
					}
				}
				if rk >= 2 {
					evalChiPair(tt-2, tt-1)
				}
				if rk >= 1 && rk <= 7 {
					evalChiPair(tt-1, tt+1)
				}
				if rk <= 6 {
					evalChiPair(tt+1, tt+2)
				}
				if bestM > expDraw {
					pm := math.Min(0.10, pt*mob*v1MeldScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}
		}
		if pClaim > 0 {
			if pClaim > 0.65 {
				sc := 0.65 / pClaim
				pClaim = 0.65
				claimVal *= sc
			}
			expNext = claimVal + (1.0-pClaim)*expDraw
		}
	}
	return b.SurvTurn*expNext - b.OppLossTurn
}

// evalBaotouBranchOnly computes the Std-BT and Qidui-BT Markov chains for 0-shanten hands.
func (s *MathSolver) evalBaotouBranchOnly(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	_, pBT, _, pQBT := measureBranchAcceptance(b, hand13, e, openMelds, chiUsed)
	endVal := b.EndgameLoss(v, liveWall-4*T, false)
	j := e.Jokers
	piaoFactor := piaoUpsideFactor(j)

	best := math.Inf(-1)
	if e.StdBTShanten <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
		btFan := 2.0 * piaoFactor
		btWinUtil := b.WinMult*btFan + (b.WinUtility(v, 1) - b.WinMult)
		pMidBT := 0.115
		pLastBT := 0.095
		pFirstBT := pBT
		if j == 0 {
			pLastBT = b.WallProb[TileBai]
			if e.StdBTShanten == 1 {
				pFirstBT = b.WallProb[TileBai]
			}
		}
		if vBT := solveLinearChain(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90, b.SurvTurn, b.OppLossTurn, btWinUtil, endVal); vBT > best {
			best = vBT
		}
	}
	if openMelds == 0 && e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
		quadMult := float64(int(1) << min(e.Quads, 3))
		qbtFan := 4.0 * quadMult * piaoFactor
		qbtWinUtil := b.WinMult*qbtFan + (b.WinUtility(v, 1) - b.WinMult)
		qScale := 1.0
		if j >= 1 {
			qScale = qiduiRateScale
		}
		pMidQBT := 0.085 * qScale
		pLastQ := 0.065 * qScale
		pFirstQBT := pQBT
		if j == 0 {
			pLastQ = b.WallProb[TileBai]
			if e.QiduiBTShan == 1 {
				pFirstQBT = b.WallProb[TileBai]
			}
		}
		if vQBT := solveLinearChain(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQ, 0.90, b.SurvTurn, b.OppLossTurn, qbtWinUtil, endVal); vQBT > best {
			best = vQBT
		}
	}
	return best
}

func piaoUpsideFactor(j int) float64 {
	switch {
	case j >= 4:
		return 2.15
	case j == 3:
		return 1.25
	case j == 2:
		return 1.10
	case j == 1:
		return 1.02
	}
	return 1.0
}

// evalAnalyticalV0 solves the calibrated finite-horizon absorbing Markov chain across
// all 4 Hangzhou Mahjong branches (Std, Std-BT, Qidui, Qidui-BT).
func (s *MathSolver) evalAnalyticalV0(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if e.Baotou {
		return s.evalBaotou13(v, b, hand13, openMelds, 0, 0, liveWall, false, 1)
	}
	if e.MinShanten == 0 {
		return s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, false)
	}

	pStd, pBT, pQ, pQBT := measureBranchAcceptance(b, hand13, e, openMelds, chiUsed)
	endVal := b.EndgameLoss(v, liveWall-4*T, false)
	j := e.Jokers
	piaoFactor := piaoUpsideFactor(j)

	// Branch 1: Standard Pinghu
	vStd := math.Inf(-1)
	if !(v.Config.YouCaiBiKao && j > 0) {
		stdFan := 1
		if j >= 4 {
			stdFan = 2
		}
		vStd = solveLinearChain(T, e.StdShanten, pStd, 0.22, 0.16, 0.105, b.SurvTurn, b.OppLossTurn, b.WinUtility(v, stdFan), endVal)
	}

	// Branch 2: Standard Baotou
	vBT := math.Inf(-1)
	if e.StdBTShanten <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
		btFan := 2.0 * piaoFactor
		btWinUtil := b.WinMult*btFan + (b.WinUtility(v, 1) - b.WinMult)
		pMidBT := 0.115
		pLastBT := 0.095
		pFirstBT := pBT
		if j == 0 {
			pLastBT = b.WallProb[TileBai]
			if e.StdBTShanten == 1 {
				pFirstBT = b.WallProb[TileBai]
			}
		}
		vBT = solveLinearChain(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90, b.SurvTurn, b.OppLossTurn, btWinUtil, endVal)
	}

	// Branch 3 & 4: Qidui & Qidui-Baotou
	vQ := math.Inf(-1)
	vQBT := math.Inf(-1)
	if openMelds == 0 && e.QiduiShanten <= 4 {
		quadMult := float64(int(1) << min(e.Quads, 3))
		qFan := 2.0 * quadMult
		if j == 4 {
			qFan *= 2.0
		}
		qWinUtil := b.WinMult*qFan + (b.WinUtility(v, 1) - b.WinMult)
		qScale := 1.0
		if j >= 1 {
			qScale = qiduiRateScale
		}
		vQ = solveLinearChain(T, e.QiduiShanten, pQ, 0.13*qScale, 0.09*qScale, 0.055*qScale, b.SurvTurn, b.OppLossTurn, qWinUtil, endVal)

		if e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
			qbtFan := 4.0 * quadMult * piaoFactor
			qbtWinUtil := b.WinMult*qbtFan + (b.WinUtility(v, 1) - b.WinMult)
			pMidQBT := 0.085 * qScale
			pLastQBT := 0.065 * qScale
			pFirstQBT := pQBT
			if j == 0 {
				pLastQBT = b.WallProb[TileBai]
				if e.QiduiBTShan == 1 {
					pFirstQBT = b.WallProb[TileBai]
				}
			}
			vQBT = solveLinearChain(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQBT, 0.90, b.SurvTurn, b.OppLossTurn, qbtWinUtil, endVal)
		}
	}

	// Smooth top-2 combination preserving dual-path optionality.
	vals := [4]float64{vStd, vBT, vQ, vQBT}
	best1, best2 := math.Inf(-1), math.Inf(-1)
	for _, x := range vals {
		if x > best1 {
			best2 = best1
			best1 = x
		} else if x > best2 {
			best2 = x
		}
	}
	if best2 > math.Inf(-1) && best1-best2 < 10.0 {
		gap := best1 - best2
		best1 += 0.08 * math.Max(0, 1.0-gap/10.0) * math.Max(0, best2-b.DrawValue)
	}
	return best1
}

// solveLinearChain computes the exact finite-horizon absorbing Markov chain expectation:
// states s -> s-1 -> ... -> 1 -> 0 -> Win over T personal draws.
func solveLinearChain(T, s int, pFirst, pMid, pLast, pTenpaiWin, surv, oppLoss, winUtil, endVal float64) float64 {
	if T <= 0 || s > T {
		if T <= 0 {
			return endVal
		}
		var geom float64
		if math.Abs(1.0-surv) < 1e-9 {
			geom = float64(T)
		} else {
			geom = (1.0 - math.Pow(surv, float64(T))) / (1.0 - surv)
		}
		return -oppLoss*geom + math.Pow(surv, float64(T))*endVal
	}
	if s < 0 {
		s = 0
	}
	if s > 6 {
		s = 6
	}
	pFirst = clamp(pFirst, 0.0, 0.85)
	pMid = clamp(pMid, 0.0, 0.80)
	pLast = clamp(pLast, 0.0, 0.80)
	pTenpaiWin = clamp(pTenpaiWin, 0.001, 1.0)

	var prob [7]float64
	prob[s] = 1.0
	totalVal := 0.0

	for range T {
		aliveProb := 0.0
		for k := 0; k <= s; k++ {
			aliveProb += prob[k]
		}
		if aliveProb < 1e-9 {
			break
		}
		totalVal -= aliveProb * oppLoss

		var nxt [7]float64
		if prob[0] > 0 {
			totalVal += prob[0] * surv * pTenpaiWin * winUtil
			nxt[0] += prob[0] * surv * (1.0 - pTenpaiWin)
		}
		for k := 1; k <= s; k++ {
			if prob[k] <= 0 {
				continue
			}
			pk := pMid
			if k == s {
				pk = pFirst
			} else if k == 1 {
				pk = pLast
			}
			nxt[k-1] += prob[k] * surv * pk
			nxt[k] += prob[k] * surv * (1.0 - pk)
		}
		prob = nxt
	}

	remAlive := 0.0
	for k := 0; k <= s; k++ {
		remAlive += prob[k]
	}
	totalVal += remAlive * endVal
	return totalVal
}

// measureBranchAcceptance computes exact 1-step acceptance probability (wall draws +
// meld calls) for Standard, Standard-Baotou, Qidui, and Qidui-Baotou branches.
func measureBranchAcceptance(b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed int) (pStd, pBT, pQ, pQBT float64) {
	needMelds := 4 - openMelds
	sw := LookupSuitDeficit(hand13[0:9])
	sb := LookupSuitDeficit(hand13[9:18])
	st := LookupSuitDeficit(hand13[18:27])
	sh := LookupHonorDeficit(hand13[27:33])

	p01 := convolveSuit2(sw, sb)
	p23 := convolveSuit2(st, sh)
	var comp [4]HandDeficits
	comp[0] = convolveSuitWithHand(sb, p23)
	comp[1] = convolveSuitWithHand(sw, p23)
	comp[2] = convolveSuitWithHand(sh, p01)
	comp[3] = convolveSuitWithHand(st, p01)

	baseStdDef, baseBTDef := combineOneWithComp(&sw, &comp[0], needMelds)
	j := int(hand13[TileBai])

	pBai := b.WallProb[TileBai]
	pStd += pBai
	pBT += pBai
	if openMelds == 0 {
		pQ += pBai
		pQBT += pBai
	}

	applyQiduiMeldDamp := openMelds == 0 && e.QiduiShanten <= 2
	if applyQiduiMeldDamp {
		deadSingles := 0
		for x := range TileBai {
			if (hand13[x]&1) == 1 && b.Rem[x] == 0 {
				deadSingles++
			}
		}
		applyQiduiMeldDamp = e.QiduiShanten < e.StdShanten && deadSingles == 0
	}

	for t := range TileBai {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		tt := Tile(t)
		if openMelds == 0 && (hand13[t]&1) == 1 {
			pQ += pt
			pQBT += pt
		}
		if !isTileRelevant(hand13, tt) {
			continue
		}
		suit := tt.Suit()
		var sd SuitDeficit
		if suit < 3 {
			var sc [9]uint8
			copy(sc[:], hand13[suit*9:suit*9+9])
			sc[tt.Rank()]++
			sd = LookupSuitDeficit(sc[:])
		} else {
			var hc [6]uint8
			copy(hc[:], hand13[27:33])
			hc[tt.Rank()]++
			sd = LookupHonorDeficit(hc[:])
		}
		newStdDef, newBTDef := combineOneWithComp(&sd, &comp[suit], needMelds)
		stdImp := newStdDef < baseStdDef
		btImp := newBTDef < baseBTDef
		if stdImp {
			pStd += pt
		}
		if btImp {
			pBT += pt
		}

		if stdImp || btImp {
			mob := discardMobility(tt)
			meldBonus := 0.0
			if hand13[t] >= 2 {
				meldBonus += 1.25 * pt * mob
			}
			if chiUsed < MaxChiMelds && HasChiOption(hand13, tt) {
				meldBonus += 0.45 * pt * mob
			}
			if applyQiduiMeldDamp {
				meldBonus *= 0.45
			}
			if stdImp {
				pStd += meldBonus
			}
			if btImp && j >= 1 {
				pBT += meldBonus * 0.85
			}
		}
	}

	return pStd, pBT, pQ, pQBT
}

func (s *MathSolver) bestDiscardV0(v *GameView, b *TableBelief, h14 *Counts, openMelds, chiUsed, liveWall int) float64 {
	ctx14 := NewHandSuitCtx(h14)
	best := math.Inf(-1)
	for d := range TileBai {
		if h14[d] == 0 {
			continue
		}
		h13 := *h14
		h13[d]--
		ev := ctx14.EvalAfterDiscard(h14, Tile(d), openMelds)
		if val := s.evalV0WithEval(v, b, &h13, &ev, openMelds, chiUsed, liveWall); val > best {
			best = val
		}
	}
	if best == math.Inf(-1) && h14[TileBai] > 0 {
		h13 := *h14
		h13[TileBai]--
		best = s.evalV0(v, b, &h13, openMelds, chiUsed, liveWall)
	}
	return best
}

// evalImmediateDraw computes the depth-matched pass continuation T_draw for response windows
// (with V8 E: sh=2 pass states and 3->2 draw transitions evaluated via evalV1).
func (s *MathSolver) evalImmediateDraw(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall, chainCount, chainPiao int) float64 {
	if liveWall <= 0 {
		return b.DrawValue
	}
	e := EvaluateHand13(hand13, openMelds)
	remAfterDraw := liveWall - 1

	ctx13 := NewHandSuitCtx(hand13)
	if e.Baotou {
		expVal, sumP := 0.0, 0.0
		for t := range NumTileTypes {
			pt := b.WallProb[t]
			if pt <= 0 || hand13[t] >= 4 {
				continue
			}
			tt := Tile(t)
			huRes := ctx13.EvalHuAfterDraw(hand13, tt, openMelds, chainCount, chainPiao, v.Config)
			val := b.WinUtility(v, huRes.Fan)
			if remAfterDraw >= 4 && (tt == TileBai || hand13[TileBai] >= 2) {
				h14 := *hand13
				h14[tt]++
				if IsPiaoDiscard(&h14, true, openMelds) {
					hP := h14
					hP[TileBai]--
					pVal := s.evalBaotouStock(v, b, &hP, openMelds, chainCount+1, chainPiao+1, remAfterDraw, true, 1, whiteDraw(tt))
					if pVal > val {
						val = pVal
					}
				}
			}
			expVal += pt * val
			sumP += pt
		}
		if sumP > 0 {
			return expVal / sumP
		}
		return expVal
	}

	var baseNoImp float64
	if e.MinShanten == 2 {
		baseNoImp = s.evalV1(v, b, hand13, openMelds, chiUsed, remAfterDraw)
	} else {
		baseNoImp = s.evalV1Core(v, b, hand13, &e, openMelds, chiUsed, remAfterDraw)
	}
	checkQidui := openMelds == 0

	expVal, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		val := baseNoImp

		if e.MinShanten == 0 {
			huRes := ctx13.EvalHuAfterDraw(hand13, tt, openMelds, chainCount, chainPiao, v.Config)
			if huRes.CanHu {
				val = b.WinUtility(v, huRes.Fan)
				if remAfterDraw >= 4 && (hand13[TileBai] > 0 || tt == TileBai) {
					if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, remAfterDraw); ok && btVal > val {
						val = btVal
					}
				}
			} else if e.MinBTShanten == 1 && (tt == TileBai || isTileRelevant(hand13, tt)) {
				if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, remAfterDraw); ok && btVal > val {
					val = btVal
				}
			}
		} else if isTileRelevant(hand13, tt) {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			if e.MinShanten == 2 || e.MinShanten == 3 {
				bestD := -1
				bestV0 := math.Inf(-1)
				var bestEv Hand13Eval
				for d := range TileBai {
					if h14[d] == 0 || d == t {
						continue
					}
					en := ctx14.EvalAfterDiscard(&h14, Tile(d), openMelds)
					imp := e.branchGain(&en, checkQidui) ||
						en.MinShanten < e.MinShanten ||
						en.Baotou || en.MinBTShanten < e.MinBTShanten ||
						(checkQidui && en.QiduiShanten < e.QiduiShanten)
					if !imp {
						continue
					}
					hNext := h14
					hNext[d]--
					v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, remAfterDraw)
					if betterV0Child(v0, bestV0) {
						bestV0 = v0
						bestD = d
						bestEv = en
					}
				}
				if bestD >= 0 {
					hNext := h14
					hNext[bestD]--
					var vNext float64
					if !bestEv.Baotou && bestEv.MinShanten == 2 {
						vNext = s.evalV1(v, b, &hNext, openMelds, chiUsed, remAfterDraw)
					} else {
						vNext = s.evalV1Core(v, b, &hNext, &bestEv, openMelds, chiUsed, remAfterDraw)
					}
					if vNext > val {
						val = vNext
					}
				}
			} else {
				for d := range TileBai {
					if h14[d] == 0 || d == t {
						continue
					}
					en := ctx14.EvalAfterDiscard(&h14, Tile(d), openMelds)
					imp := e.branchGain(&en, checkQidui) ||
						en.MinShanten < e.MinShanten ||
						en.Baotou || en.MinBTShanten < e.MinBTShanten ||
						(checkQidui && en.QiduiShanten < e.QiduiShanten)
					if !imp {
						continue
					}
					hNext := h14
					hNext[d]--
					if vNext := s.evalV1Core(v, b, &hNext, &en, openMelds, chiUsed, remAfterDraw); vNext > val {
						val = vNext
					}
				}
			}
		}

		expVal += pt * val
	}
	if sumP > 0 {
		return expVal / sumP
	}
	return baseNoImp
}

// decideResponsePeng compares Pass vs Peng (including Meld-to-Piao & W3 post-claim gang) vs Ming-Gang.
func (s *MathSolver) decideResponsePeng(v *GameView, b *TableBelief) Action {
	return s.decideResponsePengWithEV(v, b, nil)
}

func (s *MathSolver) decideResponsePengWithEV(v *GameView, b *TableBelief, evOut *ActionEVResult) Action {
	if v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai {
		if evOut != nil {
			evOut.PassEV, evOut.PassSet = 0, true
		}
		return Action{Kind: ActPass}
	}
	target := v.LastDiscard
	if v.Hand[target] < 2 {
		if evOut != nil {
			evOut.PassEV, evOut.PassSet = 0, true
		}
		return Action{Kind: ActPass}
	}

	openMelds := len(v.Melds[v.Seat])
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	liveWall := v.LiveWall()

	inOwnCircle := v.CatchPlay && v.GodDiscarderSeat == v.Seat
	cCount, cPiao := 0, 0
	if inOwnCircle {
		cCount, cPiao = v.ChainCount, v.ChainPiao
	}
	passVal := s.pengPassValue(v, b, openMelds, chiUsed, liveWall, cCount, cPiao, inOwnCircle)

	bestAct := Action{Kind: ActPass}
	bestVal := passVal

	eCur := EvaluateHand13(&v.Hand, openMelds)
	preMeldBT := v.Hand[TileBai] >= 2 && eCur.Baotou

	hPeng := v.Hand
	hPeng[target] -= 2
	ctxPeng := NewHandSuitCtx(&hPeng)
	bestPengVal := math.Inf(-1)
	for d := range NumTileTypes {
		if hPeng[d] == 0 {
			continue
		}
		h13 := hPeng
		h13[d]--
		var val float64
		if d == TileBai {
			if (inOwnCircle || preMeldBT) && liveWall >= 4 && ctxPeng.EvalAfterDiscard(&hPeng, TileBai, openMelds+1).Baotou {
				nc, np := 1, 1
				if inOwnCircle {
					nc, np = v.ChainCount+1, v.ChainPiao+1
				}
				val = s.evalBaotou13(v, b, &h13, openMelds+1, nc, np, liveWall, true, 2)
			} else {
				continue
			}
		} else {
			en := ctxPeng.EvalAfterDiscard(&hPeng, Tile(d), openMelds+1)
			if !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
				val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed, liveWall, true)
			} else if !en.Baotou && en.MinShanten == 2 {
				val = s.evalV1(v, b, &h13, openMelds+1, chiUsed, liveWall)
			} else {
				val = s.evalV1Core(v, b, &h13, &en, openMelds+1, chiUsed, liveWall)
			}
			val -= b.FeedingPenaltyDynamic(v, Tile(d), postMeldDefMult(v, &en))
		}
		if val > bestPengVal {
			bestPengVal = val
		}
	}
	bestPengVal = math.Max(bestPengVal, s.responsePostMeldGang(v, b, &hPeng, MeldPeng, target, target, eCur.Baotou))
	if evOut != nil {
		evOut.PassEV = passVal
		evOut.PassSet = true
		evOut.PengEV = bestPengVal - pengCallMargin
		evOut.PengSet = true
	}
	if bestPengVal > bestVal+pengCallMargin {
		bestVal = bestPengVal
		bestAct = Action{Kind: ActPeng, Tile: target}
	}

	if v.Hand[target] == 3 && liveWall > 0 {
		mgVal := s.mingGangEV(v, b, &eCur)
		if evOut != nil {
			evOut.MingGangEV = mgVal - pengCallMargin
			evOut.MingGangSet = true
		}
		if mgVal > bestVal+pengCallMargin {
			bestAct = Action{Kind: ActMingGang, Tile: target}
		}
	}

	return bestAct
}

func (s *MathSolver) mingGangEV(v *GameView, b *TableBelief, eCur *Hand13Eval) float64 {
	open := len(v.Melds[v.Seat])
	h := v.Hand
	h[v.LastDiscard] -= 3
	e := EvaluateHand13(&h, open+1)
	if !e.Baotou {
		if e.MinShanten > 0 {
			return math.Inf(-1)
		}
		if open == 0 && eCur.QiduiShanten <= 1 {
			return math.Inf(-1)
		}
	}
	chain, piao := 1, 0
	if v.CatchPlay && v.GodDiscarderSeat == v.Seat {
		chain, piao = v.ChainCount+1, v.ChainPiao
	}
	return s.gangReplacementEV(v, b, h, e, open+1, CountChiMelds(v.Melds[v.Seat]), chain, piao, false)
}

func postMeldView(v *GameView, h *Counts, kind MeldKind, c0, c1 Tile, wasBaotou bool, stated int) (GameView, bool) {
	ends := func(i int) bool {
		r := v.Discards[i]
		return len(r) > 0 && r[len(r)-1] == v.LastDiscard
	}
	from := stated
	if from == -1 && kind == MeldChi && v.Phase == "response_chi" {
		from = (v.Seat + 3) % 4
	}
	if from == -1 {
		for i := range 4 {
			if i != v.Seat && ends(i) {
				if from != -1 {
					return GameView{}, false
				}
				from = i
			}
		}
	}
	if from < 0 || from >= 4 || from == v.Seat || !ends(from) ||
		(kind == MeldChi && from != (v.Seat+3)%4) {
		return GameView{}, false
	}
	post := *v
	post.Hand, post.Phase, post.DrawnTile = *h, "draw", NoTile
	post.LastDiscard, post.LastDiscardSeat = NoTile, -1
	if !(v.CatchPlay && v.GodDiscarderSeat == v.Seat) {
		post.ChainCount, post.ChainPiao, post.PreDrawBaotou = 0, 0, wasBaotou
	}
	for seat := range 4 {
		river := v.Discards[seat]
		if seat == from {
			river = river[:len(river)-1]
		}
		post.Discards[seat] = append([]Tile(nil), river...)
		n := len(v.Melds[seat])
		if seat == v.Seat {
			post.Melds[seat] = make([]Meld, n+1)
			post.Melds[seat][n] = Meld{Kind: kind, Tiles: [4]Tile{c0, v.LastDiscard, c1, NoTile}, Len: 3, FromSeat: int8(from)}
		} else {
			post.Melds[seat] = make([]Meld, n)
		}
		copy(post.Melds[seat], v.Melds[seat])
	}
	return post, true
}

// responsePostMeldGang evaluates ready/baotou-only post-claim an-gang/bu-gang (W3)
// under the parent response window's TableBelief.
func (s *MathSolver) responsePostMeldGang(v *GameView, belief *TableBelief, h *Counts, kind MeldKind, c0, c1 Tile, wasBaotou bool) float64 {
	if v.LiveWall() <= 0 || (v.CatchPlay && v.GodDiscarderSeat != v.Seat) || len(v.Melds[v.Seat]) >= 4 || s.postGangSource < 0 {
		return math.Inf(-1)
	}
	an := LegalAnGangs(h)
	bu := LegalBuGangs(h, v.Melds[v.Seat])
	if len(an)+len(bu) == 0 {
		return math.Inf(-1)
	}
	stated := v.LastDiscardSeat
	if s.postGangSource > 0 {
		stated = int(s.postGangSource) - 1
	}
	post, ok := postMeldView(v, h, kind, c0, c1, wasBaotou, stated)
	if !ok {
		return math.Inf(-1)
	}
	best := math.Inf(-1)
	for _, g := range an {
		best = math.Max(best, s.evalGang(&post, belief, g, true, true))
	}
	for _, g := range bu {
		if kind == MeldPeng && g == v.LastDiscard {
			continue
		}
		best = math.Max(best, s.evalGang(&post, belief, g, false, true))
	}
	return best
}

func (s *MathSolver) pengPassValue(v *GameView, b *TableBelief, openMelds, chiUsed, liveWall, cCount, cPiao int, inOwnCircle bool) float64 {
	turnsToMe := (v.Seat - v.LastDiscardSeat + 4) % 4
	steps := min(max(0, turnsToMe-1), max(0, liveWall))

	survBeforeMe := 1.0
	lossBeforeMe := 0.0
	for step := 1; step <= steps; step++ {
		o := (v.LastDiscardSeat + step) % 4
		lam, fan := b.opponentDrawRisk(o, inOwnCircle)
		lossCost := b.opponentWinCost(v, o, fan)
		lossBeforeMe += survBeforeMe * lam * lossCost
		survBeforeMe *= (1.0 - lam)
	}
	nextVal := b.DrawValue
	if liveWall > steps {
		nextVal = s.evalImmediateDraw(v, b, &v.Hand, openMelds, chiUsed, liveWall-steps, cCount, cPiao)
	}
	return survBeforeMe*nextVal - lossBeforeMe
}

// decideResponseChi compares Pass against every legal Chi option using sequential margin thresholds.
func (s *MathSolver) decideResponseChi(v *GameView, b *TableBelief) Action {
	return s.decideResponseChiWithEV(v, b, nil)
}

func (s *MathSolver) decideResponseChiWithEV(v *GameView, b *TableBelief, evOut *ActionEVResult) Action {
	if v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai {
		if evOut != nil {
			evOut.PassEV, evOut.PassSet = 0, true
		}
		return Action{Kind: ActPass}
	}
	openMelds := len(v.Melds[v.Seat])
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	if chiUsed >= MaxChiMelds {
		if evOut != nil {
			evOut.PassEV, evOut.PassSet = 0, true
		}
		return Action{Kind: ActPass}
	}
	opts := LegalChiOptions(&v.Hand, v.LastDiscard)
	if len(opts) == 0 {
		if evOut != nil {
			evOut.PassEV, evOut.PassSet = 0, true
		}
		return Action{Kind: ActPass}
	}

	liveWall := v.LiveWall()
	inOwnCircle := v.CatchPlay && v.GodDiscarderSeat == v.Seat
	cCount, cPiao := 0, 0
	if inOwnCircle {
		cCount, cPiao = v.ChainCount, v.ChainPiao
	}

	passVal := s.evalImmediateDraw(v, b, &v.Hand, openMelds, chiUsed, liveWall, cCount, cPiao)
	if evOut != nil {
		evOut.PassEV = passVal
		evOut.PassSet = true
	}
	bestAct := Action{Kind: ActPass}
	bestVal := passVal

	eCur := EvaluateHand13(&v.Hand, openMelds)
	preMeldBT := v.Hand[TileBai] >= 2 && eCur.Baotou

	chiQuotaPenalty := 0.0
	if chiUsed == 1 {
		chiQuotaPenalty = 0.5 * float64(max(v.Config.BaseScore, 1))
	}

	for _, opt := range opts {
		hChi := v.Hand
		hChi[opt[0]]--
		hChi[opt[1]]--
		ctxChi := NewHandSuitCtx(&hChi)

		bestOptVal := math.Inf(-1)
		for d := range NumTileTypes {
			if hChi[d] == 0 {
				continue
			}
			h13 := hChi
			h13[d]--
			var val float64
			if d == TileBai {
				if (inOwnCircle || preMeldBT) && liveWall >= 4 && ctxChi.EvalAfterDiscard(&hChi, TileBai, openMelds+1).Baotou {
					nc, np := 1, 1
					if inOwnCircle {
						nc, np = v.ChainCount+1, v.ChainPiao+1
					}
					val = s.evalBaotou13(v, b, &h13, openMelds+1, nc, np, liveWall, true, 2)
				} else {
					continue
				}
			} else {
				en := ctxChi.EvalAfterDiscard(&hChi, Tile(d), openMelds+1)
				if !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
					val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall, true)
				} else if !en.Baotou && en.MinShanten == 2 {
					val = s.evalV1(v, b, &h13, openMelds+1, chiUsed+1, liveWall)
				} else {
					val = s.evalV1Core(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall)
				}
				if en.MinShanten >= 2 {
					val -= chiQuotaPenalty
				}
				val -= b.FeedingPenaltyDynamic(v, Tile(d), postMeldDefMult(v, &en))
			}
			if val > bestOptVal {
				bestOptVal = val
			}
		}

		bestOptVal = math.Max(bestOptVal, s.responsePostMeldGang(v, b, &hChi, MeldChi, opt[0], opt[1], eCur.Baotou))
		if evOut != nil {
			if slot := chiSlotIndex(v.LastDiscard, opt); slot >= 0 {
				evOut.ChiEV[slot] = bestOptVal - chiCallMargin
				evOut.ChiSet[slot] = true
			}
		}
		if bestOptVal > bestVal+chiCallMargin {
			bestVal = bestOptVal
			bestAct = Action{Kind: ActChi, Tile: v.LastDiscard, ChiTiles: opt}
		}
	}

	return bestAct
}

func postMeldDefMult(v *GameView, en *Hand13Eval) float64 {
	if en.MinShanten == 0 || en.Baotou || en.Jokers >= 2 {
		return 0.85
	}
	if en.MinShanten >= 2 && en.Jokers == 0 {
		oppDisc := 0
		for o := range 4 {
			if o != v.Seat {
				oppDisc += len(v.Discards[o])
			}
		}
		prog := clamp(float64(oppDisc)/36.0, 0.25, 1.0)
		return 1.0 + defenseFeedScale*prog
	}
	return 1.0
}

func isTileRelevant(h *Counts, t Tile) bool {
	if t == TileBai || h[t] > 0 {
		return true
	}
	if !t.IsSuited() {
		return false
	}
	rank := t.Rank()
	if rank >= 1 && h[t-1] > 0 {
		return true
	}
	if rank >= 2 && h[t-2] > 0 {
		return true
	}
	if rank <= 7 && h[t+1] > 0 {
		return true
	}
	if rank <= 6 && h[t+2] > 0 {
		return true
	}
	return false
}

func discardMobility(t Tile) float64 {
	if !t.IsSuited() {
		return 0.72
	}
	r := t.Rank()
	switch {
	case r == 0 || r == 8:
		return 0.68
	case r == 1 || r == 7:
		return 0.56
	default:
		return 0.44
	}
}

func combineOneWithComp(sd *SuitDeficit, comp *HandDeficits, needMelds int) (stdDef, btDef int) {
	stdDef, btDef = infDeficit, infDeficit
	for i := 0; i <= needMelds; i++ {
		j := needMelds - i
		if v := int(sd.D0[i]) + int(comp.MeldOnly[j]); v < btDef {
			btDef = v
		}
		if v := int(sd.D1[i]) + int(comp.MeldOnly[j]); v < stdDef {
			stdDef = v
		}
		if v := int(sd.D0[i]) + int(comp.MeldPair[j]); v < stdDef {
			stdDef = v
		}
	}
	return stdDef, btDef
}
