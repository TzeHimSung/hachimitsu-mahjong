package mathai

import "math"

// MathSolver implements a pure-mathematical (zero-ML) Bellman DP + Optimal Stopping
// solver for Hangzhou Mahjong.
//
// Core mathematical architecture:
//   - V0(H13, w): unified, monotonic base continuation value function:
//   - Baotou  -> exact recursive Bellman optimal-stopping value (evalBaotou13)
//   - 0-shan  -> exact finite-horizon absorbing Markov chain (evalTenpai13)
//   - sh >= 1 -> calibrated 4-branch absorbing Markov chain (Std, Std-BT, Qidui, Qidui-BT)
//   - V1(H13, w) = T(V0): exact 1-step Bellman backup over unseen wall draws (+ meld calls),
//     guaranteeing strict scale consistency across all shantens (0, 1, 2, 3, ...).
//   - Draw decisions compare Hu, An-Gang/Bu-Gang (T_gang V0), 财飘 (recursive Baotou),
//     and Discard(d) (V1(H-d) - FeedingPenalty(d)) in a single expected-utility currency.
//   - Meld decisions compare Pass (T_draw V0) against Peng/Chi (max_d V0(H_meld-d))
//     at identical Bellman depth (zero depth-mismatch bias).
type MathSolver struct {
	EnablePiao          bool // Bellman optimal stopping for 财飘 (decline hu to piao)
	EnableGangChain     bool // Bellman optimal stopping for 暗杠/补杠/明杠 (杠爆/杠开)
	EnableUpgradeBaotou bool // 弃胡改爆头: decline plain 1-fan hu when discarding enters Baotou
	EnableBaotouDP      bool // Track exact Baotou shanten & Baotou-specific EV in V0/V1
	EnableQiduiDP       bool // Track exact Qidui & 豪华七对 EV
	EnableFeedingModel  bool // Hypergeometric opponent meld-feeding penalty (Dealer 8x weighted)
	EnableMelds         bool // Unified EV chi/peng/ming-gang calls
	Params              SolverParams
	cache               *decisionCache // only set on a private copy during widened V2 search
	postGangSource      int8           // private wire evidence: 0=use view, -1=unproved, 1..4=source+1
}

// NewFullMathSolver returns the production Hangzhou Mahjong solver (V8).
func NewFullMathSolver() *MathSolver {
	return NewMathSolverWithParams(V8SolverParams())
}

// params returns effective SolverParams (defaulting to V2 if a struct literal omitted Params).
func (s *MathSolver) params() SolverParams {
	if s.Params.OppFanBase <= 0 {
		return V2SolverParams()
	}
	return s.Params
}

// Decide chooses the mathematically optimal legal Action for the given GameView.
func (s *MathSolver) Decide(v *GameView) Action {
	p := s.params()
	b := BuildBeliefWithParams(v, &p)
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

func (s *MathSolver) evalHand(h *Counts, openMelds int) Hand13Eval {
	e := EvaluateHand13(h, openMelds)
	if !s.EnableQiduiDP {
		e.QiduiShanten = 99
		e.QiduiBTShan = 99
		e.QiduiBaotou = false
		e.MinShanten = e.StdShanten
		e.MinBTShanten = e.StdBTShanten
		e.Baotou = e.StdBaotou
	}
	return e
}

func (s *MathSolver) evalHandAfterDiscard(ctx14 *HandSuitCtx, h14 *Counts, d Tile, openMelds int) Hand13Eval {
	e := ctx14.EvalAfterDiscard(h14, d, openMelds)
	if !s.EnableQiduiDP {
		e.QiduiShanten = 99
		e.QiduiBTShan = 99
		e.QiduiBaotou = false
		e.MinShanten = e.StdShanten
		e.MinBTShanten = e.StdBTShanten
		e.Baotou = e.StdBaotou
	}
	return e
}

// decideDraw evaluates all legal actions on our turn:
//   - hu (if legal)
//   - an-gang / bu-gang (if liveWall > 0; an-gang allowed even when restricted!)
//   - discard(d) including 财飘 (piao) and 弃胡改爆头 (baotou upgrade)
func (s *MathSolver) decideDraw(v *GameView, b *TableBelief) Action {
	return s.chooseDraw(v, b, nil)
}

type discardValues struct {
	mask uint64
	ev   [NumTileTypes]float64
}

// DiscardValueGap replays the production comparison, including pruning and V2.
// A candidate excluded from its final comparison tier is not a numerical tie.
func (s *MathSolver) DiscardValueGap(v *GameView, a, d Tile) (float64, bool) {
	if v.Phase != "draw" || a < 0 || d < 0 || a > TileBai || d > TileBai {
		return 0, false
	}
	p := s.params()
	b := BuildBeliefWithParams(v, &p)
	var vals discardValues
	s.chooseDraw(v, &b, &vals)
	if vals.mask&(1<<a) == 0 || vals.mask&(1<<d) == 0 {
		return 0, false
	}
	return vals.ev[a] - vals.ev[d], true
}

func (s *MathSolver) chooseDraw(v *GameView, b *TableBelief, values *discardValues) Action {
	return s.chooseDrawWithEV(v, b, values, nil)
}

func (s *MathSolver) chooseDrawWithEV(v *GameView, b *TableBelief, values *discardValues, evOut *ActionEVResult) Action {
	openMelds := len(v.Melds[v.Seat])
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	liveWall := v.LiveWall()
	restricted := v.Restricted()

	bestAct := Action{Kind: ActDiscard, Tile: s.fallbackDiscard(v)}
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

	// 2. Evaluate legal An-Gangs and Bu-Gangs (forbidden within last 20 dead-wall tiles).
	// Frozen policies only enumerated gangs after a draw. The server also accepts
	// them during the discard turn immediately following an actual chi or peng.
	postMeld := s.Params.EnablePostMeldGang && v.DrawnTile == NoTile && openMelds > 0 &&
		v.Hand.Total() == 14-3*openMelds && (v.Melds[v.Seat][openMelds-1].Kind == MeldChi || v.Melds[v.Seat][openMelds-1].Kind == MeldPeng)
	if s.EnableGangChain && liveWall > 0 && (v.DrawnTile != NoTile || postMeld) {
		for _, gTile := range LegalAnGangs(&v.Hand) {
			val := s.evalGangEV(v, b, gTile, true)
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
				val := s.evalGangEV(v, b, gTile, false)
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
			val := s.evalDiscardEV(v, b, d, openMelds, chiUsed, liveWall, canHu, huRes, false)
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

	// Pre-scan candidate discards for safe hot-path pruning, Depth-2 Top-K, and dynamic defense.
	var candEval [TileBai]Hand13Eval
	var candV1 [TileBai]float64
	var candFeed [TileBai]float64
	var candPruned [TileBai]bool
	bestStdSh, bestBTSh, bestQSh, bestQBTSh, bestMinSh := 99, 99, 99, 99, 99
	p := s.params()
	needPrescan := !canHu && (p.PruneDominatedV1 || p.Depth2TopK >= 2 || p.DynamicDefenseFeed || p.EnableExactV2Sh2 || p.EnableExactV2Sh1 || p.ProtectTenpaiFeed || p.LiveTopAggroMeld)
	usePrune := p.PruneDominatedV1 && !canHu
	if needPrescan {
		ctx14 := NewHandSuitCtx(&v.Hand)
		for t := range TileBai {
			if v.Hand[t] == 0 {
				continue
			}
			ev := s.evalHandAfterDiscard(&ctx14, &v.Hand, Tile(t), openMelds)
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

	// V4-E / V5-H8b: Self-win-probability-weighted meld-denial defense multiplier.
	// Strong/tenpai hands stay on full offense; slow 0-joker multi-shanten hands
	// (and under ExpandDynamicDefenseToDealer, slow 1-joker sh>=3 / 0-joker sh==1 against hot Dealer)
	// avoid blindly feeding melds to Dealer / 2+ meld opponents.
	selfDefMult := 1.0
	if p.DynamicDefenseFeed && !canHu {
		if bestMinSh == 0 || bestBTSh == 0 || v.Hand[TileBai] >= 2 {
			if p.ProtectTenpaiFeed {
				selfDefMult = 0.35
			} else {
				selfDefMult = 0.85
			}
		} else if bestMinSh >= 2 && v.Hand[TileBai] == 0 {
			oppDisc := 0
			for o := range 4 {
				if o != v.Seat {
					oppDisc += len(v.Discards[o])
				}
			}
			prog := clamp(float64(oppDisc)/36.0, 0.25, 1.0)
			scale := p.DefenseFeedScale
			if scale <= 0 {
				scale = 1.8
			}
			selfDefMult = 1.0 + scale*prog
		} else if p.ExpandDynamicDefenseToDealer && v.Seat != v.Dealer &&
			(len(v.Melds[v.Dealer]) >= 2 || b.OppLateMidCuts[v.Dealer] >= 2) &&
			((v.Hand[TileBai] == 0 && bestMinSh >= 1) || (v.Hand[TileBai] == 1 && bestMinSh >= 3)) {
			selfDefMult = 1.35
		}
	}
	if p.ProtectTenpaiFeed && !canHu && (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TileBai] >= 2) {
		extremeThreat := false
		for o := range 4 {
			if o != v.Seat && (len(v.Melds[o]) >= 3 || (v.CatchPlay && v.GodDiscarderSeat == o)) {
				extremeThreat = true
			}
		}
		if !extremeThreat {
			selfDefMult = math.Min(selfDefMult, 0.25)
		}
	}

	bestDiscVal := math.Inf(-1)

	for t := range NumTileTypes {
		if v.Hand[t] == 0 {
			continue
		}
		d := Tile(t)
		skipV1 := false
		if usePrune && t < TileBai && bestStdSh >= 1 {
			ev := candEval[t]
			// Strictly worse on every branch (standard, baotou, and qidui when closed):
			// evaluate fast V0 instead of 260-state V1 lookahead.
			worseStd := ev.StdShanten > bestStdSh && ev.StdBTShanten > bestBTSh
			worseQ := openMelds > 0 || !s.EnableQiduiDP || (ev.QiduiShanten > bestQSh && ev.QiduiBTShan > bestQBTSh)
			if worseStd && worseQ {
				skipV1 = true
			}
		}
		val, feed := s.evalDiscardEVDetailed(v, b, d, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, selfDefMult)
		if p.ProtectTenpaiFeed && !canHu && t < TileBai && bestMinSh == 0 && candEval[t].MinShanten > 0 && v.Hand[TileBai] >= 2 {
			val -= 4.0 * float64(max(v.Config.BaseScore, 1))
		}
		if values != nil {
			values.mask |= 1 << t
			values.ev[t] = val
		}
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

	// V4-C: Exact Depth-2 Top-K Bellman DP (V2 = T(V1Core)) on close shanten 1..maxD2Sh discards!
	// Only fires when >=2 non-pruned discards sit within Depth2Margin of bestDiscVal (0ms on forced turns),
	// never overrides Gang/Hu, and skips closed Qidui-dominant hands (bestQSh <= 2) so Qidui EV is never distorted.
	maxD2Sh := p.Depth2MaxSh
	if maxD2Sh <= 0 {
		maxD2Sh = 2
	}
	qiduiDom := openMelds == 0 && s.EnableQiduiDP && bestQSh <= 2
	if p.Depth2TopK >= 2 && !canHu && !qiduiDom && bestMinSh >= 1 && bestMinSh <= maxD2Sh && bestAct.Kind == ActDiscard && bestAct.Tile < TileBai {
		margin := p.Depth2Margin
		if margin <= 0 {
			margin = 2.5
		}
		margin *= float64(max(v.Config.BaseScore, 1))
		var closeTiles [TileBai]int
		nClose := 0
		for t := range TileBai {
			if v.Hand[t] == 0 || candPruned[t] {
				continue
			}
			if candV1[t] >= bestDiscVal-margin {
				closeTiles[nClose] = t
				nClose++
			}
		}
		if nClose >= 2 {
			// Insertion sort descending by V1 score (zero-alloc)
			for i := 1; i < nClose; i++ {
				key := closeTiles[i]
				j := i - 1
				for j >= 0 && candV1[closeTiles[j]] < candV1[key] {
					closeTiles[j+1] = closeTiles[j]
					j--
				}
				closeTiles[j+1] = key
			}
			k := min(nClose, p.Depth2TopK)
			if values != nil {
				values.mask = 0
			}
			bestV2 := math.Inf(-1)
			bestV2Tile := bestAct.Tile
			var v2RefVals [TileBai]float64
			for i := range k {
				t := closeTiles[i]
				h13 := v.Hand
				h13[t]--
				ev := candEval[t]
				v2 := s.evalV2(v, b, &h13, &ev, openMelds, chiUsed, liveWall) - candFeed[t]
				v2RefVals[i] = v2
				if values != nil {
					values.mask |= 1 << t
					values.ev[t] = v2
				}
				if v2 > bestV2 {
					bestV2 = v2
					bestV2Tile = Tile(t)
				}
			}
			recordV2Overrides(evOut, closeTiles[:k], v2RefVals[:k])
			bestAct = Action{Kind: ActDiscard, Tile: bestV2Tile}
		}
	}

	// V5-P8 / V6-M3: Exact Depth-2 Bellman contraction V2 = T(evalV1) on close shanten==2 or shanten==1 discards!
	runExactV2 := (p.EnableExactV2Sh2 && bestMinSh == 2) || (p.EnableExactV2Sh1 && bestMinSh == 1)
	if runExactV2 && !canHu && !qiduiDom && bestAct.Kind == ActDiscard && bestAct.Tile < TileBai && candEval[bestAct.Tile].MinShanten == bestMinSh {
		targetSh := bestMinSh
		margin := 1.5 * float64(max(v.Config.BaseScore, 1))
		var closeTiles [TileBai]int
		nClose := 0
		for t := range TileBai {
			if v.Hand[t] == 0 || candPruned[t] || candEval[t].MinShanten != targetSh {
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
			refiner := s
			if p.V2ChildTopK > 1 {
				local := *s
				local.cache = valueCaches.Get().(*decisionCache)
				defer local.cache.release()
				refiner = &local
			}
			if values != nil {
				values.mask = 0
			}
			bestV2 := math.Inf(-1)
			bestV2Tile := bestAct.Tile
			var v2ExactVals [3]float64
			for i := range k {
				t := closeTiles[i]
				h13 := v.Hand
				h13[t]--
				ev := candEval[t]
				v2 := refiner.evalExactV2AtSh(v, b, &h13, &ev, openMelds, chiUsed, liveWall, targetSh) - candFeed[t]
				v2ExactVals[i] = v2
				if values != nil {
					values.mask |= 1 << t
					values.ev[t] = v2
				}
				if v2 > bestV2 {
					bestV2 = v2
					bestV2Tile = Tile(t)
				}
			}
			recordV2Overrides(evOut, closeTiles[:k], v2ExactVals[:k])
			bestAct = Action{Kind: ActDiscard, Tile: bestV2Tile}
		}
	}

	return bestAct
}

func (s *MathSolver) fallbackDiscard(v *GameView) Tile {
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

// evalDiscardEV computes the Bellman Q-value of discarding tile d from v.Hand.
func (s *MathSolver) evalDiscardEV(v *GameView, b *TableBelief, d Tile, openMelds, chiUsed, liveWall int, canHu bool, huRes HuResult, skipV1 bool) float64 {
	val, _ := s.evalDiscardEVDetailed(v, b, d, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, 1.0)
	return val
}

func (s *MathSolver) evalDiscardEVDetailed(v *GameView, b *TableBelief, d Tile, openMelds, chiUsed, liveWall int, canHu bool, huRes HuResult, skipV1 bool, selfDefMult float64) (float64, float64) {
	h13 := v.Hand
	h13[d]--
	p := s.params()

	// Case A: Discarding 白板 (TileBai).
	if d == TileBai {
		preBT := v.PreDrawBaotou || (v.CatchPlay && v.GodDiscarderSeat == v.Seat)
		isPiao := s.EnablePiao && IsPiaoDiscard(&v.Hand, preBT, openMelds)
		if isPiao {
			if liveWall < 4 {
				return b.EndgameLoss(v, liveWall, true), 0
			}
			piaoEV := s.evalBaotou13(v, b, &h13, openMelds, v.ChainCount+1, v.ChainPiao+1, liveWall, true, 2)
			// Compare against guaranteed immediate Hu with calibrated risk protection.
			if canHu {
				huVal := b.WinUtility(v, huRes.Fan)
				var minMargin float64
				if p.UseSmoothPiaoMargin {
					minMargin = p.PiaoBaseMargin
					if liveWall < 28 {
						tLate := float64(28-liveWall) / 24.0
						minMargin += tLate * (p.PiaoLateMargin - p.PiaoBaseMargin)
					}
					if huRes.Fan >= 8 && !p.DisablePiaoFan8Tax {
						minMargin += 0.14
					}
					if b.RiskScale < 0.9 {
						minMargin = math.Max(minMargin, p.PiaoLeadMargin)
					} else if b.RiskScale > 1.1 {
						minMargin = math.Min(minMargin, p.PiaoTrailMargin)
					}
				} else {
					minMargin = p.PiaoBaseMargin
					if liveWall < 28 {
						minMargin = p.PiaoLateMargin
					}
					if b.RiskScale < 0.9 {
						minMargin = p.PiaoLeadMargin
					} else if b.RiskScale > 1.1 {
						minMargin = p.PiaoTrailMargin
					}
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

	// If we can already Hu right now and UpgradeBaotou is disabled, take Hu.
	if canHu && !s.EnableUpgradeBaotou {
		return math.Inf(-1), 0
	}

	// If we can already Hu right now and UpgradeBaotou IS enabled, ONLY consider declining Hu
	// if discarding d immediately enters Baotou (exact 弃胡改爆头 optimal stopping)!
	if canHu {
		e13 := s.evalHand(&h13, openMelds)
		if !e13.Baotou || liveWall < 4 {
			return math.Inf(-1), 0
		}
		btVal := s.evalBaotou13(v, b, &h13, openMelds, 0, 0, liveWall, false, 2)
		huVal := b.WinUtility(v, huRes.Fan)
		leadMargin := p.UpgradeBTLeadMargin
		if leadMargin <= 0 {
			leadMargin = 1.15
		}
		if b.RiskScale < 0.9 && btVal < huVal*leadMargin {
			return huVal - 1.0, 0
		}
		if p.LateUpgradeBTScale > 0 && e13.Jokers == 1 && huRes.Fan == 1 {
			hotOpps := 0
			for o := range 4 {
				if o != v.Seat && (len(v.Melds[o]) >= 2 || len(v.Discards[o]) >= 8) {
					hotOpps++
				}
			}
			if hotOpps > 0 && btVal < huVal*(1.0+p.LateUpgradeBTScale*float64(hotOpps)) {
				return huVal - 1.0, 0
			}
		}
		feed := 0.0
		if s.EnableFeedingModel {
			feed = b.FeedingPenaltyDynamic(v, d, selfDefMult)
			btVal -= feed
		}
		return btVal, feed
	}

	// Normal discard: apply unified Bellman operator V1 = T(V0) (or fast V0 for strictly dominated discards).
	var val float64
	if skipV1 {
		val = s.evalV0(v, b, &h13, openMelds, chiUsed, liveWall)
	} else {
		val = s.evalV1(v, b, &h13, openMelds, chiUsed, liveWall)
	}
	feed := 0.0
	if s.EnableFeedingModel {
		feed = b.FeedingPenaltyDynamic(v, d, selfDefMult)
		val -= feed
	}
	return val, feed
}

// evalGangEV computes exact expected value of an-gang / bu-gang over all 34
// immediate replacement draws (zero opponent turns, no 抢杠胡!).
func (s *MathSolver) evalGangEV(v *GameView, b *TableBelief, gTile Tile, isAnGang bool) float64 {
	return s.evalGangAtQuota(v, b, gTile, isAnGang, 0, false)
}

func (s *MathSolver) evalGangAtQuota(v *GameView, b *TableBelief, gTile Tile, isAnGang bool, chiQuotaPenalty float64, readyOnly bool) float64 {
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

	eAfter := s.evalHand(&hAfter, newOpenMelds)
	p := s.params()
	if !eAfter.Baotou {
		if (readyOnly || !p.AllowFreeGang) && eAfter.MinShanten > 0 {
			return math.Inf(-1)
		}
		if isAnGang && len(v.Melds[v.Seat]) == 0 && s.EnableQiduiDP {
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
				if s.evalHand(&h13, 0).QiduiShanten <= qGuard {
					return math.Inf(-1)
				}
			}
		}
	}
	chiUsed := CountChiMelds(v.Melds[v.Seat])
	value := s.gangReplacementEV(v, b, hAfter, eAfter, newOpenMelds, chiUsed, v.ChainCount+1, v.ChainPiao, s.EnablePiao, s.EnableUpgradeBaotou)
	if !eAfter.Baotou && eAfter.MinShanten > 0 {
		// Frozen an/bu exposure policy. Deep valuation waives the old bu fee
		// because its triplet was already public.
		if p.AllowFreeGang && (!p.EnableExactGangEval || isAnGang) {
			value -= 0.15 * float64(max(v.Config.BaseScore, 1))
		}
		if eAfter.MinShanten >= 2 {
			value -= chiQuotaPenalty
		}
	}
	return value
}

// Zero opponent turns and zero standalone payment. Only the immediate
// replacement draw inherits the gang chain; a declined win loses that chain.
func (s *MathSolver) gangReplacementEV(v *GameView, b *TableBelief, hAfter Counts, eAfter Hand13Eval, newOpenMelds, chiUsed, newChain, newPiao int, allowPiao, allowUpgrade bool) float64 {
	remWall := v.LiveWall() - 1
	p := s.params()
	// Fast exact path: post-gang hand is Baotou -> 100% immediate replacement win at 2x+ fan!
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

	// C2 deepens eligible an/bu/ming continuations without changing the fee.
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
		if !huRes.CanHu || (allowUpgrade && huRes.Fan <= 2) {
			h14 := hAfter
			h14[tt]++
			var dv float64
			if p.EnableExactGangEval && eAfter.MinShanten <= 1 {
				dv = s.bestDiscardV1Core(v, b, &h14, newOpenMelds, chiUsed, remWall)
			} else {
				dv = s.bestDiscardV0(v, b, &h14, newOpenMelds, chiUsed, remWall)
			}
			if dv > bestT {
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
	surv, oppLoss := b.TurnRiskAt(v, liveWall, frozen)

	nextWall := liveWall - 4
	expDrawVal, sumP := 0.0, 0.0
	ctx13 := NewHandSuitCtx(hand13)

	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if t == TileBai && s.Params.EnableExactPiaoStock {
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

		// Zero-risk Gang-Bao opportunity on drawing 4th copy of a triplet!
		if s.EnableGangChain && nextWall > 0 && tt != TileBai && hand13[tt] == 3 {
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

		// Recursive 财飘 opportunity!
		if s.EnablePiao && depth > 0 && nextWall >= 4 && (tt == TileBai || hand13[TileBai] >= 2) {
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
// 0-shanten (non-Baotou) hand, including exact fan per draw and optional Baotou upgrade.
func (s *MathSolver) evalTenpai13(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int, checkUpgrade bool) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}

	pWin, sumWinVal := 0.0, 0.0
	sumWinValTake := 0.0
	pUp, sumUpVal := 0.0, 0.0
	p := s.params()
	canUpgradeBT := checkUpgrade && s.EnableBaotouDP && e.MinBTShanten == 1 && T >= 2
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
			if p.EnableExactFiniteWall {
				sumWinValTake += pt * wVal
			}
			if checkUpgrade && s.EnableUpgradeBaotou && s.EnableBaotouDP && liveWall >= 8 && (hand13[TileBai] > 0 || tt == TileBai) {
				if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok && btVal > wVal {
					wVal = btVal
				}
			}
			pWin += pt
			sumWinVal += pt * wVal
		} else if canUpgradeBT && (tt == TileBai || isTileRelevant(hand13, tt, openMelds == 0)) {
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
	// S2 / V6-A: Opponent discard peng/chi directly into Baotou from 0-shanten!
	if canUpgradeBT && p.EnableTenpaiMeldBT && s.EnableMelds && hand13[TileBai] > 0 {
		mScale := p.TenpaiMeldBTScale
		if mScale <= 0 {
			mScale = p.V1MeldScale
		}
		if mScale <= 0 {
			mScale = 0.55
		}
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
			leftPeng, pengValue := 0.0, 0.0
			// 3 opponents can discard a tile we hold >=2 of -> PENG into Baotou!
			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				if btVal, ok := s.bestBaotouDiscardFrom14(v, b, &hPeng, openMelds+1, midWall); ok {
					pM := math.Min(0.24, 3.0*pt*mob*mScale)
					leftPeng, pengValue = pM/3, btVal
					pUp += pM
					sumUpVal += pM * btVal
				}
			}
			// Left opponent can discard a suited tile we can CHI into Baotou!
			if chiUsed < MaxChiMelds && HasChiOption(hand13, tt) {
				if btVal, ok := s.bestChiBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok {
					pM := math.Min(0.12, pt*mob*mScale)
					if p.EnableTenpaiMeldExactUnion && leftPeng > 0 {
						// The same left-seat discard permits either call, not both.
						prob := math.Max(leftPeng, pM)
						pUp += prob - leftPeng
						sumUpVal += prob*math.Max(pengValue, btVal) - leftPeng*pengValue
					} else {
						pUp += pM
						sumUpVal += pM * btVal
					}
				}
			}
		}
	}

	// S4: For narrow 0-shanten waits (pWin < 0.085), account for improving wall draws that
	// switch to a wider wait (e.g. tanki/kanchan -> ryanmen) instead of treating narrow waits as frozen!
	if checkUpgrade && p.EnableTenpaiUpgrade && pWin < 0.085 && T >= 3 {
		impProb := 0.0
		for t := range TileBai {
			pt := b.WallProb[t]
			if pt <= 0 || hand13[t] >= 4 || !isTileRelevant(hand13, Tile(t), openMelds == 0) {
				continue
			}
			tt := Tile(t)
			if ctx13.EvalHuAfterDraw(hand13, tt, openMelds, 0, 0, v.Config).CanHu {
				continue
			}
			// Fast check: drawing tt creates an adjacent suited connection or pair with >=4 unseen outs.
			if tt.IsSuited() {
				rk := tt.Rank()
				if (rk >= 1 && rk <= 7 && hand13[t-1] > 0 && int(b.Rem[t-1])+int(b.Rem[t+1]) >= 4) ||
					(rk >= 1 && rk <= 7 && hand13[t+1] > 0 && int(b.Rem[t-1])+int(b.Rem[t+1]) >= 4) {
					impProb += pt
				}
			}
		}
		if impProb > 0.01 {
			// Modest analytical uplift: switching to a wider wait raises effective tenpai exit speed.
			boost := math.Min(0.035, impProb*0.28)
			avgWinU := b.WinUtility(v, 1)
			if pWin > 1e-6 {
				avgWinU = sumWinVal / pWin
			}
			pWin += boost
			sumWinVal += boost * avgWinU
		}
	}

	// S6: Exact 1-step wait-expansion check inside evalTenpai13 for narrow non-Baotou tenpai waits.
	// Unlike heuristics, computes the exact improved tenpai value when drawing a relevant tile tt
	// strictly expands our winning wait (e.g. 2-out kanchan/tanki -> 8-out ryanmen).
	if checkUpgrade && p.EnableExactTenpaiUp && pWin < 0.095 && T >= 3 {
		// Current static tenpai baseline without wait switching:
		curStatic := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, midWall, false)
		for t := range TileBai {
			pt := b.WallProb[t]
			if pt <= 0 || hand13[t] >= 4 || !isTileRelevant(hand13, Tile(t), openMelds == 0) {
				continue
			}
			tt := Tile(t)
			if ctx13.EvalHuAfterDraw(hand13, tt, openMelds, 0, 0, v.Config).CanHu {
				continue
			}
			if canUpgradeBT {
				if _, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, midWall); ok {
					continue // already accounted for in Baotou upgrade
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

	stepOff := 0
	if b.HasFutureHazard {
		stepOff = max(0, (v.LiveWall()-liveWall)/4)
	}
	val := 0.0
	reach := 1.0
	surv, oppLoss := b.SurvTurn, b.OppLossTurn
	for k := 1; k <= T; k++ {
		if b.HasFutureHazard || b.bare != nil {
			surv, oppLoss = b.turnRisk(liveWall-4*(k-1), stepOff+k-1, false)
		}
		if k < T {
			val += reach * (surv*(sumWinVal+sumUpVal) - oppLoss)
			reach *= surv * (1.0 - pExit)
		} else if p.EnableExactFiniteWall {
			val += reach * (surv*sumWinValTake - oppLoss)
			reach *= surv * (1 - pTake)
		} else {
			val += reach * (surv*sumWinVal - oppLoss)
			reach *= surv * (1.0 - math.Min(0.98, pWin))
		}
	}
	val += reach * b.EndgameLoss(v, liveWall-4*T, false)
	return val
}

// Compare wait switches at the same remaining horizon; no extra recursive upgrade.
func (s *MathSolver) bestStaticWaitSwitch(v *GameView, b *TableBelief, h *Counts, ctx *HandSuitCtx, t Tile, open, chi, wall int, best float64) float64 {
	h14 := *h
	h14[t]++
	c14 := ctx.WithTileAdded(h, t)
	for d := range TileBai {
		if h14[d] == 0 || Tile(d) == t {
			continue
		}
		en := s.evalHandAfterDiscard(&c14, &h14, Tile(d), open)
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

// narrowWinMass uses the same valid-draw conditioning as the tenpai evaluator.
func narrowWinMass(v *GameView, b *TableBelief, h *Counts, ctx *HandSuitCtx, open, chain, piao int) bool {
	mass, win := 0., 0.
	for t, pt := range b.WallProb {
		if pt <= 0 || h[t] >= 4 {
			continue
		}
		mass += pt
		if ctx.EvalHuAfterDraw(h, Tile(t), open, chain, piao, v.Config).CanHu {
			win += pt
		}
	}
	if mass > 0 && mass < .999 {
		win /= mass
	}
	return win < .095
}

// evalBaotouFast is an O(1) closed-form approximation of evalBaotou13 used inside deep
// inner lookahead loops (500x faster than full 34-tile nested enumeration, <1% delta).
func (s *MathSolver) evalBaotouFast(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, liveWall int) float64 {
	if liveWall < 4 {
		return b.EndgameLoss(v, liveWall, false)
	}
	// Exact base fan in Baotou:
	fan := 2.0 // Standard-Baotou
	if e.QiduiBaotou && s.EnableQiduiDP && openMelds == 0 {
		qFan := float64(int(1) << (2 + min(e.Quads, 3))) // 4, 8, 16, 32
		if qFan > fan {
			fan = qFan
		}
	}
	if e.Jokers == 4 {
		fan *= 2.0
	}
	// Small exact upside from drawing 白板 for 财飘 (or 4白板) on the next draw:
	pBai := b.WallProb[TileBai]
	piaoBoost := 1.0
	if s.EnablePiao && liveWall >= 8 {
		// Probability of drawing 白板 gives ~0.8 * fan extra; holding >=2 白板 gives additional meld-piao upside.
		piaoBoost += 0.85 * pBai
		if e.Jokers >= 2 {
			piaoBoost += 0.14
		}
	}
	winUtil := b.WinMult*fan*piaoBoost + (b.WinUtility(v, 1) - b.WinMult)
	surv, oppLoss := b.TurnRiskAt(v, liveWall, false)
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
		ev := s.evalHandAfterDiscard(&ctx14, h14, Tile(d), openMelds)
		if ev.Baotou {
			h13 := *h14
			h13[d]--
			val := s.evalBaotouFast(v, b, &h13, &ev, openMelds, remWall)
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
//   - Baotou  -> exact evalBaotouFast
//   - 0-shan  -> exact evalTenpai13 (checkUpgrade=false inside inner loops for 5x speed)
//   - sh >= 1 -> exact finite-horizon 4-branch Markov chain calibrated to match s=0!
func (s *MathSolver) evalV0(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall int) float64 {
	e := s.evalHand(hand13, openMelds)
	return s.evalV0WithEval(v, b, hand13, &e, openMelds, chiUsed, liveWall)
}

func (s *MathSolver) evalV0WithEval(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	if s.cache == nil {
		return s.evalV0Uncached(v, b, hand13, e, openMelds, chiUsed, liveWall)
	}
	key := valueKey{*hand13, openMelds, chiUsed, liveWall}
	if val, ok := s.cache.v0[key]; ok {
		return val
	}
	val := s.evalV0Uncached(v, b, hand13, e, openMelds, chiUsed, liveWall)
	s.cache.v0[key] = val
	return val
}
func (s *MathSolver) evalV0Uncached(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if e.Baotou && s.EnableBaotouDP {
		return s.evalBaotouFast(v, b, hand13, e, openMelds, liveWall)
	}
	if e.MinShanten == 0 {
		checkUp := s.params().EnableFullTenpaiInV0 && e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TileBai] > 0)
		vTenpai := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, checkUp)
		if s.EnableBaotouDP && e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
			vBT := s.evalBaotouBranchOnly(v, b, hand13, e, openMelds, chiUsed, liveWall)
			if vBT > vTenpai {
				return vBT
			}
		}
		return vTenpai
	}
	return s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, liveWall)
}

// evalV1 applies ONE exact Bellman backup V1 = T(V0) to any 13-tile hand!
//   - If already Baotou or 0-shanten: exact V0 (which already integrates the full remaining horizon!).
//   - If shanten == 1 or 2: exact 1-step expectation over all wall draws t:
//     V1(H13, w) = surv * E_t[ max_d V0(H13 + t - d, w - 4) ] - oppLoss
//     Every state uses the exact same monotonic V0 (with no double-counted meld bonuses),
//     guaranteeing strict Bellman consistency across shanten 0, 1, 2, 3!
func (s *MathSolver) evalV1(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall int) float64 {
	if s.cache == nil {
		return s.evalV1Uncached(v, b, hand13, openMelds, chiUsed, liveWall)
	}
	key := valueKey{*hand13, openMelds, chiUsed, liveWall}
	if val, ok := s.cache.v1[key]; ok {
		return val
	}
	val := s.evalV1Uncached(v, b, hand13, openMelds, chiUsed, liveWall)
	s.cache.v1[key] = val
	return val
}
func (s *MathSolver) evalV1Uncached(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall int) float64 {
	e := s.evalHand(hand13, openMelds)
	if e.Baotou && s.EnableBaotouDP {
		return s.evalBaotou13(v, b, hand13, openMelds, 0, 0, liveWall, false, 2)
	}
	if e.MinShanten == 0 {
		vTenpai := s.evalTenpai13(v, b, hand13, &e, openMelds, chiUsed, liveWall, true)
		if s.EnableBaotouDP && e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
			vBT := s.evalBaotouBranchOnly(v, b, hand13, &e, openMelds, chiUsed, liveWall)
			if vBT > vTenpai {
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
		surv, loss := b.turnRisk(liveWall, -1, false)
		return surv*b.EndgameLoss(v, liveWall-4, false) - loss
	}

	// For shanten >= 3 (or >= 4 when EnableV1Shanten3 is on), V0 measures 1-step acceptance across all 4 branches.
	p := s.params()
	maxV1Sh := 2
	if p.EnableV1Shanten3 {
		maxV1Sh = 3
	}
	if e.MinShanten > maxV1Sh {
		return s.evalAnalyticalV0(v, b, hand13, &e, openMelds, chiUsed, liveWall)
	}

	// Exact 1-step Bellman backup for shanten == 1..maxV1Sh!
	nextWall := liveWall - 4
	baseStay := s.evalAnalyticalV0(v, b, hand13, &e, openMelds, chiUsed, nextWall)
	checkQidui := s.EnableQiduiDP && openMelds == 0
	ctx13 := NewHandSuitCtx(hand13)
	hasDeadQSingle := false
	if p.EnableQiduiDeadSwap && checkQidui && e.QiduiShanten <= 2 {
		for x := range TileBai {
			if (hand13[x]&1) == 1 && b.Rem[x] == 0 {
				hasDeadQSingle = true
				break
			}
		}
	}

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

		deadSwapDraw := hasDeadQSingle && t < TileBai && hand13[t] == 0 && b.Rem[t] >= 2
		if isTileRelevant(hand13, tt, checkQidui) || deadSwapDraw {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			qiduiNear := checkQidui && e.QiduiShanten <= 2
			allowSame := p.SameShantenV1MaxSh > 0 && e.MinShanten <= p.SameShantenV1MaxSh && !qiduiNear
			allowQQuad := p.SameShantenV1MaxSh > 0 && checkQidui
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				en := s.evalHandAfterDiscard(&ctx14, &h14, Tile(d), openMelds)
				imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
					en.MinShanten < e.MinShanten ||
					(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
					(checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)))
				sameImp := allowSame && en.MinShanten == e.MinShanten
				deadSwap := deadSwapDraw && en.QiduiShanten == e.QiduiShanten && (hand13[d]&1) == 1 && b.Rem[d] == 0
				if !imp && !sameImp && !deadSwap {
					continue
				}
				hNext := h14
				hNext[d]--
				vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall)
				if vn > valT {
					valT = vn
				}
			}
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	// S1: Exact opponent-discard meld transitions (3-opp peng + left-opp chi) in the 1-step Bellman backup!
	// Only profitable melds (V_meld > expDraw) contribute, preserving exact rationality,
	// 2-chi cap awareness, Qidui protection, and 3x peng-to-Baotou speed!
	expNext := expDraw
	qiduiProtected := p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 && (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten)
	if p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2 {
		qiduiProtected = false
	}
	sh3Calls := p.EnableS1AtSh3 && e.MinShanten == 3
	if p.EnableV1MeldBackup && s.EnableMelds && (e.MinShanten <= 2 || sh3Calls) && !qiduiProtected {
		// An open child loses seven pairs: test standard progress against the
		// parent's standard branch, not only against its closed minimum.
		branchCalls := p.EnableBranchWiseS1Imp || sh3Calls
		mScale := p.V1MeldScale
		if mScale <= 0 {
			mScale = 0.55
		}
		pClaim := 0.0
		claimVal := 0.0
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

			// 1) Peng from any of the 3 opponents (zero-alloc)
			if hand13[t] >= 2 {
				hPeng := *hand13
				hPeng[t] -= 2
				ctxPeng := NewHandSuitCtx(&hPeng)
				bestM := expDraw
				for d := range TileBai {
					if hPeng[d] == 0 {
						continue
					}
					en := s.evalHandAfterDiscard(&ctxPeng, &hPeng, Tile(d), openMelds+1)
					if (branchCalls && e.branchGain(&en, s.EnableBaotouDP, false)) ||
						en.MinShanten < e.MinShanten || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
						hNext := hPeng
						hNext[d]--
						if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); vn > bestM {
							bestM = vn
						}
					}
				}
				if bestM > expDraw {
					pm := math.Min(0.24, 3.0*pt*mob*b.TableSuitMob[tt.Suit()]*mScale)
					pClaim += pm
					claimVal += pm * bestM
				}
			}

			// 2) Chi from left opponent (only if chiUsed < MaxChiMelds, zero-alloc)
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
						en := s.evalHandAfterDiscard(&ctxChi, &hChi, Tile(d), openMelds+1)
						if (branchCalls && e.branchGain(&en, s.EnableBaotouDP, false)) ||
							en.MinShanten < e.MinShanten || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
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
					pm := math.Min(0.10, pt*mob*b.LeftSuitMob[tt.Suit()]*mScale)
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

	surv, loss := b.turnRisk(liveWall, -1, false)
	return surv*expNext - loss
}

// evalV1Core computes a fast, scale-consistent 1-step Bellman backup (wall draws 1->0)
// without nested meld loops, serving as the inner value function for V4 Depth-2 DP
// (evalV2) and depth-matched V1 meld decisions (decideResponsePeng/Chi).
func (s *MathSolver) evalV1Core(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	return s.evalV1CoreWithScale(v, b, hand13, e, openMelds, chiUsed, liveWall, -1)
}

func (s *MathSolver) evalV1CoreWithScale(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int, passScale float64) float64 {
	if e.Baotou && s.EnableBaotouDP {
		return s.evalBaotouFast(v, b, hand13, e, openMelds, liveWall)
	}
	if e.MinShanten == 0 {
		checkUp := s.EnableBaotouDP && e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TileBai] > 0) ||
			s.Params.EnableImmDrawTenpaiSwitch && s.Params.EnableExactTenpaiUp
		vTenpai := s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, checkUp)
		if s.EnableBaotouDP && e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TileBai] > 0) {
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
		surv, loss := b.turnRisk(liveWall, -1, false)
		return surv*b.EndgameLoss(v, liveWall-4, false) - loss
	}
	if e.MinShanten > 1 {
		return s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, liveWall)
	}

	// Exact 1->0 Bellman backup over wall draws (plus optional Qidui-safe S1 meld backup when enabled).
	nextWall := liveWall - 4
	baseStay := s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, nextWall)
	checkQidui := s.EnableQiduiDP && openMelds == 0
	ctx13 := NewHandSuitCtx(hand13)
	p := s.params()
	qiduiNear := checkQidui && e.QiduiShanten <= 2
	allowSameCore := p.SameShantenV1Core && !qiduiNear
	expDraw, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		valT := baseStay
		if isTileRelevant(hand13, tt, checkQidui) {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				en := s.evalHandAfterDiscard(&ctx14, &h14, Tile(d), openMelds)
				imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
					en.MinShanten == 0 ||
					(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
					(checkQidui && en.QiduiShanten < e.QiduiShanten)
				sameImp := allowSameCore && en.MinShanten == 1
				if !imp && !sameImp {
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
	// V5-H6: Bellman meld-evaluation consistency — include Qidui-safe S1 opponent-discard
	// meld transitions inside evalV1Core(sh=1) so Peng/Chi dropping sh=2->sh=1 is never
	// unfairly undervalued against Pass(sh=2) whose analytical V0 already includes meldBonus!
	expNext := expDraw
	qiduiProtected := p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 && (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten)
	if p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2 {
		qiduiProtected = false
	}
	if passScale != 0 && p.EnableMeldEvalConsistency && p.EnableV1MeldBackup && s.EnableMelds && !qiduiProtected {
		mScale := p.V1MeldScale
		if mScale <= 0 {
			mScale = 0.55
		}
		if passScale >= 0 {
			mScale = passScale
		}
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
					en := s.evalHandAfterDiscard(&ctxPeng, &hPeng, Tile(d), openMelds+1)
					if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
						en.MinShanten == 0 || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
						hNext := hPeng
						hNext[d]--
						if vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); vn > bestM {
							bestM = vn
						}
					}
				}
				if bestM > expDraw {
					pm := math.Min(0.24, 3.0*pt*mob*b.TableSuitMob[tt.Suit()]*mScale)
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
						en := s.evalHandAfterDiscard(&ctxChi, &hChi, Tile(d), openMelds+1)
						if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
							en.MinShanten == 0 || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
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
					pm := math.Min(0.10, pt*mob*b.LeftSuitMob[tt.Suit()]*mScale)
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
	surv, oppLoss := b.TurnRiskAt(v, liveWall, false)
	return surv*expNext - oppLoss
}

// evalV2 computes an exact 2-step Bellman backup V2 = T(evalV1Core) on shanten 1..2 hands:
//   - At shanten == 2: evaluates top-2 improving (2->1) discards with exact evalV1Core
//     (seeing exact 2->1->0 tenpai wait widths & Baotou entries instead of flat pWinStd=0.105).
//   - At shanten == 1: evaluates improving (1->0) discards with exact evalTenpai13/Baotou AND
//     same-shanten (1->1) upgrades (including live Qidui single swaps & quads!) with exact evalV1Core,
//     compared against baseStay = evalV1Core(hand13) for zero Jensen/Qidui distortion.
func (s *MathSolver) evalV2(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	if e.Baotou || e.MinShanten == 0 || e.MinShanten > 2 {
		return s.evalV1(v, b, hand13, openMelds, chiUsed, liveWall)
	}
	T := liveWall / 4
	if T <= 1 {
		return s.evalV1(v, b, hand13, openMelds, chiUsed, liveWall)
	}

	p := s.params()
	nextWall := liveWall - 4
	checkQidui := s.EnableQiduiDP && openMelds == 0
	baseStay := s.evalV1Core(v, b, hand13, e, openMelds, chiUsed, nextWall)
	baseStayV0 := s.evalAnalyticalV0(v, b, hand13, e, openMelds, chiUsed, nextWall)
	baseTol := 0.5 * float64(max(v.Config.BaseScore, 1))

	// Detect dead/weak Qidui odd singles so Qidui hands also evaluate non-adjacent live single swaps.
	hasWeakQSingle := false
	if checkQidui && e.MinShanten == 1 && e.QiduiShanten <= 2 {
		for t := range TileBai {
			if (hand13[t]&1) == 1 && b.Rem[t] <= 1 {
				hasWeakQSingle = true
				break
			}
		}
	}

	expDraw, sumP := 0.0, 0.0
	for t := range NumTileTypes {
		pt := b.WallProb[t]
		if pt <= 0 || hand13[t] >= 4 {
			continue
		}
		sumP += pt
		tt := Tile(t)
		valT := baseStay

		relevant := isTileRelevant(hand13, tt, checkQidui) || (hasWeakQSingle && t < TileBai && b.Rem[t] >= 2)
		if !relevant {
			expDraw += pt * valT
			continue
		}

		h14 := *hand13
		h14[tt]++

		if e.MinShanten == 2 {
			// Find top-2 improving discards by fast V0, then refine with exact evalV1Core (2->1->0!).
			best1D, best2D := -1, -1
			best1V0, best2V0 := math.Inf(-1), math.Inf(-1)
			var best1Ev, best2Ev Hand13Eval
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				hNext := h14
				hNext[d]--
				en := s.evalHand(&hNext, openMelds)
				imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
					en.MinShanten < 2 ||
					(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
					(checkQidui && en.QiduiShanten < e.QiduiShanten)
				if !imp {
					continue
				}
				v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall)
				if v0 > best1V0 {
					best2V0, best2D, best2Ev = best1V0, best1D, best1Ev
					best1V0, best1D, best1Ev = v0, d, en
				} else if v0 > best2V0 {
					best2V0, best2D, best2Ev = v0, d, en
				}
			}
			if best1D >= 0 {
				hNext := h14
				hNext[best1D]--
				if v1 := s.evalV1Core(v, b, &hNext, &best1Ev, openMelds, chiUsed, nextWall); v1 > valT {
					valT = v1
				}
				if best2D >= 0 && best2V0 >= best1V0-1.5*float64(max(v.Config.BaseScore, 1)) {
					hNext2 := h14
					hNext2[best2D]--
					if v1 := s.evalV1Core(v, b, &hNext2, &best2Ev, openMelds, chiUsed, nextWall); v1 > valT {
						valT = v1
					}
				}
			}
		} else {
			// e.MinShanten == 1: exact 1->0 tenpai/baotou draws + top-1 exact same-shanten (1->1->0) upgrade!
			bestSameD := -1
			bestSameV0 := math.Inf(-1)
			var bestSameEv Hand13Eval
			for d := range TileBai {
				if h14[d] == 0 || d == t {
					continue
				}
				hNext := h14
				hNext[d]--
				en := s.evalHand(&hNext, openMelds)
				imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
					en.MinShanten == 0 ||
					(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
					(checkQidui && en.QiduiShanten < e.QiduiShanten)
				if imp {
					vn := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall)
					if vn > valT {
						valT = vn
					}
				} else if en.MinShanten == 1 {
					v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, nextWall)
					if v0 > bestSameV0 {
						bestSameV0 = v0
						bestSameD = d
						bestSameEv = en
					}
				}
			}
			if bestSameD >= 0 && bestSameV0 > baseStayV0-baseTol {
				hNext := h14
				hNext[bestSameD]--
				if v1 := s.evalV1Core(v, b, &hNext, &bestSameEv, openMelds, chiUsed, nextWall); v1 > valT {
					valT = v1
				}
			}
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	// Preserve Qidui-safe S1 opponent-discard meld transitions at matched evalV1Core depth!
	expNext := expDraw
	qiduiProtected := p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2
	if p.EnableV1MeldBackup && s.EnableMelds && !qiduiProtected {
		mScale := p.V1MeldScale
		if mScale <= 0 {
			mScale = 0.55
		}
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
				bestM := expDraw
				bestMD := -1
				bestMV0 := math.Inf(-1)
				var bestMEv Hand13Eval
				for d := range TileBai {
					if hPeng[d] == 0 {
						continue
					}
					hNext := hPeng
					hNext[d]--
					en := s.evalHand(&hNext, openMelds+1)
					if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
						en.MinShanten < e.MinShanten || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
						if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); v0 > bestMV0 {
							bestMV0 = v0
							bestMD = d
							bestMEv = en
						}
					}
				}
				if bestMD >= 0 {
					hNext := hPeng
					hNext[bestMD]--
					if vn := s.evalV1Core(v, b, &hNext, &bestMEv, openMelds+1, chiUsed, nextWall); vn > bestM {
						bestM = vn
					}
				}
				if bestM > expDraw {
					pm := math.Min(0.24, 3.0*pt*mob*b.TableSuitMob[tt.Suit()]*mScale)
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
					bestMD := -1
					bestMV0 := math.Inf(-1)
					var bestMEv Hand13Eval
					for d := range TileBai {
						if hChi[d] == 0 {
							continue
						}
						hNext := hChi
						hNext[d]--
						en := s.evalHand(&hNext, openMelds+1)
						if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
							en.MinShanten < e.MinShanten || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
							if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed+1, nextWall); v0 > bestMV0 {
								bestMV0 = v0
								bestMD = d
								bestMEv = en
							}
						}
					}
					if bestMD >= 0 {
						hNext := hChi
						hNext[bestMD]--
						if vn := s.evalV1Core(v, b, &hNext, &bestMEv, openMelds+1, chiUsed+1, nextWall); vn > bestM {
							bestM = vn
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
					pm := math.Min(0.10, pt*mob*b.LeftSuitMob[tt.Suit()]*mScale)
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

	surv, loss := b.turnRisk(liveWall, -1, false)
	return surv*expNext - loss
}

// betterV0Child orders a surrogate shortlist, not final action values. Within
// eight FP32 epsilons at unit scale, keep the earlier (lower tile ID) candidate.
// FP noise in a V0 tie must not choose a materially different V1 continuation.
func (s *MathSolver) betterV0Child(challenger, incumbent float64) bool {
	if !(challenger > incumbent) {
		return false
	}
	return !(s.Params.EnableExactFiniteWall || s.Params.V2ChildTopK > 1) ||
		challenger-incumbent > 0x1p-20*math.Max(1, math.Abs(challenger))
}

// v2DrawChild refines the best K improving discards after one concrete draw.
// Equal V0 scores retain ascending tile order; only wall-draw children are widened.
func (s *MathSolver) v2DrawChild(v *GameView, b *TableBelief, h *Counts, e *Hand13Eval, ctx *HandSuitCtx, tt Tile, open, chi, wall, target int, checkQ bool, stay float64) float64 {
	h14 := *h
	h14[tt]++
	c14 := ctx.WithTileAdded(h, tt)
	k := min(3, max(1, s.Params.V2ChildTopK))
	var picks [3]Tile
	var values [3]float64
	n := 0
	for d := range TileBai {
		if h14[d] == 0 || Tile(d) == tt {
			continue
		}
		en := s.evalHandAfterDiscard(&c14, &h14, Tile(d), open)
		if !(s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQ) ||
			en.MinShanten < target || s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten) || checkQ && en.QiduiShanten < e.QiduiShanten) {
			continue
		}
		hn := h14
		hn[d]--
		score := s.evalV0WithEval(v, b, &hn, &en, open, chi, wall)
		j := n
		for j > 0 && s.betterV0Child(score, values[j-1]) {
			j--
		}
		if j >= k {
			continue
		}
		if n < k {
			n++
		}
		for l := n - 1; l > j; l-- {
			picks[l], values[l] = picks[l-1], values[l-1]
		}
		picks[j], values[j] = Tile(d), score
	}
	for _, d := range picks[:n] {
		hn := h14
		hn[d]--
		if score := s.evalV1(v, b, &hn, open, chi, wall); score > stay {
			stay = score
		}
	}
	return stay
}

// evalExactV2Sh2 computes the exact depth-matched 2-step Bellman contraction V2 = T(evalV1)
// for a 2-shanten hand: baseStay, improving wall draws (2->1), and opponent-discard Peng/Chi
// transitions all evaluate exact evalV1 (including S1 meld backup), guaranteeing zero depth
// mismatch and letting sh=2 decisions see exact 1->0 tenpai wait widths & Baotou entries.
func (s *MathSolver) evalExactV2Sh2(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	return s.evalExactV2AtSh(v, b, hand13, e, openMelds, chiUsed, liveWall, 2)
}

func (s *MathSolver) evalExactV2AtSh(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall, targetSh int) float64 {
	T := liveWall / 4
	if T <= 1 || e.MinShanten != targetSh {
		return s.evalV1(v, b, hand13, openMelds, chiUsed, liveWall)
	}
	p := s.params()
	nextWall := liveWall - 4
	checkQidui := s.EnableQiduiDP && openMelds == 0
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
		if isTileRelevant(hand13, tt, checkQidui) {
			valT = s.v2DrawChild(v, b, hand13, e, &ctx13, tt, openMelds, chiUsed, nextWall, targetSh, checkQidui, baseStay)
		}
		expDraw += pt * valT
	}
	if sumP > 0 {
		expDraw /= sumP
	}

	expNext := expDraw
	qiduiProtected := p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 && (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten)
	if p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2 {
		qiduiProtected = false
	}
	if p.EnableV1MeldBackup && s.EnableMelds && !qiduiProtected {
		mScale := p.V1MeldScale
		if mScale <= 0 {
			mScale = 0.55
		}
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
					en := s.evalHandAfterDiscard(&ctxPeng, &hPeng, Tile(d), openMelds+1)
					if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
						en.MinShanten < targetSh || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
						hNext := hPeng
						hNext[d]--
						if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed, nextWall); s.betterV0Child(v0, bestMV0) {
							bestMV0 = v0
							bestMD = d
						}
					}
				}
				if bestMD >= 0 {
					hNext := hPeng
					hNext[bestMD]--
					if v1 := s.evalV1(v, b, &hNext, openMelds+1, chiUsed, nextWall); v1 > expDraw {
						pm := math.Min(0.24, 3.0*pt*mob*b.TableSuitMob[tt.Suit()]*mScale)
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
						en := s.evalHandAfterDiscard(&ctxChi, &hChi, Tile(d), openMelds+1)
						if (s.Params.EnableBranchWiseS1Imp && e.branchGain(&en, s.EnableBaotouDP, false)) ||
							en.MinShanten < targetSh || (s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) {
							hNext := hChi
							hNext[d]--
							if v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds+1, chiUsed+1, nextWall); s.betterV0Child(v0, bestMV0) {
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
					pm := math.Min(0.10, pt*mob*b.LeftSuitMob[tt.Suit()]*mScale)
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
	surv, loss := b.turnRisk(liveWall, -1, false)
	return surv*expNext - loss
}

// evalBaotouBranchOnly computes only the Baotou continuation chains (Std-BT & Qidui-BT)
// using the exact same calibration as evalAnalyticalV0, ensuring V0(sh=0) >= V0(sh=1).
func (s *MathSolver) evalBaotouBranchOnly(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	_, pBT, _, pQBT := s.measureBranchAcceptance(b, hand13, e, openMelds, chiUsed)
	endVal := b.EndgameLoss(v, liveWall-4*T, false)
	j := e.Jokers
	piaoFactor := s.piaoUpsideFactor(j)

	p := s.params()
	stepOff := 0
	if b.HasFutureHazard {
		stepOff = max(0, (v.LiveWall()-liveWall)/4)
	}
	best := math.Inf(-1)
	if e.StdBTShanten <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
		btFan := 2.0 * piaoFactor
		btWinUtil := b.WinMult*btFan + (b.WinUtility(v, 1) - b.WinMult)
		pMidBT := 0.115
		pLastBT := 0.095
		if p.OpenBTLastRateBoost > 0 && openMelds >= 1 && j >= 1 {
			boost := p.OpenBTLastRateBoost * float64(min(openMelds, 2))
			pMidBT = clamp(pMidBT+boost*0.7, 0.115, 0.28)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.30)
		} else if p.EnableJokerConditionedV0 {
			if j >= 2 {
				boost := 0.042 * float64(min(j-1, 2))
				pMidBT = clamp(pMidBT+boost, 0.115, 0.24)
				pLastBT = clamp(pLastBT+boost, 0.095, 0.22)
			}
			if openMelds >= 1 && j >= 1 {
				mb := 0.010 * float64(min(openMelds, 2))
				pMidBT = clamp(pMidBT+mb, 0.115, 0.24)
				pLastBT = clamp(pLastBT+mb, 0.095, 0.22)
			}
		} else if p.OpenBaotouBoost > 0 && openMelds >= 1 && j >= 1 {
			boost := p.OpenBaotouBoost * float64(openMelds)
			pMidBT = clamp(pMidBT+boost, 0.115, 0.24)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.22)
		} else if p.J1OpenBaotouBoost > 0 && openMelds >= 1 && j == 1 {
			boost := p.J1OpenBaotouBoost * float64(min(openMelds, 2))
			pMidBT = clamp(pMidBT+boost, 0.115, 0.20)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.18)
		}
		pFirstBT := pBT
		if j == 0 {
			pLastBT = b.WallProb[TileBai]
			if e.StdBTShanten == 1 {
				pFirstBT = b.WallProb[TileBai]
			}
		}
		vBT := solveLinearChainBelief(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90, b, stepOff, liveWall, btWinUtil, endVal)
		if vBT > best {
			best = vBT
		}
	}
	if s.EnableQiduiDP && openMelds == 0 && e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TileBai] > 0) &&
		!(p.QiduiDisableAtJ1M0 && j >= 1 && e.QiduiShanten >= 2) {
		quadMult := float64(int(1) << min(e.Quads, 3))
		qbtFan := 4.0 * quadMult * piaoFactor
		qbtWinUtil := b.WinMult*qbtFan + (b.WinUtility(v, 1) - b.WinMult)
		qScale := 1.0
		if p.QiduiRateScale > 0 && (!p.QiduiScaleJ1Only || j >= 1) {
			qScale = p.QiduiRateScale
		}
		if j >= 2 && p.QiduiRateScaleJ2 > 0 {
			qScale = p.QiduiRateScaleJ2
		}
		pMidQBT := 0.085 * qScale
		pLastQ := 0.065 * qScale
		pFirstQBT := pQBT
		if j >= 1 && p.QiduiFirstStepScale > 0 {
			pFirstQBT *= p.QiduiFirstStepScale
		}
		if j == 0 {
			pLastQ = b.WallProb[TileBai]
			if e.QiduiBTShan == 1 {
				pFirstQBT = b.WallProb[TileBai]
			}
		}
		vQBT := solveLinearChainBelief(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQ, 0.90, b, stepOff, liveWall, qbtWinUtil, endVal)
		if vQBT > best {
			best = vQBT
		}
	}
	return best
}

func (s *MathSolver) piaoUpsideFactor(j int) float64 {
	if s.EnablePiao {
		switch {
		case j >= 4:
			return 2.15 // 4白板 (x2) + realistic piao upside
		case j == 3:
			return 1.25
		case j == 2:
			return 1.10
		case j == 1:
			return 1.02
		}
		return 1.0
	}
	if j >= 4 {
		return 2.0
	}
	return 1.0
}

// evalAnalyticalV0 solves the calibrated finite-horizon absorbing Markov chain across
// all 4 Hangzhou Mahjong branches (Std, Std-BT, Qidui, Qidui-BT).
// Transition probabilities are strictly calibrated to match evalTenpai13/evalBaotou13 at s=0
// so V0(s=0) >= V0(s=1) >= V0(s=2) >= V0(s=3) holds monotonically!
func (s *MathSolver) evalAnalyticalV0(v *GameView, b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed, liveWall int) float64 {
	T := liveWall / 4
	if T <= 0 {
		return b.EndgameLoss(v, liveWall, false)
	}
	if e.Baotou && s.EnableBaotouDP {
		return s.evalBaotou13(v, b, hand13, openMelds, 0, 0, liveWall, false, 1)
	}
	if e.MinShanten == 0 {
		return s.evalTenpai13(v, b, hand13, e, openMelds, chiUsed, liveWall, false)
	}

	pStd, pBT, pQ, pQBT := s.measureBranchAcceptance(b, hand13, e, openMelds, chiUsed)
	endVal := b.EndgameLoss(v, liveWall-4*T, false)
	j := e.Jokers
	piaoFactor := s.piaoUpsideFactor(j)
	p := s.params()

	// Optional fast O(34) shape-quality modulation (distinguishes live ryanmen & connected
	// middle tiles from dead terminals/kanchan at shanten >= 1, especially crucial for 0-joker hands).
	pMidStd, pLastStd, pWinStd := 0.22, 0.16, 0.105
	if p.CalibrateV0StdSpeed {
		// V6-B: Empirical 240-table Joker-calibrated Std transition rates!
		switch {
		case j == 0:
			pMidStd, pLastStd, pWinStd = 0.22, 0.16, 0.095
		case j == 1:
			pMidStd, pLastStd, pWinStd = 0.31, 0.23, 0.145
		default:
			pMidStd, pLastStd, pWinStd = 0.38, 0.29, 0.205
		}
	} else if p.EnableJokerConditionedV0 {
		switch {
		case j == 0:
			pMidStd, pLastStd, pWinStd = 0.195, 0.138, 0.072
		case j == 1:
			if !p.JokerV0KeepJ1Baseline {
				pMidStd, pLastStd, pWinStd = 0.235, 0.175, 0.138
			}
		case j == 2:
			pMidStd, pLastStd, pWinStd = 0.265, 0.210, 0.195
		default:
			pMidStd, pLastStd, pWinStd = 0.300, 0.250, 0.250
		}
		if openMelds > 0 && (!p.JokerV0KeepJ1Baseline || j != 1) {
			pMidStd = clamp(pMidStd-0.012*float64(openMelds), 0.14, 0.32)
		}
	}
	shapeQ := 0.0
	if p.EnableShapeQuality && p.ShapeWeight > 0 {
		shapeQ = evalShapeQuality(hand13, b)
		w := p.ShapeWeight
		pMidStd = clamp(pMidStd*(1.0+w*0.50*shapeQ), 0.12, 0.36)
		pLastStd = clamp(pLastStd*(1.0+w*0.85*shapeQ), 0.08, 0.30)
		pWinStd = clamp(pWinStd*(1.0+w*1.15*shapeQ), 0.04, 0.28)
	}

	// Branch 1: Standard Pinghu
	stepOff := 0
	if b.HasFutureHazard {
		stepOff = max(0, (v.LiveWall()-liveWall)/4)
	}
	vStd := math.Inf(-1)
	if !(v.Config.YouCaiBiKao && j > 0) {
		var stdWinUtil float64
		if p.EnableJokerConditionedV0 {
			stdFanF := 1.0
			switch {
			case j >= 4:
				stdFanF = 2.0
			case j == 3:
				stdFanF = 1.80
			case j == 2:
				stdFanF = 1.45
			case j == 1:
				if !p.JokerV0KeepJ1Baseline {
					if e.StdBTShanten <= 2 {
						stdFanF = 1.22
					} else {
						stdFanF = 1.12
					}
				}
			}
			stdWinUtil = b.WinMult*stdFanF + (b.WinUtility(v, 1) - b.WinMult)
		} else {
			stdFan := 1
			if j >= 4 {
				stdFan = 2
			}
			stdWinUtil = b.WinUtility(v, stdFan)
		}
		vStd = solveLinearChainBelief(T, e.StdShanten, pStd, pMidStd, pLastStd, pWinStd, b, stepOff, liveWall,
			stdWinUtil, endVal)
	}

	// Branch 2: Standard Baotou (calibrated to realistic clean-meld completion rates:
	// pMid=0.115, pLast=0.095 when j>=1, bottleneck WallProb[TileBai] when j==0!)
	vBT := math.Inf(-1)
	if s.EnableBaotouDP && e.StdBTShanten <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
		btFan := 2.0 * piaoFactor
		btWinUtil := b.WinMult*btFan + (b.WinUtility(v, 1) - b.WinMult)
		if j == 0 && p.ZeroJokerSpeedBoost && e.StdBTShanten >= 2 && p.ZeroJokerBTDamp > 0 && p.ZeroJokerBTDamp < 1.0 {
			btWinUtil *= p.ZeroJokerBTDamp
		}
		pMidBT := 0.115
		pLastBT := 0.095
		if p.OpenBTLastRateBoost > 0 && openMelds >= 1 && j >= 1 {
			boost := p.OpenBTLastRateBoost * float64(min(openMelds, 2))
			pMidBT = clamp(pMidBT+boost*0.7, 0.115, 0.28)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.30)
		} else if p.EnableJokerConditionedV0 {
			if j >= 2 {
				boost := 0.042 * float64(min(j-1, 2))
				pMidBT = clamp(pMidBT+boost, 0.115, 0.24)
				pLastBT = clamp(pLastBT+boost, 0.095, 0.22)
			}
			if openMelds >= 1 && j >= 1 {
				mb := 0.010 * float64(min(openMelds, 2))
				pMidBT = clamp(pMidBT+mb, 0.115, 0.24)
				pLastBT = clamp(pLastBT+mb, 0.095, 0.22)
			}
		} else if p.OpenBaotouBoost > 0 && openMelds >= 1 && j >= 1 {
			boost := p.OpenBaotouBoost * float64(openMelds)
			pMidBT = clamp(pMidBT+boost, 0.115, 0.24)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.22)
		} else if p.J1OpenBaotouBoost > 0 && openMelds >= 1 && j == 1 {
			boost := p.J1OpenBaotouBoost * float64(min(openMelds, 2))
			pMidBT = clamp(pMidBT+boost, 0.115, 0.20)
			pLastBT = clamp(pLastBT+boost, 0.095, 0.18)
		}
		if p.ShapeOnBaotou && p.EnableShapeQuality && p.ShapeWeight > 0 {
			w := p.ShapeWeight
			pMidBT = clamp(pMidBT*(1.0+w*0.55*shapeQ), 0.07, 0.19)
			pLastBT = clamp(pLastBT*(1.0+w*0.80*shapeQ), 0.05, 0.17)
		}
		pFirstBT := pBT
		if j == 0 {
			pLastBT = b.WallProb[TileBai]
			if e.StdBTShanten == 1 {
				pFirstBT = b.WallProb[TileBai]
			}
		}
		vBT = solveLinearChainBelief(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90, b, stepOff, liveWall,
			btWinUtil, endVal)
	}

	// Branch 3 & 4: Qidui & Qidui-Baotou (closed hands only, no melding -> lower step rates!)
	vQ := math.Inf(-1)
	vQBT := math.Inf(-1)
	if s.EnableQiduiDP && openMelds == 0 && e.QiduiShanten <= 4 &&
		!(p.QiduiDisableAtJ1M0 && j >= 1 && e.QiduiShanten >= 2) {
		quadMult := float64(int(1) << min(e.Quads, 3))
		qFan := 2.0 * quadMult
		if j == 4 {
			qFan *= 2.0
		}
		qWinUtil := b.WinMult*qFan + (b.WinUtility(v, 1) - b.WinMult)
		qScale := 1.0
		if p.QiduiRateScale > 0 && (!p.QiduiScaleJ1Only || j >= 1) {
			qScale = p.QiduiRateScale
		}
		if j >= 2 && p.QiduiRateScaleJ2 > 0 {
			qScale = p.QiduiRateScaleJ2
		}
		pMidQ, pLastQ, pWinQ := 0.13*qScale, 0.09*qScale, 0.055*qScale
		if p.QiduiDeadPenalty {
			// Measure average live copies behind our odd single tiles (dead singles cannot pair without a joker!).
			liveSingles, deadSingles, oddTotal := 0, 0, 0
			for t := range TileBai {
				if (hand13[t] & 1) == 1 {
					oddTotal++
					if b.Rem[t] == 0 {
						deadSingles++
					} else if b.Rem[t] >= 2 {
						liveSingles++
					}
				}
			}
			if oddTotal > 0 {
				qQual := clamp(float64(liveSingles-2*deadSingles)/float64(oddTotal), -0.55, 0.35)
				pMidQ = clamp(pMidQ*(1.0+0.35*qQual), 0.04, 0.18)
				pLastQ = clamp(pLastQ*(1.0+0.50*qQual), 0.025, 0.14)
				pWinQ = clamp(pWinQ*(1.0+0.60*qQual), 0.015, 0.09)
			}
		}
		if j >= 1 && p.QiduiFirstStepScale > 0 {
			pQ *= p.QiduiFirstStepScale
		}
		vQ = solveLinearChainBelief(T, e.QiduiShanten, pQ, pMidQ, pLastQ, pWinQ, b, stepOff, liveWall,
			qWinUtil, endVal)

		if s.EnableBaotouDP && e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TileBai] > 0) {
			qbtFan := 4.0 * quadMult * piaoFactor
			qbtWinUtil := b.WinMult*qbtFan + (b.WinUtility(v, 1) - b.WinMult)
			pMidQBT := 0.085 * qScale
			pLastQBT := 0.065 * qScale
			pFirstQBT := pQBT
			if j >= 1 && p.QiduiFirstStepScale > 0 {
				pFirstQBT *= p.QiduiFirstStepScale
			}
			if j == 0 {
				pLastQBT = b.WallProb[TileBai]
				if e.QiduiBTShan == 1 {
					pFirstQBT = b.WallProb[TileBai]
				}
			}
			vQBT = solveLinearChainBelief(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQBT, 0.90, b, stepOff, liveWall,
				qbtWinUtil, endVal)
		}
	}

	// Smooth top-2 combination (preserves dual-path optionality without breaking monotonicity).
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

// solveLinearChainBelief dispatches to non-homogeneous competing risks when enabled (V5-H5),
// or exact homogeneous solveLinearChain for frozen V2/V3/V4 bit-identity.
func solveLinearChainBelief(T, s int, pFirst, pMid, pLast, pTenpaiWin float64, b *TableBelief, stepOff, liveWall int, winUtil, endVal float64) float64 {
	if !b.HasFutureHazard && b.bare == nil {
		return solveLinearChain(T, s, pFirst, pMid, pLast, pTenpaiWin, b.SurvTurn, b.OppLossTurn, winUtil, endVal)
	}
	if T <= 0 {
		return endVal
	}
	if s > T {
		reach := 1.0
		total := 0.0
		for step := range T {
			surv, loss := b.turnRisk(liveWall-4*step, stepOff+step, false)
			total -= reach * loss
			reach *= surv
		}
		return total + reach*endVal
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

	for step := range T {
		aliveProb := 0.0
		for k := 0; k <= s; k++ {
			aliveProb += prob[k]
		}
		if aliveProb < 1e-9 {
			break
		}
		surv, oppLoss := b.turnRisk(liveWall-4*step, stepOff+step, false)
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
func (s *MathSolver) measureBranchAcceptance(b *TableBelief, hand13 *Counts, e *Hand13Eval, openMelds, chiUsed int) (pStd, pBT, pQ, pQBT float64) {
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
	if s.params().SmartMeldBonusQidui && applyQiduiMeldDamp {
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
		if !isTileRelevant(hand13, tt, false) {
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

		if s.EnableMelds && (stdImp || btImp) {
			mob := discardMobility(tt)
			meldBonus := 0.0
			if hand13[t] >= 2 {
				meldBonus += 1.25 * pt * mob * b.TableSuitMob[suit]
			}
			if chiUsed < MaxChiMelds && HasChiOption(hand13, tt) {
				meldBonus += 0.45 * pt * mob * b.LeftSuitMob[suit]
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
		ev := s.evalHandAfterDiscard(&ctx14, h14, Tile(d), openMelds)
		val := s.evalV0WithEval(v, b, &h13, &ev, openMelds, chiUsed, liveWall)
		if val > best {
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

// bestDiscardV1Core picks the top-2 discards by fast V0 and evaluates them at matched evalV1Core
// depth (including checkUpgrade=true for 0-shanten BTSh==1), eliminating V0/V1 depth mismatch in evalGangEV.
func (s *MathSolver) bestDiscardV1Core(v *GameView, b *TableBelief, h14 *Counts, openMelds, chiUsed, liveWall int) float64 {
	ctx14 := NewHandSuitCtx(h14)
	best1D, best2D := -1, -1
	best1V0, best2V0 := math.Inf(-1), math.Inf(-1)
	var best1Ev, best2Ev Hand13Eval
	for d := range TileBai {
		if h14[d] == 0 {
			continue
		}
		h13 := *h14
		h13[d]--
		ev := s.evalHandAfterDiscard(&ctx14, h14, Tile(d), openMelds)
		val := s.evalV0WithEval(v, b, &h13, &ev, openMelds, chiUsed, liveWall)
		if val > best1V0 {
			best2V0, best2D, best2Ev = best1V0, best1D, best1Ev
			best1V0, best1D, best1Ev = val, d, ev
		} else if val > best2V0 {
			best2V0, best2D, best2Ev = val, d, ev
		}
	}
	if best1D < 0 {
		if h14[TileBai] > 0 {
			h13 := *h14
			h13[TileBai]--
			return s.evalV0(v, b, &h13, openMelds, chiUsed, liveWall)
		}
		return math.Inf(-1)
	}
	evalOne := func(d int, ev *Hand13Eval) float64 {
		h13 := *h14
		h13[d]--
		return s.evalV1Core(v, b, &h13, ev, openMelds, chiUsed, liveWall)
	}
	best := evalOne(best1D, &best1Ev)
	if best2D >= 0 && best2V0 >= best1V0-2.0*float64(max(v.Config.BaseScore, 1)) {
		if v2 := evalOne(best2D, &best2Ev); v2 > best {
			best = v2
		}
	}
	return best
}

// evalImmediateDrawV0 computes T_draw(V0) (or T_draw(V1Core) when useV1=true):
// the exact expected value of drawing 1 tile RIGHT NOW (0 opponent draws before this draw),
// acting optimally (Hu / Piao / Discard), and entering the post-discard state at matched depth.
func (s *MathSolver) evalImmediateDrawV0(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall, chainCount, chainPiao int) float64 {
	return s.evalImmediateDraw(v, b, hand13, openMelds, chiUsed, liveWall, chainCount, chainPiao, false)
}

func (s *MathSolver) evalImmediateDraw(v *GameView, b *TableBelief, hand13 *Counts, openMelds, chiUsed, liveWall, chainCount, chainPiao int, useV1 bool) float64 {
	if liveWall <= 0 {
		return b.DrawValue
	}
	e := s.evalHand(hand13, openMelds)
	remAfterDraw := liveWall - 1

	// If already in Baotou, immediate draw wins 100%!
	ctx13 := NewHandSuitCtx(hand13)
	if e.Baotou && s.EnableBaotouDP {
		expVal, sumP := 0.0, 0.0
		for t := range NumTileTypes {
			pt := b.WallProb[t]
			if pt <= 0 || hand13[t] >= 4 {
				continue
			}
			tt := Tile(t)
			huRes := ctx13.EvalHuAfterDraw(hand13, tt, openMelds, chainCount, chainPiao, v.Config)
			val := b.WinUtility(v, huRes.Fan)
			if s.EnablePiao && remAfterDraw >= 4 && (tt == TileBai || hand13[TileBai] >= 2) {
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

	deepPassSh2 := useV1 && s.Params.EnablePassV1AtSh2 && s.Params.EnableV1MeldAtSh2
	deepPassSh3 := useV1 && s.Params.EnableV1MeldAndPassAtSh3 && s.Params.EnableV1Shanten3
	var baseNoImp float64
	if deepPassSh2 && e.MinShanten == 2 || deepPassSh3 && e.MinShanten == 3 {
		baseNoImp = s.evalV1(v, b, hand13, openMelds, chiUsed, remAfterDraw)
	} else if useV1 && e.MinShanten == 1 && s.Params.UsePassSh1S1Scale {
		baseNoImp = s.evalV1CoreWithScale(v, b, hand13, &e, openMelds, chiUsed, remAfterDraw, max(0, s.Params.PassSh1S1Scale))
	} else if useV1 {
		baseNoImp = s.evalV1Core(v, b, hand13, &e, openMelds, chiUsed, remAfterDraw)
	} else {
		baseNoImp = s.evalV0WithEval(v, b, hand13, &e, openMelds, chiUsed, remAfterDraw)
	}
	canSwitch := s.Params.EnableImmDrawTenpaiSwitch && s.Params.EnableExactTenpaiUp && e.MinShanten == 0 && remAfterDraw >= 4 && narrowWinMass(v, b, hand13, &ctx13, openMelds, chainCount, chainPiao)
	var staticStay float64
	if canSwitch {
		staticStay = s.evalTenpai13(v, b, hand13, &e, openMelds, chiUsed, remAfterDraw, false)
	}
	checkQidui := s.EnableQiduiDP && openMelds == 0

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
				if s.EnableUpgradeBaotou && s.EnableBaotouDP && remAfterDraw >= 4 && (hand13[TileBai] > 0 || tt == TileBai) {
					if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, remAfterDraw); ok && btVal > val {
						val = btVal
					}
				}
			} else if s.EnableBaotouDP && e.MinBTShanten == 1 && (tt == TileBai || isTileRelevant(hand13, tt, checkQidui)) {
				if btVal, ok := s.bestBaotouUpgrade(v, b, hand13, tt, openMelds, remAfterDraw); ok && btVal > val {
					val = btVal
				}
			}
			if canSwitch && !huRes.CanHu && tt != TileBai && isTileRelevant(hand13, tt, checkQidui) {
				if sw := s.bestStaticWaitSwitch(v, b, hand13, &ctx13, tt, openMelds, chiUsed, remAfterDraw, staticStay); sw > staticStay+.5 && sw > val {
					val = sw
				}
			}
		} else if isTileRelevant(hand13, tt, checkQidui) {
			h14 := *hand13
			h14[tt]++
			ctx14 := ctx13.WithTileAdded(hand13, tt)
			qiduiNear := checkQidui && e.QiduiShanten <= 2
			allowSame := s.params().SameShantenImmDraw && e.MinShanten == 1 && !qiduiNear
			allowQQuad := s.params().SameShantenImmDraw && checkQidui
			if useV1 && (e.MinShanten == 2 || deepPassSh2 && e.MinShanten == 3 || deepPassSh3 && e.MinShanten == 4) {
				// Rank children per tile, then buy one deeper evaluation, not one per discard.
				bestD := -1
				bestV0 := math.Inf(-1)
				var bestEv Hand13Eval
				for d := range TileBai {
					if h14[d] == 0 || d == t {
						continue
					}
					en := s.evalHandAfterDiscard(&ctx14, &h14, Tile(d), openMelds)
					imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
						en.MinShanten < e.MinShanten ||
						(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
						(checkQidui && en.QiduiShanten < e.QiduiShanten)
					if !imp {
						continue
					}
					hNext := h14
					hNext[d]--
					v0 := s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, remAfterDraw)
					if s.betterV0Child(v0, bestV0) {
						bestV0 = v0
						bestD = d
						bestEv = en
					}
				}
				if bestD >= 0 {
					hNext := h14
					hNext[bestD]--
					var vNext float64
					if !bestEv.Baotou && (deepPassSh2 && bestEv.MinShanten == 2 || deepPassSh3 && e.MinShanten == 4 && bestEv.MinShanten == 3) {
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
					en := s.evalHandAfterDiscard(&ctx14, &h14, Tile(d), openMelds)
					imp := (s.Params.EnableBranchWiseDrawImp && e.branchGain(&en, s.EnableBaotouDP, checkQidui)) ||
						en.MinShanten < e.MinShanten ||
						(s.EnableBaotouDP && (en.Baotou || en.MinBTShanten < e.MinBTShanten)) ||
						(checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)))
					sameImp := allowSame && en.MinShanten == e.MinShanten
					if !imp && !sameImp {
						continue
					}
					hNext := h14
					hNext[d]--
					var vNext float64
					if useV1 {
						vNext = s.evalV1Core(v, b, &hNext, &en, openMelds, chiUsed, remAfterDraw)
					} else {
						vNext = s.evalV0WithEval(v, b, &hNext, &en, openMelds, chiUsed, remAfterDraw)
					}
					if vNext > val {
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

// w2MeldSkip keeps the two best non-baotou sh=3 discards of ONE claim at
// raw V0. Nonselected sh=3 discards cannot compete at a cheaper depth.
func (s *MathSolver) w2MeldSkip(v *GameView, b *TableBelief, hand *Counts, ctx *HandSuitCtx, open, chi, wall int) uint64 {
	var skip uint64
	first, second := NoTile, NoTile
	vFirst, vSecond := math.Inf(-1), math.Inf(-1)
	for d := range TileBai {
		if hand[d] == 0 {
			continue
		}
		e := s.evalHandAfterDiscard(ctx, hand, Tile(d), open)
		if e.Baotou || e.MinShanten != 3 {
			continue
		}
		child := *hand
		child[d]--
		v0 := s.evalV0WithEval(v, b, &child, &e, open, chi, wall)
		skip |= 1 << d
		if s.betterV0Child(v0, vFirst) {
			vSecond, second = vFirst, first
			vFirst, first = v0, Tile(d)
		} else if s.betterV0Child(v0, vSecond) {
			vSecond, second = v0, Tile(d)
		}
	}
	if first != NoTile {
		skip &^= 1 << first
	}
	if second != NoTile {
		skip &^= 1 << second
	}
	return skip
}

// decideResponsePeng compares Pass (T_draw V0) vs Peng (max_d V0) vs Ming-Gang (T_gang V0).
func (s *MathSolver) decideResponsePeng(v *GameView, b *TableBelief) Action {
	return s.decideResponsePengWithEV(v, b, nil)
}

func (s *MathSolver) decideResponsePengWithEV(v *GameView, b *TableBelief, evOut *ActionEVResult) Action {
	if !s.EnableMelds || v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai {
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
	p := s.params()
	useV1Meld := p.EnableV1MeldDecision
	passVal := s.pengPassValue(v, b, openMelds, chiUsed, liveWall, cCount, cPiao, inOwnCircle, useV1Meld)
	chiFloor := math.Inf(-1)
	if p.EnablePassPengChiOption && upstreamPair(v) && chiUsed < MaxChiMelds {
		// Two in hand and one in the river leave at most one elsewhere. No
		// opponent can preempt the next chi window, even at zero live wall.
		if opts := LegalChiOptions(&v.Hand, target); len(opts) != 0 {
			act, val := s.bestChiOption(v, b, opts, openMelds, chiUsed, liveWall, passVal, true)
			if act.Kind == ActChi {
				chiFloor = val
			}
		}
	}

	bestAct := Action{Kind: ActPass}
	bestVal := passVal

	// V4-A: Meld-to-Piao — live server allows Peng -> discard 白板 -> 财飘 (x4) whenever pre-meld hand is Baotou!
	eCur := s.evalHand(&v.Hand, openMelds)
	preMeldBT := p.EnableMeldToPiao && v.Hand[TileBai] >= 2 && eCur.Baotou

	// Evaluate PENG at matched V0 or V1Core depth!
	hPeng := v.Hand
	hPeng[target] -= 2
	ctxPeng := NewHandSuitCtx(&hPeng)
	// At T < 2 the existing core already returns the exact same terminal
	// value as V1; do not prune safe discards in a terminal V0 tie.
	deepMeld3 := useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8
	var skip uint64
	if deepMeld3 {
		skip = s.w2MeldSkip(v, b, &hPeng, &ctxPeng, openMelds+1, chiUsed, liveWall)
	}
	bestPengVal := math.Inf(-1)
	for d := range NumTileTypes {
		if hPeng[d] == 0 || skip&(1<<d) != 0 {
			continue
		}
		h13 := hPeng
		h13[d]--
		var val float64
		if d == TileBai {
			if (inOwnCircle || preMeldBT) && s.EnablePiao && liveWall >= 4 && ctxPeng.EvalAfterDiscard(&hPeng, TileBai, openMelds+1).Baotou {
				nc, np := 1, 1
				if inOwnCircle {
					nc, np = v.ChainCount+1, v.ChainPiao+1
				}
				val = s.evalBaotou13(v, b, &h13, openMelds+1, nc, np, liveWall, true, 2)
			} else {
				continue
			}
		} else {
			en := s.evalHandAfterDiscard(&ctxPeng, &hPeng, Tile(d), openMelds+1)
			if (p.BaotouSkipPeng || p.EnableExactMeldBaotou) && en.Baotou {
				val = s.evalBaotou13(v, b, &h13, openMelds+1, 0, 0, liveWall, false, 2)
			} else if useV1Meld {
				if !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
					val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed, liveWall, true)
				} else if !en.Baotou && (p.EnableV1MeldAtSh2 && en.MinShanten == 2 ||
					deepMeld3 && en.MinShanten == 3) {
					val = s.evalV1(v, b, &h13, openMelds+1, chiUsed, liveWall)
				} else {
					val = s.evalV1Core(v, b, &h13, &en, openMelds+1, chiUsed, liveWall)
				}
			} else if p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
				val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed, liveWall, true)
			} else {
				val = s.evalV0WithEval(v, b, &h13, &en, openMelds+1, chiUsed, liveWall)
			}
			if s.EnableFeedingModel {
				if p.EnableMeldEvalConsistency && p.DynamicDefenseFeed {
					val -= b.FeedingPenaltyDynamic(v, Tile(d), s.postMeldDefMult(v, &en))
				} else {
					val -= b.FeedingPenalty(v, Tile(d))
				}
			}
			if v.Hand[TileBai] >= 1 && p.JokerPengBonus != 0 {
				if en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten {
					val += p.JokerPengBonus
				}
			}
		}
		if val > bestPengVal {
			bestPengVal = val
		}
	}
	if p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang {
		bestPengVal = math.Max(bestPengVal, s.responsePostMeldGang(v, b, &hPeng, MeldPeng, target, target, eCur.Baotou, 0))
	}
	if evOut != nil {
		evOut.PassEV = math.Max(passVal, chiFloor)
		evOut.PassSet = true
		evOut.PengEV = bestPengVal - p.PengCallMargin
		if !math.IsInf(chiFloor, -1) {
			evOut.PengEV = math.Min(evOut.PengEV, bestPengVal)
		}
		evOut.PengSet = true
	}
	if beatsCallAlternatives(bestPengVal, bestVal, p.PengCallMargin, chiFloor) {
		bestVal = bestPengVal
		bestAct = Action{Kind: ActPeng, Tile: target}
	}

	if s.EnableGangChain && v.Hand[target] == 3 && liveWall > 0 {
		// The existing call hurdle is 0.15 raw utility, not the nonready
		// exposure cost (0.15 * base) charged inside mingGangEV.
		mgVal := s.mingGangEV(v, b, &eCur)
		if evOut != nil {
			evOut.MingGangEV = mgVal - 0.15
			evOut.MingGangSet = true
		}
		if beatsCallAlternatives(mgVal, bestVal, 0.15, chiFloor) {
			bestAct = Action{Kind: ActMingGang, Tile: target}
		}
	}

	return bestAct
}

func (s *MathSolver) mingGangEV(v *GameView, b *TableBelief, eCur *Hand13Eval) float64 {
	p := s.params()
	open := len(v.Melds[v.Seat])
	h := v.Hand
	h[v.LastDiscard] -= 3
	e := s.evalHand(&h, open+1)
	if !e.Baotou {
		qGuard := 1
		if e.MinShanten > 0 {
			if !p.EnableFreeMingGang || (v.CatchPlay && v.GodDiscarderSeat != v.Seat) {
				return math.Inf(-1)
			}
			qGuard = 2
		}
		if open == 0 && s.EnableQiduiDP && eCur.QiduiShanten <= qGuard {
			return math.Inf(-1)
		}
	}
	chain, piao := 1, 0
	if v.CatchPlay && v.GodDiscarderSeat == v.Seat {
		chain, piao = v.ChainCount+1, v.ChainPiao
	}
	val := s.gangReplacementEV(v, b, h, e, open+1, CountChiMelds(v.Melds[v.Seat]), chain, piao, p.EnableFreeMingGang && s.EnablePiao, true)
	if !e.Baotou && e.MinShanten > 0 {
		val -= 0.15 * float64(max(v.Config.BaseScore, 1))
	}
	return val
}

// Materialize the same public discard turn as a real claim. In particular the
// river loses its tail: unseen stock is conserved, but its Bayesian weighting
// and the opponent hazard inferred from that river need not be.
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

func (s *MathSolver) responsePostMeldGang(v *GameView, belief *TableBelief, h *Counts, kind MeldKind, c0, c1 Tile, wasBaotou bool, chiQuotaPenalty float64) float64 {
	p := s.params()
	strict := p.EnableBaotouPostMeldGang
	if (!strict && !p.EnableResponsePostMeldGang) || !p.EnablePostMeldGang || !s.EnableGangChain || v.LiveWall() <= 0 ||
		(v.CatchPlay && v.GodDiscarderSeat != v.Seat) || len(v.Melds[v.Seat]) >= 4 || s.postGangSource < 0 {
		return math.Inf(-1)
	}
	an := LegalAnGangs(h)
	// Only old peng melds can be upgraded in this comparison. A fresh
	// same-target peng followed by bu is already the direct ming option.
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
	// B conditions on the claim. W3 instead prices every alternative with
	// the parent's belief, but still uses the actual post-claim hand and chain.
	if !strict {
		rebuilt := BuildBeliefWithParams(&post, &p)
		belief = &rebuilt
	}
	best := math.Inf(-1)
	for _, g := range an {
		best = math.Max(best, s.evalGangAtQuota(&post, belief, g, true, chiQuotaPenalty, strict))
	}
	for _, g := range bu {
		if kind == MeldPeng && g == v.LastDiscard {
			continue
		}
		best = math.Max(best, s.evalGangAtQuota(&post, belief, g, false, chiQuotaPenalty, strict))
	}
	return best
}

func (s *MathSolver) pengPassValue(v *GameView, b *TableBelief, openMelds, chiUsed, liveWall, cCount, cPiao int, inOwnCircle, useV1Meld bool) float64 {
	p := s.params()
	turnsToMe := (v.Seat - v.LastDiscardSeat + 4) % 4
	oppDrawsBeforeMe := turnsToMe - 1

	survBeforeMe := 1.0
	lossBeforeMe := 0.0
	steps := oppDrawsBeforeMe
	if p.EnableExactFiniteWall {
		steps = min(max(0, steps), max(0, liveWall))
	}
	for step := 1; step <= steps; step++ {
		o := (v.LastDiscardSeat + step) % 4
		lam, fan := b.opponentDrawRisk((v.LastDiscardSeat+1)&3, o, liveWall, inOwnCircle)
		lossCost := b.LossMult[o] * fan
		if p.EnableMeldEvalConsistency || p.EnableExactCompetingRisk {
			lossCost = b.opponentWinCost(v, o, fan, true)
		}
		lossBeforeMe += survBeforeMe * lam * lossCost
		survBeforeMe *= (1.0 - lam)
	}
	nextVal := b.DrawValue
	if !p.EnableExactFiniteWall || liveWall > steps {
		nextVal = s.evalImmediateDraw(v, b, &v.Hand, openMelds, chiUsed, liveWall-steps, cCount, cPiao, useV1Meld)
	}
	return survBeforeMe*nextVal - lossBeforeMe
}

// A negative/unknown discard seat must not become "upstream" for seat zero.
func upstreamPair(v *GameView) bool {
	return v.LastDiscardSeat == (v.Seat+3)%4 && (!v.CatchPlay || v.GodDiscarderSeat == v.Seat) &&
		v.LastDiscard.IsSuited() && v.Hand[v.LastDiscard] >= 2
}

// The margin is a hurdle over drawing (or the already-selected peng for a
// ming-gang). A chi that would actually be called competes at its raw value.
func beatsCallAlternatives(value, baseline, margin, chiFloor float64) bool {
	return value > baseline+margin && value > chiFloor
}

// decideResponseChi compares Pass (T_draw V0) vs every legal Chi option (max_d V0).
func (s *MathSolver) decideResponseChi(v *GameView, b *TableBelief) Action {
	return s.decideResponseChiWithEV(v, b, nil)
}

func (s *MathSolver) decideResponseChiWithEV(v *GameView, b *TableBelief, evOut *ActionEVResult) Action {
	if !s.EnableMelds || v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai {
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

	p := s.params()
	useV1Meld := p.EnableV1MeldDecision
	passVal := s.evalImmediateDraw(v, b, &v.Hand, openMelds, chiUsed, liveWall, cCount, cPiao, useV1Meld)
	if evOut != nil {
		evOut.PassEV = passVal
		evOut.PassSet = true
	}
	exactArgmax := p.EnableExactChiArgmax || (p.EnablePassPengChiOption && upstreamPair(v))
	act, _ := s.bestChiOptionWithEV(v, b, opts, openMelds, chiUsed, liveWall, passVal, exactArgmax, evOut)
	return act
}

// Return the action that this chi window would take and its raw continuation
// value. The exact policy ranks calls before comparing to pass; the frozen
// policy charges the margin again whenever a later option challenges the first.
func (s *MathSolver) bestChiOption(v *GameView, b *TableBelief, opts [][2]Tile, openMelds, chiUsed, liveWall int, passVal float64, exactArgmax bool) (Action, float64) {
	return s.bestChiOptionWithEV(v, b, opts, openMelds, chiUsed, liveWall, passVal, exactArgmax, nil)
}

func (s *MathSolver) bestChiOptionWithEV(v *GameView, b *TableBelief, opts [][2]Tile, openMelds, chiUsed, liveWall int, passVal float64, exactArgmax bool, evOut *ActionEVResult) (Action, float64) {
	p := s.params()
	useV1Meld := p.EnableV1MeldDecision
	inOwnCircle := v.CatchPlay && v.GodDiscarderSeat == v.Seat
	bestAct := Action{Kind: ActPass}
	bestVal := passVal
	if exactArgmax {
		bestVal = math.Inf(-1)
	}

	// V4-A: Meld-to-Piao — live server allows Chi -> discard 白板 -> 财飘 (x4) whenever pre-meld hand is Baotou!
	eCur := s.evalHand(&v.Hand, openMelds)
	preMeldBT := p.EnableMeldToPiao && v.Hand[TileBai] >= 2 && eCur.Baotou

	chiQuotaPenalty := 0.0
	if chiUsed == 1 {
		chiQuotaPenalty = 0.5 * float64(max(v.Config.BaseScore, 1))
	}

	deepMeld3 := useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8
	for _, opt := range opts {
		hChi := v.Hand
		hChi[opt[0]]--
		hChi[opt[1]]--
		ctxChi := NewHandSuitCtx(&hChi)
		var skip uint64
		if deepMeld3 {
			skip = s.w2MeldSkip(v, b, &hChi, &ctxChi, openMelds+1, chiUsed+1, liveWall)
		}

		bestOptVal := math.Inf(-1)
		for d := range NumTileTypes {
			if hChi[d] == 0 || skip&(1<<d) != 0 {
				continue
			}
			h13 := hChi
			h13[d]--
			var val float64
			if d == TileBai {
				if (inOwnCircle || preMeldBT) && s.EnablePiao && liveWall >= 4 && ctxChi.EvalAfterDiscard(&hChi, TileBai, openMelds+1).Baotou {
					nc, np := 1, 1
					if inOwnCircle {
						nc, np = v.ChainCount+1, v.ChainPiao+1
					}
					val = s.evalBaotou13(v, b, &h13, openMelds+1, nc, np, liveWall, true, 2)
				} else {
					continue
				}
			} else {
				en := s.evalHandAfterDiscard(&ctxChi, &hChi, Tile(d), openMelds+1)
				if p.EnableExactMeldBaotou && en.Baotou {
					val = s.evalBaotou13(v, b, &h13, openMelds+1, 0, 0, liveWall, false, 2)
				} else if useV1Meld {
					if !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
						val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall, true)
					} else if !en.Baotou && (p.EnableV1MeldAtSh2 && en.MinShanten == 2 ||
						deepMeld3 && en.MinShanten == 3) {
						val = s.evalV1(v, b, &h13, openMelds+1, chiUsed+1, liveWall)
					} else {
						val = s.evalV1Core(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall)
					}
				} else if p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TileBai] > 0) {
					val = s.evalTenpai13(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall, true)
				} else {
					val = s.evalV0WithEval(v, b, &h13, &en, openMelds+1, chiUsed+1, liveWall)
				}
				if en.MinShanten >= 2 {
					val -= chiQuotaPenalty
				}
				if s.EnableFeedingModel {
					if p.EnableMeldEvalConsistency && p.DynamicDefenseFeed {
						val -= b.FeedingPenaltyDynamic(v, Tile(d), s.postMeldDefMult(v, &en))
					} else {
						val -= b.FeedingPenalty(v, Tile(d))
					}
				}
				if v.Hand[TileBai] >= 1 && p.JokerChiBonus != 0 {
					if en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten {
						val += p.JokerChiBonus
					}
				}
			}
			if val > bestOptVal {
				bestOptVal = val
			}
		}

		if p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang {
			bestOptVal = math.Max(bestOptVal, s.responsePostMeldGang(v, b, &hChi, MeldChi, opt[0], opt[1], eCur.Baotou, chiQuotaPenalty))
		}
		if evOut != nil {
			if slot := chiSlotIndex(v.LastDiscard, opt); slot >= 0 {
				evOut.ChiEV[slot] = bestOptVal - p.ChiCallMargin
				evOut.ChiSet[slot] = true
			}
		}
		threshold := bestVal
		if !exactArgmax {
			threshold += p.ChiCallMargin
		}
		if bestOptVal > threshold {
			bestVal = bestOptVal
			bestAct = Action{Kind: ActChi, Tile: v.LastDiscard, ChiTiles: opt}
		}
	}

	if exactArgmax && (bestAct.Kind != ActChi || !(bestVal > passVal+p.ChiCallMargin)) {
		return Action{Kind: ActPass}, passVal
	}
	return bestAct, bestVal
}

func (s *MathSolver) postMeldDefMult(v *GameView, en *Hand13Eval) float64 {
	if en.MinShanten == 0 || en.Baotou || en.Jokers >= 2 {
		if s.params().ProtectTenpaiFeed {
			return 0.35
		}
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
		scale := s.params().DefenseFeedScale
		if scale <= 0 {
			scale = 1.8
		}
		return 1.0 + scale*prog
	}
	return 1.0
}

// evalShapeQuality computes a fast O(34) zero-allocation dimensionless shape-quality score
// in [-0.35, +0.35] measuring live ryanmen proto-melds, connected middle tiles, live pairs,
// and dead/isolated terminal & honor drags.
func evalShapeQuality(h *Counts, b *TableBelief) float64 {
	score := 0.0
	for su := range 3 {
		base := su * 9
		for r := range 9 {
			t := base + r
			c := h[t]
			if c == 0 {
				continue
			}
			// Check ryanmen (t, t+1) with r in 1..6 (i.e. 23..78)
			if r >= 1 && r <= 6 && h[t+1] > 0 {
				liveOuts := float64(b.Rem[t-1] + b.Rem[t+2])
				if liveOuts >= 4 {
					score += 0.075 * (liveOuts / 8.0)
				} else if liveOuts <= 1 {
					score -= 0.04
				}
			}
			// Terminal penchan (12 or 89)
			if (r == 0 && h[t+1] > 0 && h[t+2] == 0) || (r == 7 && h[t+1] > 0 && h[t-1] == 0) {
				var need int
				if r == 0 {
					need = t + 2
				} else {
					need = t - 1
				}
				if b.Rem[need] <= 1 {
					score -= 0.06
				} else {
					score -= 0.02
				}
			}
			// Kanchan (t, t+2) without t+1
			if r <= 6 && h[t+1] == 0 && h[t+2] > 0 {
				if b.Rem[t+1] <= 1 {
					score -= 0.055
				} else {
					score -= 0.015
				}
			}
			// Live pair vs dead pair
			if c == 2 {
				if b.Rem[t] >= 2 {
					score += 0.035
				} else if b.Rem[t] == 0 {
					score -= 0.03
				}
			}
			// Isolated single tile quality
			if c == 1 {
				hasNear := (r >= 1 && h[t-1] > 0) || (r >= 2 && h[t-2] > 0) ||
					(r <= 7 && h[t+1] > 0) || (r <= 6 && h[t+2] > 0)
				if !hasNear {
					if r == 0 || r == 8 {
						score -= 0.045
					} else if r >= 2 && r <= 6 {
						nearRem := int(b.Rem[t-1]) + int(b.Rem[t+1])
						if nearRem >= 5 {
							score += 0.025
						}
					}
				}
			}
		}
	}
	// Honors (27..32): live pairs good for peng; isolated dead honors hurt.
	for t := TileEast; t < TileBai; t++ {
		if h[t] == 1 {
			if b.Rem[t] <= 1 {
				score -= 0.065
			} else {
				score -= 0.040
			}
		} else if h[t] == 2 {
			if b.Rem[t] >= 2 {
				score += 0.04
			} else if b.Rem[t] == 0 {
				score -= 0.04
			}
		}
	}
	return clamp(score, -0.35, 0.35)
}

func isTileRelevant(h *Counts, t Tile, checkQidui bool) bool {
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

func convolve3(a, b, c SuitDeficit) HandDeficits {
	var ab0, ab1 [5]uint8
	for k := range 5 {
		ab0[k], ab1[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := a.D0[i] + b.D0[j]; v < ab0[i+j] {
				ab0[i+j] = v
			}
			if v := a.D1[i] + b.D0[j]; v < ab1[i+j] {
				ab1[i+j] = v
			}
			if v := a.D0[i] + b.D1[j]; v < ab1[i+j] {
				ab1[i+j] = v
			}
		}
	}
	var out HandDeficits
	for k := range 5 {
		out.MeldOnly[k], out.MeldPair[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := ab0[i] + c.D0[j]; v < out.MeldOnly[i+j] {
				out.MeldOnly[i+j] = v
			}
			if v := ab1[i] + c.D0[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
			if v := ab0[i] + c.D1[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
		}
	}
	return out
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
