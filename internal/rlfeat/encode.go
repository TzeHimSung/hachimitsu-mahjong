package rlfeat

import (
	"math"
	"math/bits"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

const (
	TileChannelsV1 = 72
	TileFeatSizeV1 = TileChannelsV1 * NumTiles // 2448 floats (Schema v1 prefix)

	TileChannelsV2 = 80
	TileFeatSizeV2 = TileChannelsV2 * NumTiles // 2720 floats (Schema v2 prefix)

	TileChannels = 96
	TileFeatSize = TileChannels * NumTiles // 3264 floats (Schema v3: v2 + 16 append-only channels)

	SeqSeats    = 4
	SeqLen      = 24
	SeqFeatSize = SeqSeats * SeqLen // 96 int32s
	SeqPadToken = 34

	GlobalDimV1 = 96
	GlobalDimV2 = 96
	GlobalDim   = 152 // Schema v3: v2 (96) + 56 append-only globals

	OracleTileChannels = 16
	OracleTileSize     = OracleTileChannels * NumTiles // 544 floats
	OracleGlobalDim    = 24
)

// EncodeActor writes the complete public + own-private observation for GameView v
// into caller-provided flat buffers (zero heap allocations):
//   - tileBuf: len >= TileFeatSize (layout [TileChannels][34], row-major)
//   - seqBuf:  len >= SeqFeatSize  (layout [4][24], relative seats 0=self..3=left)
//   - globBuf: len >= GlobalDim
//   - maskBuf: len >= NumActions
func EncodeActor(v *mathai.GameView, tileBuf []float32, seqBuf []int32, globBuf []float32, maskBuf []uint8) {
	clear(tileBuf[:TileFeatSize])
	clear(globBuf[:GlobalDim])
	for i := range SeqFeatSize {
		seqBuf[i] = SeqPadToken
	}

	EncodeLegalMask(v, maskBuf)

	setTile := func(ch, t int, val float32) {
		tileBuf[ch*NumTiles+t] = val
	}

	// 1. Public remaining unseen tile counts + river tracking.
	var rem mathai.Counts
	for t := range NumTiles {
		rem[t] = 4
	}
	subRem := func(t mathai.Tile) {
		if t >= 0 && int(t) < NumTiles && rem[t] > 0 {
			rem[t]--
		}
	}
	for t := range NumTiles {
		for range v.Hand[t] {
			subRem(mathai.Tile(t))
		}
	}

	isRespPhase := v.Phase == "response_peng" || v.Phase == "response_chi"
	var selfPassedAge [NumTiles]int
	var globalPassedAge [NumTiles]int
	var oppDiscardedCnt [NumTiles]int
	var leftDiscarded [NumTiles]bool
	var rightDiscarded [NumTiles]bool
	var selfDiscarded [NumTiles]bool
	for t := range NumTiles {
		selfPassedAge[t] = -1
		globalPassedAge[t] = -1
	}

	var baiDiscards [4]int
	var hiddenAnGangs [4]int
	var chiMeldsCnt [4]int
	var gangMeldsCnt [4]int
	var ownPengTile [NumTiles]bool

	for rel := range 4 {
		seat := (v.Seat + rel) & 3

		// Melds (channels 10..25: 4 channels per relative seat)
		baseMeldCh := 10 + rel*4
		for _, m := range v.Melds[seat] {
			switch m.Kind {
			case mathai.MeldChi:
				chiMeldsCnt[rel]++
				for i := range int(m.Len) {
					t := m.Tiles[i]
					if t >= 0 && int(t) < NumTiles {
						subRem(t)
						tileBuf[(baseMeldCh+0)*NumTiles+int(t)] += 0.25
					}
				}
			case mathai.MeldPeng:
				if rel == 0 && m.Len > 0 && m.Tiles[0] >= 0 && int(m.Tiles[0]) < NumTiles {
					ownPengTile[m.Tiles[0]] = true
				}
				for i := range int(m.Len) {
					t := m.Tiles[i]
					if t >= 0 && int(t) < NumTiles {
						subRem(t)
						tileBuf[(baseMeldCh+1)*NumTiles+int(t)] += 0.25
					}
				}
			case mathai.MeldMingGang, mathai.MeldBuGang:
				gangMeldsCnt[rel]++
				for i := range int(m.Len) {
					t := m.Tiles[i]
					if t >= 0 && int(t) < NumTiles {
						subRem(t)
						tileBuf[(baseMeldCh+2)*NumTiles+int(t)] += 0.25
					}
				}
			case mathai.MeldAnGang:
				gangMeldsCnt[rel]++
				if m.Len == 0 {
					hiddenAnGangs[rel]++
				} else {
					for i := range int(m.Len) {
						t := m.Tiles[i]
						if t >= 0 && int(t) < NumTiles {
							subRem(t)
							tileBuf[(baseMeldCh+3)*NumTiles+int(t)] += 0.25
						}
					}
				}
			}
		}

		// Discard river (channels 26..41 + chronological sequence seqBuf[rel*24..])
		river := v.Discards[seat]
		rLen := len(river)
		baseRivCh := 26 + rel*4
		var seatSeen [NumTiles]bool
		var lastIdx [NumTiles]int
		for t := range NumTiles {
			lastIdx[t] = -1
		}

		// Copy most recent SeqLen discards into seqBuf[rel*SeqLen:]
		startSeq := 0
		if rLen > SeqLen {
			startSeq = rLen - SeqLen
		}
		for i := startSeq; i < rLen; i++ {
			d := river[i]
			if d >= 0 && int(d) < NumTiles {
				seqBuf[rel*SeqLen+(i-startSeq)] = int32(d)
			}
		}

		for idx, d := range river {
			if d < 0 || int(d) >= NumTiles {
				continue
			}
			subRem(d)
			if d == mathai.TileBai {
				baiDiscards[rel]++
			}
			di := int(d)
			tileBuf[(baseRivCh+0)*NumTiles+di] += 0.25
			tileBuf[(baseRivCh+1)*NumTiles+di] = 1.0
			if idx < 4 {
				tileBuf[(baseRivCh+2)*NumTiles+di] = 1.0
			}
			lastIdx[di] = idx
			if !seatSeen[di] {
				seatSeen[di] = true
				if rel > 0 {
					oppDiscardedCnt[di]++
				} else {
					selfDiscarded[di] = true
				}
				if rel == 3 {
					leftDiscarded[di] = true
				} else if rel == 1 {
					rightDiscarded[di] = true
				}
			}

			// Passed-tile age (exclude currently pending LastDiscard on response windows)
			if isRespPhase && seat == v.LastDiscardSeat && idx == rLen-1 {
				continue
			}
			age := rLen - 1 - idx
			if rel == 0 && (selfPassedAge[di] < 0 || age < selfPassedAge[di]) {
				selfPassedAge[di] = age
			}
			if globalPassedAge[di] < 0 || age < globalPassedAge[di] {
				globalPassedAge[di] = age
			}
		}
		for t := range NumTiles {
			if lastIdx[t] >= 0 {
				age := float32(rLen - 1 - lastIdx[t])
				setTile(baseRivCh+3, t, 1.0/(1.0+age))
			}
		}
	}

	// 2. Own hand thermometer (0..3), DrawnTile (4), LastDiscard (5), Rem thermometer (6..9).
	for t := range NumTiles {
		hc := v.Hand[t]
		for k := range 4 {
			if int(hc) > k {
				setTile(k, t, 1.0)
			}
		}
		rc := rem[t]
		for k := range 4 {
			if int(rc) > k {
				setTile(6+k, t, 1.0)
			}
		}
	}
	if v.Phase == "draw" && v.DrawnTile >= 0 && int(v.DrawnTile) < NumTiles {
		setTile(4, int(v.DrawnTile), 1.0)
	}
	if isRespPhase && v.LastDiscard >= 0 && int(v.LastDiscard) < NumTiles {
		setTile(5, int(v.LastDiscard), 1.0)
	}

	// 3. Current hand DP & Draw-phase per-discard exact DP channels (42..51, 72..75, and Schema v3 80..95).
	openMelds := len(v.Melds[v.Seat])
	var curEval mathai.Hand13Eval
	var huRes mathai.HuResult
	canHu := false
	preBT := v.PreDrawBaotou || (v.CatchPlay && v.GodDiscarderSeat == v.Seat)

	totalRem := 0
	for t := range NumTiles {
		totalRem += int(rem[t])
	}
	rf := float32(totalRem)

	// Schema v3 draw/response reference & comparison accumulators.
	var refM hand13Metrics
	refMinBTSh := 0
	hasRefM := false
	var maxDiscardZ, maxGangZ, maxDiscardHFrac, maxDiscardHigherFanFrac float32
	var canTruePiao, anyDiscardBT, anyGangBT float32

	if v.Phase == "draw" {
		if v.DrawnTile != mathai.NoTile && v.Hand[v.DrawnTile] > 0 {
			h13 := v.Hand
			h13[v.DrawnTile]--
			curEval = mathai.EvaluateHand13(&h13, openMelds)
			huRes = mathai.EvaluateHu(&h13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config)
			canHu = huRes.CanHu
		} else {
			curEval = mathai.EvaluateHand13(&v.Hand, openMelds)
		}
		curHuFan := 0
		if canHu {
			curHuFan = huRes.Fan
		}

		ctx14 := mathai.NewHandSuitCtx(&v.Hand)
		var candEval [NumTiles]mathai.Hand13Eval
		var candValid [NumTiles]bool
		var candM [NumTiles]hand13Metrics
		var candHasM [NumTiles]bool
		bestStdSh, bestBTSh, bestQSh, bestQBTSh := 99, 99, 99, 99
		bestMinSh := 99

		for t := range NumTiles {
			if maskBuf[ActIDDiscardBase+t] == 0 || v.Hand[t] == 0 {
				continue
			}
			ev := ctx14.EvalAfterDiscard(&v.Hand, mathai.Tile(t), openMelds)
			candEval[t] = ev
			candValid[t] = true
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

		var maxUAtSh [8]int
		for i := range maxUAtSh {
			maxUAtSh[i] = -1
		}
		bestRefTile := -1

		for t := range NumTiles {
			if !candValid[t] {
				continue
			}
			ev := candEval[t]
			setTile(42, t, relShantenScore(bestStdSh, ev.StdShanten))
			setTile(43, t, relShantenScore(bestBTSh, ev.StdBTShanten))
			if openMelds == 0 {
				setTile(44, t, relShantenScore(bestQSh, ev.QiduiShanten))
				setTile(45, t, relShantenScore(bestQBTSh, ev.QiduiBTShan))
			}
			if ev.MinShanten == 0 {
				setTile(46, t, 1.0)
			}
			if ev.Baotou {
				setTile(47, t, 1.0)
				anyDiscardBT = 1.0
			}
			isPiao := t == int(mathai.TileBai) && mathai.IsPiaoDiscard(&v.Hand, preBT, openMelds)
			if isPiao {
				setTile(48, t, 1.0)
				canTruePiao = 1.0
			}

			h13 := v.Hand
			h13[t]--
			// Legacy v1/v2 channels 49..51 kept bit-identical for zero-loss warm-start.
			if ev.StdShanten <= bestStdSh+1 || ev.StdBTShanten <= bestBTSh+1 || ev.MinShanten == 0 || ev.Baotou {
				stdUke, btUke, winScore := fastUkeireAndWin(&h13, &ev, &rem, openMelds, v.ChainCount, v.ChainPiao, v.Config, totalRem)
				setTile(49, t, clampF32(float32(stdUke)/40.0, 0, 1.5))
				setTile(50, t, clampF32(float32(btUke)/40.0, 0, 1.5))
				setTile(51, t, winScore)
			}

			// Schema v3 exact unclamped/relative efficiency & corrected post-discard chain metrics.
			nextChain, nextPiao := 0, 0
			if isPiao {
				nextChain = v.ChainCount + 1
				nextPiao = v.ChainPiao + 1
			}
			m := evalHand13V3(&h13, &ev, &rem, openMelds, nextChain, nextPiao, v.Config, totalRem, curHuFan)
			candM[t] = m
			candHasM[t] = true
			shBucket := clampInt(m.S, 0, len(maxUAtSh)-1)
			if m.U > maxUAtSh[shBucket] {
				maxUAtSh[shBucket] = m.U
			}
			if m.Z > maxDiscardZ {
				maxDiscardZ = m.Z
			}
			if hf := safeDiv(float32(m.H), rf); hf > maxDiscardHFrac {
				maxDiscardHFrac = hf
			}
			if curHuFan > 0 {
				if hff := safeDiv(float32(m.HigherFanU), rf); hff > maxDiscardHigherFanFrac {
					maxDiscardHigherFanFrac = hff
				}
			}
			if bestRefTile < 0 || betterMetrics(m, t, refM, bestRefTile) {
				bestRefTile = t
				refM = m
				refMinBTSh = ev.MinBTShanten
				hasRefM = true
			}
		}

		// Populate Schema v3 discard channels 80..91.
		for t := range NumTiles {
			if !candHasM[t] {
				continue
			}
			m := candM[t]
			shBucket := clampInt(m.S, 0, len(maxUAtSh)-1)
			loss := max(0, maxUAtSh[shBucket]-m.U)
			setTile(80, t, softNorm(float32(m.S), 4.0))
			if m.S == bestMinSh {
				setTile(81, t, 1.0)
			}
			setTile(82, t, float32(m.U)/136.0)
			setTile(83, t, safeDiv(float32(m.U), rf))
			setTile(84, t, softNorm(float32(loss), 4.0))
			if loss == 0 {
				setTile(85, t, 1.0)
			}
			setTile(86, t, safeDiv(float32(m.Q), rf))
			setTile(87, t, float32(m.K)/34.0)
			setTile(88, t, safeDiv(float32(m.B), rf))
			setTile(89, t, m.Z)
			setTile(90, t, safeDiv(float32(m.F), float32(m.F+m.U)))
			setTile(91, t, safeDiv(float32(m.H), rf))
		}

		// Schema v2 channels 72..75 & Schema v3 channels 92..95: exact post-gang DP preview for legal AnGang / BuGang tiles.
		for t := range int(mathai.TileBai) {
			if maskBuf[ActIDSelfGangBase+t] == 0 {
				continue
			}
			hAfter := v.Hand
			newMelds := openMelds
			isBuGang := false
			if v.Hand[t] == 4 {
				hAfter[t] -= 4
				newMelds++
			} else if hAfter[t] > 0 {
				hAfter[t]--
				isBuGang = true
			}
			evG := mathai.EvaluateHand13(&hAfter, newMelds)
			if evG.Baotou {
				setTile(72, t, 1.0)
				anyGangBT = 1.0
			}
			if evG.MinShanten == 0 {
				setTile(73, t, 1.0)
				stdUke, _, _ := fastUkeireAndWin(&hAfter, &evG, &rem, newMelds, v.ChainCount+1, v.ChainPiao, v.Config, totalRem)
				if totalRem > 0 {
					setTile(74, t, clampF32(float32(stdUke)/float32(totalRem), 0, 1.0))
				}
			}
			setTile(75, t, clampF32(float32(evG.MinShanten)/4.0, 0, 1.0))

			mg := evalHand13V3(&hAfter, &evG, &rem, newMelds, v.ChainCount+1, v.ChainPiao, v.Config, totalRem, curHuFan)
			setTile(92, t, safeDiv(float32(mg.U), rf))
			setTile(93, t, mg.Z)
			setTile(94, t, safeDiv(float32(mg.H), rf))
			if isBuGang {
				setTile(95, t, 1.0)
			}
			if mg.Z > maxGangZ {
				maxGangZ = mg.Z
			}
		}
	} else {
		curEval = mathai.EvaluateHand13(&v.Hand, openMelds)
		refM = evalHand13V3(&v.Hand, &curEval, &rem, openMelds, 0, 0, v.Config, totalRem, 0)
		refMinBTSh = curEval.MinBTShanten
		hasRefM = true
	}

	// 4. Response indicators, Kabe/Suji/Passed signals, static tile structure & legal hints (52..71).
	if v.Phase == "response_peng" && v.LastDiscard >= 0 && int(v.LastDiscard) < NumTiles {
		setTile(52, int(v.LastDiscard), 1.0)
	}
	if v.Phase == "response_chi" && v.LastDiscard.IsSuited() {
		d := int(v.LastDiscard)
		if maskBuf[ActIDChiLow] == 1 {
			setTile(53, d-2, 1.0)
			setTile(53, d-1, 1.0)
		}
		if maskBuf[ActIDChiMid] == 1 {
			setTile(54, d-1, 1.0)
			setTile(54, d+1, 1.0)
		}
		if maskBuf[ActIDChiHigh] == 1 {
			setTile(55, d+1, 1.0)
			setTile(55, d+2, 1.0)
		}
	}

	for t := range NumTiles {
		tt := mathai.Tile(t)
		if tt.IsSuited() {
			r := tt.Rank()
			if r >= 1 && rem[t-1] == 0 {
				setTile(56, t, 1.0)
			}
			if r <= 7 && rem[t+1] == 0 {
				setTile(57, t, 1.0)
			}
			if (r >= 3 && selfDiscarded[t-3]) || (r <= 5 && selfDiscarded[t+3]) {
				setTile(58, t, 1.0)
			}
			if (r >= 1 && leftDiscarded[t-1]) || (r <= 7 && leftDiscarded[t+1]) {
				setTile(63, t, 1.0)
			}
			setTile(66, t, 1.0)
			if r == 0 || r == 8 {
				setTile(67, t, 1.0)
			}
			if r >= 2 && r <= 6 {
				setTile(68, t, 1.0)
			}
		} else if t == int(mathai.TileBai) {
			setTile(69, t, 1.0)
		}
		if selfPassedAge[t] >= 0 {
			setTile(59, t, 1.0/(1.0+float32(selfPassedAge[t])))
		}
		if globalPassedAge[t] >= 0 {
			setTile(60, t, 1.0/(1.0+float32(globalPassedAge[t])))
		}
		setTile(61, t, float32(oppDiscardedCnt[t])/3.0)
		if leftDiscarded[t] {
			setTile(62, t, 1.0)
		}
		if v.Hand[t] >= 2 {
			setTile(64, t, 1.0)
		}
		if v.Hand[t] == 4 || (ownPengTile[t] && v.Hand[t] >= 1) {
			setTile(65, t, 1.0)
		}
		if maskBuf[ActIDDiscardBase+t] == 1 {
			setTile(70, t, 1.0)
		}
		if t < int(mathai.TileBai) && maskBuf[ActIDSelfGangBase+t] == 1 {
			setTile(71, t, 1.0)
		}
		// Schema v2 channels 76..79: right-seat (下家) chi defense, stored-gang hold, Qidui pair/triple structure.
		if tt.IsSuited() {
			r := tt.Rank()
			if (r >= 1 && rightDiscarded[t-1]) || (r <= 7 && rightDiscarded[t+1]) {
				setTile(76, t, 1.0)
			}
		}
		if ownPengTile[t] && v.Hand[t] >= 1 && (curEval.MinBTShanten <= 2 || v.Hand[mathai.TileBai] >= 1) {
			setTile(77, t, 1.0)
		}
		if openMelds == 0 && curEval.QiduiShanten <= 2 {
			if v.Hand[t] == 2 {
				setTile(78, t, 1.0)
			} else if v.Hand[t] == 3 && t < int(mathai.TileBai) {
				setTile(79, t, 1.0)
			}
		}
	}

	// 5. Global context vector (GlobalDim = 96).
	switch v.Phase {
	case "draw":
		globBuf[0] = 1.0
	case "response_peng":
		globBuf[1] = 1.0
	case "response_chi":
		globBuf[2] = 1.0
	}
	if v.Seat == v.Dealer {
		globBuf[3] = 1.0
	}
	if v.Dealer >= 0 && v.Dealer < 4 {
		globBuf[4+((v.Dealer-v.Seat+4)&3)] = 1.0
	}

	totRounds := max(v.TotalRounds, 1)
	roundNo := clampInt(v.RoundNo, 1, totRounds)
	globBuf[8] = float32(roundNo) / float32(totRounds)
	globBuf[9] = clampF32(float32(totRounds-roundNo)/8.0, 0, 1)
	if roundNo >= totRounds {
		globBuf[10] = 1.0
	}

	base := float32(max(v.Config.BaseScore, 1))
	scoreScale := 50.0 * base
	myScore := v.Scores[v.Seat]
	bestOpp := math.MinInt
	nextHigher := math.MaxInt
	nextLower := math.MinInt
	better, tied := 0, 0
	for rel := 1; rel < 4; rel++ {
		sc := v.Scores[(v.Seat+rel)&3]
		globBuf[10+rel] = clampF32(float32(sc-myScore)/scoreScale, -4, 4)
		if sc > bestOpp {
			bestOpp = sc
		}
		if sc > myScore {
			better++
			if sc < nextHigher {
				nextHigher = sc
			}
		} else if sc == myScore {
			tied++
		} else if sc > nextLower {
			nextLower = sc
		}
	}
	globBuf[14] = clampF32(float32(myScore)/scoreScale, -4, 4)
	globBuf[15] = (float32(better+1) + 0.5*float32(tied)) / 4.0
	if bestOpp != math.MinInt {
		globBuf[16] = clampF32(float32(myScore-bestOpp)/scoreScale, -4, 4)
	}
	if nextHigher != math.MaxInt {
		globBuf[17] = clampF32(float32(myScore-nextHigher)/scoreScale, -4, 0)
	}
	if nextLower != math.MinInt {
		globBuf[18] = clampF32(float32(myScore-nextLower)/scoreScale, 0, 4)
	}

	liveWall := v.LiveWall()
	globBuf[19] = clampF32(float32(liveWall)/64.0, 0, 1.5)
	globBuf[20] = clampF32(float32(v.WallRemaining)/84.0, 0, 1.5)
	if liveWall <= 0 {
		globBuf[21] = 1.0
	}
	globBuf[22] = float32(v.Hand[mathai.TileBai]) / 4.0
	globBuf[23] = float32(rem[mathai.TileBai]) / 4.0
	if preBT {
		globBuf[24] = 1.0
	}
	globBuf[25] = clampF32(float32(v.ChainCount)/6.0, 0, 1.5)
	globBuf[26] = clampF32(float32(v.ChainPiao)/3.0, 0, 1.5)
	if v.CatchPlay {
		globBuf[27] = 1.0
	}
	if v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat < 4 {
		globBuf[28+((v.GodDiscarderSeat-v.Seat+4)&3)] = 1.0
	}
	if v.Restricted() {
		globBuf[32] = 1.0
	}
	if v.Config.YouCaiBiKao {
		globBuf[33] = 1.0
	}
	if v.DrawnTile != mathai.NoTile {
		globBuf[34] = 1.0
	}

	if isRespPhase && v.LastDiscardSeat >= 0 && v.LastDiscardSeat < 4 {
		globBuf[35+((v.LastDiscardSeat-v.Seat+4)&3)] = 1.0
	}
	if canHu {
		globBuf[39] = 1.0
		globBuf[40] = float32(math.Log2(1.0+float64(huRes.Fan))) / 9.0
		if huRes.IsQidui {
			globBuf[41] = 1.0
		}
		if huRes.BranchBaotou {
			globBuf[42] = 1.0
		}
		if huRes.HasFourBaiban {
			globBuf[43] = 1.0
		}
	}
	globBuf[44] = float32(openMelds) / 4.0

	// Per relative seat summaries (45..68)
	for rel := range 4 {
		seat := (v.Seat + rel) & 3
		off := 45 + rel*6
		globBuf[off+0] = float32(len(v.Melds[seat])) / 4.0
		globBuf[off+1] = float32(chiMeldsCnt[rel]) / 2.0
		globBuf[off+2] = float32(gangMeldsCnt[rel]) / 4.0
		globBuf[off+3] = clampF32(float32(len(v.Discards[seat]))/24.0, 0, 1.5)
		globBuf[off+4] = float32(baiDiscards[rel]) / 4.0
		globBuf[off+5] = float32(hiddenAnGangs[rel]) / 4.0
	}

	// Current hand DP summary (69..75)
	globBuf[69] = clampF32(float32(curEval.StdShanten)/6.0, 0, 1)
	globBuf[70] = clampF32(float32(curEval.StdBTShanten)/6.0, 0, 1)
	globBuf[71] = clampF32(float32(min(curEval.QiduiShanten, 6))/6.0, 0, 1)
	globBuf[72] = clampF32(float32(min(curEval.QiduiBTShan, 6))/6.0, 0, 1)
	if curEval.Baotou {
		globBuf[73] = 1.0
	}
	globBuf[74] = float32(curEval.Pairs) / 7.0
	globBuf[75] = float32(curEval.Quads) / 3.0

	// Response-phase exact post-action preview (76..95): 5 actions x 4 floats
	// Slot 0: Peng, Slot 1: MingGang, Slot 2: ChiLow, Slot 3: ChiMid, Slot 4: ChiHigh
	if isRespPhase && v.LastDiscard >= 0 && v.LastDiscard < mathai.TileBai {
		d := v.LastDiscard
		wasBT := curEval.Baotou
		if maskBuf[ActIDPeng] == 1 {
			h := v.Hand
			h[d] -= 2
			fillPostMeldPreview(&h, openMelds+1, wasBT, globBuf[76:80])
		}
		if maskBuf[ActIDMingGang] == 1 {
			h := v.Hand
			h[d] -= 3
			ev := mathai.EvaluateHand13(&h, openMelds+1)
			globBuf[80] = clampF32(float32(ev.MinShanten)/6.0, 0, 1)
			globBuf[81] = clampF32(float32(ev.MinBTShanten)/6.0, 0, 1)
			if ev.Baotou {
				globBuf[82] = 1.0
			}
			if ev.MinShanten == 0 {
				globBuf[83] = 1.0
			}
		}
		if maskBuf[ActIDChiLow] == 1 {
			h := v.Hand
			h[d-2]--
			h[d-1]--
			fillPostMeldPreview(&h, openMelds+1, wasBT, globBuf[84:88])
		}
		if maskBuf[ActIDChiMid] == 1 {
			h := v.Hand
			h[d-1]--
			h[d+1]--
			fillPostMeldPreview(&h, openMelds+1, wasBT, globBuf[88:92])
		}
		if maskBuf[ActIDChiHigh] == 1 {
			h := v.Hand
			h[d+1]--
			h[d+2]--
			fillPostMeldPreview(&h, openMelds+1, wasBT, globBuf[92:96])
		}
	}

	// Schema v3 appended global features (96..151).
	// 96..103: Reference hand summary (best legal discard on draw; unchanged hand on response).
	globBuf[96] = rf / 136.0
	if IsPostMeldTurn(v) {
		globBuf[97] = 1.0
	}
	if hasRefM {
		globBuf[98] = softNorm(float32(refM.S), 4.0)
		globBuf[99] = safeDiv(float32(refM.U), rf)
		globBuf[100] = refM.Z
		globBuf[101] = safeDiv(float32(refM.H), rf)
		globBuf[102] = safeDiv(float32(refM.Q), rf)
		globBuf[103] = softNorm(float32(refMinBTSh), 4.0)
	}

	// 104..111: Draw-phase settlement vs continuation comparison (CanHu/Piao/BT/Gang).
	if v.Phase == "draw" {
		if canHu {
			payoffs := mathai.WinPayoffs(v.Seat, v.Dealer, huRes.Fan, v.Config.BaseScore)
			globBuf[104] = softNorm(float32(payoffs[v.Seat]), 24.0*base)
		}
		globBuf[105] = maxDiscardZ
		globBuf[106] = maxGangZ
		globBuf[107] = maxDiscardHFrac
		globBuf[108] = maxDiscardHigherFanFrac
		globBuf[109] = canTruePiao
		globBuf[110] = anyDiscardBT
		globBuf[111] = anyGangBT
	}

	// 112..151: Action-conditioned response previews (5 slots x 8 floats):
	// Slot 0: Peng, Slot 1: MingGang, Slot 2: ChiLow, Slot 3: ChiMid, Slot 4: ChiHigh.
	// Note: during response_peng for the next seat, Chi options available after passing Peng
	// are populated with availability=0.5 so the actor sees Pass-Peng -> Chi value directly.
	if isRespPhase && v.LastDiscard >= 0 && v.LastDiscard < mathai.TileBai {
		d := v.LastDiscard
		wasBT := curEval.Baotou

		if maskBuf[ActIDPeng] == 1 {
			h := v.Hand
			h[d] -= 2
			fillPostMeldV3(&h, openMelds+1, wasBT, &rem, v.ChainCount, v.ChainPiao, v.Config, totalRem, refM, 1.0, globBuf[112:120])
		}
		if maskBuf[ActIDMingGang] == 1 {
			h := v.Hand
			h[d] -= 3
			evG := mathai.EvaluateHand13(&h, openMelds+1)
			mg := evalHand13V3(&h, &evG, &rem, openMelds+1, v.ChainCount+1, v.ChainPiao, v.Config, totalRem, 0)
			out := globBuf[120:128]
			out[0] = 1.0
			out[1] = softNorm(float32(refM.S-mg.S), 1.0)
			out[2] = safeDiv(float32(mg.U), rf)
			if refM.S == mg.S {
				out[3] = softNorm(float32(mg.U-refM.U), 4.0)
			}
			out[4] = mg.Z
			out[5] = safeDiv(float32(mg.H), rf)
			out[6] = mg.Z
			out[7] = 0.0
		}

		// Determine Chi availability: 1.0 if legal now, 0.5 if reachable on this same discard by passing Peng.
		var chiAvail [3]float32
		if maskBuf[ActIDChiLow] == 1 {
			chiAvail[0] = 1.0
		}
		if maskBuf[ActIDChiMid] == 1 {
			chiAvail[1] = 1.0
		}
		if maskBuf[ActIDChiHigh] == 1 {
			chiAvail[2] = 1.0
		}
		if v.Phase == "response_peng" && !v.Restricted() && v.LastDiscardSeat >= 0 &&
			v.Seat == (v.LastDiscardSeat+1)&3 && d.IsSuited() &&
			mathai.CountChiMelds(v.Melds[v.Seat]) < mathai.MaxChiMelds {
			rk := d.Rank()
			if rk >= 2 && v.Hand[d-2] > 0 && v.Hand[d-1] > 0 {
				chiAvail[0] = 0.5
			}
			if rk >= 1 && rk <= 7 && v.Hand[d-1] > 0 && v.Hand[d+1] > 0 {
				chiAvail[1] = 0.5
			}
			if rk <= 6 && v.Hand[d+1] > 0 && v.Hand[d+2] > 0 {
				chiAvail[2] = 0.5
			}
		}

		if chiAvail[0] > 0 {
			h := v.Hand
			h[d-2]--
			h[d-1]--
			fillPostMeldV3(&h, openMelds+1, wasBT, &rem, v.ChainCount, v.ChainPiao, v.Config, totalRem, refM, chiAvail[0], globBuf[128:136])
		}
		if chiAvail[1] > 0 {
			h := v.Hand
			h[d-1]--
			h[d+1]--
			fillPostMeldV3(&h, openMelds+1, wasBT, &rem, v.ChainCount, v.ChainPiao, v.Config, totalRem, refM, chiAvail[1], globBuf[136:144])
		}
		if chiAvail[2] > 0 {
			h := v.Hand
			h[d+1]--
			h[d+2]--
			fillPostMeldV3(&h, openMelds+1, wasBT, &rem, v.ChainCount, v.ChainPiao, v.Config, totalRem, refM, chiAvail[2], globBuf[144:152])
		}
	}
}

// EncodeOracle writes the privileged training-only state for the Asymmetric Oracle Critic
// and opponent-belief auxiliary supervision heads. NEVER called at inference time.
// Note: wallCounts is the aggregate count of remaining unseen tiles in the wall (NOT draw order).
func EncodeOracle(
	hands [4]mathai.Counts,
	wallCounts mathai.Counts,
	seat int,
	melds [4][]mathai.Meld,
	chainCount [4]int,
	oTileBuf []float32,
	oGlobBuf []float32,
) {
	clear(oTileBuf[:OracleTileSize])
	clear(oGlobBuf[:OracleGlobalDim])

	for rel := 1; rel < 4; rel++ {
		s := (seat + rel) & 3
		baseCh := (rel - 1) * 4
		for t := range NumTiles {
			c := int(hands[s][t])
			for k := range 4 {
				if c > k {
					oTileBuf[(baseCh+k)*NumTiles+t] = 1.0
				}
			}
		}
		ev := mathai.EvaluateHand13(&hands[s], len(melds[s]))
		off := (rel - 1) * 8
		oGlobBuf[off+0] = clampF32(float32(ev.StdShanten)/6.0, 0, 1)
		oGlobBuf[off+1] = clampF32(float32(ev.StdBTShanten)/6.0, 0, 1)
		oGlobBuf[off+2] = clampF32(float32(min(ev.QiduiShanten, 6))/6.0, 0, 1)
		if ev.Baotou {
			oGlobBuf[off+3] = 1.0
		}
		oGlobBuf[off+4] = float32(hands[s][mathai.TileBai]) / 4.0
		oGlobBuf[off+5] = clampF32(float32(chainCount[s])/6.0, 0, 1.5)
		oGlobBuf[off+6] = clampF32(float32(hands[s].Total())/14.0, 0, 1)
		if ev.MinShanten == 0 {
			oGlobBuf[off+7] = 1.0
		}
	}

	for t := range NumTiles {
		wc := int(wallCounts[t])
		for k := range 4 {
			if wc > k {
				oTileBuf[(12+k)*NumTiles+t] = 1.0
			}
		}
	}
}

func fillPostMeldPreview(h14 *mathai.Counts, newOpenMelds int, wasBT bool, out []float32) {
	ctx := mathai.NewHandSuitCtx(h14)
	bestMinSh, bestBTSh := 99, 99
	anyBT := false
	canMeldPiao := false
	for t := range NumTiles {
		if h14[t] == 0 {
			continue
		}
		ev := ctx.EvalAfterDiscard(h14, mathai.Tile(t), newOpenMelds)
		if ev.MinShanten < bestMinSh {
			bestMinSh = ev.MinShanten
		}
		if ev.MinBTShanten < bestBTSh {
			bestBTSh = ev.MinBTShanten
		}
		if ev.Baotou {
			anyBT = true
			if t == int(mathai.TileBai) && wasBT {
				canMeldPiao = true
			}
		}
	}
	if bestMinSh < 99 {
		out[0] = clampF32(float32(bestMinSh)/6.0, 0, 1)
	}
	if bestBTSh < 99 {
		out[1] = clampF32(float32(bestBTSh)/6.0, 0, 1)
	}
	if anyBT {
		out[2] = 1.0
	}
	if canMeldPiao {
		out[3] = 1.0
	}
}

// fastUkeireAndWin computes exact standard ukeire, baotou ukeire, and (when tenpai)
// expected winning-fan density using a single HandSuitCtx over relevant tiles only.
func fastUkeireAndWin(
	h13 *mathai.Counts,
	ev *mathai.Hand13Eval,
	rem *mathai.Counts,
	openMelds, chainCount, chainPiao int,
	cfg mathai.RuleConfig,
	totalRem int,
) (stdUke int, btUke int, tenpaiWinScore float32) {
	ctx := mathai.NewHandSuitCtx(h13)
	needMelds := 4 - openMelds
	j := int(h13[mathai.TileBai])

	if ev.Baotou {
		// In Baotou, every unseen tile wins!
		stdUke = totalRem
		btUke = totalRem
		var sumFan float64
		for t := range NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			hu := ctx.EvalHuAfterDraw(h13, mathai.Tile(t), openMelds, chainCount, chainPiao, cfg)
			if hu.CanHu {
				sumFan += float64(r * hu.Fan)
			}
		}
		return stdUke, btUke, float32(math.Log2(1.0+sumFan/4.0) / 10.0)
	}

	// Non-baotou tenpai: evaluate exact winning draws + baotou upgrades.
	if ev.MinShanten == 0 {
		var sumFan float64
		for t := range NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			tt := mathai.Tile(t)
			if t != int(mathai.TileBai) && !tileTouchesHand(h13, tt, openMelds == 0) {
				continue
			}
			hu := ctx.EvalHuAfterDraw(h13, tt, openMelds, 0, 0, cfg)
			if hu.CanHu {
				stdUke += r
				sumFan += float64(r * hu.Fan)
			}
			if ev.StdBTShanten == 1 && improvesBaotou(h13, &ctx, tt, needMelds, j) {
				btUke += r
			}
		}
		return stdUke, btUke, float32(math.Log2(1.0+sumFan/4.0) / 10.0)
	}

	// Non-tenpai (shanten >= 1): count live tiles that strictly improve StdShanten or StdBTShanten.
	baseStdDef := ev.StdShanten + 1 + j
	baseBTDef := ev.StdBTShanten + max(j-1, 0)
	if j == 0 {
		baseBTDef = ev.StdBTShanten - 1
	}

	for t := range NumTiles {
		r := int(rem[t])
		if r == 0 || h13[t] >= 4 {
			continue
		}
		if t == int(mathai.TileBai) {
			stdUke += r
			btUke += r
			continue
		}
		tt := mathai.Tile(t)
		if !tileTouchesHand(h13, tt, false) {
			continue
		}
		stdDef14, btDef14 := deficitAfterAdd(h13, &ctx, tt, needMelds)
		if stdDef14 < baseStdDef {
			stdUke += r
		}
		if btDef14 < baseBTDef {
			btUke += r
		}
	}
	return stdUke, btUke, 0
}

func improvesBaotou(h13 *mathai.Counts, ctx *mathai.HandSuitCtx, t mathai.Tile, needMelds, j int) bool {
	if t == mathai.TileBai {
		return true
	}
	if j == 0 {
		return false
	}
	_, btDef14 := deficitAfterAdd(h13, ctx, t, needMelds)
	return btDef14 <= j-1
}

// deficitAfterAdd returns exact (MeldPair[needMelds], MeldOnly[needMelds]) of (h13 + t)
// using 1 suit lookup + 1 small combine.
func deficitAfterAdd(h13 *mathai.Counts, ctx *mathai.HandSuitCtx, t mathai.Tile, needMelds int) (stdDef, btDef int) {
	su := t.Suit()
	var sd mathai.SuitDeficit
	if su < 3 {
		var sc [9]uint8
		copy(sc[:], h13[su*9:su*9+9])
		sc[t.Rank()]++
		sd = mathai.LookupSuitDeficit(sc[:])
	} else {
		var hc [6]uint8
		copy(hc[:], h13[27:33])
		hc[t.Rank()]++
		sd = mathai.LookupHonorDeficit(hc[:])
	}
	comp := &ctx.Comp[su]
	best0 := 31
	best1 := 31
	for i := 0; i <= needMelds; i++ {
		j := needMelds - i
		if v := int(sd.D0[i]) + int(comp.MeldOnly[j]); v < best0 {
			best0 = v
		}
		if v := int(sd.D1[i]) + int(comp.MeldOnly[j]); v < best1 {
			best1 = v
		}
		if v := int(sd.D0[i]) + int(comp.MeldPair[j]); v < best1 {
			best1 = v
		}
	}
	return best1, best0
}

func tileTouchesHand(h *mathai.Counts, t mathai.Tile, qiduiPossible bool) bool {
	if h[t] > 0 {
		return true
	}
	if !t.IsSuited() {
		return false
	}
	r := t.Rank()
	if r >= 1 && h[t-1] > 0 {
		return true
	}
	if r <= 7 && h[t+1] > 0 {
		return true
	}
	if r >= 2 && h[t-2] > 0 {
		return true
	}
	if r <= 6 && h[t+2] > 0 {
		return true
	}
	return qiduiPossible && false
}

func relShantenScore(bestSh, sh int) float32 {
	diff := bestSh - sh // <= 0
	if diff < -2 {
		diff = -2
	}
	return 1.0 + 0.5*float32(diff)
}

func clampF32(v, lo, hi float32) float32 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func safeDiv(num, den float32) float32 {
	if den <= 0 {
		return 0
	}
	return num / den
}

func softNorm(x, k float32) float32 {
	ax := x
	if ax < 0 {
		ax = -ax
	}
	den := k + ax
	if den <= 0 {
		return 0
	}
	return x / den
}

type hand13Metrics struct {
	S          int     // MinShanten
	U          int     // Exact unclipped MinShanten-improving unseen mass (or winning mass at S=0)
	Q          int     // Qidui-improving (or Qidui-winning) unseen mass when closed
	B          int     // Unclipped Baotou-improving (or BT-winning) unseen mass
	K          int     // Number of distinct improving/winning tile types
	F          int     // Sum(r[x] * winningFan[x]) at S=0 (0 otherwise)
	H          int     // Sum(r[x] * I(winningFan[x] >= 2)) at S=0 (0 otherwise)
	HigherFanU int     // Sum(r[x] * I(winningFan[x] > curHuFan)) at S=0 (0 if curHuFan==0)
	Z          float32 // F / (R + F)
}

func betterMetrics(a hand13Metrics, tileA int, b hand13Metrics, tileB int) bool {
	if a.S != b.S {
		return a.S < b.S
	}
	if a.U != b.U {
		return a.U > b.U
	}
	if a.F != b.F {
		return a.F > b.F
	}
	return tileA < tileB
}

// evalHand13V3 computes exact zero-alloc Schema v3 unclipped ukeire, Qidui union ukeire,
// Baotou ukeire, wait diversity, and winning-fan density for a 13-equivalent hand.
func evalHand13V3(
	h13 *mathai.Counts,
	ev *mathai.Hand13Eval,
	rem *mathai.Counts,
	openMelds, chainCount, chainPiao int,
	cfg mathai.RuleConfig,
	totalRem int,
	curHuFan int,
) hand13Metrics {
	m := hand13Metrics{S: ev.MinShanten}
	if totalRem <= 0 {
		return m
	}
	ctx := mathai.NewHandSuitCtx(h13)
	needMelds := 4 - openMelds
	j := int(h13[mathai.TileBai])

	if ev.Baotou {
		for t := range NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			hu := ctx.EvalHuAfterDraw(h13, mathai.Tile(t), openMelds, chainCount, chainPiao, cfg)
			if hu.CanHu {
				m.U += r
				m.B += r
				m.K++
				m.F += r * hu.Fan
				if hu.Fan >= 2 {
					m.H += r
				}
				if curHuFan > 0 && hu.Fan > curHuFan {
					m.HigherFanU += r
				}
				if hu.IsQidui {
					m.Q += r
				}
			}
		}
		m.Z = safeDiv(float32(m.F), float32(totalRem+m.F))
		return m
	}

	if ev.MinShanten == 0 {
		closedQ := openMelds == 0
		for t := range NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			tt := mathai.Tile(t)
			if t != int(mathai.TileBai) && !tileTouchesHand(h13, tt, closedQ) {
				continue
			}
			hu := ctx.EvalHuAfterDraw(h13, tt, openMelds, chainCount, chainPiao, cfg)
			if hu.CanHu {
				m.U += r
				m.K++
				m.F += r * hu.Fan
				if hu.Fan >= 2 {
					m.H += r
				}
				if curHuFan > 0 && hu.Fan > curHuFan {
					m.HigherFanU += r
				}
				if hu.IsQidui {
					m.Q += r
				}
			}
			btImp := false
			if ev.StdBTShanten == 1 && improvesBaotou(h13, &ctx, tt, needMelds, j) {
				btImp = true
			}
			if !btImp && closedQ && ev.QiduiBTShan == 1 {
				if t == int(mathai.TileBai) || (j >= 1 && (h13[t]&1) == 1 && ev.Pairs < 6) {
					btImp = true
				}
			}
			if btImp {
				m.B += r
			}
		}
		m.Z = safeDiv(float32(m.F), float32(totalRem+m.F))
		return m
	}

	// Non-tenpai (MinShanten >= 1): union Standard and Qidui min-shanten improvement bitsets.
	stdActive := ev.StdShanten == ev.MinShanten
	closedQ := openMelds == 0
	qActive := closedQ && ev.QiduiShanten == ev.MinShanten
	qBTActive := closedQ && ev.QiduiBTShan <= ev.StdBTShanten

	baseStdDef := ev.StdShanten + 1 + j
	baseBTDef := ev.StdBTShanten + max(j-1, 0)
	if j == 0 {
		baseBTDef = ev.StdBTShanten - 1
	}

	var uMask, qMask, bMask uint64
	for t := range NumTiles {
		r := int(rem[t])
		if r == 0 || h13[t] >= 4 {
			continue
		}
		bit := uint64(1) << uint(t)
		if t == int(mathai.TileBai) {
			uMask |= bit
			bMask |= bit
			if closedQ && ev.QiduiShanten >= 1 {
				qMask |= bit
			}
			continue
		}
		tt := mathai.Tile(t)
		if closedQ && (h13[t]&1) == 1 {
			if ev.QiduiShanten >= 1 {
				qMask |= bit
				if qActive {
					uMask |= bit
				}
			}
			if qBTActive && ev.QiduiBTShan >= 1 && ev.Pairs < 6 {
				bMask |= bit
			}
		}
		if !tileTouchesHand(h13, tt, false) {
			continue
		}
		stdDef14, btDef14 := deficitAfterAdd(h13, &ctx, tt, needMelds)
		if stdActive && stdDef14 < baseStdDef {
			uMask |= bit
		}
		if btDef14 < baseBTDef {
			bMask |= bit
		}
	}

	m.K = bits.OnesCount64(uMask)
	for mask := uMask; mask != 0; mask &= mask - 1 {
		m.U += int(rem[bits.TrailingZeros64(mask)])
	}
	for mask := qMask; mask != 0; mask &= mask - 1 {
		m.Q += int(rem[bits.TrailingZeros64(mask)])
	}
	for mask := bMask; mask != 0; mask &= mask - 1 {
		m.B += int(rem[bits.TrailingZeros64(mask)])
	}
	return m
}

func tileIsolationScore(h14 *mathai.Counts, t int) int {
	if t == int(mathai.TileBai) {
		return -100
	}
	tt := mathai.Tile(t)
	if !tt.IsSuited() {
		if h14[t] == 1 {
			return 30
		}
		return 10 - int(h14[t])*4
	}
	r := tt.Rank()
	conn := int(h14[t]-1) * 4
	if r >= 1 {
		conn += int(h14[t-1]) * 3
	}
	if r <= 7 {
		conn += int(h14[t+1]) * 3
	}
	if r >= 2 {
		conn += int(h14[t-2])
	}
	if r <= 6 {
		conn += int(h14[t+2])
	}
	score := 20 - conn
	if r == 0 || r == 8 {
		score += 2
	}
	return score
}

// fillPostMeldV3 computes action-conditioned Schema v3 post-call ukeire, shanten/ukeire deltas,
// fan density, and post-meld Piao signal for Peng/Chi options (capped to top-2 min-shanten
// discards + optional Piao discard for deterministic <25us zero-alloc performance).
func fillPostMeldV3(
	h14 *mathai.Counts,
	newOpenMelds int,
	wasBT bool,
	rem *mathai.Counts,
	chainCount, chainPiao int,
	cfg mathai.RuleConfig,
	totalRem int,
	refM hand13Metrics,
	avail float32,
	out []float32,
) {
	ctx := mathai.NewHandSuitCtx(h14)
	bestMinSh := 99
	var candEv [NumTiles]mathai.Hand13Eval
	var candValid [NumTiles]bool
	canPostPiao := false

	for t := range NumTiles {
		if h14[t] == 0 {
			continue
		}
		ev := ctx.EvalAfterDiscard(h14, mathai.Tile(t), newOpenMelds)
		candEv[t] = ev
		candValid[t] = true
		if ev.MinShanten < bestMinSh {
			bestMinSh = ev.MinShanten
		}
		if t == int(mathai.TileBai) && wasBT && ev.Baotou {
			canPostPiao = true
		}
	}
	if bestMinSh >= 99 {
		return
	}

	// Select up to top-2 min-shanten discard candidates ordered by (BT desc, MinBTSh asc, isolation desc, tileID asc).
	cands := [3]int{-1, -1, -1}
	nCands := 0
	betterCand := func(a, b int) bool {
		ea, eb := candEv[a], candEv[b]
		if ea.Baotou != eb.Baotou {
			return ea.Baotou
		}
		if ea.MinBTShanten != eb.MinBTShanten {
			return ea.MinBTShanten < eb.MinBTShanten
		}
		ia, ib := tileIsolationScore(h14, a), tileIsolationScore(h14, b)
		if ia != ib {
			return ia > ib
		}
		return a < b
	}
	for t := range NumTiles {
		if !candValid[t] || candEv[t].MinShanten != bestMinSh {
			continue
		}
		if cands[0] < 0 || betterCand(t, cands[0]) {
			cands[1] = cands[0]
			cands[0] = t
		} else if cands[1] < 0 || betterCand(t, cands[1]) {
			cands[1] = t
		}
	}
	if cands[0] >= 0 {
		nCands = 1
		if cands[1] >= 0 {
			nCands = 2
		}
	}
	if canPostPiao {
		bai := int(mathai.TileBai)
		if cands[0] != bai && cands[1] != bai {
			cands[nCands] = bai
			nCands++
		}
	}

	var bestM hand13Metrics
	bestT := -1
	var maxPostZ float32
	for i := range nCands {
		t := cands[i]
		h13 := *h14
		h13[t]--
		ev := candEv[t]
		nc, np := 0, 0
		if t == int(mathai.TileBai) && canPostPiao {
			nc = chainCount + 1
			np = chainPiao + 1
		}
		m := evalHand13V3(&h13, &ev, rem, newOpenMelds, nc, np, cfg, totalRem, 0)
		if m.Z > maxPostZ {
			maxPostZ = m.Z
		}
		if bestT < 0 || betterMetrics(m, t, bestM, bestT) {
			bestT = t
			bestM = m
		}
	}
	if bestT < 0 {
		return
	}

	rf := float32(totalRem)
	out[0] = avail
	out[1] = softNorm(float32(refM.S-bestM.S), 1.0)
	out[2] = safeDiv(float32(bestM.U), rf)
	if refM.S == bestM.S {
		out[3] = softNorm(float32(bestM.U-refM.U), 4.0)
	}
	out[4] = bestM.Z
	out[5] = safeDiv(float32(bestM.H), rf)
	out[6] = maxPostZ
	if canPostPiao {
		out[7] = 1.0
	}
}
