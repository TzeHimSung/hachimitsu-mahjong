package mathai

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// SuitDeficit holds the exact minimum number of tiles to add (via draws or
// wildcards) to a single suit or honors group to form:
//   - D0[k]: k complete melds (0 <= k <= 4), no pair
//   - D1[k]: k complete melds (0 <= k <= 4) + 1 pair
//
// Because 白板 is a true wildcard that may substitute even when 4 natural
// copies of a tile are already held (verified against aihangma.com fan-calc),
// no <=4 cap is imposed on target counts; physical availability of natural
// draws is enforced separately via remaining tile counts r[t].
type SuitDeficit struct {
	D0 [5]uint8
	D1 [5]uint8
}

const (
	suitTableSize  = 1953125 // 5^9
	honorTableSize = 15625   // 5^6
	infDeficit     = 31
)

var (
	suitCache  [suitTableSize]atomic.Uint64
	honorOnce  sync.Once
	honorCache [honorTableSize]SuitDeficit
)

func initHonorCache() {
	var c [6]uint8
	for idx := range honorTableSize {
		x := idx
		for i := 5; i >= 0; i-- {
			c[i] = uint8(x % 5)
			x /= 5
		}
		honorCache[idx] = ComputeHonorDeficit(c[:])
	}
}

// LookupHonorDeficit returns the exact SuitDeficit for the 6 non-joker honors (27..32)
// using a precomputed L2-resident lookup table (15,625 entries, ~1 ns per hit).
func LookupHonorDeficit(c []uint8) SuitDeficit {
	key := 0
	for i := range 6 {
		if c[i] > 4 {
			return ComputeHonorDeficit(c)
		}
		key = key*5 + int(c[i])
	}
	honorOnce.Do(initHonorCache)
	return honorCache[key]
}

// ExportPackedHonorTable returns all 15,625 exact honor deficits packed as uint64
// (identical layout to packSuitDeficit, ~125 KB) for GPU L2 upload.
func ExportPackedHonorTable() []uint64 {
	honorOnce.Do(initHonorCache)
	out := make([]uint64, honorTableSize)
	for i := range honorTableSize {
		out[i] = packSuitDeficit(honorCache[i])
	}
	return out
}

// ExportPackedSuitTable populates and returns all 1,953,125 (5^9) exact numbered-suit
// deficits packed as uint64 (~15.625 MB) in parallel across CPU cores for GPU L2 upload.
func ExportPackedSuitTable() []uint64 {
	out := make([]uint64, suitTableSize)
	nw := runtime.GOMAXPROCS(0)
	if nw < 1 {
		nw = 1
	}
	chunk := (suitTableSize + nw - 1) / nw
	var wg sync.WaitGroup
	for w := range nw {
		lo := w * chunk
		hi := min(lo+chunk, suitTableSize)
		if lo >= hi {
			continue
		}
		wg.Add(1)
		go func(start, end int) {
			defer wg.Done()
			var c [9]uint8
			for idx := start; idx < end; idx++ {
				if v := suitCache[idx].Load(); v != 0 {
					out[idx] = v
					continue
				}
				x := idx
				for i := 8; i >= 0; i-- {
					c[i] = uint8(x % 5)
					x /= 5
				}
				v := packSuitDeficit(computeSuitDeficit(c[:]))
				suitCache[idx].Store(v)
				out[idx] = v
			}
		}(lo, hi)
	}
	wg.Wait()
	return out
}

func packSuitDeficit(d SuitDeficit) uint64 {
	var v uint64 = 1 << 63 // populated sentinel bit
	for k := range 5 {
		v |= uint64(d.D0[k]&0x1f) << (k * 5)
		v |= uint64(d.D1[k]&0x1f) << (25 + k*5)
	}
	return v
}

func unpackSuitDeficit(v uint64) SuitDeficit {
	var d SuitDeficit
	for k := range 5 {
		d.D0[k] = uint8((v >> (k * 5)) & 0x1f)
		d.D1[k] = uint8((v >> (25 + k*5)) & 0x1f)
	}
	return d
}

// suitKey encodes 9 counts (each 0..4) into 0..5^9-1.
func suitKey(c []uint8) int {
	key := 0
	for i := range 9 {
		key = key*5 + int(c[i])
	}
	return key
}

// LookupSuitDeficit returns the exact SuitDeficit for a 9-rank numbered suit.
// Uses a lock-free lazy cache: ~1 us on first miss, ~3 ns on hit.
func LookupSuitDeficit(c []uint8) SuitDeficit {
	key := 0
	for i := range 9 {
		if c[i] > 4 {
			return computeSuitDeficit(c)
		}
		key = key*5 + int(c[i])
	}
	if v := suitCache[key].Load(); v != 0 {
		return unpackSuitDeficit(v)
	}
	d := computeSuitDeficit(c)
	suitCache[key].Store(packSuitDeficit(d))
	return d
}

// computeSuitDeficit solves the exact 9-rank DP for a numbered suit.
// State: (s1, s2, m, p)
//   - s1 ∈ [0..4]: sequences (i-1, i, i+1) continuing through rank i
//   - s2 ∈ [0..4]: sequences (i-2, i-1, i) finishing at rank i
//   - m  ∈ [0..4]: total melds started so far (note s1 + s2 <= m <= 4)
//   - p  ∈ [0..1]: whether the pair has been chosen
func computeSuitDeficit(c []uint8) SuitDeficit {
	// Flat index: ((((s1 * 5) + s2) * 5 + m) * 2 + p) => 5*5*5*2 = 250 states.
	const numStates = 250
	var cur, nxt [numStates]uint8
	for i := range cur {
		cur[i] = infDeficit
	}
	cur[0] = 0 // s1=0, s2=0, m=0, p=0

	for rank := range 9 {
		for i := range nxt {
			nxt[i] = infDeficit
		}
		have := int(c[rank])
		maxStartCap := 4
		if rank >= 7 {
			maxStartCap = 0
		}

		for s1 := range 5 {
			for s2 := 0; s1+s2 <= 4; s2++ {
				for m := s1 + s2; m <= 4; m++ {
					remM := 4 - m
					for p := range 2 {
						idx := (((s1*5)+s2)*5+m)*2 + p
						base := cur[idx]
						if base >= infDeficit {
							continue
						}
						maxStart := min(remM, maxStartCap)
						for start := 0; start <= maxStart; start++ {
							remAfterStart := remM - start
							// At most 2 triplets on one rank could ever be useful (since c[rank]<=4
							// and a 3rd triplet would always cost 3 anyway, better placed elsewhere
							// or still covered by trip <= 2 because 4 melds max and 2*3=6 >= 4).
							maxTrip := min(remAfterStart, 2)
							for trip := 0; trip <= maxTrip; trip++ {
								newM := m + start + trip
								maxPair := 1 - p
								for pair := 0; pair <= maxPair; pair++ {
									need := s1 + s2 + start + 3*trip + 2*pair
									add := 0
									if need > have {
										add = need - have
									}
									cost := int(base) + add
									if cost >= infDeficit {
										continue
									}
									nIdx := (((start*5)+s1)*5+newM)*2 + (p + pair)
									if uint8(cost) < nxt[nIdx] {
										nxt[nIdx] = uint8(cost)
									}
								}
							}
						}
					}
				}
			}
		}
		cur = nxt
	}

	var out SuitDeficit
	for m := range 5 {
		// At the end of rank 8, s1 == 0 and s2 == 0 is required for valid completed sequences.
		// Wait: sequences starting at rank 6 have rank 6 -> s1=start, rank 7 -> s2=start,
		// rank 8 -> finished (next s1=0, next s2=0)! Wait: let's verify!
		// At rank 6: start=1 => after rank 6: s1=1, s2=0.
		// At rank 7: uses s1=1, start=0 => after rank 7: s1=0, s2=1.
		// At rank 8: uses s2=1, start=0 => after rank 8: s1=0, s2=0! YES!
		out.D0[m] = cur[m*2]
		out.D1[m] = cur[m*2+1]
	}
	return out
}

// ComputeHonorDeficit computes the exact SuitDeficit for the 6 non-joker honors
// (东, 南, 西, 北, 中, 发 = indices 27..32).
func ComputeHonorDeficit(c []uint8) SuitDeficit {
	var dp0, dp1 [5]uint8
	for m := range 5 {
		dp0[m] = infDeficit
		dp1[m] = infDeficit
	}
	dp0[0] = 0

	for i := range 6 {
		have := int(c[i])
		var n0, n1 [5]uint8
		for m := range 5 {
			n0[m] = infDeficit
			n1[m] = infDeficit
		}
		for m := range 5 {
			c0 := dp0[m]
			c1 := dp1[m]
			if c0 >= infDeficit && c1 >= infDeficit {
				continue
			}
			rem := 4 - m
			maxTrip := min(rem, 2)
			for trip := 0; trip <= maxTrip; trip++ {
				nm := m + trip
				// pair = 0
				need0 := 3 * trip
				add0 := 0
				if need0 > have {
					add0 = need0 - have
				}
				if c0 < infDeficit {
					if v := int(c0) + add0; v < int(n0[nm]) {
						n0[nm] = uint8(v)
					}
				}
				if c1 < infDeficit {
					if v := int(c1) + add0; v < int(n1[nm]) {
						n1[nm] = uint8(v)
					}
				}
				// pair = 1 (transitions dp0 -> n1)
				if c0 < infDeficit {
					need1 := 3*trip + 2
					add1 := 0
					if need1 > have {
						add1 = need1 - have
					}
					if v := int(c0) + add1; v < int(n1[nm]) {
						n1[nm] = uint8(v)
					}
				}
			}
		}
		dp0, dp1 = n0, n1
	}

	return SuitDeficit{D0: dp0, D1: dp1}
}

// HandDeficits holds the min-plus convolution of SuitDeficits across all 4 suits.
type HandDeficits struct {
	MeldOnly [5]uint8 // min |W_k \ C| to form k melds (no pair)
	MeldPair [5]uint8 // min |W_{k,1} \ C| to form k melds + 1 pair
}

// ComputeHandDeficits computes exact combined deficits across Wan, Bing, Tiao, and Honors.
func ComputeHandDeficits(c *Counts) HandDeficits {
	sw := LookupSuitDeficit(c[0:9])
	sb := LookupSuitDeficit(c[9:18])
	st := LookupSuitDeficit(c[18:27])
	sh := LookupHonorDeficit(c[27:33])

	// Convolve W + B
	var wb0, wb1 [5]uint8
	for k := range 5 {
		wb0[k], wb1[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := sw.D0[i] + sb.D0[j]; v < wb0[i+j] {
				wb0[i+j] = v
			}
			if v := sw.D1[i] + sb.D0[j]; v < wb1[i+j] {
				wb1[i+j] = v
			}
			if v := sw.D0[i] + sb.D1[j]; v < wb1[i+j] {
				wb1[i+j] = v
			}
		}
	}

	// Convolve T + H
	var th0, th1 [5]uint8
	for k := range 5 {
		th0[k], th1[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := st.D0[i] + sh.D0[j]; v < th0[i+j] {
				th0[i+j] = v
			}
			if v := st.D1[i] + sh.D0[j]; v < th1[i+j] {
				th1[i+j] = v
			}
			if v := st.D0[i] + sh.D1[j]; v < th1[i+j] {
				th1[i+j] = v
			}
		}
	}

	// Final convolution (W+B) + (T+H)
	var out HandDeficits
	for k := range 5 {
		out.MeldOnly[k], out.MeldPair[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := wb0[i] + th0[j]; v < out.MeldOnly[i+j] {
				out.MeldOnly[i+j] = v
			}
			if v := wb1[i] + th0[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
			if v := wb0[i] + th1[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
		}
	}
	return out
}

func convolveSuit2(a, b SuitDeficit) HandDeficits {
	var out HandDeficits
	for k := range 5 {
		out.MeldOnly[k], out.MeldPair[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := a.D0[i] + b.D0[j]; v < out.MeldOnly[i+j] {
				out.MeldOnly[i+j] = v
			}
			if v := a.D1[i] + b.D0[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
			if v := a.D0[i] + b.D1[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
		}
	}
	return out
}

func convolveSuitWithHand(a SuitDeficit, h HandDeficits) HandDeficits {
	var out HandDeficits
	for k := range 5 {
		out.MeldOnly[k], out.MeldPair[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := a.D0[i] + h.MeldOnly[j]; v < out.MeldOnly[i+j] {
				out.MeldOnly[i+j] = v
			}
			if v := a.D1[i] + h.MeldOnly[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
			if v := a.D0[i] + h.MeldPair[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
		}
	}
	return out
}

// HandSuitCtx caches the 4 individual suit deficits, pairwise suit convolutions,
// 3-suit complements, and base pair/odd/quad counts so 1-tile additions (+t)
// and 1-tile removals (-d) evaluate exact Hand13Eval & Hu legality in O(1)
// without recomputing unchanged suits.
type HandSuitCtx struct {
	Suits [4]SuitDeficit
	Pair  [4][4]HandDeficits // Pair[i][j] for i < j: convolution of suits i and j
	Comp  [4]HandDeficits    // Comp[s]: convolution of the 3 suits != s
	Pairs int
	Odds  int
	Quads int
}

// NewHandSuitCtx builds a HandSuitCtx for any hand counts c.
func NewHandSuitCtx(c *Counts) HandSuitCtx {
	var ctx HandSuitCtx
	ctx.Suits[0] = LookupSuitDeficit(c[0:9])
	ctx.Suits[1] = LookupSuitDeficit(c[9:18])
	ctx.Suits[2] = LookupSuitDeficit(c[18:27])
	ctx.Suits[3] = LookupHonorDeficit(c[27:33])

	p01 := convolveSuit2(ctx.Suits[0], ctx.Suits[1])
	p02 := convolveSuit2(ctx.Suits[0], ctx.Suits[2])
	p03 := convolveSuit2(ctx.Suits[0], ctx.Suits[3])
	p12 := convolveSuit2(ctx.Suits[1], ctx.Suits[2])
	p13 := convolveSuit2(ctx.Suits[1], ctx.Suits[3])
	p23 := convolveSuit2(ctx.Suits[2], ctx.Suits[3])

	ctx.Pair[0][1], ctx.Pair[1][0] = p01, p01
	ctx.Pair[0][2], ctx.Pair[2][0] = p02, p02
	ctx.Pair[0][3], ctx.Pair[3][0] = p03, p03
	ctx.Pair[1][2], ctx.Pair[2][1] = p12, p12
	ctx.Pair[1][3], ctx.Pair[3][1] = p13, p13
	ctx.Pair[2][3], ctx.Pair[3][2] = p23, p23

	ctx.Comp[0] = convolveSuitWithHand(ctx.Suits[1], p23)
	ctx.Comp[1] = convolveSuitWithHand(ctx.Suits[0], p23)
	ctx.Comp[2] = convolveSuitWithHand(ctx.Suits[3], p01)
	ctx.Comp[3] = convolveSuitWithHand(ctx.Suits[2], p01)

	for t := range TileBai {
		cnt := int(c[t])
		ctx.Pairs += cnt / 2
		ctx.Odds += cnt & 1
		if cnt == 4 {
			ctx.Quads++
		}
	}
	return ctx
}

// WithTileAdded returns a new HandSuitCtx for (c + t) using only 1 suit lookup and 3 small convolutions.
// Note: Pair is not populated on the returned ctx because only Comp and Pairs/Odds/Quads are used
// for subsequent EvalAfterDiscard calls!
func (ctx *HandSuitCtx) WithTileAdded(c *Counts, t Tile) HandSuitCtx {
	out := *ctx
	if t == TileBai || t < 0 || int(t) >= NumTileTypes {
		return out
	}
	oldCnt := int(c[t])
	newCnt := oldCnt + 1
	out.Pairs += newCnt/2 - oldCnt/2
	out.Odds += (newCnt & 1) - (oldCnt & 1)
	if oldCnt == 4 {
		out.Quads--
	}
	if newCnt == 4 {
		out.Quads++
	}

	su := t.Suit()
	var sd SuitDeficit
	if su < 3 {
		var sc [9]uint8
		copy(sc[:], c[su*9:su*9+9])
		sc[t.Rank()]++
		sd = LookupSuitDeficit(sc[:])
	} else {
		var hc [6]uint8
		copy(hc[:], c[27:33])
		hc[t.Rank()]++
		sd = LookupHonorDeficit(hc[:])
	}
	out.Suits[su] = sd
	// out.Comp[su] is unchanged (product of the 3 other suits)!
	// For each other suit os != su, its complement is sd * Pair[rem1][rem2]!
	for os := range 4 {
		if os == su {
			continue
		}
		// Find the two suits neither os nor su:
		r1, r2 := -1, -1
		for k := range 4 {
			if k != os && k != su {
				if r1 < 0 {
					r1 = k
				} else {
					r2 = k
				}
			}
		}
		out.Comp[os] = convolveSuitWithHand(sd, ctx.Pair[r1][r2])
	}
	return out
}

// EvalAfterDiscard computes the exact Hand13Eval for (h14 - d) in O(1) using 1 suit lookup.
func (ctx *HandSuitCtx) EvalAfterDiscard(h14 *Counts, d Tile, openMelds int) Hand13Eval {
	needMelds := 4 - openMelds
	j := int(h14[TileBai])
	pairs, odds, quads := ctx.Pairs, ctx.Odds, ctx.Quads
	var stdDefRaw, btDefRaw int

	if d == TileBai {
		j--
		stdDefRaw, btDefRaw = combineOneWithComp(&ctx.Suits[0], &ctx.Comp[0], needMelds)
	} else {
		oldCnt := int(h14[d])
		newCnt := oldCnt - 1
		pairs += newCnt/2 - oldCnt/2
		odds += (newCnt & 1) - (oldCnt & 1)
		if oldCnt == 4 {
			quads--
		}
		if newCnt == 4 {
			quads++
		}
		su := d.Suit()
		var sd SuitDeficit
		if su < 3 {
			var sc [9]uint8
			copy(sc[:], h14[su*9:su*9+9])
			sc[d.Rank()]--
			sd = LookupSuitDeficit(sc[:])
		} else {
			var hc [6]uint8
			copy(hc[:], h14[27:33])
			hc[d.Rank()]--
			sd = LookupHonorDeficit(hc[:])
		}
		stdDefRaw, btDefRaw = combineOneWithComp(&sd, &ctx.Comp[su], needMelds)
	}

	stdDef := stdDefRaw - j
	if stdDef < 1 {
		stdDef = 1
	}
	stdShanten := stdDef - 1

	var stdBT int
	if j == 0 {
		stdBT = btDefRaw + 1
	} else {
		stdBT = btDefRaw - (j - 1)
		if stdBT < 0 {
			stdBT = 0
		}
	}

	ev := Hand13Eval{
		StdShanten:   stdShanten,
		StdBTShanten: stdBT,
		QiduiShanten: 99,
		QiduiBTShan:  99,
		StdBaotou:    j >= 1 && btDefRaw <= j-1,
		Jokers:       j,
		Pairs:        pairs,
		Quads:        quads,
	}

	if openMelds == 0 {
		k2 := min(pairs, 7)
		k1 := min(odds, 7-k2)
		qDef := 14 - 2*k2 - k1 - j
		if qDef < 1 {
			qDef = 1
		}
		ev.QiduiShanten = qDef - 1

		k2b := min(pairs, 6)
		k1b := min(odds, 6-k2b)
		if j == 0 {
			ev.QiduiBTShan = (12 - 2*k2b - k1b) + 1
		} else {
			qBT := (12 - 2*k2b - k1b) - (j - 1)
			if qBT < 0 {
				qBT = 0
			}
			ev.QiduiBTShan = qBT
		}
		ev.QiduiBaotou = j >= 1 && odds <= j-1
	}

	ev.MinShanten = min(ev.StdShanten, ev.QiduiShanten)
	ev.MinBTShanten = min(ev.StdBTShanten, ev.QiduiBTShan)
	ev.Baotou = ev.StdBaotou || ev.QiduiBaotou
	return ev
}

// EvalHuAfterDraw computes the exact HuResult for (hand13 + draw) using the precomputed
// HandSuitCtx of hand13 (1 suit lookup, zero repeated EvaluateHand13).
func (ctx *HandSuitCtx) EvalHuAfterDraw(hand13 *Counts, draw Tile, openMelds, chainCount, chainPiao int, cfg RuleConfig) HuResult {
	j13 := int(hand13[TileBai])
	needMelds := 4 - openMelds
	_, btDef13 := combineOneWithComp(&ctx.Suits[0], &ctx.Comp[0], needMelds)
	stdBT13 := j13 >= 1 && btDef13 <= j13-1
	qBT13 := openMelds == 0 && j13 >= 1 && ctx.Odds <= j13-1

	j14 := j13
	if draw == TileBai {
		j14++
	}
	has4Bai := (j14 + chainPiao) == 4
	chainMult := 1 << chainCount
	baiMult := 1
	if has4Bai {
		baiMult = 2
	}

	best := HuResult{
		Baotou:        stdBT13 || qBT13,
		HasFourBaiban: has4Bai,
	}

	// Branch 1: Standard (4-openMelds melds + 1 pair)
	var stdDef14 int
	if draw == TileBai {
		stdDef14, _ = combineOneWithComp(&ctx.Suits[0], &ctx.Comp[0], needMelds)
	} else {
		su := draw.Suit()
		var sd SuitDeficit
		if su < 3 {
			var sc [9]uint8
			copy(sc[:], hand13[su*9:su*9+9])
			sc[draw.Rank()]++
			sd = LookupSuitDeficit(sc[:])
		} else {
			var hc [6]uint8
			copy(hc[:], hand13[27:33])
			hc[draw.Rank()]++
			sd = LookupHonorDeficit(hc[:])
		}
		stdDef14, _ = combineOneWithComp(&sd, &ctx.Comp[su], needMelds)
	}
	if stdDef14 <= j14 {
		stdLegal := !cfg.YouCaiBiKao || j14 == 0 || stdBT13 || chainCount > 0
		if stdLegal {
			fan := 1 * chainMult * baiMult
			if stdBT13 {
				fan *= 2
			}
			best.CanHu = true
			best.Fan = fan
			best.IsQidui = false
			best.BranchBaotou = stdBT13
		}
	}

	// Branch 2: Qidui (only when openMelds == 0)
	if openMelds == 0 {
		odds14 := ctx.Odds
		quads14 := ctx.Quads
		if draw < TileBai {
			oldCnt := int(hand13[draw])
			newCnt := oldCnt + 1
			odds14 += (newCnt & 1) - (oldCnt & 1)
			if newCnt == 4 {
				quads14++
			}
		}
		if odds14 <= j14 {
			if j14 == 4 && odds14 == 0 {
				quads14++
			}
			fan := (1 << (1 + quads14)) * chainMult * baiMult
			if qBT13 {
				fan *= 2
			}
			if !best.CanHu || fan > best.Fan || (fan == best.Fan && !best.IsQidui) {
				best.CanHu = true
				best.Fan = fan
				best.IsQidui = true
				best.QiduiQuads = quads14
				best.BranchBaotou = qBT13
			}
		}
	}

	return best
}
