package mathai

// Hand13Eval contains exact multi-branch shanten and baotou state for a 13-3m tile hand.
type Hand13Eval struct {
	StdShanten   int  // exact standard shanten (0 = tenpai)
	StdBTShanten int  // exact standard baotou shanten (0 = standard baotou)
	QiduiShanten int  // exact qidui shanten (99 if openMelds > 0)
	QiduiBTShan  int  // exact qidui baotou shanten (99 if openMelds > 0)
	MinShanten   int  // min(StdShanten, QiduiShanten)
	MinBTShanten int  // min(StdBTShanten, QiduiBTShan)
	StdBaotou    bool // true iff hand13 + ANY tile wins standard
	QiduiBaotou  bool // true iff openMelds==0 && hand13 + ANY tile wins qidui
	Baotou       bool // StdBaotou || QiduiBaotou
	Jokers       int
	Pairs        int // natural non-joker pairs floor(c[t]/2)
	Quads        int // natural non-joker quads (c[t] == 4)
}

// EvaluateHand13 computes exact shanten and baotou flags for a (13 - 3*openMelds) closed hand.
func EvaluateHand13(c *Counts, openMelds int) Hand13Eval {
	j := int(c[TileBai])
	needMelds := 4 - openMelds
	def := ComputeHandDeficits(c)

	// Standard shanten: deficit(4-m melds + 1 pair) - j - 1
	stdDef := int(def.MeldPair[needMelds]) - j
	if stdDef < 1 {
		stdDef = 1 // 13-tile hand always needs at least 1 tile to reach 14
	}
	stdShanten := stdDef - 1

	// Standard baotou shanten: target is (4-m melds) + 1 白板.
	var stdBT int
	if j == 0 {
		stdBT = int(def.MeldOnly[needMelds]) + 1
	} else {
		stdBT = int(def.MeldOnly[needMelds]) - (j - 1)
		if stdBT < 0 {
			stdBT = 0
		}
	}

	ev := Hand13Eval{
		StdShanten:   stdShanten,
		StdBTShanten: stdBT,
		QiduiShanten: 99,
		QiduiBTShan:  99,
		StdBaotou:    j >= 1 && int(def.MeldOnly[needMelds]) <= j-1,
		Jokers:       j,
	}

	// Count natural pairs, odd singles, and quads among non-jokers.
	pairs, odds, quads := 0, 0, 0
	for t := range TileBai {
		cnt := int(c[t])
		pairs += cnt / 2
		odds += cnt & 1
		if cnt == 4 {
			quads++
		}
	}
	ev.Pairs = pairs
	ev.Quads = quads

	if openMelds == 0 {
		// Qidui shanten: target is 7 pairs (14 tiles).
		k2 := min(pairs, 7)
		k1 := min(odds, 7-k2)
		qDef := 14 - 2*k2 - k1 - j
		if qDef < 1 {
			qDef = 1
		}
		ev.QiduiShanten = qDef - 1

		// Qidui baotou shanten: target is 6 pairs + 1 白板.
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

// CanStandardHu reports whether a (14 - 3*openMelds) closed hand forms (4-openMelds) melds + 1 pair.
func CanStandardHu(c *Counts, openMelds int) bool {
	j := int(c[TileBai])
	needMelds := 4 - openMelds
	def := ComputeHandDeficits(c)
	return int(def.MeldPair[needMelds]) <= j
}

// CanQiduiHu reports whether a 14-tile closed hand (openMelds == 0) forms 7 pairs.
// Also returns the number of natural quads (including 4 real 白板 when all other 10 tiles are natural pairs).
func CanQiduiHu(c *Counts, openMelds int) (ok bool, quads int) {
	if openMelds != 0 {
		return false, 0
	}
	j := int(c[TileBai])
	odds := 0
	for t := range TileBai {
		cnt := int(c[t])
		odds += cnt & 1
		if cnt == 4 {
			quads++
		}
	}
	if odds > j {
		return false, 0
	}
	// Rule §1.3: 4 real 白板 count as 1 quad iff all remaining non-joker tiles are natural pairs (odds == 0).
	if j == 4 && odds == 0 {
		quads++
	}
	return true, quads
}

// branchGain catches progress on an active route hidden by a different route's
// smaller shanten. A called meld closes the seven-pairs route.
func (e *Hand13Eval) branchGain(child *Hand13Eval, baotou, closedQ bool) bool {
	return child.StdShanten < e.StdShanten || baotou && (child.StdBTShanten < e.StdBTShanten ||
		closedQ && child.QiduiBTShan < e.QiduiBTShan)
}

// HuResult holds the exact winning evaluation matching aihangma.com's /portal/api/tools/fan-calc.
type HuResult struct {
	CanHu         bool
	Fan           int  // Total fan multiplier (1..512), 0 if cannot hu
	IsQidui       bool // True if the max-fan branch is Qidui
	QiduiQuads    int  // 0..3 for Qidui branch
	Baotou        bool // True if the 13-tile pre-draw hand was in baotou (either branch)
	BranchBaotou  bool // True if the winning max-fan branch earned the ×2 baotou bonus
	HasFourBaiban bool // True if handJokers + chainPiao == 4
}

// EvaluateHu evaluates exact winning legality and fan multiplier for hand13 + draw.
// chainCount is the total piao+gang chain count (0..6); chainPiao is the number of
// piao discards within the current unbroken chain (0..3).
func EvaluateHu(hand13 *Counts, draw Tile, openMelds int, chainCount, chainPiao int, cfg RuleConfig) HuResult {
	h14 := *hand13
	h14[draw]++

	e13 := EvaluateHand13(hand13, openMelds)
	j14 := int(h14[TileBai])
	has4Bai := (j14 + chainPiao) == 4
	chainMult := 1 << chainCount
	baiMult := 1
	if has4Bai {
		baiMult = 2
	}

	best := HuResult{
		Baotou:        e13.Baotou,
		HasFourBaiban: has4Bai,
	}

	// Branch 1: Standard (4 melds + 1 pair)
	if CanStandardHu(&h14, openMelds) {
		// Check YouCaiBiKao: if holding >=1 joker in winning hand, plain pinghu is forbidden
		// (must have baotou or chain > 0).
		stdLegal := !cfg.YouCaiBiKao || j14 == 0 || e13.StdBaotou || chainCount > 0
		if stdLegal {
			fan := 1 * chainMult * baiMult
			if e13.StdBaotou {
				fan *= 2
			}
			best.CanHu = true
			best.Fan = fan
			best.IsQidui = false
			best.BranchBaotou = e13.StdBaotou
		}
	}

	// Branch 2: Qidui (only when openMelds == 0)
	if ok, quads := CanQiduiHu(&h14, openMelds); ok {
		fan := (1 << (1 + quads)) * chainMult * baiMult
		if e13.QiduiBaotou {
			fan *= 2
		}
		if !best.CanHu || fan > best.Fan || (fan == best.Fan && !best.IsQidui) {
			best.CanHu = true
			best.Fan = fan
			best.IsQidui = true
			best.QiduiQuads = quads
			best.BranchBaotou = e13.QiduiBaotou
		}
	}

	return best
}

// WinPayoffs returns the exact 4-player score deltas when winner wins with fan.
// Dealer wins: +24*base*fan; each non-dealer pays -8*base*fan.
// Non-dealer wins: +10*base*fan; dealer pays -8*base*fan; other 2 non-dealers pay -1*base*fan.
func WinPayoffs(winner, dealer, fan, base int) [4]int {
	var delta [4]int
	unit := base * fan
	if winner == dealer {
		for s := range 4 {
			if s == winner {
				delta[s] = 24 * unit
			} else {
				delta[s] = -8 * unit
			}
		}
	} else {
		for s := range 4 {
			if s == winner {
				delta[s] = 10 * unit
			} else if s == dealer {
				delta[s] = -8 * unit
			} else {
				delta[s] = -1 * unit
			}
		}
	}
	return delta
}

// HasChiOption reports without heap allocation whether c has any valid chi pair for target.
func HasChiOption(c *Counts, target Tile) bool {
	if !target.IsSuited() {
		return false
	}
	rank := target.Rank()
	if rank >= 2 && c[target-2] > 0 && c[target-1] > 0 {
		return true
	}
	if rank >= 1 && rank <= 7 && c[target-1] > 0 && c[target+1] > 0 {
		return true
	}
	if rank <= 6 && c[target+1] > 0 && c[target+2] > 0 {
		return true
	}
	return false
}

// LegalChiOptions returns all distinct valid [2]Tile hand pairs that can chi target.
// Caller must verify chiCount < MaxChiMelds and target != TileBai.
func LegalChiOptions(c *Counts, target Tile) [][2]Tile {
	if !target.IsSuited() {
		return nil
	}
	rank := target.Rank()
	var opts [][2]Tile
	// (target-2, target-1, target)
	if rank >= 2 && c[target-2] > 0 && c[target-1] > 0 {
		opts = append(opts, [2]Tile{target - 2, target - 1})
	}
	// (target-1, target, target+1)
	if rank >= 1 && rank <= 7 && c[target-1] > 0 && c[target+1] > 0 {
		opts = append(opts, [2]Tile{target - 1, target + 1})
	}
	// (target, target+1, target+2)
	if rank <= 6 && c[target+1] > 0 && c[target+2] > 0 {
		opts = append(opts, [2]Tile{target + 1, target + 2})
	}
	return opts
}

// LegalAnGangs returns all non-joker tiles for which c has 4 copies in hand.
func LegalAnGangs(c *Counts) []Tile {
	var out []Tile
	for t := range TileBai {
		if c[t] == 4 {
			out = append(out, Tile(t))
		}
	}
	return out
}

// LegalBuGangs returns all tiles that match an existing MeldPeng and appear in c.
func LegalBuGangs(c *Counts, melds []Meld) []Tile {
	var out []Tile
	for _, m := range melds {
		if m.Kind == MeldPeng && m.Tiles[0] != TileBai && c[m.Tiles[0]] > 0 {
			out = append(out, m.Tiles[0])
		}
	}
	return out
}

// CountChiMelds returns how many chi melds are in melds.
func CountChiMelds(melds []Meld) int {
	n := 0
	for _, m := range melds {
		if m.Kind == MeldChi {
			n++
		}
	}
	return n
}

// IsPiaoDiscard reports whether discarding TileBai from hand14 (after having preDrawBaotou)
// constitutes a valid 财飘 (maintaining baotou after discarding 白板).
// Rule §1.3: 爆头态打白板继续听任意牌胡 = 财飘 (chain + 1).
// Note: Even if you weren't previously in baotou, wait — can you start piao ONLY from baotou?
// Rule §1.3 explicitly states: "打出非飘非杠的牌（含非爆头态打白板）→ 链断重新计数" and
// "爆头状态打出财神继续听任意牌胡 = 爆头 × 飘 1 动作 ×4".
// Also in catch-play circle after eating/penging, discarding 白板 while remaining in baotou extends the piao chain!
func IsPiaoDiscard(hand14 *Counts, preDrawBaotou bool, openMelds int) bool {
	if !preDrawBaotou || hand14[TileBai] == 0 {
		return false
	}
	after := *hand14
	after[TileBai]--
	return EvaluateHand13(&after, openMelds).Baotou
}
