package mathai

import "math"

// MathPlayer wraps a MathSolver as a named simulator Player.
type MathPlayer struct {
	name   string
	solver *MathSolver
}

func NewMathPlayer(name string, s *MathSolver) *MathPlayer {
	return &MathPlayer{name: name, solver: s}
}

func (p *MathPlayer) Name() string              { return p.name }
func (p *MathPlayer) Decide(v *GameView) Action { return p.solver.Decide(v) }

// TsumogiriBot always discards the drawn tile and passes every response window.
// Matches the baseline bot currently in internal/bot/strategy.go.
type TsumogiriBot struct{}

func (TsumogiriBot) Name() string { return "Tsumogiri" }

func (TsumogiriBot) Decide(v *GameView) Action {
	if v.Phase == "draw" {
		if v.DrawnTile != NoTile && v.Hand[v.DrawnTile] > 0 {
			return Action{Kind: ActDiscard, Tile: v.DrawnTile}
		}
		for t := range NumTileTypes {
			if v.Hand[t] > 0 {
				return Action{Kind: ActDiscard, Tile: Tile(t)}
			}
		}
	}
	return Action{Kind: ActPass}
}

// GreedyShantenBot is a classic rule-based shanten + ukeire Mahjong bot:
//   - Always takes immediate Hu when legal (never piao, never gang, never upgrade to baotou)
//   - Minimizes standard shanten, tie-breaking by unweighted 1-step ukeire
//   - Greedily calls Peng/Chi whenever it strictly decreases standard shanten
//   - Never discards 白板 voluntarily
type GreedyShantenBot struct{}

func (GreedyShantenBot) Name() string { return "GreedyShanten" }

func (GreedyShantenBot) Decide(v *GameView) Action {
	openMelds := len(v.Melds[v.Seat])
	b := BuildBelief(v)

	switch v.Phase {
	case "draw":
		if v.DrawnTile != NoTile {
			h13 := v.Hand
			h13[v.DrawnTile]--
			if EvaluateHu(&h13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config).CanHu {
				return Action{Kind: ActHu}
			}
		}
		if v.Restricted() {
			return Action{Kind: ActDiscard, Tile: v.DrawnTile}
		}
		bestD := v.DrawnTile
		bestSh := 99
		bestUke := -1
		for t := range NumTileTypes {
			if v.Hand[t] == 0 {
				continue
			}
			// Avoid discarding 白板 unless forced
			if t == TileBai && v.Hand.Total() > int(v.Hand[TileBai]) {
				continue
			}
			h13 := v.Hand
			h13[t]--
			ev := EvaluateHand13(&h13, openMelds)
			sh := ev.StdShanten
			uke := countSimpleUkeire(&h13, &b.Rem, openMelds, sh)
			if sh < bestSh || (sh == bestSh && uke > bestUke) {
				bestSh = sh
				bestUke = uke
				bestD = Tile(t)
			}
		}
		return Action{Kind: ActDiscard, Tile: bestD}

	case "response_peng":
		if v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai || v.Hand[v.LastDiscard] < 2 {
			return Action{Kind: ActPass}
		}
		curSh := EvaluateHand13(&v.Hand, openMelds).StdShanten
		hP := v.Hand
		hP[v.LastDiscard] -= 2
		for d := range TileBai {
			if hP[d] == 0 {
				continue
			}
			h13 := hP
			h13[d]--
			if EvaluateHand13(&h13, openMelds+1).StdShanten < curSh {
				return Action{Kind: ActPeng, Tile: v.LastDiscard}
			}
		}
		return Action{Kind: ActPass}

	case "response_chi":
		if v.Restricted() || v.LastDiscard == NoTile || v.LastDiscard == TileBai || CountChiMelds(v.Melds[v.Seat]) >= MaxChiMelds {
			return Action{Kind: ActPass}
		}
		opts := LegalChiOptions(&v.Hand, v.LastDiscard)
		if len(opts) == 0 {
			return Action{Kind: ActPass}
		}
		curSh := EvaluateHand13(&v.Hand, openMelds).StdShanten
		for _, opt := range opts {
			hC := v.Hand
			hC[opt[0]]--
			hC[opt[1]]--
			for d := range TileBai {
				if hC[d] == 0 {
					continue
				}
				h13 := hC
				h13[d]--
				if EvaluateHand13(&h13, openMelds+1).StdShanten < curSh {
					return Action{Kind: ActChi, Tile: v.LastDiscard, ChiTiles: opt}
				}
			}
		}
		return Action{Kind: ActPass}
	}
	return Action{Kind: ActPass}
}

func countSimpleUkeire(h13 *Counts, rem *Counts, openMelds, curSh int) int {
	uke := 0
	needMelds := 4 - openMelds
	baseDef := int(ComputeHandDeficits(h13).MeldPair[needMelds])
	for t := range NumTileTypes {
		if rem[t] == 0 || h13[t] >= 4 {
			continue
		}
		if t == TileBai {
			uke += int(rem[t])
			continue
		}
		if !isTileRelevant(h13, Tile(t), false) {
			continue
		}
		h14 := *h13
		h14[t]++
		if int(ComputeHandDeficits(&h14).MeldPair[needMelds]) < baseDef {
			uke += int(rem[t])
		}
	}
	return uke
}

// StandardEVBot is a strong general-Mahjong pure-efficiency baseline that knows
// wildcards + Qidui + careful melding + basic fan, WITHOUT Hangzhou-specific
// Baotou DP, Bellman 财飘/杠爆/弃胡改爆头, or Dealer-weighted feeding defense.
type StandardEVBot struct{}

func (StandardEVBot) Name() string { return "StandardEV" }

func (StandardEVBot) Decide(v *GameView) Action {
	s := &MathSolver{
		EnablePiao:          false,
		EnableGangChain:     false,
		EnableUpgradeBaotou: false,
		EnableBaotouDP:      false,
		EnableQiduiDP:       true,
		EnableFeedingModel:  false,
		EnableMelds:         true,
	}
	return s.Decide(v)
}

// StandardEVWithBaotouNoStop is an intermediate reference bot: understands Baotou DP
// and Qidui, but does NOT perform Bellman optimal stopping (no 财飘, no 杠爆, no 弃胡改爆头).
type StandardEVWithBaotouNoStop struct{}

func (StandardEVWithBaotouNoStop) Name() string { return "BaotouDP_NoStop" }

func (StandardEVWithBaotouNoStop) Decide(v *GameView) Action {
	s := &MathSolver{
		EnablePiao:          false,
		EnableGangChain:     false,
		EnableUpgradeBaotou: false,
		EnableBaotouDP:      true,
		EnableQiduiDP:       true,
		EnableFeedingModel:  true,
		EnableMelds:         true,
	}
	return s.Decide(v)
}

// PairwiseEloDiff converts an empirical pairwise win rate p in (0, 1) to an
// aihangma.com Elo gap using the platform's exact 500-scale (§1.7):
//
//	E = 1 / (1 + 10^(-ΔR / 500))  =>  ΔR = 500 * log10(p / (1 - p)).
func PairwiseEloDiff(winRate float64) float64 {
	p := clamp(winRate, 0.001, 0.999)
	return 500.0 * math.Log10(p/(1.0-p))
}
