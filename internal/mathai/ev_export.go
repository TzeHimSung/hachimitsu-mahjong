package mathai

import "math"

// ActionEVResult captures MathSolver's exact decision along with per-action EV
// estimates for Stage-1 soft knowledge distillation. Production Decide() never
// allocates or populates this struct.
type ActionEVResult struct {
	Action      Action
	DiscardEV   [NumTileTypes]float64
	DiscardSet  [NumTileTypes]bool
	HuEV        float64
	HuSet       bool
	PassEV      float64
	PassSet     bool
	PengEV      float64
	PengSet     bool
	MingGangEV  float64
	MingGangSet bool
	ChiEV       [3]float64 // 0=Low(t-2,t-1), 1=Mid(t-1,t+1), 2=High(t+1,t+2)
	ChiSet      [3]bool
	SelfGangEV  [TileBai]float64
	SelfGangSet [TileBai]bool
}

// DecideWithEV executes the exact same decision logic as Decide(v) while also
// recording per-action EV estimates in ActionEVResult.
func (s *MathSolver) DecideWithEV(v *GameView) ActionEVResult {
	p := s.params()
	b := BuildBeliefWithParams(v, &p)
	var out ActionEVResult
	switch v.Phase {
	case "draw":
		out.Action = s.chooseDrawWithEV(v, &b, nil, &out)
	case "response_peng":
		out.Action = s.decideResponsePengWithEV(v, &b, &out)
	case "response_chi":
		out.Action = s.decideResponseChiWithEV(v, &b, &out)
	default:
		out.Action = Action{Kind: ActPass}
		out.PassEV = 0
		out.PassSet = true
	}
	return out
}

func chiSlotIndex(target Tile, pair [2]Tile) int {
	lo, hi := pair[0], pair[1]
	if lo > hi {
		lo, hi = hi, lo
	}
	if lo == target-2 && hi == target-1 {
		return 0
	}
	if lo == target-1 && hi == target+1 {
		return 1
	}
	if lo == target+1 && hi == target+2 {
		return 2
	}
	return -1
}

// recordV2Overrides integrates Depth-2 refined discard EVs into ev while
// preserving the exact argmax and keeping non-refined discards strictly below
// the refined tier.
func recordV2Overrides(ev *ActionEVResult, tiles []int, v2Vals []float64) {
	if ev == nil || len(tiles) == 0 {
		return
	}
	minV2 := math.Inf(1)
	maxV1Ref := math.Inf(-1)
	var refined [NumTileTypes]bool
	for i, t := range tiles {
		refined[t] = true
		if v2Vals[i] < minV2 {
			minV2 = v2Vals[i]
		}
		if ev.DiscardSet[t] && ev.DiscardEV[t] > maxV1Ref {
			maxV1Ref = ev.DiscardEV[t]
		}
	}
	// Shift non-refined V1 discards so they stay below the refined band without
	// inverting their relative order.
	maxOther := math.Inf(-1)
	for t := range TileBai {
		if ev.DiscardSet[t] && !refined[t] && ev.DiscardEV[t] > maxOther {
			maxOther = ev.DiscardEV[t]
		}
	}
	if !math.IsInf(maxOther, -1) && maxOther >= minV2-0.05 {
		shift := (maxOther - (minV2 - 0.05))
		for t := range TileBai {
			if ev.DiscardSet[t] && !refined[t] {
				ev.DiscardEV[t] -= shift
			}
		}
	}
	for i, t := range tiles {
		ev.DiscardEV[t] = v2Vals[i]
		ev.DiscardSet[t] = true
	}
}
