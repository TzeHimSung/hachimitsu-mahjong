// Package rlfeat provides the single-source-of-truth feature encoder and exact
// 74-action discrete action space shared across offline data generation,
// vectorized self-play RL, mathbench evaluation, and live ONNX inference.
package rlfeat

import (
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

const (
	// FeatureSchemaVersion is embedded in ONNX metadata and shard headers to
	// guarantee zero train/serve feature drift.
	// v1: 72 tile channels, 96 globals
	// v2: 80 tile channels, 96 globals (v1 prefix + 8 append-only tile channels)
	// v3: 96 tile channels, 152 globals (v2 prefix + 16 unclamped/relative ukeire &
	//     self-gang tile channels + 56 draw-comparison & action-conditioned response globals)
	FeatureSchemaV1      = 1
	FeatureSchemaV2      = 2
	FeatureSchemaVersion = 3

	NumTiles = mathai.NumTileTypes // 34

	// Unified 74-action discrete space across draw, response_peng, response_chi.
	ActIDDiscardBase  = 0  // 0..33: ActDiscard(Tile(id))
	ActIDHu           = 34 // ActHu
	ActIDPass         = 35 // ActPass
	ActIDPeng         = 36 // ActPeng(LastDiscard)
	ActIDChiLow       = 37 // ActChi using (t-2, t-1)
	ActIDChiMid       = 38 // ActChi using (t-1, t+1)
	ActIDChiHigh      = 39 // ActChi using (t+1, t+2)
	ActIDMingGang     = 40 // ActMingGang(LastDiscard)
	ActIDSelfGangBase = 41 // 41..73: ActAnGang or ActBuGang on Tile(id-41), t in 0..32
	NumActions        = 74
)

// IsPostMeldTurn reports whether v is the discard turn immediately following
// a chi or peng (where DrawnTile == NoTile and the server allows post-meld gang).
func IsPostMeldTurn(v *mathai.GameView) bool {
	if v.Phase != "draw" || v.DrawnTile != mathai.NoTile {
		return false
	}
	openMelds := len(v.Melds[v.Seat])
	if openMelds == 0 || v.Hand.Total() != 14-3*openMelds {
		return false
	}
	lastKind := v.Melds[v.Seat][openMelds-1].Kind
	return lastKind == mathai.MeldChi || lastKind == mathai.MeldPeng
}

// EncodeLegalMask fills dst[:NumActions] with 1 for every legal action and 0 otherwise.
// Returns the total number of legal actions (always >= 1 for any valid GameView).
func EncodeLegalMask(v *mathai.GameView, dst []uint8) int {
	for i := range NumActions {
		dst[i] = 0
	}
	count := 0
	mark := func(id int) {
		if dst[id] == 0 {
			dst[id] = 1
			count++
		}
	}

	openMelds := len(v.Melds[v.Seat])
	restricted := v.Restricted()
	liveWall := v.LiveWall()

	switch v.Phase {
	case "draw":
		// 1. Hu (only after an actual draw)
		if v.DrawnTile != mathai.NoTile && v.Hand[v.DrawnTile] > 0 {
			h13 := v.Hand
			h13[v.DrawnTile]--
			if mathai.EvaluateHu(&h13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config).CanHu {
				mark(ActIDHu)
			}
		}

		// 2. AnGang / BuGang (forbidden in last 20 dead-wall tiles)
		if liveWall > 0 && (v.DrawnTile != mathai.NoTile || IsPostMeldTurn(v)) {
			for t := range mathai.TileBai {
				if v.Hand[t] == 4 {
					mark(ActIDSelfGangBase + int(t))
				}
			}
			if !restricted {
				for _, m := range v.Melds[v.Seat] {
					if m.Kind == mathai.MeldPeng && m.Tiles[0] >= 0 && m.Tiles[0] < mathai.TileBai && v.Hand[m.Tiles[0]] >= 1 {
						mark(ActIDSelfGangBase + int(m.Tiles[0]))
					}
				}
			}
		}

		// 3. Discards
		if restricted {
			if v.DrawnTile != mathai.NoTile && v.Hand[v.DrawnTile] > 0 {
				mark(ActIDDiscardBase + int(v.DrawnTile))
			}
		} else {
			for t := range NumTiles {
				if v.Hand[t] > 0 {
					mark(ActIDDiscardBase + t)
				}
			}
		}

		// Defensive guarantee: if restricted had missing DrawnTile in a malformed view.
		if count == 0 {
			for t := range NumTiles {
				if v.Hand[t] > 0 {
					mark(ActIDDiscardBase + t)
					break
				}
			}
		}

	case "response_peng":
		mark(ActIDPass)
		d := v.LastDiscard
		if !restricted && d >= 0 && d < mathai.TileBai {
			if v.Hand[d] >= 2 {
				mark(ActIDPeng)
			}
			if v.Hand[d] == 3 && liveWall > 0 {
				mark(ActIDMingGang)
			}
		}

	case "response_chi":
		mark(ActIDPass)
		d := v.LastDiscard
		if !restricted && d.IsSuited() && mathai.CountChiMelds(v.Melds[v.Seat]) < mathai.MaxChiMelds {
			rank := d.Rank()
			if rank >= 2 && v.Hand[d-2] > 0 && v.Hand[d-1] > 0 {
				mark(ActIDChiLow)
			}
			if rank >= 1 && rank <= 7 && v.Hand[d-1] > 0 && v.Hand[d+1] > 0 {
				mark(ActIDChiMid)
			}
			if rank <= 6 && v.Hand[d+1] > 0 && v.Hand[d+2] > 0 {
				mark(ActIDChiHigh)
			}
		}

	default:
		mark(ActIDPass)
	}

	return count
}

// ActionToID converts a mathai.Action taken in GameView v to its unified action ID in [0, NumActions).
func ActionToID(v *mathai.GameView, a mathai.Action) (int, bool) {
	switch a.Kind {
	case mathai.ActDiscard:
		if a.Tile >= 0 && int(a.Tile) < NumTiles {
			return ActIDDiscardBase + int(a.Tile), true
		}
	case mathai.ActHu:
		return ActIDHu, true
	case mathai.ActPass:
		return ActIDPass, true
	case mathai.ActPeng:
		return ActIDPeng, true
	case mathai.ActMingGang:
		return ActIDMingGang, true
	case mathai.ActAnGang, mathai.ActBuGang:
		if a.Tile >= 0 && a.Tile < mathai.TileBai {
			return ActIDSelfGangBase + int(a.Tile), true
		}
	case mathai.ActChi:
		d := v.LastDiscard
		if !d.IsSuited() {
			return -1, false
		}
		lo, hi := a.ChiTiles[0], a.ChiTiles[1]
		if lo > hi {
			lo, hi = hi, lo
		}
		if lo == d-2 && hi == d-1 {
			return ActIDChiLow, true
		}
		if lo == d-1 && hi == d+1 {
			return ActIDChiMid, true
		}
		if lo == d+1 && hi == d+2 {
			return ActIDChiHigh, true
		}
	}
	return -1, false
}

// IDToAction decodes a unified action ID in [0, NumActions) into a concrete mathai.Action for v.
func IDToAction(v *mathai.GameView, id int) (mathai.Action, bool) {
	switch {
	case id >= ActIDDiscardBase && id < ActIDDiscardBase+NumTiles:
		return mathai.Action{Kind: mathai.ActDiscard, Tile: mathai.Tile(id - ActIDDiscardBase)}, true
	case id == ActIDHu:
		return mathai.Action{Kind: mathai.ActHu}, true
	case id == ActIDPass:
		return mathai.Action{Kind: mathai.ActPass}, true
	case id == ActIDPeng:
		return mathai.Action{Kind: mathai.ActPeng, Tile: v.LastDiscard}, true
	case id == ActIDChiLow:
		d := v.LastDiscard
		if !d.IsSuited() || d.Rank() < 2 {
			return mathai.Action{}, false
		}
		return mathai.Action{Kind: mathai.ActChi, Tile: d, ChiTiles: [2]mathai.Tile{d - 2, d - 1}}, true
	case id == ActIDChiMid:
		d := v.LastDiscard
		if !d.IsSuited() || d.Rank() < 1 || d.Rank() > 7 {
			return mathai.Action{}, false
		}
		return mathai.Action{Kind: mathai.ActChi, Tile: d, ChiTiles: [2]mathai.Tile{d - 1, d + 1}}, true
	case id == ActIDChiHigh:
		d := v.LastDiscard
		if !d.IsSuited() || d.Rank() > 6 {
			return mathai.Action{}, false
		}
		return mathai.Action{Kind: mathai.ActChi, Tile: d, ChiTiles: [2]mathai.Tile{d + 1, d + 2}}, true
	case id == ActIDMingGang:
		return mathai.Action{Kind: mathai.ActMingGang, Tile: v.LastDiscard}, true
	case id >= ActIDSelfGangBase && id < NumActions:
		t := mathai.Tile(id - ActIDSelfGangBase)
		if v.Hand[t] == 4 {
			return mathai.Action{Kind: mathai.ActAnGang, Tile: t}, true
		}
		return mathai.Action{Kind: mathai.ActBuGang, Tile: t}, true
	default:
		return mathai.Action{}, false
	}
}

// SelectMaskedArgmax returns the legal action ID with highest logit.
// Falls back to the first legal action if all legal logits are -Inf/NaN.
func SelectMaskedArgmax(logits []float32, mask []uint8) int {
	bestID := -1
	bestVal := float32(0)
	for i := range NumActions {
		if mask[i] == 0 {
			continue
		}
		v := logits[i]
		// Reject NaN unless no other action exists
		if v != v {
			if bestID < 0 {
				bestID = i
				bestVal = -1e38
			}
			continue
		}
		if bestID < 0 || v > bestVal {
			bestID = i
			bestVal = v
		}
	}
	if bestID < 0 {
		return ActIDPass
	}
	return bestID
}
