package rlinfer

import (
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

// RLPlayer wraps a thread-safe ONNX Engine as a mathai.Player for simulator
// and cmd/mathbench evaluation.
type RLPlayer struct {
	name   string
	engine *Engine
}

func NewRLPlayer(name string, eng *Engine) *RLPlayer {
	return &RLPlayer{name: name, engine: eng}
}

func (p *RLPlayer) Name() string { return p.name }

func (p *RLPlayer) Decide(v *mathai.GameView) mathai.Action {
	act, err := p.engine.Decide(v)
	if err != nil {
		var mask [rlfeat.NumActions]uint8
		rlfeat.EncodeLegalMask(v, mask[:])
		return fallbackLegalAction(v, mask[:])
	}
	return act
}

func fallbackLegalAction(v *mathai.GameView, mask []uint8) mathai.Action {
	if v.Phase == "response_peng" || v.Phase == "response_chi" {
		return mathai.Action{Kind: mathai.ActPass}
	}
	if v.DrawnTile != mathai.NoTile && v.Hand[v.DrawnTile] > 0 {
		return mathai.Action{Kind: mathai.ActDiscard, Tile: v.DrawnTile}
	}
	for id := range rlfeat.NumActions {
		if mask[id] != 0 {
			if a, ok := rlfeat.IDToAction(v, id); ok {
				return a
			}
		}
	}
	return mathai.Action{Kind: mathai.ActPass}
}
