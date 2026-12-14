package benchpreset

import (
	"math"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// ArchetypeConfig defines lightweight style biases layered on top of the
// pure-V8 MathSolver.DecideWithEV evaluation for opponent diversity in RL
// training leagues and 1v3 mixed-table benchmarks.
type ArchetypeConfig struct {
	Name          string
	PengBias      float64 // positive => call Peng more aggressively
	ChiBias       float64 // positive => call Chi more aggressively
	MingGangBias  float64
	SelfGangBias  float64
	PiaoBias      float64 // bonus on 白板 piao discard when legal
	ClosedQiduiUp float64 // penalty on open calls when closed QiduiShanten <= 2
}

// ArchetypePlayer wraps a pure-V8 MathSolver with ArchetypeConfig biases.
type ArchetypePlayer struct {
	cfg    ArchetypeConfig
	solver *mathai.MathSolver
}

// NewArchetypePlayer constructs a deterministic diversity opponent backed by V8 EV.
func NewArchetypePlayer(cfg ArchetypeConfig) *ArchetypePlayer {
	return &ArchetypePlayer{cfg: cfg, solver: mathai.NewMathSolver()}
}

func (p *ArchetypePlayer) Name() string { return p.cfg.Name }

func (p *ArchetypePlayer) Decide(v *mathai.GameView) mathai.Action {
	ev := p.solver.DecideWithEV(v)
	switch v.Phase {
	case "draw":
		bestAct := ev.Action
		bestVal := math.Inf(-1)
		if ev.HuSet {
			bestVal = ev.HuEV
			bestAct = mathai.Action{Kind: mathai.ActHu}
		}
		for t := range mathai.TileBai {
			if !ev.SelfGangSet[t] {
				continue
			}
			val := ev.SelfGangEV[t] + p.cfg.SelfGangBias
			if val > bestVal {
				bestVal = val
				if v.Hand[t] == 4 {
					bestAct = mathai.Action{Kind: mathai.ActAnGang, Tile: mathai.Tile(t)}
				} else {
					bestAct = mathai.Action{Kind: mathai.ActBuGang, Tile: mathai.Tile(t)}
				}
			}
		}
		for t := range mathai.NumTileTypes {
			if !ev.DiscardSet[t] {
				continue
			}
			val := ev.DiscardEV[t]
			if mathai.Tile(t) == mathai.TileBai {
				val += p.cfg.PiaoBias
			}
			if val > bestVal {
				bestVal = val
				bestAct = mathai.Action{Kind: mathai.ActDiscard, Tile: mathai.Tile(t)}
			}
		}
		return bestAct

	case "response_peng":
		if !ev.PassSet {
			return ev.Action
		}
		qPen := 0.0
		if p.cfg.ClosedQiduiUp > 0 && len(v.Melds[v.Seat]) == 0 {
			if mathai.EvaluateHand13(&v.Hand, 0).QiduiShanten <= 2 {
				qPen = p.cfg.ClosedQiduiUp
			}
		}
		bestAct := mathai.Action{Kind: mathai.ActPass}
		bestVal := ev.PassEV
		if ev.PengSet {
			val := ev.PengEV + p.cfg.PengBias - qPen
			if val > bestVal {
				bestVal = val
				bestAct = mathai.Action{Kind: mathai.ActPeng, Tile: v.LastDiscard}
			}
		}
		if ev.MingGangSet {
			val := ev.MingGangEV + p.cfg.MingGangBias - qPen
			if val > bestVal {
				bestVal = val
				bestAct = mathai.Action{Kind: mathai.ActMingGang, Tile: v.LastDiscard}
			}
		}
		return bestAct

	case "response_chi":
		if !ev.PassSet {
			return ev.Action
		}
		qPen := 0.0
		if p.cfg.ClosedQiduiUp > 0 && len(v.Melds[v.Seat]) == 0 {
			if mathai.EvaluateHand13(&v.Hand, 0).QiduiShanten <= 2 {
				qPen = p.cfg.ClosedQiduiUp
			}
		}
		opts := mathai.LegalChiOptions(&v.Hand, v.LastDiscard)
		bestAct := mathai.Action{Kind: mathai.ActPass}
		bestVal := ev.PassEV
		for _, opt := range opts {
			lo, hi := opt[0], opt[1]
			if lo > hi {
				lo, hi = hi, lo
			}
			slot := -1
			switch {
			case lo == v.LastDiscard-2 && hi == v.LastDiscard-1:
				slot = 0
			case lo == v.LastDiscard-1 && hi == v.LastDiscard+1:
				slot = 1
			case lo == v.LastDiscard+1 && hi == v.LastDiscard+2:
				slot = 2
			}
			if slot >= 0 && ev.ChiSet[slot] {
				val := ev.ChiEV[slot] + p.cfg.ChiBias - qPen
				if val > bestVal {
					bestVal = val
					bestAct = mathai.Action{Kind: mathai.ActChi, Tile: v.LastDiscard, ChiTiles: opt}
				}
			}
		}
		return bestAct

	default:
		return mathai.Action{Kind: mathai.ActPass}
	}
}

// NewOppShiye returns the closed-hand / seven-pairs leaning opponent preset.
func NewOppShiye() mathai.Player {
	return NewArchetypePlayer(ArchetypeConfig{
		Name:          "opp_shiye",
		PengBias:      -0.30,
		ChiBias:       -0.25,
		SelfGangBias:  -0.15,
		PiaoBias:      0.35,
		ClosedQiduiUp: 0.60,
	})
}

// NewOppYoumiya returns the aggressive 1-joker peng / baotou opponent preset.
func NewOppYoumiya() mathai.Player {
	return NewArchetypePlayer(ArchetypeConfig{
		Name:         "opp_youmiya",
		PengBias:     0.45,
		ChiBias:      0.15,
		MingGangBias: 0.20,
		SelfGangBias: 0.25,
		PiaoBias:     0.20,
	})
}

// NewOppAAA returns the fast 0-joker chi-heavy opponent preset.
func NewOppAAA() mathai.Player {
	return NewArchetypePlayer(ArchetypeConfig{
		Name:         "opp_aaa",
		PengBias:     0.15,
		ChiBias:      0.40,
		SelfGangBias: -0.10,
	})
}

// ResolvePlayer resolves a named benchmark opponent preset to a fresh Player.
func ResolvePlayer(name string) (mathai.Player, bool) {
	switch name {
	case "v8", "math":
		return mathai.NewMathPlayer("Base_v8", mathai.NewMathSolver()), true
	case "greedy":
		return mathai.GreedyShantenBot{}, true
	case "tsumogiri":
		return mathai.TsumogiriBot{}, true
	case "opp_shiye":
		return NewOppShiye(), true
	case "opp_youmiya":
		return NewOppYoumiya(), true
	case "opp_aaa":
		return NewOppAAA(), true
	default:
		return nil, false
	}
}
