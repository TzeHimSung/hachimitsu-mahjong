//go:build !windows && !(linux && cgo)

package rlinfer

import (
	"errors"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

type Engine struct{}

func NewEngine(modelPath string, opts Options) (*Engine, error) {
	return nil, errors.New("rlinfer: onnxruntime loader requires windows or linux (with cgo)")
}

func (e *Engine) Summary() string    { return "unsupported" }
func (e *Engine) Provider() string   { return "unsupported" }
func (e *Engine) SchemaVersion() int { return 0 }
func (e *Engine) TileChannels() int  { return 0 }
func (e *Engine) GlobalDim() int     { return 0 }
func (e *Engine) Close()             {}
func (e *Engine) EvalRawBatch(batch int, tile []float32, seq []int32, glob []float32, maskF []float32, dstLogits []float32) error {
	return errors.New("rlinfer: unsupported platform")
}
func (e *Engine) Decide(v *mathai.GameView) (mathai.Action, error) {
	return mathai.Action{}, errors.New("rlinfer: unsupported platform")
}
