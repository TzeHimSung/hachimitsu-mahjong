//go:build !windows

package rlinfer

import (
	"errors"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

type Options struct {
	IntraOpThreads  int
	InterOpThreads  int
	SkipSchemaCheck bool
}

type Engine struct{}

func NewEngine(modelPath string, opts Options) (*Engine, error) {
	return nil, errors.New("rlinfer: zero-CGO onnxruntime loader is only implemented on windows")
}

func (e *Engine) Summary() string   { return "unsupported" }
func (e *Engine) SchemaVersion() int { return 0 }
func (e *Engine) TileChannels() int  { return 0 }
func (e *Engine) GlobalDim() int     { return 0 }
func (e *Engine) Close()            {}
func (e *Engine) EvalRawBatch(batch int, tile []float32, seq []int32, glob []float32, maskF []float32, dstLogits []float32) error {
	return errors.New("rlinfer: unsupported platform")
}
func (e *Engine) Decide(v *mathai.GameView) (mathai.Action, error) {
	return mathai.Action{}, errors.New("rlinfer: unsupported platform")
}
