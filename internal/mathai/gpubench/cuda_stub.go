//go:build !windows

package gpubench

import "fmt"

// Engine is a stub on non-Windows hosts where nvcuda.dll is unavailable.
type Engine struct{}

func NewEngine(deviceOrdinal int) (*Engine, error) {
	return nil, fmt.Errorf("gpubench: CUDA DLL backend currently supports Windows only")
}

func (e *Engine) DeviceSummary() string { return "unavailable" }
func (e *Engine) KernelStats() string   { return "unavailable" }
func (e *Engine) Close()                {}

func (e *Engine) QueryABISizes() ([6]int32, error) {
	return [6]int32{}, fmt.Errorf("gpubench: unsupported platform")
}

func (e *Engine) VerifyPCGDecks(baseSeed uint64, numSeeds, rounds int) ([][136]uint8, error) {
	return nil, fmt.Errorf("gpubench: unsupported platform")
}

func (e *Engine) EvalViews(views []GpuView, params GpuSolverParams) ([]GpuAction, error) {
	return nil, fmt.Errorf("gpubench: unsupported platform")
}

func (e *Engine) RunMatchesBatch(baseSeed, seedStride uint64, numSeeds int, mode int32, cfg GpuRuleConfig, params [4]GpuSolverParams, batchSeeds int) ([]GpuMatchOut, error) {
	return nil, fmt.Errorf("gpubench: unsupported platform")
}
