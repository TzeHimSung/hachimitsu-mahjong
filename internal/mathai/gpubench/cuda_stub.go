//go:build !windows && !(linux && cgo)

package gpubench

import "fmt"

// Engine is a stub on platforms without Windows CUDA or Linux SYCL support.
type Engine struct{}

func NewEngine(deviceOrdinal int) (*Engine, error) {
	return nil, fmt.Errorf("gpubench: GPU backend requires Windows (CUDA) or Linux with CGO (Intel SYCL)")
}

func (e *Engine) DeviceSummary() string { return "unavailable" }
func (e *Engine) KernelStats() string   { return "unavailable" }
func (e *Engine) Close()                {}

func (e *Engine) EvalViews(views []GpuView) ([]GpuAction, error) {
	return nil, fmt.Errorf("gpubench: unsupported platform")
}

func (e *Engine) RunMatchesBatch(baseSeed, seedStride uint64, numSeeds int, mode int32, policyB PolicyKind, cfg GpuRuleConfig, batchSeeds int) ([]GpuMatchOut, error) {
	return nil, fmt.Errorf("gpubench: unsupported platform")
}
