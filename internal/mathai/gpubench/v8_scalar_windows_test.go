package gpubench

import (
	"strings"
	"testing"
)

// OpenV8ScalarTestEngine uses the same NVRTC options, tables, launch and
// parameter ABI as EvalViews, but calls the actual scalar solver on lane zero.
// The normal engine and its cached production image are not changed: the
// cache key includes the entire source. Do not run this helper in parallel.
func OpenV8ScalarTestEngine(t *testing.T) *Engine {
	t.Helper()
	const eval = `extern "C" __global__ void eval_views_kernel(`
	if strings.Count(kernelSource, eval) != 1 {
		t.Fatal("could not identify the production decision entry point")
	}
	original := kernelSource
	defer func() { kernelSource = original }()
	decisionFns, _, _ := strings.Cut(original, eval)
	kernelSource = decisionFns + eval + `
        const uint64_t* suit, const uint64_t* honor, const GpuView* views,
        const GpuSolverParams* params, int32_t count, GpuAction* out) {
    const int i = blockIdx.x;
    if (i >= count || threadIdx.x != 0) return;
    __shared__ GpuView v;
    v = views[i];
    out[i] = solverDecide(suit, honor, v, *params);
}
// Engine looks up this symbol at startup; this module never runs a match.
extern "C" __global__ void sim_matches_kernel() {}
`
	e, err := NewEngine(0)
	if err != nil {
		t.Fatalf("open scalar CUDA decision engine: %v", err)
	}
	t.Cleanup(e.Close)
	return e
}
