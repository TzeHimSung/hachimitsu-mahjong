package rlinfer

import (
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

func repoRoot(t testing.TB) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	return filepath.Clean(filepath.Join(wd, "..", ".."))
}

func testModelPaths(t testing.TB) (string, string) {
	t.Helper()
	root := repoRoot(t)
	onnxPath := os.Getenv("HACHIMITSU_TEST_ONNX")
	if onnxPath == "" {
		onnxPath = filepath.Join(root, "models", "smoke_actor.onnx")
	}
	parityPath := os.Getenv("HACHIMITSU_TEST_PARITY")
	if parityPath == "" {
		parityPath = filepath.Join(root, "models", "smoke_parity.bin")
	}
	return onnxPath, parityPath
}

func TestGoORTParityWithPyTorch(t *testing.T) {
	onnxPath, parityPath := testModelPaths(t)
	if _, err := os.Stat(onnxPath); err != nil {
		t.Skipf("test onnx not present (%v); generate via rl/export_onnx.py", err)
	}
	if _, err := os.Stat(parityPath); err != nil {
		t.Skipf("test parity fixture not present (%v)", err)
	}

	eng, err := NewEngine(onnxPath, Options{IntraOpThreads: 1})
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()
	t.Logf("Loaded: %s", eng.Summary())

	f, err := os.Open(parityPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	var magic [8]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		t.Fatal(err)
	}
	if string(magic[:]) != "HMPR0001" {
		t.Fatalf("bad parity magic %q", string(magic[:]))
	}
	var count, schema uint32
	if err := binary.Read(f, binary.LittleEndian, &count); err != nil {
		t.Fatal(err)
	}
	if err := binary.Read(f, binary.LittleEndian, &schema); err != nil {
		t.Fatal(err)
	}
	if int(schema) != eng.SchemaVersion() {
		t.Fatalf("schema mismatch: fixture=%d model=%d", schema, eng.SchemaVersion())
	}

	b := int(count)
	tileFeatSize := eng.TileChannels() * rlfeat.NumTiles
	globDim := eng.GlobalDim()
	tiles := make([]float32, b*tileFeatSize)
	seqs := make([]int32, b*rlfeat.SeqFeatSize)
	globs := make([]float32, b*globDim)
	masksU8 := make([]uint8, b*rlfeat.NumActions)
	ptLogits := make([]float32, b*rlfeat.NumActions)

	if err := binary.Read(f, binary.LittleEndian, tiles); err != nil {
		t.Fatal(err)
	}
	if err := binary.Read(f, binary.LittleEndian, seqs); err != nil {
		t.Fatal(err)
	}
	if err := binary.Read(f, binary.LittleEndian, globs); err != nil {
		t.Fatal(err)
	}
	if err := binary.Read(f, binary.LittleEndian, masksU8); err != nil {
		t.Fatal(err)
	}
	if err := binary.Read(f, binary.LittleEndian, ptLogits); err != nil {
		t.Fatal(err)
	}

	masksF := make([]float32, len(masksU8))
	for i, m := range masksU8 {
		if m != 0 {
			masksF[i] = 1.0
		}
	}

	// Test both single-sample (batch=1, production path) and full batch.
	gotBatch := make([]float32, len(ptLogits))
	if err := eng.EvalRawBatch(b, tiles, seqs, globs, masksF, gotBatch); err != nil {
		t.Fatalf("EvalRawBatch failed: %v", err)
	}

	maxDiffBatch := 0.0
	maxDiffSingle := 0.0
	singleOut := make([]float32, rlfeat.NumActions)

	for i := range b {
		if err := eng.EvalRawBatch(
			1,
			tiles[i*tileFeatSize:(i+1)*tileFeatSize],
			seqs[i*rlfeat.SeqFeatSize:(i+1)*rlfeat.SeqFeatSize],
			globs[i*globDim:(i+1)*globDim],
			masksF[i*rlfeat.NumActions:(i+1)*rlfeat.NumActions],
			singleOut,
		); err != nil {
			t.Fatalf("single EvalRawBatch[%d] failed: %v", i, err)
		}

		ptSlice := ptLogits[i*rlfeat.NumActions : (i+1)*rlfeat.NumActions]
		gbSlice := gotBatch[i*rlfeat.NumActions : (i+1)*rlfeat.NumActions]
		mSlice := masksU8[i*rlfeat.NumActions : (i+1)*rlfeat.NumActions]

		wantID := rlfeat.SelectMaskedArgmax(ptSlice, mSlice)
		gotBatchID := rlfeat.SelectMaskedArgmax(gbSlice, mSlice)
		gotSingleID := rlfeat.SelectMaskedArgmax(singleOut, mSlice)
		if gotBatchID != wantID || gotSingleID != wantID {
			t.Fatalf("sample %d argmax mismatch: pt=%d go_batch=%d go_single=%d", i, wantID, gotBatchID, gotSingleID)
		}

		for a := range rlfeat.NumActions {
			if mSlice[a] == 0 {
				continue
			}
			db := math.Abs(float64(ptSlice[a] - gbSlice[a]))
			ds := math.Abs(float64(ptSlice[a] - singleOut[a]))
			if db > maxDiffBatch {
				maxDiffBatch = db
			}
			if ds > maxDiffSingle {
				maxDiffSingle = ds
			}
		}
	}
	if maxDiffBatch > 1e-4 || maxDiffSingle > 1e-4 {
		t.Fatalf("numerical parity exceeded 1e-4: batch=%.2e single=%.2e", maxDiffBatch, maxDiffSingle)
	}
	t.Logf("Go zero-CGO ORT vs PyTorch parity PASSED (%d/%d argmax match, max_diff_batch=%.2e, max_diff_single=%.2e)",
		b, b, maxDiffBatch, maxDiffSingle)
}

func TestEngineConcurrentDecideAndSimulatorPlay(t *testing.T) {
	onnxPath, _ := testModelPaths(t)
	if _, err := os.Stat(onnxPath); err != nil {
		t.Skipf("test onnx not present (%v)", err)
	}
	eng, err := NewEngine(onnxPath, Options{IntraOpThreads: 1})
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	// Simulate 10 concurrent tables (matching live aihangma.com 10-table room concurrency) under -race.
	var wg sync.WaitGroup
	wg.Add(10)
	for table := range 10 {
		go func(id int) {
			defer wg.Done()
			sim := mathai.NewSimulator(mathai.DefaultRuleConfig())
			p := NewRLPlayer("rl_smoke", eng)
			ms := sim.PlayMatch([4]mathai.Player{p, p, p, p}, uint64(88000+id))
			if len(ms.Rounds) != 8 {
				t.Errorf("table %d expected 8 rounds, got %d", id, len(ms.Rounds))
			}
		}(table)
	}
	wg.Wait()
}

func BenchmarkRLDecisionLatency(b *testing.B) {
	onnxPath, _ := testModelPaths(b)
	if _, err := os.Stat(onnxPath); err != nil {
		b.Skipf("test onnx not present (%v)", err)
	}
	eng, err := NewEngine(onnxPath, Options{IntraOpThreads: 1})
	if err != nil {
		b.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	// Capture real decision frames using the exact same four frozen V7 seeds as V8 latency gate.
	sim := mathai.NewSimulator(mathai.DefaultRuleConfig())
	v7 := mathai.NewV7MathSolver()
	var views []mathai.GameView
	cap := &frameCap{inner: v7, out: &views}
	for i := range 4 {
		sim.PlayMatch([4]mathai.Player{cap, cap, cap, cap}, uint64(500001+17*i))
	}

	// Warmup
	for i := range min(20, len(views)) {
		_, _ = eng.Decide(&views[i])
	}

	b.ResetTimer()
	var drawDurs, respDurs []time.Duration
	for range b.N {
		drawDurs = drawDurs[:0]
		respDurs = respDurs[:0]
		for i := range views {
			t0 := time.Now()
			if _, err := eng.Decide(&views[i]); err != nil {
				b.Fatal(err)
			}
			d := time.Since(t0)
			if views[i].Phase == "draw" {
				drawDurs = append(drawDurs, d)
			} else {
				respDurs = append(respDurs, d)
			}
		}
	}
	pct := func(xs []time.Duration, q float64) float64 {
		if len(xs) == 0 {
			return 0
		}
		sort.Slice(xs, func(i, j int) bool { return xs[i] < xs[j] })
		idx := int(math.Ceil(q*float64(len(xs)))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= len(xs) {
			idx = len(xs) - 1
		}
		return float64(xs[idx].Microseconds()) / 1000.0
	}
	b.ReportMetric(pct(drawDurs, 0.50), "draw_p50_ms")
	b.ReportMetric(pct(drawDurs, 0.95), "draw_p95_ms")
	b.ReportMetric(pct(drawDurs, 0.99), "draw_p99_ms")
	b.ReportMetric(pct(respDurs, 0.50), "resp_p50_ms")
	b.ReportMetric(pct(respDurs, 0.95), "resp_p95_ms")
	b.ReportMetric(pct(respDurs, 0.99), "resp_p99_ms")
}

type frameCap struct {
	inner *mathai.MathSolver
	out   *[]mathai.GameView
}

func (c *frameCap) Name() string { return "v7_cap" }
func (c *frameCap) Decide(v *mathai.GameView) mathai.Action {
	cp := *v
	for s := range 4 {
		cp.Melds[s] = append([]mathai.Meld(nil), v.Melds[s]...)
		cp.Discards[s] = append([]mathai.Tile(nil), v.Discards[s]...)
	}
	*c.out = append(*c.out, cp)
	return c.inner.Decide(v)
}
