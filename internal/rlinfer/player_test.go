package rlinfer

import (
	"encoding/binary"
	"fmt"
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
	v7 := mathai.NewMathSolver()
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

// BenchmarkRLDecisionLatencyMatrix measures end-to-end Decide latency (including
// EncodeActor) at concurrency 1 and 10 across ordinary draw, Sh1, J2+, CanHu,
// and response frames to validate the live 10-table P99 <= 4.5 ms gate.
func BenchmarkRLDecisionLatencyMatrix(b *testing.B) {
	onnxPath, _ := testModelPaths(b)
	if _, err := os.Stat(onnxPath); err != nil {
		b.Skipf("test onnx not present (%v)", err)
	}
	eng, err := NewEngine(onnxPath, Options{IntraOpThreads: 1, InterOpThreads: 1})
	if err != nil {
		b.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	sim := mathai.NewSimulator(mathai.DefaultRuleConfig())
	v8 := mathai.NewMathSolver()
	var views []mathai.GameView
	cap := &frameCap{inner: v8, out: &views}
	for i := range 20 {
		sim.PlayMatch([4]mathai.Player{cap, cap, cap, cap}, uint64(500001+17*i))
	}
	for i := range min(40, len(views)) {
		_, _ = eng.Decide(&views[i])
	}

	cats := make([]string, len(views))
	var mask [rlfeat.NumActions]uint8
	for i := range views {
		v := &views[i]
		if v.Phase != "draw" {
			cats[i] = "resp"
			continue
		}
		rlfeat.EncodeLegalMask(v, mask[:])
		if mask[rlfeat.ActIDHu] == 1 {
			cats[i] = "canhu"
		} else if v.Hand[mathai.TileBai] >= 2 {
			cats[i] = "j2"
		} else {
			bestSh := 99
			openMelds := len(v.Melds[v.Seat])
			ctx := mathai.NewHandSuitCtx(&v.Hand)
			for t := range rlfeat.NumTiles {
				if v.Hand[t] > 0 {
					if ev := ctx.EvalAfterDiscard(&v.Hand, mathai.Tile(t), openMelds); ev.MinShanten < bestSh {
						bestSh = ev.MinShanten
					}
				}
			}
			if bestSh == 1 {
				cats[i] = "sh1"
			} else {
				cats[i] = "ord"
			}
		}
	}

	pct := func(xs []time.Duration, q float64) float64 {
		if len(xs) == 0 {
			return 0
		}
		cp := append([]time.Duration(nil), xs...)
		sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
		idx := int(math.Ceil(q*float64(len(cp)))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= len(cp) {
			idx = len(cp) - 1
		}
		return float64(cp[idx].Microseconds()) / 1000.0
	}

	for _, conc := range []int{1, 10} {
		b.Run(fmt.Sprintf("conc=%d", conc), func(b *testing.B) {
			n := min(len(views), 1600)
			byCat := map[string][]time.Duration{}
			var allDraw, allResp []time.Duration
			b.ResetTimer()
			for range b.N {
				perW := make([][]time.Duration, conc)
				var wg sync.WaitGroup
				wg.Add(conc)
				for w := range conc {
					go func(wid int) {
						defer wg.Done()
						local := make([]time.Duration, 0, n/conc+2)
						for i := wid; i < n; i += conc {
							t0 := time.Now()
							if _, err := eng.Decide(&views[i]); err != nil {
								b.Errorf("Decide failed: %v", err)
								return
							}
							local = append(local, time.Since(t0))
						}
						perW[wid] = local
					}(w)
				}
				wg.Wait()
				for w := range conc {
					k := 0
					for i := w; i < n; i += conc {
						d := perW[w][k]
						k++
						c := cats[i]
						byCat[c] = append(byCat[c], d)
						if c == "resp" {
							allResp = append(allResp, d)
						} else {
							allDraw = append(allDraw, d)
						}
					}
				}
			}
			b.StopTimer()
			b.ReportMetric(pct(allDraw, 0.50), "draw_p50_ms")
			b.ReportMetric(pct(allDraw, 0.99), "draw_p99_ms")
			b.ReportMetric(pct(allResp, 0.50), "resp_p50_ms")
			b.ReportMetric(pct(allResp, 0.99), "resp_p99_ms")
			b.Logf("conc=%d frames=%d | draw(n=%d) p50=%.2f p95=%.2f p99=%.2f | resp(n=%d) p50=%.2f p95=%.2f p99=%.2f | ord p99=%.2f | sh1(n=%d) p99=%.2f | j2(n=%d) p99=%.2f | canhu(n=%d) p99=%.2f",
				conc, n,
				len(allDraw), pct(allDraw, 0.5), pct(allDraw, 0.95), pct(allDraw, 0.99),
				len(allResp), pct(allResp, 0.5), pct(allResp, 0.95), pct(allResp, 0.99),
				pct(byCat["ord"], 0.99),
				len(byCat["sh1"]), pct(byCat["sh1"], 0.99),
				len(byCat["j2"]), pct(byCat["j2"], 0.99),
				len(byCat["canhu"]), pct(byCat["canhu"], 0.99),
			)
		})
	}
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
