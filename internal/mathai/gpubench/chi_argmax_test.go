package gpubench_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func testChiArgmaxParity(t *testing.T, eng *gpubench.Engine) {
	raw, err := os.ReadFile("../testdata/v7_chi_argmax.json")
	if err != nil {
		t.Fatal(err)
	}
	var frames map[string]mathai.WireSnapshot
	if err := json.Unmarshal(raw, &frames); err != nil {
		t.Fatal(err)
	}
	v6 := mathai.V6SolverParams()
	exact := v6
	exact.EnableExactChiArgmax = true
	clean := benchpreset.V7CleanK2Chi()
	discount := clean
	discount.ChiCallMargin = -0.2
	const one = mathai.TileWan1
	first, second := [2]mathai.Tile{one, one + 2}, [2]mathai.Tile{one + 2, one + 3}
	pass := [2]mathai.Tile{mathai.NoTile, mathai.NoTile}
	for _, tc := range []struct {
		name, frame string
		p           mathai.SolverParams
		tiles       [2]mathai.Tile
	}{
		{"frozen", "gain", v6, first},
		{"only_argmax", "gain", exact, second},
		{"clean_k2", "gain", benchpreset.V7CleanK2(), first},
		{"clean_k2_chi", "gain", clean, second},
		{"first_equal_option", "tie", clean, first},
		{"first_equal_option_negative_margin", "tie", discount, first},
		{"below_pass", "discount", clean, pass},
		{"negative_entry", "discount", discount, [2]mathai.Tile{one + 1, one + 3}},
		{"same_draw_EVs_different_relevant_tiles", "partition_tie", clean, first},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v, ok, err := frames[tc.frame].DecisionView(mathai.DefaultRuleConfig())
			if err != nil || !ok {
				t.Fatalf("bad witness: eligible=%t err=%v", ok, err)
			}
			want := mathai.Action{Kind: mathai.ActPass}
			if tc.tiles != pass {
				want = mathai.Action{Kind: mathai.ActChi, Tile: v.LastDiscard, ChiTiles: tc.tiles}
			}
			cpu := mathai.NewMathSolverWithParams(tc.p).Decide(&v)
			gpu, err := eng.EvalViews([]gpubench.GpuView{gpubench.ViewToGPU(&v)}, gpubench.ParamsToGPU(tc.p))
			if err != nil || len(gpu) != 1 || cpu != want || !actionsEqual(want, gpu[0]) {
				t.Fatalf("want=%+v CPU=%+v GPU=%+v err=%v", want, cpu, gpu, err)
			}
		})
	}
}
