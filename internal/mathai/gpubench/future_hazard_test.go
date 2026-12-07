package gpubench_test

import (
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

// At these real decisions a rapidly advancing future hazard changes the best
// action, although neither today's hazards nor the pending tile have changed.
func TestGPUFutureHazard(t *testing.T) {
	eng := openTestEngine(t)
	cfg := mathai.DefaultRuleConfig()
	cfg.Rounds = 1
	views := []mathai.GameView{
		{Seat: 0, Phase: "draw", DrawnTile: 14, LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: 83},
		{Seat: 2, Phase: "response_peng", DrawnTile: mathai.NoTile, LastDiscard: 16, LastDiscardSeat: 1, WallRemaining: 75,
			Melds:    [4][]mathai.Meld{1: {{Kind: mathai.MeldPeng, Tiles: [4]mathai.Tile{28, 28, 28, mathai.NoTile}, Len: 3, FromSeat: 0}}},
			Discards: [4][]mathai.Tile{{29, 31}, {29, 32, 16}, {29, 27}, {27, 32}}},
		{Seat: 3, Phase: "response_chi", DrawnTile: mathai.NoTile, LastDiscard: 26, LastDiscardSeat: 2, WallRemaining: 70,
			Melds:    [4][]mathai.Meld{2: {{Kind: mathai.MeldChi, Tiles: [4]mathai.Tile{7, 6, 8, mathai.NoTile}, Len: 3, FromSeat: 1}}},
			Discards: [4][]mathai.Tile{{30, 31, 32, 8}, {31, 0, 3}, {27, 28, 17, 26}, {30, 31, 32}}},
	}
	hands := []string{
		"2w 5w 7w 4b 4b 6b 7b 8b 9b 1t 2t 5t 白 白",
		"3w 5w 7w 1b 3b 4b 7b 8b 8b 5t 7t 8t 9t",
		"2w 6w 8w 4b 4b 5b 6b 7b 9b 1t 7t 7t 8t",
	}
	gpuViews := make([]gpubench.GpuView, len(views))
	for i := range views {
		v := &views[i]
		var err error
		if v.Hand, err = mathai.ParseCounts(strings.Fields(hands[i])); err != nil {
			t.Fatal(err)
		}
		v.Config, v.RoundNo, v.TotalRounds, v.GodDiscarderSeat = cfg, 1, 1, -1
		gpuViews[i] = gpubench.ViewToGPU(v)
	}
	for _, tc := range []struct {
		name      string
		enabled   bool
		slope     float64
		draw      mathai.Tile
		peng, chi mathai.ActionKind
	}{
		{"off", false, 2.5, 22, mathai.ActPeng, mathai.ActChi},
		{"slow", true, 0.05, 22, mathai.ActPeng, mathai.ActChi},
		{"fast", true, 2.5, 1, mathai.ActPass, mathai.ActPass},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := mathai.V6SolverParams()
			p.EnableExactCompetingRisk, p.EnableNonHomogeneousHazard, p.NonHomogSlope = true, tc.enabled, tc.slope
			cpu := mathai.NewMathSolverWithParams(p)
			gpu, err := eng.EvalViews(gpuViews, gpubench.ParamsToGPU(p))
			if err != nil {
				t.Fatal(err)
			}
			expected := []mathai.ActionKind{mathai.ActDiscard, tc.peng, tc.chi}
			for i := range views {
				a := cpu.Decide(&views[i])
				if a.Kind != expected[i] || i == 0 && a.Tile != tc.draw || !actionsEqual(a, gpu[i]) {
					t.Errorf("%s: CPU=%+v GPU=%+v want kind=%v (draw tile=%v)", views[i].Phase, a, gpu[i], expected[i], tc.draw)
				}
			}
		})
	}
}
