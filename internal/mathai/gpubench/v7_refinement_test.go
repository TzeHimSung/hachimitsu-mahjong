package gpubench_test

import (
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func TestV7P1RefinedDiscard(t *testing.T) {
	v := mathai.GameView{
		Seat: 1, Dealer: 0, RoundNo: 8, TotalRounds: 8, Scores: [4]int{-9, 30, -7, -14},
		Phase: "draw", DrawnTile: 23, LastDiscard: mathai.NoTile, LastDiscardSeat: -1,
		WallRemaining: 63, GodDiscarderSeat: -1, Config: mathai.DefaultRuleConfig(),
		Melds: [4][]mathai.Meld{
			1: {{Kind: mathai.MeldPeng, Tiles: [4]mathai.Tile{18, 18, 18, mathai.NoTile}, Len: 3, FromSeat: 0}},
			2: {{Kind: mathai.MeldChi, Tiles: [4]mathai.Tile{2, 1, 3, mathai.NoTile}, Len: 3, FromSeat: 1}},
			3: {{Kind: mathai.MeldPeng, Tiles: [4]mathai.Tile{26, 26, 26, mathai.NoTile}, Len: 3, FromSeat: 0}},
		},
		Discards: [4][]mathai.Tile{{29, 30, 17, 8, 9}, {32, 8, 17, 27}, {29, 30, 28, 31, 15}, {29, 30, 28, 32, 27, 18}},
	}
	var err error
	v.Hand, err = mathai.ParseCounts(strings.Fields("5w 6w 6w 4b 6b 2t 3t 3t 6t 6t 8t"))
	if err != nil {
		t.Fatal(err)
	}
	p := mathai.V6SolverParams()
	p.EnablePostMeldGang, p.EnableExactFiniteWall, p.EnableExactCompetingRisk = true, true, true
	p.EnableExactPiaoStock, p.EnableExactBreakCircleFeed, p.UseExactDealerPotential = true, true, true
	p.ExactDealerPotentialVal = .78
	s := mathai.NewMathSolverWithParams(p)
	cpu := s.Decide(&v)
	eng := openTestEngine(t)
	gpu, err := eng.EvalViews([]gpubench.GpuView{gpubench.ViewToGPU(&v)}, gpubench.ParamsToGPU(p))
	if err != nil {
		t.Fatal(err)
	}
	if cpu.Kind != mathai.ActDiscard || cpu.Tile != 19 || !actionsEqual(cpu, gpu[0]) {
		gap, _ := s.DiscardValueGap(&v, cpu.Tile, mathai.Tile(gpu[0].Tile))
		t.Fatalf("CPU=%v GPU=%+v final EV gap %.12f", cpu, gpu[0], gap)
	}
}
