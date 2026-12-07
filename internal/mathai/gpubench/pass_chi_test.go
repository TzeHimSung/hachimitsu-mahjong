package gpubench_test

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func TestGPUClosedStatsDoNotReportZeroLocal(t *testing.T) {
	e := openTestEngine(t)
	e.Close()
	if got := e.KernelStats(); strings.Contains(got, "local=0B") {
		t.Fatalf("invalid driver query reported a measured zero: %s", got)
	}
}

func testPassChiParity(t *testing.T, eng *gpubench.Engine) {
	raw, err := os.ReadFile("../testdata/v7_passchi.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name, Hand, Target, Circle, Peng, Chi string
		From, Wall                            int
		Discards                              [4][]string
		Margins                               *[2]float64
	}
	if err = json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	p := mathai.V6SolverParams()
	p.EnableExactFiniteWall, p.EnableExactCompetingRisk, p.EnableExactBreakCircleFeed = true, true, true
	p.EnableExactPiaoStock, p.EnablePostMeldGang, p.UseExactDealerPotential = true, true, true
	p.ExactDealerPotentialVal = .78
	p.EnablePassPengChiOption = true
	tile := func(s string) mathai.Tile {
		tt, err := mathai.ParseTile(s)
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	n := 0
	for _, c := range cases {
		q := p
		if c.Margins != nil {
			q.PengCallMargin, q.ChiCallMargin = c.Margins[0], c.Margins[1]
		}
		solver := mathai.NewMathSolverWithParams(q)
		var views []gpubench.GpuView
		var expected []mathai.Action
		var names []string
		h, err := mathai.ParseCounts(strings.Fields(c.Hand))
		if err != nil {
			t.Fatal(err)
		}
		v := mathai.GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, WallRemaining: c.Wall, Hand: h, Config: mathai.DefaultRuleConfig(), LastDiscard: tile(c.Target), LastDiscardSeat: c.From, DrawnTile: mathai.NoTile, GodDiscarderSeat: -1}
		if len(c.Discards[c.From]) == 0 {
			c.Discards[c.From] = []string{c.Target}
		}
		for i, row := range c.Discards {
			for _, q := range row {
				v.Discards[i] = append(v.Discards[i], tile(q))
			}
		}
		if c.Circle != "" {
			v.CatchPlay = true
			v.GodDiscarderSeat = 0
			v.ChainCount = 1
			v.ChainPiao = 1
			if c.Circle == "other" {
				v.GodDiscarderSeat = 1
				v.ChainCount, v.ChainPiao = 0, 0
			}
		}
		for _, w := range []struct{ phase, want string }{{"response_peng", c.Peng}, {"response_chi", c.Chi}} {
			if w.want == "" {
				continue
			}
			v.Phase = w.phase
			a := solver.Decide(&v)
			match := a.Kind.String() == w.want
			if w.want == "ming_gang" {
				match = a.Kind == mathai.ActMingGang && a.Tile == v.LastDiscard
			}
			if ts := strings.Fields(w.want); len(ts) == 2 {
				match = a.Kind == mathai.ActChi && a.ChiTiles == [2]mathai.Tile{tile(ts[0]), tile(ts[1])}
			}
			if !match {
				t.Fatalf("%s %s: CPU %+v, want %s", c.Name, w.phase, a, w.want)
			}
			views = append(views, gpubench.ViewToGPU(&v))
			expected = append(expected, a)
			names = append(names, c.Name+" "+w.phase)
		}
		acts, err := eng.EvalViews(views, gpubench.ParamsToGPU(q))
		if err != nil {
			t.Fatal(err)
		}
		for i, act := range acts {
			if !actionsEqual(expected[i], act) {
				t.Errorf("%s: CPU %+v != CUDA %+v", names[i], expected[i], act)
			}
		}
		n += len(views)
	}
	t.Logf("checked %d deterministic response windows", n)
}
