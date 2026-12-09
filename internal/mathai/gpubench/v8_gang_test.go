package gpubench_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func TestGPUV8GangReplayParity(t *testing.T) {
	raw, err := os.ReadFile("../testdata/v8_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]mathai.GameView
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	engine := openTestEngine(t)
	for _, mode := range []string{"v7", "B", "C1", "C2", "C1+C2", "B+C1+C2"} {
		p := mathai.V7SolverParams()
		p.EnableResponsePostMeldGang = mode == "B" || mode == "B+C1+C2"
		p.EnableFreeMingGang = mode == "C1" || mode == "C1+C2" || mode == "B+C1+C2"
		p.EnableExactGangEval = mode == "C2" || mode == "C1+C2" || mode == "B+C1+C2"
		s := mathai.NewMathSolverWithParams(p)
		var views []gpubench.GpuView
		var expected []mathai.Action
		var labels []string
		add := func(v mathai.GameView, label string) {
			views = append(views, gpubench.ViewToGPU(&v))
			expected = append(expected, s.Decide(&v))
			labels = append(labels, label)
		}
		for _, id := range []string{"r8_1303", "r40_598", "r1_25", "r1_269"} {
			v, ok := cases[id]
			if !ok {
				t.Fatalf("missing %s", id)
			}
			add(v, id)
			v.Config.YouCaiBiKao = true
			add(v, id+" YCBK")
			v.CatchPlay, v.GodDiscarderSeat, v.ChainCount, v.ChainPiao = true, v.Seat, 1, 1
			add(v, id+" own circle")
			v.GodDiscarderSeat = (v.Seat + 2) % 4
			add(v, id+" frozen")
			v = cases[id]
			v.WallRemaining = mathai.DeadWallTiles
			add(v, id+" zero wall")
			if id == "r8_1303" || id == "r40_598" {
				v = cases[id]
				from := v.LastDiscardSeat
				other := (from + 1) % 4
				if other == v.Seat {
					other = (other + 1) % 4
				}
				v.LastDiscardSeat = -1
				add(v, id+" unique unstated claim")
				v.Discards[other] = append(append([]mathai.Tile(nil), v.Discards[other]...), v.LastDiscard)
				if id == "r8_1303" {
					add(v, id+" protocol-proved chi when two river ends match")
					if p.EnableResponsePostMeldGang && expected[len(expected)-1].Kind != mathai.ActChi {
						t.Fatal("R8 must chi the upstream tile")
					}
					v.LastDiscardSeat = other
					add(v, id+" explicitly contradicted chi with both ends matching")
				} else {
					add(v, id+" ambiguous peng source")
				}
				v.LastDiscardSeat = from
				add(v, id+" explicit breaks tie")
				v = cases[id]
				v.LastDiscardSeat = other
				add(v, id+" contradictory claim")
				v.LastDiscardSeat = -1
				v.Discards[from] = v.Discards[from][:len(v.Discards[from])-1]
				add(v, id+" missing claim")
				if id == "r8_1303" {
					v.Discards[other] = append(append([]mathai.Tile(nil), v.Discards[other]...), v.LastDiscard)
					add(v, id+" wrong chi direction")
				}
			}
		}
		// Two sibling chi choices share scratch: the first breaks the hidden
		// quad, the second preserves it for a guaranteed four-fan replacement.
		v := mathai.GameView{Seat: 0, Dealer: 1, Phase: "response_chi", LastDiscard: 13, LastDiscardSeat: 3,
			DrawnTile: mathai.NoTile, WallRemaining: 54, GodDiscarderSeat: -1, Config: mathai.DefaultRuleConfig()}
		v.Hand[11], v.Hand[12], v.Hand[14], v.Hand[18], v.Hand[19], v.Hand[20], v.Hand[mathai.TileBai] = 4, 1, 1, 1, 1, 1, 1
		v.Discards[3] = []mathai.Tile{13}
		v.Melds[0] = []mathai.Meld{{Kind: mathai.MeldPeng, Tiles: [4]mathai.Tile{27, 27, 27, mathai.NoTile}, Len: 3, FromSeat: 2}}
		add(v, "alternate chi preserves an-gang")
		acts, err := engine.EvalViews(views, gpubench.ParamsToGPU(p))
		if err != nil {
			t.Fatal(err)
		}
		for i, act := range acts {
			if !actionsEqual(expected[i], act) {
				t.Errorf("%s %s: CPU %+v != CUDA %+v", mode, labels[i], expected[i], act)
			}
		}
		t.Logf("%s: %d replay/boundary decisions", mode, len(views))
	}
}
