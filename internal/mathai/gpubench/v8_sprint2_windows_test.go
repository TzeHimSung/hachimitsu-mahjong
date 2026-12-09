package gpubench_test

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

type waveFrame struct {
	id string
	v  mathai.GameView
}

// Move physical unseen tiles into older rivers without changing a pending
// claim's source/tail (or the active circle by introducing a white discard).
func waveAtLiveWall(t *testing.T, v mathai.GameView, live int) mathai.GameView {
	t.Helper()
	rem := mathai.BuildBelief(&v).Rem
	var older [4][]mathai.Tile
	for n := 0; v.LiveWall() > live && n < 4*int(mathai.TileBai); n++ {
		tile := (17 * n) % int(mathai.TileBai)
		if rem[tile] == 0 {
			continue
		}
		seat := v.WallRemaining % 4
		older[seat] = append(older[seat], mathai.Tile(tile))
		rem[tile]--
		v.WallRemaining--
	}
	if v.LiveWall() != live {
		t.Fatal("could not construct finite-wall case")
	}
	for seat := range 4 {
		v.Discards[seat] = append(older[seat], v.Discards[seat]...)
		if len(v.Discards[seat]) > 32 {
			t.Fatal("fixture exceeds serialized river")
		}
	}
	return v
}

// Anonymous public views, not hidden opponent hands or replay actions. Each
// policy sees both rule modes on exactly these frames, never its own rollout.
func waveFrames(t *testing.T) []waveFrame {
	t.Helper()
	data := make(map[string]mathai.GameView)
	for _, name := range []string{"v8_cases", "v8_sprint2_cases"} {
		raw, err := os.ReadFile("../testdata/" + name + ".json")
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &data); err != nil {
			t.Fatal(err)
		}
	}
	lookup := func(id string) mathai.GameView {
		t.Helper()
		v, ok := data[id]
		if !ok {
			t.Fatal(id)
		}
		return v
	}
	var frames []waveFrame
	add := func(id string, v mathai.GameView) {
		for _, ycbk := range []bool{false, true} {
			v.Config.YouCaiBiKao = ycbk
			frames = append(frames, waveFrame{id, v})
		}
	}
	for _, id := range []string{
		"r6_b9_1099", "r1_b8_955", "r2_b6_282", "r4_b4_832", "r6_b3_997", "r6_b0_908",
		"r8_1303", "r40_598", "r7_610", "r1_25", "r1_269", "r16_1217", "r32_527", "r1_278", "s1_1248", "e3_563",
	} {
		add(id, lookup(id))
	}
	second := lookup("r6_b3_997")
	meld := mathai.Meld{Kind: mathai.MeldChi, Len: 3, FromSeat: int8(second.LastDiscardSeat), Tiles: [4]mathai.Tile{5, 6, 7, mathai.NoTile}}
	for _, d := range meld.Tiles[:3] {
		second.Hand[d]--
	}
	second.Melds[second.Seat] = append(slices.Clone(second.Melds[second.Seat]), meld)
	second.Hand[0]--
	second.Hand[14]++
	second.Hand[12]--
	second.Hand[mathai.TileEast]++
	add("two_second_chi_options", second) // separate Top-2 budget for the two options
	r8 := lookup("r8_1303")
	post := r8
	post.Hand[11]-- // chi with 3b + 4b, followed by a discard-turn decision
	post.Hand[12]--
	from := r8.LastDiscardSeat
	post.Melds[r8.Seat] = append(slices.Clone(r8.Melds[r8.Seat]), mathai.Meld{
		Kind: mathai.MeldChi, Tiles: [4]mathai.Tile{11, r8.LastDiscard, 12, mathai.NoTile}, Len: 3, FromSeat: int8(from),
	})
	river := r8.Discards[from]
	if len(river) == 0 || river[len(river)-1] != r8.LastDiscard {
		t.Fatal("R8 claim needs its public river tile")
	}
	post.Discards[from] = river[:len(river)-1]
	post.Phase, post.LastDiscard, post.LastDiscardSeat = "draw", mathai.NoTile, -1
	add("r8_post_chi", post)
	for _, owner := range []int{-1, r8.Seat, (r8.Seat + 1) % 4} {
		v := r8
		v.CatchPlay, v.GodDiscarderSeat, v.ChainCount, v.ChainPiao = true, owner, 2, 1
		add(fmt.Sprintf("r8_circle_%d", owner), v)
	}
	unproved := r8
	unproved.LastDiscardSeat = (r8.Seat + 2) % 4
	add("r8_wrong_source", unproved)
	r40 := lookup("r40_598")
	ambiguous := r40
	other := 2 // its earlier 8b becomes a second possible river tail
	r := slices.Clone(r40.Discards[other])
	i := slices.Index(r, r40.LastDiscard)
	if i < 0 || i == len(r)-1 {
		t.Fatal("missing other public 8b for unknown-source case")
	}
	r[i], r[len(r)-1] = r[len(r)-1], r[i]
	ambiguous.Discards[other] = r
	ambiguous.LastDiscardSeat = -1
	add("r40_ambiguous", ambiguous)
	// One feasible 4b -> 1w swap makes the post-gang hand one away: B
	// still calls, but W3 (also when stacked on B) must no longer price it.
	r40.Hand[12]--
	r40.Hand[0]++
	add("r40_nonready", r40)
	for _, id := range []string{"r6_b9_1099", "r1_b8_955", "r6_b3_997", "r8_1303"} {
		for _, live := range []int{0, 1, 7, 8, 9} {
			v := waveAtLiveWall(t, lookup(id), live)
			add(fmt.Sprintf("%s_live_%d", id, live), v)
		}
	}
	w1 := lookup("r6_b9_1099")
	closed := w1.Hand
	closed[29]-- // West leaves standard=4 but seven pairs=3.
	e := mathai.EvaluateHand13(&closed, len(w1.Melds[w1.Seat]))
	if e.StdShanten != 4 || e.QiduiShanten != 3 {
		t.Fatalf("lost W1 crossing: %+v", e)
	}
	return frames
}

func waveGolden(t *testing.T, name string, f *waveFrame, got mathai.Action) {
	t.Helper()
	if f.v.Config.YouCaiBiKao {
		return // the second rule mode is still checked independently against Go
	}
	var off, on mathai.Action
	feature := ""
	switch f.id {
	case "r6_b9_1099":
		feature, off, on = "v8_w1", mathai.Action{Kind: mathai.ActDiscard, Tile: 20}, mathai.Action{Kind: mathai.ActDiscard, Tile: 29}
	case "r1_b8_955", "r4_b4_832":
		feature, off, on = "v8_w2", mathai.Action{Kind: mathai.ActPass}, mathai.Action{Kind: mathai.ActPeng, Tile: 31}
	case "r2_b6_282":
		feature, off, on = "v8_w2", mathai.Action{Kind: mathai.ActChi, Tile: 19, ChiTiles: [2]mathai.Tile{18, 20}}, mathai.Action{Kind: mathai.ActPass}
	case "r6_b3_997":
		feature, off, on = "v8_w2", mathai.Action{Kind: mathai.ActPass}, mathai.Action{Kind: mathai.ActChi, Tile: 16, ChiTiles: [2]mathai.Tile{15, 17}}
	case "r8_1303":
		feature, off, on = "v8_w3", mathai.Action{Kind: mathai.ActPass}, mathai.Action{Kind: mathai.ActChi, Tile: f.v.LastDiscard, ChiTiles: [2]mathai.Tile{11, 12}}
	case "r8_post_chi":
		feature, on = "v8_w3", mathai.Action{Kind: mathai.ActBuGang, Tile: 10}
		off = on
	case "r16_1217":
		feature, off, on = "v8_cand", mathai.Action{Kind: mathai.ActChi, Tile: 8, ChiTiles: [2]mathai.Tile{6, 7}}, mathai.Action{Kind: mathai.ActPass}
		if name == "v8" {
			name = feature // the release locks the E-on behavior
		} else if name == "v8_cand_noe" {
			name = "v7" // both take 7w+8w on the upstream 9w
		}
	case "r40_598":
		feature, off, on = "v8_w3", mathai.Action{Kind: mathai.ActPass}, mathai.Action{Kind: mathai.ActPeng, Tile: f.v.LastDiscard}
	case "r40_nonready":
		feature, off, on = "v8_b", mathai.Action{Kind: mathai.ActPass}, mathai.Action{Kind: mathai.ActPeng, Tile: f.v.LastDiscard}
		if name == "v8_w3" || name == "B/mask-4" {
			name = "v7"
		}
	case "r6_b0_908":
		feature, off, on = "v8_v2sh1", mathai.Action{Kind: mathai.ActDiscard, Tile: 13}, mathai.Action{Kind: mathai.ActDiscard, Tile: 7}
		if name == "v8_samesh1" {
			name = feature
		}
	default:
		return
	}
	want := on
	if name == "v7" {
		want = off
	} else if name != feature {
		return
	}
	if got != want {
		t.Fatalf("%s archived witness %s: %+v want %+v", name, f.id, got, want)
	}
}

// All response differences (also chi sibling differences) fail. For discards
// the CPU oracle must certify both tiles in the *same final tier*, after V2.
func TestV8Sprint2GPUDecisionParity(t *testing.T) {
	engines := [...]*gpubench.Engine{openTestEngine(t), gpubench.OpenV8ScalarTestEngine(t)}
	frames := waveFrames(t)
	gv := make([]gpubench.GpuView, len(frames))
	for i := range frames {
		gv[i] = gpubench.ViewToGPU(&frames[i].v)
	}
	var totals [2]v8Matches
	blocked := make([]mathai.Action, len(frames))
	run := func(name string, p mathai.SolverParams, checkBlocked bool) {
		t.Run(name, func(t *testing.T) {
			var out [2][]gpubench.GpuAction
			for j, eng := range engines {
				a, err := eng.EvalViews(gv, gpubench.ParamsToGPU(p))
				if err != nil || len(a) != len(frames) {
					t.Fatalf("engine %d frames=%d err=%v", j, len(a), err)
				}
				out[j] = a
			}
			s := mathai.NewMathSolverWithParams(p)
			for i := range frames {
				f := &frames[i]
				c := s.Decide(&f.v)
				waveGolden(t, name, f, c)
				if checkBlocked {
					if !p.EnableS1AtSh3 && !p.EnableV1MeldAndPassAtSh3 && !p.EnableBaotouPostMeldGang {
						blocked[i] = c
					} else if c != blocked[i] {
						t.Fatalf("%s: disabled parent gate changed %+v -> %+v", f.id, blocked[i], c)
					}
				}
				for j, device := range []string{"warp", "scalar"} {
					a, m := out[j][i], &totals[j]
					m.total++
					if f.v.Phase != "draw" {
						m.windows++
					}
					if actionsEqual(c, a) {
						m.raw++
						continue
					}
					var gap float64
					var ok bool
					if c.Kind == mathai.ActDiscard && a.Kind == int32(mathai.ActDiscard) {
						gap, ok = s.DiscardValueGap(&f.v, c.Tile, mathai.Tile(a.Tile))
					}
					if !ok || !(math.Abs(gap) <= 1e-9) {
						t.Fatalf("%s %s YCBK=%t CPU=%+v GPU=%+v final-tier=%t gap=%.12g", device, f.id, f.v.Config.YouCaiBiKao, c, a, ok, gap)
					}
					m.ties++
					m.maxGap = math.Max(m.maxGap, math.Abs(gap))
				}
			}
		})
	}
	base := mathai.V7SolverParams()
	for i, p := range []mathai.SolverParams{mathai.V2SolverParams(), mathai.V3SolverParams(), mathai.V4SolverParams(), mathai.V5SolverParams(), mathai.V6SolverParams()} {
		run(fmt.Sprintf("v%d", i+2), p, false)
	}
	run("v7", base, false)
	for _, name := range []string{
		"v8_a1", "v8_a2", "v8_a", "v8_b", "v8_c1", "v8_c", "v8_d1", "v8_d2", "v8_d3a", "v8_d3b", "v8_d", "v8_e", "v8_core", "v8_all",
		"v8_w1", "v8_w2", "v8_w3", "v8_v2sh1", "v8_samesh1", "v8_s2_a1e", "v8_s2_core", "v8_s2_core_d1",
		"v8_s2_plus_w1", "v8_s2_plus_w2", "v8_s2_plus_w3", "v8_s2_plus_w12", "v8_s2_plus_w123", "v8_s2_plus_w123_d1",
		"v8_cand", "v8_cand_noe", "v8",
	} {
		p, ok := benchpreset.V8(name)
		if !ok {
			t.Fatal(name)
		}
		run(name, p, false)
	}
	river := base
	river.EnableS1AtSh3, river.EnableRiverMobility = true, true
	run("W1+river", river, false)
	for _, layer := range []string{"alone", "B", "A1+E+D2+B", "blocked"} {
		for mask := range 8 {
			p := base
			p.EnableS1AtSh3, p.EnableV1MeldAndPassAtSh3, p.EnableBaotouPostMeldGang = mask&1 != 0, mask&2 != 0, mask&4 != 0
			p.EnableResponsePostMeldGang = layer != "alone"
			if layer == "A1+E+D2+B" || layer == "blocked" {
				p.EnableBranchWiseDrawImp, p.EnablePassV1AtSh2, p.EnableExactMeld4Belief = true, true, true
			}
			if layer == "blocked" {
				p.EnableV1Shanten3, p.EnableV1MeldDecision, p.EnablePostMeldGang = false, false, false
			}
			run(fmt.Sprintf("%s/mask-%d", layer, mask), p, layer == "blocked")
		}
	}
	for i, m := range totals {
		t.Logf("%s: %d/%d identical, %d response, %d final-tier discard ties (max gap %.12g)", []string{"warp", "scalar"}[i], m.raw, m.total, m.windows, m.ties, m.maxGap)
	}
}
