package gpubench

import (
	"encoding/json"
	"math"
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// The probe runs the very same device buildBelief as both action kernels; a
// matching action is not evidence that the underlying probabilities matched.
func TestGPUV8BeliefValues(t *testing.T) {
	content, err := os.ReadFile("../testdata/v8_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]mathai.GameView
	if err = json.Unmarshal(content, &cases); err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(0)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err = e.bindCtx(); err != nil {
		t.Fatal(err)
	}
	var fn, out uintptr
	name := cstr("v8_belief_probe_kernel")
	if r, _, _ := e.cu.cuModuleGetFunction.Call(uintptr(unsafe.Pointer(&fn)), e.mod, uintptr(unsafe.Pointer(&name[0]))); r != 0 {
		t.Fatalf("lookup v8 belief probe: CUDA %d", r)
	}
	type probe struct {
		Lam, Frozen, Fan                         [4]float32
		Wall                                     [34]float32
		ExpJ, Surv, Loss, SurvFrozen, LossFrozen float32
		SurvFuture, LossFuture                   [20]float32
		Tail, FrozenTail                         [3]float32
		Local                                    [2][4][2]float32
		TableMob, LeftMob                        [4]float32
	}
	var got probe
	n := unsafe.Sizeof(got)
	if r, _, _ := e.cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&out)), n); r != 0 {
		t.Fatalf("allocate probe: CUDA %d", r)
	}
	defer e.cu.cuMemFree.Call(out)
	r32 := cases["r32_550"]
	if len(r32.Melds[1]) != 4 {
		t.Fatal("missing R32 case")
	}
	ycbk, terminal, frozen, older, multiple := r32, r32, r32, r32, r32
	ycbk.Config.YouCaiBiKao = true
	// Consume public inventory as well as wall slots in the synthetic tail.
	for s := range 4 {
		terminal.Discards[s] = append([]mathai.Tile(nil), r32.Discards[s]...)
	}
	stock := mathai.BuildBelief(&r32).Rem
	for tile, c := range stock {
		for range c {
			if terminal.WallRemaining == mathai.DeadWallTiles {
				break
			}
			s := terminal.WallRemaining % 4
			terminal.Discards[s] = append(terminal.Discards[s], mathai.Tile(tile))
			terminal.WallRemaining--
		}
	}
	frozen.CatchPlay, frozen.GodDiscarderSeat = true, r32.Seat
	older.Discards[1] = append(append([]mathai.Tile(nil), r32.Discards[1]...), mathai.TileBai)
	older.WallRemaining--
	multiple.Melds[0] = append(append([]mathai.Meld(nil), r32.Melds[0]...), mathai.Meld{Kind: mathai.MeldPeng, Len: 3, Tiles: [4]mathai.Tile{14, 14, 14, -1}, FromSeat: 1})
	triple := mathai.GameView{Seat: 0, Dealer: 2, Phase: "draw", DrawnTile: mathai.NoTile, GodDiscarderSeat: -1, LastDiscardSeat: -1, Config: mathai.DefaultRuleConfig()}
	triple.Hand[mathai.TileBai] = 3
	triple.Hand[19], triple.Hand[20], triple.Hand[21] = 3, 3, 4
	triple.Config.YouCaiBiKao = true
	for s := 1; s <= 3; s++ {
		for j := 0; j < 4; j++ {
			z := mathai.Tile(4*(s-1) + j)
			triple.Melds[s] = append(triple.Melds[s], mathai.Meld{Kind: mathai.MeldPeng, Len: 3, Tiles: [4]mathai.Tile{z, z, z, -1}, FromSeat: 0})
		}
	}
	triple.WallRemaining = mathai.BuildBelief(&triple).TotalUnseen - 3
	many := triple
	many.Hand[mathai.TileBai], many.Hand[22] = 0, 3
	many.Config.YouCaiBiKao = false
	for _, tc := range []struct {
		name string
		v    mathai.GameView
	}{
		{"R32", r32}, {"R1", cases["r1_295"]}, {"YCBK", ycbk}, {"terminal", terminal}, {"frozen", frozen}, {"old-white", older}, {"multiple", multiple},
		{"three-one-white", triple}, {"three-four-white", many},
	} {
		for _, nh := range []bool{false, true} {
			for _, mask := range []int{0, 1, 2, 4, 8, 15} {
				p := mathai.V7SolverParams()
				p.DisableHistoricalGangFanTax, p.EnableExactMeld4Belief = mask&1 != 0, mask&2 != 0
				p.CalibrateLive50Fan, p.CalibrateLive50Hazard = mask&4 != 0, mask&8 != 0
				p.EnableNonHomogeneousHazard, p.NonHomogSlope = nh, .37
				p.EnableRiverMobility = tc.name == "R32" || tc.name == "R1"
				v, params := ViewToGPU(&tc.v), ParamsToGPU(p)
				args := [3]unsafe.Pointer{unsafe.Pointer(&v), unsafe.Pointer(&params), unsafe.Pointer(&out)}
				if r, _, _ := e.cu.cuLaunchKernel.Call(fn, 1, 1, 1, 1, 1, 1, 0, 0, uintptr(unsafe.Pointer(&args[0])), 0); r != 0 {
					t.Fatalf("launch probe: CUDA %d", r)
				}
				if r, _, _ := e.cu.cuMemcpyDtoH.Call(uintptr(unsafe.Pointer(&got)), out, n); r != 0 {
					t.Fatalf("read probe: CUDA %d", r)
				}
				b := mathai.BuildBeliefWithParams(&tc.v, &p)
				near := func(field string, i int, g float32, want float64) {
					t.Helper()
					if math.IsNaN(float64(g)) || math.Abs(float64(g)-want) > 4e-6*math.Max(1, math.Abs(want)) {
						t.Fatalf("%s mask=%x %s[%d] GPU=%.9g CPU=%.12g", tc.name, mask, field, i, g, want)
					}
				}
				for i := range 4 {
					near("peng mobility", i, got.TableMob[i], b.TableSuitMob[i])
					near("chi mobility", i, got.LeftMob[i], b.LeftSuitMob[i])
					near("lambda", i, got.Lam[i], b.OppLambda[i])
					near("frozen", i, got.Frozen[i], b.OppFrozenLambda[i])
					near("fan", i, got.Fan[i], b.OppExpFan[i])
				}
				for i := range 34 {
					near("wall", i, got.Wall[i], b.WallProb[i])
				}
				near("opponent whites", 0, got.ExpJ, b.ExpOppJokers)
				near("survival", 0, got.Surv, b.SurvTurn)
				near("loss", 0, got.Loss, b.OppLossTurn)
				near("frozen survival", 0, got.SurvFrozen, b.SurvFrozen)
				near("frozen loss", 0, got.LossFrozen, b.OppLossFrozen)
				for k := range 20 {
					near("future survival", k, got.SurvFuture[k], b.SurvFuture[k])
					near("future loss", k, got.LossFuture[k], b.OppLossFuture[k])
				}
				for i := range 3 {
					near("tail", i, got.Tail[i], b.EndgameLoss(&tc.v, i+1, false))
					near("frozen tail", i, got.FrozenTail[i], b.EndgameLoss(&tc.v, i+1, true))
				}
				for f := range 2 {
					for i := range 4 {
						w := i + 4
						if w > tc.v.LiveWall() {
							continue
						}
						sv, ls := b.TurnRiskAt(&tc.v, w, f != 0)
						near("local survival", w, got.Local[f][i][0], sv)
						near("local loss", w, got.Local[f][i][1], ls)
					}
				}
			}
		}
	}
}
