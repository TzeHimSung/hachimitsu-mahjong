package rlfeat

import (
	"math"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

type recordingPlayer struct {
	t      *testing.T
	inner  *mathai.MathSolver
	tile   []float32
	seq    []int32
	glob   []float32
	mask   []uint8
	frames int
}

func (p *recordingPlayer) Name() string { return "V8_Check" }

func (p *recordingPlayer) Decide(v *mathai.GameView) mathai.Action {
	p.frames++
	EncodeActor(v, p.tile, p.seq, p.glob, p.mask)

	// Verify zero NaN/Inf across all actor features.
	for i, x := range p.tile {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			p.t.Fatalf("tile[%d] non-finite: %v (phase=%s)", i, x, v.Phase)
		}
	}
	for i, x := range p.glob {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			p.t.Fatalf("glob[%d] non-finite: %v (phase=%s)", i, x, v.Phase)
		}
	}
	for i, tok := range p.seq {
		if tok < 0 || tok > SeqPadToken {
			p.t.Fatalf("seq[%d] out of range: %d", i, tok)
		}
	}

	act := p.inner.Decide(v)
	id, ok := ActionToID(v, act)
	if !ok {
		p.t.Fatalf("ActionToID failed for V8 action %+v in phase %s", act, v.Phase)
	}
	if p.mask[id] != 1 {
		p.t.Fatalf("V8 action %+v (id=%d) not marked legal in phase=%s restricted=%v drawn=%v last=%v hand=%v melds=%v",
			act, id, v.Phase, v.Restricted(), v.DrawnTile, v.LastDiscard, v.Hand, v.Melds[v.Seat])
	}
	decoded, ok := IDToAction(v, id)
	if !ok {
		p.t.Fatalf("IDToAction failed for id=%d", id)
	}
	if decoded.Kind != act.Kind || decoded.Tile != act.Tile {
		p.t.Fatalf("roundtrip mismatch: got %+v want %+v", decoded, act)
	}
	if act.Kind == mathai.ActChi {
		a0, a1 := act.ChiTiles[0], act.ChiTiles[1]
		if a0 > a1 {
			a0, a1 = a1, a0
		}
		if decoded.ChiTiles[0] != a0 || decoded.ChiTiles[1] != a1 {
			p.t.Fatalf("chi roundtrip mismatch: got %v want [%v %v]", decoded.ChiTiles, a0, a1)
		}
	}
	return act
}

func TestEncodeAndLegalMaskAcrossV8Matches(t *testing.T) {
	sim := mathai.NewSimulator(mathai.DefaultRuleConfig())
	solver := mathai.NewMathSolver()
	rec := &recordingPlayer{
		t:     t,
		inner: solver,
		tile:  make([]float32, TileFeatSize),
		seq:   make([]int32, SeqFeatSize),
		glob:  make([]float32, GlobalDim),
		mask:  make([]uint8, NumActions),
	}
	players := [4]mathai.Player{rec, rec, rec, rec}
	nMatches := uint64(4)
	if !testing.Short() {
		nMatches = 6
	}
	for seed := uint64(97401); seed < 97401+nMatches; seed++ {
		sim.PlayMatch(players, seed)
	}
	if rec.frames < 1000 {
		t.Fatalf("expected >= 1000 checked frames, got %d", rec.frames)
	}
	t.Logf("verified %d live V8 decision frames with 100%% legal-mask & roundtrip parity", rec.frames)
}

func TestEncodeOracleBasic(t *testing.T) {
	var hands [4]mathai.Counts
	hands[0][0] = 2
	hands[1][mathai.TileBai] = 2
	hands[2][10] = 3
	hands[3][27] = 1
	var wall mathai.Counts
	wall[mathai.TileBai] = 2
	wall[5] = 4
	var melds [4][]mathai.Meld
	var chain [4]int
	chain[1] = 2

	oTile := make([]float32, OracleTileSize)
	oGlob := make([]float32, OracleGlobalDim)
	EncodeOracle(hands, wall, 0, melds, chain, oTile, oGlob)

	// rel=1 -> seat 1 has 2 TileBai -> thermometer ch 0 and 1 == 1, ch 2 == 0
	if oTile[0*NumTiles+int(mathai.TileBai)] != 1 || oTile[1*NumTiles+int(mathai.TileBai)] != 1 || oTile[2*NumTiles+int(mathai.TileBai)] != 0 {
		t.Fatalf("unexpected oracle joker encoding for seat 1")
	}
	// wall[5] == 4 -> ch 12..15 all 1
	for k := range 4 {
		if oTile[(12+k)*NumTiles+5] != 1 {
			t.Fatalf("expected wall thermometer ch %d == 1 for tile 5", 12+k)
		}
	}
	// rel=1 jokers scalar == 2/4 = 0.5
	if oGlob[4] != 0.5 {
		t.Fatalf("expected rel=1 jokers=0.5, got %v", oGlob[4])
	}
}

func TestEncodeActorDrawLastDiscardSeatCanonical(t *testing.T) {
	var hand mathai.Counts
	for _, ts := range []string{"1w", "2w", "3w", "4b", "5b", "6b", "2t", "3t", "7t", "9t", "东", "南", "西", "北"} {
		tl, err := mathai.ParseTile(ts)
		if err != nil {
			t.Fatal(err)
		}
		hand[tl]++
	}
	vDrawA := mathai.GameView{
		Seat: 0, Dealer: 1, RoundNo: 2, TotalRounds: 8, Phase: "draw",
		Hand: hand, DrawnTile: mathai.Tile(0), WallRemaining: 72,
		LastDiscardSeat: -1, Config: mathai.DefaultRuleConfig(),
	}
	vDrawB := vDrawA
	vDrawB.LastDiscardSeat = 3 // live fallback value on draw phase

	tileA, seqA, globA, maskA := make([]float32, TileFeatSize), make([]int32, SeqFeatSize), make([]float32, GlobalDim), make([]uint8, NumActions)
	tileB, seqB, globB, maskB := make([]float32, TileFeatSize), make([]int32, SeqFeatSize), make([]float32, GlobalDim), make([]uint8, NumActions)
	EncodeActor(&vDrawA, tileA, seqA, globA, maskA)
	EncodeActor(&vDrawB, tileB, seqB, globB, maskB)

	for i := 35; i < 39; i++ {
		if globA[i] != 0 || globB[i] != 0 {
			t.Fatalf("expected draw glob[%d] == 0, got A=%v B=%v", i, globA[i], globB[i])
		}
	}
	for i := range globA {
		if globA[i] != globB[i] {
			t.Fatalf("draw encoding skewed by LastDiscardSeat at glob[%d]: %v != %v", i, globA[i], globB[i])
		}
	}

	// Response phase MUST still encode LastDiscardSeat accurately.
	vResp := vDrawB
	vResp.Phase = "response_peng"
	vResp.DrawnTile = mathai.NoTile
	vResp.LastDiscard = mathai.Tile(0)
	vResp.Hand[0] = 2
	EncodeActor(&vResp, tileB, seqB, globB, maskB)
	if globB[35+3] != 1.0 {
		t.Fatalf("expected response glob[38] == 1.0 for rel=3 discarder, got %v", globB[38])
	}
}

func BenchmarkEncodeActor(b *testing.B) {
	// Capture a realistic corpus of V8 GameViews across 2 matches (~750 frames).
	sim := mathai.NewSimulator(mathai.DefaultRuleConfig())
	solver := mathai.NewMathSolver()
	var views []mathai.GameView
	cap := &viewCapturer{inner: solver, out: &views}
	sim.PlayMatch([4]mathai.Player{cap, cap, cap, cap}, 97401)
	sim.PlayMatch([4]mathai.Player{cap, cap, cap, cap}, 97402)

	tile := make([]float32, TileFeatSize)
	seq := make([]int32, SeqFeatSize)
	glob := make([]float32, GlobalDim)
	mask := make([]uint8, NumActions)

	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		EncodeActor(&views[i%len(views)], tile, seq, glob, mask)
	}
}

type viewCapturer struct {
	inner *mathai.MathSolver
	out   *[]mathai.GameView
}

func (c *viewCapturer) Name() string { return "cap" }
func (c *viewCapturer) Decide(v *mathai.GameView) mathai.Action {
	cp := *v
	for s := range 4 {
		cp.Melds[s] = append([]mathai.Meld(nil), v.Melds[s]...)
		cp.Discards[s] = append([]mathai.Tile(nil), v.Discards[s]...)
	}
	*c.out = append(*c.out, cp)
	return c.inner.Decide(v)
}
