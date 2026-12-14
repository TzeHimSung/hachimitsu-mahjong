package rldata

import (
	"bytes"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlenv"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

func TestRawFrameRoundtripExactFeatureParity(t *testing.T) {
	cfg := mathai.DefaultRuleConfig()
	env := rlenv.NewMatchEnv(cfg, 97401)
	solver := mathai.NewFullMathSolver()

	directTile := make([]float32, rlfeat.TileFeatSize)
	directSeq := make([]int32, rlfeat.SeqFeatSize)
	directGlob := make([]float32, rlfeat.GlobalDim)
	directMask := make([]uint8, rlfeat.NumActions)
	directOTile := make([]float32, rlfeat.OracleTileSize)
	directOGlob := make([]float32, rlfeat.OracleGlobalDim)

	reTile := make([]float32, rlfeat.TileFeatSize)
	reSeq := make([]int32, rlfeat.SeqFeatSize)
	reGlob := make([]float32, rlfeat.GlobalDim)
	reMask := make([]uint8, rlfeat.NumActions)
	reOTile := make([]float32, rlfeat.OracleTileSize)
	reOGlob := make([]float32, rlfeat.OracleGlobalDim)
	reEV := make([]float32, rlfeat.NumActions)

	checked := 0
	for !env.MatchDone {
		v := env.CurrentView()
		ev := solver.DecideWithEV(&v)
		id, ok := rlfeat.ActionToID(&v, ev.Action)
		if !ok {
			t.Fatalf("ActionToID failed for %+v", ev.Action)
		}

		rlfeat.EncodeActor(&v, directTile, directSeq, directGlob, directMask)
		rlfeat.EncodeOracle(env.Hands, env.WallCounts, v.Seat, v.Melds, env.ChainCount, directOTile, directOGlob)

		rf, err := PackRawFrame(&v, env.Hands, env.WallCounts, env.ChainCount, &ev, id)
		if err != nil {
			t.Fatalf("PackRawFrame failed: %v", err)
		}

		// Serialize & deserialize through bytes buffer to verify binary layout.
		var buf bytes.Buffer
		if err := WriteShardHeader(&buf, ShardHeader{RecordCount: 1}); err != nil {
			t.Fatal(err)
		}
		buf.Write(FrameBytesView(&rf))
		if _, err := ReadShardHeader(&buf); err != nil {
			t.Fatal(err)
		}
		var rf2 RawFrame
		copy(FrameBytesView(&rf2), buf.Bytes())

		EncodeRawFrame(&rf2, reTile, reSeq, reGlob, reMask, reOTile, reOGlob, reEV)

		for i := range directTile {
			if directTile[i] != reTile[i] {
				t.Fatalf("frame %d tile[%d] mismatch: direct=%v unpacked=%v", checked, i, directTile[i], reTile[i])
			}
		}
		for i := range directSeq {
			if directSeq[i] != reSeq[i] {
				t.Fatalf("frame %d seq[%d] mismatch: direct=%d unpacked=%d", checked, i, directSeq[i], reSeq[i])
			}
		}
		for i := range directGlob {
			if directGlob[i] != reGlob[i] {
				t.Fatalf("frame %d glob[%d] mismatch: direct=%v unpacked=%v", checked, i, directGlob[i], reGlob[i])
			}
		}
		for i := range directMask {
			if directMask[i] != reMask[i] {
				t.Fatalf("frame %d mask[%d] mismatch", checked, i)
			}
		}
		for i := range directOTile {
			if directOTile[i] != reOTile[i] {
				t.Fatalf("frame %d oTile[%d] mismatch", checked, i)
			}
		}
		for i := range directOGlob {
			if directOGlob[i] != reOGlob[i] {
				t.Fatalf("frame %d oGlob[%d] mismatch", checked, i)
			}
		}
		if reEV[id] != 0 {
			t.Fatalf("frame %d chosen action %d should have EV diff 0, got %v", checked, id, reEV[id])
		}

		env.Step(ev.Action)
		checked++
	}
	if checked < 200 {
		t.Fatalf("expected >= 200 frames, got %d", checked)
	}
	t.Logf("RawFrame (%d B) exact binary + feature roundtrip verified on %d frames", RawFrameBytes, checked)
}
