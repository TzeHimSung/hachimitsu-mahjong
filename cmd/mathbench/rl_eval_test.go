package main

import (
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

func TestMaskOpponentAnGangsInvariance(t *testing.T) {
	makeView := func(oppTile, ownTile mathai.Tile) mathai.GameView {
		var v mathai.GameView
		v.Seat = 1
		v.Dealer = 0
		v.RoundNo = 3
		v.TotalRounds = 8
		v.Phase = "draw"
		v.WallRemaining = 52
		v.Config = mathai.DefaultRuleConfig()
		v.Hand[0] = 2
		v.Hand[1] = 1
		v.Hand[2] = 1
		v.Hand[9] = 2
		v.Hand[10] = 1
		v.Hand[11] = 1
		v.Hand[18] = 2
		v.Hand[33] = 1
		v.DrawnTile = 33
		v.Melds[1] = []mathai.Meld{{
			Kind:     mathai.MeldAnGang,
			Tiles:    [4]mathai.Tile{ownTile, ownTile, ownTile, ownTile},
			Len:      4,
			FromSeat: 1,
		}}
		v.Melds[3] = []mathai.Meld{{
			Kind:     mathai.MeldAnGang,
			Tiles:    [4]mathai.Tile{oppTile, oppTile, oppTile, oppTile},
			Len:      4,
			FromSeat: 3,
		}}
		v.Melds[2] = []mathai.Meld{{
			Kind:     mathai.MeldPeng,
			Tiles:    [4]mathai.Tile{27, 27, 27},
			Len:      3,
			FromSeat: 0,
		}}
		return v
	}

	encode := func(v mathai.GameView) ([]float32, []int32, []float32, []uint8) {
		mv := maskOpponentAnGangs(&v)
		tb := make([]float32, rlfeat.TileFeatSize)
		sb := make([]int32, rlfeat.SeqFeatSize)
		gb := make([]float32, rlfeat.GlobalDim)
		mb := make([]uint8, rlfeat.NumActions)
		rlfeat.EncodeActor(&mv, tb, sb, gb, mb)
		return tb, sb, gb, mb
	}

	vA := makeView(5, 28)
	vB := makeView(14, 28)
	vC := makeView(5, 29)

	// Original slice must not be mutated.
	_ = maskOpponentAnGangs(&vA)
	if vA.Melds[3][0].Len != 4 || vA.Melds[3][0].Tiles[0] != 5 {
		t.Fatalf("maskOpponentAnGangs mutated caller meld slice: %+v", vA.Melds[3][0])
	}
	mvA := maskOpponentAnGangs(&vA)
	if mvA.Melds[3][0].Len != 0 || mvA.Melds[1][0].Len != 4 || mvA.Melds[2][0].Len != 3 {
		t.Fatalf("unexpected masked lengths: oppAn=%d ownAn=%d oppPeng=%d", mvA.Melds[3][0].Len, mvA.Melds[1][0].Len, mvA.Melds[2][0].Len)
	}

	tbA, sbA, gbA, mbA := encode(vA)
	tbB, sbB, gbB, mbB := encode(vB)
	tbC, _, _, _ := encode(vC)

	for i := range tbA {
		if tbA[i] != tbB[i] {
			t.Fatalf("opponent AnGang identity leaked into tileBuf[%d]: %v != %v", i, tbA[i], tbB[i])
		}
	}
	for i := range sbA {
		if sbA[i] != sbB[i] {
			t.Fatalf("opponent AnGang identity leaked into seqBuf[%d]", i)
		}
	}
	for i := range gbA {
		if gbA[i] != gbB[i] {
			t.Fatalf("opponent AnGang identity leaked into globBuf[%d]: %v != %v", i, gbA[i], gbB[i])
		}
	}
	for i := range mbA {
		if mbA[i] != mbB[i] {
			t.Fatalf("opponent AnGang identity leaked into maskBuf[%d]", i)
		}
	}

	diffOwn := false
	for i := range tbA {
		if tbA[i] != tbC[i] {
			diffOwn = true
			break
		}
	}
	if !diffOwn {
		t.Fatalf("own AnGang tile identity was unexpectedly stripped")
	}
}

func TestTableSeatScheduleDuplicateAndDiversity(t *testing.T) {
	// 1. Legacy fixed order
	for lane := range 4 {
		s := tableSeatSchedule(20275001, 7, lane, false)
		for pid := range 4 {
			if s[pid] != (lane+pid)&3 {
				t.Fatalf("legacy schedule mismatch lane=%d pid=%d got=%d", lane, pid, s[pid])
			}
		}
	}
	// 2. Shuffled: exact bijection per lane AND exact 4-seat coverage across lanes 0..3
	relOrders := map[[3]int]bool{}
	candSeatsInLane0 := map[int]bool{}
	for sIdx := range 40 {
		var seenByPid [4][4]bool
		for lane := range 4 {
			s := tableSeatSchedule(20275001, sIdx, lane, true)
			var usedSeat [4]bool
			for pid := range 4 {
				if usedSeat[s[pid]] {
					t.Fatalf("duplicate seat in schedule sIdx=%d lane=%d: %v", sIdx, lane, s)
				}
				usedSeat[s[pid]] = true
				seenByPid[pid][s[pid]] = true
			}
			if lane == 0 {
				candSeatsInLane0[s[0]] = true
				var rel [3]int
				for k := range 3 {
					for pid := 1; pid < 4; pid++ {
						if s[pid] == (s[0]+k+1)&3 {
							rel[k] = pid
						}
					}
				}
				relOrders[rel] = true
			}
		}
		for pid := range 4 {
			for seat := range 4 {
				if !seenByPid[pid][seat] {
					t.Fatalf("pid=%d missed seat=%d on sIdx=%d", pid, seat, sIdx)
				}
			}
		}
	}
	if len(relOrders) < 5 {
		t.Fatalf("expected diverse relative opponent orders across 40 tables, got %d", len(relOrders))
	}
	if len(candSeatsInLane0) != 4 {
		t.Fatalf("expected lane 0 candidate to visit all 4 absolute seats, got %v", candSeatsInLane0)
	}
}
