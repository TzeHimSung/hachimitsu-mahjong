package rlenv

import (
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

func TestVecEnvLeagueStepAndAutoReset(t *testing.T) {
	const N = 16
	cfg := mathai.DefaultRuleConfig()
	ve := NewVecEnv(N, 4, cfg, 700001, DefaultLeagueConfig(N))

	buf := &StepBuffers{
		Tile:         make([]float32, N*rlfeat.TileFeatSize),
		Seq:          make([]int32, N*rlfeat.SeqFeatSize),
		Glob:         make([]float32, N*rlfeat.GlobalDim),
		Mask:         make([]uint8, N*rlfeat.NumActions),
		OTile:        make([]float32, N*rlfeat.OracleTileSize),
		OGlob:        make([]float32, N*rlfeat.OracleGlobalDim),
		ActiveSeat:   make([]int32, N),
		PolicySlot:   make([]int32, N),
		RoundNo:      make([]int32, N),
		Category:     make([]int32, N),
		RoundDone:    make([]uint8, N),
		MatchDone:    make([]uint8, N),
		RoundDelta:   make([]float32, N*4),
		MatchScores:  make([]float32, N*4),
		LearnerSeats: make([]uint8, N*4),
	}
	actions := make([]int32, N)

	ve.ResetAll(buf)
	roundsCompleted := 0
	matchesCompleted := 0

	for step := range 450 {
		for e := range N {
			if buf.PolicySlot[e] >= NativeSlotStart {
				t.Fatalf("step %d env %d paused on native slot %d", step, e, buf.PolicySlot[e])
			}
			// Pick first legal action (fast deterministic legality smoke).
			mask := buf.Mask[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
			chosen := int32(-1)
			for a := range rlfeat.NumActions {
				if mask[a] == 1 {
					chosen = int32(a)
					break
				}
			}
			if chosen < 0 {
				t.Fatalf("step %d env %d had zero legal actions", step, e)
			}
			actions[e] = chosen
		}
		ve.StepAll(actions, buf)
		for e := range N {
			roundsCompleted += int(buf.RoundDone[e])
			matchesCompleted += int(buf.MatchDone[e])
			if buf.RoundDone[e] > 0 {
				// Zero-sum round delta check across 4 seats!
				sum := buf.RoundDelta[e*4+0] + buf.RoundDelta[e*4+1] + buf.RoundDelta[e*4+2] + buf.RoundDelta[e*4+3]
				if sum > 1e-4 || sum < -1e-4 {
					t.Fatalf("step %d env %d non-zero-sum round delta: %v", step, e, buf.RoundDelta[e*4:e*4+4])
				}
			}
		}
	}
	if roundsCompleted < 30 || matchesCompleted < 2 {
		t.Fatalf("expected progress across matches, got rounds=%d matches=%d", roundsCompleted, matchesCompleted)
	}
	t.Logf("VecEnv(%d) 450 steps OK: rounds_completed=%d matches_completed=%d", N, roundsCompleted, matchesCompleted)
}

func TestVecEnvLeagueV2StepAndSlots(t *testing.T) {
	const N = 32
	cfg := mathai.DefaultRuleConfig()
	tables := DefaultLeagueConfigV2(N)
	seenLiveTop := false
	seenCat5 := false
	for _, tb := range tables {
		if tb.Category == 5 {
			seenCat5 = true
		}
		for _, s := range tb.Seats {
			if s == SlotLiveTop {
				seenLiveTop = true
			}
		}
	}
	if !seenLiveTop || !seenCat5 {
		t.Fatalf("DefaultLeagueConfigV2 missing SlotLiveTop (%v) or Category 5 (%v)", seenLiveTop, seenCat5)
	}
	ve := NewVecEnv(N, 4, cfg, 800001, tables)
	buf := &StepBuffers{
		Tile:         make([]float32, N*rlfeat.TileFeatSize),
		Seq:          make([]int32, N*rlfeat.SeqFeatSize),
		Glob:         make([]float32, N*rlfeat.GlobalDim),
		Mask:         make([]uint8, N*rlfeat.NumActions),
		OTile:        make([]float32, N*rlfeat.OracleTileSize),
		OGlob:        make([]float32, N*rlfeat.OracleGlobalDim),
		ActiveSeat:   make([]int32, N),
		PolicySlot:   make([]int32, N),
		RoundNo:      make([]int32, N),
		Category:     make([]int32, N),
		RoundDone:    make([]uint8, N),
		MatchDone:    make([]uint8, N),
		RoundDelta:   make([]float32, N*4),
		MatchScores:  make([]float32, N*4),
		LearnerSeats: make([]uint8, N*4),
	}
	actions := make([]int32, N)
	ve.ResetAll(buf)
	seenSlot5Obs := false
	for range 200 {
		for e := range N {
			if buf.PolicySlot[e] == SlotLiveTop {
				seenSlot5Obs = true
			}
			mask := buf.Mask[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
			for a := range rlfeat.NumActions {
				if mask[a] == 1 {
					actions[e] = int32(a)
					break
				}
			}
		}
		ve.StepAll(actions, buf)
	}
	if !seenSlot5Obs {
		t.Fatalf("never observed SlotLiveTop turn in 200 steps")
	}
}

func TestVecEnvLeagueV3StepAndSlots(t *testing.T) {
	const N = 32
	cfg := mathai.DefaultRuleConfig()
	tables := DefaultLeagueConfigV3(N)
	seen5, seen6, seenCat6, seenCat7 := false, false, false, false
	for _, tb := range tables {
		if tb.Category == 6 {
			seenCat6 = true
		}
		if tb.Category == 7 {
			seenCat7 = true
		}
		for _, s := range tb.Seats {
			if s == SlotLiveTop {
				seen5 = true
			}
			if s == SlotLiveCtrl {
				seen6 = true
			}
		}
	}
	if !seen5 || !seen6 || !seenCat6 || !seenCat7 {
		t.Fatalf("V3 league missing expected slots/cats: 5=%v 6=%v c6=%v c7=%v", seen5, seen6, seenCat6, seenCat7)
	}
	ve := NewVecEnv(N, 4, cfg, 900001, tables)
	buf := &StepBuffers{
		Tile: make([]float32, N*rlfeat.TileFeatSize), Seq: make([]int32, N*rlfeat.SeqFeatSize),
		Glob: make([]float32, N*rlfeat.GlobalDim), Mask: make([]uint8, N*rlfeat.NumActions),
		OTile: make([]float32, N*rlfeat.OracleTileSize), OGlob: make([]float32, N*rlfeat.OracleGlobalDim),
		ActiveSeat: make([]int32, N), PolicySlot: make([]int32, N), RoundNo: make([]int32, N),
		Category: make([]int32, N), RoundDone: make([]uint8, N), MatchDone: make([]uint8, N),
		RoundDelta: make([]float32, N*4), MatchScores: make([]float32, N*4), LearnerSeats: make([]uint8, N*4),
	}
	actions := make([]int32, N)
	ve.ResetAll(buf)
	obs5, obs6 := false, false
	for range 200 {
		for e := range N {
			if buf.PolicySlot[e] == SlotLiveTop {
				obs5 = true
			}
			if buf.PolicySlot[e] == SlotLiveCtrl {
				obs6 = true
			}
			mask := buf.Mask[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
			for a := range rlfeat.NumActions {
				if mask[a] == 1 {
					actions[e] = int32(a)
					break
				}
			}
		}
		ve.StepAll(actions, buf)
	}
	if !obs5 || !obs6 {
		t.Fatalf("never observed SlotLiveTop (%v) or SlotLiveCtrl (%v) in 200 steps", obs5, obs6)
	}
}

func TestVecEnvCompleteMatchAndLeagueV4(t *testing.T) {
	// Verify exact 512-env production V4 league proportions and 4-seat/2-seat block cleanliness.
	prod := DefaultLeagueConfigV4(512)
	catCnt := map[int32]int{}
	for _, tb := range prod {
		catCnt[tb.Category]++
	}
	want := map[int32]int{0: 64, 1: 16, 2: 16, 3: 32, 4: 24, 6: 192, 7: 96, 8: 72}
	for k, w := range want {
		if catCnt[k] != w {
			t.Fatalf("DefaultLeagueConfigV4(512) cat %d count=%d want %d", k, catCnt[k], w)
		}
	}

	const N = 32
	cfg := mathai.DefaultRuleConfig()
	tables := DefaultLeagueConfigV4(N)
	ve := NewVecEnv(N, 4, cfg, 950001, tables)
	ve.CompleteMatch = true

	K := MaxRoundEventsPerStep
	buf := &StepBuffers{
		Tile: make([]float32, N*rlfeat.TileFeatSize), Seq: make([]int32, N*rlfeat.SeqFeatSize),
		Glob: make([]float32, N*rlfeat.GlobalDim), Mask: make([]uint8, N*rlfeat.NumActions),
		OTile: make([]float32, N*rlfeat.OracleTileSize), OGlob: make([]float32, N*rlfeat.OracleGlobalDim),
		ActiveSeat: make([]int32, N), PolicySlot: make([]int32, N), RoundNo: make([]int32, N),
		Category: make([]int32, N), RoundDone: make([]uint8, N), MatchDone: make([]uint8, N),
		RoundDelta: make([]float32, N*4), MatchScores: make([]float32, N*4), LearnerSeats: make([]uint8, N*4),
		EnvActive: make([]uint8, N), EventCount: make([]uint8, N),
		EventRoundNo: make([]uint8, N*K), EventDealerBefore: make([]uint8, N*K),
		EventNextDealer: make([]uint8, N*K), EventMatchEnd: make([]uint8, N*K),
		EventDelta: make([]float32, N*K*4),
	}
	actions := make([]int32, N)
	ve.ResetAll(buf)

	roundsPerEnv := make([]int, N)
	matchEnds := make([]int, N)
	drainEvents := func() {
		for e := range N {
			ec := int(buf.EventCount[e])
			for k := range ec {
				idx := e*K + k
				rno := int(buf.EventRoundNo[idx])
				if rno != roundsPerEnv[e]+1 {
					t.Fatalf("env %d out-of-order round event: got round %d after %d", e, rno, roundsPerEnv[e])
				}
				roundsPerEnv[e] = rno
				dSum := buf.EventDelta[idx*4+0] + buf.EventDelta[idx*4+1] + buf.EventDelta[idx*4+2] + buf.EventDelta[idx*4+3]
				if dSum > 1e-4 || dSum < -1e-4 {
					t.Fatalf("env %d round %d non-zero-sum event delta: %v", e, rno, buf.EventDelta[idx*4:idx*4+4])
				}
				if buf.EventMatchEnd[idx] == 1 {
					matchEnds[e]++
				}
			}
		}
	}
	drainEvents()
	steps := 0
	for {
		active := 0
		for e := range N {
			if buf.EnvActive[e] == 0 {
				continue
			}
			active++
			mask := buf.Mask[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
			for a := range rlfeat.NumActions {
				if mask[a] == 1 {
					actions[e] = int32(a)
					break
				}
			}
		}
		if active == 0 {
			break
		}
		steps++
		if steps > 5000 {
			t.Fatalf("CompleteMatch failed to drain in 5000 steps (active=%d)", active)
		}
		ve.StepAll(actions, buf)
		drainEvents()
	}
	for e := range N {
		if roundsPerEnv[e] != 8 || matchEnds[e] != 1 {
			t.Fatalf("env %d drained with rounds=%d matchEnds=%d (want 8, 1)", e, roundsPerEnv[e], matchEnds[e])
		}
	}
	t.Logf("CompleteMatch V4 drained all %d envs (exact 8 rounds each, 0 truncations) in %d steps", N, steps)
}

func TestVecEnvLeagueV5CompleteMatchExact(t *testing.T) {
	// Verify 512-env production League V5 table composition first.
	prod := DefaultLeagueConfigV5(512)
	if len(prod) != 512 {
		t.Fatalf("expected 512 tables, got %d", len(prod))
	}
	catCnt := map[int32]int{}
	seenLiveC := false
	for i, tb := range prod {
		catCnt[tb.Category]++
		for _, s := range tb.Seats {
			if s == SlotNativeAAA {
				t.Fatalf("League V5 table %d must NOT contain quarantined SlotNativeAAA", i)
			}
			if s == SlotLiveC {
				seenLiveC = true
			}
		}
	}
	if !seenLiveC {
		t.Fatalf("League V5 missing SlotLiveC")
	}
	wantCats := map[int32]int{0: 48, 1: 8, 2: 8, 5: 32, 6: 144, 8: 72, 9: 72, 3: 32, 7: 48, 4: 48}
	for c, w := range wantCats {
		if catCnt[c] != w {
			t.Fatalf("League V5 cat %d count=%d want %d (all=%v)", c, catCnt[c], w, catCnt)
		}
	}

	// Run full CompleteMatch drain on N=32 verifying exact 32*8=256 round events and 32 match ends.
	const N = 32
	cfg := mathai.DefaultRuleConfig()
	tables := DefaultLeagueConfigV5(N)
	ve := NewVecEnv(N, 4, cfg, 910001, tables)
	ve.CompleteMatch = true

	K := MaxRoundEventsPerStep
	if K < 8 {
		t.Fatalf("expected MaxRoundEventsPerStep >= 8, got %d", K)
	}
	buf := &StepBuffers{
		Tile: make([]float32, N*rlfeat.TileFeatSize), Seq: make([]int32, N*rlfeat.SeqFeatSize),
		Glob: make([]float32, N*rlfeat.GlobalDim), Mask: make([]uint8, N*rlfeat.NumActions),
		OTile: make([]float32, N*rlfeat.OracleTileSize), OGlob: make([]float32, N*rlfeat.OracleGlobalDim),
		ActiveSeat: make([]int32, N), PolicySlot: make([]int32, N), RoundNo: make([]int32, N),
		Category: make([]int32, N), RoundDone: make([]uint8, N), MatchDone: make([]uint8, N),
		RoundDelta: make([]float32, N*4), MatchScores: make([]float32, N*4), LearnerSeats: make([]uint8, N*4),
		EnvActive: make([]uint8, N), EventCount: make([]uint8, N),
		EventRoundNo: make([]uint8, N*K), EventDealerBefore: make([]uint8, N*K),
		EventNextDealer: make([]uint8, N*K), EventMatchEnd: make([]uint8, N*K),
		EventDelta: make([]float32, N*K*4),
	}
	actions := make([]int32, N)
	ve.ResetAll(buf)

	roundsPerEnv := make([]int, N)
	matchEnds := make([]int, N)
	totalEvents := 0
	drain := func() {
		for e := range N {
			ec := int(buf.EventCount[e])
			for k := range ec {
				idx := e*K + k
				rno := int(buf.EventRoundNo[idx])
				if rno != roundsPerEnv[e]+1 {
					t.Fatalf("env %d out-of-order round event: got %d after %d", e, rno, roundsPerEnv[e])
				}
				roundsPerEnv[e] = rno
				totalEvents++
				if buf.EventMatchEnd[idx] == 1 {
					matchEnds[e]++
				}
			}
		}
	}
	drain()
	steps := 0
	for {
		active := 0
		for e := range N {
			if buf.EnvActive[e] == 0 {
				continue
			}
			active++
			mask := buf.Mask[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
			for a := range rlfeat.NumActions {
				if mask[a] == 1 {
					actions[e] = int32(a)
					break
				}
			}
		}
		if active == 0 {
			break
		}
		steps++
		if steps > 5000 {
			t.Fatalf("League V5 CompleteMatch failed to drain in 5000 steps (active=%d)", active)
		}
		ve.StepAll(actions, buf)
		drain()
	}
	if totalEvents != N*8 {
		t.Fatalf("expected exact %d round events, got %d", N*8, totalEvents)
	}
	for e := range N {
		if roundsPerEnv[e] != 8 || matchEnds[e] != 1 {
			t.Fatalf("env %d rounds=%d matchEnds=%d", e, roundsPerEnv[e], matchEnds[e])
		}
	}
	t.Logf("CompleteMatch V5 drained all %d envs (%d exact round events, 0 AAA, 0 truncations) in %d steps", N, totalEvents, steps)
}
