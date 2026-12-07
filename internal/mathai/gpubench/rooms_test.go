package gpubench

import (
	"math"
	"strings"
	"testing"
)

func TestIncompleteRoomCannotBecomeATie(t *testing.T) {
	r := New2v2Rooms(20)
	for i := range 20 {
		for j := range 2 {
			if i != 5 || j != 0 {
				r.AddTable(i, j, [4]int{2, 0, -2, 0})
			}
		}
	}
	r.AddTable(6, 0, [4]int{200, -200, 0, 0}) // duplicate is not the missing seed
	s := r.Stats()
	if s.RoomCount != 1 || s.PhysicalRooms != 2 || !math.IsNaN(s.RoomSE) {
		t.Fatalf("partial block was scored: %+v", s)
	}
}

func TestRoomRankPairWUsesAllThreeRivals(t *testing.T) {
	r := New2v2Rooms(20)
	for i := range 20 {
		r.AddTable(i, 0, [4]int{10, -10, 10, -10})
		r.AddTable(i, 1, [4]int{-10, 10, -10, 10})
	}
	s := r.Stats()
	nearRoom(t, "cross-policy", s.RoomPairW, 1)
	nearRoom(t, "three rivals including clone", s.RoomRankPairW, 5.0/6)
	nearRoom(t, "rank SE", s.RoomRankPairWSE, 0)
	nearRoom(t, "rank lower bound", s.RoomRankPairWCI[0], 5.0/6)
}

func nearRoom(t *testing.T, label string, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > 1e-7 {
		t.Errorf("%s = %.12g, want %.12g", label, got, want)
	}
}

func TestDuplicateRoomsRankTenTableTotalsAndBlockSE(t *testing.T) {
	rooms := New2v2Rooms(23)
	gpu := New2v2Rooms(23)
	// Deliver the same indices out of order, as the CPU worker pool can do.
	for i := 22; i >= 0; i-- {
		m0, m1 := [4]int{}, [4]int{1, -1, 1, -1}
		if i%10 == 9 {
			m0, m1 = [4]int{2, 2, 2, -6}, [4]int{-13, 13, -13, 13}
		}
		if i/10 == 1 {
			for seat := range 4 {
				m0[seat], m1[seat] = -m0[seat], -m1[seat]
			}
		}
		if i >= 20 {
			m0, m1 = [4]int{1000, -1000, 1000, -1000}, [4]int{-1000, 1000, -1000, 1000}
		}
		rooms.AddTable(i, 0, m0)
		rooms.AddTable(i, 1, m1)
		for lane, scores := range [2][4]int{m0, m1} {
			// The GPU adapter must use final Scores, not GPU table-level ranks or PairW.
			var out GpuMatchOut
			for seat, score := range scores {
				out.Scores[seat], out.Ranks[seat], out.PairW[seat] = int32(score), 4, 0
			}
			gpu.addGPUMatch(i, lane, &out)
		}
	}
	s := rooms.Stats()
	if got := gpu.Stats(); got != s {
		t.Fatalf("identical CPU/GPU table scores produced different room metrics: %+v vs %+v", s, got)
	}
	if s.RoomCount != 2 || s.PhysicalRooms != 4 || s.TailSeeds != 3 {
		t.Fatalf("expected two independent blocks, four rooms and three tail seeds: %+v", s)
	}
	// Block one: score differences 4/8, pair wins 3/4 and 1.
	// Its inverse is block two. A tied for first in 1/3 and 1/2 of its seats.
	nearRoom(t, "room diff", s.RoomDiff, 0)
	nearRoom(t, "score SE", s.RoomSE, 6)
	nearRoom(t, "pair W", s.RoomPairW, 0.5)
	nearRoom(t, "pair SE", s.RoomPairWSE, 0.375)
	nearRoom(t, "first", s.Room1st, 5.0/24)
	nearRoom(t, "fourth", s.Room4th, 5.0/24)
	nearRoom(t, "lower t CI", s.RoomDiffCI[0], -6*12.706204736)
	nearRoom(t, "upper t CI", s.RoomDiffCI[1], 6*12.706204736)
	nearRoom(t, "lower probability limit", s.RoomPairWCI[0], 0)
	nearRoom(t, "upper probability limit", s.RoomPairWCI[1], 1)
	// The six extra candidate-leading tables only enter the single-table rates.
	nearRoom(t, "single-table tail effect", s.Table1st-s.Table4th, 3.0/46)
	report := s.FormatRoomReport()
	for _, part := range []string{"RoomCount=2", "4 physical rooms", "tail seeds=3", "pts/10-table room", "37.50 pp", "95% CI", "Table4th", "Room4th"} {
		if !strings.Contains(report, part) {
			t.Errorf("report missing %q: %s", part, report)
		}
	}
}

func TestRotatedRoomsFollowCompetitorNotPhysicalSeat(t *testing.T) {
	rooms := new1v3Rooms(10)
	// Physical scores, with the candidate in seat 0, 1, 2, 3 respectively.
	byLane := [4][4]int{{6, 2, -2, -6}, {-1, 1, 1, -1}, {1, 1, -3, 1}, {-1, -1, -1, 3}}
	for i := range 10 {
		for lane := range 4 {
			var scores [4]int
			if i == 3 {
				scores = byLane[lane]
			}
			rooms.AddTable(i, lane, scores)
		}
	}
	s := rooms.Stats()
	if s.RoomCount != 1 || s.PhysicalRooms != 4 || s.TailSeeds != 0 {
		t.Fatalf("rotational counts: %+v", s)
	}
	nearRoom(t, "diff", s.RoomDiff, 7.0/3)
	nearRoom(t, "pair W", s.RoomPairW, 17.0/24)
	nearRoom(t, "first", s.Room1st, 5.0/8)
	nearRoom(t, "fourth", s.Room4th, 1.0/4)
	if !math.IsNaN(s.RoomSE) || !math.IsNaN(s.RoomPairWSE) || !math.IsNaN(s.RoomDiffCI[0]) || !math.IsNaN(s.RoomPairWCI[1]) {
		t.Errorf("four rotations do not provide four independent samples: %+v", s)
	}
	if !strings.Contains(s.FormatRoomReport(), "n/a") {
		t.Error("one complete block needs unavailable SE/CI in report")
	}
}

func TestRoomsTiesAndIncompleteBlocks(t *testing.T) {
	for _, seeds := range []int{0, 9, 10, 20} {
		for _, lanes := range []int{2, 4} {
			rooms := New2v2Rooms(seeds)
			if lanes == 4 {
				rooms = new1v3Rooms(seeds)
			}
			for i := range seeds {
				for lane := range lanes {
					rooms.AddTable(i, lane, [4]int{})
				}
			}
			s := rooms.Stats()
			if s.RoomCount != seeds/10 || s.TailSeeds != seeds%10 {
				t.Fatalf("seeds=%d lanes=%d: %+v", seeds, lanes, s)
			}
			if seeds < 10 {
				if !math.IsNaN(s.RoomDiff) || !math.IsNaN(s.RoomPairW) || !math.IsNaN(s.Room1st) || !math.IsNaN(s.Room4th) {
					t.Errorf("incomplete block invented a room result: %+v", s)
				}
				continue
			}
			nearRoom(t, "diff", s.RoomDiff, 0)
			nearRoom(t, "W", s.RoomPairW, 0.5)
			nearRoom(t, "first", s.Room1st, 0.25)
			nearRoom(t, "fourth", s.Room4th, 0.25)
			if seeds == 20 {
				nearRoom(t, "SE on identical blocks", s.RoomSE, 0)
				nearRoom(t, "zero-width CI", s.RoomPairWCI[1], 0.5)
			}
		}
	}
}
