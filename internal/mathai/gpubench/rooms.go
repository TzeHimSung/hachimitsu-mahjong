package gpubench

import (
	"fmt"
	"math"
	"strings"
)

const tablesPerRoom = 10

// RoomStats describes the candidate (team A in 2v2). Rates range from 0 to 1;
// missing estimates are NaN. RoomCount counts independent ten-seed blocks,
// not the two mirrored or four rotated physical rooms within each block.
type RoomStats struct {
	RoomCount, PhysicalRooms, TailSeeds int
	IncompleteBlocks, RejectedTables    int
	RoomDiff, RoomSE                    float64
	RoomDiffCI                          [2]float64
	RoomPairW, RoomPairWSE              float64
	RoomPairWCI                         [2]float64
	RoomRankPairW, RoomRankPairWSE      float64 // candidate vs all three seats, including its clone in 2v2
	RoomRankPairWCI                     [2]float64
	Room1st, Room4th                    float64
	Table1st, Table4th                  float64 // includes tail seeds, uses the same split-tie convention
}

// RoomAccumulator groups table scores by seed index and mirror/rotation lane.
// Its single consumer may receive seeds in any order.
type RoomAccumulator struct {
	scores                  [][4]int64
	seen                    []uint64 // bit per (seed within block, lane)
	rejected                int
	lanes, tailSeeds        int
	tableSeats, first, last int
}

// New2v2Rooms allocates one ten-table room for each mirror of a full block.
func New2v2Rooms(seeds int) *RoomAccumulator { return newRooms(seeds, 2) }

// New1v3Rooms allocates four seat-rotated ten-table rooms per full block.
func New1v3Rooms(seeds int) *RoomAccumulator { return newRooms(seeds, 4) }

func new1v3Rooms(seeds int) *RoomAccumulator { return newRooms(seeds, 4) }

func newRooms(seeds, lanes int) *RoomAccumulator {
	return &RoomAccumulator{scores: make([][4]int64, seeds/tablesPerRoom*lanes), seen: make([]uint64, (seeds+tablesPerRoom-1)/tablesPerRoom), lanes: lanes, tailSeeds: seeds % tablesPerRoom}
}

func (r *RoomAccumulator) candidateMask(lane int) uint8 {
	mask := uint8(1 << lane)
	if r.lanes == 2 {
		mask |= 1 << (lane + 2)
	}
	return mask
}

// AddTable takes exactly one final score vector per (seed index, lane).
// A lane has a fixed seat map across all ten tables, so its seat totals
// preserve individual identities even when two seats have the same policy.
func (r *RoomAccumulator) AddTable(seed, lane int, scores [4]int) {
	if seed < 0 || seed >= len(r.scores)/r.lanes*tablesPerRoom+r.tailSeeds || lane < 0 || lane >= r.lanes {
		r.rejected++
		return
	}
	mask := uint64(1) << (seed%tablesPerRoom*r.lanes + lane)
	if r.seen[seed/tablesPerRoom]&mask != 0 {
		r.rejected++
		return
	}
	r.seen[seed/tablesPerRoom] |= mask
	idx := (seed/tablesPerRoom)*r.lanes + lane
	var table [4]int64
	for seat, score := range scores {
		table[seat] = int64(score)
		if idx < len(r.scores) {
			r.scores[idx][seat] += int64(score)
		}
	}
	f, l := placingCredits(table, r.candidateMask(lane))
	r.first += f
	r.last += l
	r.tableSeats += 4 / r.lanes
}

// Twelfths let ties among 1, 2, 3 or 4 seats split one full rank exactly.
func placingCredits(scores [4]int64, mask uint8) (first, last int) {
	high, low := scores[0], scores[0]
	for _, score := range scores[1:] {
		high, low = max(high, score), min(low, score)
	}
	var atHigh, atLow, candHigh, candLow int
	for seat, score := range scores {
		candidate := mask&(1<<seat) != 0
		if score == high {
			atHigh++
			if candidate {
				candHigh++
			}
		}
		if score == low {
			atLow++
			if candidate {
				candLow++
			}
		}
	}
	return candHigh * (12 / atHigh), candLow * (12 / atLow)
}

func roomOutcome(scores [4]int64, mask uint8, candidates int) (diff, pairW, first, last float64) {
	var a, b int64
	for i, score := range scores {
		if mask&(1<<i) == 0 {
			b += score
			continue
		}
		a += score
		for j, opp := range scores {
			if mask&(1<<j) == 0 {
				switch {
				case score > opp:
					pairW++
				case score == opp:
					pairW += 0.5
				}
			}
		}
	}
	opponents := 4 - candidates
	f, l := placingCredits(scores, mask)
	return float64(a)/float64(candidates) - float64(b)/float64(opponents),
		pairW / float64(candidates*opponents), float64(f) / float64(12*candidates), float64(l) / float64(12*candidates)
}

// Stats ranks the ten-table score totals in each lane, then averages the
// correlated lanes before adding a single observation to the variance.
func (r *RoomAccumulator) Stats() RoomStats {
	planned := len(r.scores) / r.lanes
	missing := math.NaN()
	noCI := [2]float64{missing, missing}
	s := RoomStats{TailSeeds: r.tailSeeds, RejectedTables: r.rejected,
		RoomRankPairW: missing, RoomRankPairWSE: missing, RoomRankPairWCI: noCI,
		RoomSE: missing, RoomPairWSE: missing, RoomDiffCI: noCI, RoomPairWCI: noCI, Table1st: missing, Table4th: missing}
	if r.tableSeats > 0 {
		s.Table1st, s.Table4th = float64(r.first)/float64(12*r.tableSeats), float64(r.last)/float64(12*r.tableSeats)
	}
	var diffM2, pairM2 float64
	fullMask := (uint64(1) << (r.lanes * tablesPerRoom)) - 1
	for i := range planned {
		if r.seen[i] != fullMask {
			s.IncompleteBlocks++
			continue
		}
		s.RoomCount++
		var d, p float64
		for lane := range r.lanes {
			diff, pair, first, last := roomOutcome(r.scores[i*r.lanes+lane], r.candidateMask(lane), 4/r.lanes)
			d, p = d+diff, p+pair
			s.Room1st += first
			s.Room4th += last
		}
		d, p = d/float64(r.lanes), p/float64(r.lanes)
		deltaD, deltaP := d-s.RoomDiff, p-s.RoomPairW
		s.RoomDiff += deltaD / float64(s.RoomCount)
		s.RoomPairW += deltaP / float64(s.RoomCount)
		diffM2 += deltaD * (d - s.RoomDiff)
		pairM2 += deltaP * (p - s.RoomPairW)
	}
	n := s.RoomCount
	s.PhysicalRooms = n * r.lanes
	if n == 0 {
		s.RoomDiff, s.RoomPairW, s.Room1st, s.Room4th = missing, missing, missing, missing
		return s
	}
	s.Room1st /= float64(s.PhysicalRooms)
	s.Room4th /= float64(s.PhysicalRooms)
	// Two identical-policy seats have a mean result of 1/2 against each other,
	// even on ties. Comparing against all three rivals is an affine transform.
	crossWeight := float64(4-4/r.lanes) / 3
	rankRate := func(rate float64) float64 { return crossWeight*rate + (1-crossWeight)/2 }
	s.RoomRankPairW = rankRate(s.RoomPairW)
	if n > 1 {
		denom := float64(n) * float64(n-1)
		s.RoomSE, s.RoomPairWSE = math.Sqrt(diffM2/denom), math.Sqrt(pairM2/denom)
		t := roomCritical95(n - 1)
		s.RoomDiffCI = [2]float64{s.RoomDiff - t*s.RoomSE, s.RoomDiff + t*s.RoomSE}
		s.RoomPairWCI = [2]float64{max(0, s.RoomPairW-t*s.RoomPairWSE), min(1, s.RoomPairW+t*s.RoomPairWSE)}
		s.RoomRankPairWSE = crossWeight * s.RoomPairWSE
		s.RoomRankPairWCI = [2]float64{rankRate(s.RoomPairWCI[0]), rankRate(s.RoomPairWCI[1])}
	}
	return s
}

// Two-sided 95% Student t critical value, at fixed coverage. For larger df
// the inverse-df expansion is accurate to better than 0.00001 at df=31.
func roomCritical95(df int) float64 {
	small := [...]float64{0, 12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
		2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852, 2.200985160, 2.178812830,
		2.160368656, 2.144786688, 2.131449546, 2.119905299, 2.109815578, 2.100922040, 2.093024054,
		2.085963447, 2.079613845, 2.073873068, 2.068657610, 2.063898562, 2.059538553, 2.055529439,
		2.051830516, 2.048407142, 2.045229642, 2.042272456}
	if df < len(small) {
		return small[df]
	}
	const z = 1.959963984540054
	const z2 = z * z
	x := 1 / float64(df)
	return z + z*x*((z2+1)/4+x*((5*z2*z2+16*z2+3)/96+x*((3*z2+19)*z2*z2+17*z2-15)/384))
}

func (s RoomStats) FormatRoomReport() string {
	var out strings.Builder
	if !math.IsNaN(s.Table1st) {
		fmt.Fprintf(&out, " Candidate Table1st=%.2f%%  Table4th=%.2f%% (all single tables, split ties)\n", 100*s.Table1st, 100*s.Table4th)
	}
	fmt.Fprintf(&out, " RoomCount=%d independent ten-seed blocks (%d physical rooms; tail seeds=%d excluded from room stats)\n",
		s.RoomCount, s.PhysicalRooms, s.TailSeeds)
	if s.IncompleteBlocks != 0 || s.RejectedTables != 0 {
		fmt.Fprintf(&out, " Incomplete blocks excluded: %d; duplicate/out-of-range table inputs rejected: %d\n", s.IncompleteBlocks, s.RejectedTables)
	}
	if s.RoomCount == 0 {
		out.WriteString(" RoomDiff=n/a  RoomPairW=n/a  Room1st=n/a  Room4th=n/a (SE and 95% CI: n/a; need ten complete seeds)\n")
		return out.String()
	}
	if s.RoomCount == 1 {
		fmt.Fprintf(&out, " RoomDiff=%+.3f pts/10-table room  RoomPairW=%.2f%%  (RoomSE, RoomPairWSE and 95%% CI: n/a; one block)\n",
			s.RoomDiff, 100*s.RoomPairW)
		fmt.Fprintf(&out, " RoomRankPairW=%.2f%% vs all three other seats (SE and 95%% CI: n/a)\n", 100*s.RoomRankPairW)
	} else {
		fmt.Fprintf(&out, " RoomDiff=%+.3f \u00b1 %.3f (RoomSE; 95%% CI [%+.3f, %+.3f]) pts/10-table room\n",
			s.RoomDiff, s.RoomSE, s.RoomDiffCI[0], s.RoomDiffCI[1])
		fmt.Fprintf(&out, " RoomPairW=%.2f%% \u00b1 %.2f pp (RoomPairWSE; 95%% CI [%.2f%%, %.2f%%])\n",
			100*s.RoomPairW, 100*s.RoomPairWSE, 100*s.RoomPairWCI[0], 100*s.RoomPairWCI[1])
		fmt.Fprintf(&out, " RoomRankPairW=%.2f%% \u00b1 %.2f pp vs all three other seats (95%% CI [%.2f%%, %.2f%%])\n", 100*s.RoomRankPairW, 100*s.RoomRankPairWSE, 100*s.RoomRankPairWCI[0], 100*s.RoomRankPairWCI[1])
	}
	fmt.Fprintf(&out, " Candidate Room1st=%.2f%%  Room4th=%.2f%% (ten-table totals, split ties)\n", 100*s.Room1st, 100*s.Room4th)
	return out.String()
}
