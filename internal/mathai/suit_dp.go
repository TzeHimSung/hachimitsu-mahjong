package mathai

import "sync/atomic"

// SuitDeficit holds the exact minimum number of tiles to add (via draws or
// wildcards) to a single suit or honors group to form:
//   - D0[k]: k complete melds (0 <= k <= 4), no pair
//   - D1[k]: k complete melds (0 <= k <= 4) + 1 pair
//
// Because 白板 is a true wildcard that may substitute even when 4 natural
// copies of a tile are already held (verified against aihangma.com fan-calc),
// no <=4 cap is imposed on target counts; physical availability of natural
// draws is enforced separately via remaining tile counts r[t].
type SuitDeficit struct {
	D0 [5]uint8
	D1 [5]uint8
}

const (
	suitTableSize = 1953125 // 5^9
	infDeficit    = 31
)

var suitCache [suitTableSize]atomic.Uint64

func packSuitDeficit(d SuitDeficit) uint64 {
	var v uint64 = 1 << 63 // populated sentinel bit
	for k := range 5 {
		v |= uint64(d.D0[k]&0x1f) << (k * 5)
		v |= uint64(d.D1[k]&0x1f) << (25 + k*5)
	}
	return v
}

func unpackSuitDeficit(v uint64) SuitDeficit {
	var d SuitDeficit
	for k := range 5 {
		d.D0[k] = uint8((v >> (k * 5)) & 0x1f)
		d.D1[k] = uint8((v >> (25 + k*5)) & 0x1f)
	}
	return d
}

// suitKey encodes 9 counts (each 0..4) into 0..5^9-1.
func suitKey(c []uint8) int {
	key := 0
	for i := range 9 {
		key = key*5 + int(c[i])
	}
	return key
}

// LookupSuitDeficit returns the exact SuitDeficit for a 9-rank numbered suit.
// Uses a lock-free lazy cache: ~1 us on first miss, ~3 ns on hit.
func LookupSuitDeficit(c []uint8) SuitDeficit {
	key := 0
	for i := range 9 {
		if c[i] > 4 {
			return computeSuitDeficit(c)
		}
		key = key*5 + int(c[i])
	}
	if v := suitCache[key].Load(); v != 0 {
		return unpackSuitDeficit(v)
	}
	d := computeSuitDeficit(c)
	suitCache[key].Store(packSuitDeficit(d))
	return d
}

// computeSuitDeficit solves the exact 9-rank DP for a numbered suit.
// State: (s1, s2, m, p)
//   - s1 ∈ [0..4]: sequences (i-1, i, i+1) continuing through rank i
//   - s2 ∈ [0..4]: sequences (i-2, i-1, i) finishing at rank i
//   - m  ∈ [0..4]: total melds started so far (note s1 + s2 <= m <= 4)
//   - p  ∈ [0..1]: whether the pair has been chosen
func computeSuitDeficit(c []uint8) SuitDeficit {
	// Flat index: ((((s1 * 5) + s2) * 5 + m) * 2 + p) => 5*5*5*2 = 250 states.
	const numStates = 250
	var cur, nxt [numStates]uint8
	for i := range cur {
		cur[i] = infDeficit
	}
	cur[0] = 0 // s1=0, s2=0, m=0, p=0

	for rank := range 9 {
		for i := range nxt {
			nxt[i] = infDeficit
		}
		have := int(c[rank])
		maxStartCap := 4
		if rank >= 7 {
			maxStartCap = 0
		}

		for s1 := range 5 {
			for s2 := 0; s1+s2 <= 4; s2++ {
				for m := s1 + s2; m <= 4; m++ {
					remM := 4 - m
					for p := range 2 {
						idx := (((s1*5)+s2)*5+m)*2 + p
						base := cur[idx]
						if base >= infDeficit {
							continue
						}
						maxStart := min(remM, maxStartCap)
						for start := 0; start <= maxStart; start++ {
							remAfterStart := remM - start
							// At most 2 triplets on one rank could ever be useful (since c[rank]<=4
							// and a 3rd triplet would always cost 3 anyway, better placed elsewhere
							// or still covered by trip <= 2 because 4 melds max and 2*3=6 >= 4).
							maxTrip := min(remAfterStart, 2)
							for trip := 0; trip <= maxTrip; trip++ {
								newM := m + start + trip
								maxPair := 1 - p
								for pair := 0; pair <= maxPair; pair++ {
									need := s1 + s2 + start + 3*trip + 2*pair
									add := 0
									if need > have {
										add = need - have
									}
									cost := int(base) + add
									if cost >= infDeficit {
										continue
									}
									nIdx := (((start*5)+s1)*5+newM)*2 + (p + pair)
									if uint8(cost) < nxt[nIdx] {
										nxt[nIdx] = uint8(cost)
									}
								}
							}
						}
					}
				}
			}
		}
		cur = nxt
	}

	var out SuitDeficit
	for m := range 5 {
		// At the end of rank 8, s1 == 0 and s2 == 0 is required for valid completed sequences.
		// Wait: sequences starting at rank 6 have rank 6 -> s1=start, rank 7 -> s2=start,
		// rank 8 -> finished (next s1=0, next s2=0)! Wait: let's verify!
		// At rank 6: start=1 => after rank 6: s1=1, s2=0.
		// At rank 7: uses s1=1, start=0 => after rank 7: s1=0, s2=1.
		// At rank 8: uses s2=1, start=0 => after rank 8: s1=0, s2=0! YES!
		out.D0[m] = cur[m*2]
		out.D1[m] = cur[m*2+1]
	}
	return out
}

// ComputeHonorDeficit computes the exact SuitDeficit for the 6 non-joker honors
// (东, 南, 西, 北, 中, 发 = indices 27..32).
func ComputeHonorDeficit(c []uint8) SuitDeficit {
	var dp0, dp1 [5]uint8
	for m := range 5 {
		dp0[m] = infDeficit
		dp1[m] = infDeficit
	}
	dp0[0] = 0

	for i := range 6 {
		have := int(c[i])
		var n0, n1 [5]uint8
		for m := range 5 {
			n0[m] = infDeficit
			n1[m] = infDeficit
		}
		for m := range 5 {
			c0 := dp0[m]
			c1 := dp1[m]
			if c0 >= infDeficit && c1 >= infDeficit {
				continue
			}
			rem := 4 - m
			maxTrip := min(rem, 2)
			for trip := 0; trip <= maxTrip; trip++ {
				nm := m + trip
				// pair = 0
				need0 := 3 * trip
				add0 := 0
				if need0 > have {
					add0 = need0 - have
				}
				if c0 < infDeficit {
					if v := int(c0) + add0; v < int(n0[nm]) {
						n0[nm] = uint8(v)
					}
				}
				if c1 < infDeficit {
					if v := int(c1) + add0; v < int(n1[nm]) {
						n1[nm] = uint8(v)
					}
				}
				// pair = 1 (transitions dp0 -> n1)
				if c0 < infDeficit {
					need1 := 3*trip + 2
					add1 := 0
					if need1 > have {
						add1 = need1 - have
					}
					if v := int(c0) + add1; v < int(n1[nm]) {
						n1[nm] = uint8(v)
					}
				}
			}
		}
		dp0, dp1 = n0, n1
	}

	return SuitDeficit{D0: dp0, D1: dp1}
}

// HandDeficits holds the min-plus convolution of SuitDeficits across all 4 suits.
type HandDeficits struct {
	MeldOnly [5]uint8 // min |W_k \ C| to form k melds (no pair)
	MeldPair [5]uint8 // min |W_{k,1} \ C| to form k melds + 1 pair
}

// ComputeHandDeficits computes exact combined deficits across Wan, Bing, Tiao, and Honors.
func ComputeHandDeficits(c *Counts) HandDeficits {
	sw := LookupSuitDeficit(c[0:9])
	sb := LookupSuitDeficit(c[9:18])
	st := LookupSuitDeficit(c[18:27])
	sh := ComputeHonorDeficit(c[27:33])

	// Convolve W + B
	var wb0, wb1 [5]uint8
	for k := range 5 {
		wb0[k], wb1[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := sw.D0[i] + sb.D0[j]; v < wb0[i+j] {
				wb0[i+j] = v
			}
			if v := sw.D1[i] + sb.D0[j]; v < wb1[i+j] {
				wb1[i+j] = v
			}
			if v := sw.D0[i] + sb.D1[j]; v < wb1[i+j] {
				wb1[i+j] = v
			}
		}
	}

	// Convolve T + H
	var th0, th1 [5]uint8
	for k := range 5 {
		th0[k], th1[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := st.D0[i] + sh.D0[j]; v < th0[i+j] {
				th0[i+j] = v
			}
			if v := st.D1[i] + sh.D0[j]; v < th1[i+j] {
				th1[i+j] = v
			}
			if v := st.D0[i] + sh.D1[j]; v < th1[i+j] {
				th1[i+j] = v
			}
		}
	}

	// Final convolution (W+B) + (T+H)
	var out HandDeficits
	for k := range 5 {
		out.MeldOnly[k], out.MeldPair[k] = infDeficit, infDeficit
	}
	for i := range 5 {
		for j := 0; i+j <= 4; j++ {
			if v := wb0[i] + th0[j]; v < out.MeldOnly[i+j] {
				out.MeldOnly[i+j] = v
			}
			if v := wb1[i] + th0[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
			if v := wb0[i] + th1[j]; v < out.MeldPair[i+j] {
				out.MeldPair[i+j] = v
			}
		}
	}
	return out
}
