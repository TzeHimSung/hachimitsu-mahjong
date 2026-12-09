package mathai

import "math/bits"

type bareOdds struct{ win, fan float64 }
type turnEstimate struct{ surv, loss float64 }
type bareRotation struct {
	mask     uint8
	rootLive int
	// Conditional on previous bare opponents having failed, in draw order.
	// Indices: previous bare seats; return-eligible bare seats including this one.
	next [3][4]bareOdds
	edge [3][3]turnEstimate // homogeneous, frozen, future x starting live wall 4,5,6
}

func chooseStock(n, k int) float64 {
	if k < 0 || k > n {
		return 0
	}
	c := 1
	for i := 1; i <= k; i++ {
		c = c * (n - i + 1) / i
	}
	return float64(c)
}

// Partition function after fixing zero or more labeled bare and wall slots.
func whitePartition(singles, other, wall, j int, rho float64) float64 {
	if j < 0 {
		return 0
	}
	z, sa := 0., 1.
	for a := 0; a <= min(singles, j); a++ {
		sb := 1.
		for b := 0; b <= min(other, j-a); b++ {
			z += sa * chooseStock(singles, a) * sb * chooseStock(other, b) * chooseStock(wall, j-a-b)
			sb *= rho
		}
		sa *= 16 * rho
	}
	return z
}

// For k named, disjoint nonwhite hand/draw pairs, get P(all k match).
// A label can fund at most two pairs: its generating polynomial is
// 1+(r)_2*z+(r)_4*z^2/2; multiplying by k! labels the pairs.
func samePairMoments(rem *Counts) (p [4]float64) {
	p[0] = 1
	n := 0
	for _, c := range rem[:TileBai] {
		r := int(c)
		n += r
		two := float64(r * (r - 1))
		four := float64(r*(r-1)*(r-2)*(r-3)) / 2
		p[3] += two*p[2] + four*p[1]
		p[2] += two*p[1] + four*p[0]
		p[1] += two
	}
	f, den := 1., 1.
	for k := 1; k <= 3; k++ {
		if n < 2*k {
			p[k] = 0
			continue
		}
		f *= float64(k)
		den *= float64((n - 2*k + 2) * (n - 2*k + 1))
		p[k] *= f / den
	}
	return
}

func (b *bareRotation) populate(rem *Counts, wall, hand, discards, singles int, ycbk bool, one meld4Posterior) {
	for e := 0; e < 2; e++ {
		b.next[0][e].win, b.next[0][e].fan = one.risk(ycbk, 1+4*e)
	}
	nBare := bits.OnesCount8(b.mask)
	if nBare < 2 {
		return
	}
	pair := samePairMoments(rem)
	j, other := int(rem[TileBai]), hand-singles
	rho := float64(hand+discards) / float64(hand)
	z := whitePartition(singles, other, wall, j, rho)
	if z == 0 {
		return
	}
	var previous [4]float64
	previous[0], previous[1] = 1-b.next[0][0].win, 1-b.next[0][1].win
	for n := 2; n <= nBare; n++ {
		var first, extra, tailZ [5]float64
		for fixed := 0; fixed <= j; fixed++ {
			tailZ[fixed] = whitePartition(singles-n, other, wall-n, j-fixed, rho) / z
		}
		last := 1 << (n - 1)
		pre := last - 1
		for x := 0; x < 2*last; x++ { // white masks for the named hands and successive wall slots
			nx := bits.OnesCount(uint(x))
			sel := 1.
			for range nx {
				sel *= 16 * rho
			}
			for y := 0; y < 2*last; y++ {
				fixed := nx + bits.OnesCount(uint(y))
				if fixed > j || tailZ[fixed] == 0 || pre&(x&^y) != 0 || (!ycbk && pre&(y&^x) != 0) {
					continue
				}
				lastX, lastY := x&last != 0, y&last != 0
				if !lastX && lastY && ycbk {
					continue
				}
				mustMatch := 0
				if !lastX && !lastY {
					mustMatch = 1
				}
				// Previous two-nonwhite pairs must *not* match. Inclusion-exclusion
				// keeps their actual shared stock, including two pairs of one label.
				fails := bits.OnesCount(uint(pre &^ (x | y)))
				labelProb := 0.
				for k := 0; k <= fails; k++ {
					t := chooseStock(fails, k) * pair[mustMatch+k]
					if k%2 != 0 {
						labelProb -= t
					} else {
						labelProb += t
					}
				}
				mass := sel * tailZ[fixed] * labelProb
				prevBT := pre & x // all remaining previous held whites were drawn on white
				for k := prevBT; k != 0; k &= k - 1 {
					mass *= .10
				}
				for e := 0; e <= n; e++ {
					if prevBT&^((1<<e)-1) != 0 {
						continue
					}
					take := mass
					if lastX && lastY && e == n {
						take *= .90
					}
					first[e] += take
					if lastX {
						extra[e] += take
					}
				}
			}
		}
		var next [4]float64
		for e := 0; e <= n; e++ {
			reach := previous[min(e, n-1)]
			if first[e] > 0 && reach > 0 {
				// Only roundoff can break the physical [0,1] and [1,2] bounds.
				b.next[n-1][e] = bareOdds{min(1, first[e]/reach), 1 + clamp(extra[e]/first[e], 0, 1)}
			}
			next[e] = max(0, reach-first[e])
		}
		previous = next
	}
}

func (b *bareRotation) at(first, s, live int) (float64, float64) {
	distance := (s - first) & 3
	live = min(live, b.rootLive)
	if live <= distance {
		return 0, 0
	}
	n, e := 0, 0
	for i := 0; i <= distance; i++ {
		if b.mask&(1<<((first+i)&3)) != 0 {
			n++
			if live-i >= 5 {
				e++
			}
		}
	}
	o := b.next[n-1][e]
	return o.win, o.fan
}

// TurnRiskAt returns the survival and loss for three opponent draws before
// our next draw. live is the local remaining live wall (at least four).
func (b *TableBelief) TurnRiskAt(v *GameView, live int, frozen bool) (float64, float64) {
	return b.turnRisk(live, max(0, (v.LiveWall()-live)/4), frozen)
}

// The legacy homogeneous and NH callers select their original schedule using
// step < 0 and step >= 0 respectively. A reduced horizon can cross the last
// possible piao return *inside* an NH bucket, even when NH is disabled.
func (b *TableBelief) turnRisk(live, step int, frozen bool) (float64, float64) {
	if b.bare != nil && live >= 4 && live <= 6 {
		mode := 0
		if frozen {
			mode = 1
		} else if b.HasFutureHazard && step >= 0 {
			mode = 2
		}
		r := b.bare.edge[mode][live-4]
		return r.surv, r.loss
	}
	if frozen {
		return b.SurvFrozen, b.OppLossFrozen
	}
	if b.HasFutureHazard && step >= 0 {
		k := min(step, len(b.SurvFuture)-1)
		return b.SurvFuture[k], b.OppLossFuture[k]
	}
	return b.SurvTurn, b.OppLossTurn
}
