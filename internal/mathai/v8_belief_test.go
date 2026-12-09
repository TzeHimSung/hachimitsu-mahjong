package mathai

import (
	"math"
	"testing"
)

func d8Near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > 1e-10 {
		t.Fatalf("%s = %.12g, want %.12g", name, got, want)
	}
}

// This oracle assigns actual physical tiles to labeled slots, not independent
// Bernoulli labels. The holder is slot zero, the next draw is the first wall
// slot. Winning legality/fan and legal piao are decided by the real rules.
func TestV8DBareWaitFiniteStock(t *testing.T) {
	for _, spec := range []struct {
		tiles                      []Tile
		singles, other, wall, disc int
	}{
		{[]Tile{1, 2, 3, 4, 5}, 2, 1, 2, 3},                // no legal pair
		{[]Tile{1, 1, 2, 2, 2, 3}, 3, 1, 2, 0},             // no Bai, exact pairs
		{[]Tile{1, 1, 2, 2, 3, TileBai}, 3, 0, 3, 4},       // one Bai, three bare slots
		{[]Tile{1, 1, 2, 3, TileBai, TileBai}, 2, 1, 3, 3}, // retained Bai and drawn Bai
		{[]Tile{1, 2, TileBai, TileBai, TileBai}, 1, 0, 4, 5},
		{[]Tile{TileBai, TileBai, TileBai, TileBai}, 2, 0, 2, 0}, // no .85 cap
	} {
		h := spec.singles + spec.other
		var rem Counts
		for _, tile := range spec.tiles {
			rem[tile]++
		}
		post := meld4Stock(&rem, spec.wall, h, spec.disc, spec.singles)
		for _, ycbk := range []bool{false, true} {
			for _, live := range []int{0, 1, 4, 5} {
				var mass, held, draw, win, payout float64
				rho := 1 + float64(spec.disc)/float64(h)
				tiles := append([]Tile(nil), spec.tiles...)
				var perm func(int, float64)
				perm = func(i int, w float64) {
					if i < len(tiles) {
						for j := i; j < len(tiles); j++ {
							tiles[i], tiles[j] = tiles[j], tiles[i]
							x := w
							if tiles[i] == TileBai && i < h {
								x *= rho
								if i < spec.singles {
									x *= 16
								}
							}
							perm(i+1, x)
							tiles[i], tiles[j] = tiles[j], tiles[i]
						}
						return
					}
					mass += w
					if tiles[0] == TileBai {
						held += w
					}
					if tiles[h] == TileBai {
						draw += w
					}
					if live == 0 {
						return
					}
					var hand Counts
					hand[tiles[0]]++
					hu := EvaluateHu(&hand, tiles[h], 4, 0, 0, RuleConfig{YouCaiBiKao: ycbk})
					if !hu.CanHu {
						return
					}
					hand[tiles[h]]++
					if live-1 >= 4 && IsPiaoDiscard(&hand, hu.Baotou, 4) {
						w *= 0.90
					}
					win += w
					payout += w * float64(hu.Fan)
				}
				perm(0, 1)
				q, fan := post.risk(ycbk, live)
				d8Near(t, "P(held Bai)", post.held, held/mass)
				d8Near(t, "P(drawn Bai)", post.wall, draw/mass)
				d8Near(t, "P(realized win)", q, win/mass)
				d8Near(t, "E[fan * win]", q*fan, payout/mass)
				if q == 0 {
					d8Near(t, "no winning support", fan, 0)
				}
			}
		}
	}
}

func TestV8DArchivedAndConservation(t *testing.T) {
	p := V7SolverParams()
	v := v8Fixture(t, "r1_295")
	off := BuildBeliefWithParams(&v, &p)
	p.DisableHistoricalGangFanTax = true
	d1 := BuildBeliefWithParams(&v, &p)
	t.Logf("R1 b7r2 #295 seat3 ordinary fan: V7 %.6f, D1 %.6f", off.OppExpFan[3], d1.OppExpFan[3])
	d8Near(t, "historical gang no longer pays permanent fan", d1.OppExpFan[3]*1.45, off.OppExpFan[3])
	d8Near(t, "D1 does not retune hazard", d1.OppLambda[3], off.OppLambda[3])
	v = v8Fixture(t, "r32_550")
	p = V7SolverParams()
	off = BuildBeliefWithParams(&v, &p)
	p.EnableExactMeld4Belief = true
	b := BuildBeliefWithParams(&v, &p)
	t.Logf("R32 b2r2 #550 seat1: V7 risk %.6f; D2 risk %.6f, P(held Bai) %.6f, conditional fan %.6f",
		off.OppLambda[1], b.OppLambda[1], b.OppExpJokersSeat[1], b.OppExpFan[1])
	if off.OppLambda[1] >= .32 || b.OppLambda[1] <= .32 || b.OppLambda[1] >= 1 || b.OppExpFan[1] >= 2 || b.OppExpFan[1] <= 1 {
		t.Fatalf("pre-draw R32: V7=%g D2=%g fan=%g", off.OppLambda[1], b.OppLambda[1], b.OppExpFan[1])
	}
	d8Near(t, "already tenpai even if frozen", b.OppFrozenLambda[1], b.OppLambda[1])
	d8Near(t, "posterior budget", b.ExpOppJokers+b.WallProb[TileBai]*float64(v.WallRemaining), float64(b.Rem[TileBai]))
	var opp, norm float64
	for _, j := range b.OppExpJokersSeat {
		opp += j
	}
	for _, x := range b.WallProb {
		norm += x
	}
	d8Near(t, "opponent seat budget", opp, b.ExpOppJokers)
	d8Near(t, "draw distribution", norm, 1)
	if b.OppExpJokersSeat[1] >= 1 || b.OppExpJokersSeat[1] <= 0 {
		t.Fatalf("archive labels must not expose the actual single tile: %g", b.OppExpJokersSeat[1])
	}
}

// Four legal exposed sets per opponent; the remaining stock has one physical
// copy of each nonwhite label. All unaccounted tiles go into our hand/rivers.
func d8BareTable(whites int) GameView {
	return d8BareScene(whites, false)
}

func d8BareScene(whites int, ownBare bool) GameView {
	v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 1, WallRemaining: 29,
		Phase: "draw", DrawnTile: NoTile, GodDiscarderSeat: -1, LastDiscard: NoTile, LastDiscardSeat: -1, Config: DefaultRuleConfig()}
	var public Counts
	for i := range public {
		public[i] = 4
	}
	for s := 1; s <= 3; s++ {
		for j := 0; j < 4; j++ {
			t := Tile(4*(s-1) + j)
			v.Melds[s] = append(v.Melds[s], Meld{Kind: MeldPeng, Tiles: [4]Tile{t, t, t, NoTile}, Len: 3, FromSeat: int8((s + 1) % 4)})
			public[t] -= 3
		}
	}
	public[TileBai] -= uint8(whites)
	for t := range v.WallRemaining + 3 - whites {
		public[t]--
	}
	i := 0
	if ownBare {
		for t := Tile(12); t < 16; t++ {
			v.Melds[0] = append(v.Melds[0], Meld{Kind: MeldPeng, Tiles: [4]Tile{t, t, t, NoTile}, Len: 3, FromSeat: 3})
			public[t] -= 3
		}
		v.Hand[TileBai] = 1
		public[TileBai]--
		i = 13
	}
	for t, c := range public {
		for range c {
			if i < 13 {
				v.Hand[t]++
			} else {
				s := i % 4
				if t == TileBai {
					s = 1
				}
				v.Discards[s] = append(v.Discards[s], Tile(t))
			}
			i++
		}
	}
	return v
}

func TestV8DBareContinuationUsesLocalWall(t *testing.T) {
	v := d8BareScene(3, true)
	v.Config.YouCaiBiKao = true
	e := EvaluateHand13(&v.Hand, 4)
	if !e.Baotou {
		t.Fatal("expected guaranteed two-fan bare wait")
	}
	for _, nh := range []bool{false, true} {
		p := V7SolverParams()
		p.EnableExactMeld4Belief, p.EnableNonHomogeneousHazard = true, nh
		b := BuildBeliefWithParams(&v, &p)
		s := NewMathSolverWithParams(p)
		s.EnablePiao, s.EnableGangChain = false, false
		for w := 4; w <= 7; w++ {
			sv, ls := d8UniqueRotation(&v, &b, 1, 3, w)
			want := sv*b.WinUtility(&v, 2) - ls
			d8Near(t, "uncapped baotou followup", s.evalBaotouStock(&v, &b, &v.Hand, 4, 0, 0, w, false, 0, 0), want)
			d8Near(t, "frozen baotou followup", s.evalBaotouStock(&v, &b, &v.Hand, 4, 0, 0, w, true, 0, 0), want)
			d8Near(t, "analytical baotou followup", s.evalBaotouFast(&v, &b, &v.Hand, &e, 4, w), want)
			d8Near(t, "analytical absorbing chain followup", solveLinearChainBelief(1, 0, 0, 0, 0, 1, &b, (v.LiveWall()-w)/4, w, b.WinUtility(&v, 2), 0), want)
		}
	}
}

func TestV8DJointBarePairsAgainstLabeledPermutations(t *testing.T) {
	for _, tiles := range [][]Tile{
		{1, 1, 1, 1, 2, 2}, {1, 1, 2, 2, TileBai, TileBai}, {1, 1, 2, TileBai, TileBai, TileBai},
		{1, 1, 2, 2, 3, 3, TileBai},
	} {
		for _, ycbk := range []bool{false, true} {
			const hand, disc, singles = 3, 4, 3
			wall := len(tiles) - hand
			var rem Counts
			for _, t := range tiles {
				rem[t]++
			}
			post := meld4Stock(&rem, wall, hand, disc, singles)
			rot := bareRotation{mask: 14, rootLive: 10}
			rot.populate(&rem, wall, hand, disc, singles, ycbk, post)
			for live := 3; live <= 7; live++ {
				var mass, survive float64
				var win, fans [3]float64
				var enumerate func(int, float64)
				enumerate = func(pos int, w float64) {
					if pos < len(tiles) {
						for j := pos; j < len(tiles); j++ {
							tiles[pos], tiles[j] = tiles[j], tiles[pos]
							m := w
							if pos < 3 && tiles[pos] == TileBai {
								m *= 16 * float64(hand+disc) / float64(hand)
							}
							enumerate(pos+1, m)
							tiles[pos], tiles[j] = tiles[j], tiles[pos]
						}
						return
					}
					mass += w
					reach := 1.
					for i := 0; i < 3; i++ {
						x, y := tiles[i], tiles[hand+i]
						var h Counts
						h[x] = 1
						res := EvaluateHu(&h, y, 4, 0, 0, RuleConfig{YouCaiBiKao: ycbk})
						if res.CanHu {
							collect := 1.
							h[y]++
							if live-i >= 5 && IsPiaoDiscard(&h, res.Baotou, 4) {
								collect = .90
							}
							win[i] += w * reach * collect
							fans[i] += w * reach * collect * float64(res.Fan)
							reach *= 1 - collect
						}
					}
					survive += w * reach
				}
				enumerate(0, 1)
				reach := 1.
				for i := 0; i < 3; i++ {
					h, f := rot.at(1, 1+i, live)
					d8Near(t, "joint first-winning mass", reach*h, win[i]/mass)
					d8Near(t, "joint realized fan mass", reach*h*f, fans[i]/mass)
					reach *= 1 - h
				}
				d8Near(t, "joint physical survival", reach, survive/mass)
			}
		}
	}
}

// Enumerate labeled white locations for d8BareTable. All nonwhite labels are
// distinct here, so the only legal wins involve a white. No marginal products.
func d8UniqueRotation(v *GameView, b *TableBelief, first, count, live int) (float64, float64) {
	rho := float64(3+len(v.Discards[1])+len(v.Discards[2])+len(v.Discards[3])) / 3
	n := 3 + v.WallRemaining
	var z, sv, ls float64
	var visit func(int, int, uint64, float64)
	visit = func(from, j int, white uint64, w float64) {
		if j > 0 {
			for i := from; i <= n-j; i++ {
				q := w
				if i < 3 {
					q *= 16 * rho
				}
				visit(i+1, j-1, white|1<<i, q)
			}
			return
		}
		reach := 1.0
		for i := 0; i < count && i < live; i++ {
			s := (first + i) % 4
			x, y := white&(1<<(s-1)) != 0, white&(1<<(3+i)) != 0
			take, fan := 0., 1.
			if x {
				take, fan = 1, 2
				if y && live-i >= 5 {
					take = .90
				}
			} else if y && !v.Config.YouCaiBiKao {
				take = 1
			}
			ls += w * reach * take * b.opponentWinCost(v, s, fan, true)
			reach *= 1 - take
		}
		sv += w * reach
		z += w
	}
	visit(0, int(b.Rem[TileBai]), 0, 1)
	return sv / z, ls / z
}

func TestV8DBareWallKeepsOurPublicReading(t *testing.T) {
	for _, j := range []int{0, 1, 4} {
		v := d8BareTable(j)
		p := V7SolverParams()
		off := BuildBeliefWithParams(&v, &p)
		p.EnableExactMeld4Belief = true
		b := BuildBeliefWithParams(&v, &p)
		if j == 0 && b.WallProb != off.WallProb {
			t.Fatal("absent Bai changed our draw distribution")
		}
		for i := range TileBai {
			d8Near(t, "own nonwhite relative probabilities", b.WallProb[i]*(1-off.WallProb[TileBai]), off.WallProb[i]*(1-b.WallProb[TileBai]))
		}
	}
}

func TestV8DMultipleBareSeatsTailAndFrozen(t *testing.T) {
	p := V7SolverParams()
	p.EnableExactMeld4Belief, p.EnableNonHomogeneousHazard = true, true
	for _, whites := range []int{0, 1, 2, 4} {
		for _, ycbk := range []bool{true, false} {
			v := d8BareTable(whites)
			v.Config.YouCaiBiKao = ycbk
			b := BuildBeliefWithParams(&v, &p)
			nDisc := len(v.Discards[1]) + len(v.Discards[2]) + len(v.Discards[3])
			post := meld4Stock(&b.Rem, v.WallRemaining, 3, nDisc, 3)
			d8Near(t, "all special owners plus wall", 3*b.OppExpJokersSeat[1]+b.WallProb[TileBai]*float64(v.WallRemaining), float64(whites))
			if b.OppExpJokersSeat[1] > 1 {
				t.Fatalf("bare E[J] > 1: %g", b.OppExpJokersSeat[1])
			}
			if whites == 0 {
				d8Near(t, "old white discard cannot create a legal wait", b.OppLambda[1], 0)
				d8Near(t, "no legal support, no payout", b.OppLossTurn, 0)
			}
			for k := 0; k < 20; k++ {
				surv, loss := d8UniqueRotation(&v, &b, 1, 3, v.LiveWall()-4*k)
				for s := 1; s <= 3; s++ {
					if k == 0 {
						immediate, _ := post.risk(ycbk, v.LiveWall())
						d8Near(t, "already tenpai while frozen", b.OppFrozenLambda[s], immediate)
						d8Near(t, "no Bai is spent by a second seat", b.OppExpJokersSeat[s], post.held)
					}
				}
				d8Near(t, "D2 future survival", b.SurvFuture[k], surv)
				d8Near(t, "D2 future weighted payouts", b.OppLossFuture[k], loss)
			}
			for r := 1; r <= 3; r++ {
				_, loss := d8UniqueRotation(&v, &b, 1, r, r)
				d8Near(t, "short terminal rotation cannot defer", b.EndgameLoss(&v, r, false), -loss)
				d8Near(t, "frozen short terminal rotation cannot defer", b.EndgameLoss(&v, r, true), -loss)
			}
			v.CatchPlay, v.GodDiscarderSeat = true, 1
			circle := BuildBeliefWithParams(&v, &p)
			v7 := V7SolverParams()
			legacy := BuildBeliefWithParams(&v, &v7)
			d8Near(t, "active owner untouched", circle.OppLambda[1], legacy.OppLambda[1])
			d8Near(t, "active owner's fan untouched", circle.OppExpFan[1], legacy.OppExpFan[1])
			d8Near(t, "other bare seats still have their existing legal wait", circle.OppFrozenLambda[2], b.OppLambda[2])
		}
	}
}

func TestV8DPengPassUsesWallAtEachDraw(t *testing.T) {
	v := d8BareTable(4)
	// There are two opponents before seat 0. At live=5 the first can draw
	// Bai+Bai and piao for a return; by the second draw a return is impossible.
	rem := BuildBelief(&v).Rem
	for t, c := range rem[:TileBai] {
		if c > 0 && v.LiveWall() > 5 {
			v.Discards[v.Seat] = append(v.Discards[v.Seat], Tile(t))
			v.WallRemaining--
		}
	}
	v.Phase, v.LastDiscardSeat, v.LastDiscard = "response_peng", 1, v.Discards[1][len(v.Discards[1])-1]
	p := V7SolverParams()
	p.EnableExactMeld4Belief = true
	s := NewMathSolverWithParams(p)
	for _, frozen := range []bool{false, true} {
		v.CatchPlay, v.GodDiscarderSeat = frozen, v.Seat
		b := BuildBeliefWithParams(&v, &p)
		surv, loss := d8UniqueRotation(&v, &b, 2, 2, v.LiveWall())
		continuation := s.evalImmediateDraw(&v, &b, &v.Hand, 0, 0, v.LiveWall()-2, 0, 0, false)
		got := s.pengPassValue(&v, &b, 0, 0, v.LiveWall(), 0, 0, frozen, false)
		d8Near(t, "two-draw pass crossing final piao threshold", got, surv*continuation-loss)
	}
}

func TestV8DOrdinaryProbesExcludeCircleAndOldWhite(t *testing.T) {
	for _, active := range []bool{false, true} {
		v := v8Fixture(t, "r1_295")
		v.Discards[3] = append(v.Discards[3], TileBai)
		v.CatchPlay, v.GodDiscarderSeat = active, 1
		p := V7SolverParams()
		p.EnableNonHomogeneousHazard = true
		off := BuildBeliefWithParams(&v, &p)
		p.DisableHistoricalGangFanTax, p.CalibrateLive50Fan, p.CalibrateLive50Hazard = true, true, true
		b := BuildBeliefWithParams(&v, &p)
		d8Near(t, "old Bai hazard", b.OppLambda[3], off.OppLambda[3])
		d8Near(t, "old Bai fan", b.OppExpFan[3], off.OppExpFan[3])
		if active {
			for k := range 20 {
				d8Near(t, "circle survival projection", b.SurvFuture[k], off.SurvFuture[k])
				d8Near(t, "circle cost projection", b.OppLossFuture[k], off.OppLossFuture[k])
			}
		}
	}
}

func TestV8DCalibrationScopeAndSchedule(t *testing.T) {
	// Deliberately avoid old Bai / gang and river signals in calibration probes.
	v := v8Fixture(t, "r32_550")
	startWall, startDiscards := v.WallRemaining, len(v.Discards[0])
	v.Melds[1] = v.Melds[1][:2]
	v.Melds[3] = nil // m=0,1,2,3 across the probes below
	for _, m := range []int{0, 1, 2, 3} {
		v.Melds[0] = v8Fixture(t, "r32_550").Melds[0][:m]
		for _, ds := range []int{0, 7, 18} {
			v.Discards[0] = nil
			v.WallRemaining = startWall + startDiscards - ds
			counts := BuildBelief(&v).Rem
			for tile, count := range counts[:TileBai] {
				for range count {
					if len(v.Discards[0]) == ds {
						break
					}
					v.Discards[0] = append(v.Discards[0], Tile(tile))
				}
			}
			p := V7SolverParams()
			p.EnableRiverReading = false
			p.EnableZeroMeanRiverTenpai = false
			p.EnableNonHomogeneousHazard = true
			p.NonHomogSlope = 0.3
			off := BuildBeliefWithParams(&v, &p)
			p.CalibrateLive50Fan, p.CalibrateLive50Hazard = true, true
			b := BuildBeliefWithParams(&v, &p)
			f := 1.05 + .52*b.OppExpJokersSeat[0]
			if m == 0 {
				f += .12
			}
			d8Near(t, "D3a", b.OppExpFan[0], f)
			d8Near(t, "D3b prospective frozen risk unchanged", b.OppFrozenLambda[0], off.OppFrozenLambda[0])
			d8Near(t, "D3 frozen loss unchanged", b.OppLossFrozen, off.OppLossFrozen)
			for k := 0; k < 20; k++ {
				surv, loss := 1.0, 0.0
				for i := 1; i <= 3; i++ {
					s := (v.Seat + i) % 4
					n := len(v.Melds[s])
					j := b.OppExpJokersSeat[s]
					d := float64(len(v.Discards[s])) + p.NonHomogSlope*float64(k)
					tp := 1 / (1 + math.Exp(-(d+2.2*float64(n)+1.1*j-9.8)/2.35))
					if n == 3 {
						tp = math.Max(tp, math.Min(.88, .45+.035*d))
					}
					bt := math.Min(.32, .14*j)
					cond := (1-bt)*[4]float64{.108, .102, .102, .112}[n] + bt*.78
					haz := clamp(tp*cond*p.OppHazardScale, .002, .32)
					if k == 0 {
						d8Near(t, "current D3b", b.OppLambda[s], haz)
					}
					loss += surv * haz * b.opponentWinCost(&v, s, b.OppExpFan[s], true)
					surv *= 1 - haz
				}
				d8Near(t, "future survival", b.SurvFuture[k], surv)
				d8Near(t, "future cost", b.OppLossFuture[k], loss)
			}
		}
	}
}
