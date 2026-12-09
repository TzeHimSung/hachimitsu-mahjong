package mathai

import (
	"math"
	"testing"
)

// Enumerate from materialized hands rather than the fast discard context.
// The pass oracle models a real draw first; the meld oracle below must not.
func w2PassOracle(v *GameView, b *TableBelief, s *MathSolver, liveWall int) (value float64, refined3, same3 int) {
	open, chi := len(v.Melds[v.Seat]), CountChiMelds(v.Melds[v.Seat])
	e := EvaluateHand13(&v.Hand, open)
	wall := liveWall - 1
	stay := s.evalV1Core(v, b, &v.Hand, &e, open, chi, wall)
	if e.MinShanten == 3 {
		stay = s.evalV1(v, b, &v.Hand, open, chi, wall)
	}
	closed := open == 0 && s.EnableQiduiDP
	deep2 := s.Params.EnablePassV1AtSh2 && s.Params.EnableV1MeldAtSh2
	rank := e.MinShanten == 4 || e.MinShanten == 3 && deep2
	mass := 0.
	for i, pt := range b.WallProb {
		if pt <= 0 || v.Hand[i] == 4 {
			continue
		}
		draw := Tile(i)
		best := stay
		if isTileRelevant(&v.Hand, draw, closed) {
			next := v.Hand
			next[draw]++
			dBest, vBest := NoTile, math.Inf(-1)
			childValue := func(d Tile, ce *Hand13Eval) float64 {
				child := next
				child[d]--
				if !ce.Baotou && ce.MinShanten == 3 && e.MinShanten == 3 {
					same3++
				}
				if !ce.Baotou && (e.MinShanten == 4 && ce.MinShanten == 3 || deep2 && ce.MinShanten == 2) {
					if ce.MinShanten == 3 {
						refined3++
					}
					return s.evalV1(v, b, &child, open, chi, wall)
				}
				return s.evalV1Core(v, b, &child, ce, open, chi, wall)
			}
			for d := range TileBai {
				if next[d] == 0 || d == i {
					continue
				}
				child := next
				child[d]--
				ce := EvaluateHand13(&child, open)
				better := ce.MinShanten < e.MinShanten || ce.Baotou || ce.MinBTShanten < e.MinBTShanten ||
					closed && (ce.QiduiShanten < e.QiduiShanten || !rank && s.Params.SameShantenImmDraw && ce.QiduiShanten == e.QiduiShanten && ce.Quads > e.Quads)
				if s.Params.EnableBranchWiseDrawImp {
					better = better || ce.StdShanten < e.StdShanten || ce.StdBTShanten < e.StdBTShanten ||
						closed && ce.QiduiBTShan < e.QiduiBTShan
				}
				if !better {
					continue
				}
				if rank {
					v0 := s.evalV0WithEval(v, b, &child, &ce, open, chi, wall)
					// V7's FP32-equivalent score ties retain the lower discard.
					if v0-vBest > 0x1p-20*math.Max(1, math.Abs(v0)) {
						dBest, vBest = Tile(d), v0
					}
				} else {
					best = math.Max(best, childValue(Tile(d), &ce))
				}
			}
			if dBest != NoTile {
				child := next
				child[dBest]--
				ce := EvaluateHand13(&child, open)
				best = math.Max(best, childValue(dBest, &ce))
			}
		}
		value += pt * best
		mass += pt
	}
	return value / mass, refined3, same3
}

func TestV8W2PassClock(t *testing.T) {
	totalSame := 0
	for _, tc := range []struct {
		id string
		sh int
	}{{"r1_b8_955", 3}, {"r2_b6_282", 3}, {"r4_b4_832", 4}, {"r6_b3_997", 4}} {
		v := v8WaveFixture(t, tc.id)
		open, chi := len(v.Melds[v.Seat]), CountChiMelds(v.Melds[v.Seat])
		if e := EvaluateHand13(&v.Hand, open); e.MinShanten != tc.sh {
			t.Fatal(tc.id, e)
		}
		for _, eFlag := range []bool{false, true} {
			p := V7SolverParams()
			p.EnableV1MeldAndPassAtSh3, p.EnableBranchWiseDrawImp, p.EnablePassV1AtSh2 = true, true, eFlag
			s := NewMathSolverWithParams(p)
			b := BuildBeliefWithParams(&v, &p)
			wall := v.LiveWall()
			want, refined, same := w2PassOracle(&v, &b, s, wall)
			totalSame += same
			got := s.evalImmediateDraw(&v, &b, &v.Hand, open, chi, wall, 0, 0, true)
			if tc.sh == 4 && refined == 0 || math.Abs(want-got) > 1e-10 {
				t.Errorf("%s E=%t refined=%d same=%d pass=%g want %g", tc.id, eFlag, refined, same, got, want)
			}
		}
	}
	if totalSame == 0 {
		t.Error("missing same-minimum sh3 improving child with branch progress")
	}
}

// Oracle for a single slow peng/chi option. Select twice by score then tile
// order, independently of the production insertion shortlist and suit context.
func w2MeldOracle(t *testing.T, s *MathSolver, v *GameView, b *TableBelief, opt [2]Tile, wall int) (float64, map[valueKey]bool) {
	t.Helper()
	open, chi := len(v.Melds[v.Seat])+1, CountChiMelds(v.Melds[v.Seat])
	isChi := opt[0] != opt[1]
	if isChi {
		chi++
	}
	h := v.Hand
	h[opt[0]]--
	h[opt[1]]--
	type candidate struct {
		key  valueKey
		e    Hand13Eval
		d    Tile
		v0   float64
		kept bool
	}
	var candidates []candidate
	p := s.Params
	sh3Keys := map[valueKey]bool{}
	for i := range TileBai {
		if h[i] == 0 {
			continue
		}
		child := h
		child[i]--
		ce := EvaluateHand13(&child, open)
		if ce.Baotou || ce.MinShanten < 2 {
			t.Fatalf("not a slow fixture: %+v", ce)
		}
		c := candidate{key: valueKey{child, open, chi, wall}, e: ce, d: Tile(i)}
		if ce.MinShanten == 3 {
			c.v0 = s.evalV0WithEval(v, b, &child, &ce, open, chi, wall)
			sh3Keys[c.key] = false
		}
		candidates = append(candidates, c)
	}
	for range 2 {
		bi := -1
		for i, c := range candidates {
			if c.e.MinShanten != 3 || c.kept {
				continue
			}
			if bi < 0 || c.v0-candidates[bi].v0 > 0x1p-20*math.Max(1, math.Abs(c.v0)) {
				bi = i
			}
		}
		if bi < 0 {
			break
		}
		candidates[bi].kept = true
		sh3Keys[candidates[bi].key] = true
	}
	best := math.Inf(-1)
	eCur := EvaluateHand13(&v.Hand, open-1)
	for _, c := range candidates {
		if c.e.MinShanten == 3 && !c.kept {
			continue
		}
		var value float64
		if c.kept || c.e.MinShanten == 2 && p.EnableV1MeldAtSh2 {
			value = s.evalV1(v, b, &c.key.hand, open, chi, wall)
		} else {
			value = s.evalV1Core(v, b, &c.key.hand, &c.e, open, chi, wall)
		}
		if isChi && chi == 2 {
			value -= .5 * float64(max(1, v.Config.BaseScore))
		}
		if s.EnableFeedingModel {
			if p.EnableMeldEvalConsistency && p.DynamicDefenseFeed {
				value -= b.FeedingPenaltyDynamic(v, c.d, s.postMeldDefMult(v, &c.e))
			} else {
				value -= b.FeedingPenalty(v, c.d)
			}
		}
		if v.Hand[TileBai] > 0 && (c.e.StdShanten < eCur.StdShanten || c.e.StdBTShanten < eCur.StdBTShanten) {
			if isChi {
				value += p.JokerChiBonus
			} else {
				value += p.JokerPengBonus
			}
		}
		best = math.Max(best, value)
	}
	return best, sh3Keys
}

func TestV8W2Top2PerOption(t *testing.T) {
	for _, id := range []string{"r1_b8_955", "r2_b6_282", "r4_b4_832", "r6_b3_997"} {
		v := v8WaveFixture(t, id)
		p := V7SolverParams()
		p.EnableV1MeldAndPassAtSh3 = true
		s := NewMathSolverWithParams(p)
		b := BuildBeliefWithParams(&v, &p)
		open, chi, wall := len(v.Melds[v.Seat]), CountChiMelds(v.Melds[v.Seat]), v.LiveWall()
		opts := LegalChiOptions(&v.Hand, v.LastDiscard)
		if v.Phase == "response_peng" {
			opts = [][2]Tile{{v.LastDiscard, v.LastDiscard}}
		}
		for _, opt := range opts {
			want, keys := w2MeldOracle(t, s, &v, &b, opt, wall)
			if len(keys) < 3 {
				t.Fatalf("%s: no meaningful shortlist, candidates=%d", id, len(keys))
			}
			s.cache = &decisionCache{v0: map[valueKey]float64{}, v1: map[valueKey]float64{}}
			if v.Phase == "response_chi" {
				_, got := s.bestChiOption(&v, &b, [][2]Tile{opt}, open, chi, wall, math.Inf(-1), true)
				if math.Abs(got-want) > 1e-10 {
					t.Errorf("%s %v: chi=%g want %g", id, opt, got, want)
				}
			} else {
				pass := s.pengPassValue(&v, &b, open, chi, wall, 0, 0, false, true)
				// No competing chi or gang in these honors pairs: probe either side
				// of the true raw option value without adding a production test hook.
				for _, delta := range []float64{-.000001, +.000001} {
					s.Params.PengCallMargin = want - pass + delta
					got := s.decideResponsePeng(&v, &b)
					if (got.Kind == ActPeng) != (delta < 0) {
						t.Errorf("%s %+v at raw-value margin%+g", id, got, delta)
					}
				}
			}
			for key, kept := range keys {
				if _, ok := s.cache.v1[key]; ok != kept {
					t.Errorf("%s %v: refined=%t want %t at wall=%d", id, opt, ok, kept, key.wall)
				}
			}
			s.cache = nil
		}
	}
}

func TestV8W2PrerequisitesAndHorizon(t *testing.T) {
	for _, id := range []string{"r1_b8_955", "r6_b3_997"} {
		v := v8WaveFixture(t, id)
		open, chi := len(v.Melds[v.Seat]), CountChiMelds(v.Melds[v.Seat])
		for _, gates := range [][2]bool{{false, true}, {true, false}} {
			p := V7SolverParams()
			p.EnableV1MeldDecision, p.EnableV1Shanten3 = gates[0], gates[1]
			off := NewMathSolverWithParams(p)
			p.EnableV1MeldAndPassAtSh3 = true
			on := NewMathSolverWithParams(p)
			b := BuildBeliefWithParams(&v, &p)
			for _, s := range []*MathSolver{off, on} {
				s.Params.EnablePassV1AtSh2 = true
			}
			imm := func(s *MathSolver) float64 {
				return s.evalImmediateDraw(&v, &b, &v.Hand, open, chi, v.LiveWall(), 0, 0, gates[0])
			}
			if a, z := imm(off), imm(on); a != z || off.Decide(&v) != on.Decide(&v) {
				t.Errorf("%s gates=%v pass %g/%g or decision differed", id, gates, a, z)
			}
		}
		p := V7SolverParams()
		off := NewMathSolverWithParams(p)
		p.EnableV1MeldAndPassAtSh3 = true
		on := NewMathSolverWithParams(p)
		for _, wall := range []int{0, 1, 4, 5, 7, 8} {
			v.WallRemaining = DeadWallTiles + wall
			b := BuildBeliefWithParams(&v, &p)
			rem, want := wall-1, b.DrawValue
			if rem >= 0 && rem < 4 {
				want = b.EndgameLoss(&v, rem, false)
			} else if rem >= 4 {
				surv, loss := b.turnRisk(rem, -1, false)
				want = surv*b.EndgameLoss(&v, rem-4, false) - loss
			}
			got := on.evalImmediateDraw(&v, &b, &v.Hand, open, chi, wall, 0, 0, true)
			if math.Abs(got-want) > 1e-10 || (wall < 8 && on.Decide(&v) != off.Decide(&v)) {
				t.Errorf("%s wall=%d pass=%g want terminal %g, or finite-wall decision changed", id, wall, got, want)
			}
		}
	}
}

func TestV8W2MeldTies(t *testing.T) {
	v := v8WaveFixture(t, "r1_b8_955")
	p := V7SolverParams()
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	h := v.Hand
	h[v.LastDiscard] -= 2
	ctx := NewHandSuitCtx(&h)
	// A terminal V0 is an exact tie across all slow children. Test the
	// ordering primitive directly; actual terminal responses are never pruned.
	mask := s.w2MeldSkip(&v, &b, &h, &ctx, 1, 0, 0)
	count := 0
	for d := range TileBai {
		if h[d] == 0 {
			continue
		}
		child := h
		child[d]--
		ce := EvaluateHand13(&child, 1)
		switch {
		case ce.Baotou || ce.MinShanten != 3:
			if mask&(1<<d) != 0 {
				t.Fatal("other depth pruned", d, ce)
			}
		default:
			count++
			if skipped := mask&(1<<d) != 0; skipped != (count > 2) {
				t.Fatalf("tie at tile %d candidate %d skipped=%t", d, count, skipped)
			}
		}
	}
	if count < 3 {
		t.Fatal("no top-two tie", count)
	}
}

func TestV8W2SecondChiOptions(t *testing.T) {
	v := v8WaveFixture(t, "r6_b3_997")
	// Open an existing sequence, enable two ways to take 8b, and leave both
	// second-chi options with more than two three-away discards.
	meld := Meld{Kind: MeldChi, Len: 3, FromSeat: int8(v.LastDiscardSeat), Tiles: [4]Tile{mustTile(t, "6w"), mustTile(t, "7w"), mustTile(t, "8w"), NoTile}}
	for _, d := range meld.Tiles[:3] {
		v.Hand[d]--
	}
	v.Melds[v.Seat] = append(v.Melds[v.Seat], meld)
	v.Hand[mustTile(t, "1w")]--
	v.Hand[mustTile(t, "6b")]++
	v.Hand[mustTile(t, "4b")]--
	v.Hand[TileEast]++
	p := V7SolverParams()
	p.EnableV1MeldAndPassAtSh3 = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	originalHand, originalRem, originalWall := v.Hand, b.Rem, b.WallProb
	opts := LegalChiOptions(&v.Hand, v.LastDiscard)
	if len(opts) != 2 {
		t.Fatal(opts)
	}
	best := math.Inf(-1)
	var bestOpt [2]Tile
	allKeys := map[valueKey]bool{}
	for _, opt := range opts {
		want, keys := w2MeldOracle(t, s, &v, &b, opt, v.LiveWall())
		if len(keys) < 3 {
			t.Fatalf("%v sh3=%d", opt, len(keys))
		}
		if _, got := s.bestChiOption(&v, &b, [][2]Tile{opt}, 1, 1, v.LiveWall(), math.Inf(-1), true); math.Abs(got-want) > 1e-10 {
			t.Fatalf("%v value=%g want %g", opt, got, want)
		}
		for k, keep := range keys {
			allKeys[k] = allKeys[k] || keep
		}
		if want > best {
			best, bestOpt = want, opt
		}
	}
	s.cache = &decisionCache{v0: map[valueKey]float64{}, v1: map[valueKey]float64{}}
	act, val := s.bestChiOption(&v, &b, opts, 1, 1, v.LiveWall(), math.Inf(-1), true)
	if act.ChiTiles != bestOpt || math.Abs(val-best) > 1e-10 {
		t.Fatalf("combined %+v %g; want %v %g", act, val, bestOpt, best)
	}
	for key, want := range allKeys {
		if _, ok := s.cache.v1[key]; ok != want {
			t.Errorf("per-option selection conflated: refined=%t want %t", ok, want)
		}
	}
	if v.Hand != originalHand || b.Rem != originalRem || b.WallProb != originalWall {
		t.Fatal("hypothetical claim changed the observable response state")
	}
}
