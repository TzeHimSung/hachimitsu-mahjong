package mathai

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestV8GangReplayBranches(t *testing.T) {
	for _, tc := range []struct {
		id   string
		kind ActionKind
		opt  [2]Tile
	}{
		{"r8_1303", ActChi, [2]Tile{mustTile(t, "3b"), mustTile(t, "4b")}},
		{"r40_598", ActPeng, [2]Tile{}},
		{"r1_25", ActMingGang, [2]Tile{}},
		{"r1_269", ActMingGang, [2]Tile{}},
	} {
		t.Run(tc.id, func(t *testing.T) {
			v := v8Fixture(t, tc.id)
			original := v8Fixture(t, tc.id)
			// Expose an unused backing-array slot: speculative append must not overwrite it.
			own := make([]Meld, len(v.Melds[v.Seat])+1)
			copy(own, v.Melds[v.Seat])
			sentinel := Meld{Kind: MeldAnGang, Len: 4}
			own[len(own)-1] = sentinel
			if len(own) > 1 {
				v.Melds[v.Seat] = own[:len(own)-1]
			}
			for _, mode := range []string{"frozen", "B", "C1", "C2", "C1+C2", "both"} {
				p := V7SolverParams()
				p.EnableResponsePostMeldGang = mode == "B" || mode == "both"
				p.EnableFreeMingGang = mode == "C1" || mode == "C1+C2" || mode == "both"
				p.EnableExactGangEval = mode == "C2" || mode == "C1+C2" || mode == "both"
				a := NewMathSolverWithParams(p).Decide(&v)
				want := ActPass
				if tc.id == "r1_25" && p.EnableFreeMingGang || tc.id == "r1_269" && p.EnableExactGangEval ||
					(tc.id == "r8_1303" || tc.id == "r40_598") && p.EnableResponsePostMeldGang {
					want = tc.kind
				}
				if a.Kind != want || a.Kind == ActChi && a.ChiTiles != tc.opt {
					t.Fatalf("%s: got %+v, want %v %v", mode, a, want, tc.opt)
				}
				if !reflect.DeepEqual(original, v) || own[len(own)-1] != sentinel {
					t.Fatalf("%s modified the public response view or its spare meld capacity", mode)
				}
			}
		})
	}
}

func TestV8GangPostClaimBeliefAndPayoff(t *testing.T) {
	v := v8Fixture(t, "r8_1303")
	p := V7SolverParams()
	p.EnableResponsePostMeldGang = true
	s := NewMathSolverWithParams(p)
	c0, c1, g := mustTile(t, "3b"), mustTile(t, "4b"), mustTile(t, "2b")
	h := v.Hand
	h[c0]--
	h[c1]--
	for _, own := range []bool{false, true} {
		v.CatchPlay = own
		v.GodDiscarderSeat = -1
		if own {
			v.GodDiscarderSeat = v.Seat
		}
		v.ChainCount, v.ChainPiao = 2, 1
		for _, ycbk := range []bool{false, true} {
			v.Config.YouCaiBiKao = ycbk
			post, ok := postMeldView(&v, &h, MeldChi, c0, c1, false, v.LastDiscardSeat)
			if !ok {
				t.Fatal("missing R8 claim")
			}
			if post.Hand != h || post.Phase != "draw" || post.DrawnTile != NoTile || post.LastDiscard != NoTile || post.LastDiscardSeat != -1 ||
				len(post.Discards[v.LastDiscardSeat])+1 != len(v.Discards[v.LastDiscardSeat]) ||
				len(post.Melds[post.Seat]) != 3 || post.Melds[post.Seat][2].Tiles != [4]Tile{c0, v.LastDiscard, c1, NoTile} {
				t.Fatalf("not the post-claim discard turn: %+v", post)
			}
			if own && (post.ChainCount != 2 || post.ChainPiao != 1) || !own && (post.ChainCount != 0 || post.ChainPiao != 0) {
				t.Fatalf("own circle %t: wrong chain %d/%d", own, post.ChainCount, post.ChainPiao)
			}
			before, after := BuildBeliefWithParams(&v, &p), BuildBeliefWithParams(&post, &p)
			if before.Rem != after.Rem || before.WallProb == after.WallProb {
				t.Fatal("claim must conserve physical stock, not Bayesian river probabilities")
			}
			got := s.responsePostMeldGang(&v, &before, &h, MeldChi, c0, c1, false, 0)
			want := s.evalGangEV(&post, &after, g, false)
			if math.Abs(got-want) > 1e-9 || math.IsInf(got, 0) {
				t.Fatalf("post-claim value %f != actual successor %f", got, want)
			}
			hGang := h
			hGang[g]--
			for draw, n := range after.Rem {
				if n == 0 {
					continue
				}
				win := EvaluateHu(&hGang, Tile(draw), 3, post.ChainCount+1, post.ChainPiao, v.Config)
				if !win.CanHu || win.Fan < 4<<post.ChainCount || WinPayoffs(v.Seat, v.Dealer, win.Fan, 1)[v.Seat] < 40<<post.ChainCount {
					t.Fatalf("replacement %v own circle %t YCBK %t: %+v", Tile(draw), own, ycbk, win)
				}
			}
		}
	}
	// No current river tile: never pop an unrelated earlier discard.
	from := v.LastDiscardSeat
	v.Discards[from] = v.Discards[from][:len(v.Discards[from])-1]
	if _, ok := postMeldView(&v, &h, MeldChi, c0, c1, false, v.LastDiscardSeat); ok {
		t.Fatal("missing claim was manufactured when its tail did not match")
	}
}

func TestV8GangLegalityAndQuota(t *testing.T) {
	v := v8Fixture(t, "r1_25")
	p := V7SolverParams()
	p.EnableResponsePostMeldGang, p.EnableFreeMingGang = true, true
	s := NewMathSolverWithParams(p)
	unknown := v
	unknown.CatchPlay, unknown.GodDiscarderSeat = true, -1
	unknownBelief := BuildBeliefWithParams(&unknown, &p)
	unknownEval := s.evalHand(&unknown.Hand, len(unknown.Melds[unknown.Seat]))
	if !math.IsInf(s.mingGangEV(&unknown, &unknownBelief, &unknownEval), -1) {
		t.Fatal("cannot unlock an unready ming-gang without evidence the seat is unrestricted")
	}
	h := v.Hand
	h[v.LastDiscard] -= 2
	b := BuildBeliefWithParams(&v, &p)
	if q := s.responsePostMeldGang(&v, &b, &h, MeldPeng, v.LastDiscard, v.LastDiscard, false, 0); !math.IsInf(q, -1) {
		t.Fatalf("fresh same-target peng cannot be priced as a distinct bu-gang: %f", q)
	}
	v = v8Fixture(t, "r8_1303")
	c0, c1 := mustTile(t, "3b"), mustTile(t, "4b")
	h = v.Hand
	h[c0]--
	h[c1]--
	for _, block := range []string{"no live wall", "other circle", "unknown circle owner", "no post-meld gang", "no gang chain", "B off"} {
		fork, solver := v, *s
		switch block {
		case "unknown circle owner":
			fork.CatchPlay, fork.GodDiscarderSeat = true, -1
		case "no live wall":
			fork.WallRemaining = DeadWallTiles
		case "other circle":
			fork.CatchPlay, fork.GodDiscarderSeat = true, (fork.Seat+1)%4
		case "no post-meld gang":
			solver.Params.EnablePostMeldGang = false
		case "no gang chain":
			solver.EnableGangChain = false
		case "B off":
			solver.Params.EnableResponsePostMeldGang = false
		}
		root := BuildBeliefWithParams(&fork, &solver.Params)
		if q := solver.responsePostMeldGang(&fork, &root, &h, MeldChi, c0, c1, false, 0); !math.IsInf(q, -1) {
			t.Fatalf("%s: finite post-claim value %f", block, q)
		}
	}
	b = BuildBeliefWithParams(&v, &p)
	if a, q := s.responsePostMeldGang(&v, &b, &h, MeldChi, c0, c1, false, 0), s.responsePostMeldGang(&v, &b, &h, MeldChi, c0, c1, false, 3); a != q {
		t.Fatal("baotou post-gang shape charged a second-chi penalty")
	}
	// One chi already used; the new chi leaves a concealed quad and, after
	// declaring that quad, a distant standard hand. Charge exactly one quota cost.
	v.Melds[v.Seat] = []Meld{{Kind: MeldChi, Tiles: [4]Tile{0, 1, 2, NoTile}, Len: 3, FromSeat: 2}}
	v.Hand = mustHand(t, strings.Fields("3b 4b 8w 8w 8w 8w 2w 7t 1b 9b"))
	h = v.Hand
	h[c0]--
	h[c1]--
	afterGang := h
	afterGang[mustTile(t, "8w")] -= 4
	if sh := s.evalHand(&afterGang, 3).MinShanten; sh < 2 {
		t.Fatalf("not distant: %d", sh)
	}
	b = BuildBeliefWithParams(&v, &p)
	raw := s.responsePostMeldGang(&v, &b, &h, MeldChi, c0, c1, false, 0)
	net := s.responsePostMeldGang(&v, &b, &h, MeldChi, c0, c1, false, 2)
	if math.IsInf(raw, 0) || math.Abs(raw-net-2) > 1e-9 {
		t.Fatalf("post-gang chi quota charged %f instead of 2", raw-net)
	}
}

func TestV8GangChiSiblingsAndActualDraw(t *testing.T) {
	// On 5b, 3b+4b breaks the quad; only 4b+6b preserves a zero-risk an-gang.
	v := GameView{Seat: 0, Dealer: 1, Phase: "response_chi", LastDiscardSeat: 3, DrawnTile: NoTile,
		WallRemaining: 54, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	v.LastDiscard = mustTile(t, "5b")
	v.Discards[3] = []Tile{v.LastDiscard}
	v.Hand = mustHand(t, strings.Fields("3b 3b 3b 3b 4b 6b 1t 2t 3t 白"))
	v.Melds[0] = []Meld{{Kind: MeldPeng, Tiles: [4]Tile{27, 27, 27, NoTile}, Len: 3, FromSeat: 2}}
	p := V7SolverParams()
	p.EnableResponsePostMeldGang = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	opts := LegalChiOptions(&v.Hand, v.LastDiscard)
	if len(opts) != 2 {
		t.Fatal("need two chi paths")
	}
	want := [2]Tile{mustTile(t, "4b"), mustTile(t, "6b")}
	a, raw := s.bestChiOption(&v, &b, opts, 1, 0, v.LiveWall(), math.Inf(-1), true)
	opts[0], opts[1] = opts[1], opts[0]
	reverse, revVal := s.bestChiOption(&v, &b, opts, 1, 0, v.LiveWall(), math.Inf(-1), true)
	if a.Kind != ActChi || a.ChiTiles != want || a != reverse || raw != revVal || raw < 40 {
		t.Fatalf("chi ranking depends on sibling mutation: %+v / %+v %.8f / %.8f", a, reverse, raw, revVal)
	}
	h := v.Hand
	h[want[0]]--
	h[want[1]]--
	post, ok := postMeldView(&v, &h, MeldChi, want[0], want[1], false, v.LastDiscardSeat)
	if !ok {
		t.Fatal("missing chi claim")
	}
	if a := s.Decide(&post); a.Kind != ActAnGang || a.Tile != mustTile(t, "3b") {
		t.Fatalf("actual discard turn cannot realize priced action: %+v", a)
	}
}

func TestV8GangClaimSourceProof(t *testing.T) {
	p := V7SolverParams()
	p.EnableResponsePostMeldGang = true
	s := NewMathSolverWithParams(p)
	for _, id := range []string{"r8_1303", "r40_598"} {
		for _, proof := range []string{"explicit", "unique", "explicit breaks tie", "ambiguous", "absent", "conflicting", "self", "wrong chi direction", "invalid source"} {
			v := v8Fixture(t, id)
			from := v.LastDiscardSeat
			other := (from + 1) % 4
			if other == v.Seat {
				other = (other + 1) % 4
			}
			kind, c0, c1 := MeldPeng, v.LastDiscard, v.LastDiscard
			if v.Phase == "response_chi" {
				kind, c0, c1 = MeldChi, mustTile(t, "3b"), mustTile(t, "4b")
			}
			ok := proof == "explicit" || proof == "unique" || proof == "explicit breaks tie" ||
				proof == "ambiguous" && v.Phase == "response_chi"
			switch proof {
			case "unique":
				v.LastDiscardSeat = -1
			case "explicit breaks tie", "ambiguous":
				v.Discards[other] = append(v.Discards[other], v.LastDiscard)
				if proof == "ambiguous" {
					v.LastDiscardSeat = -1
				}
			case "absent":
				v.Discards[from] = v.Discards[from][:len(v.Discards[from])-1]
				v.LastDiscardSeat = -1
			case "conflicting":
				v.LastDiscardSeat = other
			case "self":
				v.LastDiscardSeat = v.Seat
			case "invalid source":
				v.LastDiscardSeat = 4
			case "wrong chi direction":
				if kind != MeldChi {
					continue
				}
				v.Discards[other] = append(v.Discards[other], v.LastDiscard)
				v.Discards[from] = v.Discards[from][:len(v.Discards[from])-1]
				v.LastDiscardSeat = other
			}
			h := v.Hand
			h[c0]--
			h[c1]--
			b := BuildBeliefWithParams(&v, &p)
			claim := s.responsePostMeldGang(&v, &b, &h, kind, c0, c1, false, 0)
			if ok == math.IsInf(claim, -1) {
				t.Fatalf("%s %s successor got %f, eligible=%t", id, proof, claim, ok)
			}
			if ok {
				post, valid := postMeldView(&v, &h, kind, c0, c1, false, v.LastDiscardSeat)
				before := BuildBeliefWithParams(&v, &p)
				after := BuildBeliefWithParams(&post, &p)
				if !valid || before.Rem != after.Rem || post.Melds[v.Seat][len(post.Melds[v.Seat])-1].FromSeat != int8(from) ||
					len(post.Discards[from])+1 != len(v.Discards[from]) {
					t.Fatalf("%s %s source or inventory corrupted", id, proof)
				}
			}
			if id == "r8_1303" && proof == "ambiguous" {
				if a := s.Decide(&v); a.Kind != ActChi || a.ChiTiles != [2]Tile{c0, c1} {
					t.Fatalf("actual chi phase lost its upstream source: %+v", a)
				}
				v.Phase = "response_peng"
				if price := s.responsePostMeldGang(&v, &b, &h, kind, c0, c1, false, 0); !math.IsInf(price, -1) {
					t.Fatalf("H6 hypothetical chi treated an ambiguous source as proved: %f", price)
				}
			}
		}
	}
}

func v8GangColdWire(v GameView) WireSnapshot {
	snap := WireSnapshot{Seat: v.Seat, Dealer: v.Dealer, RoundNo: v.RoundNo, Phase: v.Phase, RespondingSeats: []int{v.Seat},
		LastDiscard: v.LastDiscard.String(), WallRemaining: &v.WallRemaining, Scores: v.Scores[:], Discards: make([][]string, 4), Melds: make([][]WireMeld, 4)}
	for i, n := range v.Hand {
		for range n {
			snap.MyHand = append(snap.MyHand, Tile(i).String())
		}
	}
	for i := range 4 {
		for _, d := range v.Discards[i] {
			snap.Discards[i] = append(snap.Discards[i], d.String())
		}
		for _, m := range v.Melds[i] {
			wm := WireMeld{Kind: m.Kind.String(), FromSeat: int(m.FromSeat)}
			for _, tt := range m.Tiles[:m.Len] {
				wm.Tiles = append(wm.Tiles, tt.String())
			}
			snap.Melds[i] = append(snap.Melds[i], wm)
		}
	}
	return snap
}

func TestV8GangColdWireSourceNotPassTiming(t *testing.T) {
	for _, name := range []string{"b", "w3", "both"} {
		t.Run(name, func(t *testing.T) {
			p := V7SolverParams()
			p.EnableResponsePostMeldGang = name != "w3"
			p.EnableBaotouPostMeldGang = name != "b"
			testGangColdWire(t, p)
		})
	}
}

func testGangColdWire(t *testing.T, p SolverParams) {
	t.Helper()
	v := v8Fixture(t, "r40_598")
	s := NewMathSolverWithParams(p)
	snap := v8GangColdWire(v)
	if a, err := s.DecideWire(snap, v.Config); err != nil || a.Action != "peng" {
		t.Fatalf("cold unique source: %+v, %v", a, err)
	}
	// The live table worker can estimate a nonnegative source for legacy pass
	// timing. An estimate is not proof when two equally plausible tails match.
	snap.Discards[2] = append(snap.Discards[2], snap.LastDiscard)
	est, _, err := snap.DecisionView(v.Config)
	if err != nil {
		t.Fatal(err)
	}
	est.LastDiscardSeat = v.LastDiscardSeat
	off := p
	off.EnableResponsePostMeldGang, off.EnableBaotouPostMeldGang = false, false
	control := NewMathSolverWithParams(off).Decide(&est)
	if got := s.DecideWithPengEvidence(&est, nil, snap.Discards); got != control || got.Kind == ActPeng {
		t.Fatalf("ambiguous wire credited a speculative gang: got %+v frozen %+v", got, control)
	}
	v = v8Fixture(t, "r8_1303")
	snap = v8GangColdWire(v)
	other := (v.Seat + 1) % 4
	snap.Discards[other] = append(snap.Discards[other], snap.LastDiscard)
	if a, err := s.DecideWire(snap, v.Config); err != nil || a.Action != "chi" || !reflect.DeepEqual(a.Tiles, []string{"3b", "4b"}) {
		t.Fatalf("real chi window with two matching river ends: %+v, %v", a, err)
	}
	snap.LastDiscardSeat = &other
	if a, err := s.DecideWire(snap, v.Config); err != nil || a.Action != "pass" {
		t.Fatalf("stated source contradicts chi phase: %+v, %v", a, err)
	}
	snap.LastDiscardSeat = nil
	snap.Discards[v.LastDiscardSeat] = nil
	if a, err := s.DecideWire(snap, v.Config); err != nil || a.Action != "pass" {
		t.Fatalf("missing upstream tile: %+v, %v", a, err)
	}
}

// Independent replacement oracle for non-baotou hands. No standalone gang
// payout, opponent survival step, or response call margin belongs in this EV.
func v8PlainMingOracle(s *MathSolver, v *GameView, b *TableBelief, deep bool) float64 {
	h := v.Hand
	h[v.LastDiscard] -= 3
	om := len(v.Melds[v.Seat]) + 1
	chi := CountChiMelds(v.Melds[v.Seat])
	var sum, mass float64
	for t, pt := range b.WallProb {
		if pt == 0 || h[t] == 4 {
			continue
		}
		hr := EvaluateHu(&h, Tile(t), om, 1, 0, v.Config)
		val := math.Inf(-1)
		if hr.CanHu {
			val = b.WinUtility(v, hr.Fan)
		}
		if !hr.CanHu || hr.Fan <= 2 {
			h14 := h
			h14[t]++
			ev := 0.0
			if deep {
				ev = s.bestDiscardV1Core(v, b, &h14, om, chi, v.LiveWall()-1)
			} else {
				ev = s.bestDiscardV0(v, b, &h14, om, chi, v.LiveWall()-1)
			}
			val = math.Max(val, ev)
		}
		sum += pt * val
		mass += pt
	}
	return sum / mass
}

func TestV8GangMingDepthCostAndQidui(t *testing.T) {
	for _, tc := range []struct {
		hand string
		sh   int
	}{
		{"", 2}, // R1: nonready C1 value; C2 must not open this candidate or change its charge.
		{"", 0}, // R1 b7r2 #269: already legal in V7; C2 alone changes Pass to Ming.
		{"1w 1w 1w 2w 3w 4w 4b 5b 7b 6t 7t 9w 9w", 1},
	} {
		v := v8Fixture(t, "r1_25")
		if tc.sh == 0 {
			v = v8Fixture(t, "r1_269")
		}
		if tc.hand != "" {
			v.Hand = mustHand(t, strings.Fields(tc.hand))
			v.LastDiscard = mustTile(t, "1w")
			v.Discards[v.LastDiscardSeat] = []Tile{v.LastDiscard}
		}
		v.Config.BaseScore = 3
		h := v.Hand
		h[v.LastDiscard] -= 3
		e := EvaluateHand13(&h, len(v.Melds[v.Seat])+1)
		if e.Baotou || e.MinShanten != tc.sh {
			t.Fatalf("bad sh%d witness: %+v", tc.sh, e)
		}
		var shallow, deep float64
		for _, c1 := range []bool{false, true} {
			for _, c2 := range []bool{false, true} {
				p := V7SolverParams()
				p.EnableFreeMingGang, p.EnableExactGangEval = c1, c2
				s := NewMathSolverWithParams(p)
				b := BuildBeliefWithParams(&v, &p)
				cur := s.evalHand(&v.Hand, len(v.Melds[v.Seat]))
				got := s.mingGangEV(&v, &b, &cur)
				if !c1 && tc.sh > 0 {
					if !math.IsInf(got, -1) {
						t.Fatalf("C2=%t unlocked sh%d", c2, tc.sh)
					}
					continue
				}
				want := v8PlainMingOracle(s, &v, &b, c2 && tc.sh <= 1)
				if tc.sh > 0 {
					want -= 0.15 * 3
				}
				if math.IsInf(got, 0) || math.Abs(got-want) > 1e-8 {
					t.Fatalf("sh%d C1/C2=%t/%t got %.9f, oracle %.9f", tc.sh, c1, c2, got, want)
				}
				if c2 {
					deep = got
				} else {
					shallow = got
				}
			}
		}
		if tc.sh <= 1 && math.Abs(shallow-deep) < 1e-6 {
			t.Fatalf("sh%d witness cannot distinguish V1Core from V0", tc.sh)
		}
	}
	v := v8Fixture(t, "r1_25")
	v.LastDiscard = mustTile(t, "1w")
	v.Discards[v.LastDiscardSeat] = []Tile{v.LastDiscard}
	v.Hand = mustHand(t, strings.Fields("1w 1w 1w 5w 5w 9w 9w 4b 4b 7t 3t 8b 6b"))
	p := V7SolverParams()
	p.EnableFreeMingGang = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	cur := s.evalHand(&v.Hand, 0)
	if cur.QiduiShanten != 2 {
		t.Fatalf("bad seven-pairs witness %+v", cur)
	}
	if q := s.mingGangEV(&v, &b, &cur); !math.IsInf(q, -1) {
		t.Fatalf("destroyed live seven pairs: %f", q)
	}
	s.EnableQiduiDP = false
	if q := s.mingGangEV(&v, &b, &cur); math.IsInf(q, -1) {
		t.Fatal("disabled Qidui DP still vetoed ming-gang")
	}
}

func TestV8GangMingPiaoStock(t *testing.T) {
	v := GameView{Seat: 1, Dealer: 0, Phase: "response_peng", LastDiscardSeat: 0, DrawnTile: NoTile,
		WallRemaining: 49, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	v.Hand = mustHand(t, strings.Fields("3w 3w 3w 白"))
	v.LastDiscard = mustTile(t, "3w")
	v.Discards[0] = []Tile{TileBai, TileBai, v.LastDiscard}
	for _, name := range []string{"4w", "7b", "1t"} {
		g := mustTile(t, name)
		v.Melds[v.Seat] = append(v.Melds[v.Seat], Meld{Kind: MeldPeng, Tiles: [4]Tile{g, g, g, NoTile}, Len: 3, FromSeat: 2})
	}
	p := V7SolverParams()
	p.EnableExactPiaoStock = true
	p.EnableFreeMingGang = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	if b.Rem[TileBai] != 1 {
		t.Fatal("need exactly one unseen white")
	}
	// Controlled draw distribution and no competing risk: a white replacement
	// is the last unseen white. It may piao once, never again.
	b.WallProb = [34]float64{}
	b.WallProb[TileBai], b.WallProb[mustTile(t, "9b")] = 0.5, 0.5
	b.SurvFrozen, b.OppLossFrozen = 1, 0
	cur := s.evalHand(&v.Hand, 3)
	plain, piao := b.WinUtility(&v, 4), b.WinUtility(&v, 8)
	price := func() float64 { return s.mingGangEV(&v, &b, &cur) }
	if got := price(); math.Abs(got-(plain+piao)/2) > 1e-9 {
		t.Fatalf("last white: %f, want %f", got, (plain+piao)/2)
	}
	s.Params.EnableExactPiaoStock = false
	if got := price(); got <= (plain+piao)/2 {
		t.Fatalf("did not distinguish replacement-white depletion: %f", got)
	}
	s.Params.EnableExactPiaoStock = true
	v.WallRemaining = DeadWallTiles + 4
	if got := price(); math.Abs(got-plain) > 1e-9 {
		t.Fatalf("last three live tiles after replacement cannot fund a piao: %f", got)
	}
	v.WallRemaining = 49
	s.Params.EnableFreeMingGang = false
	s.Params.EnableExactGangEval = true
	if got := price(); math.Abs(got-plain) > 1e-9 {
		t.Fatalf("C2 alone changed frozen baotou payout: %f", got)
	}
}
