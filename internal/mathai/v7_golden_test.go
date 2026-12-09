package mathai

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

type freezePlayer struct {
	s      *MathSolver
	digest hash.Hash
}

func (p freezePlayer) Name() string { return "freeze" }
func (p freezePlayer) Decide(v *GameView) Action {
	a := p.s.Decide(v)
	p.digest.Write([]byte{byte(a.Kind), byte(a.Tile), byte(a.ChiTiles[0]), byte(a.ChiTiles[1])})
	return a
}

func checkFrozenActionStream(t *testing.T, solver *MathSolver, want string) {
	t.Helper()
	p := freezePlayer{solver, sha256.New()}
	for _, seed := range []uint64{97401, 97402} {
		NewSimulator(DefaultRuleConfig()).PlayMatch([4]Player{p, p, p, p}, seed)
	}
	if got := fmt.Sprintf("%x", p.digest.Sum(nil)); got != want {
		t.Fatalf("frozen stream: %s != %s", got, want)
	}
}

func TestV7FrozenActionStreams(t *testing.T) {
	for i, tc := range []struct {
		p    SolverParams
		want string
	}{
		{V2SolverParams(), "76410272f57349c0741b3092cb09d0195f440603985af55028a793110e83d896"},
		{V3SolverParams(), "3f63b22c13ba03498c45af965e06d0e45e26450be6c3472f37d2b3d61f53841f"},
		{V4SolverParams(), "f1cd2b3fde948a73372fe0cd03b496377fc03f0af2fcc955f0c39c760a356172"},
		{V5SolverParams(), "545c392c12db076050e25507feecba67cb53e1a1aa013c86530de7ec367a7954"},
		{V6SolverParams(), "8c75524a3268195c36da214099240a96a53362d7140dd62ac09300962583766f"},
		{V7SolverParams(), "165366a58216688403f7d333942691270601624c0255207a2c6e83676f654dc5"},
	} {
		t.Run(fmt.Sprintf("V%d", i+2), func(t *testing.T) {
			t.Parallel()
			checkFrozenActionStream(t, NewMathSolverWithParams(tc.p), tc.want)
		})
	}
}

func TestV8ProductionActionStream(t *testing.T) {
	live := NewFullMathSolver()
	if live.Params != V8SolverParams() || *live != *NewV8MathSolver() {
		t.Fatal("the live and named V8 solvers differ")
	}
	// Recorded from v8_cand before switching NewFullMathSolver off V7.
	checkFrozenActionStream(t, live, "63ff5c06409c6d277c806fb5bfab40c31b4c1b8e78be6bafcd4a73d792d87468")
}

func TestV7PostMeldGolden(t *testing.T) {
	var cases []struct {
		Source, Gang, Kind, Replacement string
		Snapshot                        WireSnapshot
		Fan                             int
		Scores                          [4]int
	}
	raw, err := os.ReadFile("testdata/v7_postmeld.json")
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	p := V6SolverParams()
	p.EnablePostMeldGang = true
	s := NewMathSolverWithParams(p)
	for _, c := range cases {
		t.Run(c.Source, func(t *testing.T) {
			cfg := DefaultRuleConfig()
			a, err := s.DecideWire(c.Snapshot, cfg)
			if err != nil || a.Action != "gang" || a.Tile != c.Gang {
				t.Fatalf("live post-meld: %+v err=%v", a, err)
			}
			h := mustHand(t, c.Snapshot.MyHand)
			g := mustTile(t, c.Gang)
			om := len(c.Snapshot.Melds[c.Snapshot.Seat])
			if c.Kind == "bu" {
				h[g]--
			} else {
				h[g] -= 4
				om++
			}
			r := EvaluateHu(&h, mustTile(t, c.Replacement), om, 1, 0, cfg)
			if !r.CanHu || !r.BranchBaotou || r.Fan != c.Fan || WinPayoffs(c.Snapshot.Seat, c.Snapshot.Dealer, r.Fan, 1) != c.Scores {
				t.Fatalf("settlement %+v", r)
			}
			w := DeadWallTiles
			c.Snapshot.WallRemaining = &w
			a, err = s.DecideWire(c.Snapshot, cfg)
			if err != nil || a.Action == "gang" {
				t.Fatalf("no replacement at dead wall: %+v", a)
			}
		})
	}
}

func TestV7DealerAndCompetingRisk(t *testing.T) {
	for _, value := range []float64{0, .78} {
		for s := range 4 {
			for _, round := range []int{1, 7, 8} {
				v := GameView{Seat: s, Dealer: 2, RoundNo: round, TotalRounds: 8, WallRemaining: 40, Config: DefaultRuleConfig(), GodDiscarderSeat: -1}
				p := V6SolverParams()
				p.UseExactDealerPotential = true
				p.ExactDealerPotentialVal = value
				p.EnableExactCompetingRisk = true
				p.EnableNonHomogeneousHazard = true
				b := BuildBeliefWithParams(&v, &p)
				bonus := value
				if round == 8 {
					bonus = 0
				}
				if math.Abs(b.WinUtility(&v, 1)-(b.WinMult+bonus)) > 1e-10 || b.DrawValue != map[bool]float64{true: bonus}[s == v.Dealer] {
					t.Fatalf("seat%d round%d B=%g draw=%g", s, round, b.DealerKeepBonus, b.DrawValue)
				}
				for _, frozen := range []bool{false, true} {
					surv, loss := 1., 0.
					for i := 1; i < 4; i++ {
						o := (s + i) % 4
						lam := b.OppLambda[o]
						if frozen {
							lam = b.OppFrozenLambda[o]
						}
						loss += surv * lam * b.LossMult[o] * b.OppExpFan[o]
						surv *= 1 - lam
					}
					a, z := b.OppLossTurn, b.SurvTurn
					if frozen {
						a, z = b.OppLossFrozen, b.SurvFrozen
					}
					if math.Abs(a-loss) > 1e-12 || math.Abs(z-surv) > 1e-12 {
						t.Fatalf("ordered risks got %g/%g want %g/%g", a, z, loss, surv)
					}
					if math.Abs(b.EndgameLoss(&v, 3, frozen)-(surv*b.DrawValue-loss)) > 1e-12 {
						t.Fatal("tail differs from full cycle")
					}
				}
			}
		}
	}
}
func TestV7FiniteTenpai(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 3w 4w 5w 6w 7w 8w 9w 2b 3b 5t 白"))
	v := GameView{Seat: 0, Dealer: 0, RoundNo: 1, TotalRounds: 8, Hand: h, WallRemaining: 28, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	p := V6SolverParams()
	p.EnableExactTenpaiUp = false
	p.EnableTenpaiMeldBT = false
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	e := s.evalHand(&h, 0)
	// Two personal draws. 1b is a win with a profitable upgrade only on the first;
	// East is a miss which cannot upgrade this hand.
	b.WallProb = [34]float64{}
	d := mustTile(t, "1b")
	b.WallProb[d] = .4
	b.WallProb[TileEast] = .6
	up, ok := s.bestBaotouUpgrade(&v, &b, &h, d, 0, 4)
	take := b.WinUtility(&v, 1)
	if !ok || up <= take {
		t.Fatal("bad witness")
	}
	p.EnableExactFiniteWall = true
	s = NewMathSolverWithParams(p)
	got := s.evalTenpai13(&v, &b, &h, &e, 0, 0, 8, true)
	want := b.SurvTurn*.4*up - b.OppLossTurn + b.SurvTurn*.6*(b.SurvTurn*(.4*take+.6*b.DrawValue)-b.OppLossTurn)
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("last draw credited unavailable upgrade: got %g want %g", got, want)
	}
}
func TestV7PiaoStock(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 3w 4w 5w 6w 7w 8w 9w 1b 1b 1b 白"))
	v := GameView{Seat: 1, Dealer: 0, RoundNo: 8, TotalRounds: 8, Hand: h, WallRemaining: 32, Config: DefaultRuleConfig()}
	p := V6SolverParams()
	p.EnableExactPiaoStock = true
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	b.Rem[TileBai] = 1
	b.WallProb = [34]float64{}
	b.WallProb[TileBai] = .5
	b.WallProb[TileEast] = .5
	b.SurvTurn = 1
	b.SurvFrozen = 1
	b.OppLossTurn = 0
	b.OppLossFrozen = 0
	got := s.evalBaotou13(&v, &b, &h, 0, 0, 0, 12, false, 2)
	if math.Abs(got-30) > 1e-9 {
		t.Fatalf("one unseen white supports at most one piao: got %g want 30", got)
	}
	b.Rem[TileBai] = 2
	got = s.evalBaotouStock(&v, &b, &h, 0, 0, 0, 8, false, 1, 1)
	if math.Abs(got-(20+20./3)) > 1e-9 {
		t.Fatalf("second white must have conditional probability 1/3, value=%g", got)
	}
}
func TestV7BreakCircle(t *testing.T) {
	p := V6SolverParams()
	p.EnableExactBreakCircleFeed = true
	v := GameView{Seat: 0, Dealer: 1, Hand: mustHand(t, strings.Fields("1w 2w 3w 4w 5w 6w 7w 8w 9w 1b 2b 3b 5t 白")), CatchPlay: true, GodDiscarderSeat: 0, WallRemaining: 50, Config: DefaultRuleConfig()}
	b := BuildBeliefWithParams(&v, &p)
	x := b.FeedingPenalty(&v, 4)
	v.CatchPlay = false
	if x <= 0 || x != b.FeedingPenalty(&v, 4) {
		t.Fatalf("break-circle penalty %g", x)
	}
}

func TestV7TopTwoChild(t *testing.T) {
	h := mustHand(t, strings.Fields("5w 6w 8w 9w 1b 2b 7b 8b 9b 1t 6t 7t 白"))
	v := GameView{Seat: 3, Dealer: 3, RoundNo: 1, TotalRounds: 8, Hand: h, DrawnTile: TileTiao1, Phase: "draw", WallRemaining: 67, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	v.Hand[TileTiao1]++
	s := NewV6MathSolver() // The numeric reference for this K2 ablation is frozen V6.
	p := s.Params
	b := BuildBeliefWithParams(&v, &p)
	e := s.evalHand(&h, 0)
	ctx := NewHandSuitCtx(&h)
	tt := mustTile(t, "5w")
	rem := v.LiveWall() - 4
	stay := s.evalV1(&v, &b, &h, 0, 0, rem)
	for _, k := range []int{1, 2} {
		p.V2ChildTopK = k
		s = NewMathSolverWithParams(p)
		val := s.v2DrawChild(&v, &b, &h, &e, &ctx, tt, 0, 0, rem, 2, true, stay)
		want := 11.264114885
		if k == 2 {
			want = 11.363237419
		}
		if math.Abs(val-want) > 1e-6 {
			t.Fatalf("K%d got %.9f want %.9f", k, val, want)
		}
	}
}

func TestV7ImmediateWaitSwitch(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 3w 4w 5w 6w 7b 8b 8b 8b 9b 2t 4t"))
	v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, Hand: h, WallRemaining: 53, Config: DefaultRuleConfig(), GodDiscarderSeat: -1}
	p := V6SolverParams()
	b := BuildBeliefWithParams(&v, &p)
	s := NewMathSolverWithParams(p)
	old := s.evalImmediateDraw(&v, &b, &h, 0, 0, 33, 0, 0, true)
	p.EnableImmDrawTenpaiSwitch = true
	s = NewMathSolverWithParams(p)
	got := s.evalImmediateDraw(&v, &b, &h, 0, 0, 33, 0, 0, true)
	if got <= old+1e-4 {
		t.Fatalf("narrow-wait switch unused: %g -> %g", old, got)
	}
}

func TestV7LeftDiscardUnion(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 2w 3w 3w 3w 1b 2b 3b 4t 5t 6t 白"))
	v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, Hand: h, WallRemaining: 48, Config: DefaultRuleConfig(), GodDiscarderSeat: -1}
	p := V6SolverParams()
	b := BuildBeliefWithParams(&v, &p)
	s := NewMathSolverWithParams(p)
	e := s.evalHand(&h, 0)
	old := s.evalTenpai13(&v, &b, &h, &e, 0, 0, v.LiveWall(), true)
	p.EnableTenpaiMeldExactUnion = true
	s = NewMathSolverWithParams(p)
	got := s.evalTenpai13(&v, &b, &h, &e, 0, 0, v.LiveWall(), true)
	if got >= old {
		t.Fatalf("same left discard counted twice: %g >= %g", got, old)
	}
}

func TestV7TailAndFutureLoss(t *testing.T) {
	p := V6SolverParams()
	p.EnableExactFiniteWall = true
	p.EnableExactCompetingRisk = true
	p.UseExactDealerPotential = true
	p.ExactDealerPotentialVal = .78
	p.EnableNonHomogeneousHazard = true
	v := GameView{Seat: 1, Dealer: 1, RoundNo: 2, TotalRounds: 8, Hand: mustHand(t, strings.Fields("1w 2w 3w 6w 7w 3b 3b 7b 8b 1t 8t 9t 白")), LastDiscardSeat: 2, WallRemaining: 21, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	s := NewMathSolverWithParams(p)
	b := BuildBeliefWithParams(&v, &p)
	cost := b.LossMult[3] * b.OppExpFan[3]
	for i, live := range []int{0, 1, 2} {
		want := b.DrawValue
		surv := 1.
		loss := 0.
		for step := 1; step <= live; step++ {
			o := (v.LastDiscardSeat + step) % 4
			loss += surv * b.OppLambda[o] * b.LossMult[o] * b.OppExpFan[o]
			surv *= 1 - b.OppLambda[o]
		}
		want = surv*want - loss
		got := s.pengPassValue(&v, &b, 0, 0, live, 0, 0, false, true)
		if math.Abs(got-want) > 1e-12 {
			t.Errorf("live=%d got %g want %g", i, got, want)
		}
	}
	for i, surv := range b.SurvFuture {
		if math.Abs(b.OppLossFuture[i]-(1-surv)*cost) > 1e-10 {
			t.Fatalf("nonhomogeneous probability mass at %d", i)
		}
	}
}

func TestV7ConditionalWhiteCircle(t *testing.T) {
	p := V6SolverParams()
	p.EnableCondWhiteCircle = true
	v := GameView{Seat: 3, Dealer: 1, GodDiscarderSeat: 0, CatchPlay: true, WallRemaining: 75, Config: DefaultRuleConfig()}
	v.Discards[0] = []Tile{TileBai}
	b := BuildBeliefWithParams(&v, &p)
	if math.Abs(b.OppLambda[0]-.43) > 1e-10 || math.Abs(b.OppLambda[0]*b.OppExpFan[0]-(.5*.85*4+.5*.01*1.25)) > 1e-10 {
		t.Fatal("wrong mixture of win probability and conditional payout")
	}
	v.Melds[2] = []Meld{{Kind: MeldPeng, Len: 3, FromSeat: 0}, {Kind: MeldChi, Len: 3, FromSeat: 0}}
	b = BuildBeliefWithParams(&v, &p)
	if b.OppLambda[0] != .85 {
		t.Fatal("claimed discards made a later white look early")
	}
}

func TestV7PassScale(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 3w 6w 7w 3b 3b 7b 8b 1t 8t 9t 白"))
	v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, Hand: h, WallRemaining: 53, GodDiscarderSeat: -1, Config: DefaultRuleConfig()}
	val := func(scale float64, on bool) float64 {
		p := V6SolverParams()
		p.UsePassSh1S1Scale = on
		p.PassSh1S1Scale = scale
		b := BuildBeliefWithParams(&v, &p)
		return NewMathSolverWithParams(p).evalImmediateDraw(&v, &b, &h, 0, 0, 33, 0, 0, true)
	}
	a, b, c := val(0, true), val(.25, true), val(.55, true)
	if !(a < b && b < c) || c != val(0, false) {
		t.Fatalf("S1 scale/fallback: %g %g %g", a, b, c)
	}
}

func TestV7MeldBaotouValueChangesBothResponses(t *testing.T) {
	h := mustHand(t, strings.Fields("1w 2w 2w 3w 3w 3w 1b 2b 3b 4t 5t 6t 白"))
	p := V6SolverParams()
	p.EnableExactFiniteWall = true
	p.EnableExactCompetingRisk = true
	p.UseExactDealerPotential = true
	p.ExactDealerPotentialVal = .78
	p.EnableExactPiaoStock = true
	p.EnableTenpaiMeldExactUnion = true
	p.EnableImmDrawTenpaiSwitch = true
	p.UsePassSh1S1Scale = true
	p.QiduiFirstStepScale = .85
	p.QiduiRateScaleJ2 = .5
	for _, tc := range []struct {
		phase, tile string
		kind        ActionKind
		margin      float64
	}{{"response_peng", "2w", ActPeng, 7.15}, {"response_chi", "3w", ActChi, 7.0}} {
		v := GameView{Seat: 0, Dealer: 1, RoundNo: 1, TotalRounds: 8, Hand: h, WallRemaining: 53, Config: DefaultRuleConfig(), GodDiscarderSeat: -1, Phase: tc.phase, DrawnTile: NoTile, LastDiscardSeat: 3, LastDiscard: mustTile(t, tc.tile)}
		v.Discards[3] = []Tile{v.LastDiscard}
		p.PengCallMargin, p.ChiCallMargin = tc.margin, tc.margin
		p.EnableExactMeldBaotou = false
		a := NewMathSolverWithParams(p).Decide(&v)
		p.EnableExactMeldBaotou = true
		b := NewMathSolverWithParams(p).Decide(&v)
		if a.Kind != ActPass || b.Kind != tc.kind {
			t.Fatalf("%s: fast=%v full=%v", tc.phase, a, b)
		}
	}
}

func TestV7QiduiConditioning(t *testing.T) {
	hands := []string{"1w 1w 4w 4w 7b 7b 2t 2t 东 南 西 北 中", "1w 1w 4w 4w 7b 7b 2t 2t 东 南 西 北 白", "1w 1w 4w 4w 7b 7b 2t 5t 东 南 中 白 白"}
	for j, text := range hands {
		h := mustHand(t, strings.Fields(text))
		v := GameView{Seat: 0, Dealer: 1, RoundNo: 2, TotalRounds: 8, Hand: h, WallRemaining: 68, Config: DefaultRuleConfig(), GodDiscarderSeat: -1}
		value := func(first, later float64) float64 {
			p := V6SolverParams()
			p.QiduiFirstStepScale = first
			p.QiduiRateScaleJ2 = later
			s := NewMathSolverWithParams(p)
			e := s.evalHand(&h, 0)
			b := BuildBeliefWithParams(&v, &p)
			return s.evalAnalyticalV0(&v, &b, &h, &e, 0, 0, v.LiveWall())
		}
		base, first, later := value(0, 0), value(.75, 0), value(0, .50)
		if (j == 0 && base != first) || (j >= 1 && !(first < base)) || (j < 2 && base != later) || (j >= 2 && !(later < base)) {
			t.Fatalf("J=%d baseline=%g first=%g later=%g", j, base, first, later)
		}
	}
}

func TestV7MemoPreservesV2(t *testing.T) {
	base := mustHand(t, strings.Fields("5w 6w 8w 9w 1b 2b 7b 8b 9b 1t 1t 6t 7t 白"))
	for _, k := range []int{2, 3} {
		p := V6SolverParams()
		p.V2ChildTopK = k
		fresh := NewMathSolverWithParams(p)
		cached := *fresh
		cached.cache = valueCaches.Get().(*decisionCache)
		v := GameView{Seat: 3, Dealer: 3, RoundNo: 1, TotalRounds: 8, Hand: base, DrawnTile: TileTiao1, WallRemaining: 67, Config: DefaultRuleConfig(), GodDiscarderSeat: -1}
		b := BuildBeliefWithParams(&v, &p)
		for _, d := range []Tile{TileTiao1, TileBing1, TileWan1 + 4} {
			h := base
			h[d]--
			e := fresh.evalHand(&h, 0)
			x := fresh.evalExactV2AtSh(&v, &b, &h, &e, 0, 0, v.LiveWall(), 2)
			y := cached.evalExactV2AtSh(&v, &b, &h, &e, 0, 0, v.LiveWall(), 2)
			if x != y {
				t.Fatalf("K%d discard %s: cached %g != exact %g", k, d, y, x)
			}
		}
		cached.cache.release()
	}
}

type archivedRound struct {
	Source                     string
	Round, Dealer, Winner, Fan int
	Start                      [4][]string
	Draws, Moves               []string
	Delta                      [4]int
}
type playback struct {
	t             *testing.T
	moves         []string
	emptyWallPeng bool
}

func (p *playback) Name() string { return "archived" }
func (p *playback) Decide(v *GameView) Action {
	if len(p.moves) == 0 {
		if v.Phase == "draw" {
			p.t.Fatal("unexpected draw after archive ended")
		}
		return Action{Kind: ActPass}
	}
	f := strings.Fields(p.moves[0])
	seat, err := strconv.Atoi(f[0])
	if err != nil {
		p.t.Fatal(err)
	}
	kind := map[string]ActionKind{"bu": ActBuGang, "an": ActAnGang, "ming": ActMingGang, "peng": ActPeng, "chi": ActChi, "discard": ActDiscard, "hu": ActHu}[f[1]]
	if v.Phase != "draw" && (v.Seat != seat || v.Phase == "response_peng" && kind != ActPeng && kind != ActMingGang || v.Phase == "response_chi" && kind != ActChi) {
		return Action{Kind: ActPass}
	}
	if v.Seat != seat {
		p.t.Fatalf("archive out of phase: %+v", f)
	}
	a := Action{Kind: kind}
	if len(f) > 2 {
		a.Tile = mustTile(p.t, f[2])
	}
	if kind == ActChi {
		a.ChiTiles = [2]Tile{mustTile(p.t, f[3]), mustTile(p.t, f[4])}
	}
	if kind == ActPeng && v.LiveWall() == 0 {
		p.emptyWallPeng = true
	}
	p.moves = p.moves[1:]
	return a
}
func TestV7ArchivedRounds(t *testing.T) {
	raw, err := os.ReadFile("testdata/v7_rounds.json")
	if err != nil {
		t.Fatal(err)
	}
	var rounds []archivedRound
	if err := json.Unmarshal(raw, &rounds); err != nil {
		t.Fatal(err)
	}
	for _, r := range rounds {
		t.Run(r.Source, func(t *testing.T) {
			var wall [136]Tile
			var seen Counts
			pos := 0
			add := func(tile Tile) {
				wall[pos] = tile
				pos++
				seen[tile]++
				if seen[tile] > 4 {
					t.Fatal("invalid archive wall")
				}
			}
			for i := 0; i < 13; i++ {
				for j := range 4 {
					add(mustTile(t, r.Start[(r.Dealer+j)%4][i]))
				}
			}
			add(mustTile(t, r.Start[r.Dealer][13]))
			for _, s := range r.Draws {
				add(mustTile(t, s))
			}
			for d := range NumTileTypes {
				for seen[d] < 4 {
					add(Tile(d))
				}
			}
			p := &playback{t: t, moves: r.Moves}
			out := NewSimulator(DefaultRuleConfig()).PlayRoundWithWall([4]Player{p, p, p, p}, wall, r.Dealer, r.Round, [4]int{})
			if len(p.moves) != 0 || out.Winner != r.Winner || out.Fan != r.Fan || out.Delta != r.Delta {
				t.Fatalf("wrong result: remaining moves %v, %+v", p.moves, out)
			}
			if r.Winner < 0 && !p.emptyWallPeng {
				t.Fatal("last legal peng at zero live wall was skipped")
			}
		})
	}
}
