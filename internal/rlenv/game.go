// Package rlenv provides a step-able, bit-for-bit exact Hangzhou Mahjong match
// state machine (matching internal/mathai/sim.go) plus a high-throughput
// vectorized environment runner for Stage-1 data export and Stage-2 self-play RL.
package rlenv

import (
	"math/rand/v2"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

type stepPhase uint8

const (
	phaseDraw stepPhase = iota
	phaseRespPeng
	phaseRespChi
	phaseMatchDone
)

// MatchEnv executes one exact 8-round Hangzhou Mahjong match as an explicit
// step-able state machine, exposing both public GameView and privileged Oracle
// state at every decision boundary.
type MatchEnv struct {
	Cfg mathai.RuleConfig
	rng *rand.Rand

	// Match-level state
	RoundNo   int
	Dealer    int
	Scores    [4]int
	MatchDone bool

	// Last completed round info (valid when RoundJustEnded is true)
	RoundJustEnded   bool
	LastRoundNo      int
	LastDealerBefore int
	LastNextDealer   int
	LastRoundDelta   [4]int
	LastWinner       int
	LastFan          int

	// Round-level state
	wall          [136]mathai.Tile
	wallPos       int
	WallCounts    mathai.Counts // exact counts of tiles still undrawn in wall[wallPos:]
	Hands         [4]mathai.Counts
	Melds         [4][]mathai.Meld
	Discards      [4][]mathai.Tile
	ChainCount    [4]int
	ChainPiao     [4]int
	PreDrawBaotou [4]bool

	turn         int
	drawn        mathai.Tile
	catchPlay    bool
	godDiscarder int
	turns        int

	// Current decision state
	phase           stepPhase
	activeSeat      int
	pendingDiscard  mathai.Tile
	pendingFromSeat int
	pengOffset      int // 1..3 while scanning response_peng seats
}

// NewMatchEnv creates and resets a MatchEnv with the given rule config and seed.
func NewMatchEnv(cfg mathai.RuleConfig, seed uint64) *MatchEnv {
	if cfg.BaseScore <= 0 {
		cfg.BaseScore = 1
	}
	if cfg.Rounds <= 0 {
		cfg.Rounds = 8
	}
	e := &MatchEnv{Cfg: cfg}
	e.Reset(seed)
	return e
}

// Reset starts a fresh match with the exact same PCG64 seed schedule as mathai.Simulator.PlayMatch.
func (e *MatchEnv) Reset(seed uint64) {
	e.rng = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	e.RoundNo = 0
	e.Dealer = 0
	e.Scores = [4]int{}
	e.MatchDone = false
	e.RoundJustEnded = false
	e.LastRoundDelta = [4]int{}
	e.LastWinner = -1
	e.LastFan = 0
	e.startNextRound()
}

func (e *MatchEnv) startNextRound() {
	e.RoundNo++
	if e.RoundNo > e.Cfg.Rounds {
		e.MatchDone = true
		e.phase = phaseMatchDone
		e.activeSeat = -1
		return
	}
	// Exact shuffledDeck as internal/mathai/sim.go
	idx := 0
	for t := range mathai.NumTileTypes {
		e.WallCounts[t] = 4
		for range 4 {
			e.wall[idx] = mathai.Tile(t)
			idx++
		}
	}
	e.rng.Shuffle(len(e.wall), func(i, j int) {
		e.wall[i], e.wall[j] = e.wall[j], e.wall[i]
	})

	e.wallPos = 0
	e.Hands = [4]mathai.Counts{}
	for s := range 4 {
		e.Melds[s] = e.Melds[s][:0]
		e.Discards[s] = e.Discards[s][:0]
	}
	e.ChainCount = [4]int{}
	e.ChainPiao = [4]int{}
	e.PreDrawBaotou = [4]bool{}

	for range 13 {
		for offset := range 4 {
			s := (e.Dealer + offset) & 3
			t := e.drawTile()
			e.Hands[s][t]++
		}
	}
	e.PreDrawBaotou[e.Dealer] = mathai.EvaluateHand13(&e.Hands[e.Dealer], 0).Baotou
	e.drawn = e.drawTile()
	e.Hands[e.Dealer][e.drawn]++

	e.turn = e.Dealer
	e.catchPlay = false
	e.godDiscarder = -1
	e.turns = 1
	e.phase = phaseDraw
	e.activeSeat = e.turn
	e.pendingDiscard = mathai.NoTile
	e.pendingFromSeat = -1
	e.pengOffset = 0
}

func (e *MatchEnv) drawTile() mathai.Tile {
	t := e.wall[e.wallPos]
	e.wallPos++
	if e.WallCounts[t] > 0 {
		e.WallCounts[t]--
	}
	return t
}

func (e *MatchEnv) wallRem() int { return len(e.wall) - e.wallPos }
func (e *MatchEnv) liveRem() int { return max(0, e.wallRem()-mathai.DeadWallTiles) }

// ActiveSeat returns the seat (0..3) that must act next, or -1 if MatchDone.
func (e *MatchEnv) ActiveSeat() int { return e.activeSeat }

// CurrentView populates a mathai.GameView for the currently active seat.
func (e *MatchEnv) CurrentView() mathai.GameView {
	s := e.activeSeat
	phase := "draw"
	drawnTile := e.drawn
	lastDisc := mathai.NoTile
	lastSeat := -1
	switch e.phase {
	case phaseRespPeng:
		phase = "response_peng"
		drawnTile = mathai.NoTile
		lastDisc = e.pendingDiscard
		lastSeat = e.pendingFromSeat
	case phaseRespChi:
		phase = "response_chi"
		drawnTile = mathai.NoTile
		lastDisc = e.pendingDiscard
		lastSeat = e.pendingFromSeat
	}
	return mathai.GameView{
		Seat:             s,
		Dealer:           e.Dealer,
		RoundNo:          e.RoundNo,
		TotalRounds:      e.Cfg.Rounds,
		Scores:           e.Scores,
		Phase:            phase,
		Hand:             e.Hands[s],
		DrawnTile:        drawnTile,
		Melds:            e.Melds,
		Discards:         e.Discards,
		LastDiscard:      lastDisc,
		LastDiscardSeat:  lastSeat,
		WallRemaining:    e.wallRem(),
		PreDrawBaotou:    e.PreDrawBaotou[s],
		ChainCount:       e.ChainCount[s],
		ChainPiao:        e.ChainPiao[s],
		CatchPlay:        e.catchPlay,
		GodDiscarderSeat: e.godDiscarder,
		Config:           e.Cfg,
	}
}

// PublicView returns CurrentView() with opponent concealed-gang (MeldAnGang)
// tiles masked to Len=0, matching live aihangma.com server visibility so neural
// actors never train on privileged opponent AnGang tile identities.
func (e *MatchEnv) PublicView() mathai.GameView {
	v := e.CurrentView()
	s := v.Seat
	for seat := range 4 {
		if seat == s {
			continue
		}
		hasExposedAn := false
		for _, m := range v.Melds[seat] {
			if m.Kind == mathai.MeldAnGang && m.Len > 0 {
				hasExposedAn = true
				break
			}
		}
		if !hasExposedAn {
			continue
		}
		masked := make([]mathai.Meld, len(v.Melds[seat]))
		copy(masked, v.Melds[seat])
		for i := range masked {
			if masked[i].Kind == mathai.MeldAnGang {
				masked[i].Tiles = [4]mathai.Tile{}
				masked[i].Len = 0
			}
		}
		v.Melds[seat] = masked
	}
	return v
}

// Step applies act for the active seat and advances the state machine to the next
// decision point (or end of match). Sets RoundJustEnded/LastRoundDelta whenever
// a round finishes during this step.
func (e *MatchEnv) Step(act mathai.Action) {
	e.RoundJustEnded = false
	e.LastRoundDelta = [4]int{}
	e.LastWinner = -1
	e.LastFan = 0
	if e.MatchDone {
		return
	}

	switch e.phase {
	case phaseDraw:
		e.stepDraw(act)
	case phaseRespPeng:
		e.stepRespPeng(act)
	case phaseRespChi:
		e.stepRespChi(act)
	}
}

func (e *MatchEnv) finishRound(winner, fan int, delta [4]int) {
	e.RoundJustEnded = true
	e.LastRoundNo = e.RoundNo
	e.LastDealerBefore = e.Dealer
	e.LastWinner = winner
	e.LastFan = fan
	e.LastRoundDelta = delta
	for s := range 4 {
		e.Scores[s] += delta[s]
	}
	if winner >= 0 {
		e.Dealer = winner
	}
	e.LastNextDealer = e.Dealer
	e.startNextRound()
}

func (e *MatchEnv) stepDraw(act mathai.Action) {
	turn := e.turn
	restricted := e.catchPlay && e.godDiscarder >= 0 && e.godDiscarder != turn

	switch act.Kind {
	case mathai.ActHu:
		if e.drawn != mathai.NoTile {
			h13 := e.Hands[turn]
			h13[e.drawn]--
			res := mathai.EvaluateHu(&h13, e.drawn, len(e.Melds[turn]), e.ChainCount[turn], e.ChainPiao[turn], e.Cfg)
			if res.CanHu {
				delta := mathai.WinPayoffs(turn, e.Dealer, res.Fan, e.Cfg.BaseScore)
				e.finishRound(turn, res.Fan, delta)
				return
			}
		}
		act = mathai.Action{Kind: mathai.ActDiscard, Tile: safeDiscard(&e.Hands[turn], e.drawn, restricted)}

	case mathai.ActAnGang:
		t := act.Tile
		if e.liveRem() > 0 && t >= 0 && t < mathai.TileBai && e.Hands[turn][t] == 4 {
			e.Hands[turn][t] -= 4
			e.Melds[turn] = append(e.Melds[turn], mathai.Meld{
				Kind:     mathai.MeldAnGang,
				Tiles:    [4]mathai.Tile{t, t, t, t},
				Len:      4,
				FromSeat: int8(turn),
			})
			e.ChainCount[turn]++
			e.PreDrawBaotou[turn] = mathai.EvaluateHand13(&e.Hands[turn], len(e.Melds[turn])).Baotou
			e.drawn = e.drawTile()
			e.Hands[turn][e.drawn]++
			e.advanceTurnGuard()
			return
		}
		act = mathai.Action{Kind: mathai.ActDiscard, Tile: safeDiscard(&e.Hands[turn], e.drawn, restricted)}

	case mathai.ActBuGang:
		t := act.Tile
		if !restricted && e.liveRem() > 0 && t >= 0 && t < mathai.TileBai && e.Hands[turn][t] >= 1 {
			upgraded := false
			for i := range e.Melds[turn] {
				if e.Melds[turn][i].Kind == mathai.MeldPeng && e.Melds[turn][i].Tiles[0] == t {
					e.Hands[turn][t]--
					e.Melds[turn][i].Kind = mathai.MeldBuGang
					e.Melds[turn][i].Tiles[3] = t
					e.Melds[turn][i].Len = 4
					upgraded = true
					break
				}
			}
			if upgraded {
				e.ChainCount[turn]++
				e.PreDrawBaotou[turn] = mathai.EvaluateHand13(&e.Hands[turn], len(e.Melds[turn])).Baotou
				e.drawn = e.drawTile()
				e.Hands[turn][e.drawn]++
				e.advanceTurnGuard()
				return
			}
		}
		act = mathai.Action{Kind: mathai.ActDiscard, Tile: safeDiscard(&e.Hands[turn], e.drawn, restricted)}
	}

	// Discard resolution
	d := act.Tile
	if restricted {
		d = e.drawn
	}
	if d < 0 || int(d) >= mathai.NumTileTypes || e.Hands[turn][d] == 0 {
		d = safeDiscard(&e.Hands[turn], e.drawn, restricted)
	}

	handBefore := e.Hands[turn]
	e.Hands[turn][d]--
	e.Discards[turn] = append(e.Discards[turn], d)

	if d == mathai.TileBai {
		if mathai.IsPiaoDiscard(&handBefore, e.PreDrawBaotou[turn], len(e.Melds[turn])) {
			e.ChainCount[turn]++
			e.ChainPiao[turn]++
		} else {
			e.ChainCount[turn] = 0
			e.ChainPiao[turn] = 0
		}
		e.catchPlay = true
		e.godDiscarder = turn
		e.advanceAfterNoClaim()
		return
	}

	e.ChainCount[turn] = 0
	e.ChainPiao[turn] = 0
	if e.catchPlay && e.godDiscarder == turn {
		e.catchPlay = false
		e.godDiscarder = -1
	}

	// Begin response_peng scan from offset 1..3
	e.pendingDiscard = d
	e.pendingFromSeat = turn
	e.pengOffset = 1
	e.scanNextPengOrChi()
}

func (e *MatchEnv) scanNextPengOrChi() {
	d := e.pendingDiscard
	from := e.pendingFromSeat

	for e.pengOffset <= 3 {
		s := (from + e.pengOffset) & 3
		e.pengOffset++
		if e.catchPlay && e.godDiscarder >= 0 && e.godDiscarder != s {
			continue
		}
		if e.Hands[s][d] < 2 {
			continue
		}
		e.phase = phaseRespPeng
		e.activeSeat = s
		return
	}

	// Nobody peng'd/ming-gang'd -> check response_chi for next seat
	next := (from + 1) & 3
	if (!e.catchPlay || e.godDiscarder == next) && d.IsSuited() &&
		mathai.CountChiMelds(e.Melds[next]) < mathai.MaxChiMelds &&
		mathai.HasChiOption(&e.Hands[next], d) {
		e.phase = phaseRespChi
		e.activeSeat = next
		return
	}

	e.advanceAfterNoClaim()
}

func (e *MatchEnv) stepRespPeng(ra mathai.Action) {
	s := e.activeSeat
	d := e.pendingDiscard
	from := e.pendingFromSeat

	if ra.Kind == mathai.ActMingGang && e.Hands[s][d] == 3 && e.liveRem() > 0 {
		e.Discards[from] = e.Discards[from][:len(e.Discards[from])-1]
		e.Hands[s][d] -= 3
		e.Melds[s] = append(e.Melds[s], mathai.Meld{
			Kind:     mathai.MeldMingGang,
			Tiles:    [4]mathai.Tile{d, d, d, d},
			Len:      4,
			FromSeat: int8(from),
		})
		if e.catchPlay && e.godDiscarder == s {
			e.ChainCount[s]++
		} else {
			e.ChainCount[s] = 1
			e.ChainPiao[s] = 0
		}
		e.PreDrawBaotou[s] = mathai.EvaluateHand13(&e.Hands[s], len(e.Melds[s])).Baotou
		e.drawn = e.drawTile()
		e.Hands[s][e.drawn]++
		e.turn = s
		e.pendingDiscard = mathai.NoTile
		e.pendingFromSeat = -1
		e.advanceTurnGuard()
		return
	}

	if ra.Kind == mathai.ActPeng && e.Hands[s][d] >= 2 {
		wasBaotou := mathai.EvaluateHand13(&e.Hands[s], len(e.Melds[s])).Baotou
		e.Discards[from] = e.Discards[from][:len(e.Discards[from])-1]
		e.Hands[s][d] -= 2
		e.Melds[s] = append(e.Melds[s], mathai.Meld{
			Kind:     mathai.MeldPeng,
			Tiles:    [4]mathai.Tile{d, d, d, mathai.NoTile},
			Len:      3,
			FromSeat: int8(from),
		})
		if !(e.catchPlay && e.godDiscarder == s) {
			e.ChainCount[s] = 0
			e.ChainPiao[s] = 0
			e.PreDrawBaotou[s] = wasBaotou
		}
		e.turn = s
		e.drawn = mathai.NoTile
		e.pendingDiscard = mathai.NoTile
		e.pendingFromSeat = -1
		e.advanceTurnGuard()
		return
	}

	// Pass -> continue scanning remaining peng seats / chi window
	e.scanNextPengOrChi()
}

func (e *MatchEnv) stepRespChi(ra mathai.Action) {
	next := e.activeSeat
	d := e.pendingDiscard
	from := e.pendingFromSeat

	if ra.Kind == mathai.ActChi {
		opts := mathai.LegalChiOptions(&e.Hands[next], d)
		if len(opts) > 0 {
			chosen := opts[0]
			for _, o := range opts {
				if (o[0] == ra.ChiTiles[0] && o[1] == ra.ChiTiles[1]) || (o[0] == ra.ChiTiles[1] && o[1] == ra.ChiTiles[0]) {
					chosen = o
					break
				}
			}
			wasBaotou := mathai.EvaluateHand13(&e.Hands[next], len(e.Melds[next])).Baotou
			e.Discards[from] = e.Discards[from][:len(e.Discards[from])-1]
			e.Hands[next][chosen[0]]--
			e.Hands[next][chosen[1]]--
			e.Melds[next] = append(e.Melds[next], mathai.Meld{
				Kind:     mathai.MeldChi,
				Tiles:    [4]mathai.Tile{chosen[0], d, chosen[1], mathai.NoTile},
				Len:      3,
				FromSeat: int8(from),
			})
			if !(e.catchPlay && e.godDiscarder == next) {
				e.ChainCount[next] = 0
				e.ChainPiao[next] = 0
				e.PreDrawBaotou[next] = wasBaotou
			}
			e.turn = next
			e.drawn = mathai.NoTile
			e.pendingDiscard = mathai.NoTile
			e.pendingFromSeat = -1
			e.advanceTurnGuard()
			return
		}
	}

	e.advanceAfterNoClaim()
}

func (e *MatchEnv) advanceAfterNoClaim() {
	e.pendingDiscard = mathai.NoTile
	e.pendingFromSeat = -1
	if e.liveRem() <= 0 {
		e.finishRound(-1, 0, [4]int{})
		return
	}
	e.turn = (e.turn + 1) & 3
	e.PreDrawBaotou[e.turn] = mathai.EvaluateHand13(&e.Hands[e.turn], len(e.Melds[e.turn])).Baotou
	e.drawn = e.drawTile()
	e.Hands[e.turn][e.drawn]++
	e.advanceTurnGuard()
}

func (e *MatchEnv) advanceTurnGuard() {
	e.turns++
	if e.turns > 400 {
		e.finishRound(-1, 0, [4]int{})
		return
	}
	e.phase = phaseDraw
	e.activeSeat = e.turn
}

func safeDiscard(h *mathai.Counts, drawn mathai.Tile, restricted bool) mathai.Tile {
	if restricted && drawn != mathai.NoTile && h[drawn] > 0 {
		return drawn
	}
	if drawn != mathai.NoTile && h[drawn] > 0 {
		return drawn
	}
	for t := range mathai.NumTileTypes {
		if h[t] > 0 {
			return mathai.Tile(t)
		}
	}
	return 0
}
