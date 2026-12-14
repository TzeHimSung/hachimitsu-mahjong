package bot

import (
	"encoding/json"
	"slices"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlinfer"
)

const (
	StrategyMath      = "math"
	StrategyRL        = "rl"
	StrategyTsumogiri = "tsumogiri"
	DefaultStrategy   = StrategyMath
)

// TableStats captures per-table action and outcome metrics for live diagnostics.
type TableStats struct {
	Seat      int
	Rounds    int
	HasScore  bool // Score and Rank are from a confirmed final snapshot.
	Score     int
	Rank      float64 // 1..4 (averaged on ties)
	Hu        int
	Gang      int
	Peng      int
	Chi       int
	Piao      int
	Discard   int
	Pass      int
	Rejected  int
	Fallbacks int
}

// wireMeld mirrors the server's snapshot.melds[seat][i] JSON object.
type wireMeld struct {
	Kind     string   `json:"kind"`
	Tiles    []string `json:"tiles"`
	FromSeat *int     `json:"from_seat,omitempty"`
}

func parsePlatformMelds(raw [][]json.RawMessage) (out [4][]mathai.Meld, totalTiles int, ok bool) {
	if len(raw) != 4 {
		return out, -1, false
	}
	ok = true
	for seat := range 4 {
		for _, item := range raw[seat] {
			var wm wireMeld
			if err := json.Unmarshal(item, &wm); err != nil || wm.Kind == "" {
				// Partial/mock meld fixture without structured {kind, tiles}.
				ok = false
				continue
			}
			fromSeat := int8(-1)
			if wm.FromSeat != nil && *wm.FromSeat >= 0 && *wm.FromSeat <= 3 {
				fromSeat = int8(*wm.FromSeat)
			}
			m := mathai.Meld{FromSeat: fromSeat}
			switch wm.Kind {
			case "chi":
				m.Kind = mathai.MeldChi
			case "peng":
				m.Kind = mathai.MeldPeng
			case "gang_ming", "ming_gang", "exposed_gang", "gang":
				m.Kind = mathai.MeldMingGang
			case "gang_an", "an_gang", "concealed_gang":
				m.Kind = mathai.MeldAnGang
			case "gang_bu", "bu_gang", "add_gang":
				m.Kind = mathai.MeldBuGang
			default:
				ok = false
				continue
			}
			for i := 0; i < len(wm.Tiles) && i < 4; i++ {
				if t, err := mathai.ParseTile(wm.Tiles[i]); err == nil {
					m.Tiles[i] = t
					m.Len++
				}
			}
			// Preserve true meld tile count even if an opponent's gang_an hides tiles.
			nTiles := len(wm.Tiles)
			if nTiles == 0 {
				if m.Kind.IsGang() {
					nTiles = 4
				} else {
					nTiles = 3
				}
			}
			totalTiles += nTiles
			out[seat] = append(out[seat], m)
		}
	}
	if !ok {
		totalTiles = -1
	}
	return out, totalTiles, ok
}

// tablePolicy owns per-table strategy state: round tracking (lastDiscardSeat,
// chainPiao), post-meld empty drawn_tile handling, 409 safe fallbacks, and stats.
type tablePolicy struct {
	strategy string
	solver   *mathai.MathSolver
	rlEngine *rlinfer.Engine
	cfg      mathai.RuleConfig

	round           int
	highSeq         int64 // latest observed sequence in stats.Rounds
	prevRiverLen    [4]int
	lastDiscardSeat int
	chainPiao       int
	justMelded      bool // true after our chi/peng was acked until we discard
	preMeldBaotou   bool // true if our hand was already Baotou before calling chi/peng (enables Meld-to-Piao)

	rejRound   int
	rejSeq     int64
	rejPhase   string
	rejActions []platform.Action

	stats TableStats
}

func newTablePolicy(strategy string, cfg platform.Config) *tablePolicy {
	return newTablePolicyWithRL(strategy, cfg, nil)
}

func newTablePolicyWithRL(strategy string, cfg platform.Config, rlEngine *rlinfer.Engine) *tablePolicy {
	if strategy == "" {
		strategy = StrategyTsumogiri
	}
	rounds := cfg.Rounds
	if rounds <= 0 {
		rounds = 8
	}
	rc := mathai.RuleConfig{
		BaseScore:   max(cfg.BaseScore, 1),
		Rounds:      rounds,
		YouCaiBiKao: cfg.YouCaiBiKao,
	}
	p := &tablePolicy{
		strategy:        strategy,
		rlEngine:        rlEngine,
		cfg:             rc,
		lastDiscardSeat: -1,
		stats:           TableStats{Seat: -1},
	}
	if strategy == StrategyMath || (strategy == StrategyRL && rlEngine == nil) {
		p.solver = mathai.NewFullMathSolver()
	}
	return p
}

// observe updates per-round public trackers, not final outcome metrics.
func (p *tablePolicy) observe(s *platform.Snapshot, seq int64) {
	if s == nil {
		return
	}
	if s.Seat >= 0 && s.Seat <= 3 {
		p.stats.Seat = s.Seat
	}
	if s.RoundNo > p.stats.Rounds {
		p.stats.Rounds, p.highSeq = s.RoundNo, seq
	} else if s.RoundNo == p.stats.Rounds {
		p.highSeq = max(p.highSeq, seq)
	}
	if s.RoundNo > 0 && s.RoundNo != p.round {
		p.round = s.RoundNo
		p.prevRiverLen = [4]int{}
		p.lastDiscardSeat = -1
		p.chainPiao = 0
		p.justMelded = false
		p.preMeldBaotou = false
	}
	if s.God == nil || s.God.ChainCount == 0 {
		p.chainPiao = 0
	}
	if s.Phase == "draw" && s.Turn != s.Seat {
		p.justMelded = false
		p.preMeldBaotou = false
	}
	if len(s.Discards) == 4 {
		grewSeat := -1
		grewCount := 0
		for i := range 4 {
			if len(s.Discards[i]) > p.prevRiverLen[i] {
				grewSeat = i
				grewCount++
			}
			p.prevRiverLen[i] = len(s.Discards[i])
		}
		if grewCount == 1 {
			p.lastDiscardSeat = grewSeat
		}
	}
}

// A finished envelope may still contain a previous draw. Only accept a
// settled snapshot after the terminal watermark, from the same seat/round or later.
func (p *tablePolicy) observeFinal(st platform.State, minSeq int64) bool {
	s := st.Snapshot
	if st.Pending || st.Gap || st.Seq < 0 || st.Seq < minSeq || s == nil || s.RoundNo < 1 || s.RoundNo < p.stats.Rounds ||
		s.RoundNo == p.stats.Rounds && st.Seq < p.highSeq ||
		s.Seat < 0 || s.Seat > 3 || p.stats.Seat >= 0 && s.Seat != p.stats.Seat || len(s.Scores) != 4 {
		return false
	}
	switch s.Phase {
	case "finished":
	case "settled":
		if s.RoundNo != p.cfg.Rounds {
			return false
		}
	default:
		return false
	}
	p.observe(s, st.Seq)
	p.stats.Score = s.Scores[s.Seat]
	better, tied := 0, 0
	for i, score := range s.Scores {
		if i != s.Seat {
			if score > p.stats.Score {
				better++
			} else if score == p.stats.Score {
				tied++
			}
		}
	}
	p.stats.Rank = float64(better+1) + 0.5*float64(tied)
	p.stats.HasScore = true
	return true
}

func (p *tablePolicy) inferLastDiscardSeat(s *platform.Snapshot) int {
	if s.Phase == "response_chi" && s.Seat >= 0 && s.Seat <= 3 {
		return (s.Seat + 3) % 4
	}
	matchesEnd := func(seat int) bool {
		if seat < 0 || seat > 3 || seat == s.Seat || len(s.Discards) != 4 {
			return false
		}
		r := s.Discards[seat]
		return len(r) > 0 && r[len(r)-1] == s.LastDiscard
	}
	if matchesEnd(p.lastDiscardSeat) {
		return p.lastDiscardSeat
	}
	if matchesEnd(s.Turn) {
		return s.Turn
	}
	if len(s.Discards) == 4 && s.LastDiscard != "" {
		for i := range 4 {
			if matchesEnd(i) {
				return i
			}
		}
	}
	if s.Turn >= 0 && s.Turn <= 3 && s.Turn != s.Seat {
		return s.Turn
	}
	if s.Seat >= 0 && s.Seat <= 3 {
		return (s.Seat + 3) % 4
	}
	return -1
}

// decide returns the action for snapshot s at sequence seq.
// missingCount is how many consecutive refreshes saw an unexpected empty drawn_tile.
func (p *tablePolicy) decide(s *platform.Snapshot, seq int64, missingCount int) (platform.Action, error) {
	if p.strategy != StrategyMath && p.strategy != StrategyRL {
		return Decide(*s)
	}
	if s.Seat < 0 || s.Seat > 3 {
		return platform.Action{}, nil
	}
	switch s.Phase {
	case "draw":
		if s.Turn != s.Seat {
			return platform.Action{}, nil
		}
	case "response_peng", "response_chi":
		if !slices.Contains(s.RespondingSeats, s.Seat) {
			return platform.Action{}, nil
		}
	default:
		return platform.Action{}, nil
	}

	// Check 409 rejection state on this exact (round, seq, phase).
	if p.rejRound == s.RoundNo && p.rejSeq == seq && p.rejPhase == s.Phase && len(p.rejActions) > 0 {
		if len(p.rejActions) >= 2 {
			// Avoid spinning on an unchanging state after 2 rejections.
			return platform.Action{}, nil
		}
		p.stats.Fallbacks++
		return p.safeFallback(s), nil
	}

	hand, err := mathai.ParseCounts(s.MyHand)
	if err != nil {
		// Defensive fallback if an unexpected wire tile appears.
		return p.safeFallback(s), nil
	}
	melds, _, _ := parsePlatformMelds(s.Melds)
	openMelds := len(melds[s.Seat])

	drawn := mathai.NoTile
	if s.Phase == "draw" {
		if s.DrawnTile != "" {
			t, err := mathai.ParseTile(s.DrawnTile)
			if err != nil {
				return p.safeFallback(s), nil
			}
			drawn = t
		} else {
			expectedHand := 14 - 3*openMelds
			// After chi/peng, drawn_tile is legitimately empty and hand size is 14 - 3*openMelds.
			postMeld := len(s.MyHand) == expectedHand && (p.justMelded || openMelds > 0)
			if !postMeld {
				// First time missing on a closed draw (e.g. partial opening snapshot): refresh once.
				if missingCount == 0 || len(s.MyHand) != expectedHand {
					return platform.Action{}, errMissingDraw
				}
				// Still missing after refresh with full 14 tiles: proceed safely as discard-only.
			}
		}
	}

	lastDiscard := mathai.NoTile
	if s.LastDiscard != "" {
		if t, err := mathai.ParseTile(s.LastDiscard); err == nil {
			lastDiscard = t
		}
	}

	// Client-side guard: never submit chi when already at 2 chi melds.
	if s.Phase == "response_chi" && mathai.CountChiMelds(melds[s.Seat]) >= mathai.MaxChiMelds {
		return platform.Action{Action: "pass"}, nil
	}

	dealer := s.Dealer
	if dealer < 0 || dealer > 3 {
		dealer = 0
	}
	wall := 50
	if s.WallRemaining != nil {
		wall = *s.WallRemaining
	}

	view := mathai.GameView{
		Seat:             s.Seat,
		Dealer:           dealer,
		RoundNo:          max(s.RoundNo, 1),
		TotalRounds:      p.cfg.Rounds,
		Phase:            s.Phase,
		Hand:             hand,
		DrawnTile:        drawn,
		Melds:            melds,
		LastDiscard:      lastDiscard,
		LastDiscardSeat:  p.inferLastDiscardSeat(s),
		WallRemaining:    wall,
		GodDiscarderSeat: -1,
		Config:           p.cfg,
	}
	for i := 0; i < len(s.Scores) && i < 4; i++ {
		view.Scores[i] = s.Scores[i]
	}
	for seat := 0; seat < len(s.Discards) && seat < 4; seat++ {
		for _, ts := range s.Discards[seat] {
			if t, err := mathai.ParseTile(ts); err == nil {
				view.Discards[seat] = append(view.Discards[seat], t)
			}
		}
	}
	if s.God != nil {
		view.PreDrawBaotou = s.God.Baotou
		view.ChainCount = s.God.ChainCount
		view.ChainPiao = min(p.chainPiao, s.God.ChainCount)
		view.CatchPlay = s.God.CatchPlay
		view.GodDiscarderSeat = s.God.GodDiscarderSeat
	} else if s.Phase == "draw" && drawn != mathai.NoTile && hand[drawn] > 0 {
		h13 := hand
		h13[drawn]--
		view.PreDrawBaotou = mathai.EvaluateHand13(&h13, openMelds).Baotou
	}
	if s.Phase == "draw" && drawn == mathai.NoTile && p.justMelded && p.preMeldBaotou {
		view.PreDrawBaotou = true
	}

	var act mathai.Action
	if p.strategy == StrategyRL && p.rlEngine != nil {
		var inferErr error
		act, inferErr = p.rlEngine.Decide(&view)
		if inferErr != nil {
			p.stats.Fallbacks++
			return p.safeFallback(s), nil
		}
	} else {
		act = p.solver.DecideWithPengEvidence(&view, s.LastDiscardSeat, s.Discards)
	}
	return toPlatformAction(act, s), nil
}

func toPlatformAction(a mathai.Action, s *platform.Snapshot) platform.Action {
	switch a.Kind {
	case mathai.ActPass:
		return platform.Action{Action: "pass"}
	case mathai.ActHu:
		return platform.Action{Action: "hu"}
	case mathai.ActDiscard:
		if a.Tile != mathai.NoTile {
			return platform.Action{Action: "discard", Tile: a.Tile.String()}
		}
	case mathai.ActPeng:
		return platform.Action{Action: "peng", Tile: a.Tile.String()}
	case mathai.ActChi:
		return platform.Action{
			Action: "chi",
			Tile:   a.Tile.String(),
			Tiles:  [2]string{a.ChiTiles[0].String(), a.ChiTiles[1].String()},
		}
	case mathai.ActAnGang, mathai.ActBuGang, mathai.ActMingGang:
		return platform.Action{Action: "gang", Tile: a.Tile.String()}
	}
	// Defensive fallback
	if s.Phase == "draw" && s.DrawnTile != "" {
		return platform.Action{Action: "discard", Tile: s.DrawnTile}
	}
	if s.Phase == "draw" && len(s.MyHand) > 0 {
		return platform.Action{Action: "discard", Tile: s.MyHand[0]}
	}
	return platform.Action{Action: "pass"}
}

// safeFallback chooses a guaranteed-legal conservative action after a 409 rejection
// on the exact same (round, seq, phase).
func (p *tablePolicy) safeFallback(s *platform.Snapshot) platform.Action {
	wasRejected := func(a platform.Action) bool {
		return slices.Contains(p.rejActions, a)
	}
	if s.Phase == "response_peng" || s.Phase == "response_chi" {
		pass := platform.Action{Action: "pass"}
		if wasRejected(pass) {
			return platform.Action{}
		}
		return pass
	}
	if s.Phase == "draw" {
		// In catch-play restriction, drawn_tile is the only legal discard.
		if s.God != nil && s.God.CatchPlay && s.God.GodDiscarderSeat != s.Seat && s.DrawnTile != "" {
			a := platform.Action{Action: "discard", Tile: s.DrawnTile}
			if !wasRejected(a) {
				return a
			}
			return platform.Action{}
		}
		if s.DrawnTile != "" {
			a := platform.Action{Action: "discard", Tile: s.DrawnTile}
			if !wasRejected(a) {
				return a
			}
		}
		// Prefer a non-joker tile first.
		for _, t := range s.MyHand {
			if t != "" && t != "白" {
				a := platform.Action{Action: "discard", Tile: t}
				if !wasRejected(a) {
					return a
				}
			}
		}
		for _, t := range s.MyHand {
			if t != "" {
				a := platform.Action{Action: "discard", Tile: t}
				if !wasRejected(a) {
					return a
				}
			}
		}
	}
	return platform.Action{}
}

func (p *tablePolicy) noteRejected(round int, seq int64, phase string, a platform.Action) {
	p.stats.Rejected++
	if p.rejRound == round && p.rejSeq == seq && p.rejPhase == phase {
		p.rejActions = append(p.rejActions, a)
	} else {
		p.rejRound, p.rejSeq, p.rejPhase = round, seq, phase
		p.rejActions = []platform.Action{a}
	}
}

func (p *tablePolicy) noteAck(s *platform.Snapshot, a platform.Action) {
	switch a.Action {
	case "hu":
		p.stats.Hu++
		p.justMelded = false
		p.preMeldBaotou = false
	case "gang":
		p.stats.Gang++
		p.justMelded = false
		p.preMeldBaotou = false
	case "peng":
		p.stats.Peng++
		p.justMelded = true
		p.preMeldBaotou = snapshotIsBaotou(s)
	case "chi":
		p.stats.Chi++
		p.justMelded = true
		p.preMeldBaotou = snapshotIsBaotou(s)
	case "pass":
		p.stats.Pass++
	case "discard":
		p.stats.Discard++
		wasPreMeldBT := p.justMelded && p.preMeldBaotou
		p.justMelded = false
		p.preMeldBaotou = false
		inOwnCircle := s.God != nil && s.God.CatchPlay && s.God.GodDiscarderSeat == s.Seat
		preBT := wasPreMeldBT || inOwnCircle || (s.God != nil && s.God.Baotou)
		if a.Tile == "白" && preBT {
			if hand, err := mathai.ParseCounts(s.MyHand); err == nil {
				melds, _, _ := parsePlatformMelds(s.Melds)
				if mathai.IsPiaoDiscard(&hand, true, len(melds[s.Seat])) {
					if p.chainPiao < 3 {
						p.chainPiao++
					}
					p.stats.Piao++
				} else {
					p.chainPiao = 0
				}
			}
		} else {
			p.chainPiao = 0
		}
	}
}

func snapshotIsBaotou(s *platform.Snapshot) bool {
	if s == nil {
		return false
	}
	if s.God != nil && s.God.Baotou {
		return true
	}
	hand, err := mathai.ParseCounts(s.MyHand)
	if err != nil {
		return false
	}
	melds, _, _ := parsePlatformMelds(s.Melds)
	return mathai.EvaluateHand13(&hand, len(melds[s.Seat])).Baotou
}
