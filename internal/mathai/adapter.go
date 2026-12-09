package mathai

import (
	"encoding/json"
	"errors"
	"slices"
)

// WireGod mirrors the optional `god` object in aihangma.com's full snapshot (§2.1).
type WireGod struct {
	Baotou           bool `json:"baotou"`
	ChainCount       int  `json:"chain_count"`
	ChainPiao        int  `json:"chain_piao"`
	CatchPlay        bool `json:"catch_play"`
	GodDiscarderSeat int  `json:"god_discarder_seat"`
}

// WireMeld mirrors an entry in snapshot.melds[seat].
type WireMeld struct {
	Kind     string   `json:"kind"`
	Tiles    []string `json:"tiles"`
	FromSeat int      `json:"from_seat"`
}

// WireSnapshot is the full decision-grade aihangma.com snapshot payload (§2.1).
type WireSnapshot struct {
	Seat            int          `json:"seat"`
	Turn            int          `json:"turn"`
	Dealer          int          `json:"dealer"`
	RoundNo         int          `json:"round_no"`
	Phase           string       `json:"phase"`
	DrawnTile       string       `json:"drawn_tile"`
	MyHand          []string     `json:"my_hand"`
	RespondingSeats []int        `json:"responding_seats"`
	WallRemaining   *int         `json:"wall_remaining"`
	Discards        [][]string   `json:"discards"`
	Melds           [][]WireMeld `json:"melds"`
	LastDiscard     string       `json:"last_discard"`
	LastDiscardSeat *int         `json:"last_discard_seat"`
	Scores          []int        `json:"scores"`
	God             *WireGod     `json:"god"`
}

// WireAction matches POST /api/games/{id}/action (§2).
type WireAction struct {
	Action string   `json:"action"`
	Tile   string   `json:"tile,omitempty"`
	Tiles  []string `json:"tiles,omitempty"`
}

// DecideWire converts a full aihangma.com WireSnapshot into a GameView and runs solver.
// Returns an empty WireAction when it is not this seat's turn to act.
func (s *MathSolver) DecideWire(snap WireSnapshot, cfg RuleConfig) (WireAction, error) {
	view, eligible, err := snap.DecisionView(cfg)
	if err != nil || !eligible {
		return WireAction{}, err
	}
	return s.DecideWithPengEvidence(&view, snap.LastDiscardSeat, snap.Discards).ToWire()
}

// DecideWithPengEvidence is the snapshot adapter for a view whose discard
// source may be a timing estimate. Only change that baseline for a proved,
// reachable H6 alternative; exact-source simulator views can use Decide.
func (s *MathSolver) DecideWithPengEvidence(v *GameView, stated *int, rivers [][]string) Action {
	if (s.Params.EnableResponsePostMeldGang || s.Params.EnableBaotouPostMeldGang) && (v.Phase == "response_chi" || v.Phase == "response_peng") {
		// The table worker may have guessed a source for pass timing. Only
		// trust stated/unique river evidence when moving a tile into a meld.
		local := *s
		local.postGangSource = -1
		if len(rivers) == 4 {
			source := stated
			if source != nil && *source == -1 {
				source = nil
			}
			if source == nil && v.Phase == "response_chi" {
				// A real chi window proves the upstream source. Its tile must
				// still be present; a different matching tail does not refute it.
				upper := (v.Seat + 3) % 4
				source = &upper
			}
			if from := knownPengDiscarder(v.Seat, v.LastDiscard.String(), source, rivers); from >= 0 {
				local.postGangSource = int8(from + 1)
			}
		}
		s = &local
	}
	if !s.Params.EnablePassPengChiOption || v.Phase != "response_peng" || !s.EnableMelds ||
		(v.CatchPlay && v.GodDiscarderSeat != v.Seat) || !v.LastDiscard.IsSuited() || v.Hand[v.LastDiscard] < 2 ||
		CountChiMelds(v.Melds[v.Seat]) >= MaxChiMelds || !HasChiOption(&v.Hand, v.LastDiscard) {
		return s.Decide(v)
	}
	upper := (v.Seat + 3) % 4
	if knownPengDiscarder(v.Seat, v.LastDiscard.String(), stated, rivers) == upper {
		exact := *v
		exact.LastDiscardSeat = upper
		return s.Decide(&exact)
	}
	if v.LastDiscardSeat == upper {
		local := *s
		local.Params.EnablePassPengChiOption = false
		return local.Decide(v)
	}
	return s.Decide(v)
}

// Conflicting, incomplete or ambiguous public evidence is not an upstream option.
func knownPengDiscarder(seat int, target string, stated *int, rivers [][]string) int {
	if target == "" {
		return -1
	}
	ends := func(i int) bool { r := rivers[i]; return len(r) > 0 && r[len(r)-1] == target }
	if stated != nil {
		i := *stated
		if i >= 0 && i < 4 && i != seat && (len(rivers) != 4 || ends(i)) {
			return i
		}
		return -1
	}
	if len(rivers) != 4 {
		return -1
	}
	from := -1
	for i := range rivers {
		if i != seat && ends(i) {
			if from >= 0 {
				return -1
			}
			from = i
		}
	}
	return from
}

// DecisionView decodes the decision-grade wire information without inventing an
// action for another seat. Offline replay and live decisions use the same view.
func (snap WireSnapshot) DecisionView(cfg RuleConfig) (GameView, bool, error) {
	if snap.Seat < 0 || snap.Seat > 3 {
		return GameView{}, false, nil
	}
	switch snap.Phase {
	case "draw":
		if snap.Turn != snap.Seat {
			return GameView{}, false, nil
		}
	case "response_peng", "response_chi":
		if !slices.Contains(snap.RespondingSeats, snap.Seat) {
			return GameView{}, false, nil
		}
	default:
		return GameView{}, false, nil
	}

	hand, err := ParseCounts(snap.MyHand)
	if err != nil {
		return GameView{}, false, err
	}
	drawn := NoTile
	if snap.DrawnTile != "" {
		drawn, err = ParseTile(snap.DrawnTile)
		if err != nil {
			return GameView{}, false, err
		}
	}
	lastDiscard := NoTile
	if snap.LastDiscard != "" {
		lastDiscard, err = ParseTile(snap.LastDiscard)
		if err != nil {
			return GameView{}, false, err
		}
	}

	view := GameView{
		Seat:             snap.Seat,
		Dealer:           snap.Dealer,
		RoundNo:          max(snap.RoundNo, 1),
		TotalRounds:      max(cfg.Rounds, 1),
		Phase:            snap.Phase,
		Hand:             hand,
		DrawnTile:        drawn,
		LastDiscard:      lastDiscard,
		LastDiscardSeat:  -1,
		WallRemaining:    50,
		GodDiscarderSeat: -1,
		Config:           cfg,
	}
	if snap.WallRemaining != nil {
		view.WallRemaining = *snap.WallRemaining
	}
	if snap.LastDiscardSeat != nil {
		view.LastDiscardSeat = *snap.LastDiscardSeat
	} else if snap.Phase == "response_chi" {
		view.LastDiscardSeat = (snap.Seat + 3) % 4 // 上家
	}
	for i := 0; i < len(snap.Scores) && i < 4; i++ {
		view.Scores[i] = snap.Scores[i]
	}
	for seat := 0; seat < len(snap.Discards) && seat < 4; seat++ {
		for _, ts := range snap.Discards[seat] {
			if t, err := ParseTile(ts); err == nil {
				view.Discards[seat] = append(view.Discards[seat], t)
			}
		}
	}
	for seat := 0; seat < len(snap.Melds) && seat < 4; seat++ {
		for _, wm := range snap.Melds[seat] {
			m := Meld{FromSeat: int8(wm.FromSeat)}
			switch wm.Kind {
			case "chi":
				m.Kind = MeldChi
			case "peng":
				m.Kind = MeldPeng
			case "gang_ming", "ming_gang", "exposed_gang", "gang":
				m.Kind = MeldMingGang
			case "gang_an", "an_gang", "concealed_gang":
				m.Kind = MeldAnGang
			case "gang_bu", "bu_gang", "add_gang":
				m.Kind = MeldBuGang
			default:
				continue
			}
			for i := 0; i < len(wm.Tiles) && i < 4; i++ {
				if t, err := ParseTile(wm.Tiles[i]); err == nil {
					m.Tiles[i] = t
					m.Len++
				}
			}
			view.Melds[seat] = append(view.Melds[seat], m)
		}
	}
	if snap.God != nil {
		view.PreDrawBaotou = snap.God.Baotou
		view.ChainCount = snap.God.ChainCount
		view.ChainPiao = snap.God.ChainPiao
		view.CatchPlay = snap.God.CatchPlay
		view.GodDiscarderSeat = snap.God.GodDiscarderSeat
	} else if snap.Phase == "draw" && drawn != NoTile {
		h13 := hand
		h13[drawn]--
		view.PreDrawBaotou = EvaluateHand13(&h13, len(view.Melds[snap.Seat])).Baotou
	}

	return view, true, nil
}

// ToWire serializes an internal Action to the aihangma.com wire payload.
func (a Action) ToWire() (WireAction, error) {
	switch a.Kind {
	case ActPass:
		return WireAction{Action: "pass"}, nil
	case ActHu:
		return WireAction{Action: "hu"}, nil
	case ActDiscard:
		if a.Tile == NoTile {
			return WireAction{}, errors.New("discard action missing tile")
		}
		return WireAction{Action: "discard", Tile: a.Tile.String()}, nil
	case ActPeng:
		return WireAction{Action: "peng", Tile: a.Tile.String()}, nil
	case ActChi:
		return WireAction{
			Action: "chi",
			Tile:   a.Tile.String(),
			Tiles:  []string{a.ChiTiles[0].String(), a.ChiTiles[1].String()},
		}, nil
	case ActAnGang, ActBuGang, ActMingGang:
		return WireAction{Action: "gang", Tile: a.Tile.String()}, nil
	default:
		return WireAction{}, errors.New("unknown action kind")
	}
}

// ParseWireSnapshot unmarshals raw snapshot JSON with safe -1 defaults for Seat/Turn.
func ParseWireSnapshot(raw []byte) (WireSnapshot, error) {
	s := WireSnapshot{Seat: -1, Turn: -1}
	if err := json.Unmarshal(raw, &s); err != nil {
		return WireSnapshot{}, err
	}
	return s, nil
}
