// Package platform implements the authenticated player HTTP API.
package platform

import (
	"encoding/json"
	"time"
)

type Me struct {
	UserID       string   `json:"user_id"`
	TournamentID string   `json:"tournament_id"`
	ActiveGames  []Game   `json:"active_games"`
	ELO          *ELOInfo `json:"elo,omitempty"`
}

type ELOInfo struct {
	Rating      int    `json:"rating"`
	DanRank     int    `json:"dan_rank"`
	DanLabel    string `json:"dan_label"`
	DanShort    string `json:"dan_short"`
	Provisional bool   `json:"provisional"`
	GamesPlayed int    `json:"games_played"`
	IsTianyuan  bool   `json:"is_tianyuan"`
}

func (m *Me) UnmarshalJSON(b []byte) error {
	type identity Me
	var wire struct {
		identity
		ELO json.RawMessage `json:"elo"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		return err
	}
	*m = Me(wire.identity)
	// ELO is optional for identity-only commands. Missing/null decision inputs
	// are unknown, not zero points or a new player's first game.
	var elo struct {
		ELOInfo
		Rating      *int `json:"rating"`
		GamesPlayed *int `json:"games_played"`
	}
	if len(wire.ELO) != 0 && json.Unmarshal(wire.ELO, &elo) == nil &&
		elo.Rating != nil && elo.GamesPlayed != nil && *elo.GamesPlayed >= 0 {
		elo.ELOInfo.Rating, elo.ELOInfo.GamesPlayed = *elo.Rating, *elo.GamesPlayed
		m.ELO = &elo.ELOInfo
	}
	return nil
}

type Game struct {
	Batch  int    `json:"batch,omitempty"`
	GameID string `json:"game_id"`
	Status string `json:"status"`
}

// The live tournament lists raw IDs; /me and some SDK fixtures use objects.
func (g *Game) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		var id string
		if err := json.Unmarshal(b, &id); err != nil {
			return err
		}
		*g = Game{GameID: id}
		return nil
	}
	type wire Game
	return json.Unmarshal(b, (*wire)(g))
}

type Config struct {
	Kind              string `json:"Kind"`
	M                 int    `json:"M"`
	Rounds            int    `json:"Rounds"`
	BaseScore         int    `json:"BaseScore"`
	PengTimeoutSec    int    `json:"PengTimeoutSec"`
	ChiTimeoutSec     int    `json:"ChiTimeoutSec"`
	DiscardTimeoutSec int    `json:"DiscardTimeoutSec"`
	YouCaiBiKao       bool   `json:"YouCaiBiKao"`
}

type RankingEntry struct {
	UserID      string  `json:"user_id"`
	TotalScore  int     `json:"total_score"`
	PlacePoints float64 `json:"place_points"`
	GodCount    int     `json:"god_count"`
	GamesPlayed int     `json:"games_played"`
	Rank        int     `json:"rank"`
}

type Tournament struct {
	Kind    string         `json:"kind"`
	Status  string         `json:"status"`
	Config  Config         `json:"config"`
	MyGames []Game         `json:"my_games"`
	Ranking []RankingEntry `json:"ranking"`
}

type State struct {
	Seq      int64     `json:"seq"`
	Gap      bool      `json:"gap"`
	Pending  bool      `json:"pending"`
	Finished bool      `json:"finished"`
	Status   string    `json:"status"`
	Snapshot *Snapshot `json:"snapshot"`
	Events   []Event   `json:"events"`
}

type GodState struct {
	Baotou           bool `json:"baotou"`
	ChainCount       int  `json:"chain_count"`
	CatchPlay        bool `json:"catch_play"`
	CatchPlayKnown   bool `json:"-"`
	GodDiscarderSeat int  `json:"god_discarder_seat"`
}

func (g *GodState) UnmarshalJSON(data []byte) error {
	// Missing/null catch_play is not proof of an unrestricted board. Keep
	// the legacy bool's value, but expose presence to evidence-based readers.
	// Missing/null god_discarder_seat must never point to seat zero.
	type wire GodState
	v := wire{GodDiscarderSeat: -1}
	fields := struct {
		*wire
		CatchPlay *bool `json:"catch_play"`
	}{wire: &v}
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	if fields.CatchPlay != nil {
		v.CatchPlay, v.CatchPlayKnown = *fields.CatchPlay, true
	}
	*g = GodState(v)
	return nil
}

type Snapshot struct {
	Seat            int                 `json:"seat"`
	Turn            int                 `json:"turn"`
	Dealer          int                 `json:"dealer"`
	RoundNo         int                 `json:"round_no"`
	Phase           string              `json:"phase"`
	DrawnTile       string              `json:"drawn_tile"`
	MyHand          []string            `json:"my_hand"`
	RespondingSeats []int               `json:"responding_seats"`
	WallRemaining   *int                `json:"wall_remaining"`
	Discards        [][]string          `json:"discards"`
	Melds           [][]json.RawMessage `json:"melds"`
	LastDiscard     string              `json:"last_discard"`
	LastDiscardSeat *int                `json:"last_discard_seat,omitempty"`
	Scores          []int               `json:"scores"`
	HandCounts      []int               `json:"hand_counts"`
	God             *GodState           `json:"god"`
}

func (s *Snapshot) UnmarshalJSON(data []byte) error {
	// Missing/null seats must never grant seat zero permission to act.
	type wire Snapshot
	v := wire{Seat: -1, Turn: -1, Dealer: -1}
	board := struct {
		*wire
		Scores          []*int `json:"scores"`
		RespondingSeats []*int `json:"responding_seats"`
	}{wire: &v}
	if err := json.Unmarshal(data, &board); err != nil {
		return err
	}
	v.Scores = completeScores(board.Scores)
	if board.RespondingSeats != nil && len(board.RespondingSeats) <= 4 {
		v.RespondingSeats = make([]int, 0, len(board.RespondingSeats))
		var seen [4]bool
		for _, seat := range board.RespondingSeats {
			if seat == nil || *seat < 0 || *seat > 3 || seen[*seat] {
				v.RespondingSeats = nil
				break
			}
			seen[*seat] = true
			v.RespondingSeats = append(v.RespondingSeats, *seat)
		}
	}
	*s = Snapshot(v)
	return nil
}

// A null in []int would silently become zero and could fabricate a tie.
func completeScores(values []*int) []int {
	var scores [4]int
	if len(values) != len(scores) {
		return nil
	}
	for seat, value := range values {
		if value == nil {
			return nil
		}
		scores[seat] = *value
	}
	return scores[:]
}

type Event struct {
	Seq  int64  `json:"seq"`
	Type string `json:"type"`
}

type Action struct {
	Action string
	Tile   string
	Tiles  [2]string
}

func (a Action) MarshalJSON() ([]byte, error) {
	wire := struct {
		Action string   `json:"action"`
		Tile   string   `json:"tile,omitempty"`
		Tiles  []string `json:"tiles,omitempty"`
	}{
		Action: a.Action,
		Tile:   a.Tile,
	}
	if a.Tiles[0] != "" && a.Tiles[1] != "" {
		wire.Tiles = []string{a.Tiles[0], a.Tiles[1]}
	}
	return json.Marshal(wire)
}

func (a *Action) UnmarshalJSON(data []byte) error {
	var wire struct {
		Action string   `json:"action"`
		Tile   string   `json:"tile"`
		Tiles  []string `json:"tiles"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	a.Action = wire.Action
	a.Tile = wire.Tile
	a.Tiles = [2]string{}
	if len(wire.Tiles) >= 2 {
		a.Tiles[0], a.Tiles[1] = wire.Tiles[0], wire.Tiles[1]
	}
	return nil
}

type Notice struct {
	Seq        int64     `json:"seq"`
	Closed     bool      `json:"closed"`
	ReceivedAt time.Time `json:"-"` // Local frame observation, set only when measuring.
}
