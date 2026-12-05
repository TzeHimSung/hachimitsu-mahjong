// Package platform implements the authenticated player HTTP API.
package platform

import (
	"encoding/json"
	"time"
)

type Me struct {
	UserID       string `json:"user_id"`
	TournamentID string `json:"tournament_id"`
	ActiveGames  []Game `json:"active_games"`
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
	Kind                                                                   string
	M, Rounds, BaseScore, PengTimeoutSec, ChiTimeoutSec, DiscardTimeoutSec int
	YouCaiBiKao                                                            bool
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
	GodDiscarderSeat int  `json:"god_discarder_seat"`
}

func (g *GodState) UnmarshalJSON(data []byte) error {
	// Missing/null god_discarder_seat must never point to seat zero.
	type wire GodState
	v := wire{GodDiscarderSeat: -1}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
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
	Scores          []int               `json:"scores"`
	HandCounts      []int               `json:"hand_counts"`
	God             *GodState           `json:"god"`
}

func (s *Snapshot) UnmarshalJSON(data []byte) error {
	// Missing/null seats must never grant seat zero permission to act.
	type wire Snapshot
	v := wire{Seat: -1, Turn: -1, Dealer: -1}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	*s = Snapshot(v)
	return nil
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
