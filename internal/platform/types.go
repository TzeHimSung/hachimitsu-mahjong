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
	Kind                                                        string
	M, Rounds, PengTimeoutSec, ChiTimeoutSec, DiscardTimeoutSec int
}

type Tournament struct {
	Kind    string `json:"kind"`
	Status  string `json:"status"`
	Config  Config `json:"config"`
	MyGames []Game `json:"my_games"`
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

type Snapshot struct {
	Seat            int                 `json:"seat"`
	Turn            int                 `json:"turn"`
	RoundNo         int                 `json:"round_no"`
	Phase           string              `json:"phase"`
	DrawnTile       string              `json:"drawn_tile"`
	MyHand          []string            `json:"my_hand"`
	RespondingSeats []int               `json:"responding_seats"`
	WallRemaining   *int                `json:"wall_remaining"`
	Discards        [][]string          `json:"discards"`
	Melds           [][]json.RawMessage `json:"melds"`
	LastDiscard     string              `json:"last_discard"`
}

func (s *Snapshot) UnmarshalJSON(data []byte) error {
	// Missing/null seats must never grant seat zero permission to act.
	type wire Snapshot
	v := wire{Seat: -1, Turn: -1}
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
	Action string `json:"action"`
	Tile   string `json:"tile,omitempty"`
}

type Notice struct {
	Seq        int64     `json:"seq"`
	Closed     bool      `json:"closed"`
	ReceivedAt time.Time `json:"-"` // Local frame observation, set only when measuring.
}
