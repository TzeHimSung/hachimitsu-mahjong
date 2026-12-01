package bot

import (
	"errors"
	"slices"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

var errMissingDraw = errors.New("own draw has no drawn_tile")

// Decide never infers a draw from the order of my_hand (including a dealer's opening hand).
func Decide(s platform.Snapshot) (platform.Action, error) {
	if s.Seat < 0 || s.Seat > 3 {
		return platform.Action{}, nil
	}
	switch s.Phase {
	case "draw":
		if s.Turn == s.Seat {
			if s.DrawnTile == "" {
				return platform.Action{}, errMissingDraw
			}
			return platform.Action{Action: "discard", Tile: s.DrawnTile}, nil
		}
	case "response_chi", "response_peng":
		if slices.Contains(s.RespondingSeats, s.Seat) {
			return platform.Action{Action: "pass"}, nil
		}
	}
	return platform.Action{}, nil
}
