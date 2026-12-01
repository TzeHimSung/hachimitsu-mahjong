package bot

import (
	"errors"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestDecide(t *testing.T) {
	draw := func(tile string) platform.Snapshot {
		return platform.Snapshot{Phase: "draw", Seat: 0, Turn: 0, RoundNo: 1, DrawnTile: tile, MyHand: []string{"9w", tile, "2b"}}
	}
	window := func(phase string, seat int, members ...int) platform.Snapshot {
		return platform.Snapshot{Phase: phase, Seat: seat, RespondingSeats: members}
	}
	for _, tc := range []struct {
		name string
		s    platform.Snapshot
		want platform.Action
		err  error
	}{
		{"dealer direct draw, not first or last", draw("3w"), platform.Action{Action: "discard", Tile: "3w"}, nil},
		{"joker is not special", draw("白"), platform.Action{Action: "discard", Tile: "白"}, nil},
		{"never trade a discard for a kong", platform.Snapshot{Phase: "draw", Seat: 2, Turn: 2, DrawnTile: "1b", MyHand: []string{"1b", "1b", "1b", "1b"}}, platform.Action{Action: "discard", Tile: "1b"}, nil},
		{"decline self-draw by discarding", platform.Snapshot{Phase: "draw", Seat: 1, Turn: 1, DrawnTile: "2w", MyHand: []string{"1w", "2w", "3w", "1b", "2b", "3b", "1t", "2t", "3t", "4w", "5w", "6w", "2w", "2w"}}, platform.Action{Action: "discard", Tile: "2w"}, nil},
		{"missing actual draw", draw(""), platform.Action{}, errMissingDraw},
		{"peng or exposed kong", window("response_peng", 1, 0, 1), platform.Action{Action: "pass"}, nil},
		{"chi", window("response_chi", 2, 2), platform.Action{Action: "pass"}, nil},
		{"other responder", window("response_peng", 1, 0, 2), platform.Action{}, nil},
		{"spectator", window("response_peng", -1, -1), platform.Action{}, nil},
		{"other turn", platform.Snapshot{Phase: "draw", Seat: 0, Turn: 1, DrawnTile: "1w"}, platform.Action{}, nil},
		{"settlement", platform.Snapshot{Phase: "settled", Seat: 0, Turn: 0, DrawnTile: "1w"}, platform.Action{}, nil},
		{"deal", platform.Snapshot{Phase: "deal", Seat: 0, Turn: 0}, platform.Action{}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Decide(tc.s)
			if got != tc.want || !errors.Is(err, tc.err) {
				t.Fatalf("Decide = %+v, %v; want %+v, %v", got, err, tc.want, tc.err)
			}
		})
	}
}
