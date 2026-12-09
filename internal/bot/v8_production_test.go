package bot

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

// Feed the archived observer's information through the bot's wire adapter,
// without a runner or HTTP client. Both windows distinguish V8 from V7.
func TestV8ProductionReplayWindows(t *testing.T) {
	raw, err := os.ReadFile("../mathai/testdata/v8_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]mathai.GameView
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		id   string
		seq  int64
		want platform.Action
	}{
		{"r8_1303", 1303, platform.Action{Action: "chi", Tile: "5b", Tiles: [2]string{"3b", "4b"}}},
		{"r16_1217", 1217, platform.Action{Action: "pass"}},
	} {
		t.Run(tc.id, func(t *testing.T) {
			v, ok := cases[tc.id]
			if !ok {
				t.Fatal("missing public replay view")
			}
			s := platform.Snapshot{Seat: v.Seat, Turn: v.LastDiscardSeat, Dealer: v.Dealer, RoundNo: v.RoundNo, Phase: v.Phase, RespondingSeats: []int{v.Seat},
				LastDiscard: v.LastDiscard.String(), LastDiscardSeat: &v.LastDiscardSeat, WallRemaining: &v.WallRemaining, Scores: v.Scores[:],
				God:      &platform.GodState{CatchPlay: v.CatchPlay, CatchPlayKnown: true, GodDiscarderSeat: v.GodDiscarderSeat, ChainCount: v.ChainCount, Baotou: v.PreDrawBaotou},
				Discards: make([][]string, 4), Melds: make([][]json.RawMessage, 4)}
			for tile, n := range v.Hand {
				for range n {
					s.MyHand = append(s.MyHand, mathai.Tile(tile).String())
				}
			}
			for seat := range 4 {
				for _, d := range v.Discards[seat] {
					s.Discards[seat] = append(s.Discards[seat], d.String())
				}
				for _, m := range v.Melds[seat] {
					from := int(m.FromSeat)
					wm := wireMeld{Kind: m.Kind.String(), FromSeat: &from}
					for _, d := range m.Tiles[:m.Len] {
						wm.Tiles = append(wm.Tiles, d.String())
					}
					j, err := json.Marshal(wm)
					if err != nil {
						t.Fatal(err)
					}
					s.Melds[seat] = append(s.Melds[seat], j)
				}
			}
			p := newTablePolicy(DefaultStrategy, platform.Config{Rounds: v.TotalRounds, BaseScore: v.Config.BaseScore, YouCaiBiKao: v.Config.YouCaiBiKao})
			p.observe(&s, tc.seq)
			got, err := p.decide(&s, tc.seq, 0)
			if err != nil || got != tc.want || p.stats.Fallbacks != 0 {
				t.Fatalf("live strategy: %+v, fallback=%d err=%v; want %+v", got, p.stats.Fallbacks, err, tc.want)
			}
		})
	}
}
