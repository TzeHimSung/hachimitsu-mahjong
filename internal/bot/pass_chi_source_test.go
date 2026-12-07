package bot

import (
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestPassChiRequiresKnownDiscardSource(t *testing.T) {
	p := newTablePolicy(StrategyMath, platform.Config{Rounds: 8, BaseScore: 1})
	params := mathai.V6SolverParams()
	params.EnablePassPengChiOption = true
	params.EnablePostMeldGang = true
	params.EnableExactFiniteWall = true
	params.EnableExactCompetingRisk = true
	params.EnableExactBreakCircleFeed = true
	params.EnableExactPiaoStock = true
	params.UseExactDealerPotential = true
	params.ExactDealerPotentialVal = .78
	p.solver = mathai.NewMathSolverWithParams(params)
	wall := 51
	s := platform.Snapshot{Seat: 0, Dealer: 1, RoundNo: 1, Turn: -1, Phase: "response_peng", RespondingSeats: []int{0}, LastDiscard: "2w", WallRemaining: &wall, MyHand: strings.Fields("1w 2w 2w 3w 4w 7w 1b 2b 3b 4t 5t 6t 白")}
	action := func(want string) {
		t.Helper()
		a, err := p.decide(&s, 1, 0)
		if err != nil || a.Action != want {
			t.Fatalf("got %+v, err=%v, want %s", a, err, want)
		}
	}
	action("peng") // Legacy fallback is upstream, but nothing proves it here.
	s.Discards = [][]string{nil, nil, nil, {"2w"}}
	action("pass")
	p.lastDiscardSeat = 3
	s.Discards[1] = []string{"2w"}
	action("peng") // two matching river ends
	source := 3
	s.LastDiscardSeat = &source
	action("pass")
	source = 1
	action("peng")
}
