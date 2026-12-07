package bot

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestV7PostMeldThroughTablePolicy(t *testing.T) {
	raw, err := os.ReadFile("../mathai/testdata/v7_postmeld.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Source, Gang string
		Seq          int64
		Snapshot     platform.Snapshot
		Before       *struct {
			Seq      int64
			Snapshot platform.Snapshot
			Action   platform.Action
		}
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) < 3 {
		t.Fatalf("need archived chi-to-bu, chi-to-an and peng-to-gang cases; got %d", len(cases))
	}
	for _, c := range cases {
		t.Run(c.Source, func(t *testing.T) {
			if c.Snapshot.DrawnTile != "" {
				t.Fatal("post-meld fixture must not have a drawn tile")
			}
			p := newTablePolicy(StrategyMath, platform.Config{Rounds: 8, BaseScore: 1})
			// Reconnect at the two post-chi snapshots; replay the accepted peng in sequence.
			if b := c.Before; b != nil {
				p.observe(&b.Snapshot, b.Seq)
				a, err := p.decide(&b.Snapshot, b.Seq, 0)
				if err != nil || a != b.Action {
					t.Fatalf("response action=%+v, err=%v; want %+v", a, err, b.Action)
				}
				p.noteAck(&b.Snapshot, a)
			}
			p.observe(&c.Snapshot, c.Seq)
			a, err := p.decide(&c.Snapshot, c.Seq, 0)
			if err != nil || a != (platform.Action{Action: "gang", Tile: c.Gang}) {
				t.Fatalf("action=%+v, err=%v; want gang %s", a, err, c.Gang)
			}
		})
	}
}
