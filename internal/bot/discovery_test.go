package bot

import (
	"net/http"
	"slices"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestBatchDiscoveryKeepsHistoryQuietButRechecksNewBareIDs(t *testing.T) {
	var calls int
	var active []string
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if q.URL.Path != "/api/me" {
			t.Errorf("unexpected %s", q.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			return
		}
		calls++
		jsonOut(w, map[string]any{"user_id": "local", "active_games": active})
	})
	d := newRoomDiscovery()
	rows := []platform.Game{{GameID: "old"}, {GameID: "first"}}
	active = []string{"first"}
	resolve := func(want ...string) {
		t.Helper()
		newGames, err := d.resolve(t.Context(), r, "room", rows, 1, time.Now())
		if err != nil || !slices.Equal(newGames, want) {
			t.Fatalf("want %q, got %q, err=%v", want, newGames, err)
		}
	}
	resolve("first")
	resolve()
	if calls != 1 {
		t.Fatalf("fixed complete batch still issuing /me requests: %d", calls)
	}
	rows = append(rows, platform.Game{GameID: "new"})
	resolve()
	active = []string{"new"}
	resolve("new")
	if calls != 3 {
		t.Fatalf("newly added delayed ID not reconciled: calls=%d", calls)
	}
}

func TestMidjoinResolvesOnlyConfirmedEndedWithoutAssumingHistoricalBatch(t *testing.T) {
	now := time.Now()
	me, history := 0, 0
	active := []string{"active"}
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			me++
			jsonOut(w, map[string]any{"user_id": "seat", "active_games": active})
		case "/api/test-rooms/room/games":
			history++
			jsonOut(w, []platform.Game{{GameID: "ended", Status: "finished"}, {GameID: "active", Status: "running"}})
		default:
			t.Errorf("unexpected %s", q.URL.Path)
			w.WriteHeader(404)
		}
	})
	d := newRoomDiscovery()
	rows := []platform.Game{{GameID: "ended"}, {GameID: "active"}}
	for i := 0; i < 9; i++ {
		newGames, err := d.resolve(t.Context(), r, "room", rows, 0, now.Add(time.Duration(i)*time.Second))
		if err != nil || i == 0 && (len(newGames) != 1 || newGames[0] != "active") || i > 0 && len(newGames) != 0 {
			t.Fatalf("round %d: new %v err %v", i, newGames, err)
		}
	}
	if me > 4 || history != 1 {
		t.Fatalf("confirmed ended ID was still looked up: me=%d list=%d", me, history)
	}
	rows = append(rows, platform.Game{GameID: "delayed"})
	if gs, err := d.resolve(t.Context(), r, "room", rows, 0, now.Add(10*time.Second)); len(gs) != 0 || err != nil {
		t.Fatal(gs, err)
	}
	active = append(active, "delayed")
	if gs, err := d.resolve(t.Context(), r, "room", rows, 0, now.Add(11*time.Second)); len(gs) != 1 || gs[0] != "delayed" || err != nil {
		t.Fatal(gs, err)
	}
}

func TestHistoricalTerminalRowCannotCompleteCurrentRoster(t *testing.T) {
	d := newRoomDiscovery()
	r := NewRunner(nil,nil)
	rows := []platform.Game{{GameID:"historic",Status:"finished"},{GameID:"first",Status:"running"}}
	for range 5 {
		if _,err:=d.resolve(t.Context(),r,"room",rows,2,time.Now());err!=nil {t.Fatal(err)}
	}
	if d.complete || d.interval(r,"running",1,2)>r.roomPoll { t.Fatal("terminal history hid a not-yet-listed current game") }
}
