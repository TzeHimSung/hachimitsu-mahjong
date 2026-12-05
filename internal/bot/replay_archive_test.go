package bot

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timingreport"
)

func TestCaptureFinalSnapshotOnSSECloseUpdatesRound8Score(t *testing.T) {
	var mu sync.Mutex
	acted := false
	sseSendClose := make(chan struct{})

	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/games/g-final/notify":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"seq\":10}\n\n")
			w.(http.Flusher).Flush()
			select {
			case <-sseSendClose:
				fmt.Fprint(w, "data: {\"seq\":11,\"closed\":true}\n\n")
				w.(http.Flusher).Flush()
			case <-q.Context().Done():
			}
		case "/api/games/g-final/action":
			mu.Lock()
			acted = true
			mu.Unlock()
			jsonOut(w, map[string]bool{"ok": true})
			close(sseSendClose)
		case "/api/games/g-final/state":
			mu.Lock()
			done := acted
			mu.Unlock()
			if !done {
				jsonOut(w, map[string]any{
					"seq": 10,
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 8,
						"phase": "draw", "drawn_tile": "9t", "wall_remaining": 40,
						"my_hand":  []string{"1w", "2w", "3w", "4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9t", "9t"},
						"discards": [][]string{{}, {}, {}, {}},
						"melds":    [][]any{{}, {}, {}, {}},
						"scores":   []int{10, -4, -3, -3},
					},
				})
				return
			}
			// Final round-8 settled scores after Hu (+24 -> 34).
			jsonOut(w, map[string]any{
				"seq": 11, "finished": true, "status": "finished",
				"snapshot": map[string]any{
					"seat": 0, "turn": 0, "dealer": 0, "round_no": 8,
					"phase": "finished", "scores": []int{34, -12, -11, -11},
				},
			})
		default:
			w.WriteHeader(404)
		}
	})
	if err := r.SetStrategy(StrategyMath); err != nil {
		t.Fatal(err)
	}
	r.fallback = 30 * time.Millisecond

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stats, err := r.playWithConfig(ctx, "g-final", time.Second, platform.Config{BaseScore: 1, Rounds: 8})
	if err != nil {
		t.Fatalf("playWithConfig: %v", err)
	}
	if !stats.HasScore || stats.Score != 34 || stats.Rank != 1.0 {
		t.Fatalf("expected final round-8 score=34 rank=1.0, got %+v", stats)
	}
}

func TestArchiveRoomReplaysSavesValidTimingReportCompatibleJSON(t *testing.T) {
	replayDir := t.TempDir()
	traceDir := t.TempDir()
	var mu sync.Mutex
	played := false

	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		p := q.URL.Path
		if strings.HasSuffix(p, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch p {
		case "/api/me":
			jsonOut(w, map[string]any{"user_id": "u1", "tournament_id": ""})
		case "/api/match":
			jsonOut(w, map[string]any{"room_id": "room_arc", "config": map[string]any{"M": 1, "Rounds": 1, "BaseScore": 1}})
		case "/api/tournaments/room_arc":
			status := "running"
			if played {
				status = "finished"
			}
			jsonOut(w, map[string]any{
				"kind": "auto", "status": status,
				"config":   map[string]any{"M": 1, "Rounds": 1, "BaseScore": 1},
				"my_games": []map[string]string{{"game_id": "g_arc_0", "status": status}},
				"ranking":  []map[string]any{{"user_id": "u1", "total_score": 24, "rank": 1}},
			})
		case "/api/games/g_arc_0/state":
			if played {
				jsonOut(w, map[string]any{"seq": 2, "finished": true, "status": "finished"})
				return
			}
			jsonOut(w, map[string]any{
				"seq": 1,
				"snapshot": map[string]any{
					"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
					"phase": "draw", "drawn_tile": "9t", "wall_remaining": 60,
					"my_hand":  []string{"1w", "2w", "3w", "4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9t", "9t"},
					"discards": [][]string{{}, {}, {}, {}},
					"melds":    [][]any{{}, {}, {}, {}},
					"scores":   []int{0, 0, 0, 0},
				},
			})
		case "/api/games/g_arc_0/action":
			played = true
			jsonOut(w, map[string]bool{"ok": true})
		case "/api/test-rooms/room_arc/games":
			jsonOut(w, []map[string]any{
				{"batch": 0, "game_id": "g_arc_0", "status": "finished"},
				{"batch": 1, "game_id": "g_other_room", "status": "running"},
			})
		case "/api/test-rooms/room_arc/games/0/events":
			// Deliberately omit top-level game_id to verify ensureReplayGameID injection.
			jsonOut(w, map[string]any{
				"rounds": []map[string]any{{"round_no": 1}},
				"blocks": []map[string]any{
					{
						"round_no": 1,
						"events": []map[string]any{
							{"seq": 1, "type": "tile_drawn", "seat": 0},
							{"seq": 2, "type": "hu", "seat": 0},
							{"seq": 3, "type": "round_ended", "seat": 0, "data": map[string]any{"draw": false}},
						},
					},
				},
			})
		default:
			t.Errorf("unexpected %s", p)
			w.WriteHeader(404)
		}
	})
	if err := r.SetStrategy(StrategyMath); err != nil {
		t.Fatal(err)
	}
	r.SetReplayDir(replayDir)
	r.fallback = 20 * time.Millisecond
	r.roomPoll = 20 * time.Millisecond
	r.roomPause = 10 * time.Millisecond

	rec, err := timing.Open(traceDir, nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(timing.WithRecorder(context.Background(), rec), 5*time.Second)
	defer cancel()
	if err := r.RunMatches(ctx, 1); err != nil {
		t.Fatalf("RunMatches: %v", err)
	}
	if err := rec.Close(); err != nil {
		t.Fatal(err)
	}

	entries, err := os.ReadDir(replayDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("replayDir entries=%v err=%v want 1 file", entries, err)
	}
	data, err := os.ReadFile(filepath.Join(replayDir, entries[0].Name()))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"game_id":"g_arc_0"`) {
		t.Fatalf("expected injected game_id in %s", string(data))
	}

	// Verify timingreport reads the archived replay directory cleanly!
	var report bytes.Buffer
	if err := timingreport.WriteWithOptions(&report, traceDir, timingreport.Options{ReplayDir: replayDir}); err != nil {
		t.Fatalf("timingreport with archived replayDir failed: %v", err)
	}
}

func TestArchiveRoomReplaysResolvesQueueRoomPrefix(t *testing.T) {
	replayDir := t.TempDir()
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/test-rooms/a_real1234/games":
			jsonOut(w, []map[string]any{
				{"batch": 0, "game_id": "a_real1234_r1_b0_t0", "status": "finished"},
			})
		case "/api/test-rooms/a_real1234/games/0/events":
			jsonOut(w, map[string]any{"batch": 0, "blocks": []any{}})
		default:
			w.WriteHeader(404)
		}
	})
	r.SetReplayDir(replayDir)
	r.roomPause = time.Millisecond

	// Queue room ID a_q999999 differs from actual game prefix a_real1234.
	r.archiveRoomReplays(context.Background(), "a_q999999", map[string]bool{
		"a_real1234_r1_b0_t0": true,
	})

	entries, err := os.ReadDir(replayDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("expected 1 archived replay via prefix resolution, got entries=%v err=%v", entries, err)
	}
	if !strings.HasPrefix(entries[0].Name(), "a_real1234_b00_") {
		t.Fatalf("unexpected filename %q", entries[0].Name())
	}
}
