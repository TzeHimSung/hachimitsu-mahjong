package bot

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestGameAuthFailureInterruptsRoomRead(t *testing.T) {
	blocked := make(chan struct{})
	var once sync.Once
	polls := 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch {
		case strings.HasSuffix(q.URL.Path, "/notify"):
			silentStream(w, q)
		case strings.HasSuffix(q.URL.Path, "/state"):
			select {
			case <-blocked:
			case <-q.Context().Done():
				return
			}
			w.WriteHeader(401)
			jsonOut(w, map[string]string{"code": "UNAUTHORIZED"})
		default:
			polls++
			if polls == 1 {
				jsonOut(w, map[string]any{"status": "running", "my_games": []map[string]string{{"game_id": "g", "status": "running"}}})
				return
			}
			once.Do(func() { close(blocked) })
			<-q.Context().Done()
		}
	})
	r.roomPoll = 10 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 850*time.Millisecond)
	defer cancel()
	err := r.follow(ctx, "r", false)
	var e *platform.APIError
	if !errors.As(err, &e) || e.Status != 401 || ctx.Err() != nil {
		t.Fatalf("err=%v, context=%v", err, ctx.Err())
	}
}

func TestFinalNoticeInterruptsActionBackoff(t *testing.T) {
	attempted := make(chan struct{})
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch {
		case strings.HasSuffix(q.URL.Path, "/notify"):
			w.Header().Set("Content-Type", "text/event-stream")
			w.(http.Flusher).Flush()
			select {
			case <-attempted:
			case <-q.Context().Done():
				return
			}
			time.Sleep(30 * time.Millisecond)
			_, _ = w.Write([]byte("data: {\"seq\":4,\"closed\":true}\n\n"))
			w.(http.Flusher).Flush()
		case strings.HasSuffix(q.URL.Path, "/action"):
			close(attempted)
			w.Header().Set("Retry-After", "60")
			w.WriteHeader(429)
			jsonOut(w, map[string]string{"code": "RATE_LIMITED"})
		default:
			jsonOut(w, frame(2, 1, "response_peng", ""))
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 750*time.Millisecond)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil || ctx.Err() != nil {
		t.Fatalf("err=%v context=%v", err, ctx.Err())
	}
}

func TestCompletingAPartialSnapshotDoesNotReopenAWindow(t *testing.T) {
	reads, posts := 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		if q.URL.Query().Get("seq") != "0" {
			jsonOut(w, map[string]any{"seq": 11, "events": []map[string]any{{"type": "pass", "seq": 11}}})
			return
		}
		reads++
		if reads > 3 {
			jsonOut(w, map[string]bool{"finished": true})
			return
		}
		seq := 10
		if reads == 3 {
			seq = 11
		}
		f := frame(seq, 1, "response_chi", "")
		if reads >= 2 {
			s := f["snapshot"].(map[string]any)
			s["wall_remaining"] = 50
			s["last_discard"] = "3b"
			s["discards"] = [][]string{{"3b"}, {}, {}, {}}
			s["melds"] = [][]any{{}, {}, {}, {}}
		}
		jsonOut(w, f)
	})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil || posts != 1 {
		t.Fatalf("err=%v posts=%d", err, posts)
	}
}

func TestUncertainSubmissionKeepsOriginalWatermark(t *testing.T) {
	frames := []map[string]any{frame(20, 1, "response_peng", ""), frame(21, 1, "response_peng", ""), frame(21, 1, "response_chi", ""), {"finished": true}}
	reads, posts := 0, 0
	run := testRunner(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/notify") {
			silentStream(w, r)
			return
		}
		switch {
		case strings.HasSuffix(r.URL.Path, "/action"):
			posts++
			if posts == 1 {
				w.WriteHeader(504)
				jsonOut(w, map[string]string{"code": "ACTION_UNCONFIRMED"})
			} else {
				jsonOut(w, map[string]bool{"ok": true})
			}
		case r.URL.Query().Get("seq") == "0":
			jsonOut(w, frames[min(reads, len(frames)-1)])
			reads++
		default:
			jsonOut(w, map[string]any{"seq": 21, "events": []map[string]any{{"seq": 21, "type": "pass"}}})
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := run.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	if posts != 2 {
		t.Fatalf("got %d posts; peng and new chi both need a pass", posts)
	}
}

func TestPendingOrShortDeltaCannotConsumeUnknownHistory(t *testing.T) {
	for _, pending := range []bool{false, true} {
		reads, deltas, posts := 0, 0, 0
		r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
			if strings.HasSuffix(q.URL.Path, "/notify") {
				silentStream(w, q)
				return
			}
			switch {
			case strings.HasSuffix(q.URL.Path, "/action"):
				posts++
				jsonOut(w, map[string]bool{"ok": true})
			case q.URL.Query().Get("seq") == "0":
				reads++
				if reads > 4 {
					jsonOut(w, map[string]bool{"finished": true})
					return
				}
				seq := 10
				if reads > 1 {
					seq = 12
				}
				jsonOut(w, frame(seq, 1, "response_chi", ""))
			default:
				deltas++
				if deltas == 1 {
					jsonOut(w, map[string]any{"pending": pending, "seq": 11, "events": []any{}})
					return
				}
				jsonOut(w, map[string]any{"seq": 12, "events": []map[string]any{{"seq": 11, "type": "pass"}, {"seq": 12, "type": "tile_discarded"}}})
			}
		})
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		err := r.play(ctx, "g")
		cancel()
		if err != nil || posts != 2 {
			t.Fatalf("pending=%v err=%v posts=%d deltas=%d", pending, err, posts, deltas)
		}
	}
}

func TestZeroCursorCanRecoverTheNextIdenticalDraw(t *testing.T) {
	reads, posts := 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		if q.URL.Query().Get("seq") != "0" {
			jsonOut(w, map[string]any{"seq": 8, "events": []map[string]any{{"seq": 6, "type": "tile_discarded"}, {"seq": 8, "type": "tile_drawn"}}})
			return
		}
		reads++
		if reads > 3 {
			jsonOut(w, map[string]bool{"finished": true})
			return
		}
		seq := 0
		if reads > 1 {
			seq = 8
		}
		jsonOut(w, frame(seq, 1, "draw", "1w"))
	})
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil || posts != 2 {
		t.Fatalf("err=%v posts=%d", err, posts)
	}
}

func TestFinalNoticeCannotSubmitStaleAction(t *testing.T) {
	terminal := make(chan struct{})
	var lock sync.Mutex
	posts := 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch {
		case strings.HasSuffix(q.URL.Path, "/notify"):
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("data: {\"seq\":4,\"closed\":true}\n\n"))
			w.(http.Flusher).Flush()
			close(terminal)
		case strings.HasSuffix(q.URL.Path, "/action"):
			lock.Lock()
			posts++
			lock.Unlock()
			jsonOut(w, map[string]bool{"ok": true})
		default:
			select {
			case <-terminal:
			case <-q.Context().Done():
				return
			}
			time.Sleep(50 * time.Millisecond)
			jsonOut(w, frame(3, 1, "draw", "1t"))
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 800*time.Millisecond)
	defer cancel()
	err := r.play(ctx, "g")
	lock.Lock()
	defer lock.Unlock()
	if err != nil || posts != 0 {
		t.Fatalf("closed stream: err=%v, stale posts=%d", err, posts)
	}
}

func TestPrivateReadyImmediatelyDiscoversTenOpeningWindows(t *testing.T) {
	var mu sync.Mutex
	var opened time.Time
	ready := false
	ids := strings.Fields("a b c d e f g h i j")
	receipts := map[string]time.Duration{}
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
			var games []map[string]string
			if ready {
				if opened.IsZero() {
					opened = time.Now()
				} else {
					for _, id := range ids {
						games = append(games, map[string]string{"game_id": id})
					}
				}
			}
			jsonOut(w, map[string]any{"user_id": "self", "tournament_id": "room", "active_games": games})
		case "/api/tournaments/me/rules":
			jsonOut(w, map[string]any{"config": map[string]int{"M": 10, "Rounds": 1}})
		case "/api/tournaments/me/ready":
			ready = true
			jsonOut(w, map[string]bool{"ok": true})
		case "/api/tournaments/room":
			status := "registering"
			if ready {
				status = "running"
			}
			if len(receipts) == 10 {
				status = "finished"
			}
			jsonOut(w, map[string]any{"kind": "test", "status": status, "config": map[string]int{"M": 10}, "my_games": ids})
		default:
			a := strings.Split(p, "/")
			id := a[3]
			if a[4] == "action" {
				receipts[id] = time.Since(opened)
				jsonOut(w, map[string]bool{"ok": true})
			} else if _, ok := receipts[id]; ok {
				jsonOut(w, map[string]bool{"finished": true})
			} else {
				jsonOut(w, frame(2, 1, "response_peng", ""))
			}
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := r.Run(ctx, "test-room"); err != nil {
		t.Fatal(err)
	}
	for id, d := range receipts {
		if d >= time.Second {
			t.Errorf("late first window at %s: %s", id, d)
		}
	}
}

func TestReadRecoveryAndConflictWithoutCode(t *testing.T) {
	reads, posts := 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			if posts == 1 {
				w.WriteHeader(409)
				return
			}
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		reads++
		switch reads {
		case 1:
			w.WriteHeader(500)
		case 2:
			jsonOut(w, map[string]bool{"pending": true})
		case 3, 4:
			jsonOut(w, frame(1, 1, "response_chi", ""))
		case 5:
			jsonOut(w, frame(2, 1, "draw", "2b"))
		default:
			jsonOut(w, map[string]bool{"finished": true})
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil || posts != 2 {
		t.Fatalf("err=%v posts=%d", err, posts)
	}
}

func TestGapRefreshUsesNewRoundAndStableBoardNeedsNoDelta(t *testing.T) {
	reads, deltas, posts := 0, 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		if q.URL.Query().Get("seq") != "0" {
			deltas++
			jsonOut(w, map[string]any{"seq": 8, "gap": true, "snapshot": frame(8, 2, "draw", "1b")["snapshot"]})
			return
		}
		reads++
		switch reads {
		case 1:
			jsonOut(w, frame(3, 1, "response_chi", ""))
		case 2:
			jsonOut(w, frame(8, 1, "response_chi", ""))
		case 3, 4:
			f := frame(8+reads, 2, "draw", "1b")
			s := f["snapshot"].(map[string]any)
			s["discards"] = [][]string{{}, {}, {}, {}}
			s["melds"] = [][]any{{}, {}, {}, {}}
			s["wall_remaining"] = 83
			jsonOut(w, f)
		default:
			jsonOut(w, map[string]bool{"finished": true})
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil || posts != 2 || deltas != 1 {
		t.Fatalf("err=%v posts=%d deltas=%d", err, posts, deltas)
	}
}
