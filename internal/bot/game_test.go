package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func testRunner(t *testing.T, handler http.HandlerFunc) *Runner {
	t.Helper()
	server := httptest.NewServer(handler)
	client := platform.NewClient(server.URL, "local-test-seat")
	t.Cleanup(func() { client.Close(); server.Close() })
	run := NewRunner(client, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if m := os.Getenv("HACHIMITSU_TEST_POLL_MODE"); m != "" {
		if err := run.SetPollMode(m); err != nil {
			t.Fatal(err)
		}
	}
	return run
}

func jsonOut(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func frame(seq int, round int, phase, tile string) map[string]any {
	return map[string]any{"seq": seq, "snapshot": map[string]any{"round_no": round, "phase": phase, "seat": 0, "turn": 0, "drawn_tile": tile, "responding_seats": []int{0}}}
}

func finalFrame(seq int64) platform.State {
	return platform.State{Seq: seq, Finished: true, Snapshot: &platform.Snapshot{
		RoundNo: 1, Seat: 0, Phase: "finished", Scores: []int{0, 0, 0, 0},
	}}
}

func silentStream(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.(http.Flusher).Flush()
	<-r.Context().Done()
}

func TestWindowsUseTheTriggerNotEverySeq(t *testing.T) {
	frames := []map[string]any{
		frame(10, 1, "response_peng", ""), frame(10, 1, "response_peng", ""),
		frame(11, 1, "response_peng", ""),                       // another seat passed, same window
		frame(13, 1, "response_peng", ""),                       // a new discard with the same face and phase
		frame(13, 1, "response_chi", ""),                        // same discard, different window, even at the same seq
		frame(14, 1, "settled", ""), frame(14, 2, "draw", "3w"), // new deal emits no tile_drawn
		{"seq": 16, "finished": true},
	}
	var mu sync.Mutex
	index := 0
	var actions []platform.Action
	client := testRunner(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/notify") {
			silentStream(w, r)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch {
		case strings.HasSuffix(r.URL.Path, "/action"):
			var a platform.Action
			_ = json.NewDecoder(r.Body).Decode(&a)
			actions = append(actions, a)
			jsonOut(w, map[string]bool{"ok": true})
		case r.URL.Query().Get("seq") == "0":
			jsonOut(w, frames[min(index, len(frames)-1)])
			index++
		default:
			since, _ := strconv.Atoi(r.URL.Query().Get("seq"))
			current := frames[index-1]["seq"].(int)
			var events []map[string]any
			for n := since + 1; n <= current; n++ {
				kind := "pass"
				if n == 12 {
					kind = "tile_discarded"
				}
				events = append(events, map[string]any{"seq": n, "type": kind})
			}
			jsonOut(w, map[string]any{"seq": current, "events": events})
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := client.play(ctx, "one"); err != nil {
		t.Fatal(err)
	}
	want := []platform.Action{{Action: "pass"}, {Action: "pass"}, {Action: "pass"}, {Action: "discard", Tile: "3w"}}
	if !reflect.DeepEqual(actions, want) {
		t.Fatalf("sent %v, want %v", actions, want)
	}
}

func TestActionRecoveryNeverReplays(t *testing.T) {
	for _, status := range []int{409, 504} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			frames := []map[string]any{frame(20, 1, "response_peng", ""), frame(20, 1, "response_peng", ""), frame(21, 1, "response_peng", ""), frame(22, 1, "draw", "白"), {"finished": true, "seq": 23}}
			i := 0
			var mu sync.Mutex
			var actions []platform.Action
			run := testRunner(t, func(w http.ResponseWriter, r *http.Request) {
				if strings.HasSuffix(r.URL.Path, "/notify") {
					silentStream(w, r)
					return
				}
				mu.Lock()
				defer mu.Unlock()
				switch {
				case strings.HasSuffix(r.URL.Path, "/action"):
					var a platform.Action
					_ = json.NewDecoder(r.Body).Decode(&a)
					actions = append(actions, a)
					if len(actions) == 1 {
						code := "INVALID_ACTION"
						if status == 504 {
							code = "ACTION_UNCONFIRMED"
						}
						w.WriteHeader(status)
						jsonOut(w, map[string]string{"code": code})
						return
					}
					jsonOut(w, map[string]bool{"ok": true})
				case r.URL.Query().Get("seq") == "0":
					jsonOut(w, frames[min(i, len(frames)-1)])
					i++
				default:
					jsonOut(w, map[string]any{"seq": 21, "events": []map[string]any{{"seq": 21, "type": "pass"}}})
				}
			})
			ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
			defer cancel()
			if err := run.play(ctx, "one"); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(actions, []platform.Action{{Action: "pass"}, {Action: "discard", Tile: "白"}}) {
				t.Fatalf("actions: %v", actions)
			}
		})
	}
}

func TestMissingDrawRefreshesWithoutGuessing(t *testing.T) {
	var mu sync.Mutex
	reads := 0
	var actions []platform.Action
	run := testRunner(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/notify") {
			silentStream(w, r)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if strings.HasSuffix(r.URL.Path, "/action") {
			var a platform.Action
			_ = json.NewDecoder(r.Body).Decode(&a)
			actions = append(actions, a)
			jsonOut(w, map[string]bool{})
			return
		}
		reads++
		if reads > 3 {
			jsonOut(w, map[string]any{"finished": true})
			return
		}
		f := frame(0, 1, "draw", "")
		s := f["snapshot"].(map[string]any)
		s["my_hand"] = []string{"1b", "2w"}
		if reads == 3 {
			s["drawn_tile"] = "2w"
		}
		jsonOut(w, f)
	})
	run.fallback = time.Second
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := run.play(ctx, "dealer"); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(actions, []platform.Action{{Action: "discard", Tile: "2w"}}) {
		t.Fatalf("actions %v", actions)
	}
}

func TestTenLiveWindowsWithinDeadlineAndStateBudget(t *testing.T) {
	runTenWindows(t, "", 0, os.Getenv("HACHIMITSU_FIXTURE_TRACE_DIR"))
}

func TestTenWindowsBothModesWithNetworkDelay(t *testing.T) {
	for _, mode := range []string{"legacy", "adaptive"} {
		t.Run(mode, func(t *testing.T) {
			dir := os.Getenv("HACHIMITSU_SPEED_FIXTURE_DIR")
			if dir != "" {
				dir = filepath.Join(dir, "ten", mode)
			}
			runTenWindows(t, mode, 40*time.Millisecond, dir)
		})
	}
}

func runTenWindows(t *testing.T, mode string, rtt time.Duration, dir string) {
	t.Helper()
	const games = 10
	var mu sync.Mutex
	var reads []time.Time
	seen := map[string]bool{}
	streams := map[string]bool{}
	receipts := map[string]time.Time{}
	open, allSeen := make(chan struct{}), make(chan struct{})
	opened := false
	serve := func(w http.ResponseWriter, r *http.Request) {
		parts := strings.Split(r.URL.Path, "/")
		id, op := parts[3], parts[4]
		if op == "notify" {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"seq\":1}\n\n")
			w.(http.Flusher).Flush()
			mu.Lock()
			streams[id] = true
			mu.Unlock()
			select {
			case <-open:
			case <-r.Context().Done():
				return
			}
			fmt.Fprint(w, "data: {\"seq\":2}\n\ndata: {\"seq\":2}\n\n")
			w.(http.Flusher).Flush()
			<-r.Context().Done()
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if op == "action" {
			var a map[string]string
			_ = json.NewDecoder(r.Body).Decode(&a)
			if !reflect.DeepEqual(a, map[string]string{"action": "pass"}) {
				t.Errorf("invalid pass: %v", a)
			}
			if _, dup := receipts[id]; dup {
				t.Errorf("duplicate pass %s", id)
			}
			receipts[id] = time.Now()
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		reads = append(reads, time.Now())
		if _, ok := receipts[id]; ok {
			jsonOut(w, map[string]any{"finished": true, "seq": 3})
			return
		}
		if !opened {
			seen[id] = true
			if len(seen) == games && len(streams) == games {
				select {
				case <-allSeen:
				default:
					close(allSeen)
				}
			}
			jsonOut(w, frame(1, 1, "deal", ""))
			return
		}
		jsonOut(w, frame(2, 1, "response_peng", ""))
	}
	run := testRunner(t, func(w http.ResponseWriter, r *http.Request) {
		if rtt == 0 || strings.HasSuffix(r.URL.Path, "/notify") {
			serve(w, r)
			return
		}
		time.Sleep(rtt / 2)
		buf := httptest.NewRecorder()
		serve(buf, r)
		time.Sleep(rtt / 2)
		for name, v := range buf.Header() {
			w.Header()[name] = v
		}
		w.WriteHeader(buf.Code)
		_, _ = w.Write(buf.Body.Bytes())
	})
	if mode != "" {
		if err := run.SetPollMode(mode); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
	defer cancel()
	ctx, trace := captureTrace(t, ctx, dir)
	done := make(chan error, games)
	for n := range games {
		go func() { done <- run.play(ctx, strconv.Itoa(n)) }()
	}
	select {
	case <-allSeen:
	case <-ctx.Done():
		t.Fatal("did not attach all ten tables")
	}
	mu.Lock()
	start := time.Now()
	opened = true
	close(open)
	mu.Unlock()
	for range games {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	sort.Slice(reads, func(i, j int) bool { return reads[i].Before(reads[j]) })
	for n := 15; n < len(reads); n++ {
		if elapsed := reads[n].Sub(reads[n-15]); elapsed < time.Second-8*time.Millisecond {
			t.Fatalf("16 state reads in %s", elapsed)
		}
	}
	if len(receipts) != games {
		t.Fatalf("received %d passes", len(receipts))
	}
	var last time.Duration
	for id, at := range receipts {
		latency := at.Sub(start)
		if latency >= time.Second {
			t.Errorf("game %s late: %s", id, latency)
		}
		last = max(last, latency)
	}
	t.Logf("10/10 passes; slowest receipt %s; %d state reads", last, len(reads))
	passes := 0
	for _, e := range trace() {
		if e.Kind == "action" && e.Op == "pass" && e.Outcome == "ok" {
			passes++
		}
		if e.Kind == "end" && e.Dropped != 0 {
			t.Errorf("lost %d diagnostic rows", e.Dropped)
		}
	}
	if passes != games {
		t.Fatalf("traced %d passes", passes)
	}
}
