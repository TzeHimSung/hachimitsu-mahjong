package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func TestUsageAndTokenAreLocal(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		token string
		code  int
	}{
		{nil, "", 2}, {[]string{"--help"}, "", 0}, {[]string{"play"}, "", 2}, {[]string{"check"}, "", 2},
		{[]string{"check", "secret-argument"}, "secret-env", 2},
	} {
		var out bytes.Buffer
		code := run(context.Background(), tc.args, tc.token, &out)
		if code != tc.code || out.Len() == 0 || strings.Contains(out.String(), "secret-") {
			t.Fatalf("run %v: code %d, output %q", tc.args, code, out.String())
		}
	}
}

func TestReportOfflineWithoutToken(t *testing.T) {
	dir := t.TempDir()
	r, err := timing.Open(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	timing.Emit(timing.WithRecorder(context.Background(), r), timing.Event{Kind: "http", Op: "me", Outcome: "ok", US: map[string]int64{"total": 14000}})
	if err = r.Close(); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if n := run(context.Background(), []string{"timing-report", "--trace-dir", dir}, "", &out); n != 0 || !strings.Contains(out.String(), "me") {
		t.Fatalf("code=%d output=%s", n, out.String())
	}
}

func TestTracePathFailureBeforeMatch(t *testing.T) {
	file := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(file, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	code := run(context.Background(), []string{"match-once", "--trace-dir", file}, "test-sentinel", &out)
	if code != 1 || strings.Contains(out.String(), "test-sentinel") || !strings.Contains(out.String(), "timing") {
		t.Fatalf("code=%d output=%s", code, out.String())
	}
}

func TestSpeedFlagsDoNotAdmitByAccident(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		valid bool
	}{
		{[]string{"check", "--compare-routes"}, true}, {[]string{"check", "--route", "direct"}, true},
		{[]string{"test-room", "--poll-mode", "adaptive", "--route", "env"}, true},
		{[]string{"match-once", "--poll-mode", "legacy"}, true},
		{[]string{"match-once", "--compare-routes"}, false}, {[]string{"test-room", "--route", "secret-address"}, false},
		{[]string{"check", "--compare-routes", "--route", "direct"}, false}, {[]string{"check", "--poll-mode", "adaptive"}, false},
		{[]string{"match-once", "--poll-mode", "secret-mode"}, false},
		{[]string{"test-room", "--state-cache", "etag"}, true}, {[]string{"match-once", "--state-cache", "off"}, true},
		{[]string{"check", "--state-cache", "etag"}, false}, {[]string{"test-room", "--state-cache", "unknown"}, false},
		{[]string{"test-room", "--strategy", "math"}, true}, {[]string{"test-room", "--strategy", "tsumogiri"}, true},
		{[]string{"match-once", "--strategy", "math", "--rooms", "20"}, true},
		{[]string{"check", "--strategy", "math"}, false}, {[]string{"test-room", "--strategy", "secret-strat"}, false},
		{[]string{"match-once", "--rooms", "0"}, false}, {[]string{"match-once", "--rooms", "-2"}, false},
		{[]string{"match-once", "--target-elo", "0"}, true}, {[]string{"match-once", "--target-elo", "1750"}, true},
		{[]string{"match-once", "--target-elo", "-1"}, false}, {[]string{"test-room", "--target-elo", "1750"}, false},
		{[]string{"check", "--target-elo", "1750"}, false},
		{[]string{"test-room", "--rooms", "2"}, false}, {[]string{"check", "--rooms", "2"}, false},
		{[]string{"test-room", "--replay-dir", "replays"}, true}, {[]string{"match-once", "--replay-dir", "replays"}, true},
		{[]string{"check", "--replay-dir", "replays"}, false},
	} {
		var out bytes.Buffer
		if code := run(context.Background(), tc.args, "", &out); code != 2 || strings.Contains(out.String(), "secret-") || strings.Contains(out.String(), "not set") != tc.valid {
			t.Fatalf("%v code=%d: %s", tc.args, code, out.String())
		}
	}
}

func TestTargetELOCLIStopsOnUpdatedRatingBeforeGameCount(t *testing.T) {
	var postRoomReads, posts atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == "GET" && r.URL.Path == "/api/me":
			rating := 1600
			if posts.Load() > 0 {
				postRoomReads.Add(1)
				rating = 1750
			}
			fmt.Fprintf(w, `{"user_id":"local","elo":{"rating":%d,"games_played":8}}`, rating)
		case r.Method == "POST" && r.URL.Path == "/api/match":
			if n := posts.Add(1); n != 1 {
				t.Errorf("unexpected match %d", n)
			}
			fmt.Fprint(w, `{"room_id":"one"}`)
		case r.Method == "GET" && r.URL.Path == "/api/tournaments/one":
			fmt.Fprint(w, `{"status":"finished"}`)
		default:
			http.Error(w, "unexpected request", http.StatusBadRequest)
		}
	}))
	defer s.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	var log bytes.Buffer
	code := runWithOrigin(ctx, s.URL, []string{"match-once", "--rooms", "3", "--target-elo", "1750"}, "local", io.Discard, &log)
	if code != 0 || postRoomReads.Load() != 1 || posts.Load() != 1 || !strings.Contains(log.String(), "settled=false") {
		t.Fatalf("exit=%d post-room reads=%d posts=%d log=%s", code, postRoomReads.Load(), posts.Load(), log.String())
	}
}

func TestTargetELOCLIExitsWithoutMatch(t *testing.T) {
	var gets atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/me" || r.Method != "GET" {
			t.Errorf("unexpected admission: %s %s", r.Method, r.URL)
			w.WriteHeader(400)
			return
		}
		gets.Add(1)
		fmt.Fprint(w, `{"user_id":"local","elo":{"rating":1750,"games_played":0}}`)
	}))
	defer s.Close()
	for _, tc := range []struct {
		target     string
		code, gets int
	}{{"-1", 2, 0}, {"1750", 0, 1}} {
		var log bytes.Buffer
		code := runWithOrigin(t.Context(), s.URL, []string{"match-once", "--target-elo", tc.target}, "local", io.Discard, &log)
		if code != tc.code || int(gets.Load()) != tc.gets {
			t.Fatalf("target=%s exit=%d gets=%d log=%s", tc.target, code, gets.Load(), &log)
		}
	}
}

type drainObserver struct{ drained chan struct{} }

func (w drainObserver) Write(b []byte) (int, error) {
	if bytes.Contains(b, []byte("draining")) {
		select {
		case w.drained <- struct{}{}:
		default:
		}
	}
	return len(b), nil
}

func TestMatchInterruptsFinishOrForceCancel(t *testing.T) {
	for _, force := range []bool{false, true} {
		t.Run(fmt.Sprint("force=", force), func(t *testing.T) {
			playing, finish := make(chan struct{}), make(chan struct{})
			var posts, archives atomic.Int32
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
				switch q.URL.Path {
				case "/api/me":
					fmt.Fprint(w, `{"user_id":"local"}`)
				case "/api/match":
					posts.Add(1)
					fmt.Fprint(w, `{"room_id":"one"}`)
				case "/api/tournaments/one":
					close(playing)
					select {
					case <-finish:
						fmt.Fprint(w, `{"status":"finished"}`)
					case <-q.Context().Done():
					}
				case "/api/test-rooms/one/games":
					archives.Add(1)
					fmt.Fprint(w, `[]`)
				default:
					t.Errorf("unexpected %s", q.URL)
					w.WriteHeader(404)
				}
			}))
			defer s.Close()
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			sig, done := make(chan os.Signal, 2), make(chan int, 1)
			log := drainObserver{make(chan struct{}, 1)}
			dir := t.TempDir()
			go func() {
				done <- runWithSignals(ctx, s.URL, []string{"match-once", "--rooms", "3", "--replay-dir", dir}, "local", io.Discard, log, sig)
			}()
			select {
			case <-playing:
			case <-ctx.Done():
				t.Fatal("no admitted room")
			}
			sig <- os.Interrupt
			select {
			case <-log.drained:
			case <-ctx.Done():
				t.Fatal("first interrupt not processed")
			}
			want, wantArchived := 0, int32(1)
			if force {
				sig <- os.Interrupt
				want, wantArchived = 130, 0
			} else {
				close(finish)
			}
			if code := <-done; code != want || posts.Load() != 1 || archives.Load() != wantArchived || ctx.Err() != nil {
				t.Fatalf("exit=%d posts=%d archives=%d ctx=%v", code, posts.Load(), archives.Load(), ctx.Err())
			}
		})
	}
}

func TestPrivateRoomInterruptBoundaries(t *testing.T) {
	for _, stage := range []string{"identity", "before_ready", "ready_in_flight", "ready_reply_lost", "already_running", "force_running"} {
		t.Run(stage, func(t *testing.T) {
			interruptAt, release := make(chan struct{}), make(chan struct{})
			var roomGET, ready, archived atomic.Int32
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
				pause := func() {
					close(interruptAt)
					select {
					case <-release:
					case <-q.Context().Done():
					}
				}
				switch q.URL.Path {
				case "/api/me":
					if stage == "identity" {
						pause()
					}
					fmt.Fprint(w, `{"user_id":"local","tournament_id":"private"}`)
				case "/api/tournaments/private":
					n := roomGET.Add(1)
					status := "registering"
					if stage == "already_running" || stage == "force_running" {
						status = "running"
						if n > 1 {
							status = "finished"
						}
					}
					if ready.Load() > 0 {
						status = "finished"
					}
					if stage == "before_ready" && n == 2 {
						pause()
					}
					fmt.Fprintf(w, `{"kind":"test","status":"%s","config":{"M":1}}`, status)
				case "/api/tournaments/me/rules":
					if stage == "already_running" || stage == "force_running" {
						pause()
					}
					fmt.Fprint(w, `{"config":{"M":1}}`)
				case "/api/tournaments/me/ready":
					ready.Add(1)
					if stage == "ready_in_flight" || stage == "ready_reply_lost" {
						pause()
					}
					if stage == "ready_reply_lost" {
						http.Error(w, "upstream reply lost", http.StatusBadGateway)
						return
					}
					fmt.Fprint(w, `{}`)
				case "/api/test-rooms/private/games":
					archived.Add(1)
					fmt.Fprint(w, `[]`)
				default:
					t.Errorf("unexpected %s", q.URL)
					w.WriteHeader(404)
				}
			}))
			defer s.Close()
			resume := sync.OnceFunc(func() { close(release) })
			defer resume()
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			sig, done := make(chan os.Signal, 2), make(chan int, 1)
			log := drainObserver{make(chan struct{}, 1)}
			dir := t.TempDir()
			go func() {
				done <- runWithSignals(ctx, s.URL, []string{"test-room", "--replay-dir", dir}, "local", io.Discard, log, sig)
			}()
			select {
			case <-interruptAt:
			case <-ctx.Done():
				t.Fatal("did not reach boundary")
			}
			sig <- os.Interrupt
			select {
			case <-log.drained:
			case <-ctx.Done():
				t.Fatal("first interrupt not processed")
			}
			wantCode, wantReady, wantArchives := 0, int32(0), int32(0)
			switch stage {
			case "already_running", "ready_in_flight", "ready_reply_lost":
				wantArchives = 1
				if stage == "ready_in_flight" || stage == "ready_reply_lost" {
					wantReady = 1
				}
				resume()
			case "force_running":
				wantCode = 130
				sig <- os.Interrupt
			}
			if code := <-done; code != wantCode || ready.Load() != wantReady || archived.Load() != wantArchives || ctx.Err() != nil {
				t.Fatalf("exit=%d ready=%d archives=%d ctx=%v", code, ready.Load(), archived.Load(), ctx.Err())
			}
		})
	}
}

func TestCheckAndCompareLocalExitCodes(t *testing.T) {
	for _, tc := range []struct {
		status  int
		compare bool
		want    int
	}{
		{200, false, 0}, {401, false, 1}, {200, true, 0}, {401, true, 1}, {429, true, 1},
	} {
		var calls atomic.Int32
		s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			if r.URL.Path != "/api/me" || r.Method != "GET" {
				t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
			}
			w.WriteHeader(tc.status)
			fmt.Fprint(w, `{"user_id":"local"}`)
		}))
		args := []string{"check"}
		if tc.compare {
			args = append(args, "--compare-routes")
		}
		var out, logs bytes.Buffer
		code := runWithOrigin(t.Context(), s.URL, args, "local-token", &out, &logs)
		s.Close()
		if code != tc.want || calls.Load() != 1 || tc.compare && !json.Valid(out.Bytes()) || !tc.compare && tc.status == 200 && !strings.Contains(logs.String(), "identity verified") {
			t.Errorf("%+v: code=%d calls=%d stdout=%s stderr=%s", tc, code, calls.Load(), &out, &logs)
		}
	}
}

func TestPrivateCLIWithLocalOrigin(t *testing.T) {
	var ready atomic.Bool
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			fmt.Fprint(w, `{"user_id":"local","tournament_id":"private"}`)
		case "/api/tournaments/private":
			status := "registering"
			if ready.Load() {
				status = "finished"
			}
			fmt.Fprintf(w, `{"kind":"test","status":"%s"}`, status)
		case "/api/tournaments/me/rules":
			fmt.Fprint(w, `{"config":{"M":1}}`)
		case "/api/tournaments/me/ready":
			if r.Method != "POST" || ready.Swap(true) {
				t.Error("invalid ready")
			}
		default:
			t.Errorf("unexpected %s", r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	defer s.Close()
	var logs bytes.Buffer
	if c := runWithOrigin(t.Context(), s.URL, []string{"test-room", "--state-cache", "etag"}, "local-token", io.Discard, &logs); c != 0 || !ready.Load() {
		t.Fatalf("exit=%d %s", c, &logs)
	}
}

func TestTablesAndLogsShareOneWriter(t *testing.T) {
	var dst bytes.Buffer
	w := &lockedWriter{w: &dst}
	log := slog.New(slog.NewTextHandler(w, nil))
	rec, err := timing.Open("", w)
	if err != nil {
		t.Fatal(err)
	}
	ctx := timing.WithRecorder(t.Context(), rec)
	var workers sync.WaitGroup
	for n := range 8 {
		workers.Add(1)
		go func() {
			defer workers.Done()
			game := timing.WithGame(ctx, fmt.Sprint(n))
			for range 15 {
				timing.Emit(game, timing.Event{Kind: "action", Op: "pass", Outcome: "ok", US: map[string]int64{"action": 1}})
				log.Info("sent")
				timing.GameDone(game)
			}
		}()
	}
	workers.Wait()
	if err := rec.Close(); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(dst.String(), "\n")
	count := 0
	for i, l := range lines {
		if strings.HasPrefix(l, "Timing for table") {
			count++
			if i+2 >= len(lines) || !strings.HasPrefix(lines[i+1], "kind/op") || !strings.HasPrefix(lines[i+2], "action/pass") {
				t.Fatalf("interleaved table at line %d", i)
			}
		}
	}
	if count != 8*15 {
		t.Fatalf("lost %d tables", 8*15-count)
	}
}

func TestRLCLIFlagValidation(t *testing.T) {
	var called atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called.Add(1)
		http.Error(w, "should not be reached", 500)
	}))
	defer s.Close()

	// 1. --strategy rl without --model must fail with exit 2 before network.
	var out bytes.Buffer
	if code := runWithOrigin(t.Context(), s.URL, []string{"test-room", "--strategy", "rl"}, "tok", io.Discard, &out); code != 2 {
		t.Fatalf("expected exit 2 without --model, got %d (%s)", code, out.String())
	}
	// 2. --model with --strategy math must fail with exit 2 before network.
	out.Reset()
	if code := runWithOrigin(t.Context(), s.URL, []string{"match-once", "--strategy", "math", "--model", "x.onnx"}, "tok", io.Discard, &out); code != 2 {
		t.Fatalf("expected exit 2 for --model with math strategy, got %d (%s)", code, out.String())
	}
	// 3. --strategy rl with nonexistent model path must fail before network.
	out.Reset()
	if code := runWithOrigin(t.Context(), s.URL, []string{"test-room", "--strategy", "rl", "--model", "does_not_exist.onnx"}, "tok", io.Discard, &out); code != 1 {
		t.Fatalf("expected exit 1 for missing model file, got %d (%s)", code, out.String())
	}
	if called.Load() != 0 {
		t.Fatalf("expected zero HTTP requests, got %d", called.Load())
	}
}
