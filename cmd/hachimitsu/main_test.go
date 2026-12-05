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
