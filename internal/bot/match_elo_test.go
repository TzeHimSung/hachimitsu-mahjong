package bot

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func newMockMatchServer(t *testing.T, ratings []int, advanceGames bool, onMatch func(roomIdx int)) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var matchCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/api/me":
			m := int(matchCount.Load())
			idx := m
			if idx >= len(ratings) {
				idx = len(ratings) - 1
			}
			games := 100
			if advanceGames {
				games += m
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"user_id":       "u-test",
				"tournament_id": "",
				"elo": map[string]any{
					"rating":       ratings[idx],
					"games_played": games,
					"dan_label":    "二段",
				},
			})
		case r.Method == http.MethodPost && r.URL.Path == "/api/match":
			n := int(matchCount.Add(1))
			if onMatch != nil {
				onMatch(n)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"room_id": fmt.Sprintf("room-%d", n),
			})
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/api/tournaments/"):
			_ = json.NewEncoder(w).Encode(map[string]any{
				"kind":   "auto",
				"status": "finished",
				"ranking": []map[string]any{
					{
						"user_id":      "u-test",
						"rank":         1,
						"total_score":  120,
						"place_points": 5.0,
						"god_count":    40,
						"games_played": 80,
					},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &matchCount
}

func TestRunMatchesNegativeRoomsRejected(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("unexpected network call %s for invalid rooms", r.URL.Path)
		http.Error(w, "unexpected", http.StatusInternalServerError)
	}))
	defer srv.Close()

	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()

	r := NewRunner(c, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	if err := r.RunMatches(context.Background(), -1); err == nil {
		t.Fatalf("expected error for rooms=-1")
	}
}

func TestRunMatchesUnlimitedUntilTargetELO(t *testing.T) {
	// Startup rating 1600 -> after room 1: 1680 -> after room 2: 1730 -> after room 3: 1755 (>= 1750).
	srv, matchCount := newMockMatchServer(t, []int{1600, 1680, 1730, 1755}, true, nil)
	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()

	var logs bytes.Buffer
	r := NewRunner(c, slog.New(slog.NewTextHandler(&logs, nil)))
	r.roomPause = time.Millisecond
	r.eloPollInterval = time.Millisecond
	if err := r.SetTargetELO(1750); err != nil {
		t.Fatalf("SetTargetELO: %v", err)
	}

	if err := r.RunMatches(context.Background(), 0); err != nil {
		t.Fatalf("RunMatches(0) failed: %v", err)
	}
	if got := matchCount.Load(); got != 3 {
		t.Fatalf("expected 3 rooms played to reach target ELO, got %d\nlogs:\n%s", got, logs.String())
	}
	out := logs.String()
	for _, want := range []string{
		"rooms=unlimited",
		"target elo reached; stopping matchmaking",
		"match batch completed",
		"target_rooms=unlimited",
		"completed_rooms=3",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("expected log to contain %q, got:\n%s", want, out)
		}
	}
}

func TestRunMatchesUnlimitedStopsOnGracefulDrain(t *testing.T) {
	var r *Runner
	srv, matchCount := newMockMatchServer(t, []int{1600, 1610, 1620, 1630}, true, func(roomIdx int) {
		if roomIdx == 2 {
			r.RequestDrain()
		}
	})
	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()

	var logs bytes.Buffer
	r = NewRunner(c, slog.New(slog.NewTextHandler(&logs, nil)))
	r.roomPause = time.Millisecond

	if err := r.RunMatches(context.Background(), 0); err != nil {
		t.Fatalf("RunMatches(0) with drain failed: %v", err)
	}
	if got := matchCount.Load(); got != 2 {
		t.Fatalf("expected exactly 2 rooms before drain stopped admissions, got %d", got)
	}
	if !strings.Contains(logs.String(), "target_rooms=unlimited") {
		t.Errorf("expected batch completion summary with target_rooms=unlimited, got:\n%s", logs.String())
	}
}

func TestRunMatchesUnlimitedRefusesUnconfirmedSettlement(t *testing.T) {
	// games_played never advances and rating stays below target: must refuse room 2.
	srv, matchCount := newMockMatchServer(t, []int{1600, 1600}, false, nil)
	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()

	r := NewRunner(c, slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	r.roomPause = time.Millisecond
	r.eloPollInterval = time.Millisecond
	r.eloTimeout = 50 * time.Millisecond
	if err := r.SetTargetELO(1750); err != nil {
		t.Fatalf("SetTargetELO: %v", err)
	}

	err = r.RunMatches(context.Background(), 0)
	if err == nil || !strings.Contains(err.Error(), "elo settlement unconfirmed") {
		t.Fatalf("expected unconfirmed settlement error in unlimited mode, got: %v", err)
	}
	if got := matchCount.Load(); got != 1 {
		t.Fatalf("expected only 1 room admitted when settlement unconfirmed, got %d", got)
	}
}
