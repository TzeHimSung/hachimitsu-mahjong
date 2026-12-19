package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestResolveMatchRooms(t *testing.T) {
	cases := []struct {
		name      string
		rooms     int
		roomsSet  bool
		targetELO int
		want      int
	}{
		{name: "default_no_flags", rooms: 1, roomsSet: false, targetELO: 0, want: 1},
		{name: "target_elo_only_becomes_unlimited", rooms: 1, roomsSet: false, targetELO: 1750, want: 0},
		{name: "explicit_rooms_0_with_target", rooms: 0, roomsSet: true, targetELO: 1750, want: 0},
		{name: "explicit_rooms_0_without_target", rooms: 0, roomsSet: true, targetELO: 0, want: 0},
		{name: "explicit_rooms_1_with_target_honored", rooms: 1, roomsSet: true, targetELO: 1750, want: 1},
		{name: "explicit_rooms_50_with_target_honored", rooms: 50, roomsSet: true, targetELO: 1750, want: 50},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := resolveMatchRooms(tc.rooms, tc.roomsSet, tc.targetELO); got != tc.want {
				t.Fatalf("resolveMatchRooms(%d, %v, %d) = %d, want %d", tc.rooms, tc.roomsSet, tc.targetELO, got, tc.want)
			}
		})
	}
}

func TestMatchOnceFlagValidationAndTargetELOOnlyUnlimited(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := runWithSignals(context.Background(), "http://127.0.0.1:1", []string{"match-once", "--rooms", "-1"}, "tok", &stdout, &stderr, nil); code != 2 {
		t.Fatalf("expected exit 2 for --rooms -1, got %d (stderr=%s)", code, stderr.String())
	}

	makeServer := func(ratings []int) (*httptest.Server, *atomic.Int32) {
		var matches atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/api/me":
				m := int(matches.Load())
				idx := m
				if idx >= len(ratings) {
					idx = len(ratings) - 1
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"user_id":       "u-cli",
					"tournament_id": "",
					"elo": map[string]any{
						"rating":       ratings[idx],
						"games_played": 200 + m,
						"dan_label":    "二段",
					},
				})
			case r.Method == http.MethodPost && r.URL.Path == "/api/match":
				n := int(matches.Add(1))
				_ = json.NewEncoder(w).Encode(map[string]any{"room_id": fmt.Sprintf("r-%d", n)})
			case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/api/tournaments/"):
				_ = json.NewEncoder(w).Encode(map[string]any{
					"kind":   "auto",
					"status": "finished",
					"ranking": []map[string]any{
						{"user_id": "u-cli", "rank": 1, "total_score": 100, "games_played": 80},
					},
				})
			default:
				http.NotFound(w, r)
			}
		}))
		return srv, &matches
	}

	// Explicit --rooms 1 with --target-elo 1750 stops after 1 room even when still below target.
	srv1, matches1 := makeServer([]int{1600, 1650, 1760})
	defer srv1.Close()
	stdout.Reset()
	stderr.Reset()
	code := runWithSignals(context.Background(), srv1.URL, []string{"match-once", "--route", "direct", "--rooms", "1", "--target-elo", "1750"}, "tok", &stdout, &stderr, nil)
	if code != 0 {
		t.Fatalf("explicit --rooms 1 exited %d: %s", code, stderr.String())
	}
	if got := matches1.Load(); got != 1 {
		t.Fatalf("explicit --rooms 1 played %d rooms, want 1", got)
	}

	// Omitting --rooms with --target-elo 1750 runs unlimited until settled ELO reaches >= 1750 (2 rooms here).
	srv2, matches2 := makeServer([]int{1600, 1680, 1755})
	defer srv2.Close()
	stdout.Reset()
	stderr.Reset()
	code = runWithSignals(context.Background(), srv2.URL, []string{"match-once", "--route", "direct", "--target-elo", "1750"}, "tok", &stdout, &stderr, nil)
	if code != 0 {
		t.Fatalf("target-elo-only run exited %d: %s", code, stderr.String())
	}
	if got := matches2.Load(); got != 2 {
		t.Fatalf("target-elo-only run played %d rooms, want 2\nstderr:\n%s", got, stderr.String())
	}
	if !strings.Contains(stderr.String(), "rooms=unlimited") {
		t.Errorf("expected stderr logs to report rooms=unlimited, got:\n%s", stderr.String())
	}
}
