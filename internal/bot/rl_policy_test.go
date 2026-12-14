package bot

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func smokeModelPath(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"rl_champion.onnx", "smoke_s1.onnx", "smoke_actor.onnx"} {
		p := filepath.Clean(filepath.Join(wd, "..", "..", "models", name))
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	t.Skip("no smoke or champion ONNX model present")
	return ""
}

func TestRLStrategyRequiresModelBeforeNetwork(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("unexpected network request %s without RL model", r.URL.Path)
		http.Error(w, "nope", 500)
	}))
	defer srv.Close()

	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()
	r := NewRunner(c, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err := r.SetStrategy(StrategyRL); err != nil {
		t.Fatalf("SetStrategy(rl): %v", err)
	}
	if err := r.Run(context.Background(), "test-room"); err == nil {
		t.Fatalf("expected error when running StrategyRL without SetRLModel")
	}
	if err := r.RunMatches(context.Background(), 1); err == nil {
		t.Fatalf("expected error when running match-once with StrategyRL without SetRLModel")
	}
}

func TestRLStrategyPlayAnd409FallbackAndTenTableConcurrency(t *testing.T) {
	modelPath := smokeModelPath(t)

	var actionsSeen atomic.Int64
	var rejectedOnce atomic.Bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == "/api/games/g-rl/notify":
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			<-r.Context().Done()
			return

		case r.Method == http.MethodGet && r.URL.Path == "/api/games/g-rl/state":
			w.Header().Set("Content-Type", "application/json")
			n := actionsSeen.Load()
			if n >= 2 {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"seq": 10, "status": "finished", "finished": true,
					"snapshot": map[string]any{
						"seat": 0, "dealer": 0, "round_no": 8, "phase": "finished",
						"scores": []int{24, -8, -8, -8},
					},
				})
				return
			}
			// Present a valid draw turn on seq 1, then a response_peng turn on seq 2.
			if n == 0 {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"seq": 1, "status": "running",
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1, "phase": "draw",
						"drawn_tile":     "1w",
						"my_hand":        []string{"1w", "2w", "3w", "4b", "5b", "6b", "2t", "3t", "4t", "东", "东", "中", "发", "白"},
						"wall_remaining": 70,
						"discards":       [][]string{{}, {}, {}, {}},
						"melds":          [][]any{{}, {}, {}, {}},
						"scores":         []int{0, 0, 0, 0},
					},
				})
			} else {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"seq": 2, "status": "running",
					"snapshot": map[string]any{
						"seat": 0, "turn": 1, "dealer": 0, "round_no": 1, "phase": "response_peng",
						"responding_seats":  []int{0},
						"last_discard":      "东",
						"last_discard_seat": 1,
						"my_hand":           []string{"2w", "3w", "4b", "5b", "6b", "2t", "3t", "4t", "东", "东", "中", "发", "白"},
						"wall_remaining":    66,
						"discards":          [][]string{{"1w"}, {"东"}, {}, {}},
						"melds":             [][]any{{}, {}, {}, {}},
						"scores":            []int{0, 0, 0, 0},
					},
				})
			}

		case r.Method == http.MethodPost && r.URL.Path == "/api/games/g-rl/action":
			var act platform.Action
			if err := json.NewDecoder(r.Body).Decode(&act); err != nil {
				http.Error(w, "bad body", 400)
				return
			}
			// Inject one 409 INVALID_ACTION on the very first draw submission to verify RL fallback path.
			if actionsSeen.Load() == 0 && rejectedOnce.CompareAndSwap(false, true) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusConflict)
				_ = json.NewEncoder(w).Encode(map[string]any{"code": "INVALID_ACTION", "message": "synthetic test 409"})
				return
			}
			actionsSeen.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true})

		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c, err := platform.NewRoutedClient(srv.URL, "tok", "direct")
	if err != nil {
		t.Fatalf("NewRoutedClient: %v", err)
	}
	defer c.Close()
	r := NewRunner(c, slog.New(slog.NewTextHandler(io.Discard, nil)))
	r.fallback = 20 * time.Millisecond
	if err := r.SetStrategy(StrategyRL); err != nil {
		t.Fatal(err)
	}
	if err := r.SetRLModel(modelPath); err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stats, err := r.play(ctx, "g-rl", 50*time.Millisecond, platform.Config{BaseScore: 1, Rounds: 8})
	if err != nil {
		t.Fatalf("play(rl): %v", err)
	}
	if stats.Rejected != 1 || stats.Fallbacks != 1 {
		t.Fatalf("expected 1 rejection + 1 safe fallback, got rejected=%d fallbacks=%d", stats.Rejected, stats.Fallbacks)
	}
	if !stats.HasScore || stats.Score != 24 {
		t.Fatalf("expected final score 24, got %+v", stats)
	}

	// Verify 10 concurrent tablePolicy instances sharing the single Runner.rlEngine under -race.
	snap := &platform.Snapshot{
		Seat: 0, Turn: 0, Dealer: 0, RoundNo: 1, Phase: "draw",
		DrawnTile: "1w",
		MyHand:    []string{"1w", "2w", "3w", "4b", "5b", "6b", "2t", "3t", "4t", "东", "东", "中", "发", "白"},
		Discards:  [][]string{{}, {}, {}, {}},
		Melds:     [][]json.RawMessage{{}, {}, {}, {}},
		Scores:    []int{0, 0, 0, 0},
	}
	var wg sync.WaitGroup
	wg.Add(10)
	for range 10 {
		go func() {
			defer wg.Done()
			pol := newTablePolicyWithRL(StrategyRL, platform.Config{BaseScore: 1, Rounds: 8}, r.rlEngine)
			for i := range 5 {
				act, err := pol.decide(snap, int64(i+1), 0)
				if err != nil || act.Action == "" {
					t.Errorf("concurrent rl decide failed: act=%+v err=%v", act, err)
				}
			}
		}()
	}
	wg.Wait()
}
