package bot

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestTruncatedUnauthorizedStopsAfterOneRead(t *testing.T) {
	var calls atomic.Int32
	run := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Length", "999")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"code":"UNAUTHORIZED"}`)
	})
	ctx, cancel := context.WithTimeout(context.Background(), 800*time.Millisecond)
	defer cancel()
	err := run.Run(ctx, "check")
	var e *platform.APIError
	if !errors.As(err, &e) || e.Status != 401 || calls.Load() != 1 {
		t.Fatalf("err=%v calls=%d", err, calls.Load())
	}
}

func TestH1WarmupRetriesOnlyFailedRequests(t *testing.T) {
	var calls atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if q.Method != "GET" || q.URL.Path != "/api/me" {
			t.Errorf("unexpected warmup request")
		}
		if calls.Add(1) == 3 {
			w.WriteHeader(503)
			jsonOut(w, map[string]string{"code": "AUTH_UNAVAILABLE"})
			return
		}
		jsonOut(w, map[string]string{"user_id": "local"})
	})
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if err := r.warm(ctx, 3); err != nil || calls.Load() != 4 {
		t.Fatalf("calls=%d err=%v, expected three initial reads then one retry", calls.Load(), err)
	}
}

func TestH1WarmupAuthFailureInterruptsSibling(t *testing.T) {
	for _, status := range []int{http.StatusUnauthorized, http.StatusForbidden} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			var calls atomic.Int32
			sibling := make(chan struct{})
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch calls.Add(1) {
				case 1:
					close(sibling)
					<-q.Context().Done()
				case 2:
					<-sibling
					w.WriteHeader(status)
					jsonOut(w, map[string]string{"code": "FORBIDDEN"})
				default:
					t.Error("permanent warmup failure was retried")
				}
			})
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			err := r.warm(ctx, 2)
			e := apiError(err)
			if ctx.Err() != nil || e == nil || e.Status != status || calls.Load() != 2 {
				t.Fatalf("auth did not promptly cancel outstanding preflight: ctx=%v err=%v calls=%d", ctx.Err(), err, calls.Load())
			}
		})
	}
}

func TestFourScopedSeatsPlayOnePrivateHand(t *testing.T) {
	var mu sync.Mutex
	ready := map[int]bool{}
	passed := map[int]bool{}
	stage := "dealer"
	posts := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		seat, err := strconv.Atoi(strings.TrimPrefix(q.Header.Get("Authorization"), "Bearer seat-"))
		if err != nil || seat < 0 || seat > 3 {
			t.Errorf("invalid seat")
			w.WriteHeader(401)
			return
		}
		p := q.URL.Path
		if strings.HasSuffix(p, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch p {
		case "/api/me":
			jsonOut(w, map[string]any{"user_id": fmt.Sprint(seat), "tournament_id": "private", "active_games": []map[string]string{{"game_id": "g"}}})
		case "/api/tournaments/me/rules":
			jsonOut(w, map[string]any{"config": map[string]int{"M": 1, "Rounds": 1}})
		case "/api/tournaments/me/ready":
			if ready[seat] {
				t.Errorf("seat %d readied twice", seat)
			}
			ready[seat] = true
			jsonOut(w, map[string]bool{"ok": true})
		case "/api/tournaments/private":
			status := "registering"
			if len(ready) == 4 {
				status = "running"
			}
			if stage == "end" {
				status = "finished"
			}
			jsonOut(w, map[string]any{"status": status, "config": map[string]string{"Kind": "test"}, "my_games": []string{"old-finished-game", "g"}})
		case "/api/games/g/state":
			if stage == "end" {
				jsonOut(w, map[string]bool{"finished": true})
				return
			}
			s := map[string]any{"seat": seat, "turn": 0, "round_no": 1}
			switch stage {
			case "dealer":
				s["phase"] = "draw"
				if seat == 0 {
					s["drawn_tile"] = "7b"
				}
			case "peng":
				s["phase"] = "response_peng"
				s["responding_seats"] = []int{1, 2, 3}
			case "chi":
				s["phase"] = "response_chi"
				s["responding_seats"] = []int{1}
			}
			jsonOut(w, map[string]any{"snapshot": s, "seq": map[string]int{"dealer": 0, "peng": 1, "chi": 2}[stage]})
		case "/api/games/g/action":
			var a map[string]string
			_ = json.NewDecoder(q.Body).Decode(&a)
			switch {
			case stage == "dealer" && seat == 0 && len(a) == 2 && a["action"] == "discard" && a["tile"] == "7b":
				stage = "peng"
			case stage == "peng" && seat != 0 && !passed[seat] && len(a) == 1 && a["action"] == "pass":
				passed[seat] = true
				if len(passed) == 3 {
					stage = "chi"
				}
			case stage == "chi" && seat == 1 && len(a) == 1 && a["action"] == "pass":
				stage = "end"
			default:
				t.Errorf("unexpected seat %d stage %s action %v", seat, stage, a)
			}
			posts++
			jsonOut(w, map[string]bool{"ok": true})
		default:
			t.Errorf("unexpected %s", p)
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	done := make(chan error, 4)
	for n := range 4 {
		go func() {
			client := platform.NewClient(srv.URL, fmt.Sprintf("seat-%d", n))
			defer client.Close()
			run := NewRunner(client, slog.New(slog.NewTextHandler(io.Discard, nil)))
			done <- run.Run(ctx, "test-room")
		}()
	}
	for range 4 {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	if len(ready) != 4 || stage != "end" || posts != 5 {
		t.Fatalf("ready=%v stage=%s posts=%d", ready, stage, posts)
	}
}

func TestCommandsRejectWrongScopeWithoutWrites(t *testing.T) {
	for _, tc := range []struct {
		name, mode, scope, kind string
		wantErr                 bool
	}{
		{"global check", "check", "", "", false}, {"scoped check", "check", "private", "test", false},
		{"global cannot ready", "test-room", "", "", true}, {"scoped cannot match", "match-once", "private", "test", true},
		{"formal cannot ready", "test-room", "formal", "", true}, {"auto cannot ready", "test-room", "auto", "auto", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if q.Method != "GET" {
					t.Errorf("unexpected write %s", q.URL.Path)
				}
				switch q.URL.Path {
				case "/api/me":
					jsonOut(w, map[string]any{"user_id": "local", "tournament_id": tc.scope})
				case "/api/tournaments/" + tc.scope:
					jsonOut(w, map[string]any{"kind": tc.kind, "status": "registering"})
				case "/api/test-rooms/" + tc.scope + "/games":
					w.WriteHeader(404)
					jsonOut(w, map[string]string{"code": "TOURNAMENT_NOT_FOUND"})
				default:
					t.Errorf("unexpected %s", q.URL.Path)
					w.WriteHeader(404)
				}
			})
			err := r.Run(context.Background(), tc.mode)
			if (err != nil) != tc.wantErr {
				t.Fatalf("err: %v", err)
			}
		})
	}
}

func TestRoomAdmissionAndNoRequeue(t *testing.T) {
	for _, mode := range []string{"test-room", "match-once", "running-private"} {
		t.Run(mode, func(t *testing.T) {
			private := mode != "match-once"
			alreadyRunning := mode == "running-private"
			scope, command := "", "match-once"
			if private {
				scope = "room"
				command = "test-room"
			}
			var mu sync.Mutex
			ready, match, check, rule := 0, 0, 0, 0
			acts := map[string]bool{}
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
					jsonOut(w, map[string]any{"user_id": "local", "tournament_id": scope})
				case "/api/test-rooms/room/games":
					check++
					jsonOut(w, []any{})
				case "/api/tournaments/me/rules":
					rule++
					jsonOut(w, map[string]any{"config": map[string]int{"M": 2, "Rounds": 1}})
				case "/api/tournaments/me/ready":
					ready++
					jsonOut(w, map[string]bool{"ok": true})
				case "/api/match":
					match++
					jsonOut(w, map[string]any{"room_id": "room", "config": map[string]int{"M": 2, "Rounds": 1}})
				case "/api/tournaments/room":
					status := "running"
					if private && !alreadyRunning && ready == 0 {
						status = "registering"
					}
					if len(acts) == 2 {
						status = "finished"
					}
					jsonOut(w, map[string]any{"status": status, "my_games": []map[string]string{{"game_id": "a", "status": "running"}, {"game_id": "b", "status": "running"}}})
				default:
					for _, id := range []string{"a", "b"} {
						if p == fmt.Sprintf("/api/games/%s/state", id) {
							if acts[id] {
								jsonOut(w, map[string]any{"finished": true, "seq": 2})
							} else {
								jsonOut(w, frame(1, 1, "response_chi", ""))
							}
							return
						}
						if p == fmt.Sprintf("/api/games/%s/action", id) {
							if acts[id] {
								t.Errorf("duplicate %s", id)
							}
							acts[id] = true
							jsonOut(w, map[string]bool{"ok": true})
							return
						}
					}
					t.Errorf("unexpected %s", p)
					w.WriteHeader(404)
				}
			})
			r.roomPoll = 30 * time.Millisecond
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := r.Run(ctx, command); err != nil {
				t.Fatal(err)
			}
			if len(acts) != 2 {
				t.Fatalf("only played %v", acts)
			}
			if private {
				wantReady := 1
				if alreadyRunning {
					wantReady = 0
				}
				if match != 0 || ready != wantReady || rule != 1 || check != 1 {
					t.Fatalf("match=%d ready=%d rules=%d test check=%d", match, ready, rule, check)
				}
			} else if match != 1 || ready != 0 || check != 0 || rule != 0 {
				t.Fatalf("match=%d ready=%d rules=%d check=%d", match, ready, rule, check)
			}
		})
	}
}
