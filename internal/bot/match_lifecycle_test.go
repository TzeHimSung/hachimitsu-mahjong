package bot

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestTargetELOAdmissionAndSettlement(t *testing.T) {
	type read struct {
		rating, games int
		status        int
	}
	delayed := func(n int, last read) []read {
		reads := make([]read, n)
		for i := range reads {
			if i%2 == 0 {
				reads[i] = read{0, 0, 503}
			} else {
				reads[i] = read{1650, 8, 200}
			}
		}
		reads[n-1] = last
		return reads
	}
	for _, tc := range []struct {
		name                   string
		target, rooms          int
		start                  read
		post                   [][]read
		wantMatches, wantReads int
		wantErr, wantLog       string
	}{
		{"startup target", 1750, 3, read{1750, 0, 200}, nil, 0, 0, "", "target elo already reached"},
		{"missing startup", 1750, 2, read{}, nil, 0, 0, "elo", ""},
		{"disabled", 0, 2, read{}, nil, 2, 0, "", ""},
		{"target before count on second room", 1750, 4, read{0, 0, 200}, [][]read{{{1620, 1, 200}}, {{1790, 1, 200}, {1740, 2, 200}}}, 2, 2, "", "target elo reached"},
		{"below target at limit", 1750, 2, read{1600, 8, 200}, [][]read{{{1640, 9, 200}}, {{1620, 10, 200}}}, 2, 2, "", "games_played=10"},
		{"stale cannot admit", 1750, 2, read{1600, 8, 200}, [][]read{{{1650, 8, 200}}}, 1, 8, "settlement", "settled=false"},
		{"target before count stops immediately", 1750, 2, read{1600, 8, 200}, [][]read{{{1750, 8, 200}}}, 1, 1, "", "settled=false"},
		{"seventh poll confirms admission", 1750, 2, read{1600, 8, 200}, [][]read{delayed(7, read{1650, 9, 200}), {{1650, 10, 200}}}, 2, 8, "", "games_played=10"},
		{"eighth poll hits target before count", 1750, 2, read{1600, 8, 200}, [][]read{delayed(8, read{1800, 8, 200})}, 1, 8, "", "target elo reached"},
		{"no ninth poll after mixed retries", 1750, 2, read{1600, 8, 200}, [][]read{delayed(9, read{1800, 9, 200})}, 1, 8, "settlement", "settled=false"},
		{"eighth poll confirms permission for next room", 1750, 2, read{1600, 8, 200}, [][]read{delayed(8, read{1690, 9, 200}), {{1751, 10, 200}}}, 2, 9, "", "target elo reached"},
		{"missing cannot admit", 1750, 2, read{1600, 8, 200}, [][]read{{{}}}, 1, 8, "settlement", "unknown"},
		{"transient retries bounded", 1750, 2, read{1600, 8, 200}, [][]read{{{0, 0, 503}}}, 1, 8, "settlement", "settled=false"},
		{"missing on final room", 1750, 1, read{1600, 8, 200}, [][]read{{{}}}, 1, 8, "", "settled=false"},
		{"stale on final room", 1750, 1, read{1600, 8, 200}, [][]read{{{1600, 8, 200}}}, 1, 8, "", "elo settlement delayed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var matches, queries, roomQueries, archives atomic.Int32
			var logs bytes.Buffer
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch {
				case q.URL.Path == "/api/me":
					response := tc.start
					if room := int(matches.Load()); room > 0 {
						queries.Add(1)
						if archives.Load() != int32(room) {
							t.Errorf("settlement read before archival: room %d", room)
						}
						if room > len(tc.post) {
							http.Error(w, "unexpected ELO read", 400)
							return
						}
						values := tc.post[room-1]
						n := int(roomQueries.Add(1)) - 1
						response = values[min(n, len(values)-1)]
					}
					if response.status >= 400 {
						http.Error(w, "temporarily unavailable", response.status)
					} else {
						me := platform.Me{UserID: "local"}
						if response.status != 0 {
							me.ELO = &platform.ELOInfo{Rating: response.rating, GamesPlayed: response.games}
						}
						jsonOut(w, me)
					}
				case q.URL.Path == "/api/match" && q.Method == "POST":
					roomQueries.Store(0)
					jsonOut(w, map[string]string{"room_id": fmt.Sprint(matches.Add(1))})
				case strings.HasPrefix(q.URL.Path, "/api/tournaments/"):
					jsonOut(w, map[string]string{"status": "finished"})
				case strings.HasPrefix(q.URL.Path, "/api/test-rooms/"):
					archives.Add(1)
					jsonOut(w, []platform.Game{})
				default:
					t.Errorf("unexpected %s %s", q.Method, q.URL.Path)
					w.WriteHeader(404)
				}
			})
			r.SetReplayDir(t.TempDir())
			r.log = slog.New(slog.NewTextHandler(&logs, nil))
			r.roomPause, r.eloPollInterval = 0, time.Millisecond
			if tc.wantReads > 0 && tc.wantReads == tc.wantMatches {
				r.eloPollInterval = time.Hour // A decisive first read must never enter backoff.
			}
			if err := r.SetTargetELO(tc.target); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			err := r.RunMatches(ctx, tc.rooms)
			out := logs.String()
			if (err != nil) != (tc.wantErr != "") || err != nil && !strings.Contains(strings.ToLower(err.Error()), tc.wantErr) ||
				!strings.Contains(out, tc.wantLog) || int(matches.Load()) != tc.wantMatches || int(queries.Load()) != tc.wantReads {
				t.Fatalf("matches=%d reads=%d err=%v\n%s", matches.Load(), queries.Load(), err, out)
			}
			if tc.wantReads > 0 {
				progress, elo := strings.Index(out, "batch progress"), strings.Index(out, "stage=post_room")
				if progress < 0 || elo <= progress || strings.Index(out, "room replays archived") >= progress {
					t.Fatalf("expected archive -> progress -> ELO:\n%s", out)
				}
			}
		})
	}
}

func fixedPostRoomELO(t *testing.T, post string) (*Runner, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	var posts, reads atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			if posts.Load() == 0 {
				fmt.Fprint(w, `{"user_id":"local","elo":{"rating":1600,"games_played":8}}`)
			} else {
				reads.Add(1)
				fmt.Fprint(w, post)
			}
		case "/api/match":
			posts.Add(1)
			fmt.Fprint(w, `{"room_id":"one"}`)
		case "/api/tournaments/one":
			fmt.Fprint(w, `{"status":"finished"}`)
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	r.roomPause, r.eloPollInterval = 0, time.Millisecond
	if err := r.SetTargetELO(1750); err != nil {
		t.Fatal(err)
	}
	return r, &posts, &reads
}

func TestUntrustedPostRoomTarget(t *testing.T) {
	for _, tc := range []struct {
		name, post   string
		rooms, reads int
		protocol     bool
	}{
		{"wrong user on last room", `{"user_id":"other","elo":{"rating":2000,"games_played":8}}`, 1, 1, true},
		{"changed scope on last room", `{"user_id":"local","tournament_id":"other","elo":{"rating":2000,"games_played":9}}`, 1, 1, true},
		{"missing identity", `{"elo":{"rating":2000,"games_played":9}}`, 2, 1, true},
		{"partial elo", `{"user_id":"local","elo":{"rating":2000}}`, 2, 8, false},
		{"regressed count", `{"user_id":"local","elo":{"rating":2000,"games_played":7}}`, 2, 8, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, posts, reads := fixedPostRoomELO(t, tc.post)
			var logs bytes.Buffer
			r.log = slog.New(slog.NewTextHandler(&logs, nil))
			err := r.RunMatches(t.Context(), tc.rooms)
			if err == nil || errors.Is(err, platform.ErrProtocol) != tc.protocol ||
				posts.Load() != 1 || int(reads.Load()) != tc.reads ||
				strings.Contains(logs.String(), "target elo reached") || strings.Contains(logs.String(), "rating=2000") {
				t.Fatalf("posts=%d reads=%d err=%v\n%s", posts.Load(), reads.Load(), err, logs.String())
			}
		})
	}
}

func TestMatchDoesNotReplayAmbiguousAdmission(t *testing.T) {
	var posts atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			jsonOut(w, platform.Me{UserID: "local"})
		case "/api/match":
			posts.Add(1)
			w.WriteHeader(http.StatusBadGateway)
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	r.matchDelay, r.roomPause = time.Millisecond, 0
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	if err := r.RunMatches(ctx, 3); err == nil || ctx.Err() != nil || posts.Load() != 1 {
		t.Fatalf("uncertain admission replayed: posts=%d err=%v ctx=%v", posts.Load(), err, ctx.Err())
	}
}

func TestUnconfirmedActiveRoomCannotReadmit(t *testing.T) {
	var posts atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			jsonOut(w, platform.Me{UserID: "local"})
		case "/api/match":
			posts.Add(1)
			jsonOut(w, map[string]string{"room_id": "allocated"})
		case "/api/tournaments/allocated":
			jsonOut(w, map[string]string{"status": "unrecognized"})
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	r.roomPause = 0
	if err := r.RunMatches(t.Context(), 3); err == nil || posts.Load() != 1 {
		t.Fatalf("uncertain previous room: posts=%d err=%v", posts.Load(), err)
	}
}

func TestDrainFinishesAdmittedRoomAndArchive(t *testing.T) {
	var posts, archives atomic.Int32
	var r *Runner
	r = testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			jsonOut(w, platform.Me{UserID: "local"})
		case "/api/match":
			posts.Add(1)
			r.RequestDrain() // POST is already at the server; do not lose its room ID.
			jsonOut(w, map[string]string{"room_id": "admitted"})
		case "/api/tournaments/admitted":
			jsonOut(w, map[string]string{"status": "finished"})
		case "/api/test-rooms/admitted/games":
			archives.Add(1)
			jsonOut(w, []platform.Game{})
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	r.SetReplayDir(t.TempDir())
	r.roomPause = time.Hour
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	if err := r.RunMatches(ctx, 3); err != nil || posts.Load() != 1 || archives.Load() != 1 {
		t.Fatalf("posts=%d archives=%d err=%v", posts.Load(), archives.Load(), err)
	}
}

type pauseObserver struct{ paused chan struct{} }

func (p pauseObserver) Write(b []byte) (int, error) {
	if bytes.Contains(b, []byte("pausing before next match room")) {
		select {
		case p.paused <- struct{}{}:
		default:
		}
	}
	return len(b), nil
}

func TestDrainDuringInterRoomPause(t *testing.T) {
	var posts atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			jsonOut(w, platform.Me{UserID: "local"})
		case "/api/match":
			posts.Add(1)
			jsonOut(w, map[string]string{"room_id": "first"})
		case "/api/tournaments/first":
			jsonOut(w, map[string]string{"status": "finished"})
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	w := pauseObserver{make(chan struct{}, 1)}
	r.log = slog.New(slog.NewTextHandler(w, nil))
	r.roomPause = time.Hour
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- r.RunMatches(ctx, 3) }()
	select {
	case <-w.paused:
		r.RequestDrain()
	case <-ctx.Done():
		t.Fatal("never entered inter-room pause")
	}
	if err := <-done; err != nil || posts.Load() != 1 || ctx.Err() != nil {
		t.Fatalf("posts=%d err=%v ctx=%v", posts.Load(), err, ctx.Err())
	}
}

func TestSettlementDeadlineAndParentCancellation(t *testing.T) {
	for _, parentCancel := range []bool{false, true} {
		t.Run(fmt.Sprint("parent_cancel=", parentCancel), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var posts, reads atomic.Int32
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch q.URL.Path {
				case "/api/me":
					if posts.Load() == 0 {
						jsonOut(w, platform.Me{UserID: "local", ELO: &platform.ELOInfo{Rating: 10}})
						return
					}
					reads.Add(1)
					if parentCancel {
						cancel()
					}
					<-q.Context().Done()
				case "/api/match":
					posts.Add(1)
					jsonOut(w, map[string]string{"room_id": "one"})
				case "/api/tournaments/one":
					jsonOut(w, map[string]string{"status": "finished"})
				default:
					t.Errorf("unexpected %s", q.URL)
					w.WriteHeader(404)
				}
			})
			r.eloTimeout, r.roomPause = 200*time.Millisecond, 0
			if err := r.SetTargetELO(20); err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			err := r.RunMatches(ctx, 2)
			if err == nil || parentCancel && !errors.Is(err, context.Canceled) || posts.Load() != 1 || reads.Load() != 1 || time.Since(start) > 2*time.Second {
				t.Fatalf("duration=%v posts=%d reads=%d err=%v", time.Since(start), posts.Load(), reads.Load(), err)
			}
			if err := r.SetTargetELO(-1); err == nil {
				t.Fatal("negative target accepted")
			}
		})
	}
}

func TestPostRoomELORetryAfterSharesDeadline(t *testing.T) {
	var reads atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		reads.Add(1)
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(http.StatusTooManyRequests)
	})
	if r.eloPollInterval != 2*time.Second || r.eloTimeout != 25*time.Second {
		t.Fatalf("post-room interval=%v deadline=%v", r.eloPollInterval, r.eloTimeout)
	}
	r.eloTimeout = 150 * time.Millisecond
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	elo, err := r.checkPostRoomELO(ctx, "local", 8)
	if !errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil || elo != nil || reads.Load() != 1 {
		t.Fatalf("reads=%d elo=%v err=%v parent=%v", reads.Load(), elo, err, ctx.Err())
	}
}

type cancelOnPostRoomLog struct{ cancel context.CancelFunc }

func (w cancelOnPostRoomLog) Write(b []byte) (int, error) {
	if bytes.Contains(b, []byte("stage=post_room")) {
		w.cancel()
	}
	return len(b), nil
}

func TestHardCancelAfterVerifiedTarget(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	r, posts, reads := fixedPostRoomELO(t, `{"user_id":"local","elo":{"rating":1750,"games_played":8}}`)
	r.log = slog.New(slog.NewTextHandler(cancelOnPostRoomLog{cancel}, nil))
	if err := r.RunMatches(ctx, 2); !errors.Is(err, context.Canceled) || posts.Load() != 1 || reads.Load() != 1 {
		t.Fatalf("posts=%d reads=%d err=%v", posts.Load(), reads.Load(), err)
	}
}

func TestSlowTableDoesNotSkipFinishedRoomArchive(t *testing.T) {
	tableRead := make(chan struct{})
	var archives, posts, tournaments atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch q.URL.Path {
		case "/api/me":
			jsonOut(w, platform.Me{UserID: "local"})
		case "/api/match":
			posts.Add(1)
			jsonOut(w, map[string]string{"room_id": "one"})
		case "/api/tournaments/one":
			if tournaments.Add(1) == 1 {
				fmt.Fprint(w, `{"status":"running","config":{"M":1},"my_games":[{"game_id":"g","status":"running"}]}`)
				return
			}
			select {
			case <-tableRead:
				fmt.Fprint(w, `{"status":"finished"}`)
			case <-q.Context().Done():
			}
		case "/api/games/g/state":
			close(tableRead)
			<-q.Context().Done()
		case "/api/games/g/notify":
			silentStream(w, q)
		case "/api/test-rooms/one/games":
			archives.Add(1)
			jsonOut(w, []platform.Game{})
		default:
			t.Errorf("unexpected %s", q.URL)
			w.WriteHeader(404)
		}
	})
	r.SetReplayDir(t.TempDir())
	r.roomPoll, r.tableFinishGrace = time.Millisecond, 20*time.Millisecond
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if err := r.RunMatches(ctx, 1); err != nil || posts.Load() != 1 || archives.Load() != 1 {
		t.Fatalf("posts=%d archives=%d err=%v", posts.Load(), archives.Load(), err)
	}
}

func TestObservedTargetAfterTableError(t *testing.T) {
	for _, tc := range []struct {
		tableError string
		postGames  int
	}{
		{"expired", 1}, {"expired", 2}, {"malformed", 1}, {"missing_snapshot", 2},
	} {
		t.Run(fmt.Sprintf("%s/games=%d", tc.tableError, tc.postGames), func(t *testing.T) {
			var posts, lookups, archives atomic.Int32
			tableRead := make(chan struct{})
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch q.URL.Path {
				case "/api/me":
					e := platform.ELOInfo{Rating: 100, GamesPlayed: 1}
					if archives.Load() > 0 {
						e.Rating, e.GamesPlayed = 200, tc.postGames
					}
					jsonOut(w, platform.Me{UserID: "local", ELO: &e})
				case "/api/match":
					posts.Add(1)
					fmt.Fprint(w, `{"room_id":"one"}`)
				case "/api/tournaments/one":
					if lookups.Add(1) == 1 {
						fmt.Fprint(w, `{"status":"running","config":{"M":1},"my_games":[{"game_id":"g","status":"running"}]}`)
					} else {
						select {
						case <-tableRead:
							fmt.Fprint(w, `{"status":"finished"}`)
						case <-q.Context().Done():
						}
					}
				case "/api/games/g/state":
					close(tableRead)
					switch tc.tableError {
					case "malformed":
						fmt.Fprint(w, `{`)
					case "missing_snapshot":
						fmt.Fprint(w, `{}`)
					default:
						w.WriteHeader(410)
						fmt.Fprint(w, `{"code":"TABLE_EXPIRED"}`)
					}
				case "/api/games/g/notify":
					silentStream(w, q)
				case "/api/test-rooms/one/games":
					archives.Add(1)
					fmt.Fprint(w, `[]`)
				default:
					t.Errorf("unexpected %s", q.URL)
					w.WriteHeader(404)
				}
			})
			r.SetReplayDir(t.TempDir())
			r.eloPollInterval = time.Millisecond
			if err := r.SetTargetELO(200); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := r.RunMatches(ctx, 2)
			fatal := tc.tableError != "expired"
			if (err != nil) != fatal || fatal && !errors.Is(err, platform.ErrProtocol) || posts.Load() != 1 || archives.Load() != 1 {
				t.Fatalf("posts=%d archives=%d err=%v", posts.Load(), archives.Load(), err)
			}
		})
	}
}
