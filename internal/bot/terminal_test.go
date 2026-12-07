package bot

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestPolicyHonorsShortRooms(t *testing.T) {
	for _, tc := range []struct{ given, want int }{{1, 1}, {4, 4}, {12, 12}, {0, 8}, {-1, 8}} {
		if got := newTablePolicy(StrategyTsumogiri, platform.Config{Rounds: tc.given}).cfg.Rounds; got != tc.want {
			t.Errorf("configured %d rounds; got %d, want %d", tc.given, got, tc.want)
		}
	}
}

func TestTerminalSnapshotRequiresFreshScore(t *testing.T) {
	const final = `{"finished":true,"seq":4,"snapshot":{"seat":1,"round_no":2,"phase":"finished","scores":[-7,21,-7,-7]}}`
	const old = `{"seq":2,"snapshot":{"seat":1,"round_no":2,"phase":"draw","turn":3,"scores":[-1,3,-1,-1]}}`
	for _, tc := range []struct {
		name, opening, end, refresh string
		cooldown, wantScore         bool
		wantReads                   int32
	}{
		{"no prior score", "", `{"seq":3,"finished":true}`, final, false, true, 2},
		{"replace live score", old, `{"seq":3,"finished":true}`, final, false, true, 3},
		{"terminal snapshot missing score", old, `{"seq":3,"finished":true,"snapshot":{"seat":1,"round_no":2,"phase":"finished"}}`, final, false, true, 3},
		{"fresh score already present", old, final, "", false, true, 2},
		{"negative terminal seq", "", `{"finished":true,"seq":-1,"snapshot":{"seat":1,"round_no":2,"phase":"finished","scores":[-1,3,-1,-1]}}`, final, false, true, 2},
		{"unproven final phase", old, `{"finished":true,"seq":4,"snapshot":{"seat":1,"round_no":2,"scores":[-1,3,-1,-1]}}`, final, false, true, 3},
		{"incomplete score vector", old, `{"finished":true,"seq":4,"snapshot":{"seat":1,"round_no":2,"phase":"finished","scores":[null,0,0,0]}}`, final, false, true, 3},
		{"still live on refresh", old, `{"seq":3,"finished":true}`, old, false, false, 3},
		{"terminal wrapper on stale draw", old, `{"seq":3,"finished":true}`, `{"seq":4,"finished":true,"snapshot":{"seat":1,"round_no":2,"phase":"draw","scores":[-1,3,-1,-1]}}`, false, false, 3},
		{"regressed terminal", old, `{"seq":3,"finished":true}`, `{"seq":1,"finished":true,"snapshot":{"seat":1,"round_no":1,"phase":"finished","scores":[-1,3,-1,-1]}}`, false, false, 3},
		{"settled earlier round in finished envelope", "", `{"seq":3,"finished":true,"snapshot":{"seat":1,"round_no":1,"phase":"settled","scores":[-1,3,-1,-1]}}`, old, false, false, 2},
		{"sequence reset in newer final round", `{"seq":80,"snapshot":{"seat":1,"round_no":1,"phase":"draw","turn":3}}`, `{"seq":3,"finished":true}`, final, false, true, 3},
		{"cooldown skips final read", old, `{"seq":3,"finished":true}`, "", true, false, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var reads atomic.Int32
			var r *Runner
			r = testRunner(t, func(w http.ResponseWriter, req *http.Request) {
				if strings.HasSuffix(req.URL.Path, "/notify") {
					silentStream(w, req)
					return
				}
				if req.Method != "GET" || req.URL.Query().Get("seq") != "0" {
					t.Errorf("unexpected %s %s", req.Method, req.URL)
				}
				n := reads.Add(1)
				if tc.opening != "" {
					if n == 1 {
						fmt.Fprint(w, tc.opening)
						return
					}
					n--
				}
				if n == 1 {
					if tc.cooldown {
						r.coolReads(time.Hour)
					}
					fmt.Fprint(w, tc.end)
					return
				}
				if req.Header.Get("If-None-Match") != "" {
					t.Error("final read must be unconditional")
				}
				fmt.Fprint(w, tc.refresh)
			})
			r.fallback = time.Millisecond
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			got, err := r.playWithConfig(ctx, "g", 0, platform.Config{Rounds: 2})
			if err != nil || reads.Load() != tc.wantReads || got.HasScore != tc.wantScore || got.HasScore && (got.Score != 21 || got.Rank != 1) {
				t.Fatalf("reads=%d stats=%+v err=%v", reads.Load(), got, err)
			}
		})
	}
}

func TestSSECloseBeforeFirstSnapshotUsesCloseWatermark(t *testing.T) {
	for _, seq := range []int{6, 7} {
		t.Run(fmt.Sprint("state_seq=", seq), func(t *testing.T) {
			firstRead := make(chan struct{})
			var calls atomic.Int32
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					w.Header().Set("Content-Type", "text/event-stream")
					select {
					case <-firstRead:
						fmt.Fprint(w, "data: {\"seq\":7,\"closed\":true}\n\n")
						w.(http.Flusher).Flush()
					case <-q.Context().Done():
					}
					return
				}
				if calls.Add(1) == 1 {
					close(firstRead)
					<-q.Context().Done()
					return
				}
				fmt.Fprintf(w, `{"seq":%d,"snapshot":{"seat":1,"round_no":8,"phase":"finished","scores":[0,0,0,0]}}`, seq)
			})
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			stats, err := r.playWithConfig(ctx, "g", 0, platform.Config{})
			if err != nil || calls.Load() != 2 || stats.HasScore != (seq == 7) || stats.HasScore && stats.Rank != 2.5 {
				t.Fatalf("calls=%d stats=%+v err=%v", calls.Load(), stats, err)
			}
		})
	}
}
