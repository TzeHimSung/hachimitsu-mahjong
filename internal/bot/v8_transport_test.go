package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

// Advance only after the worker has parked on the exact absolute deadline.
// OS scheduling and the loopback HTTP fixture cannot change the server clock.
func (c *gateTestClock) reach(t *testing.T, at time.Time) {
	t.Helper()
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); {
		c.mu.Lock()
		found := false
		for timer := range c.timers {
			found = found || timer.at.Equal(at)
		}
		c.mu.Unlock()
		if found {
			c.advance(at.Sub(c.now()))
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("no timer for %s (now %s)", at, c.now())
}

func TestV8TransportSameSeqChi409AndUncertain(t *testing.T) {
	for _, status := range []int{http.StatusConflict, http.StatusGatewayTimeout} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			_, fc := gateFixture()
			start := fc.now()
			s := recheckBoard()
			s.MyHand = strings.Fields("1w 2w 4b 5b 6b 7t 8t 9t 东 东 东 9w 白")
			s.Seat, s.Turn, s.Dealer = 0, 3, 0
			s.RespondingSeats = []int{0}
			s.Discards[0], s.Discards[3] = nil, []string{"3w"}
			var mu sync.Mutex
			var actions []string
			var reads []time.Duration
			var tags []string
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					silentStream(w, q)
					return
				}
				mu.Lock()
				defer mu.Unlock()
				elapsed := fc.now().Sub(start)
				if strings.HasSuffix(q.URL.Path, "/action") {
					var a platform.Action
					if err := json.NewDecoder(q.Body).Decode(&a); err != nil {
						t.Error(err)
					}
					actions = append(actions, a.Action)
					switch len(actions) {
					case 1:
						if a.Action != "pass" || elapsed != 0 {
							t.Errorf("unexpected opening: %s at %s", a.Action, elapsed)
						}
					case 2:
						if a.Action != "chi" || elapsed != time.Second {
							t.Errorf("chi=%s at %s", a.Action, elapsed)
						}
						w.WriteHeader(status)
						if status == 409 {
							jsonOut(w, map[string]string{"code": "INVALID_ACTION"})
						} else {
							jsonOut(w, map[string]string{"code": "ACTION_UNCONFIRMED"})
						}
						return
					default:
						t.Errorf("duplicate mutation: %v", actions)
					}
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
				if q.URL.Query().Get("seq") != "0" {
					t.Errorf("unexpected extra delta read")
				}
				reads = append(reads, elapsed)
				tags = append(tags, q.Header.Get("If-None-Match"))
				st := platform.State{Snapshot: s, Seq: 1266}
				switch len(reads) {
				case 1:
					w.Header().Set("ETag", `"peng"`)
				case 2:
					w.Header().Set("ETag", `"peng"`)
					w.WriteHeader(304)
					return
				case 3:
					s.Phase = "response_chi"
					w.Header().Set("ETag", `"chi"`)
				case 4:
					if status == 504 {
						w.Header().Set("ETag", `"chi"`)
						break
					}
					st = finalFrame(1267)
				default:
					st = finalFrame(1267)
				}
				jsonOut(w, st)
			})
			r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
			r.strategy, r.pollMode, r.fallback = StrategyMath, "adaptive", 600*time.Millisecond
			ctx, trace := captureTrace(t, t.Context(), "")
			done := make(chan error, 1)
			go func() { done <- r.playConfigured(ctx, "transport", time.Second) }()
			for _, offset := range []time.Duration{600 * time.Millisecond, time.Second, 1070 * time.Millisecond} {
				fc.reach(t, start.Add(offset))
			}
			want := []time.Duration{0, 600 * time.Millisecond, time.Second, 1070 * time.Millisecond}
			if status == 504 {
				fc.reach(t, start.Add(1670*time.Millisecond))
				want = append(want, 1670*time.Millisecond)
			}
			select {
			case err := <-done:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("worker did not stop")
			}
			mu.Lock()
			defer mu.Unlock()
			if !reflect.DeepEqual(reads, want) || !reflect.DeepEqual(actions, []string{"pass", "chi"}) || tags[1] != `"peng"` || tags[2] != `"peng"` || tags[3] != "" {
				t.Fatalf("reads=%v tags=%q mutations=%v", reads, tags, actions)
			}
			arms, wakes := 0, 0
			for _, e := range trace() {
				if e.Kind == "scheduler" && e.Op == "chi_recheck.armed" {
					arms++
				}
				if e.Kind == "gate" && e.Source == "chi_recheck" {
					wakes++
				}
			}
			if arms != 1 || wakes != 1 {
				t.Fatalf("arms=%d targeted GETs=%d", arms, wakes)
			}
		})
	}
}

func TestV8TransportShared429AndOpportunisticFinal(t *testing.T) {
	_, fc := gateFixture()
	start := fc.now()
	var mu sync.Mutex
	var paths []string
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		mu.Lock()
		paths = append(paths, q.URL.Path)
		mu.Unlock()
		if strings.Contains(q.URL.Path, "/b4/") {
			w.Header().Set("Retry-After", "2")
			w.WriteHeader(429)
			jsonOut(w, map[string]string{"code": "RATE_LIMITED"})
			return
		}
		jsonOut(w, finalFrame(30))
	})
	r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
	if _, _, err := r.readState(t.Context(), "b4", 0, nil, readBackground, false); apiError(err) == nil || apiError(err).Status != 429 {
		t.Fatalf("429=%v", err)
	}
	type result struct {
		id  string
		at  time.Time
		err error
	}
	results := make(chan result, 3)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	fire := func(id string, prio readPriority) {
		go func() {
			_, at, err := r.readState(ctx, id, 0, nil, prio, false)
			results <- result{id, at, err}
		}()
	}
	fire("final", readFinal)
	awaitGateWaiters(t, &r.gate, 1)
	fc.advance(time.Second)
	fire("b1", readResponse)
	awaitGateWaiters(t, &r.gate, 2)
	fc.advance(999 * time.Millisecond)
	mu.Lock()
	if len(paths) != 1 {
		t.Errorf("HTTP escaped group cooldown: %v", paths)
	}
	mu.Unlock()
	fc.advance(time.Millisecond)
	check := func(id string, at time.Duration) {
		t.Helper()
		select {
		case g := <-results:
			if g.id != id || !g.at.Equal(start.Add(at)) || g.err != nil {
				t.Fatalf("got %+v want %s at %s", g, id, at)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("no GET")
		}
	}
	check("b1", 2*time.Second)
	// A new response entering inside the 70ms slot preempts the waiting final.
	fc.advance(60 * time.Millisecond)
	fire("b8", readResponse)
	awaitGateWaiters(t, &r.gate, 2)
	fc.advance(10 * time.Millisecond)
	check("b8", 2070*time.Millisecond)
	fc.advance(readPace)
	check("final", 2140*time.Millisecond)
	mu.Lock()
	defer mu.Unlock()
	if len(paths) != 4 {
		t.Fatalf("unexpected HTTP budget: %v", paths)
	}
}

func TestV8TransportTimerSSEUpgradeNotExtraGET(t *testing.T) {
	for _, ownDiscard := range []bool{false, true} {
		t.Run(fmt.Sprintf("own_discard=%t", ownDiscard), func(t *testing.T) {
			_, fc := gateFixture()
			start := fc.now()
			send := make(chan struct{})
			passed := make(chan struct{})
			var reads, posts int
			var mu sync.Mutex
			var r *Runner
			r = testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					w.Header().Set("Content-Type", "text/event-stream")
					w.(http.Flusher).Flush()
					select {
					case <-q.Context().Done():
						return
					case <-send:
					}
					fmt.Fprint(w, "data: {\"seq\":11}\n\n")
					w.(http.Flusher).Flush()
					select {
					case <-q.Context().Done():
						return
					case <-passed:
					}
					fmt.Fprint(w, "data: {\"seq\":12}\n\n")
					w.(http.Flusher).Flush()
					<-q.Context().Done()
					return
				}
				mu.Lock()
				defer mu.Unlock()
				if q.Method == "POST" {
					posts++
					var a platform.Action
					if err := json.NewDecoder(q.Body).Decode(&a); err != nil {
						t.Error(err)
					}
					if a.Action == "pass" {
						close(passed)
					}
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
				reads++
				if reads == 1 {
					r.holdReadPace(500 * time.Millisecond)
					s := board(1, "draw", 0)
					if ownDiscard {
						s.Turn = s.Seat
						s.DrawnTile = "4w"
					}
					jsonOut(w, platform.State{Seq: 10, Snapshot: s})
					return
				}
				if reads == 2 {
					jsonOut(w, platform.State{Seq: 11, Snapshot: recheckBoard()})
					return
				}
				st := finalFrame(12)
				st.Snapshot.Seat = 1
				jsonOut(w, st)
			})
			r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
			r.fallback = 200 * time.Millisecond
			ctx, trace := captureTrace(t, t.Context(), "")
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			done := make(chan error, 1)
			go func() { done <- r.play(ctx, "upgrade") }()
			fc.reach(t, start.Add(200*time.Millisecond))
			awaitGateWaiters(t, &r.gate, 1)
			close(send)
			wantTier := readResponse
			if ownDiscard {
				wantTier = readUrgent
			}
			var upgraded bool
			for deadline := time.Now().Add(2 * time.Second); !upgraded && time.Now().Before(deadline); {
				r.gate.mu.Lock()
				q := r.gate.queues[readBackground]
				upgraded = len(q) == 1 && q[0].intent.upgraded && q[0].intent.sseTier == wantTier
				r.gate.mu.Unlock()
				if !upgraded {
					time.Sleep(time.Millisecond)
				}
			}
			if !upgraded {
				t.Fatal("SSE did not upgrade existing timer to the correct tier")
			}
			fc.reach(t, start.Add(500*time.Millisecond))
			fc.reach(t, start.Add(570*time.Millisecond))
			select {
			case err := <-done:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("worker did not stop")
			}
			sawTimer, sawSSE, sawAction := false, false, false
			for _, e := range trace() {
				sawTimer = sawTimer || e.Kind == "wake" && e.Source == "timer"
				sawSSE = sawSSE || e.Kind == "gate" && e.Source == "timer" && e.EffectiveSource == "sse"
				sawAction = sawAction || e.Kind == "action" && e.Op == "pass" && e.Source == "timer" && e.EffectiveSource == "sse" && e.Count == 0 && e.FirstAt.IsZero()
			}
			wantPosts := 1
			if ownDiscard {
				wantPosts++
			}
			mu.Lock()
			defer mu.Unlock()
			if !sawTimer || !sawSSE || !sawAction || reads != 3 || posts != wantPosts {
				t.Fatalf("timer=%t sse=%t action=%t GET=%d POST=%d", sawTimer, sawSSE, sawAction, reads, posts)
			}
		})
	}
}

func TestV8ChiRecheckValidatorFailureRetriesAsRecovery(t *testing.T) {
	_, fc := gateFixture()
	start := fc.now()
	var mu sync.Mutex
	var tags []string
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		tags = append(tags, q.Header.Get("If-None-Match"))
		if len(tags) == 1 {
			w.Header().Set("ETag", `"mismatch"`)
			w.WriteHeader(304)
			return
		}
		jsonOut(w, finalFrame(31))
	})
	r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
	cache := &snapshotCache{}
	cache.remember(platform.State{Seq: 30, Snapshot: recheckBoard()}, `"peng"`)
	intent := &readIntent{gate: &r.gate, origin: "chi_recheck"}
	ctx, trace := captureTrace(t, t.Context(), "")
	done := make(chan error, 1)
	go func() {
		_, _, err := r.readStateIntent(ctx, "recheck", 0, cache, readResponse, true, intent)
		done <- err
	}()
	fc.reach(t, start.Add(readPace))
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("retry stalled")
	}
	var granted []string
	for _, e := range trace() {
		if e.Kind == "gate" {
			granted = append(granted, e.EffectiveSource)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if !reflect.DeepEqual(tags, []string{`"peng"`, ""}) || !reflect.DeepEqual(granted, []string{"chi_recheck", "resync"}) {
		t.Fatalf("tags=%q admitted=%v", tags, granted)
	}
}

func TestV8TransportUnverifiedChiCannotPostOrConsumeBoundary(t *testing.T) {
	for _, partial := range []bool{false, true} {
		t.Run(fmt.Sprintf("missing_responders=%t", partial), func(t *testing.T) {
			_, fc := gateFixture()
			start := fc.now()
			pass, chi := make(chan struct{}), make(chan struct{})
			var mu sync.Mutex
			var reads, posts int
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					w.Header().Set("Content-Type", "text/event-stream")
					w.(http.Flusher).Flush()
					for i, ch := range []chan struct{}{pass, chi} {
						select {
						case <-q.Context().Done():
							return
						case <-ch:
						}
						fmt.Fprintf(w, "data: {\"seq\":%d}\n\n", 12+i)
						w.(http.Flusher).Flush()
					}
					<-q.Context().Done()
					return
				}
				mu.Lock()
				defer mu.Unlock()
				if q.Method == "POST" {
					posts++
					if posts == 1 {
						close(pass)
					} else if posts == 2 {
						if reads != 3 {
							t.Errorf("acted on unverified chi at GET %d", reads)
						}
						close(chi)
					} else {
						t.Errorf("duplicate POST %d", posts)
					}
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
				reads++
				s := recheckBoard()
				switch reads {
				case 1:
					jsonOut(w, platform.State{Seq: 10, Snapshot: s})
				case 2:
					s.Phase = "response_chi"
					seq := int64(11)
					if partial {
						seq = 12
						s.RespondingSeats = nil
					}
					w.Header().Set("ETag", `"unverified"`)
					jsonOut(w, platform.State{Seq: seq, Snapshot: s})
				case 3:
					if q.Header.Get("If-None-Match") != "" {
						t.Error("recovery reused unverified board")
					}
					s.Phase = "response_chi"
					jsonOut(w, platform.State{Seq: 12, Snapshot: s})
				default:
					st := finalFrame(13)
					st.Snapshot.Seat = s.Seat
					jsonOut(w, st)
				}
			})
			r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
			r.fallback = 300 * time.Millisecond
			ctx, trace := captureTrace(t, t.Context(), "")
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			done := make(chan error, 1)
			go func() { done <- r.playConfigured(ctx, "check", time.Second) }()
			fc.reach(t, start.Add(readPace))
			third := 70*time.Millisecond + r.fallback
			if partial {
				third = 2 * readPace
			}
			fc.reach(t, start.Add(third))
			fc.reach(t, start.Add(third+readPace))
			select {
			case err := <-done:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("worker did not terminate")
			}
			merged := 0
			for _, e := range trace() {
				if e.Kind == "scheduler" && e.Op == "chi_recheck.merged" {
					merged++
					if e.Seq != 12 {
						t.Fatalf("stale cursor %d spent the obligation", e.Seq)
					}
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if reads != 4 || posts != 2 || merged != 1 {
				t.Fatalf("reads=%d posts=%d merges=%d", reads, posts, merged)
			}
		})
	}
}

func TestV8TransportReconnectFenceSurvivesTwoShortChiReads(t *testing.T) {
	for _, nextRound := range []bool{false, true} {
		t.Run(fmt.Sprintf("next_round=%t", nextRound), func(t *testing.T) {
			_, fc := gateFixture()
			start := fc.now()
			firstPass, chiPass := make(chan struct{}), make(chan struct{})
			var mu sync.Mutex
			var streams, reads, posts int
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					mu.Lock()
					streams++
					n := streams
					mu.Unlock()
					w.Header().Set("Content-Type", "text/event-stream")
					cursor := 20
					unblock := firstPass
					if n > 1 {
						cursor, unblock = 30, chiPass
					}
					fmt.Fprintf(w, "data: {\"seq\":%d}\n\n", cursor)
					w.(http.Flusher).Flush()
					select {
					case <-q.Context().Done():
						return
					case <-unblock:
					}
					if n == 1 {
						return
					}
					cursor = 31
					if nextRound {
						cursor = 4
					}
					fmt.Fprintf(w, "data: {\"seq\":%d}\n\n", cursor)
					w.(http.Flusher).Flush()
					<-q.Context().Done()
					return
				}
				mu.Lock()
				defer mu.Unlock()
				if q.Method == "POST" {
					posts++
					switch posts {
					case 1:
						close(firstPass)
					case 2:
						if reads != 4 {
							t.Errorf("reconnect authorized POST after only %d reads", reads)
						}
						close(chiPass)
					default:
						t.Errorf("duplicate action")
					}
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
				reads++
				s := recheckBoard()
				switch reads {
				case 1:
					jsonOut(w, platform.State{Seq: 20, Snapshot: s})
				case 2, 3:
					s.Phase = "response_chi"
					jsonOut(w, platform.State{Seq: 25, Snapshot: s})
				case 4:
					s.Phase = "response_chi"
					seq := int64(30)
					if nextRound {
						seq, s.RoundNo = 3, 2
					}
					jsonOut(w, platform.State{Seq: seq, Snapshot: s})
				default:
					st := finalFrame(31)
					st.Snapshot.Seat = s.Seat
					if nextRound {
						st.Seq, st.Snapshot.RoundNo = 4, 2
					}
					jsonOut(w, st)
				}
			})
			r.gate.nowFn, r.gate.timerFn = fc.now, fc.timer
			r.fallback = 300 * time.Millisecond
			ctx, trace := captureTrace(t, t.Context(), "")
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			done := make(chan error, 1)
			go func() { done <- r.playConfigured(ctx, "generation", time.Second) }()
			for _, d := range []time.Duration{70, 370, 670, 740} {
				fc.reach(t, start.Add(d*time.Millisecond))
			}
			select {
			case err := <-done:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(3 * time.Second):
				t.Fatal("worker did not finish")
			}
			timerReads := 0
			for _, e := range trace() {
				if e.Kind == "gate" && e.Source == "timer" {
					timerReads++
					if e.EffectiveSource != "timer" {
						t.Fatalf("force escalated watchdog to %s", e.EffectiveSource)
					}
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if reads != 5 || posts != 2 || streams != 2 || timerReads != 2 {
				t.Fatalf("GET=%d POST=%d streams=%d watchdogs=%d", reads, posts, streams, timerReads)
			}
		})
	}
}
