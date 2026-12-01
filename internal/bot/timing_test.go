package bot

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func captureTrace(t *testing.T, ctx context.Context, dir string) (context.Context, func() []timing.Event) {
	t.Helper()
	if dir == "" {
		dir = t.TempDir()
	}
	r, err := timing.Open(dir, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	return timing.WithRecorder(ctx, r), func() []timing.Event {
		if err := r.Close(); err != nil {
			t.Fatal(err)
		}
		files, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
		if len(files) != 1 {
			t.Fatalf("use an empty fixture directory; files=%d", len(files))
		}
		f, err := os.Open(files[0])
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		var evs []timing.Event
		dec := json.NewDecoder(f)
		for {
			var e timing.Event
			err := dec.Decode(&e)
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			evs = append(evs, e)
		}
		return evs
	}
}

func TestTraceSeparatesActionAndStateRetry(t *testing.T) {
	reads := 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			time.Sleep(15 * time.Millisecond)
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		reads++
		if reads == 1 {
			w.Header().Set("Retry-After", "0.03")
			w.WriteHeader(429)
			jsonOut(w, map[string]string{"code": "RATE_LIMITED"})
			return
		}
		if reads >= 3 {
			jsonOut(w, map[string]bool{"finished": true})
			return
		}
		time.Sleep(12 * time.Millisecond)
		jsonOut(w, frame(8, 1, "response_peng", ""))
	})
	ctx, stop := context.WithTimeout(context.Background(), 4*time.Second)
	defer stop()
	ctx, done := captureTrace(t, ctx, "")
	if err := r.play(ctx, "private-secret-game"); err != nil {
		t.Fatal(err)
	}
	var a timing.Event
	observed, gates := 0, 0
	for _, e := range done() {
		if e.Kind == "action" {
			a = e
		}
		if e.Kind == "observe" && e.Op == "pass" {
			observed++
		}
		if e.Kind == "gate" && e.Op == "state.full" {
			gates++
			if e.Attempt < 1 || e.Cycle == 0 {
				t.Fatalf("unbound state read %+v", e)
			}
		}
	}
	if gates != reads {
		t.Fatalf("gate samples %d, state requests %d", gates, reads)
	}
	if a.Game != timing.GameTag("private-secret-game") || a.Cycle == 0 || a.Source != "startup" || a.Outcome != "ok" || a.Seq != 8 || observed != 1 {
		t.Fatalf("action=%+v observed=%d", a, observed)
	}
	for k, min := range map[string]int64{"state_full": 11000, "action": 14000, "backoff": 245000, "wake_to_ack": 260000, "decide": 0, "queue": 0, "pace": 0, "observed_to_submit": 0} {
		n, ok := a.US[k]
		if !ok || n < min {
			t.Errorf("%s=%d, want >=%d present=%v", k, n, min, ok)
		}
	}
	if a.ObservedAt.After(a.SubmittedAt) || a.SubmittedAt.After(a.At) {
		t.Fatal("invalid causal times")
	}
}

func TestCoalescedNoticesPreserveWatermarks(t *testing.T) {
	b := newInbox()
	now := time.Now()
	b.push(4, now)
	b.push(6, now.Add(time.Millisecond))
	<-b.signal
	x := b.take()
	if x.count != 2 || x.firstSeq != 4 || x.lastSeq != 6 || x.first != now || x.last.Sub(x.first) != time.Millisecond {
		t.Fatal(x)
	}
	select {
	case <-b.signal:
		t.Fatal("duplicate wake")
	default:
	}
	b.push(7, now)
	<-b.signal
	if b.take().count != 1 {
		t.Fatal("batch did not reset")
	}
}

func TestLimitedPassKeepsOnlyProvenCausalChain(t *testing.T) {
	for _, changed := range []bool{false, true} {
		posts := 0
		run := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
			if strings.HasSuffix(q.URL.Path, "/notify") {
				silentStream(w, q)
				return
			}
			if strings.HasSuffix(q.URL.Path, "/action") {
				posts++
				if posts == 1 {
					time.Sleep(12 * time.Millisecond)
					w.WriteHeader(429)
					jsonOut(w, map[string]string{"code": "PRIVATE_ROOM_123"})
				} else {
					jsonOut(w, map[string]bool{"ok": true})
				}
				return
			}
			if posts == 2 {
				jsonOut(w, map[string]bool{"finished": true})
				return
			}
			phase := "response_peng"
			if posts == 1 && changed {
				phase = "response_chi"
			}
			jsonOut(w, frame(3, 1, phase, ""))
		})
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		ctx, read := captureTrace(t, ctx, "")
		if err := run.play(ctx, "local-game"); err != nil {
			t.Fatal(err)
		}
		cancel()
		var acts []timing.Event
		for _, e := range read() {
			if e.Code == "PRIVATE_ROOM_123" {
				t.Error("unrecognized code leaked")
			}
			if e.Kind == "action" {
				acts = append(acts, e)
			}
		}
		if len(acts) != 2 {
			t.Fatal(acts)
		}
		a, b := acts[0], acts[1]
		if a.Attempt != 1 {
			t.Errorf("first attempt=%d", a.Attempt)
		}
		if changed {
			if b.Attempt != 1 || b.US["backoff"] > 0 || b.US["prior_action"] > 0 {
				t.Fatalf("different window inherited time: %+v", b)
			}
		} else if b.Attempt != 2 || b.ObservedAt != a.ObservedAt || b.US["wake_to_ack"] < 260000 || b.US["backoff"] < 245000 || b.US["prior_action"] < 11000 || b.Source != "startup" {
			t.Errorf("lost retry chain: %+v", b)
		}
	}
}

func TestHistoryConfirmationKeepsFirstEligibleObservation(t *testing.T) {
	full, delta, posts := 0, 0, 0
	run := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		if q.URL.Query().Get("seq") != "0" {
			delta++
			time.Sleep(10 * time.Millisecond)
			if delta == 1 {
				jsonOut(w, map[string]any{"pending": true, "seq": 11})
				return
			}
			jsonOut(w, map[string]any{"seq": 12, "events": []map[string]any{{"seq": 11, "type": "pass"}, {"seq": 12, "type": "tile_discarded"}}})
			return
		}
		full++
		if posts == 2 {
			jsonOut(w, map[string]bool{"finished": true})
			return
		}
		seq := 10
		if full > 1 {
			seq = 12
		}
		jsonOut(w, frame(seq, 1, "response_peng", ""))
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ctx, read := captureTrace(t, ctx, "")
	if err := run.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	var first time.Time
	var final timing.Event
	reasons := map[string]bool{}
	for _, e := range read() {
		if e.Seq == 12 && e.Kind == "observe" && first.IsZero() {
			first = e.At
		}
		if e.Kind == "action" {
			final = e
		}
		if e.Kind == "recovery" && e.SinceSeq == 10 {
			reasons[e.Outcome] = true
		}
	}
	if !reasons["pending"] || !reasons["new_discard"] {
		t.Error("missing reconcile evidence:", reasons)
	}
	if first.IsZero() || !final.ObservedAt.Equal(first) || final.US["state_delta"] < 19000 || final.US["continuation_wait"] == 0 {
		t.Fatalf("earliest=%v action=%+v", first, final)
	}
}

func TestTimerReadinessIsNotANotification(t *testing.T) {
	r, _ := timing.Open("", io.Discard)
	defer r.Close()
	ctx := timing.WithRecorder(context.Background(), r)
	at := time.Now()
	c := newClock(ctx, "timer", noticeBatch{}, at, at.Add(11*time.Millisecond))
	if c.stages["schedule"] != 11*time.Millisecond || c.batch.count != 0 || !c.batch.first.IsZero() {
		t.Fatalf("bad timer %+v", c)
	}
}

func TestTraceUnresolvedReadsDoNotForgetOrInventRetry(t *testing.T) {
	for _, tc := range []struct {
		mid     string
		changed bool
	}{{"pending", false}, {"missing", false}, {"missing", true}} {
		posts, reads := 0, 0
		r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
			if strings.HasSuffix(q.URL.Path, "/notify") {
				silentStream(w, q)
				return
			}
			if strings.HasSuffix(q.URL.Path, "/action") {
				posts++
				if posts == 1 {
					w.WriteHeader(429)
					jsonOut(w, map[string]string{"code": "RATE_LIMITED"})
				} else {
					jsonOut(w, map[string]bool{"ok": true})
				}
				return
			}
			reads++
			if posts == 2 {
				jsonOut(w, map[string]bool{"finished": true})
				return
			}
			if reads == 2 && tc.mid == "pending" {
				jsonOut(w, map[string]any{"seq": 4, "pending": true})
				return
			}
			tile := "5w"
			if reads == 2 {
				tile = ""
			} else if reads >= 3 && tc.changed {
				tile = "6w"
			}
			jsonOut(w, frame(4, 1, "draw", tile))
		})
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		ctx, read := captureTrace(t, ctx, "")
		err := r.play(ctx, "test")
		cancel()
		if err != nil {
			t.Fatal(err)
		}
		var a []timing.Event
		for _, e := range read() {
			if e.Kind == "action" {
				a = append(a, e)
			}
		}
		if len(a) != 2 {
			t.Fatalf("%v actions", len(a))
		}
		joined := a[1].Attempt == 2 && a[1].ObservedAt.Equal(a[0].ObservedAt) && a[1].US["backoff"] >= 245000
		if joined == tc.changed || tc.changed && a[1].US["backoff"] != 0 {
			t.Errorf("%+v attempt=%d backoff=%d first=%v", tc, a[1].Attempt, a[1].US["backoff"], a[1].ObservedAt.Equal(a[0].ObservedAt))
		}
	}
}
