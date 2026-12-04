package bot

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func board(round int, phase string, n int) *platform.Snapshot {
	wall := 83 - n
	rivers := make([][]string, 4)
	for i := 0; i < n; i++ {
		rivers[0] = append(rivers[0], "3w")
	}
	s := &platform.Snapshot{RoundNo: round, Phase: phase, Seat: 1, Turn: 0, WallRemaining: &wall, Discards: rivers, Melds: make([][]json.RawMessage, 4)}
	if n > 0 {
		s.LastDiscard = "3w"
	}
	return s
}

func TestAdaptiveCoverageNeverConsumesANewerHintOrReconnect(t *testing.T) {
	b := newInbox()
	b.filter = true
	at := time.Now()
	b.offer(6, at, false)
	b.offer(5, at, false)
	if got := b.cover(5); got != 0 {
		t.Fatalf("discarded newer in out-of-order batch: %v", got)
	}
	<-b.signal
	if x := b.take(); x.high != 6 {
		t.Fatal(x)
	}
	if b.offer(4, at, false) {
		t.Fatal("stale notice scheduled a GET")
	}
	b.offer(7, at, false)
	b.offer(8, at, false)
	if n := b.cover(8); n != 2 {
		t.Fatalf("in-flight response covered %d/2", n)
	}
	select {
	case <-b.signal:
		t.Fatal("left stale wake")
	default:
	}
	if !b.offer(8, at, true) {
		t.Fatal("reconnect silently discarded")
	}
	if b.cover(8) != 0 {
		t.Fatal("old in-flight snapshot canceled mandatory reconnect")
	}
	<-b.signal
	if !b.take().force {
		t.Fatal("reconnect lost")
	}
}

func TestBoundaryAnchorUsesActualReadStartAndNeverResetsOnPass(t *testing.T) {
	t0 := time.Now()
	p := newPollPlan(220*time.Millisecond, time.Second)
	seen := func(n int, seq int64, start time.Duration) {
		p.observe(platform.State{Seq: seq, Snapshot: board(1, "response_peng", n)}, t0.Add(start), t0.Add(start+40*time.Millisecond), "sse")
	}
	p.observe(platform.State{Seq: 3, Snapshot: board(1, "draw", 0)}, t0, t0.Add(40*time.Millisecond), "startup")
	seen(1, 4, 100*time.Millisecond)
	expected := t0.Add(1100 * time.Millisecond)
	if p.probeAt != expected {
		t.Fatalf("probe anchor %v want %v", p.probeAt, expected)
	}
	for i := 1; i <= 12; i++ {
		seen(1, int64(4+i), time.Duration(100+i*68)*time.Millisecond)
	}
	if when, src := p.next(); src != "phase_probe" || when != expected {
		t.Fatalf("next %s %s", when, src)
	}
	p.observe(platform.State{Seq: 16, Snapshot: board(1, "response_peng", 1)}, expected, expected.Add(40*time.Millisecond), "phase_probe")
	due, src := p.next()
	if src != "phase_retry" || due.Before(expected.Add(120*time.Millisecond)) {
		t.Fatalf("retry %v %s", due, src)
	}
	p.observe(platform.State{Seq: 16, Snapshot: board(1, "response_peng", 1)}, due, due.Add(40*time.Millisecond), "phase_retry")
	if when, src := p.next(); src != "timer" || when != due.Add(260*time.Millisecond) {
		t.Fatalf("repeated boundary: %s %s", when, src)
	}
	// A new discard with the same face is a different window.
	seen(2, 18, 1600*time.Millisecond)
	if p.probeAt != t0.Add(2600*time.Millisecond) {
		t.Fatal("second 3w not armed")
	}
}

func TestPartialStartupGapAndUnknownRulesNeverPredict(t *testing.T) {
	t0 := time.Now()
	for _, timeout := range []time.Duration{0, time.Second} {
		p := newPollPlan(220*time.Millisecond, timeout)
		observe := func(s *platform.Snapshot, seq int64, gap bool) {
			p.observe(platform.State{Seq: seq, Snapshot: s, Gap: gap}, t0, t0.Add(30*time.Millisecond), "timer")
		}
		observe(board(1, "response_peng", 1), 2, false)
		if !p.probeAt.IsZero() {
			t.Fatal("predicted from a mid-window join")
		}
		partial := board(1, "draw", 1)
		partial.Melds = nil
		observe(partial, 3, false)
		observe(board(1, "response_peng", 2), 4, false)
		if !p.probeAt.IsZero() {
			t.Fatal("predicted across partial state")
		}
		observe(board(1, "response_peng", 3), 6, true)
		if !p.probeAt.IsZero() {
			t.Fatal("predicted across gap")
		}
		observe(board(2, "response_peng", 1), 10, false)
		if !p.probeAt.IsZero() {
			t.Fatal("predicted across rounds")
		}
		if timeout == 0 {
			observe(board(2, "response_peng", 2), 11, false)
			if !p.probeAt.IsZero() {
				t.Fatal("guessed rules")
			}
		}
	}
}

func TestAdaptiveRoomPollTracksAttachedNotHistoricalTables(t *testing.T) {
	r := &Runner{pollMode: "adaptive", roomPoll: 450 * time.Millisecond}
	for _, tc := range []struct {
		status                       string
		active, seen, tableM, rulesM int
		want                         time.Duration
	}{
		{"registering", 0, 0, 10, 0, 150 * time.Millisecond},
		{"running", 9, 10, 10, 0, 2 * time.Second},
		{"running", 9, 10, 0, 10, 2 * time.Second},
		{"running", 0, 10, 10, 0, 450 * time.Millisecond},
		{"running", 10, 10, 0, 10, 2 * time.Second},
		{"running", 10, 10, 0, 0, 150 * time.Millisecond},
		{"running", 10, 10, 10, 0, 2 * time.Second},
	} {
		d := newRoomDiscovery()
		var roster []platform.Game
		for i := range tc.seen {
			roster = append(roster, platform.Game{GameID: fmt.Sprint(i), Status: "running"})
		}
		m := knownTableCount(tc.tableM, tc.rulesM)
		if _, err := d.resolve(t.Context(), r, "room", roster, m, time.Now()); err != nil {
			t.Fatal(err)
		}
		if got := d.interval(r, tc.status, tc.active, m); got != tc.want {
			t.Errorf("%+v got %v", tc, got)
		}
	}
	r.pollMode = "legacy"
	if got := (&roomDiscovery{started: 10, complete: true}).interval(r, "running", 9, 10); got != 450*time.Millisecond {
		t.Fatal(got)
	}
}

func TestAcceptedProfileIsDefaultAndLegacyRemainsSelectable(t *testing.T) {
	r := NewRunner(nil, nil)
	if r.pollMode != "adaptive" {
		t.Fatalf("default mode=%q", r.pollMode)
	}
	if err := r.SetPollMode("legacy"); err != nil || r.pollMode != "legacy" {
		t.Fatalf("rollback: %s %v", r.pollMode, err)
	}
}

func TestRegressedOrSlowEvidenceCannotRearmPeng(t *testing.T) {
	base := time.Now()
	p := newPollPlan(220*time.Millisecond, time.Second)
	p.observe(platform.State{Seq: 10, Snapshot: board(1, "draw", 0)}, base, base.Add(2*time.Second), "timer")
	p.observe(platform.State{Seq: 11, Snapshot: board(1, "response_peng", 1)}, base.Add(2010*time.Millisecond), base.Add(2050*time.Millisecond), "sse")
	if !p.probeAt.IsZero() {
		t.Fatal("slow prior read anchored a window")
	}
	for _, n := range []int{9, 9, 11} {
		k := 0
		if n == 11 {
			k = 1
		}
		p.observe(platform.State{Seq: int64(n), Snapshot: board(1, "response_peng", k)}, base.Add(2100*time.Millisecond), base.Add(2140*time.Millisecond), "timer")
	}
	if !p.probeAt.IsZero() {
		t.Fatal("stale board history rearmed prior window")
	}
	b := newInbox()
	b.filter = true
	b.cover(10)
	b.cover(9)
	if b.offer(10, base, false) {
		t.Fatal("regressed a covered watermark")
	}
}

func TestOrdinaryReadFindingSilentChiFulfillsBoundary(t *testing.T) {
	now := time.Now()
	p := newPollPlan(220*time.Millisecond, time.Second)
	p.observe(platform.State{Seq: 1, Snapshot: board(1, "draw", 0)}, now, now.Add(40*time.Millisecond), "startup")
	p.observe(platform.State{Seq: 2, Snapshot: board(1, "response_peng", 1)}, now.Add(80*time.Millisecond), now.Add(120*time.Millisecond), "sse")
	target := p.probeAt
	merged := p.observe(platform.State{Seq: 2, Snapshot: board(1, "response_chi", 1)}, target.Add(-10*time.Millisecond), target.Add(30*time.Millisecond), "timer")
	if merged != "probe.merged" || !p.probeAt.IsZero() {
		t.Fatalf("reason=%q next=%s", merged, p.probeAt)
	}
}

func TestAdaptiveNeverActsOnPendingSnapshot(t *testing.T) {
	var mu sync.Mutex
	reads, posts := 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		reads++
		if reads == 1 {
			f := frame(4, 1, "response_peng", "")
			f["pending"] = true
			jsonOut(w, f)
			return
		}
		jsonOut(w, map[string]bool{"finished": true})
	})
	r.pollMode = "adaptive"
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if posts != 0 || reads != 2 {
		t.Fatalf("posts=%d reads=%d", posts, reads)
	}
}

func TestAdaptiveUnknownRoundCannotReopenAcknowledgedPass(t *testing.T) {
	var mu sync.Mutex
	reads, posts := 0, 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if strings.HasSuffix(q.URL.Path, "/action") {
			posts++
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		reads++
		if reads > 4 {
			jsonOut(w, map[string]bool{"finished": true})
			return
		}
		f := frame(10, 1, "response_peng", "")
		if reads == 2 || reads == 3 {
			delete(f["snapshot"].(map[string]any), "round_no")
		}
		jsonOut(w, f)
	})
	r.pollMode = "adaptive"
	r.fallback = 70 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := r.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if posts != 1 || reads != 5 {
		t.Fatalf("posts=%d reads=%d", posts, reads)
	}
}

func TestAdaptiveWatchdogKeepsDeadlineDuringSlowReceipt(t *testing.T) {
	var mu sync.Mutex
	reads := 0
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		if strings.HasSuffix(q.URL.Path, "/action") {
			time.Sleep(160 * time.Millisecond)
			jsonOut(w, map[string]bool{"ok": true})
			return
		}
		mu.Lock()
		defer mu.Unlock()
		reads++
		if reads == 1 {
			jsonOut(w, frame(4, 1, "draw", "4w"))
			return
		}
		jsonOut(w, map[string]bool{"finished": true})
	})
	r.pollMode = "adaptive"
	r.fallback = 60 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	ctx, trace := captureTrace(t, ctx, "")
	if err := r.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	for _, e := range trace() {
		if e.Kind == "wake" && e.Op == "timer" && e.US["schedule"] >= 85000 {
			return
		}
	}
	t.Fatal("overdue absolute watchdog was restarted or mis-timed")
}

// Exercise the same server clock, full boards and ~40ms HTTP round trips for
// each mode. The peng→chi transition deliberately does not publish a watermark.
func TestSilentPhaseWithNetworkDelay(t *testing.T) {
	for _, mode := range []string{"legacy", "adaptive"} {
		t.Run(mode, func(t *testing.T) {
			var mu sync.Mutex
			initial, subscribed, opened, pengAck := make(chan struct{}), make(chan struct{}), make(chan struct{}), make(chan struct{})
			var once sync.Once
			var openAt, chiAt time.Time
			var phases []string
			var reads int
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			dir := os.Getenv("HACHIMITSU_SPEED_FIXTURE_DIR")
			if dir != "" {
				dir = filepath.Join(dir, "silent", mode)
			}
			ctx, trace := captureTrace(t, ctx, dir)
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprint(w, "data: {\"seq\":10}\n\n")
					w.(http.Flusher).Flush()
					close(subscribed)
					select {
					case <-opened:
					case <-q.Context().Done():
						return
					}
					fmt.Fprint(w, "data: {\"seq\":11}\n\n")
					w.(http.Flusher).Flush()
					select {
					case <-pengAck:
					case <-q.Context().Done():
						return
					}
					fmt.Fprint(w, "data: {\"seq\":12}\n\ndata: {\"seq\":12}\n\ndata: {\"seq\":10}\n\n")
					w.(http.Flusher).Flush()
					<-q.Context().Done()
					return
				}
				time.Sleep(20 * time.Millisecond)
				mu.Lock()
				if strings.HasSuffix(q.URL.Path, "/action") {
					var a platform.Action
					_ = json.NewDecoder(q.Body).Decode(&a)
					if a.Action != "pass" || a.Tile != "" {
						t.Errorf("action: %v", a)
					}
					phase := "peng"
					if time.Since(openAt) >= time.Second {
						phase = "chi"
						chiAt = time.Now()
					}
					phases = append(phases, phase)
					if len(phases) == 1 {
						close(pengAck)
					}
					mu.Unlock()
					time.Sleep(20 * time.Millisecond)
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
				reads++
				var response any
				first := openAt.IsZero()
				switch {
				case len(phases) >= 2:
					response = map[string]bool{"finished": true}
				case first:
					response = map[string]any{"seq": 10, "snapshot": board(1, "draw", 0)}
				default:
					phase := "response_peng"
					if time.Since(openAt) >= time.Second {
						phase = "response_chi"
					}
					s := board(1, phase, 1)
					s.RespondingSeats = []int{1}
					response = map[string]any{"seq": 11 + len(phases), "snapshot": s}
				}
				mu.Unlock()
				time.Sleep(20 * time.Millisecond)
				jsonOut(w, response)
				if first {
					once.Do(func() { close(initial) })
				}
			})
			r.pollMode = mode
			done := make(chan error, 1)
			go func() { done <- r.playConfigured(ctx, "fixture", time.Second) }()
			select {
			case <-initial:
			case <-ctx.Done():
				t.Fatal("no initial state")
			}
			select {
			case <-subscribed:
			case <-ctx.Done():
				t.Fatal("no stream")
			}
			time.Sleep(40 * time.Millisecond)
			mu.Lock()
			openAt = time.Now()
			close(opened)
			mu.Unlock()
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			mu.Lock()
			defer mu.Unlock()
			if len(phases) != 2 || phases[0] != "peng" || phases[1] != "chi" {
				t.Fatalf("phases: %v", phases)
			}
			lag := chiAt.Sub(openAt.Add(time.Second))
			if lag < 0 || lag >= time.Second {
				t.Fatalf("missed silent transition by %s", lag)
			}
			t.Logf("server opening chi -> received pass: %v, reads: %d", lag, reads)
			armed, checked := false, false
			for _, e := range trace() {
				armed = armed || (e.Kind == "scheduler" && e.Op == "probe.armed")
				checked = checked || (e.Kind == "wake" && e.Op == "phase_probe") || (e.Kind == "scheduler" && e.Op == "probe.merged")
			}
			if mode == "adaptive" && (!armed || !checked) {
				t.Fatalf("silent transition was not anticipated: armed=%v checked=%v", armed, checked)
			}
		})
	}
}

func TestAdaptiveInflightFullCoversPendingStreamBatch(t *testing.T) {
	var mu sync.Mutex
	gets := 0
	reading, flushed, firstDone, later := make(chan struct{}), make(chan struct{}), make(chan struct{}), make(chan struct{})
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			w.Header().Set("Content-Type", "text/event-stream")
			w.(http.Flusher).Flush()
			select {
			case <-reading:
			case <-q.Context().Done():
				return
			}
			fmt.Fprint(w, "data: {\"seq\":7}\n\ndata: {\"seq\":9}\n\ndata: {\"seq\":8}\n\n")
			w.(http.Flusher).Flush()
			close(flushed)
			select {
			case <-later:
			case <-q.Context().Done():
				return
			}
			fmt.Fprint(w, "data: {\"seq\":10}\n\n")
			w.(http.Flusher).Flush()
			<-q.Context().Done()
			return
		}
		if !strings.HasSuffix(q.URL.Path, "/state") {
			t.Error("unexpected mutation")
			w.WriteHeader(400)
			return
		}
		mu.Lock()
		gets++
		n := gets
		mu.Unlock()
		if n == 1 {
			close(reading)
			select {
			case <-flushed:
			case <-q.Context().Done():
				return
			}
			time.Sleep(45 * time.Millisecond)
			jsonOut(w, frame(9, 1, "deal", ""))
			close(firstDone)
			return
		}
		select {
		case <-later:
		default:
			t.Error("duplicate read solely for a covered notification")
		}
		jsonOut(w, map[string]bool{"finished": true})
	})
	r.pollMode = "adaptive"
	r.fallback = 2 * time.Second
	ctx, cancel := context.WithTimeout(context.Background(), 2500*time.Millisecond)
	defer cancel()
	ctx, trace := captureTrace(t, ctx, "")
	done := make(chan error, 1)
	go func() { done <- r.play(ctx, "test") }()
	select {
	case <-firstDone:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	time.Sleep(160 * time.Millisecond)
	close(later)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	covered := 0
	for _, e := range trace() {
		if e.Kind == "scheduler" && e.Op == "sse.covered" {
			covered += e.Count
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if gets != 2 || covered < 2 {
		t.Fatalf("reads=%d watermark coverage=%d", gets, covered)
	}
}

func TestAdaptiveReconnectSameSeqConfirmsBeforeWatchdog(t *testing.T) {
	var mu sync.Mutex
	gets, streams := 0, 0
	first := make(chan struct{})
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			mu.Lock()
			streams++
			n := streams
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			w.(http.Flusher).Flush()
			select {
			case <-first:
			case <-q.Context().Done():
				return
			}
			time.Sleep(35 * time.Millisecond)
			fmt.Fprint(w, "data: {\"seq\":5}\n\n")
			w.(http.Flusher).Flush()
			if n == 1 {
				return
			}
			<-q.Context().Done()
			return
		}
		mu.Lock()
		gets++
		n := gets
		mu.Unlock()
		if n == 1 {
			jsonOut(w, frame(5, 1, "deal", ""))
			close(first)
			return
		}
		jsonOut(w, map[string]bool{"finished": true})
	})
	r.pollMode = "adaptive"
	r.fallback = 3 * time.Second
	ctx, stop := context.WithTimeout(context.Background(), 1500*time.Millisecond)
	defer stop()
	ctx, trace := captureTrace(t, ctx, "")
	if err := r.play(ctx, "g"); err != nil {
		t.Fatal(err)
	}
	saw := false
	for _, e := range trace() {
		if e.Kind == "wake" && e.Op == "reconnect" {
			saw = true
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if !saw || gets != 2 || streams != 2 {
		t.Fatalf("forced=%v gets=%d streams=%d", saw, gets, streams)
	}
}
