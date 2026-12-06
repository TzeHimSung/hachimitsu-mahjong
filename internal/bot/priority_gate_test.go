package bot

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestReadGateUrgentPreemptsBackgroundAndHandlesCancel(t *testing.T) {
	var g readGate
	ctx := context.Background()

	// Hold the gate so waiters queue up.
	if err := g.acquire(ctx, readUrgent); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var order []string
	record := func(name string) {
		mu.Lock()
		order = append(order, name)
		mu.Unlock()
	}

	bg1Queued := make(chan struct{})
	bgCancelQueued := make(chan struct{})
	urg1Queued := make(chan struct{})
	resp1Queued := make(chan struct{})
	var wg sync.WaitGroup

	cancelCtx, cancel := context.WithCancel(ctx)
	wg.Add(4)
	go func() {
		defer wg.Done()
		close(bg1Queued)
		if err := g.acquire(ctx, readBackground); err != nil {
			t.Errorf("bg1: %v", err)
			return
		}
		record("bg1")
		g.release()
	}()
	<-bg1Queued
	time.Sleep(15 * time.Millisecond)

	go func() {
		defer wg.Done()
		close(bgCancelQueued)
		if err := g.acquire(cancelCtx, readBackground); err == nil {
			record("bg_canceled")
			g.release()
		}
	}()
	<-bgCancelQueued
	time.Sleep(15 * time.Millisecond)

	go func() {
		defer wg.Done()
		close(urg1Queued)
		if err := g.acquire(ctx, readUrgent); err != nil {
			t.Errorf("urg1: %v", err)
			return
		}
		record("urg1")
		g.release()
	}()
	<-urg1Queued
	time.Sleep(15 * time.Millisecond)

	go func() {
		defer wg.Done()
		close(resp1Queued)
		if err := g.acquire(ctx, readResponse); err != nil {
			t.Errorf("resp1: %v", err)
			return
		}
		record("resp1")
		g.release()
	}()
	<-resp1Queued
	time.Sleep(15 * time.Millisecond)

	// Cancel the second background waiter before releasing.
	cancel()
	time.Sleep(15 * time.Millisecond)

	g.release()
	wg.Wait()

	want := []string{"resp1", "urg1", "bg1"}
	if len(order) != len(want) {
		t.Fatalf("order=%v want %v", order, want)
	}
	for i := range want {
		if order[i] != want[i] {
			t.Fatalf("order=%v want %v", order, want)
		}
	}
}

func TestSSEAwareAdaptiveWatchdogRelaxesOnlyWhenHealthy(t *testing.T) {
	t0 := time.Now()
	p := newPollPlan(220*time.Millisecond, time.Second)

	// 1. When sseHealthy=false, settled and idle opponent turn MUST stay at 220ms fallback.
	sSettled := board(1, "settled", 1)
	p.observeContext(platform.State{Seq: 5, Snapshot: sSettled}, t0, t0.Add(20*time.Millisecond), "timer", false, false)
	when, why := p.next()
	if why != "timer" || when.Sub(t0.Add(20*time.Millisecond)) != 220*time.Millisecond {
		t.Fatalf("unhealthy settled watchdog=%v why=%s want 220ms", when.Sub(t0.Add(20*time.Millisecond)), why)
	}

	// 2. When sseHealthy=true, settled relaxes to 2500ms.
	p.observeContext(platform.State{Seq: 5, Snapshot: sSettled}, t0.Add(30*time.Millisecond), t0.Add(50*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(50*time.Millisecond)) != 2500*time.Millisecond {
		t.Fatalf("healthy settled watchdog=%v why=%s want 2.5s", when.Sub(t0.Add(50*time.Millisecond)), why)
	}

	// 3. When sseHealthy=true and draw turn != seat (seat=1, turn=0), relaxes to 2000ms.
	sOppDraw := board(2, "draw", 0)
	p.observeContext(platform.State{Seq: 10, Snapshot: sOppDraw}, t0.Add(100*time.Millisecond), t0.Add(120*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(120*time.Millisecond)) != 2000*time.Millisecond {
		t.Fatalf("healthy opp draw watchdog=%v why=%s want 2s", when.Sub(t0.Add(120*time.Millisecond)), why)
	}

	// 4. Even after 1200ms (> 2*220ms) idle draw, an SSE-triggered new discard still arms phase_probe!
	sPeng := board(2, "response_peng", 1)
	armStart := t0.Add(1320 * time.Millisecond)
	whyArm := p.observeContext(platform.State{Seq: 11, Snapshot: sPeng}, armStart, armStart.Add(30*time.Millisecond), "sse", true, false)
	if whyArm != "probe.armed" || p.probeAt != armStart.Add(time.Second) {
		t.Fatalf("expected SSE probe.armed after relaxed idle, got why=%q probeAt=%v", whyArm, p.probeAt)
	}
	// Passing response_peng keeps watchdog at 1050ms while phase_probe remains at +1000ms.
	p.noteActed("response_peng", "pass", true, armStart.Add(50*time.Millisecond))
	when, why = p.next()
	if why != "phase_probe" || when != armStart.Add(time.Second) {
		t.Fatalf("expected phase_probe at +1s after pass, got why=%s when=%v", why, when.Sub(armStart))
	}

	// 5. When it IS our turn (turn == seat), stays crisp at 220ms even with sseHealthy=true.
	sMyDraw := board(2, "draw", 1)
	sMyDraw.Turn = sMyDraw.Seat
	p.observeContext(platform.State{Seq: 12, Snapshot: sMyDraw}, t0.Add(2500*time.Millisecond), t0.Add(2520*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(2520*time.Millisecond)) != 220*time.Millisecond {
		t.Fatalf("my draw watchdog=%v why=%s want 220ms", when.Sub(t0.Add(2520*time.Millisecond)), why)
	}

	// 6. After discard ack with sseHealthy=true, noteActed pushes watchdog to >=2000ms.
	p.noteActed("draw", "discard", true, t0.Add(2540*time.Millisecond))
	when, _ = p.next()
	if when.Sub(t0.Add(2540*time.Millisecond)) != 2000*time.Millisecond {
		t.Fatalf("post-discard watchdog=%v want 2s", when.Sub(t0.Add(2540*time.Millisecond)))
	}
}

func TestReadGateAgingPreventsBackgroundAndUrgentStarvation(t *testing.T) {
	var mu sync.Mutex
	cur := time.Unix(1000, 0)
	g := readGate{
		nowFn: func() time.Time {
			mu.Lock()
			defer mu.Unlock()
			return cur
		},
	}
	advance := func(d time.Duration) {
		mu.Lock()
		cur = cur.Add(d)
		mu.Unlock()
	}

	ctx := context.Background()
	if err := g.acquire(ctx, readUrgent); err != nil {
		t.Fatal(err)
	}

	var ordMu sync.Mutex
	var order []string
	record := func(name string) {
		ordMu.Lock()
		order = append(order, name)
		ordMu.Unlock()
	}

	enqueue := func(wg *sync.WaitGroup, prio readPriority, name string) {
		started := make(chan struct{})
		wg.Add(1)
		go func() {
			defer wg.Done()
			close(started)
			if err := g.acquire(ctx, prio); err != nil {
				t.Errorf("%s: %v", name, err)
				return
			}
			record(name)
			g.release()
		}()
		<-started
		// Wait until the waiter is actually parked in g.queues[prio].
		for {
			g.mu.Lock()
			n := len(g.queues[prio])
			g.mu.Unlock()
			if n > 0 {
				break
			}
			time.Sleep(time.Millisecond)
		}
	}

	var wg sync.WaitGroup
	// 1. Enqueue an old background waiter at t=0.
	enqueue(&wg, readBackground, "bg_old")

	// 2. Advance 500ms (>= bgPromoteToUrgentAge=450ms): bg_old promotes to readUrgent,
	//    preempting a freshly enqueued readUrgent (FIFO by enqueuedAt), while still
	//    yielding to a fresh readResponse.
	advance(500 * time.Millisecond)
	enqueue(&wg, readUrgent, "urg_fresh")
	enqueue(&wg, readResponse, "resp_fresh")

	g.release()
	wg.Wait()

	want := []string{"resp_fresh", "bg_old", "urg_fresh"}
	if len(order) != len(want) {
		t.Fatalf("stage1 order=%v want %v", order, want)
	}
	for i := range want {
		if order[i] != want[i] {
			t.Fatalf("stage1 order=%v want %v", order, want)
		}
	}

	// 3. Test hard anti-starvation ceiling (>= bgPromoteToTopAge=850ms):
	//    an 900ms-aged background waiter MUST preempt even a fresh readResponse!
	order = nil
	if err := g.acquire(ctx, readUrgent); err != nil {
		t.Fatal(err)
	}
	enqueue(&wg, readBackground, "bg_starving")
	advance(900 * time.Millisecond)
	enqueue(&wg, readResponse, "resp_new")

	g.release()
	wg.Wait()

	want2 := []string{"bg_starving", "resp_new"}
	if len(order) != len(want2) || order[0] != want2[0] || order[1] != want2[1] {
		t.Fatalf("stage2 order=%v want %v", order, want2)
	}
}

func TestHoldReadPaceSpacesAfterSlowRTTWithoutCooldownPollution(t *testing.T) {
	r := &Runner{}
	ctx := context.Background()
	r.holdReadPace(90 * time.Millisecond)
	g, err := r.waitForReadPriority(ctx, readUrgent)
	if err != nil {
		t.Fatalf("waitForReadPriority: %v", err)
	}
	if g.pace < 60*time.Millisecond {
		t.Fatalf("expected pace hold >= 60ms, got pace=%v cooldown=%v", g.pace, g.cooldown)
	}
	if g.cooldown != 0 {
		t.Fatalf("expected zero cooldown pollution from pace hold, got %v", g.cooldown)
	}
}
