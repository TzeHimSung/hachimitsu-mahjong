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
	urg2Queued := make(chan struct{})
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
		close(urg2Queued)
		if err := g.acquire(ctx, readUrgent); err != nil {
			t.Errorf("urg2: %v", err)
			return
		}
		record("urg2")
		g.release()
	}()
	<-urg2Queued
	time.Sleep(15 * time.Millisecond)

	// Cancel the second background waiter before releasing.
	cancel()
	time.Sleep(15 * time.Millisecond)

	g.release()
	wg.Wait()

	want := []string{"urg1", "urg2", "bg1"}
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

	// 2. When sseHealthy=true, settled relaxes to 1000ms.
	p.observeContext(platform.State{Seq: 5, Snapshot: sSettled}, t0.Add(30*time.Millisecond), t0.Add(50*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(50*time.Millisecond)) != time.Second {
		t.Fatalf("healthy settled watchdog=%v why=%s want 1s", when.Sub(t0.Add(50*time.Millisecond)), why)
	}

	// 3. When sseHealthy=true and draw turn != seat (seat=1, turn=0), relaxes to 750ms.
	sOppDraw := board(2, "draw", 0)
	p.observeContext(platform.State{Seq: 10, Snapshot: sOppDraw}, t0.Add(100*time.Millisecond), t0.Add(120*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(120*time.Millisecond)) != 750*time.Millisecond {
		t.Fatalf("healthy opp draw watchdog=%v why=%s want 750ms", when.Sub(t0.Add(120*time.Millisecond)), why)
	}

	// 4. When it IS our turn (turn == seat), stays crisp at 220ms even with sseHealthy=true.
	sMyDraw := board(2, "draw", 0)
	sMyDraw.Turn = sMyDraw.Seat
	p.observeContext(platform.State{Seq: 11, Snapshot: sMyDraw}, t0.Add(200*time.Millisecond), t0.Add(220*time.Millisecond), "sse", true, false)
	when, why = p.next()
	if why != "timer" || when.Sub(t0.Add(220*time.Millisecond)) != 220*time.Millisecond {
		t.Fatalf("my draw watchdog=%v why=%s want 220ms", when.Sub(t0.Add(220*time.Millisecond)), why)
	}

	// 5. After discard ack with sseHealthy=true, noteActed pushes watchdog to >=750ms.
	p.noteActed("draw", "discard", true, t0.Add(240*time.Millisecond))
	when, _ = p.next()
	if when.Sub(t0.Add(240*time.Millisecond)) != 750*time.Millisecond {
		t.Fatalf("post-discard watchdog=%v want 750ms", when.Sub(t0.Add(240*time.Millisecond)))
	}
}
