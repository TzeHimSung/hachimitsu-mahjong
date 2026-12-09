package bot

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

type gateTestTimer struct {
	clock *gateTestClock
	at    time.Time
	c     chan time.Time
}

func (t *gateTestTimer) Chan() <-chan time.Time { return t.c }
func (t *gateTestTimer) Stop() bool {
	t.clock.mu.Lock()
	defer t.clock.mu.Unlock()
	_, ok := t.clock.timers[t]
	delete(t.clock.timers, t)
	return ok
}

type gateTestClock struct {
	mu     sync.Mutex
	at     time.Time
	timers map[*gateTestTimer]bool
}

func (c *gateTestClock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.at }
func (c *gateTestClock) timer(at time.Time) gateTimer {
	c.mu.Lock()
	defer c.mu.Unlock()
	t := &gateTestTimer{c, at, make(chan time.Time, 1)}
	if !at.After(c.at) {
		t.c <- c.at
	} else {
		c.timers[t] = true
	}
	return t
}
func (c *gateTestClock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.at = c.at.Add(d)
	for t := range c.timers {
		if !t.at.After(c.at) {
			delete(c.timers, t)
			t.c <- t.at
		}
	}
}

func gateFixture() (*Runner, *gateTestClock) {
	c := &gateTestClock{at: readEpoch.Add(time.Minute), timers: make(map[*gateTestTimer]bool)}
	r := NewRunner(nil, nil)
	r.gate.nowFn, r.gate.timerFn = c.now, c.timer
	return r, c
}

func awaitGateWaiters(t *testing.T, g *readGate, n int) {
	t.Helper()
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); {
		g.mu.Lock()
		got := 0
		for _, q := range g.queues {
			got += len(q)
		}
		g.mu.Unlock()
		if got == n {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("did not reach %d parked reads", n)
}

func TestV8GateTenTablesDispatchUpgradeCooldownAndCancel(t *testing.T) {
	r, c := gateFixture()
	if _, err := r.waitForRead(t.Context()); err != nil {
		t.Fatal(err)
	}
	var inboxes [10]*inbox
	type result struct {
		table  int
		source string
		err    error
	}
	results := make(chan result, 12)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var cancel9 context.CancelFunc
	for table := range 10 {
		inboxes[table] = newInbox()
		b := inboxes[table]
		b.filter = true
		b.coverRound(20, 1)
		intent := &readIntent{gate: &r.gate, origin: "timer", sseTier: readResponse}
		b.watch(intent)
		tableCtx := ctx
		if table == 9 {
			tableCtx, cancel9 = context.WithCancel(ctx)
		}
		go func() {
			_, err := r.waitForReadIntent(tableCtx, readBackground, intent)
			results <- result{table, intent.source, err}
		}()
		awaitGateWaiters(t, &r.gate, table+1)
		c.advance(time.Millisecond)
	}
	take := func() result {
		t.Helper()
		select {
		case v := <-results:
			return v
		case <-time.After(2 * time.Second):
			t.Fatal("no gate result")
			return result{}
		}
	}
	if inboxes[0].offer(20, c.now(), false) {
		t.Fatal("stale notice upgraded a table")
	}
	inboxes[7].offer(21, c.now(), false)
	cancel9()
	if v := take(); v.table != 9 || !errors.Is(v.err, context.Canceled) {
		t.Fatalf("cancel=%+v", v)
	}
	// The new response arrives inside the 70ms slot; an old timer must not own it.
	c.advance(60 * time.Millisecond)
	if v := take(); v.table != 7 || v.source != "sse" || v.err != nil {
		t.Fatalf("first grant=%+v", v)
	}
	// Another table's 429 blocks absolutely everyone, including a real response.
	r.coolReads(time.Second)
	inboxes[6].offer(22, c.now(), false)
	c.advance(999 * time.Millisecond)
	select {
	case v := <-results:
		t.Fatalf("escaped Retry-After: %+v", v)
	default:
	}
	c.advance(time.Millisecond)
	for _, want := range []int{0, 1, 2, 3, 4, 5, 6, 8} {
		v := take()
		if v.table != want || v.err != nil {
			t.Fatalf("aging/FIFO grant=%+v want %d", v, want)
		}
		if want == 6 && v.source != "sse" {
			t.Fatalf("lost real gate source: %+v", v)
		}
		c.advance(readPace)
	}
	awaitGateWaiters(t, &r.gate, 0)
	select {
	case v := <-results:
		t.Fatalf("extra dispatch: %+v", v)
	default:
	}
}

func TestV8WatermarkMustMatchDiscardAndGeneration(t *testing.T) {
	b := newInbox()
	b.filter = true
	b.coverRound(130, 1)
	t0 := time.Unix(10, 0)
	b.offer(131, t0, false)
	b.offer(137, t0.Add(10*time.Millisecond), false)
	<-b.signal
	selected := b.take()
	b.offer(138, t0.Add(20*time.Millisecond), false)
	b.offer(140, t0.Add(30*time.Millisecond), false)
	s := recheckBoard()
	st := platform.State{Seq: 140, Snapshot: s}
	if at, fresh := b.readEvidence(st, selected); !fresh || !at.Equal(t0.Add(30*time.Millisecond)) {
		t.Fatalf("unrelated old SSE used: %s %t", at, fresh)
	}
	st.Events = []platform.Event{{Seq: 137, Type: "tile_discarded"}, {Seq: 138, Type: "pass"}, {Seq: 139, Type: "pass"}, {Seq: 140, Type: "pass"}}
	if at, _ := b.readEvidence(st, selected); !at.Equal(t0.Add(10 * time.Millisecond)) {
		t.Fatalf("lost exact discard cursor: %s", at)
	}
	st.Events = st.Events[1:]
	if at, _ := b.readEvidence(st, selected); !at.Equal(t0.Add(30 * time.Millisecond)) {
		t.Fatalf("unproven discard suffix: %s", at)
	}
	s.RoundNo = 2
	if at, _ := b.readEvidence(st, selected); !at.IsZero() {
		t.Fatalf("timestamp from previous generation: %s", at)
	}
	s.RoundNo = 1
	b.offer(141, t0.Add(40*time.Millisecond), false)
	if _, fresh := b.readEvidence(st, selected); fresh {
		t.Fatal("in-flight read swallowed newer notice")
	}
	b.offer(140, t0.Add(45*time.Millisecond), true)
	if at, fresh := b.readEvidence(st, selected); fresh || !at.IsZero() {
		t.Fatal("mandatory reconnect consumed")
	}
}

func TestV8UncoveredSelectedWatermarkStaysDirtyUntilValidated(t *testing.T) {
	b := newInbox()
	b.filter = true
	b.coverRound(20, 1)
	b.offer(25, time.Now(), false)
	<-b.signal
	selected := b.take()
	st := platform.State{Seq: 22, Snapshot: recheckBoard()}
	if _, fresh := b.readEvidence(st, selected); fresh {
		t.Fatal("short result unexpectedly covered SSE")
	}
	b.coverRound(22, 1)
	if _, fresh := b.readEvidence(st, noticeBatch{}); fresh {
		t.Fatal("unserved cursor was lost after take")
	}
	intent := &readIntent{gate: &readGate{}, origin: "timer", sseTier: readUrgent}
	b.watch(intent)
	if !intent.upgraded {
		t.Fatal("existing watchdog did not inherit still-dirty cursor")
	}
	select {
	case <-b.signal:
		t.Fatal("dirty mark alone spawned another GET")
	default:
	}
	b.coverRound(25, 1)
	st.Seq = 25
	if _, fresh := b.readEvidence(st, noticeBatch{}); !fresh {
		t.Fatal("validated cursor stayed dirty")
	}
	b.offer(30, time.Now(), false)
	<-b.signal
	b.take()
	b.coverRound(3, 2)
	st.Seq, st.Snapshot.RoundNo = 3, 2
	if _, fresh := b.readEvidence(st, noticeBatch{}); !fresh {
		t.Fatal("old cursor poisoned new round")
	}
}

func TestV8TenActiveTablesSlidingBudgetAndFairness(t *testing.T) {
	r, c := gateFixture()
	r.holdReadPace(readPace)
	type grant struct {
		table int
		at    time.Time
		wait  time.Duration
		err   error
	}
	out := make(chan grant, 10)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	for i := range 10 {
		go func() {
			prio := readResponse
			if i == 7 {
				prio = readUrgent
			}
			if i >= 8 {
				prio = readBackground
			}
			for range 4 {
				enqueued := c.now()
				_, err := r.waitForReadPriority(ctx, prio)
				now := c.now()
				out <- grant{i, now, now.Sub(enqueued), err}
				if err != nil {
					return
				}
			}
		}()
	}
	var times []time.Time
	var perTable [10]int
	active := 10
	for range 40 {
		awaitGateWaiters(t, &r.gate, active)
		c.advance(readPace)
		var v grant
		select {
		case v = <-out:
		case <-time.After(2 * time.Second):
			t.Fatal("starved")
		}
		if v.err != nil {
			t.Fatal(v.err)
		}
		if len(times) > 0 && v.at.Sub(times[len(times)-1]) < readPace {
			t.Fatal("grants less than 70ms apart")
		}
		times = append(times, v.at)
		n := 0
		for _, at := range times {
			if at.After(v.at.Add(-time.Second)) {
				n++
			}
		}
		if n > 15 {
			t.Fatalf("sliding second has %d reads", n)
		}
		if v.wait > bgPromoteToTopAge+10*readPace {
			t.Fatalf("table %d waited %v", v.table, v.wait)
		}
		perTable[v.table]++
		if perTable[v.table] == 4 {
			active--
		}
	}
	for i, n := range perTable {
		if n != 4 {
			t.Fatalf("table %d received %d grants", i, n)
		}
	}
}

func TestV8DisplacedWaiterChargesOnlyItsOwnThrottleIntervals(t *testing.T) {
	r, c := gateFixture()
	start := c.now()
	r.holdReadPace(100 * time.Millisecond)
	type result struct {
		id    string
		waits gateWait
	}
	done := make(chan result, 2)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	fire := func(id string, p readPriority) {
		go func() { g, _ := r.waitForReadPriority(ctx, p); done <- result{id, g} }()
	}
	fire("timer", readBackground)
	awaitGateWaiters(t, &r.gate, 1)
	c.advance(20 * time.Millisecond)
	fire("response", readResponse)
	awaitGateWaiters(t, &r.gate, 2)
	c.advance(20 * time.Millisecond)
	r.coolReads(40 * time.Millisecond) // 40..80 overlaps the preexisting pace hold to 100
	c.reach(t, start.Add(100*time.Millisecond))
	check := func(id string, want gateWait) {
		t.Helper()
		select {
		case v := <-done:
			if v.id != id || v.waits != want {
				t.Fatalf("got %+v; want %s %+v", v, id, want)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("no grant")
		}
	}
	check("response", gateWait{pace: 40 * time.Millisecond, cooldown: 40 * time.Millisecond})
	c.reach(t, start.Add(170*time.Millisecond))
	check("timer", gateWait{queue: 80 * time.Millisecond, pace: 90 * time.Millisecond})
}

func TestV8ForcedWatermarkSurvivesShortReadsWithoutPromotingWatchdog(t *testing.T) {
	t0 := time.Unix(100, 0)
	for _, newRound := range []bool{false, true} {
		b := newInbox()
		b.filter = true
		st := platform.State{Seq: 20, Snapshot: recheckBoard()}
		b.coverSnapshot(st)
		b.offer(30, t0, true)
		<-b.signal
		selected := b.take()
		st.Seq, st.Snapshot.Phase = 25, "response_chi"
		for i := range 2 {
			if _, fresh := b.readEvidence(st, selected); fresh {
				t.Fatalf("short read %d at 25 discharged forced 30", i+1)
			}
			selected = noticeBatch{}
		}
		intent := &readIntent{gate: &readGate{}, origin: "timer", sseTier: readResponse}
		b.watch(intent)
		if intent.upgraded {
			t.Fatal("mandatory reconnect raised a timer's priority")
		}
		if newRound {
			st.Seq, st.Snapshot.RoundNo = 3, 2
			st.Gap = true
			if _, fresh := b.readEvidence(st, selected); fresh {
				t.Fatal("gap invented new generation")
			}
			b.coverSnapshot(st)
			st.Gap = false
			st.Snapshot.Seat = 3
			if _, fresh := b.readEvidence(st, selected); fresh {
				t.Fatal("foreign seat invented new generation")
			}
			b.coverSnapshot(st)
			st.Snapshot.Seat = 1
			if _, fresh := b.readEvidence(st, selected); !fresh {
				t.Fatal("authenticated later round stuck behind old seq30")
			}
		} else {
			st.Seq = 30
			if _, fresh := b.readEvidence(st, selected); !fresh {
				t.Fatal("covered reconnect stayed dirty")
			}
		}
		b.coverSnapshot(st)
		if _, fresh := b.readEvidence(st, noticeBatch{}); !fresh {
			t.Fatal("accepted generation still dirty")
		}
	}
}
