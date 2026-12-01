package bot

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type noticeBatch struct {
	count             int
	firstSeq, lastSeq int64
	first, last       time.Time
	high              int64
	force             bool
}
type inbox struct {
	mu            sync.Mutex
	batch         noticeBatch
	signal        chan struct{}
	filter, known bool
	watermark     int64
	round         int
}

func newInbox() *inbox { return &inbox{signal: make(chan struct{}, 1)} }
func (b *inbox) push(seq int64, at time.Time) {
	b.offer(seq, at, false)
}
func (b *inbox) offer(seq int64, at time.Time, force bool) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.filter && b.known && !force && seq <= b.watermark {
		return false
	}
	if b.batch.count == 0 {
		b.batch.first, b.batch.firstSeq = at, seq
		b.signal <- struct{}{}
	}
	b.batch.count++
	b.batch.last, b.batch.lastSeq = at, seq
	b.batch.high = max(b.batch.high, seq)
	b.batch.force = b.batch.force || force
	return true
}

// Called only by the single game worker, after receiving a full snapshot.
// Notice delivery and removal of the corresponding wake token are atomic.
func (b *inbox) cover(seq int64) int {
	return b.coverRound(seq, 0)
}
func (b *inbox) coverRound(seq int64, round int) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.known && (round < b.round || round == b.round && seq < b.watermark) {
		return 0
	}
	b.round = round
	b.watermark, b.known = seq, true
	if b.batch.count == 0 || b.batch.force || b.batch.high > seq {
		return 0
	}
	n := b.batch.count
	b.batch = noticeBatch{}
	<-b.signal
	return n
}
func (b *inbox) take() noticeBatch {
	b.mu.Lock()
	defer b.mu.Unlock()
	v := b.batch
	b.batch = noticeBatch{}
	return v
}

type clockKey struct{}

// One game worker owns the stage sums; the independent SSE reader never mutates them.
type cycleClock struct {
	id, root, previous uint64
	attempt            int
	source             string
	wake               time.Time
	batch              noticeBatch
	stages             map[string]time.Duration
}

func newClock(ctx context.Context, source string, b noticeBatch, ready, selected time.Time) *cycleClock {
	if !timing.Enabled(ctx) {
		return nil
	}
	wake := selected
	if !ready.IsZero() {
		wake = ready
	}
	if !b.first.IsZero() {
		wake = b.first
	}
	id := timing.NextID(ctx)
	return &cycleClock{id: id, root: id, attempt: 1, source: source, wake: wake, batch: b, stages: map[string]time.Duration{"schedule": max(0, selected.Sub(wake))}}
}

type continuation struct {
	clock        *cycleClock
	key          decisionKey
	seq          int64
	first, until time.Time
	next         int
}

func (c *cycleClock) hold(key decisionKey, seq int64, first time.Time, retry bool) *continuation {
	if c == nil {
		return nil
	}
	n := c.attempt
	if retry {
		n++
	}
	return &continuation{c, key, seq, first, time.Now(), n}
}

// Keep prior work only for a demonstrably identical opportunity. Notifications
// received while the previous cycle was running must not count elapsed time twice.
func (c *cycleClock) adopt(p *continuation, key decisionKey, seq int64, first time.Time) time.Time {
	if c == nil || !p.matches(key, seq) {
		return first
	}
	c.extend(p)
	if !p.first.IsZero() {
		return p.first
	}
	return first
}
func (p *continuation) matches(key decisionKey, seq int64) bool {
	if p == nil {
		return false
	}
	a, b := p.key, key
	if a.phase == "draw" && (a.tile == "" || b.tile == "") {
		a.tile, b.tile = "", ""
	}
	return !a.different(b) && (p.seq == seq || a.complete() && b.complete())
}
func (c *cycleClock) through(p *continuation) *continuation {
	if c == nil || p == nil {
		return nil
	}
	c.extend(p)
	return c.hold(p.key, p.seq, p.first, false)
}
func (c *cycleClock) extend(p *continuation) {
	selected := c.wake.Add(c.stages["schedule"])
	gap := max(0, selected.Sub(p.until))
	c.stages["schedule"] = min(c.stages["schedule"], gap)
	c.stages["continuation_wait"] += gap - c.stages["schedule"]
	for k, v := range p.clock.stages {
		c.stages[k] += v
	}
	c.root, c.previous, c.attempt = p.clock.root, p.clock.id, p.next
	c.source, c.wake, c.batch = p.clock.source, p.clock.wake, p.clock.batch
}
func (c *cycleClock) bind(ctx context.Context) context.Context {
	if c == nil {
		return ctx
	}
	return context.WithValue(timing.WithCycle(ctx, c.id), clockKey{}, c)
}
func addStage(ctx context.Context, stage string, d time.Duration) {
	if c, _ := ctx.Value(clockKey{}).(*cycleClock); c != nil {
		c.stages[stage] += max(d, 0)
	}
}
func timedBackoff(ctx context.Context, op string, d time.Duration) error {
	start := time.Now()
	err := wait(ctx, d)
	end := time.Now()
	if timing.Enabled(ctx) {
		addStage(ctx, "backoff", end.Sub(start))
		timing.Emit(ctx, timing.Event{Kind: "wait", Op: op, At: end, Outcome: resultName(err, false), US: map[string]int64{"backoff": end.Sub(start).Microseconds()}})
	}
	return err
}

func resultName(err error, mutation bool) string {
	switch {
	case err == nil:
		return "ok"
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, context.DeadlineExceeded):
		if mutation {
			return "uncertain_timeout"
		}
		return "timeout"
	}
	if e := apiError(err); e != nil {
		if mutation && e.Status >= 500 {
			return "uncertain"
		}
		if e.Status == 429 {
			return "limited"
		}
		return "rejected"
	}
	if mutation {
		return "uncertain"
	}
	return "error"
}

func (c *cycleClock) record(ctx context.Context, op string, key decisionKey, seq int64, observed, submit, end time.Time, err error) {
	if c == nil {
		return
	}
	us := make(map[string]int64, len(c.stages)+6)
	var known time.Duration
	for k, d := range c.stages {
		us[k] = d.Microseconds()
		known += d
	}
	tx := end.Sub(submit)
	us["action"] = tx.Microseconds()
	us["local_other"] = max(0, submit.Sub(c.wake)-known).Microseconds()
	us["observed_to_submit"] = submit.Sub(observed).Microseconds()
	total := "wake_to_result"
	if err == nil {
		total = "wake_to_ack"
	}
	us[total] = end.Sub(c.wake).Microseconds()
	e := timing.Event{Kind: "action", Op: op, Outcome: resultName(err, true), At: end, Round: key.round, Seat: key.seat, Phase: key.phase, Seq: seq, Source: c.source, Count: c.batch.count, FirstSeq: c.batch.firstSeq, LastSeq: c.batch.lastSeq, FirstAt: c.batch.first, LastAt: c.batch.last, ObservedAt: observed, SubmittedAt: submit, US: us}
	e.RootCycle, e.PreviousCycle = c.root, c.previous
	if a := apiError(err); a != nil {
		e.Status, e.Code = a.Status, a.Code
	}
	timing.Emit(ctx, e)
}
