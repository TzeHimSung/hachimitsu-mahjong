package bot

import (
	"context"
	"errors"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type noticeBatch struct {
	count             int
	firstSeq, lastSeq int64
	first, last       time.Time
	high              int64
	force             bool
	others            map[int64]time.Time // first receipt per distinct cursor after firstSeq
}

func (b noticeBatch) matched(seq int64) time.Time {
	if b.count != 0 && b.firstSeq == seq {
		return b.first
	}
	return b.others[seq]
}

type inbox struct {
	mu            sync.Mutex
	batch         noticeBatch
	signal        chan struct{}
	filter, known bool
	watermark     int64
	outstanding   int64
	forcedHigh    int64 // validity fence only, never used to raise priority
	round         int
	seat          int
	seatKnown     bool
	intent        *readIntent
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
	} else if seq != b.batch.firstSeq {
		if b.batch.others == nil {
			b.batch.others = make(map[int64]time.Time)
		}
		if _, seen := b.batch.others[seq]; !seen && len(b.batch.others) < 32 {
			b.batch.others[seq] = at
		}
	}
	b.batch.count++
	b.batch.last, b.batch.lastSeq = at, seq
	b.batch.high = max(b.batch.high, seq)
	b.batch.force = b.batch.force || force
	if b.batch.force {
		b.forcedHigh = max(b.forcedHigh, b.batch.high)
	} else if b.known && seq > b.watermark {
		b.outstanding = max(b.outstanding, seq)
		b.intent.watermark()
	}
	return true
}

// Covers the race between selecting a timer and actually entering the gate.
// A mandatory reconnect stays dirty and cannot be consumed by an older GET.
func (b *inbox) watch(i *readIntent) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.intent = i
	if b.known && !b.batch.force && max(b.outstanding, b.batch.high) > b.watermark {
		i.watermark()
	}
}

// Only an exact cursor can associate an SSE timestamp with this snapshot.
// An unrelated earlier notice in the same batch is not the discard's clock.
func (b *inbox) readEvidence(st platform.State, selected noticeBatch) (time.Time, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	seq := st.Seq
	newRound := b.confirmedNewRound(st)
	fresh := st.Snapshot != nil && !st.Pending && !st.Gap && seq >= 0 && !b.batch.force && b.batch.high <= seq &&
		(selected.high <= seq || selected.force && newRound) && (max(b.outstanding, b.forcedHigh) <= seq || newRound)
	if !b.known || st.Snapshot == nil || b.round != st.Snapshot.RoundNo || seq <= b.watermark || selected.force || b.batch.force {
		return time.Time{}, fresh
	}
	first := seq
	// Some full reads also have a contiguous public suffix. Subsequent passes
	// cannot change the discard, so its first covered notice is safe to use.
	for j, expected := len(st.Events)-1, seq; j >= 0 && expected > b.watermark; j, expected = j-1, expected-1 {
		e := st.Events[j]
		if e.Seq != expected {
			break
		}
		if e.Type == "tile_discarded" {
			first = expected
			break
		}
		if e.Type != "pass" {
			break
		}
	}
	var at time.Time
	for cur := seq; ; cur-- {
		for _, t := range [2]time.Time{selected.matched(cur), b.batch.matched(cur)} {
			if !t.IsZero() && (at.IsZero() || t.Before(at)) {
				at = t
			}
		}
		if cur == first {
			break
		}
	}
	return at, fresh
}

// Round-local cursors may restart. Only a full same-seat board in a strictly
// later round, never a gap, foreign/partial frame or watermark, can rebase an
// uncovered reconnect fence without reaching its old cursor.
func (b *inbox) confirmedNewRound(st platform.State) bool {
	s := st.Snapshot
	if !b.known || !b.seatKnown || st.Pending || st.Gap || st.Seq < 0 || s == nil ||
		s.RoundNo <= b.round || s.Seat != b.seat || s.WallRemaining == nil || *s.WallRemaining < 0 || *s.WallRemaining > 136 ||
		len(s.Melds) != 4 || len(s.Discards) != 4 {
		return false
	}
	switch s.Phase {
	case "response_peng", "response_chi":
		return s.RespondingSeats != nil
	case "draw":
		return s.Turn >= 0 && s.Turn < 4
	case "deal", "settled", "finished":
		return true
	}
	return false
}

func (b *inbox) coverSnapshot(st platform.State) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	s := st.Snapshot
	if st.Pending || st.Gap || st.Seq < 0 || s == nil || s.RoundNo < 1 || s.Seat < 0 || s.Seat > 3 || b.seatKnown && b.seat != s.Seat {
		return 0
	}
	newRound := b.confirmedNewRound(st)
	if b.known && s.RoundNo > b.round && st.Seq < b.forcedHigh && !newRound {
		return 0
	}
	b.seat, b.seatKnown = s.Seat, true
	return b.coverLocked(st.Seq, s.RoundNo, newRound)
}

// Called only by the single game worker, after receiving a full snapshot.
// Notice delivery and removal of the corresponding wake token are atomic.
func (b *inbox) cover(seq int64) int {
	return b.coverRound(seq, 0)
}
func (b *inbox) coverRound(seq int64, round int) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.coverLocked(seq, round, false)
}
func (b *inbox) coverLocked(seq int64, round int, newRound bool) int {
	if b.known && (round < b.round || round == b.round && seq < b.watermark) {
		return 0
	}
	if round != b.round || seq >= b.outstanding {
		b.outstanding = 0
	}
	if newRound || seq >= b.forcedHigh {
		b.forcedHigh = 0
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
	source, effective  string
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
	return &cycleClock{id: id, root: id, attempt: 1, source: source, effective: source, wake: wake, batch: b, stages: map[string]time.Duration{"schedule": max(0, selected.Sub(wake))}}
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
	e.EffectiveSource = c.effective
	if a := apiError(err); a != nil {
		e.Status, e.Code = a.Status, a.Code
	}
	timing.Emit(ctx, e)
}
