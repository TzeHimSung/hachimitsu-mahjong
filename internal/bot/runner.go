package bot

import (
	"context"
	"errors"
	"log/slog"
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type readPriority uint8

const (
	readResponse   readPriority = 0 // 1s peng/chi windows: phase_probe, phase_retry, response-transition SSE
	readUrgent     readPriority = 1 // 3s draw / other SSE, resync, reconnect, startup, delta
	readBackground readPriority = 2 // ordinary timer watchdog polls
)

type gateWaiter struct {
	ch chan struct{}
}

// readGate is a three-tier priority lock ensuring 1s response windows (peng/chi) preempt
// 3s draw/other actionable reads, which in turn preempt background timer watchdog polls,
// while remaining strictly FIFO within each tier.
type readGate struct {
	mu     sync.Mutex
	held   bool
	queues [3][]*gateWaiter
}

func (g *readGate) acquire(ctx context.Context, prio readPriority) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if int(prio) >= len(g.queues) {
		prio = readBackground
	}
	g.mu.Lock()
	if !g.held {
		g.held = true
		g.mu.Unlock()
		return nil
	}
	w := &gateWaiter{ch: make(chan struct{})}
	g.queues[prio] = append(g.queues[prio], w)
	g.mu.Unlock()

	select {
	case <-w.ch:
		if err := ctx.Err(); err != nil {
			g.release()
			return err
		}
		return nil
	case <-ctx.Done():
		g.mu.Lock()
		var removed bool
		g.queues[prio], removed = removeWaiter(g.queues[prio], w)
		g.mu.Unlock()
		if !removed {
			// release() already popped w and transferred ownership to us.
			<-w.ch
			g.release()
		}
		return ctx.Err()
	}
}

func (g *readGate) release() {
	g.mu.Lock()
	var next *gateWaiter
	for p := range g.queues {
		if len(g.queues[p]) > 0 {
			next = g.queues[p][0]
			g.queues[p] = g.queues[p][1:]
			break
		}
	}
	if next != nil {
		g.mu.Unlock()
		close(next.ch)
		return
	}
	g.held = false
	g.mu.Unlock()
}

func removeWaiter(q []*gateWaiter, target *gateWaiter) ([]*gateWaiter, bool) {
	for i, w := range q {
		if w == target {
			copy(q[i:], q[i+1:])
			q[len(q)-1] = nil
			return q[:len(q)-1], true
		}
	}
	return q, false
}

type Runner struct {
	client             *platform.Client
	log                *slog.Logger
	fallback, roomPoll time.Duration
	gate               readGate
	nextRead           time.Time // only the holder of gate touches this
	cooldown           atomic.Int64
	pollMode           string
	cacheState         bool
	strategy           string
	roomPause          time.Duration
	matchDelay         time.Duration
	replayDir          string
}

const DefaultPollMode = "adaptive"
const DefaultStateCache = "etag"

// readPace spaces shared /state reads to ~14.49 req/s, staying under the server's 16/s
// sliding window while keeping 10-table simultaneous bursts within the 1.0s response deadline.
const readPace = 69 * time.Millisecond

var readEpoch = time.Now()

func (r *Runner) SetStateCache(mode string) error {
	if mode != "off" && mode != "etag" {
		return errors.New("state-cache must be off or etag")
	}
	r.cacheState = mode == "etag"
	return nil
}

// SetStrategy selects the decision policy ("math" or "tsumogiri") before Run starts.
func (r *Runner) SetStrategy(strategy string) error {
	if strategy != StrategyMath && strategy != StrategyTsumogiri {
		return errors.New("strategy must be math or tsumogiri")
	}
	r.strategy = strategy
	return nil
}

// SetReplayDir enables automatic post-room replay event archiving into dir.
func (r *Runner) SetReplayDir(dir string) {
	r.replayDir = dir
}

func NewRunner(c *platform.Client, log *slog.Logger) *Runner {
	return &Runner{
		client:     c,
		log:        log,
		fallback:   220 * time.Millisecond,
		roomPoll:   450 * time.Millisecond,
		pollMode:   DefaultPollMode,
		cacheState: DefaultStateCache == "etag",
		strategy:   StrategyTsumogiri,
		roomPause:  7 * time.Second,
		matchDelay: 6 * time.Second,
	}
}

// SetPollMode configures a runner before Run starts; it never changes a live table.
func (r *Runner) SetPollMode(mode string) error {
	if mode != "legacy" && mode != "adaptive" {
		return errors.New("poll-mode must be legacy or adaptive")
	}
	r.pollMode = mode
	return nil
}

func wait(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

type gateWait struct{ queue, pace, cooldown time.Duration }

func (r *Runner) waitForRead(ctx context.Context) (gateWait, error) {
	return r.waitForReadPriority(ctx, readUrgent)
}

func (r *Runner) waitForReadPriority(ctx context.Context, prio readPriority) (g gateWait, err error) {
	start := time.Now()
	if err := r.gate.acquire(ctx, prio); err != nil {
		g.queue = time.Since(start)
		return g, err
	}
	g.queue = time.Since(start)
	defer r.gate.release()
	for {
		now := time.Now()
		cool := time.Duration(r.cooldown.Load()) - now.Sub(readEpoch)
		pace := r.nextRead.Sub(now)
		d := max(pace, cool)
		if d <= 0 {
			break
		}
		err := wait(ctx, d)
		elapsed := time.Since(now)
		if cool > pace {
			g.cooldown += elapsed
		} else {
			g.pace += elapsed
		}
		if err != nil {
			return g, err
		}
	}
	if err := ctx.Err(); err != nil {
		return g, err
	}
	r.nextRead = time.Now().Add(readPace)
	return g, nil
}

func apiError(err error) *platform.APIError {
	var api *platform.APIError
	errors.As(err, &api)
	return api
}

func temporary(err error) bool {
	e := apiError(err)
	if e == nil {
		return errors.Is(err, platform.ErrTransport)
	}
	return e.Status == 429 || (e.Status == 500 && (e.Code == "" || e.Code == "INTERNAL")) || e.Status == 502 || e.Status == 503 || e.Status == 504 || e.Code == "MATCH_BUSY"
}

func delayFor(err error, base time.Duration) time.Duration {
	if e := apiError(err); e != nil {
		return max(e.RetryAfter, base)
	}
	return base
}

func (r *Runner) coolReads(d time.Duration) {
	if d <= 0 {
		return
	}
	now := time.Since(readEpoch)
	until := int64(now + min(d, time.Duration(math.MaxInt64)-now))
	for {
		old := r.cooldown.Load()
		if old >= until || r.cooldown.CompareAndSwap(old, until) {
			return
		}
	}
}

func retryRead[T any](ctx context.Context, op string, read func(context.Context) (T, error)) (T, error) {
	delay := 250 * time.Millisecond
	for n := 1; ; n++ {
		attempt := timing.WithAttempt(ctx, n)
		result, err := read(attempt)
		if err == nil || !temporary(err) || ctx.Err() != nil {
			return result, err
		}
		if err = timedBackoff(attempt, op, delayFor(err, delay)); err != nil {
			return result, err
		}
		delay = min(2*delay, 8*time.Second)
	}
}

// This cache is owned by a single play loop and can never cross an identity or
// game. Clearing the tag retains the validation watermark, not the old board.
type snapshotCache struct {
	tag         string
	st          platform.State
	round, seat int
	high        int64
}

func (c *snapshotCache) clear() {
	if c != nil {
		c.tag = ""
		c.st = platform.State{}
	}
}

func (c *snapshotCache) remember(st platform.State, tag string) {
	c.clear()
	s := st.Snapshot
	if s == nil || st.Pending || st.Gap || terminal(st) || st.Seq < 0 || s.RoundNo < 1 || s.Seat < 0 || s.Seat > 3 {
		return
	}
	if c.round > 0 && (s.Seat != c.seat || s.RoundNo < c.round || s.RoundNo == c.round && st.Seq < c.high) {
		return
	}
	c.round, c.seat, c.high = s.RoundNo, s.Seat, st.Seq
	switch s.Phase {
	case "draw":
		if s.Turn < 0 || s.Turn > 3 || s.Turn == s.Seat && s.DrawnTile == "" {
			return
		}
	case "deal", "settled", "response_peng", "response_chi":
	default:
		return
	}
	if tag != "" {
		c.tag, c.st = tag, st
	}
}

func (r *Runner) state(ctx context.Context, id string, seq int64, cache *snapshotCache) (platform.State, time.Time, error) {
	return r.stateWithPriority(ctx, id, seq, cache, readUrgent)
}

func (r *Runner) stateWithPriority(ctx context.Context, id string, seq int64, cache *snapshotCache, prio readPriority) (platform.State, time.Time, error) {
	op, stage := "state.full", "state_full"
	if seq != 0 {
		op, stage = "state.delta", "state_delta"
	}
	var dispatched time.Time
	retryUnconditional := false
	read := func(ctx context.Context) (platform.State, error) {
		ctx = timing.WithRequest(ctx)
		g, err := r.waitForReadPriority(ctx, prio)
		admitted := time.Now()
		if timing.Enabled(ctx) {
			addStage(ctx, "queue", g.queue)
			addStage(ctx, "pace", g.pace)
			addStage(ctx, "cooldown", g.cooldown)
			defer timing.Emit(ctx, timing.Event{Kind: "gate", Op: op, Outcome: resultName(err, false), At: admitted, US: map[string]int64{"queue": g.queue.Microseconds(), "pace": g.pace.Microseconds(), "cooldown": g.cooldown.Microseconds()}})
		}
		if err != nil {
			return platform.State{}, err
		}
		start := time.Now()
		dispatched = start
		var s platform.State
		if cache == nil {
			s, err = r.client.State(ctx, id, seq)
		} else {
			requestTag := cache.tag
			var tag string
			var hit bool
			s, tag, hit, err = r.client.StateConditional(ctx, id, requestTag)
			if err == nil && hit {
				if requestTag == "" || cache.st.Snapshot == nil {
					err = platform.ErrUnmatchedValidator
				} else {
					s = cache.st
				}
			} else if err == nil {
				cache.remember(s, tag)
			}
			if err != nil {
				retryUnconditional = requestTag != "" && errors.Is(err, platform.ErrUnmatchedValidator)
				cache.clear()
			}
		}
		addStage(ctx, stage, time.Since(start))
		if timing.Enabled(ctx) {
			outcome := resultName(err, false)
			if err == nil {
				switch {
				case terminal(s):
					outcome = "terminal"
				case s.Gap:
					outcome = "gap"
				case s.Pending:
					outcome = "pending"
				case s.Snapshot != nil:
					outcome = "snapshot"
				default:
					outcome = "events"
				}
			}
			timing.Emit(ctx, timing.Event{Kind: "state", Op: op, Outcome: outcome, SinceSeq: seq, Seq: s.Seq})
		}
		if e := apiError(err); e != nil && e.Status == 429 {
			r.coolReads(delayFor(err, time.Second))
		}
		return s, err
	}
	st, err := retryRead(ctx, op, read)
	if retryUnconditional && errors.Is(err, platform.ErrUnmatchedValidator) && ctx.Err() == nil {
		// The replacement read must also pass through the shared 15/s gate.
		st, err = retryRead(ctx, op, read)
	}
	return st, dispatched, err
}
