package bot

import (
	"context"
	"errors"
	"log/slog"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type Runner struct {
	client             *platform.Client
	log                *slog.Logger
	fallback, roomPoll time.Duration
	gate               chan struct{}
	nextRead           time.Time // only the holder of gate touches this
	cooldown           atomic.Int64
	pollMode           string
}

const DefaultPollMode = "adaptive"

func NewRunner(c *platform.Client, log *slog.Logger) *Runner {
	return &Runner{client: c, log: log, fallback: 220 * time.Millisecond, roomPoll: 450 * time.Millisecond, gate: make(chan struct{}, 1), pollMode: DefaultPollMode}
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

func (r *Runner) waitForRead(ctx context.Context) (g gateWait, err error) {
	start := time.Now()
	select {
	case r.gate <- struct{}{}:
	case <-ctx.Done():
		g.queue = time.Since(start)
		return g, ctx.Err()
	}
	g.queue = time.Since(start)
	defer func() { <-r.gate }()
	for {
		now := time.Now()
		cool := time.Unix(0, r.cooldown.Load())
		d := max(r.nextRead.Sub(now), cool.Sub(now))
		if d <= 0 {
			break
		}
		err := wait(ctx, d)
		elapsed := time.Since(now)
		if cool.After(r.nextRead) {
			g.cooldown += elapsed
		} else {
			g.pace += elapsed
		}
		if err != nil {
			return g, err
		}
	}
	r.nextRead = time.Now().Add(67 * time.Millisecond)
	return g, ctx.Err()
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
	until := time.Now().Add(d).UnixNano()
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

func (r *Runner) state(ctx context.Context, id string, seq int64) (platform.State, time.Time, error) {
	op, stage := "state.full", "state_full"
	if seq != 0 {
		op, stage = "state.delta", "state_delta"
	}
	var dispatched time.Time
	st, err := retryRead(ctx, op, func(ctx context.Context) (platform.State, error) {
		ctx = timing.WithRequest(ctx)
		g, err := r.waitForRead(ctx)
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
		s, err := r.client.State(ctx, id, seq)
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
	})
	return st, dispatched, err
}
