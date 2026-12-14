package bot

import (
	"context"
	"errors"
	"log/slog"
	"math"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlinfer"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type Runner struct {
	client             *platform.Client
	log                *slog.Logger
	fallback, roomPoll time.Duration
	gate               readGate
	nextRead           time.Time // protected by gate.mu
	paceHold           atomic.Int64
	cooldown           atomic.Int64
	pollMode           string
	cacheState         bool
	strategy           string
	rlModelPath        string
	rlEngine           *rlinfer.Engine
	roomPause          time.Duration
	tableFinishGrace   time.Duration
	matchDelay         time.Duration
	replayDir          string
	targetELO          int
	eloPollInterval    time.Duration
	eloTimeout         time.Duration
	drainCtx           context.Context
	stopAdmission      context.CancelFunc
}

const DefaultPollMode = "adaptive"
const DefaultStateCache = "etag"

// readPace spaces shared /state reads to ~14.29 req/s (15 intervals = 1050ms), staying safely
// under the server's 15-16/s sliding window while keeping 10-table simultaneous bursts (~700ms)
// well within the 1.0s response deadline.
const readPace = 70 * time.Millisecond

const (
	slowRTTThreshold = 135 * time.Millisecond
	slowRTTBase      = 75 * time.Millisecond
	slowRTTMaxHold   = 125 * time.Millisecond
)

var readEpoch = time.Now()

func (r *Runner) SetStateCache(mode string) error {
	if mode != "off" && mode != "etag" {
		return errors.New("state-cache must be off or etag")
	}
	r.cacheState = mode == "etag"
	return nil
}

// SetStrategy selects the decision policy ("math", "rl", or "tsumogiri") before Run starts.
func (r *Runner) SetStrategy(strategy string) error {
	if strategy != StrategyMath && strategy != StrategyRL && strategy != StrategyTsumogiri {
		return errors.New("strategy must be math, rl, or tsumogiri")
	}
	r.strategy = strategy
	return nil
}

// SetRLModel loads and validates an ONNX Actor model into a process-wide
// thread-safe ONNX Runtime session shared across all concurrent room tables.
func (r *Runner) SetRLModel(path string) error {
	if path == "" {
		return errors.New("rl model path is empty")
	}
	eng, err := rlinfer.NewEngine(path, rlinfer.Options{IntraOpThreads: 1, InterOpThreads: 1})
	if err != nil {
		return err
	}
	if r.rlEngine != nil {
		r.rlEngine.Close()
	}
	r.rlModelPath = path
	r.rlEngine = eng
	if r.log != nil {
		r.log.Info("loaded rl onnx model", "summary", eng.Summary())
	}
	return nil
}

// Close releases process-level runner resources such as the shared ONNX session.
func (r *Runner) Close() {
	if r.rlEngine != nil {
		r.rlEngine.Close()
		r.rlEngine = nil
	}
}

// SetReplayDir enables automatic post-room replay event archiving into dir.
func (r *Runner) SetReplayDir(dir string) {
	r.replayDir = dir
}

// SetTargetELO controls public admissions. Zero disables rating checks.
func (r *Runner) SetTargetELO(target int) error {
	if target < 0 {
		return errors.New("target-elo must be >= 0")
	}
	r.targetELO = target
	return nil
}

// RequestDrain prevents further match admissions without canceling a room
// already requested from the server, its workers, or its replay archive.
func (r *Runner) RequestDrain() { r.stopAdmission() }

func (r *Runner) admissionContext(ctx context.Context) (context.Context, func()) {
	admissions, cancel := context.WithCancel(ctx)
	unlink := context.AfterFunc(r.drainCtx, cancel)
	if r.drainCtx.Err() != nil {
		cancel()
	}
	return admissions, func() { unlink(); cancel() }
}

func NewRunner(c *platform.Client, log *slog.Logger) *Runner {
	drainCtx, stopAdmission := context.WithCancel(context.Background())
	return &Runner{
		client:           c,
		log:              log,
		fallback:         220 * time.Millisecond,
		roomPoll:         450 * time.Millisecond,
		pollMode:         DefaultPollMode,
		cacheState:       DefaultStateCache == "etag",
		strategy:         StrategyTsumogiri,
		roomPause:        7 * time.Second,
		tableFinishGrace: 5 * time.Second,
		matchDelay:       6 * time.Second,
		eloPollInterval:  2 * time.Second,
		eloTimeout:       25 * time.Second,
		drainCtx:         drainCtx,
		stopAdmission:    stopAdmission,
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
	return r.waitForReadIntent(ctx, prio, nil)
}

func (r *Runner) waitForReadIntent(ctx context.Context, prio readPriority, intent *readIntent) (gateWait, error) {
	g, err := r.gate.acquireSlot(ctx, prio, r, intent)
	if err == nil {
		r.gate.release()
	}
	return g, err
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
	r.extendReadHold(&r.cooldown, d)
}

// holdReadPace gently spaces the next /state admission after an abnormally slow HTTP RTT
// (>= 135ms) so delayed wire arrivals do not bunch with subsequent reads inside the server's
// 1.0s sliding window and trigger a 1s 429 cooldown storm.
func (r *Runner) holdReadPace(d time.Duration) {
	r.extendReadHold(&r.paceHold, d)
}

func (r *Runner) extendReadHold(deadline *atomic.Int64, d time.Duration) {
	if d <= 0 {
		return
	}
	r.gate.mu.Lock()
	defer r.gate.mu.Unlock()
	now := r.gate.now().Sub(readEpoch)
	until := int64(now + min(d, time.Duration(math.MaxInt64)-now))
	if until > deadline.Load() {
		deadline.Store(until)
		r.gate.wakeBest(readEpoch.Add(now))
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
	case "response_chi":
		if s.RespondingSeats == nil {
			return
		}
	case "deal", "settled", "response_peng":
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
	return r.readState(ctx, id, seq, cache, prio, true)
}

func (r *Runner) readState(ctx context.Context, id string, seq int64, cache *snapshotCache, prio readPriority, retry bool) (platform.State, time.Time, error) {
	return r.readStateIntent(ctx, id, seq, cache, prio, retry, nil)
}

func (r *Runner) readStateIntent(ctx context.Context, id string, seq int64, cache *snapshotCache, prio readPriority, retry bool, intent *readIntent) (platform.State, time.Time, error) {
	op, stage := "state.full", "state_full"
	if seq != 0 {
		op, stage = "state.delta", "state_delta"
	}
	var dispatched time.Time
	retryUnconditional := false
	read := func(ctx context.Context) (platform.State, error) {
		ctx = timing.WithRequest(ctx)
		current, tier := intent, prio
		if intent != nil && intent.sentChi {
			current, tier = &readIntent{gate: &r.gate, origin: "resync"}, readUrgent
			cache.clear()
		}
		g, err := r.waitForReadIntent(ctx, tier, current)
		if err == nil && intent != nil {
			intent.source = current.source
			intent.sentChi = intent.sentChi || current.source == "chi_recheck"
		}
		admitted := r.gate.now()
		if timing.Enabled(ctx) {
			addStage(ctx, "queue", g.queue)
			addStage(ctx, "pace", g.pace)
			addStage(ctx, "cooldown", g.cooldown)
			source, effective := "", ""
			if current != nil {
				source, effective = intent.origin, current.source
			}
			defer timing.Emit(ctx, timing.Event{Kind: "gate", Op: op, Source: source, EffectiveSource: effective, Outcome: resultName(err, false), At: admitted, US: map[string]int64{"queue": g.queue.Microseconds(), "pace": g.pace.Microseconds(), "cooldown": g.cooldown.Microseconds()}})
		}
		if err != nil {
			return platform.State{}, err
		}
		start := r.gate.now()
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
		rtt := r.gate.now().Sub(start)
		addStage(ctx, stage, rtt)
		if err == nil && rtt >= slowRTTThreshold {
			r.holdReadPace(min(rtt-slowRTTBase, slowRTTMaxHold))
		}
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
	if !retry {
		st, err := read(timing.WithAttempt(ctx, 1))
		return st, dispatched, err
	}
	st, err := retryRead(ctx, op, read)
	if retryUnconditional && errors.Is(err, platform.ErrUnmatchedValidator) && ctx.Err() == nil {
		// The replacement read must also pass through the shared 15/s gate.
		st, err = retryRead(ctx, op, read)
	}
	return st, dispatched, err
}
