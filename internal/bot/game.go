package bot

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type decisionKey struct {
	round, seat                   int
	phase, act, tile, lastDiscard string
	wall, handLen, meldTiles      int
	river                         [4]int
	melds                         int
	hasRivers, hasMelds           bool
}

func keyFor(s *platform.Snapshot, a platform.Action) decisionKey {
	k := decisionKey{
		round: s.RoundNo, seat: s.Seat, phase: s.Phase,
		act: a.Action, tile: a.Tile, lastDiscard: s.LastDiscard,
		wall: -1, handLen: len(s.MyHand), meldTiles: -1,
	}
	if s.WallRemaining != nil {
		k.wall = *s.WallRemaining
	}
	for i, river := range s.Discards {
		if i < len(k.river) {
			k.river[i] = len(river)
		}
	}
	k.hasRivers, k.hasMelds = len(s.Discards) == 4, len(s.Melds) == 4
	for _, melds := range s.Melds {
		k.melds += len(melds)
	}
	if k.hasMelds {
		if _, totalTiles, ok := parsePlatformMelds(s.Melds); ok {
			k.meldTiles = totalTiles
		}
	}
	return k
}

func (k decisionKey) complete() bool { return k.wall >= 0 && k.hasRivers && k.hasMelds }

// Filling in an omitted field is not evidence of a new discard.
func (k decisionKey) different(other decisionKey) bool {
	return k.round != other.round || k.seat != other.seat || k.phase != other.phase ||
		k.act != other.act || k.tile != other.tile ||
		k.handLen > 0 && other.handLen > 0 && k.handLen != other.handLen ||
		k.wall >= 0 && other.wall >= 0 && k.wall != other.wall ||
		k.hasRivers && other.hasRivers && k.river != other.river ||
		k.hasMelds && other.hasMelds && (k.melds != other.melds || k.meldTiles >= 0 && other.meldTiles >= 0 && k.meldTiles != other.meldTiles) ||
		k.lastDiscard != "" && other.lastDiscard != "" && k.lastDiscard != other.lastDiscard
}

type attempt struct {
	key                decisionKey
	submitted, checked int64
	uncertain          bool
}

func terminal(s platform.State) bool {
	return s.Finished || s.Status == "finished" || s.Status == "closed" || !s.Pending && s.Snapshot != nil && s.Snapshot.Phase == "finished"
}

type streamHealth struct {
	first    time.Time
	initial  int64
	progress bool
}

func (h *streamHealth) frame(seq int64, at time.Time) {
	if h.first.IsZero() {
		h.first, h.initial = at, seq
	} else if seq > h.initial {
		h.progress = true
	}
}

func (h streamHealth) stable(end time.Time) bool {
	return h.progress || !h.first.IsZero() && end.Sub(h.first) >= 30*time.Second
}

// SSE is a wake-up hint, not a cursor. Periodic full reads also see silent phase/round changes.
func (r *Runner) notices(ctx context.Context, id string, wake *inbox, finish func()) {
	r.noticesTracked(ctx, id, wake, nil, nil, finish)
}

func (r *Runner) noticesTracked(ctx context.Context, id string, wake *inbox, sseHealthy *atomic.Bool, closedSeq *atomic.Int64, finish func()) {
	const initialDelay = 250 * time.Millisecond
	delay := initialDelay
	protocolErrors := 0
	setHealthy := func(v bool) {
		if sseHealthy != nil {
			sseHealthy.Store(v)
		}
	}
	for nAttempt := 1; ctx.Err() == nil; nAttempt++ {
		var health streamHealth
		closed := false
		firstFrame := true
		attempt := timing.WithAttempt(ctx, nAttempt)
		err := r.client.Notify(attempt, id, func(n platform.Notice) {
			closed = n.Closed
			if closed {
				setHealthy(false)
				if closedSeq != nil {
					closedSeq.Store(n.Seq)
				}
				finish()
				return
			}
			setHealthy(true)
			at := n.ReceivedAt
			if at.IsZero() {
				at = time.Now()
			}
			health.frame(n.Seq, at)
			queued := wake.offer(n.Seq, at, (wake.filter || r.cacheState) && firstFrame && nAttempt > 1)
			firstFrame = false
			if timing.Enabled(attempt) {
				timing.Emit(attempt, timing.Event{Kind: "notice", Op: "watermark", At: at, Seq: n.Seq})
				if !queued {
					timing.Emit(attempt, timing.Event{Kind: "scheduler", Op: "sse.stale", At: at, Seq: n.Seq, Count: 1})
				}
			}
		})
		setHealthy(false)
		if closed || ctx.Err() != nil {
			return
		}
		if e := apiError(err); e != nil && !temporary(err) {
			r.log.Warn("notify stream stopped; continuing state polling", "game_tag", timing.GameTag(id), "status", e.Status)
			return
		}
		if errors.Is(err, platform.ErrProtocol) {
			protocolErrors++
			if protocolErrors >= 3 {
				r.log.Warn("notify stream protocol errors; continuing state polling", "game_tag", timing.GameTag(id), "consecutive", protocolErrors)
				return
			}
		} else {
			protocolErrors = 0
		}
		if health.stable(time.Now()) {
			delay = initialDelay
		}
		if timedBackoff(attempt, "notify.reconnect", delayFor(err, delay)) != nil {
			return
		}
		delay = min(2*delay, 8*time.Second)
	}
}

func (r *Runner) play(ctx context.Context, id string) error {
	_, err := r.playWithConfig(ctx, id, 0, platform.Config{})
	return err
}

func (r *Runner) playConfigured(ctx context.Context, id string, peng time.Duration) error {
	_, err := r.playWithConfig(ctx, id, peng, platform.Config{})
	return err
}

func (r *Runner) playWithConfig(ctx context.Context, id string, peng time.Duration, cfg platform.Config) (TableStats, error) {
	ctx = timing.WithPollMode(ctx, r.pollMode)
	ctx = timing.WithGame(ctx, id)
	defer timing.GameDone(ctx)
	ctx, cancel := context.WithCancel(ctx)
	reads, endReads := context.WithCancel(ctx)
	wake, stopped := newInbox(), make(chan struct{})
	adaptive := r.pollMode == "adaptive"
	wake.filter = adaptive
	plan := newPollPlan(r.fallback, peng)
	policy := newTablePolicyWithRL(r.strategy, cfg, r.rlEngine)
	var sseHealthy atomic.Bool
	var closedSeq atomic.Int64
	closedSeq.Store(-1)
	go func() { defer close(stopped); r.noticesTracked(ctx, id, wake, &sseHealthy, &closedSeq, endReads) }()
	defer func() { cancel(); endReads(); <-stopped }()
	var last *attempt
	var carry *continuation
	source := "startup"
	lastPhase := ""
	missing := 0
	awaitingValid := false
	var cache *snapshotCache
	if r.cacheState {
		cache = &snapshotCache{}
	}
	finishOnClosed := func() (TableStats, error) {
		if seq := closedSeq.Load(); ctx.Err() == nil && seq >= 0 {
			r.captureFinalSnapshot(ctx, id, policy, seq)
		}
		return policy.stats, ctx.Err()
	}
	for immediate := true; ; {
		var batch noticeBatch
		var readyAt time.Time
		if !immediate {
			deadline, nextSource := r.gate.now().Add(r.fallback), "timer"
			if adaptive {
				deadline, nextSource = plan.next()
			}
			timer := r.gate.timer(deadline)
			select {
			case <-reads.Done():
				timer.Stop()
				return finishOnClosed()
			case <-wake.signal:
				source = "sse"
				batch = wake.take()
				if batch.force {
					source = "reconnect"
					plan.reset()
				}
			case at := <-timer.Chan():
				source = nextSource
				readyAt = at
				if adaptive {
					readyAt = deadline
				}
			}
			timer.Stop()
		}
		immediate = false
		selected := r.gate.now()
		clock := newClock(ctx, source, batch, readyAt, selected)
		prior := carry
		carry = nil
		readCycle, actionCycle := clock.bind(reads), clock.bind(ctx)
		if clock != nil {
			timing.Emit(readCycle, timing.Event{Kind: "wake", Op: source, Source: source, At: selected, Count: batch.count, FirstSeq: batch.firstSeq, LastSeq: batch.lastSeq, FirstAt: batch.first, LastAt: batch.last, US: map[string]int64{"schedule": clock.stages["schedule"].Microseconds()}})
		}
		clockSource := source
		source = "resync"
		if clockSource == "resync" || clockSource == "reconnect" {
			cache.clear()
		}
		sseTier := readUrgent
		if adaptive && lastPhase == "draw" && !(last != nil && last.key.phase == "draw" && last.key.act == "discard") {
			sseTier = readResponse
		}
		prio := readUrgent
		switch clockSource {
		case "timer":
			prio = readBackground
		case "phase_probe", "phase_retry", "chi_recheck":
			prio = readResponse
		case "sse":
			// In adaptive mode (where stale/echo notices are filtered), an SSE wake from
			// a draw state marks a fresh discard opening a 1.0s response_peng window;
			// never elevate echo SSEs from response_peng so other tables are never starved.
			prio = sseTier
		}
		intent := &readIntent{gate: &r.gate, origin: clockSource, sseTier: sseTier}
		if adaptive && clockSource != "resync" && clockSource != "reconnect" {
			intent.recheckAt = plan.chiDeadline()
			if clockSource == "timer" {
				wake.watch(intent)
			}
		}
		st, dispatched, err := r.readStateIntent(readCycle, id, 0, cache, prio, true, intent)
		if intent.sentChi {
			plan.chi.spent = true
		}
		if adaptive {
			wake.watch(nil)
		}
		observed := r.gate.now()
		if intent.source != "" {
			clockSource = intent.source
		}
		if clock != nil {
			clock.effective = clockSource
		}
		if reads.Err() != nil {
			if seq := closedSeq.Load(); ctx.Err() == nil && seq >= 0 && err == nil && policy.observeFinal(st, seq) {
				return policy.stats, nil
			}
			return finishOnClosed()
		}
		if err != nil {
			if e := apiError(err); e != nil && (e.Code == "GAME_NOT_FOUND" || e.Code == "GAME_CRASHED") {
				r.log.Warn("game ended remotely", "game", id, "code", e.Code)
				return policy.stats, nil
			}
			return policy.stats, err
		}
		if terminal(st) {
			if !policy.observeFinal(st, st.Seq) {
				r.captureFinalSnapshot(ctx, id, policy, st.Seq)
			}
			return policy.stats, ctx.Err()
		}
		// Even a populated pending snapshot may belong to an earlier window.
		if st.Pending {
			if adaptive {
				plan.observeContext(st, dispatched, observed, clockSource, sseHealthy.Load(), false)
			}
			carry = clock.through(prior)
			continue
		}
		if adaptive {
			actedOnWindow := last != nil && st.Snapshot != nil &&
				last.key.round == st.Snapshot.RoundNo && last.key.phase == st.Snapshot.Phase && !last.uncertain
			matched, fresh := wake.readEvidence(st, batch)
			why := plan.observeRead(st, dispatched, observed, clockSource, sseHealthy.Load(), actedOnWindow, matched, fresh)
			if why != "" && timing.Enabled(readCycle) {
				timing.Emit(readCycle, timing.Event{Kind: "scheduler", Op: why, Count: 1, Seq: st.Seq})
			}
			if why == "state.regressed" || why == "state.unknown_round" || why == "state.seat_mismatch" {
				immediate = !awaitingValid
				awaitingValid = true
				carry = clock.through(prior)
				continue
			}
			if st.Snapshot != nil && !st.Pending {
				if st.Snapshot.Phase == "response_chi" && (!fresh || st.Snapshot.RespondingSeats == nil) {
					// Do not act on a superseded board or turn an absent list into
					// "no responders". Pending SSE/reconnect remains dirty. A
					// malformed but current body gets at most one immediate resync.
					cache.clear()
					plan.watchdog = observed.Add(plan.fallback)
					if fresh && !awaitingValid {
						immediate, awaitingValid = true, true
					}
					carry = clock.through(prior)
					continue
				}
				awaitingValid = false
				if n := wake.coverSnapshot(st); n > 0 && timing.Enabled(readCycle) {
					timing.Emit(readCycle, timing.Event{Kind: "scheduler", Op: "sse.covered", Count: n, Seq: st.Seq})
				}
			}
		}
		s := st.Snapshot
		if s == nil {
			return policy.stats, fmt.Errorf("%w: full state is missing snapshot", platform.ErrProtocol)
		}
		lastPhase = s.Phase
		policy.observe(s, st.Seq)
		decisionAt := time.Now()
		action, err := policy.decide(s, st.Seq, missing)
		addStage(readCycle, "decide", time.Since(decisionAt))
		if errors.Is(err, errMissingDraw) {
			key := keyFor(s, platform.Action{Action: "discard"})
			if prior.matches(key, st.Seq) {
				carry = clock.through(prior)
			} else {
				carry = clock.hold(key, st.Seq, time.Time{}, false)
			}
			if missing == 0 {
				immediate = true
			} else if missing == 1 {
				r.log.Warn("drawn_tile missing after refresh; not guessing", "game", id, "round", s.RoundNo, "seq", st.Seq)
			}
			missing++
			continue
		}
		missing = 0
		if err != nil {
			return policy.stats, err
		}
		if action.Action == "" {
			// A new draw/response opportunity can have the very same tile and phase.
			// Do not clear on disappearing membership alone: another seat may only have passed.
			if last != nil && (last.key.round != s.RoundNo || last.key.phase != s.Phase || s.Phase == "draw" && s.Turn != s.Seat) {
				if !last.uncertain || st.Seq > last.submitted || last.key.round != s.RoundNo {
					last = nil
				}
			}
			continue
		}
		key := keyFor(s, action)
		firstAt := clock.adopt(prior, key, st.Seq, observed)
		if clock != nil {
			timing.Emit(readCycle, timing.Event{Kind: "observe", Op: action.Action, Outcome: "eligible", At: observed, Round: s.RoundNo, Seat: s.Seat, Phase: s.Phase, Seq: st.Seq})
		}
		if last != nil && key.round == last.key.round {
			if last.uncertain && st.Seq <= last.submitted {
				continue
			}
			if !key.different(last.key) {
				if st.Seq <= last.checked || key.complete() && last.key.complete() {
					continue
				}
				cache.clear()
				result, err := r.reconcile(readCycle, id, last, st)
				if reads.Err() != nil {
					return finishOnClosed()
				}
				if err != nil {
					return policy.stats, err
				}
				if result == gameClosed {
					r.captureFinalSnapshot(ctx, id, policy, last.checked)
					return policy.stats, ctx.Err()
				}
				if result != newDiscard {
					immediate = result == refresh
					if immediate || result == inconclusive {
						carry = clock.hold(key, st.Seq, firstAt, false)
					}
					continue
				}
			}
		}
		if reads.Err() != nil {
			return finishOnClosed()
		}
		last = &attempt{key: key, submitted: st.Seq, checked: st.Seq}
		attrs := []any{"game", id, "round", s.RoundNo, "seat", s.Seat, "seq", st.Seq, "phase", s.Phase, "action", action.Action}
		if action.Tile != "" {
			attrs = append(attrs, "tile", action.Tile)
		}
		if action.Tiles[0] != "" && action.Tiles[1] != "" {
			attrs = append(attrs, "tiles", action.Tiles)
		}
		if reads.Err() != nil {
			return finishOnClosed()
		}
		attemptNo := 1
		if clock != nil {
			attemptNo = clock.attempt
		}
		actionCycle = timing.WithRequest(timing.WithAttempt(actionCycle, attemptNo))
		start := r.gate.now()
		err = r.client.Act(actionCycle, id, action)
		end := r.gate.now()
		rtt := end.Sub(start)
		clock.record(actionCycle, action.Action, key, st.Seq, firstAt, start, end, err)
		// Write audit logs after dispatch so a slow log sink cannot delay this action.
		attrs = append(attrs, "sent_at", start)
		r.log.Info("action sent", attrs...)
		attrs = append(attrs, "rtt_ms", rtt.Milliseconds())
		if err == nil {
			policy.noteAck(s, action)
			if adaptive {
				plan.noteActed(s.Phase, action.Action, sseHealthy.Load(), end)
				if plan.ackChi(st, action) && timing.Enabled(actionCycle) {
					timing.Emit(actionCycle, timing.Event{Kind: "scheduler", Op: "chi_recheck.armed", Seq: st.Seq, ObservedAt: plan.chi.first, At: end})
				}
			}
			r.log.Info("action acknowledged", attrs...)
			continue
		}
		if reads.Err() != nil {
			return finishOnClosed()
		}
		r.log.Warn("action not acknowledged", append(attrs, "err", err)...)
		e := apiError(err)
		switch {
		case e != nil && (e.Code == "GAME_NOT_FOUND" || e.Code == "GAME_CRASHED"):
			return policy.stats, nil
		case e != nil && (e.Code == "INVALID_ACTION" || e.Status == 409 && e.Code == ""):
			if r.strategy == StrategyMath || r.strategy == StrategyRL {
				policy.noteRejected(s.RoundNo, st.Seq, s.Phase, action)
				last = nil
				cache.clear()
			}
			immediate = true
		case e != nil && e.Status == 429:
			addStage(readCycle, "prior_action", rtt)
			d := delayFor(err, 250*time.Millisecond)
			r.coolReads(d)
			if err = timedBackoff(timing.WithAttempt(readCycle, attemptNo), "action."+action.Action, d); err != nil {
				return finishOnClosed()
			}
			last = nil // explicitly rejected; decide again from a fresh snapshot
			carry = clock.hold(key, st.Seq, firstAt, true)
			immediate = true
		case e == nil || e.Status >= 500:
			last.uncertain = true
			if d := delayFor(err, 0); d > 0 {
				if err = timedBackoff(readCycle, "action."+action.Action, d); err != nil {
					return finishOnClosed()
				}
			}
			immediate = true
		default:
			return policy.stats, fmt.Errorf("submit %s: %w", action.Action, err)
		}
	}
}

// One unconditional, paced GET. It must never retry ahead of a live table
// or delay room completion to wait out an existing rate-limit cooldown.
func (r *Runner) captureFinalSnapshot(ctx context.Context, id string, policy *tablePolicy, minSeq int64) {
	if ctx.Err() != nil || time.Duration(r.cooldown.Load()) > r.gate.now().Sub(readEpoch) {
		return
	}
	finalCtx, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	if timing.Enabled(finalCtx) {
		finalCtx = timing.WithCycle(finalCtx, timing.NextID(finalCtx))
		timing.Emit(finalCtx, timing.Event{Kind: "wake", Op: "final_snapshot", Source: "final_snapshot"})
	}
	if st, _, err := r.readState(finalCtx, id, 0, nil, readFinal, false); err == nil {
		policy.observeFinal(st, minSeq)
	}
}

type historyResult int

const (
	unchanged historyResult = iota
	newDiscard
	refresh
	gameClosed
	inconclusive
)

// A watermark can advance just because another seat passed. For a partial board
// only a public discard proves that the same-looking window opened again.
func (r *Runner) reconcile(ctx context.Context, id string, last *attempt, full platform.State) (historyResult, error) {
	since := max(last.checked, 1) // seq=0 requests another full snapshot, never a delta.
	if full.Seq <= since {
		return unchanged, nil
	}
	d, _, err := r.state(ctx, id, since, nil)
	reason := "unchanged"
	if timing.Enabled(ctx) {
		defer func() {
			timing.Emit(ctx, timing.Event{Kind: "recovery", Op: "state.delta", Outcome: reason, SinceSeq: since, Seq: d.Seq, SnapshotSeq: full.Seq})
		}()
	}
	if err != nil {
		reason = "error"
		return unchanged, err
	}
	if terminal(d) {
		reason = "terminal"
		last.checked = d.Seq
		return gameClosed, nil
	}
	if d.Pending {
		reason = "pending"
		return inconclusive, nil
	}
	if d.Seq > full.Seq {
		reason = "ahead"
		return refresh, nil
	}
	if d.Seq < full.Seq {
		reason = "short"
		return inconclusive, nil
	}
	if d.Gap {
		reason = "gap"
		last.checked = full.Seq
		return refresh, nil
	}
	for _, e := range d.Events {
		if e.Seq > since && e.Seq <= full.Seq && e.Type == "tile_discarded" {
			reason = "new_discard"
			return newDiscard, nil
		}
	}
	last.checked = full.Seq
	return unchanged, nil
}
