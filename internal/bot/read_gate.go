package bot

import (
	"context"
	"sync"
	"time"
)

type readPriority uint8

const (
	readResponse   readPriority = 0 // 1s peng/chi windows: phase_probe, phase_retry, response-transition SSE
	readUrgent     readPriority = 1 // 3s draw / other SSE, resync, reconnect, startup, delta
	readBackground readPriority = 2 // ordinary timer watchdog polls
	readFinal      readPriority = 3 // opportunistic terminal scores never preempt live tables
)

type gateWaiter struct {
	ch         chan struct{}
	enqueuedAt time.Time
	ticket     uint64
	intent     *readIntent
	runner     *Runner
	times      gateWait
}

const (
	urgentPromoteToTopAge = 450 * time.Millisecond
	bgPromoteToUrgentAge  = 450 * time.Millisecond
	bgPromoteToTopAge     = 850 * time.Millisecond
)

// Three aging live priorities share a single paced permit. Terminal captures
// rank below every live read even after aging. A ticket fixes FIFO order across
// watermark upgrades and promotions.
type readGate struct {
	mu                              sync.Mutex
	held                            bool
	queues                          [4][]*gateWaiter
	nowFn                           func() time.Time
	timerFn                         func(time.Time) gateTimer
	ticket                          uint64
	lead                            *gateWaiter
	leadSince, paceUntil, coolUntil time.Time
}

type gateTimer interface {
	Chan() <-chan time.Time
	Stop() bool
}
type realGateTimer struct{ *time.Timer }

func (t realGateTimer) Chan() <-chan time.Time { return t.C }
func (g *readGate) timer(at time.Time) gateTimer {
	if g.timerFn != nil {
		return g.timerFn(at)
	}
	return realGateTimer{time.NewTimer(time.Until(at))}
}

func (g *readGate) now() time.Time {
	if g.nowFn != nil {
		return g.nowFn()
	}
	return time.Now()
}

func (g *readGate) acquire(ctx context.Context, prio readPriority) error {
	_, err := g.acquireSlot(ctx, prio, nil, nil)
	return err
}

type readIntent struct {
	gate      *readGate
	origin    string
	sseTier   readPriority
	recheckAt time.Time
	upgraded  bool   // guarded by gate.mu
	source    string // chosen at grant, written only by the table's read worker
	sentChi   bool   // one targeted dispatch; mandatory retries are unconditional recovery
}

func (i *readIntent) watermark() {
	if i == nil || i.origin != "timer" {
		return
	}
	i.gate.mu.Lock()
	if !i.upgraded {
		i.upgraded = true
		i.gate.wakeBest(i.gate.now())
	}
	i.gate.mu.Unlock()
}

func (g *readGate) best(now time.Time) *gateWaiter {
	var best *gateWaiter
	bestEff := readPriority(255)
	for p, q := range g.queues {
		for _, w := range q {
			age := now.Sub(w.enqueuedAt)
			eff := readPriority(p)
			if i := w.intent; i != nil {
				if i.upgraded {
					eff = min(eff, i.sseTier)
				}
				if !i.recheckAt.IsZero() && !now.Before(i.recheckAt) {
					eff = readResponse
				}
			}
			switch eff {
			case readUrgent:
				if age >= urgentPromoteToTopAge {
					eff = readResponse
				}
			case readBackground:
				if age >= bgPromoteToTopAge {
					eff = readResponse
				} else if age >= bgPromoteToUrgentAge {
					eff = readUrgent
				}
			}
			if best == nil || eff < bestEff || eff == bestEff && w.ticket < best.ticket {
				best = w
				bestEff = eff
			}
		}
	}
	return best
}

// Attribute throttle time only to the candidate actually leading that
// interval. Retry-After takes precedence over an overlapping pace hold; time
// past both deadlines and time spent behind another table are queue time.
func (g *readGate) finishLead(now time.Time) {
	if g.lead == nil {
		return
	}
	cool := min(now.Sub(g.leadSince), g.coolUntil.Sub(g.leadSince))
	cool = max(0, cool)
	g.lead.times.cooldown += cool
	pace := min(now.Sub(g.leadSince), g.paceUntil.Sub(g.leadSince)) - cool
	g.lead.times.pace += max(0, pace)
	g.lead = nil
}

func (g *readGate) reselect(now time.Time) *gateWaiter {
	g.finishLead(now)
	if g.held {
		return nil
	}
	w := g.best(now)
	if w != nil && w.runner != nil {
		r := w.runner
		g.paceUntil = r.nextRead
		if hold := readEpoch.Add(time.Duration(r.paceHold.Load())); hold.After(g.paceUntil) {
			g.paceUntil = hold
		}
		g.coolUntil = readEpoch.Add(time.Duration(r.cooldown.Load()))
		if g.paceUntil.After(now) || g.coolUntil.After(now) {
			g.lead, g.leadSince = w, now
		}
	}
	return w
}

// A wake asks the candidate to re-evaluate; it does not transfer a permit.
func signalRead(w *gateWaiter) {
	if w != nil {
		select {
		case w.ch <- struct{}{}:
		default:
		}
	}
}
func (g *readGate) wakeBest(now time.Time) {
	signalRead(g.reselect(now))
}

func (g *readGate) release() {
	g.mu.Lock()
	g.held = false
	g.wakeBest(g.now())
	g.mu.Unlock()
}

func (g *readGate) acquireSlot(ctx context.Context, prio readPriority, r *Runner, intent *readIntent) (times gateWait, err error) {
	if err := ctx.Err(); err != nil {
		return times, err
	}
	if int(prio) >= len(g.queues) {
		prio = readBackground
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.ticket++
	w := &gateWaiter{ch: make(chan struct{}, 1), enqueuedAt: g.now(), ticket: g.ticket, intent: intent, runner: r}
	g.queues[prio] = append(g.queues[prio], w)
	defer func() {
		now := g.now()
		g.finishLead(now)
		times = w.times
		times.queue = now.Sub(w.enqueuedAt) - times.pace - times.cooldown
		g.queues[prio] = removeWaiter(g.queues[prio], w)
		g.wakeBest(now)
	}()
	for {
		if err := ctx.Err(); err != nil {
			return times, err
		}
		now := g.now()
		var timer gateTimer
		var tick <-chan time.Time
		candidate := g.reselect(now)
		if candidate == w {
			if g.lead != nil {
				until := g.paceUntil
				if g.coolUntil.After(until) {
					until = g.coolUntil
				}
				timer = g.timer(until)
				tick = timer.Chan()
			} else {
				g.held = true
				if r != nil {
					r.nextRead = now.Add(readPace)
				}
				if intent != nil {
					intent.source = intent.origin
					if intent.upgraded {
						intent.source = "sse"
					}
				}
				return times, nil
			}
		} else {
			signalRead(candidate)
		}
		g.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-w.ch:
		case <-tick:
		}
		if timer != nil {
			timer.Stop()
		}
		g.mu.Lock()
	}
}

func removeWaiter(q []*gateWaiter, target *gateWaiter) []*gateWaiter {
	for i, w := range q {
		if w == target {
			copy(q[i:], q[i+1:])
			q[len(q)-1] = nil
			return q[:len(q)-1]
		}
	}
	return q
}
