package bot

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func (r *Runner) Run(ctx context.Context, mode string) error {
	ctx = timing.WithPollMode(ctx, r.pollMode)
	if mode != "check" && mode != "test-room" && mode != "match-once" {
		return errors.New("unknown command")
	}
	me, err := retryRead(ctx, "me", r.client.Me)
	if err != nil {
		return fmt.Errorf("check identity: %w", err)
	}
	scoped := me.TournamentID != ""
	if mode == "check" {
		scope := "global"
		if scoped {
			scope = "room"
		}
		r.log.Info("identity verified", "scope", scope, "active_games", len(me.ActiveGames))
		return nil
	}
	private := mode == "test-room"
	if private != scoped {
		if private {
			return errors.New("test-room requires a private seat token, not a global token")
		}
		return errors.New("match-once requires a global token, not a scoped seat token")
	}
	id := me.TournamentID
	var rules platform.Config
	if private {
		d, err := r.tournament(ctx, id)
		if err != nil {
			return err
		}
		switch d.Kind {
		case "test":
		case "":
			// Formal events also issue scoped tokens. Only test/auto rooms expose this
			// read-only listing, and auto rooms never issue scoped seat tokens.
			_, err := retryRead(ctx, "test.games", func(ctx context.Context) (struct{}, error) { return struct{}{}, r.client.CheckTestRoom(ctx, id) })
			if err != nil {
				return fmt.Errorf("cannot verify private room; did not ready: %w", err)
			}
		default:
			return errors.New("bound tournament is not a private test room")
		}
		if roomEnded(d.Status) {
			r.log.Info("room already ended; not reopening", "status", d.Status)
			return nil
		}
		cfg, err := retryRead(ctx, "rules", r.client.Rules)
		if err != nil {
			return fmt.Errorf("read private rules: %w", err)
		}
		rules = cfg
		r.log.Info("private rules", "tables", cfg.M, "rounds", cfg.Rounds, "peng_s", cfg.PengTimeoutSec, "chi_s", cfg.ChiTimeoutSec, "discard_s", cfg.DiscardTimeoutSec)
		if err = r.warm(ctx, 2*min(max(cfg.M, 1), 16)+1); err != nil {
			return err
		}
	} else {
		if err = r.warm(ctx, 22); err != nil {
			return err
		}
		if id, err = r.match(ctx); err != nil {
			return err
		}
	}
	r.log.Info("following one room", "room", id, "mode", mode)
	return r.followWithRules(ctx, id, private, rules)
}

func (r *Runner) warm(ctx context.Context, n int) error {
	start := time.Now()
	_, err := retryRead(ctx, "warmup", func(ctx context.Context) (struct{}, error) { return struct{}{}, r.client.Warmup(ctx, n) })
	if timing.Enabled(ctx) {
		timing.Emit(ctx, timing.Event{Kind: "lifecycle", Op: "warmup", Outcome: resultName(err, false), Count: n, US: map[string]int64{"wall": time.Since(start).Microseconds()}})
	}
	return err
}

func (r *Runner) tournament(ctx context.Context, id string) (platform.Tournament, error) {
	return retryRead(ctx, "tournament", func(ctx context.Context) (platform.Tournament, error) { return r.client.Tournament(ctx, id) })
}

func (r *Runner) match(ctx context.Context) (string, error) {
	n := 0
	for delay := 6 * time.Second; ; delay = min(2*delay, 30*time.Second) {
		n++
		attempt := timing.WithAttempt(ctx, n)
		id, err := r.client.Match(attempt)
		if err == nil {
			return id, nil
		}
		e := apiError(err)
		if e == nil || !(e.Status == 429 || e.Code == "MATCH_BUSY" || e.Code == "MATCH_UNAVAILABLE" || e.Code == "AUTH_UNAVAILABLE" || e.Code == "TRANSPORT_UNAVAILABLE") {
			return "", fmt.Errorf("match not confirmed; not starting another room: %w", err)
		}
		if err = timedBackoff(attempt, "match", delayFor(err, delay)); err != nil {
			return "", err
		}
	}
}

func roomEnded(s string) bool { return s == "finished" || s == "closed" || s == "void" }

type gameResult struct {
	id  string
	err error
}

func (r *Runner) follow(ctx context.Context, id string, private bool) (result error) {
	return r.followWithRules(ctx, id, private, platform.Config{})
}
func (r *Runner) roomInterval(status string, active, seen, tableM, rulesM int) time.Duration {
	fast := min(r.roomPoll, 150*time.Millisecond)
	if status == "registering" {
		return fast
	}
	if status == "running" {
		if r.pollMode == "adaptive" {
			if tableM <= 0 {
				tableM = rulesM
			}
			if tableM > 0 && active == tableM {
				return 2 * time.Second
			}
			return fast
		}
		if active == 0 || seen < tableM {
			return fast
		}
	}
	return r.roomPoll
}
func (r *Runner) followWithRules(ctx context.Context, id string, private bool, rules platform.Config) (result error) {
	ctx, cancel := context.WithCancelCause(ctx)
	var workers sync.WaitGroup
	defer func() {
		cause := context.Cause(ctx)
		cancel(nil)
		workers.Wait()
		if cause != nil {
			result = cause
		}
	}()
	done := make(chan gameResult, 32)
	seen := map[string]bool{}
	active := 0
	var failures []error
	record := func(g gameResult) {
		active--
		if g.err != nil {
			failures = append(failures, fmt.Errorf("game %s: %w", g.id, g.err))
			r.log.Error("game stopped", "game", g.id, "err", g.err)
		} else {
			r.log.Info("game finished", "game", g.id)
		}
	}
	ready := false
	admission := time.Now()
	readyAttempts := 0
	for {
		d, err := r.tournament(ctx, id)
		if err != nil {
			return errors.Join(append(failures, err)...)
		}
		switch {
		case roomEnded(d.Status):
			r.log.Info("room ended; not requeueing", "room", id, "status", d.Status)
			if d.Status == "finished" && active > 0 {
				// Let outstanding action receipts and final snapshots arrive before closing streams.
				t := time.NewTimer(3 * time.Second)
				defer t.Stop()
				for active > 0 {
					select {
					case g := <-done:
						record(g)
					case <-ctx.Done():
						return ctx.Err()
					case <-t.C:
						return errors.Join(failures...)
					}
				}
			}
			return errors.Join(failures...)
		case d.Status == "registering" && private && !ready:
			readyAttempts++
			attempt := timing.WithAttempt(ctx, readyAttempts)
			if err = r.client.Ready(attempt); err == nil {
				ready = true
				r.log.Info("private seat ready")
				continue
			} else if e := apiError(err); e != nil && e.Code == "TOURNAMENT_STARTED" {
				ready = true
			} else if temporary(err) {
				if err = timedBackoff(attempt, "ready", delayFor(err, time.Second)); err != nil {
					return err
				}
				continue
			} else {
				return fmt.Errorf("ready: %w", err)
			}
		case d.Status == "running":
			if !admission.IsZero() {
				if timing.Enabled(ctx) {
					timing.Emit(ctx, timing.Event{Kind: "lifecycle", Op: "room.admission", Outcome: "running", US: map[string]int64{"wall": time.Since(admission).Microseconds()}})
				}
				admission = time.Time{}
			}
			var activeGames []platform.Game
			if slices.ContainsFunc(d.MyGames, func(g platform.Game) bool { return g.Status == "" && !seen[g.GameID] }) {
				me, err := retryRead(ctx, "me", r.client.Me)
				if err != nil {
					return err
				}
				activeGames = me.ActiveGames
			}
			for _, g := range d.MyGames {
				if g.GameID == "" || seen[g.GameID] || !(g.Status == "running" || g.Status == "" && slices.ContainsFunc(activeGames, func(a platform.Game) bool { return a.GameID == g.GameID })) {
					continue
				}
				seen[g.GameID] = true
				active++
				workers.Add(1)
				sec := d.Config.PengTimeoutSec
				if sec <= 0 {
					sec = rules.PengTimeoutSec
				}
				var peng time.Duration
				if sec > 0 && int64(sec) <= int64((1<<63-1)/time.Second) {
					peng = time.Duration(sec) * time.Second
				}
				go func(id string, peng time.Duration) {
					defer workers.Done()
					err := r.playConfigured(ctx, id, peng)
					if e := apiError(err); e != nil && (e.Status == 401 || e.Status == 403) {
						cancel(err)
					}
					select {
					case done <- gameResult{id, err}:
					case <-ctx.Done():
					}
				}(g.GameID, peng)
			}
		case d.Status != "registering":
			return fmt.Errorf("unexpected room status %q", d.Status)
		}
		poll := r.roomInterval(d.Status, active, len(seen), d.Config.M, rules.M)
		timer := time.NewTimer(poll)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case g := <-done:
			timer.Stop()
			record(g)
		case <-timer.C:
		}
	}
}
