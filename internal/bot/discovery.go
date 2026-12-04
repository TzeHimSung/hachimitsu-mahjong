package bot

import (
	"context"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

type memberState uint8

const (
	unverified memberState = iota
	attached
	ended
	covered // present, but not active, when this fixed batch was fully attached
)

// Only the room worker owns this registry. A negative /me lookup alone never
// proves that an ID is terminal: opening games can appear in /me slightly late.
type roomDiscovery struct {
	members                 map[string]memberState
	started, sealedM, quiet int
	complete                bool
	nextCatalog             time.Time
}

func knownTableCount(detailM, rulesM int) int {
	if detailM > 0 {
		return detailM
	}
	return rulesM
}

func gameEnded(status string) bool { return roomEnded(status) || status == "abandoned" }

func newRoomDiscovery() *roomDiscovery {
	return &roomDiscovery{members: make(map[string]memberState)}
}

func (d *roomDiscovery) resolve(ctx context.Context, r *Runner, room string, roster []platform.Game, m int, now time.Time) ([]string, error) {
	if d.sealedM != 0 && m != d.sealedM {
		for id, state := range d.members {
			if state == covered {
				d.members[id] = unverified
			}
		}
		d.sealedM = 0
	}
	var launch, unknown []string
	changed := false
	start := func(id string) {
		d.members[id] = attached
		d.started++
		launch = append(launch, id)
	}
	for _, g := range roster {
		id := g.GameID
		if id == "" {
			continue
		}
		state, exists := d.members[id]
		if !exists {
			changed = true
			d.members[id] = unverified
		}
		if state == ended || state == attached {
			continue
		}
		switch {
		case g.Status == "running":
			start(id)
		case gameEnded(g.Status):
			d.members[id] = ended
		case g.Status == "" && state != covered:
			unknown = append(unknown, id)
		}
	}
	if len(unknown) > 0 {
		me, err := retryRead(ctx, "me", r.client.Me)
		if err != nil {
			return nil, err
		}
		active := make(map[string]bool, len(me.ActiveGames))
		for _, g := range me.ActiveGames {
			if g.Status == "" || g.Status == "running" {
				active[g.GameID] = true
			}
		}
		for _, id := range unknown {
			if active[id] && d.members[id] == unverified {
				start(id)
			}
		}
	}
	if m > 0 && d.started >= m && d.sealedM == 0 {
		d.sealedM = m
		for _, id := range unknown {
			if d.members[id] == unverified {
				d.members[id] = covered
			}
		}
	}
	if changed || len(launch) > 0 {
		d.quiet = 0
	} else {
		d.quiet = min(3, d.quiet+1)
	}

	pending := false
	for _, id := range unknown {
		if d.members[id] == unverified {
			pending = true
			break
		}
	}
	if pending && d.quiet >= 2 && !now.Before(d.nextCatalog) {
		// Optional, bounded hint for mid-join and unknown-M rooms. Never attach
		// from this list, which can include games outside the current batch.
		probe, cancel := context.WithTimeout(ctx, r.roomPoll)
		games, err := r.client.TestRoomGames(probe, room)
		cancel()
		d.nextCatalog = now.Add(delayFor(err, 30*time.Second))
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if err == nil {
			for _, g := range games {
				if state, ok := d.members[g.GameID]; ok && state == unverified && gameEnded(g.Status) {
					d.members[g.GameID] = ended
				}
			}
		}
	}
	// Terminal IDs do not prove current-batch membership, even when the roster
	// temporarily has exactly M entries while a new assignment is propagating.
	d.complete = m > 0 && d.started >= m
	for _, g := range roster {
		if g.GameID == "" || d.members[g.GameID] == unverified {
			d.complete = false
			break
		}
	}
	return launch, nil
}

func (d *roomDiscovery) interval(r *Runner, status string, active, m int) time.Duration {
	fast := min(r.roomPoll, 150*time.Millisecond)
	if status == "registering" {
		return fast
	}
	if status != "running" {
		return r.roomPoll
	}
	if r.pollMode != "adaptive" {
		if active == 0 || d.started < m {
			return fast
		}
		return r.roomPoll
	}
	if d.complete {
		if active > 0 {
			return 2 * time.Second
		}
		return r.roomPoll
	}
	if d.quiet >= 3 {
		return r.roomPoll
	}
	return fast
}
