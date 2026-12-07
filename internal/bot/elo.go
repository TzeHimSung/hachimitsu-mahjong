package bot

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

const (
	eloPreflightTimeout = 15 * time.Second
	maxPostRoomELOReads = 8
)

func (r *Runner) targetReached(elo *platform.ELOInfo) bool {
	return r.targetELO > 0 && elo != nil && elo.Rating >= r.targetELO
}

func (r *Runner) matchPreflight(ctx context.Context) (platform.Me, bool, error) {
	if r.targetELO > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, eloPreflightTimeout)
		defer cancel()
	}
	me, err := retryRead(ctx, "me", r.client.Me)
	if err != nil {
		return me, false, fmt.Errorf("check identity: %w", err)
	}
	if me.TournamentID != "" {
		return me, false, errors.New("match-once requires a global token, not a scoped seat token")
	}
	if r.targetELO > 0 {
		if me.ELO == nil {
			return me, false, errors.New("target-elo requires rating and games_played from /api/me; refusing admission")
		}
		r.log.Info("elo check", "stage", "startup", "rating", me.ELO.Rating, "target_elo", r.targetELO, "games_played", me.ELO.GamesPlayed, "dan", me.ELO.DanLabel)
		if r.targetReached(me.ELO) {
			r.log.Info("target elo already reached; stopping matchmaking")
			return me, true, nil
		}
	}
	return me, false, r.warm(ctx, 22)
}

// All reads and Retry-After waits share one deadline and request budget. A
// non-nil ELO is a verified observation; only a nil error confirms settlement.
func (r *Runner) checkPostRoomELO(ctx context.Context, userID string, lastGames int) (*platform.ELOInfo, error) {
	ctx, cancel := context.WithTimeout(ctx, r.eloTimeout)
	defer cancel()
	var latest *platform.ELOInfo
	var reason error
	for n := 1; n <= maxPostRoomELOReads; n++ {
		if err := ctx.Err(); err != nil {
			return latest, err
		}
		attempt := timing.WithAttempt(ctx, n)
		me, err := r.client.Me(attempt)
		switch {
		case err != nil:
			reason = err
			if !temporary(err) {
				return latest, err
			}
		case me.UserID != userID || me.TournamentID != "":
			return nil, fmt.Errorf("%w: settlement identity changed", platform.ErrProtocol)
		case me.ELO == nil:
			reason = errors.New("/api/me has no complete elo")
		case me.ELO.GamesPlayed < lastGames:
			reason = errors.New("games_played regressed")
		default:
			// A complete observation can justify stopping even if the local
			// settlement deadline races this response. It cannot authorize
			// admission or certify settlement once that deadline has expired.
			latest = me.ELO
			if err := ctx.Err(); err != nil {
				return latest, err
			}
			if latest.GamesPlayed > lastGames {
				return latest, nil
			}
			reason = errors.New("games_played did not advance")
			if r.targetReached(latest) {
				return latest, reason
			}
		}
		if n < maxPostRoomELOReads {
			if err := timedBackoff(attempt, "me", delayFor(err, r.eloPollInterval)); err != nil {
				return latest, err
			}
		}
	}
	return latest, reason
}

func (r *Runner) logSettlement(ctx context.Context, room int, elo *platform.ELOInfo, err error) {
	attrs := []any{"stage", "post_room", "room_no", room, "target_elo", r.targetELO, "settled", err == nil}
	if elo != nil {
		attrs = append(attrs, "rating", elo.Rating, "games_played", elo.GamesPlayed, "dan", elo.DanLabel)
	} else {
		attrs = append(attrs, "rating", "unknown", "games_played", "unknown")
	}
	level, msg := slog.LevelInfo, "elo check"
	if err != nil {
		level, msg = slog.LevelWarn, "elo settlement delayed"
		if elo == nil {
			msg = "elo settlement unknown"
		}
		attrs = append(attrs, "reason", err)
	}
	r.log.Log(ctx, level, msg, attrs...)
}
