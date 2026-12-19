package bot

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

// RoomSummary aggregates official server ranking and per-table action metrics for one room.
type RoomSummary struct {
	RoomID          string
	Status          string
	HasOfficialRank bool
	OfficialRank    int
	OfficialScore   int
	PlacePoints     float64
	GodCount        int
	GamesPlayed     int
	TablesFinished  int
	TablesFailed    int
	ScoredTables    int
	FirstPlaces     int
	SumScore        int
	SumRank         float64
	Hu              int
	Gang            int
	Peng            int
	Chi             int
	Piao            int
	Discard         int
	Pass            int
	Rejected        int
	Fallbacks       int
}

func (s *RoomSummary) addTable(st TableStats) {
	s.Hu += st.Hu
	s.Gang += st.Gang
	s.Peng += st.Peng
	s.Chi += st.Chi
	s.Piao += st.Piao
	s.Discard += st.Discard
	s.Pass += st.Pass
	s.Rejected += st.Rejected
	s.Fallbacks += st.Fallbacks
	if st.HasScore {
		s.ScoredTables++
		s.SumScore += st.Score
		s.SumRank += st.Rank
		if st.Rank <= 1.0001 {
			s.FirstPlaces++
		}
	}
}

func (r *Runner) Run(ctx context.Context, mode string) (result error) {
	if mode == "match-once" {
		return r.RunMatches(ctx, 1)
	}
	if mode != "check" && mode != "test-room" {
		return errors.New("unknown command")
	}
	if mode == "test-room" && r.strategy == StrategyRL && r.rlEngine == nil {
		return errors.New("strategy rl requires an ONNX model loaded via SetRLModel")
	}
	prepare := ctx
	if mode == "test-room" {
		var finish func()
		prepare, finish = r.admissionContext(ctx)
		defer finish()
		defer func() {
			if ctx.Err() == nil && r.drainCtx.Err() != nil && errors.Is(result, context.Canceled) {
				result = nil // Drained before discovery or readiness, no room abandoned.
			}
		}()
	}
	me, err := retryRead(prepare, "me", r.client.Me)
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
	if !scoped {
		return errors.New("test-room requires a private seat token, not a global token")
	}
	id := me.TournamentID
	d, err := r.tournament(prepare, id)
	if err != nil {
		return err
	}
	// A scoped seat discovered in a running room is already admitted. From
	// this point even its setup reads must survive the first interrupt.
	running := d.Status == "running"
	if running {
		prepare = ctx
	}
	switch d.Kind {
	case "test":
	case "":
		// Formal events also issue scoped tokens. Only test/auto rooms expose this
		// read-only listing, and auto rooms never issue scoped seat tokens.
		_, err := retryRead(prepare, "test.games", func(ctx context.Context) (struct{}, error) { return struct{}{}, r.client.CheckTestRoom(ctx, id) })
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
	cfg, err := retryRead(prepare, "rules", r.client.Rules)
	if err != nil {
		return fmt.Errorf("read private rules: %w", err)
	}
	r.log.Info("private rules", "tables", cfg.M, "rounds", cfg.Rounds, "base", cfg.BaseScore, "you_cai_bi_kao", cfg.YouCaiBiKao, "peng_s", cfg.PengTimeoutSec, "chi_s", cfg.ChiTimeoutSec, "discard_s", cfg.DiscardTimeoutSec, "strategy", r.strategy)
	if err = r.warm(prepare, 2*min(max(cfg.M, 1), 16)+1); err != nil {
		return err
	}
	r.log.Info("following one room", "room", id, "mode", mode, "strategy", r.strategy)
	_, err = r.followRoom(ctx, id, !running, cfg, me.UserID)
	return err
}

// roomsLogValue formats the configured room budget for structured logs.
func roomsLogValue(rooms int) any {
	if rooms == 0 {
		return "unlimited"
	}
	return rooms
}

// RunMatches joins and completes sequential public auto-match rooms using a global token.
// When rooms > 0, at most `rooms` rooms are played; when rooms == 0, matchmaking continues
// until target-elo is reached, graceful drain is requested, or the context is canceled.
func (r *Runner) RunMatches(ctx context.Context, rooms int) error {
	if rooms < 0 {
		return errors.New("rooms must be >= 0")
	}
	if r.strategy == StrategyRL && r.rlEngine == nil {
		return errors.New("strategy rl requires an ONNX model loaded via SetRLModel")
	}
	admissions, cancelAdmissions := r.admissionContext(ctx)
	defer cancelAdmissions()
	if r.drainCtx.Err() != nil {
		return ctx.Err()
	}
	me, stop, err := r.matchPreflight(admissions)
	if r.drainCtx.Err() != nil {
		return ctx.Err()
	}
	if err != nil || stop {
		return err
	}
	lastGamesPlayed := 0
	if r.targetELO > 0 {
		lastGamesPlayed = me.ELO.GamesPlayed
	}

	var (
		completedRooms      int
		rankedRooms         int
		rankCounts          [4]int
		sumOfficialRank     int
		sumOfficialScore    int
		sumTablesFinished   int
		sumTablesFailed     int
		sumScoredTables     int
		sumTableRank        float64
		sumTableScore       int
		sumTableFirsts      int
		sumHu, sumGang      int
		sumPeng, sumChi     int
		sumPiao, sumDiscard int
		sumPass, sumRej     int
		sumFallbacks        int
		consecutiveFailures int
	)

	for roomNo := 1; rooms == 0 || roomNo <= rooms; roomNo++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if r.drainCtx.Err() != nil {
			break
		}
		id, err := r.match(ctx, admissions)
		if err != nil {
			if ctx.Err() == nil && r.drainCtx.Err() != nil && errors.Is(err, context.Canceled) {
				break
			}
			return err
		}
		r.log.Info("following room", "room_no", roomNo, "rooms", roomsLogValue(rooms), "room", id, "strategy", r.strategy)
		summary, followErr := r.followRoom(ctx, id, false, platform.Config{}, me.UserID)

		if summary.Status == "finished" || summary.TablesFinished > 0 || summary.HasOfficialRank {
			completedRooms++
			consecutiveFailures = 0
		} else if followErr != nil {
			consecutiveFailures++
		}

		sumTablesFinished += summary.TablesFinished
		sumTablesFailed += summary.TablesFailed
		sumScoredTables += summary.ScoredTables
		sumTableRank += summary.SumRank
		sumTableScore += summary.SumScore
		sumTableFirsts += summary.FirstPlaces
		sumHu += summary.Hu
		sumGang += summary.Gang
		sumPeng += summary.Peng
		sumChi += summary.Chi
		sumPiao += summary.Piao
		sumDiscard += summary.Discard
		sumPass += summary.Pass
		sumRej += summary.Rejected
		sumFallbacks += summary.Fallbacks

		if summary.HasOfficialRank {
			rankedRooms++
			sumOfficialRank += summary.OfficialRank
			sumOfficialScore += summary.OfficialScore
			if summary.OfficialRank >= 1 && summary.OfficialRank <= 4 {
				rankCounts[summary.OfficialRank-1]++
			}
		}

		avgOfficialRank := 0.0
		if rankedRooms > 0 {
			avgOfficialRank = float64(sumOfficialRank) / float64(rankedRooms)
		}
		avgTableRank := 0.0
		if sumScoredTables > 0 {
			avgTableRank = sumTableRank / float64(sumScoredTables)
		}
		r.log.Info("batch progress",
			"room_no", roomNo, "rooms", roomsLogValue(rooms), "room", id, "status", summary.Status,
			"official_rank", summary.OfficialRank, "official_score", summary.OfficialScore,
			"tables_ok", summary.TablesFinished, "tables_err", summary.TablesFailed,
			"cum_rooms", completedRooms, "cum_ranked", rankedRooms,
			"cum_avg_rank", fmt.Sprintf("%.2f", avgOfficialRank),
			"cum_ranks_1_4", fmt.Sprintf("%d/%d/%d/%d", rankCounts[0], rankCounts[1], rankCounts[2], rankCounts[3]),
			"cum_score", sumOfficialScore,
			"cum_table_avg_rank", fmt.Sprintf("%.2f", avgTableRank),
			"cum_hu", sumHu, "cum_gang", sumGang, "cum_peng", sumPeng, "cum_chi", sumChi, "cum_piao", sumPiao,
			"cum_rej409", sumRej, "cum_fallbacks", sumFallbacks,
		)

		if ctx.Err() != nil {
			return ctx.Err()
		}
		hasMoreRooms := rooms == 0 || roomNo < rooms
		if r.targetELO > 0 {
			var elo *platform.ELOInfo
			var settleErr error
			if summary.Status == "finished" {
				elo, settleErr = r.checkPostRoomELO(ctx, me.UserID, lastGamesPlayed)
			} else {
				settleErr = fmt.Errorf("room not confirmed finished (status %q)", summary.Status)
			}
			r.logSettlement(ctx, roomNo, elo, settleErr)
			if ctx.Err() != nil {
				return ctx.Err()
			}
			// Stopping only needs a verified rating. Starting another room also
			// needs a confirmed settlement; an unchanged count cannot admit it.
			stop = r.targetReached(elo)
			if settleErr != nil && (fatalRoomError(settleErr) || !stop && hasMoreRooms && r.drainCtx.Err() == nil) {
				return errors.Join(followErr, fmt.Errorf("elo settlement unconfirmed; refusing another match: %w", settleErr))
			}
			if fatalRoomError(followErr) {
				return followErr
			}
			if settleErr == nil {
				lastGamesPlayed = elo.GamesPlayed
			}
			if stop {
				r.log.Info("target elo reached; stopping matchmaking", "room_no", roomNo, "rating", elo.Rating, "target_elo", r.targetELO)
			}
		}
		if followErr != nil {
			if !roomEnded(summary.Status) || fatalRoomError(followErr) || ctx.Err() != nil {
				return followErr
			}
			r.log.Warn("room completed with table errors", "room_no", roomNo, "room", id, "err", followErr)
			if stop {
				break // The target was independently verified after the archived room.
			}
			if rooms == 1 || r.drainCtx.Err() != nil {
				return followErr
			}
			if consecutiveFailures >= 3 {
				return fmt.Errorf("aborting after %d consecutive failed rooms: %w", consecutiveFailures, followErr)
			}
		}

		if stop || r.drainCtx.Err() != nil {
			break
		}
		if hasMoreRooms {
			pause := r.roomPause
			if pause > 0 {
				r.log.Info("pausing before next match room", "next_room", roomNo+1, "pause_s", pause.Seconds())
				if err := wait(admissions, pause); err != nil {
					if ctx.Err() != nil {
						return ctx.Err()
					}
					break
				}
			}
		}
	}

	if rooms == 0 || rooms > 1 {
		avgOfficialRank := 0.0
		if rankedRooms > 0 {
			avgOfficialRank = float64(sumOfficialRank) / float64(rankedRooms)
		}
		avgTableRank := 0.0
		if sumScoredTables > 0 {
			avgTableRank = sumTableRank / float64(sumScoredTables)
		}
		r.log.Info("match batch completed",
			"strategy", r.strategy,
			"target_rooms", roomsLogValue(rooms), "completed_rooms", completedRooms, "ranked_rooms", rankedRooms,
			"avg_official_rank", fmt.Sprintf("%.3f", avgOfficialRank),
			"ranks_1_4", fmt.Sprintf("%d/%d/%d/%d", rankCounts[0], rankCounts[1], rankCounts[2], rankCounts[3]),
			"total_official_score", sumOfficialScore,
			"tables_finished", sumTablesFinished, "tables_failed", sumTablesFailed,
			"scored_tables", sumScoredTables, "table_firsts", sumTableFirsts,
			"avg_table_rank", fmt.Sprintf("%.3f", avgTableRank), "sum_table_score", sumTableScore,
			"hu", sumHu, "gang", sumGang, "peng", sumPeng, "chi", sumChi, "piao", sumPiao,
			"discard", sumDiscard, "pass", sumPass, "rej409", sumRej, "fallbacks", sumFallbacks,
		)
	}
	return ctx.Err()
}

func fatalRoomError(err error) bool {
	if errors.Is(err, platform.ErrProtocol) {
		return true
	}
	e := apiError(err)
	if e == nil {
		return false
	}
	return e.Status == 401 || e.Status == 403 || e.Code == "GLOBAL_TOKEN_REQUIRED" || e.Code == "MATCH_CONFIG_UNSUPPORTED"
}

func (r *Runner) warm(ctx context.Context, n int) error {
	if r.client.IdentityUsesHTTP2() {
		return nil
	}
	start := time.Now()
	pending := n
	_, err := retryRead(ctx, "warmup", func(ctx context.Context) (struct{}, error) {
		failed := r.client.WarmupFailures(ctx, pending)
		pending = len(failed)
		var longest error
		for _, err := range failed {
			if !temporary(err) {
				return struct{}{}, err
			}
			if longest == nil || delayFor(err, 0) > delayFor(longest, 0) {
				longest = err
			}
		}
		return struct{}{}, longest
	})
	if timing.Enabled(ctx) {
		timing.Emit(ctx, timing.Event{Kind: "lifecycle", Op: "warmup", Outcome: resultName(err, false), Count: n, US: map[string]int64{"wall": time.Since(start).Microseconds()}})
	}
	return err
}

func (r *Runner) tournament(ctx context.Context, id string) (platform.Tournament, error) {
	return retryRead(ctx, "tournament", func(ctx context.Context) (platform.Tournament, error) { return r.client.Tournament(ctx, id) })
}

func (r *Runner) match(ctx, admissions context.Context) (string, error) {
	baseDelay := r.matchDelay
	if baseDelay <= 0 {
		baseDelay = 6 * time.Second
	}
	maxDelay := max(30*time.Second, baseDelay)
	n := 0
	for delay := baseDelay; ; delay = min(2*delay, maxDelay) {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		// This check is the admission boundary. Once it passes, do not cancel
		// the POST on drain: the server may already have allocated its room.
		if err := r.drainCtx.Err(); err != nil {
			return "", err
		}
		n++
		attempt := timing.WithAttempt(ctx, n)
		id, err := r.client.Match(attempt)
		if err == nil {
			return id, nil
		}
		e := apiError(err)
		retryable := e != nil && (e.Status == 429 ||
			e.Code == "MATCH_BUSY" || e.Code == "MATCH_LIMIT_REACHED" ||
			e.Code == "MATCH_UNAVAILABLE" || e.Code == "AUTH_UNAVAILABLE" ||
			e.Code == "TRANSPORT_UNAVAILABLE")
		if !retryable {
			return "", fmt.Errorf("match not confirmed; not starting another room: %w", err)
		}
		r.log.Warn("match request retrying", "attempt", n, "err", err)
		if err = timedBackoff(timing.WithAttempt(admissions, n), "match", delayFor(err, delay)); err != nil {
			return "", err
		}
	}
}

func roomEnded(s string) bool { return s == "finished" || s == "closed" || s == "void" }

func mergeConfig(roomCfg, fallback platform.Config) platform.Config {
	out := roomCfg
	if out.Kind == "" {
		out.Kind = fallback.Kind
	}
	if out.M <= 0 {
		out.M = fallback.M
	}
	if out.Rounds <= 0 {
		out.Rounds = fallback.Rounds
	}
	if out.BaseScore <= 0 {
		out.BaseScore = fallback.BaseScore
	}
	if out.PengTimeoutSec <= 0 {
		out.PengTimeoutSec = fallback.PengTimeoutSec
	}
	if out.ChiTimeoutSec <= 0 {
		out.ChiTimeoutSec = fallback.ChiTimeoutSec
	}
	if out.DiscardTimeoutSec <= 0 {
		out.DiscardTimeoutSec = fallback.DiscardTimeoutSec
	}
	if !out.YouCaiBiKao {
		out.YouCaiBiKao = fallback.YouCaiBiKao
	}
	return out
}

type gameResult struct {
	id    string
	stats TableStats
	err   error
}

func (r *Runner) followRoom(ctx context.Context, id string, needsReady bool, rules platform.Config, myUserID string) (summary RoomSummary, result error) {
	summary.RoomID = id
	ctx, cancel := context.WithCancelCause(ctx)
	tableCtx, stopTables := context.WithCancel(ctx)
	var workers sync.WaitGroup
	defer func() {
		cause := context.Cause(ctx)
		cancel(nil)
		stopTables()
		workers.Wait()
		if cause != nil {
			result = cause
		}
	}()
	done := make(chan gameResult, 32)
	discovery := newRoomDiscovery()
	active := 0
	sawRunning := false
	var lastRanking []platform.RankingEntry
	var failures []error
	record := func(g gameResult) {
		active--
		summary.addTable(g.stats)
		if g.err != nil {
			summary.TablesFailed++
			failures = append(failures, fmt.Errorf("game %s: %w", g.id, g.err))
			r.log.Error("game stopped", "game", g.id, "err", g.err)
		} else {
			summary.TablesFinished++
			discovery.members[g.id] = ended
			var score, rank any = "unknown", "unknown"
			if g.stats.HasScore {
				score, rank = g.stats.Score, g.stats.Rank
			}
			r.log.Info("game finished", "game", g.id, "rounds", g.stats.Rounds, "score", score, "rank", rank, "hu", g.stats.Hu, "gang", g.stats.Gang, "peng", g.stats.Peng, "chi", g.stats.Chi, "piao", g.stats.Piao, "rej409", g.stats.Rejected)
		}
	}
	applyRanking := func(entries []platform.RankingEntry) {
		if myUserID == "" {
			return
		}
		for _, entry := range entries {
			if entry.UserID == myUserID {
				summary.HasOfficialRank = true
				summary.OfficialRank = entry.Rank
				summary.OfficialScore = entry.TotalScore
				summary.PlacePoints = entry.PlacePoints
				summary.GodCount = entry.GodCount
				summary.GamesPlayed = entry.GamesPlayed
				return
			}
		}
	}
	logSummary := func() {
		avgRank := 0.0
		if summary.ScoredTables > 0 {
			avgRank = summary.SumRank / float64(summary.ScoredTables)
		}
		r.log.Info("room summary",
			"room", id, "status", summary.Status, "strategy", r.strategy,
			"official_rank", summary.OfficialRank, "official_score", summary.OfficialScore,
			"place_points", summary.PlacePoints, "god_count", summary.GodCount, "games_played", summary.GamesPlayed,
			"tables_finished", summary.TablesFinished, "tables_failed", summary.TablesFailed,
			"scored_tables", summary.ScoredTables, "table_firsts", summary.FirstPlaces,
			"avg_table_rank", fmt.Sprintf("%.2f", avgRank), "sum_table_score", summary.SumScore,
			"hu", summary.Hu, "gang", summary.Gang, "peng", summary.Peng, "chi", summary.Chi, "piao", summary.Piao,
			"discard", summary.Discard, "pass", summary.Pass, "rej409", summary.Rejected, "fallbacks", summary.Fallbacks,
		)
	}

	discover := ctx
	if needsReady {
		var finish func()
		discover, finish = r.admissionContext(ctx)
		defer finish()
	}
	ready := !needsReady
	readyInDoubt := false
	admission := time.Now()
	readyAttempts := 0
	for {
		pollCtx := ctx
		if !ready && !readyInDoubt {
			pollCtx = discover
		}
		d, err := r.tournament(pollCtx, id)
		if err != nil {
			if e := apiError(err); e != nil && e.Code == "TOURNAMENT_NOT_FOUND" && sawRunning && active == 0 {
				summary.Status = "closed"
				applyRanking(lastRanking)
				logSummary()
				return summary, errors.Join(failures...)
			}
			return summary, errors.Join(append(failures, err)...)
		}
		if len(d.Ranking) > 0 {
			lastRanking = d.Ranking
		}
		m := knownTableCount(d.Config.M, rules.M)
		switch {
		case roomEnded(d.Status):
			summary.Status = d.Status
			r.log.Info("room ended; not requeueing", "room", id, "status", d.Status)
			if d.Status == "finished" && active > 0 {
				// Let outstanding action receipts and final snapshots arrive before closing streams.
				t := time.NewTimer(r.tableFinishGrace)
				defer t.Stop()
			waitForTables:
				for active > 0 {
					select {
					case g := <-done:
						record(g)
					case <-ctx.Done():
						applyRanking(lastRanking)
						logSummary()
						return summary, ctx.Err()
					case <-t.C:
						stopTables()
						r.log.Warn("final table statistics incomplete; proceeding to archive", "room", id, "tables_pending", active)
						break waitForTables
					}
				}
			}
			applyRanking(lastRanking)
			logSummary()
			if d.Status == "finished" && r.replayDir != "" {
				roomGames := make(map[string]bool, len(discovery.members))
				for gid, st := range discovery.members {
					if st == attached || st == ended {
						roomGames[gid] = true
					}
				}
				r.archiveRoomReplays(ctx, id, roomGames)
			}
			return summary, errors.Join(failures...)
		case d.Status == "registering" && !ready:
			if r.drainCtx.Err() != nil {
				if readyInDoubt {
					// The server may have accepted READY before its reply was lost.
					// Watch this known room; do not send a second READY on drain.
					break
				}
				return summary, ctx.Err()
			}
			readyAttempts++
			attempt := timing.WithAttempt(ctx, readyAttempts)
			if err = r.client.Ready(attempt); err == nil {
				ready = true
				r.log.Info("private seat ready")
				continue
			} else if e := apiError(err); e != nil && e.Code == "TOURNAMENT_STARTED" {
				ready = true
			} else if temporary(err) {
				if e == nil || e.Status >= 500 {
					readyInDoubt = true
				}
				if err = timedBackoff(timing.WithAttempt(discover, readyAttempts), "ready", delayFor(err, time.Second)); err != nil {
					if readyInDoubt && ctx.Err() == nil && r.drainCtx.Err() != nil {
						continue
					}
					return summary, err
				}
				continue
			} else {
				return summary, fmt.Errorf("ready: %w", err)
			}
		case d.Status == "running":
			ready = true
			sawRunning = true
			if !admission.IsZero() {
				if timing.Enabled(ctx) {
					timing.Emit(ctx, timing.Event{Kind: "lifecycle", Op: "room.admission", Outcome: "running", US: map[string]int64{"wall": time.Since(admission).Microseconds()}})
				}
				admission = time.Time{}
			}
			games, err := discovery.resolve(ctx, r, id, d.MyGames, m, time.Now())
			if err != nil {
				return summary, err
			}
			tableCfg := mergeConfig(d.Config, rules)
			var peng time.Duration
			if tableCfg.PengTimeoutSec > 0 && int64(tableCfg.PengTimeoutSec) <= int64((1<<63-1)/time.Second) {
				peng = time.Duration(tableCfg.PengTimeoutSec) * time.Second
			}
			for _, game := range games {
				active++
				workers.Add(1)
				go func(id string, peng time.Duration, cfg platform.Config) {
					defer workers.Done()
					stats, err := r.play(tableCtx, id, peng, cfg)
					if e := apiError(err); e != nil && (e.Status == 401 || e.Status == 403) {
						cancel(err)
					}
					select {
					case done <- gameResult{id: id, stats: stats, err: err}:
					case <-tableCtx.Done():
					}
				}(game, peng, tableCfg)
			}
		case d.Status != "registering":
			return summary, fmt.Errorf("unexpected room status %q", d.Status)
		}
		poll := discovery.interval(r, d.Status, active, m)
		timer := time.NewTimer(poll)
		select {
		case <-ctx.Done():
			timer.Stop()
			return summary, ctx.Err()
		case g := <-done:
			timer.Stop()
			record(g)
		case <-timer.C:
		}
	}
}
