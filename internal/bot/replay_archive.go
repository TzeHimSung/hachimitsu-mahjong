package bot

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

// archiveRoomReplays downloads finished game event logs during the post-finish grace window
// into r.replayDir as flat JSON files directly compatible with timingreport --replay-dir.
// Any archival error is logged and never fails the room or batch.
func (r *Runner) archiveRoomReplays(ctx context.Context, roomID string, roomGames map[string]bool) {
	if strings.TrimSpace(r.replayDir) == "" || roomID == "" || ctx.Err() != nil {
		return
	}
	if err := os.MkdirAll(r.replayDir, 0o700); err != nil {
		r.log.Warn("replay archive mkdir failed", "room", roomID, "err", err)
		return
	}
	arcCtx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()

	// Auto-match queue rooms return a queue ID (e.g. a_q...) while actual games are registered
	// under the tournament prefix of gameID (e.g. a_3386c53843dc from a_3386c53843dc_r1_b0_t0).
	candidates := replayRoomCandidates(roomID, roomGames)
	effectiveRoomID := roomID
	var games []platform.Game
	var err error
	for _, cand := range candidates {
		games, err = retryRead(arcCtx, "test.games", func(ctx context.Context) ([]platform.Game, error) {
			return r.client.TestRoomGames(ctx, cand)
		})
		if err == nil {
			effectiveRoomID = cand
			break
		}
	}
	if err != nil {
		r.log.Warn("replay archive list failed", "room", roomID, "tried", candidates, "err", err)
		return
	}

	pace := 450 * time.Millisecond // ~2 req/s with RTT, avoiding post-room /events 429s while finishing 10 tables in ~5s
	if r.roomPause > 0 && r.roomPause < pace {
		pace = r.roomPause
	}

	saved, skipped, failed := 0, 0, 0
	seen := make(map[string]bool, len(games))
	for i, g := range games {
		if arcCtx.Err() != nil {
			break
		}
		if g.Status != "finished" || g.GameID == "" {
			skipped++
			continue
		}
		if len(roomGames) > 0 && !roomGames[g.GameID] {
			skipped++
			continue
		}
		if seen[g.GameID] {
			continue
		}
		seen[g.GameID] = true

		if saved+failed > 0 && pace > 0 {
			if err := wait(arcCtx, pace); err != nil {
				break
			}
		}
		batch := g.Batch
		if batch == 0 && i > 0 && games[0].Batch == 0 && games[1].Batch == 0 {
			batch = i
		}
		raw, err := retryRead(arcCtx, "test.events", func(ctx context.Context) ([]byte, error) {
			return r.client.TestRoomGameEvents(ctx, effectiveRoomID, batch)
		})
		if err != nil {
			failed++
			r.log.Warn("replay download failed", "room", effectiveRoomID, "batch", batch, "game", g.GameID, "err", err)
			continue
		}
		outBytes := ensureReplayGameID(raw, g.GameID)
		name := fmt.Sprintf("%s_b%02d_%s.json", sanitizeFileSegment(effectiveRoomID), batch, sanitizeFileSegment(g.GameID))
		dst := filepath.Join(r.replayDir, name)
		if err := os.WriteFile(dst, outBytes, 0o600); err != nil {
			failed++
			r.log.Warn("replay write failed", "room", roomID, "game", g.GameID, "err", err)
			continue
		}
		saved++
	}
	r.log.Info("room replays archived", "room", roomID, "effective_room", effectiveRoomID, "saved", saved, "skipped", skipped, "failed", failed)
}

// replayRoomCandidates returns the ordered list of room IDs to try on /api/test-rooms/{id}/games.
// For queue rooms (a_q...), the actual tournament prefix extracted from gameIDs (before "_r<N>_b<N>")
// is preferred so we avoid a guaranteed 404 before downloading the real room's replays.
func replayRoomCandidates(roomID string, roomGames map[string]bool) []string {
	prefix := extractRoomPrefixFromGames(roomGames)
	if prefix != "" && prefix != roomID {
		if strings.HasPrefix(roomID, "a_q") {
			return []string{prefix, roomID}
		}
		return []string{roomID, prefix}
	}
	return []string{roomID}
}

func extractRoomPrefixFromGames(roomGames map[string]bool) string {
	for gid := range roomGames {
		search := 0
		for {
			rel := strings.Index(gid[search:], "_r")
			if rel < 0 {
				break
			}
			idx := search + rel
			rest := gid[idx+2:]
			if bIdx := strings.Index(rest, "_b"); idx > 0 && bIdx > 0 {
				allDigits := true
				for i := range bIdx {
					if rest[i] < '0' || rest[i] > '9' {
						allDigits = false
						break
					}
				}
				if allDigits {
					return gid[:idx]
				}
			}
			search = idx + 2
		}
	}
	return ""
}

// ensureReplayGameID injects top-level "game_id" if absent so timingreport.loadReplay
// can directly correlate the file with trace game tags.
func ensureReplayGameID(raw []byte, gameID string) []byte {
	if gameID == "" {
		return raw
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '{' {
		return raw
	}
	var probe struct {
		GameID  string `json:"game_id"`
		GameTag string `json:"game_tag"`
	}
	if json.Unmarshal(trimmed, &probe) == nil && (probe.GameID != "" || probe.GameTag != "") {
		return raw
	}
	idJSON, err := json.Marshal(gameID)
	if err != nil {
		return raw
	}
	var buf bytes.Buffer
	buf.Grow(len(trimmed) + len(idJSON) + 16)
	buf.WriteString(`{"game_id":`)
	buf.Write(idJSON)
	rest := bytes.TrimSpace(trimmed[1:])
	if len(rest) > 0 && rest[0] != '}' {
		buf.WriteByte(',')
	}
	buf.Write(rest)
	return buf.Bytes()
}

func sanitizeFileSegment(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "unknown"
	}
	return b.String()
}
