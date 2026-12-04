package bot

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestMathPolicyMeldParsingWireKinds(t *testing.T) {
	raw := [][]json.RawMessage{
		{
			json.RawMessage(`{"kind":"chi","tiles":["1w","2w","3w"]}`),
			json.RawMessage(`{"kind":"peng","tiles":["东","东","东"]}`),
		},
		{
			json.RawMessage(`{"kind":"gang_ming","tiles":["5b","5b","5b","5b"]}`),
		},
		{
			// Opponent concealed gang with hidden tiles must still count as 4 tiles.
			json.RawMessage(`{"kind":"gang_an","tiles":[]}`),
		},
		{
			json.RawMessage(`{"kind":"gang_bu","tiles":["中","中","中","中"]}`),
		},
	}
	melds, totalTiles, ok := parsePlatformMelds(raw)
	if !ok {
		t.Fatalf("expected parsePlatformMelds ok=true")
	}
	if totalTiles != 3+3+4+4+4 {
		t.Fatalf("totalTiles=%d want 18", totalTiles)
	}
	if len(melds[0]) != 2 || melds[0][0].Kind != mathai.MeldChi || melds[0][1].Kind != mathai.MeldPeng {
		t.Fatalf("seat 0 melds=%+v", melds[0])
	}
	if len(melds[1]) != 1 || melds[1][0].Kind != mathai.MeldMingGang {
		t.Fatalf("seat 1 melds=%+v", melds[1])
	}
	if len(melds[2]) != 1 || melds[2][0].Kind != mathai.MeldAnGang {
		t.Fatalf("seat 2 melds=%+v", melds[2])
	}
	if len(melds[3]) != 1 || melds[3][0].Kind != mathai.MeldBuGang {
		t.Fatalf("seat 3 melds=%+v", melds[3])
	}

	// Verify decisionKey detects peng -> gang_bu transition even when len(melds) is unchanged.
	sBefore := &platform.Snapshot{RoundNo: 1, Seat: 0, Phase: "draw", MyHand: []string{"1w", "白"}, Melds: raw}
	rawAfter := [][]json.RawMessage{
		{
			json.RawMessage(`{"kind":"chi","tiles":["1w","2w","3w"]}`),
			json.RawMessage(`{"kind":"gang_bu","tiles":["东","东","东","东"]}`),
		},
		raw[1], raw[2], raw[3],
	}
	sAfter := &platform.Snapshot{RoundNo: 1, Seat: 0, Phase: "draw", MyHand: []string{"1w", "白"}, Melds: rawAfter}
	k1 := keyFor(sBefore, platform.Action{Action: "hu"})
	k2 := keyFor(sAfter, platform.Action{Action: "hu"})
	if !k2.different(k1) {
		t.Fatalf("expected decisionKey to detect peng->gang_bu meldTiles change (%+v vs %+v)", k1, k2)
	}
}

func TestMathPolicyEndToEndChiPostMeldGangHu(t *testing.T) {
	var mu sync.Mutex
	step := 0
	var recorded []platform.Action

	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch q.URL.Path {
		case "/api/games/g1/state":
			switch step {
			case 0:
				// Response chi: seat 0 holds 1w 2w + 4b 5b 6b + 7t 8t 9t + 东 东 东 + 9w + 白.
				// Chi 3w with [1w, 2w] then discard 9w enters pure Baotou!
				jsonOut(w, map[string]any{
					"seq": 1,
					"snapshot": map[string]any{
						"seat": 0, "turn": 3, "dealer": 0, "round_no": 1,
						"phase": "response_chi", "responding_seats": []int{0},
						"wall_remaining": 60, "last_discard": "3w",
						"my_hand":  []string{"1w", "2w", "4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9w", "白"},
						"discards": [][]string{{}, {}, {}, {"3w"}},
						"melds":    [][]any{{}, {}, {}, {}},
						"scores":   []int{0, 0, 0, 0},
						"god":      map[string]any{"baotou": false, "chain_count": 0, "catch_play": false, "god_discarder_seat": -1},
					},
				})
			case 1:
				// Post-chi draw turn: drawn_tile is "" and hand has 11 tiles (14 - 3*1).
				jsonOut(w, map[string]any{
					"seq": 2,
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
						"phase": "draw", "drawn_tile": "",
						"wall_remaining": 60,
						"my_hand":        []string{"4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9w", "白"},
						"discards":       [][]string{{}, {}, {}, {}},
						"melds":          [][]any{{map[string]any{"kind": "chi", "tiles": []string{"1w", "2w", "3w"}}}, {}, {}, {}},
						"scores":         []int{0, 0, 0, 0},
						"god":            map[string]any{"baotou": false, "chain_count": 0, "catch_play": false, "god_discarder_seat": -1},
					},
				})
			case 2:
				// Next draw turn: we have chi [1w,2w,3w] and peng [东,东,东], closed hand is 4b 5b 6b 7t 8t 9t 白 + drawn 东.
				// Bu-gang 东 keeps Baotou intact -> guaranteed 杠爆 (x4) vs immediate 爆头 (x2)!
				jsonOut(w, map[string]any{
					"seq": 3,
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
						"phase": "draw", "drawn_tile": "东",
						"wall_remaining": 52,
						"my_hand":        []string{"4b", "5b", "6b", "7t", "8t", "9t", "白", "东"},
						"discards":       [][]string{{"9w"}, {"1t"}, {"2t"}, {"3t"}},
						"melds": [][]any{
							{
								map[string]any{"kind": "chi", "tiles": []string{"1w", "2w", "3w"}},
								map[string]any{"kind": "peng", "tiles": []string{"东", "东", "东"}},
							},
							{}, {}, {},
						},
						"scores": []int{0, 0, 0, 0},
						"god":    map[string]any{"baotou": true, "chain_count": 0, "catch_play": false, "god_discarder_seat": -1},
					},
				})
			case 3:
				// Post-gang replenish draw: 9t drawn with chain_count=1 and gang_bu meld -> must Hu!
				jsonOut(w, map[string]any{
					"seq": 4,
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
						"phase": "draw", "drawn_tile": "9t",
						"wall_remaining": 51,
						"my_hand":        []string{"4b", "5b", "6b", "7t", "8t", "9t", "白", "9t"},
						"discards":       [][]string{{"9w"}, {"1t"}, {"2t"}, {"3t"}},
						"melds": [][]any{
							{
								map[string]any{"kind": "chi", "tiles": []string{"1w", "2w", "3w"}},
								map[string]any{"kind": "gang_bu", "tiles": []string{"东", "东", "东", "东"}},
							},
							{}, {}, {},
						},
						"scores": []int{0, 0, 0, 0},
						"god":    map[string]any{"baotou": true, "chain_count": 1, "catch_play": false, "god_discarder_seat": -1},
					},
				})
			default:
				jsonOut(w, map[string]any{
					"seq": 5, "finished": true, "status": "finished",
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
						"phase": "finished", "scores": []int{96, -32, -32, -32},
					},
				})
			}
		case "/api/games/g1/action":
			var a platform.Action
			if err := json.NewDecoder(q.Body).Decode(&a); err != nil {
				t.Errorf("decode action: %v", err)
			}
			recorded = append(recorded, a)
			step++
			jsonOut(w, map[string]bool{"ok": true})
		default:
			t.Errorf("unexpected %s", q.URL.Path)
			w.WriteHeader(404)
		}
	})
	if err := r.SetStrategy(StrategyMath); err != nil {
		t.Fatal(err)
	}
	r.fallback = 20 * time.Millisecond

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stats, err := r.playWithConfig(ctx, "g1", time.Second, platform.Config{BaseScore: 1, Rounds: 8})
	if err != nil {
		t.Fatalf("playWithConfig: %v", err)
	}
	if len(recorded) != 4 {
		t.Fatalf("recorded=%+v want 4 actions", recorded)
	}
	if recorded[0].Action != "chi" || recorded[0].Tile != "3w" || recorded[0].Tiles != [2]string{"1w", "2w"} {
		t.Fatalf("step 0 got %+v, want chi 3w [1w 2w]", recorded[0])
	}
	if recorded[1].Action != "discard" || recorded[1].Tile != "9w" {
		t.Fatalf("step 1 got %+v, want discard 9w", recorded[1])
	}
	if recorded[2].Action != "gang" || recorded[2].Tile != "东" {
		t.Fatalf("step 2 got %+v, want gang 东", recorded[2])
	}
	if recorded[3].Action != "hu" {
		t.Fatalf("step 3 got %+v, want hu", recorded[3])
	}
	if stats.Chi != 1 || stats.Discard != 1 || stats.Gang != 1 || stats.Hu != 1 || !stats.HasScore || stats.Score != 96 || stats.Rank != 1.0 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
}

func TestMathPolicy409RecoveryAndChiLimitGuard(t *testing.T) {
	var mu sync.Mutex
	stage := 0
	var actions []platform.Action

	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		if strings.HasSuffix(q.URL.Path, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch q.URL.Path {
		case "/api/games/g409/state":
			switch stage {
			case 0:
				// Draw phase where solver wants to Hu, but server rejects Hu with 409 on same seq=10.
				// Bot must immediately fall back to discarding drawn_tile "9t".
				jsonOut(w, map[string]any{
					"seq": 10,
					"snapshot": map[string]any{
						"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
						"phase": "draw", "drawn_tile": "9t", "wall_remaining": 50,
						"my_hand":  []string{"1w", "2w", "3w", "4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9t", "9t"},
						"discards": [][]string{{}, {}, {}, {}},
						"melds":    [][]any{{}, {}, {}, {}},
						"scores":   []int{0, 0, 0, 0},
					},
				})
			case 1:
				// Response chi when already at 2 chi melds -> client guard must directly emit pass!
				jsonOut(w, map[string]any{
					"seq": 11,
					"snapshot": map[string]any{
						"seat": 0, "turn": 3, "dealer": 0, "round_no": 1,
						"phase": "response_chi", "responding_seats": []int{0},
						"wall_remaining": 48, "last_discard": "3w",
						"my_hand":  []string{"1w", "2w", "7t", "8t", "9t", "9b", "白"},
						"discards": [][]string{{}, {}, {}, {"3w"}},
						"melds": [][]any{
							{
								map[string]any{"kind": "chi", "tiles": []string{"4w", "5w", "6w"}},
								map[string]any{"kind": "chi", "tiles": []string{"1b", "2b", "3b"}},
							},
							{}, {}, {},
						},
						"scores": []int{0, 0, 0, 0},
					},
				})
			default:
				jsonOut(w, map[string]any{"seq": 12, "finished": true, "status": "finished"})
			}
		case "/api/games/g409/action":
			var a platform.Action
			_ = json.NewDecoder(q.Body).Decode(&a)
			actions = append(actions, a)
			if stage == 0 && a.Action == "hu" {
				w.WriteHeader(409)
				jsonOut(w, map[string]string{"code": "INVALID_ACTION", "message": "cannot hu"})
				return
			}
			stage++
			jsonOut(w, map[string]bool{"ok": true})
		default:
			w.WriteHeader(404)
		}
	})
	if err := r.SetStrategy(StrategyMath); err != nil {
		t.Fatal(err)
	}
	r.fallback = 20 * time.Millisecond

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stats, err := r.playWithConfig(ctx, "g409", time.Second, platform.Config{BaseScore: 1, Rounds: 8})
	if err != nil {
		t.Fatalf("playWithConfig: %v", err)
	}
	if len(actions) != 3 {
		t.Fatalf("actions=%+v want [hu, discard 9t, pass]", actions)
	}
	if actions[0].Action != "hu" || actions[1].Action != "discard" || actions[1].Tile != "9t" || actions[2].Action != "pass" {
		t.Fatalf("unexpected action sequence: %+v", actions)
	}
	if stats.Rejected != 1 || stats.Fallbacks != 1 || stats.Discard != 1 || stats.Pass != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
}

func TestRunMatchesSequentialRoomsAndRetryMatchLimit(t *testing.T) {
	var mu sync.Mutex
	matchCalls := 0
	meCalls := 0
	played := map[string]bool{}
	var logs bytes.Buffer

	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		p := q.URL.Path
		if strings.HasSuffix(p, "/notify") {
			silentStream(w, q)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		switch p {
		case "/api/me":
			meCalls++
			jsonOut(w, map[string]any{"user_id": "u_math", "tournament_id": ""})
		case "/api/match":
			matchCalls++
			switch matchCalls {
			case 1:
				jsonOut(w, map[string]any{"room_id": "room-1", "config": map[string]any{"M": 1, "Rounds": 8, "BaseScore": 1}})
			case 2:
				w.WriteHeader(409)
				jsonOut(w, map[string]string{"code": "MATCH_LIMIT_REACHED", "message": "limit reached"})
			case 3:
				w.WriteHeader(409)
				jsonOut(w, map[string]string{"code": "MATCH_BUSY", "message": "busy"})
			case 4:
				jsonOut(w, map[string]any{"room_id": "room-2", "config": map[string]any{"M": 1, "Rounds": 8, "BaseScore": 1}})
			default:
				t.Errorf("unexpected extra match call %d", matchCalls)
				w.WriteHeader(500)
			}
		case "/api/tournaments/room-1":
			status := "running"
			if played["g-r1"] {
				status = "finished"
			}
			jsonOut(w, map[string]any{
				"kind": "auto", "status": status,
				"config":   map[string]any{"M": 1, "Rounds": 8, "BaseScore": 1},
				"my_games": []map[string]string{{"game_id": "g-r1", "status": status}},
				"ranking": []map[string]any{
					{"user_id": "u_math", "total_score": 48, "place_points": 3, "god_count": 4, "games_played": 1, "rank": 1},
				},
			})
		case "/api/tournaments/room-2":
			status := "running"
			if played["g-r2"] {
				status = "finished"
			}
			jsonOut(w, map[string]any{
				"kind": "auto", "status": status,
				"config":   map[string]any{"M": 1, "Rounds": 8, "BaseScore": 1},
				"my_games": []map[string]string{{"game_id": "g-r2", "status": status}},
				"ranking": []map[string]any{
					{"user_id": "u_math", "total_score": 12, "place_points": 1, "god_count": 2, "games_played": 1, "rank": 2},
				},
			})
		default:
			for _, gid := range []string{"g-r1", "g-r2"} {
				if p == fmt.Sprintf("/api/games/%s/state", gid) {
					if played[gid] {
						jsonOut(w, map[string]any{"seq": 2, "finished": true, "status": "finished"})
					} else {
						jsonOut(w, map[string]any{
							"seq": 1,
							"snapshot": map[string]any{
								"seat": 0, "turn": 0, "dealer": 0, "round_no": 1,
								"phase": "draw", "drawn_tile": "9w", "wall_remaining": 60,
								"my_hand":  []string{"1w", "2w", "3w", "4b", "5b", "6b", "7t", "8t", "9t", "东", "东", "东", "9w", "9w"},
								"discards": [][]string{{}, {}, {}, {}},
								"melds":    [][]any{{}, {}, {}, {}},
								"scores":   []int{0, 0, 0, 0},
							},
						})
					}
					return
				}
				if p == fmt.Sprintf("/api/games/%s/action", gid) {
					played[gid] = true
					jsonOut(w, map[string]bool{"ok": true})
					return
				}
			}
			t.Errorf("unexpected %s", p)
			w.WriteHeader(404)
		}
	})
	r.log = slog.New(slog.NewTextHandler(&logs, nil))
	if err := r.SetStrategy(StrategyMath); err != nil {
		t.Fatal(err)
	}
	r.fallback = 20 * time.Millisecond
	r.roomPoll = 20 * time.Millisecond
	r.roomPause = 10 * time.Millisecond
	r.matchDelay = 10 * time.Millisecond

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := r.RunMatches(ctx, 2); err != nil {
		t.Fatalf("RunMatches(2): %v\nlogs:\n%s", err, logs.String())
	}
	if matchCalls != 4 {
		t.Fatalf("matchCalls=%d want 4 (1 + 2 retries + 1)", matchCalls)
	}
	if !played["g-r1"] || !played["g-r2"] {
		t.Fatalf("played=%v want both g-r1 and g-r2", played)
	}
	out := logs.String()
	if !strings.Contains(out, "match batch completed") || !strings.Contains(out, "completed_rooms=2") || !strings.Contains(out, "total_official_score=60") {
		t.Fatalf("missing batch summary in logs:\n%s", out)
	}
}
