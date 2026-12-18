// Command rlenv serves N parallel Hangzhou Mahjong environments over zero-copy
// Windows named shared memory for Stage-2 PyTorch PPO self-play + league RL.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"runtime"
	"strings"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlenv"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlshm"
)

type envOffsets struct {
	Actions           int `json:"actions"`
	Tile              int `json:"tile"`
	Seq               int `json:"seq"`
	Glob              int `json:"glob"`
	Mask              int `json:"mask"`
	OTile             int `json:"o_tile"`
	OGlob             int `json:"o_glob"`
	ActiveSeat        int `json:"active_seat"`
	PolicySlot        int `json:"policy_slot"`
	RoundNo           int `json:"round_no"`
	Category          int `json:"category"`
	RoundDone         int `json:"round_done"`
	MatchDone         int `json:"match_done"`
	RoundDelta        int `json:"round_delta"`
	MatchScores       int `json:"match_scores"`
	LearnerSeats      int `json:"learner_seats"`
	EnvActive         int `json:"env_active"`
	EventCount        int `json:"event_count"`
	EventRoundNo      int `json:"event_round_no"`
	EventDealerBefore int `json:"event_dealer_before"`
	EventNextDealer   int `json:"event_next_dealer"`
	EventMatchEnd     int `json:"event_match_end"`
	EventDelta        int `json:"event_delta"`
	TotalBytes        int `json:"total_bytes"`
}

func align64(n int) int { return (n + 63) &^ 63 }

func computeEnvOffsets(N int) envOffsets {
	off := 0
	alloc := func(sz int) int {
		cur := off
		off = align64(off + sz)
		return cur
	}
	K := rlenv.MaxRoundEventsPerStep
	o := envOffsets{
		Actions:           alloc(N * 4),
		Tile:              alloc(N * rlfeat.TileFeatSize * 4),
		Seq:               alloc(N * rlfeat.SeqFeatSize * 4),
		Glob:              alloc(N * rlfeat.GlobalDim * 4),
		Mask:              alloc(N * rlfeat.NumActions),
		OTile:             alloc(N * rlfeat.OracleTileSize * 4),
		OGlob:             alloc(N * rlfeat.OracleGlobalDim * 4),
		ActiveSeat:        alloc(N * 4),
		PolicySlot:        alloc(N * 4),
		RoundNo:           alloc(N * 4),
		Category:          alloc(N * 4),
		RoundDone:         alloc(N),
		MatchDone:         alloc(N),
		RoundDelta:        alloc(N * 4 * 4),
		MatchScores:       alloc(N * 4 * 4),
		LearnerSeats:      alloc(N * 4),
		EnvActive:         alloc(N),
		EventCount:        alloc(N),
		EventRoundNo:      alloc(N * K),
		EventDealerBefore: alloc(N * K),
		EventNextDealer:   alloc(N * K),
		EventMatchEnd:     alloc(N * K),
		EventDelta:        alloc(N * K * 4 * 4),
	}
	o.TotalBytes = off
	return o
}

func main() {
	numEnvs := flag.Int("envs", 512, "number of parallel 8-round matches")
	workers := flag.Int("workers", 0, "worker goroutines (0 = NumCPU-2, min 2)")
	seed := flag.Uint64("seed", 5000001, "base RNG seed (disjoint from Stage-1 and eval seeds)")
	ycbk := flag.Bool("ycbk", false, "enable YouCaiBiKao rule")
	shmName := flag.String("shm-name", "", "optional Windows shared memory name")
	pureSelfPlay := flag.Bool("pure-selfplay", false, "if true, all envs use 4-seat self-play (fast smoke/debug)")
	league := flag.String("league", "v1", "league preset: v1 | v2 | v3 | v4 | v5 | v6 | v6-live (v6-live = 100% 1v3 LiveV6)")
	completeMatch := flag.Bool("complete-match", false, "if true, envs pause at MatchDone until RESET (complete-match rollouts, zero trajectory truncation)")
	flag.Parse()

	nw := *workers
	if nw <= 0 {
		nw = max(2, runtime.NumCPU()-2)
	}
	if *shmName == "" {
		*shmName = fmt.Sprintf("Local\\hachimitsu_rlenv_%d", os.Getpid())
	}

	N := *numEnvs
	offs := computeEnvOffsets(N)
	reg, err := rlshm.Create(*shmName, offs.TotalBytes)
	if err != nil {
		fmt.Fprintf(os.Stderr, "rlenv shm create failed: %v\n", err)
		os.Exit(1)
	}
	defer reg.Close()

	K := rlenv.MaxRoundEventsPerStep
	actionsBuf := reg.Int32(offs.Actions, N)
	stepBuf := &rlenv.StepBuffers{
		Tile:              reg.Float32(offs.Tile, N*rlfeat.TileFeatSize),
		Seq:               reg.Int32(offs.Seq, N*rlfeat.SeqFeatSize),
		Glob:              reg.Float32(offs.Glob, N*rlfeat.GlobalDim),
		Mask:              reg.Uint8(offs.Mask, N*rlfeat.NumActions),
		OTile:             reg.Float32(offs.OTile, N*rlfeat.OracleTileSize),
		OGlob:             reg.Float32(offs.OGlob, N*rlfeat.OracleGlobalDim),
		ActiveSeat:        reg.Int32(offs.ActiveSeat, N),
		PolicySlot:        reg.Int32(offs.PolicySlot, N),
		RoundNo:           reg.Int32(offs.RoundNo, N),
		Category:          reg.Int32(offs.Category, N),
		RoundDone:         reg.Uint8(offs.RoundDone, N),
		MatchDone:         reg.Uint8(offs.MatchDone, N),
		RoundDelta:        reg.Float32(offs.RoundDelta, N*4),
		MatchScores:       reg.Float32(offs.MatchScores, N*4),
		LearnerSeats:      reg.Uint8(offs.LearnerSeats, N*4),
		EnvActive:         reg.Uint8(offs.EnvActive, N),
		EventCount:        reg.Uint8(offs.EventCount, N),
		EventRoundNo:      reg.Uint8(offs.EventRoundNo, N*K),
		EventDealerBefore: reg.Uint8(offs.EventDealerBefore, N*K),
		EventNextDealer:   reg.Uint8(offs.EventNextDealer, N*K),
		EventMatchEnd:     reg.Uint8(offs.EventMatchEnd, N*K),
		EventDelta:        reg.Float32(offs.EventDelta, N*K*4),
	}

	cfg := mathai.DefaultRuleConfig()
	cfg.YouCaiBiKao = *ycbk

	var tables []rlenv.EnvTableConfig
	if *pureSelfPlay {
		tables = make([]rlenv.EnvTableConfig, N)
		for i := range N {
			tables[i] = rlenv.EnvTableConfig{
				Seats:    [4]int32{rlenv.SlotLearner, rlenv.SlotLearner, rlenv.SlotLearner, rlenv.SlotLearner},
				Category: 0,
			}
		}
	} else if *league == "v6-live" {
		tables = rlenv.DefaultLeagueConfigV6Live(N)
	} else if *league == "v6" {
		tables = rlenv.DefaultLeagueConfigV6(N)
	} else if *league == "v5" {
		tables = rlenv.DefaultLeagueConfigV5(N)
	} else if *league == "v4" {
		tables = rlenv.DefaultLeagueConfigV4(N)
	} else if *league == "v3" {
		tables = rlenv.DefaultLeagueConfigV3(N)
	} else if *league == "v2" {
		tables = rlenv.DefaultLeagueConfigV2(N)
	} else {
		tables = rlenv.DefaultLeagueConfig(N)
	}

	// Pre-populate the 1.95M suit deficit LUT across all cores once (~0.8s) so
	// iteration 1 never stalls on lazy cache misses.
	_ = mathai.ExportPackedSuitTable()

	ve := rlenv.NewVecEnv(N, nw, cfg, *seed, tables)
	ve.CompleteMatch = *completeMatch

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintf(os.Stderr, "rlenv listen failed: %v\n", err)
		os.Exit(1)
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port

	ready, _ := json.Marshal(map[string]any{
		"ready":            true,
		"port":             port,
		"shm":              reg.Name(),
		"bytes":            offs.TotalBytes,
		"envs":             N,
		"max_round_events": rlenv.MaxRoundEventsPerStep,
		"offsets":          offs,
	})
	fmt.Println(string(ready))

	conn, err := ln.Accept()
	if err != nil {
		fmt.Fprintf(os.Stderr, "rlenv accept failed: %v\n", err)
		os.Exit(1)
	}
	defer conn.Close()
	if tc, ok := conn.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}

	rd := bufio.NewReader(conn)
	wr := bufio.NewWriter(conn)

	for {
		line, err := rd.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				return
			}
			fmt.Fprintf(os.Stderr, "rlenv read err: %v\n", err)
			return
		}
		cmd := strings.TrimSpace(line)
		switch cmd {
		case "QUIT":
			_, _ = wr.WriteString("BYE\n")
			_ = wr.Flush()
			return
		case "RESET":
			ve.ResetAll(stepBuf)
			_, _ = wr.WriteString("OK\n")
			_ = wr.Flush()
		case "STEP":
			ve.StepAll(actionsBuf, stepBuf)
			_, _ = wr.WriteString("OK\n")
			_ = wr.Flush()
		default:
			_, _ = wr.WriteString("ERR unknown\n")
			_ = wr.Flush()
		}
	}
}
