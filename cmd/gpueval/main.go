// Command gpueval is a high-throughput GPU-batched 10-table duplicate-room
// evaluator for RL v6 (Stage 1 2x2 factorial transplantation & Stage 2 GPU
// screening ladder) over zero-copy Windows shared memory.
//
// Preserves exact 10-table room grouping, 4-seat duplicate rotation with
// deterministic per-table seat shuffling (identical to cmd/mathbench/rl_eval.go),
// common exogenous wall/deal & lineup randomness across compared policies,
// public-only opponent AnGang masking, and genuine branch-specific 8-round
// dealer progression.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlenv"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlshm"
)

type shmOffsets struct {
	Actions    int `json:"actions"`
	Tile       int `json:"tile"`
	Seq        int `json:"seq"`
	Glob       int `json:"glob"`
	Mask       int `json:"mask"`
	PolicySlot int `json:"policy_slot"`
	Active     int `json:"active"`
	TotalBytes int `json:"total_bytes"`
}

func align64(n int) int { return (n + 63) &^ 63 }

func computeOffsets(N, tc, gd int) shmOffsets {
	off := 0
	alloc := func(sz int) int {
		cur := off
		off = align64(off + sz)
		return cur
	}
	o := shmOffsets{
		Actions:    alloc(N * 4),
		Tile:       alloc(N * tc * rlfeat.NumTiles * 4),
		Seq:        alloc(N * rlfeat.SeqFeatSize * 4),
		Glob:       alloc(N * gd * 4),
		Mask:       alloc(N * rlfeat.NumActions),
		PolicySlot: alloc(N * 4),
		Active:     alloc(N),
	}
	o.TotalBytes = off
	return o
}

var oppPerms6 = [6][3]int{
	{1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2}, {3, 2, 1},
}

// Exact match to cmd/mathbench/rl_eval.go:tableSeatSchedule.
func tableSeatSchedule(baseSeed uint64, sIdx, lane int) (seatOf [4]int) {
	x := baseSeed ^ (uint64(sIdx) * 0x9e3779b97f4a7c15) ^ 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x = x ^ (x >> 31)
	oppOrd := oppPerms6[x%6]
	candShift := int((x >> 8) & 3)
	candSeat := (lane + candShift) & 3
	seatOf[0] = candSeat
	for k := range 3 {
		seatOf[oppOrd[k]] = (candSeat + k + 1) & 3
	}
	return seatOf
}

// Uniformly sample 3 distinct eligible LiveV6 specialist IDs in 1..17 (excludes 0 & eval_only 20..22).
func sampleUniformTrio(baseSeed uint64, blockIdx int, lineupMode string) [3]int32 {
	rng := rand.New(rand.NewPCG(baseSeed^0x517cc1b727220a95, uint64(blockIdx)*0x9e3779b97f4a7c15+1))
	if lineupMode == "heldout_comp" {
		// Disjoint fixed-style stress trios across all 17 eligible training specialists (no eval_only).
		// Mixes high-pressure pairs with less common partners for Stage 2 generalization screening.
		pool := [17]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
		// Ensure at least one of {1..6} and one of {7..17}
		a := pool[rng.IntN(6)]
		b := pool[6+rng.IntN(11)]
		var c int32
		for {
			c = pool[rng.IntN(17)]
			if c != a && c != b {
				break
			}
		}
		tri := [3]int32{a, b, c}
		rng.Shuffle(3, func(i, j int) { tri[i], tri[j] = tri[j], tri[i] })
		return tri
	}
	var pool [17]int32
	for i := range 17 {
		pool[i] = int32(i + 1)
	}
	for i := range 3 {
		j := i + rng.IntN(17-i)
		pool[i], pool[j] = pool[j], pool[i]
	}
	return [3]int32{pool[0], pool[1], pool[2]}
}

type envSlot struct {
	env      *rlenv.MatchEnv
	jobID    int
	active   bool
	seatOf   [4]int   // playerID (0=cand, 1..3=opp) -> absSeat
	slotSeat [4]int32 // absSeat -> policy_slot (0=cand, 1..17=LiveV6 spec_id)
}

func main() {
	numEnvs := flag.Int("envs", 2048, "parallel GPU-batched match slots")
	workers := flag.Int("workers", 16, "Go worker goroutines")
	roomBlocks := flag.Int("room-blocks", 4800, "number of 10-table x 4-lane duplicate room blocks (matches = 40 * room-blocks)")
	seed := flag.Uint64("seed", 20278001, "exogenous base RNG seed")
	schemaVer := flag.Int("schema", rlfeat.FeatureSchemaVersion, "candidate feature schema (currently v3)")
	lineupMode := flag.String("lineup", "uniform", "opponent lineup mode: uniform | heldout_comp")
	outPath := flag.String("out", "", "output binary path for int32[G, 4, 10, 4] player match scores")
	flag.Parse()

	if *outPath == "" {
		fmt.Fprintln(os.Stderr, "[gpueval] -out is required")
		os.Exit(1)
	}
	if *schemaVer != rlfeat.FeatureSchemaVersion {
		fmt.Fprintf(os.Stderr, "[gpueval] unsupported -schema=%d (supported: %d)\n", *schemaVer, rlfeat.FeatureSchemaVersion)
		os.Exit(1)
	}

	N := *numEnvs
	G := *roomBlocks
	totalMatches := G * 40
	if N > totalMatches {
		N = totalMatches
	}
	nw := *workers
	if nw <= 0 {
		nw = max(2, runtime.NumCPU()-2)
	}

	tc := rlfeat.TileChannels
	gd := rlfeat.GlobalDim
	tileSize := tc * rlfeat.NumTiles

	// Warm suit LUT once across cores.
	_ = mathai.ExportPackedSuitTable()

	shmName := fmt.Sprintf("Local\\hachimitsu_gpueval_%d", os.Getpid())
	offs := computeOffsets(N, tc, gd)
	reg, err := rlshm.Create(shmName, offs.TotalBytes)
	if err != nil {
		fmt.Fprintf(os.Stderr, "[gpueval] shm create failed: %v\n", err)
		os.Exit(1)
	}
	defer reg.Close()

	actionsBuf := reg.Int32(offs.Actions, N)
	tileBuf := reg.Float32(offs.Tile, N*tileSize)
	seqBuf := reg.Int32(offs.Seq, N*rlfeat.SeqFeatSize)
	globBuf := reg.Float32(offs.Glob, N*gd)
	maskBuf := reg.Uint8(offs.Mask, N*rlfeat.NumActions)
	slotBuf := reg.Int32(offs.PolicySlot, N)
	activeBuf := reg.Uint8(offs.Active, N)

	// Precompute opponent triples for all G room blocks (strictly exogenous!).
	blockOpps := make([][3]int32, G)
	for g := range G {
		blockOpps[g] = sampleUniformTrio(*seed, g, *lineupMode)
	}

	// Results: int32[G, 4, 10, 4] (room_block g, lane 0..3, table 0..9, player 0=cand..3=opp3)
	results := make([]int32, G*4*10*4)
	cfg := mathai.DefaultRuleConfig()

	slots := make([]envSlot, N)
	for e := range N {
		slots[e].env = rlenv.NewMatchEnv(cfg, *seed+uint64(e)+1)
	}

	var nextJob atomic.Int64
	var doneMatches atomic.Int64
	var doneRounds atomic.Int64
	var illegalActs atomic.Int64

	encodeSlot := func(e int) {
		sl := &slots[e]
		if !sl.active {
			activeBuf[e] = 0
			slotBuf[e] = -1
			return
		}
		v := sl.env.PublicView()
		pSlot := sl.slotSeat[v.Seat]
		slotBuf[e] = pSlot
		activeBuf[e] = 1
		tSl := tileBuf[e*tileSize : (e+1)*tileSize]
		qSl := seqBuf[e*rlfeat.SeqFeatSize : (e+1)*rlfeat.SeqFeatSize]
		gSl := globBuf[e*gd : (e+1)*gd]
		mSl := maskBuf[e*rlfeat.NumActions : (e+1)*rlfeat.NumActions]
		rlfeat.EncodeActor(&v, tSl, qSl, gSl, mSl)
	}

	loadNextJob := func(e int) {
		j := int(nextJob.Add(1) - 1)
		sl := &slots[e]
		if j >= totalMatches {
			sl.active = false
			activeBuf[e] = 0
			slotBuf[e] = -1
			return
		}
		// Layout: j = (g*4 + lane)*10 + t -> tables within a room finish together!
		t := j % 10
		rem := j / 10
		lane := rem % 4
		g := rem / 4

		dealSeed := *seed + uint64(g*10+t)*1000003 + 97
		seatOf := tableSeatSchedule(*seed, g*10+t, lane)
		opps := blockOpps[g]
		sl.jobID = j
		sl.seatOf = seatOf
		sl.slotSeat[seatOf[0]] = 0
		sl.slotSeat[seatOf[1]] = opps[0]
		sl.slotSeat[seatOf[2]] = opps[1]
		sl.slotSeat[seatOf[3]] = opps[2]
		sl.env.Reset(dealSeed)
		sl.active = true
		encodeSlot(e)
	}

	runParallel := func(fn func(e int)) {
		var wg sync.WaitGroup
		chunk := (N + nw - 1) / nw
		for w := range nw {
			lo := w * chunk
			hi := min(N, lo+chunk)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func(a, b int) {
				defer wg.Done()
				for e := a; e < b; e++ {
					fn(e)
				}
			}(lo, hi)
		}
		wg.Wait()
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fmt.Fprintf(os.Stderr, "[gpueval] tcp listen failed: %v\n", err)
		os.Exit(1)
	}
	defer ln.Close()

	info := map[string]any{
		"port":          ln.Addr().(*net.TCPAddr).Port,
		"shm":           reg.Name(),
		"bytes":         offs.TotalBytes,
		"offsets":       offs,
		"envs":          N,
		"tc":            tc,
		"gd":            gd,
		"room_blocks":   G,
		"total_matches": totalMatches,
	}
	ib, _ := json.Marshal(info)
	fmt.Println(string(ib))

	conn, err := ln.Accept()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[gpueval] tcp accept failed: %v\n", err)
		os.Exit(1)
	}
	defer conn.Close()

	rd := bufio.NewReader(conn)
	wr := bufio.NewWriter(conn)
	t0 := time.Now()

	for {
		line, err := rd.ReadString('\n')
		if err != nil {
			if err != io.EOF {
				fmt.Fprintf(os.Stderr, "[gpueval] read err: %v\n", err)
			}
			break
		}
		cmd := strings.TrimSpace(line)
		switch cmd {
		case "START":
			t0 = time.Now()
			runParallel(func(e int) {
				loadNextJob(e)
			})
			fmt.Fprintf(wr, "OK EVAL 0 %d\n", totalMatches)
			wr.Flush()

		case "STEP":
			runParallel(func(e int) {
				sl := &slots[e]
				if !sl.active {
					return
				}
				v := sl.env.PublicView()
				act, ok := rlfeat.IDToAction(&v, int(actionsBuf[e]))
				if !ok {
					illegalActs.Add(1)
					act = mathai.Action{Kind: mathai.ActPass}
				}
				sl.env.Step(act)
				if sl.env.RoundJustEnded {
					doneRounds.Add(1)
				}
				if sl.env.MatchDone {
					base := sl.jobID * 4
					for p := range 4 {
						results[base+p] = int32(sl.env.Scores[sl.seatOf[p]])
					}
					doneMatches.Add(1)
					loadNextJob(e)
				} else {
					encodeSlot(e)
				}
			})
			dm := int(doneMatches.Load())
			if dm >= totalMatches {
				// Write binary output file
				if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
					fmt.Fprintf(os.Stderr, "[gpueval] mkdir failed: %v\n", err)
					os.Exit(1)
				}
				f, err := os.Create(*outPath)
				if err != nil {
					fmt.Fprintf(os.Stderr, "[gpueval] create out failed: %v\n", err)
					os.Exit(1)
				}
				bw := bufio.NewWriterSize(f, 1<<20)
				bw.Write([]byte("HMGEVL01"))
				binary.Write(bw, binary.LittleEndian, uint32(G))
				binary.Write(bw, binary.LittleEndian, uint32(*schemaVer))
				binary.Write(bw, binary.LittleEndian, uint64(*seed))
				binary.Write(bw, binary.LittleEndian, uint64(doneRounds.Load()))
				binary.Write(bw, binary.LittleEndian, results)
				bw.Flush()
				f.Close()

				el := time.Since(t0).Seconds()
				fmt.Fprintf(os.Stderr, "[gpueval] DONE %d matches (%d rounds, illegal=%d) in %.1fs (%.0f rounds/s) -> %s\n",
					totalMatches, doneRounds.Load(), illegalActs.Load(), el, float64(doneRounds.Load())/max(el, 1e-6), *outPath)
				fmt.Fprintf(wr, "DONE %d %d\n", totalMatches, doneRounds.Load())
				wr.Flush()
			} else {
				fmt.Fprintf(wr, "OK EVAL %d %d\n", dm, totalMatches)
				wr.Flush()
			}

		case "QUIT":
			fmt.Fprintln(wr, "BYE")
			wr.Flush()
			return
		default:
			fmt.Fprintf(wr, "ERR unknown cmd %s\n", cmd)
			wr.Flush()
		}
	}
}
