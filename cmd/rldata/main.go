// Command rldata generates Stage-1 offline distillation shards from V8 and
// diverse opponent mixes, serves zero-copy encoded batches over Windows shared
// memory to PyTorch, and analyzes archived live aihangma.com replays.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rldata"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlenv"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlshm"
)

func main() {
	mode := flag.String("mode", "generate", "operation mode: generate | serve-shards | analyze-replays | export-replays | slice-audit")

	// generate flags
	outDir := flag.String("out", "./data/v8_distill", "output shard directory")
	matches := flag.Int("matches", 2000, "total 8-round matches to simulate")
	baseSeed := flag.Uint64("seed", 1000001, "starting match seed")
	workers := flag.Int("workers", 0, "worker goroutines (0 = NumCPU)")
	shardFrames := flag.Int("shard-frames", 250000, "max frames per shard file")
	valRatio := flag.Float64("val-ratio", 0.05, "fraction of matches routed to val_ shards (disjoint seeds)")
	ycbk := flag.Bool("ycbk", false, "enable YouCaiBiKao rule")
	epsExplore := flag.Float64("eps", 0.05, "Boltzmann exploration rate on exploration tables")

	// serve-shards flags
	shardDir := flag.String("dir", "./data/v8_distill", "directory containing .shard files")
	prefix := flag.String("prefix", "train_", "shard filename prefix filter")
	batchSize := flag.Int("batch", 512, "mini-batch size for serve-shards")
	shmName := flag.String("shm-name", "", "optional Windows shared memory tag")
	shuffleSeed := flag.Uint64("shuffle-seed", 42, "RNG seed for shard shuffling")
	actorSchema := flag.Int("schema", 0, "actor feature schema for serve-shards (0 = latest, currently v3)")

	// analyze-replays / export-replays / slice-audit flags
	replayDir := flag.String("replay-dir", "", "directory of official aihangma.com replay JSON files")
	includePlayers := flag.String("include-players", "", "comma-separated player names to include in export-replays (empty = all non-excluded)")
	excludePlayers := flag.String("exclude-players", "hachimitsu", "comma-separated player names to exclude in export-replays")
	quarantinePlayers := flag.String("quarantine-players", "", "comma-separated player names whose entire rooms are excluded in export-replays")
	eraWeights := flag.String("era-weights", "", "semicolon-separated per-player per-dir weights: name=w0:w1:w2;name2=w0:w1:w2")
	splitProfile := flag.String("split-profile", "", "optional replay split profile: v5-strict | v6 (deterministic SHA256 era-stratified + UID quarantine)")
	emitSpec := flag.Bool("emit-specialist-shards", false, "with -split-profile v5-strict, emit 5 specialist shard subdirs (ajin,fan,control,youmiya,field)")
	modelPath := flag.String("model", "", "optional ONNX model path for slice-audit counterfactual evaluation")
	apexPlayers := flag.String("apex-players", "山顶洞猫,璎珑,时夜,清,大肥鱼终结者", "comma-separated apex player names for slice-audit")

	flag.Parse()

	if *workers <= 0 {
		*workers = runtime.NumCPU()
	}

	switch *mode {
	case "generate":
		if err := runGenerate(*outDir, *matches, *baseSeed, *workers, *shardFrames, *valRatio, *ycbk, *epsExplore); err != nil {
			fmt.Fprintf(os.Stderr, "rldata generate failed: %v\n", err)
			os.Exit(1)
		}
	case "serve-shards":
		if err := runServeShards(*shardDir, *prefix, *batchSize, *workers, *shmName, *shuffleSeed, *actorSchema); err != nil {
			fmt.Fprintf(os.Stderr, "rldata serve-shards failed: %v\n", err)
			os.Exit(1)
		}
	case "analyze-replays":
		if strings.TrimSpace(*replayDir) == "" {
			fmt.Fprintln(os.Stderr, "rldata analyze-replays requires -replay-dir")
			os.Exit(2)
		}
		sum, err := rldata.AnalyzeReplayDir(*replayDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "analyze-replays failed: %v\n", err)
			os.Exit(1)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(sum)
	case "export-replays":
		if strings.TrimSpace(*replayDir) == "" {
			fmt.Fprintln(os.Stderr, "rldata export-replays requires -replay-dir")
			os.Exit(2)
		}
		inc := map[string]bool{}
		for _, s := range strings.Split(*includePlayers, ",") {
			if t := strings.TrimSpace(s); t != "" {
				inc[t] = true
			}
		}
		exc := map[string]bool{}
		for _, s := range strings.Split(*excludePlayers, ",") {
			if t := strings.TrimSpace(s); t != "" {
				exc[t] = true
			}
		}
		quar := map[string]bool{}
		for _, s := range strings.Split(*quarantinePlayers, ",") {
			if t := strings.TrimSpace(s); t != "" {
				quar[t] = true
			}
		}
		var dirWeights []map[string]float64
		if ew := strings.TrimSpace(*eraWeights); ew != "" {
			for _, item := range strings.Split(ew, ";") {
				item = strings.TrimSpace(item)
				if item == "" {
					continue
				}
				kv := strings.SplitN(item, "=", 2)
				if len(kv) != 2 {
					continue
				}
				pname := strings.TrimSpace(kv[0])
				parts := strings.Split(strings.TrimSpace(kv[1]), ":")
				for len(dirWeights) < len(parts) {
					dirWeights = append(dirWeights, map[string]float64{})
				}
				for di, ps := range parts {
					if v, err := strconv.ParseFloat(strings.TrimSpace(ps), 64); err == nil {
						dirWeights[di][pname] = v
					}
				}
			}
		}
		st, err := rldata.ExportReplaysToShards(rldata.ReplayExportOptions{
			ReplayDir:            *replayDir,
			OutDir:               *outDir,
			IncludeNames:         inc,
			ExcludeNames:         exc,
			QuarantineNames:      quar,
			PlayerDirWeights:     dirWeights,
			ValRatio:             *valRatio,
			ShardFrames:          *shardFrames,
			SplitProfile:         *splitProfile,
			EmitSpecialistShards: *emitSpec,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "export-replays failed: %v\n", err)
			os.Exit(1)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(st)
	case "slice-audit":
		if strings.TrimSpace(*replayDir) == "" {
			fmt.Fprintln(os.Stderr, "rldata slice-audit requires -replay-dir")
			os.Exit(2)
		}
		apex := map[string]bool{}
		for _, s := range strings.Split(*apexPlayers, ",") {
			if t := strings.TrimSpace(s); t != "" {
				apex[t] = true
			}
		}
		rep, err := rldata.RunSliceAudit(rldata.SliceAuditOptions{
			ReplayDir:   *replayDir,
			ModelPath:   *modelPath,
			ApexPlayers: apex,
			Workers:     *workers,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "slice-audit failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(rep)
	default:
		fmt.Fprintf(os.Stderr, "unknown -mode %q\n", *mode)
		os.Exit(2)
	}
}

type shardWriter struct {
	mu        sync.Mutex
	dir       string
	prefix    string
	maxFrames int
	shardIdx  int
	curFile   *os.File
	curBuf    *bufio.Writer
	curCount  uint64
	total     uint64
	seedStart uint64
}

func newShardWriter(dir, prefix string, maxFrames int, seedStart uint64) *shardWriter {
	return &shardWriter{
		dir:       dir,
		prefix:    prefix,
		maxFrames: max(maxFrames, 1000),
		seedStart: seedStart,
	}
}

func (w *shardWriter) openNext() error {
	if err := w.closeCurrent(); err != nil {
		return err
	}
	name := fmt.Sprintf("%s%04d.shard", w.prefix, w.shardIdx)
	w.shardIdx++
	f, err := os.Create(filepath.Join(w.dir, name))
	if err != nil {
		return err
	}
	w.curFile = f
	w.curBuf = bufio.NewWriterSize(f, 1<<20)
	w.curCount = 0
	if err := rldata.WriteShardHeader(w.curBuf, rldata.ShardHeader{SeedStart: w.seedStart}); err != nil {
		_ = f.Close()
		w.curFile = nil
		return err
	}
	return nil
}

func (w *shardWriter) closeCurrent() error {
	if w.curFile == nil {
		return nil
	}
	if err := w.curBuf.Flush(); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	// Seek back and finalize RecordCount in header.
	if _, err := w.curFile.Seek(0, io.SeekStart); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	if err := rldata.WriteShardHeader(w.curFile, rldata.ShardHeader{
		RecordCount: w.curCount,
		SeedStart:   w.seedStart,
	}); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	err := w.curFile.Close()
	w.curFile = nil
	w.curBuf = nil
	return err
}

func (w *shardWriter) WriteBatch(frames []rldata.RawFrame) error {
	if len(frames) == 0 {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	for i := range frames {
		if w.curFile == nil || int(w.curCount) >= w.maxFrames {
			if err := w.openNext(); err != nil {
				return err
			}
		}
		if _, err := w.curBuf.Write(rldata.FrameBytesView(&frames[i])); err != nil {
			return err
		}
		w.curCount++
		w.total++
	}
	return nil
}

func (w *shardWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.closeCurrent()
}

func runGenerate(outDir string, totalMatches int, baseSeed uint64, workers, shardFrames int, valRatio float64, ycbk bool, epsExplore float64) error {
	if totalMatches < 1 {
		return fmt.Errorf("matches must be >= 1")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}

	// Warm suit & honor LUT once before launching workers.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	valMatches := int(math.Round(float64(totalMatches) * valRatio))
	if totalMatches >= 20 && valMatches < 1 {
		valMatches = 1
	}
	trainMatches := totalMatches - valMatches

	trainWriter := newShardWriter(outDir, "train_", shardFrames, baseSeed)
	valWriter := newShardWriter(outDir, "val_", shardFrames, baseSeed+uint64(trainMatches)*1000003)

	cfg := mathai.DefaultRuleConfig()
	cfg.YouCaiBiKao = ycbk

	start := time.Now()
	jobs := make(chan int, min(totalMatches, workers*8))
	var doneMatches atomic.Int64
	var totalFrames atomic.Int64
	var firstErr atomic.Value

	var wg sync.WaitGroup
	wg.Add(workers)
	for wID := range workers {
		go func(workerID int) {
			defer wg.Done()
			v8 := mathai.NewMathSolver()
			opps := []mathai.Player{
				mathai.NewMathPlayer("v8_opp", mathai.NewMathSolver()),
				benchpreset.NewOppShiye(),
				benchpreset.NewOppYoumiya(),
				benchpreset.NewOppAAA(),
			}
			stdBot := mathai.GreedyShantenBot{}
			rng := rand.New(rand.NewPCG(baseSeed+uint64(workerID)*7919+17, uint64(workerID)^0xdeadbeef12345678))

			for mIdx := range jobs {
				if firstErr.Load() != nil {
					return
				}
				seed := baseSeed + uint64(mIdx)*1000003 + 97
				isVal := mIdx >= trainMatches
				frames := simulateAndCollectMatch(cfg, seed, mIdx, v8, opps, stdBot, rng, epsExplore, isVal)

				var err error
				if isVal {
					err = valWriter.WriteBatch(frames)
				} else {
					err = trainWriter.WriteBatch(frames)
				}
				if err != nil {
					firstErr.CompareAndSwap(nil, err)
					return
				}

				totalFrames.Add(int64(len(frames)))
				done := doneMatches.Add(1)
				if done%200 == 0 || int(done) == totalMatches {
					el := time.Since(start).Seconds()
					fps := float64(totalFrames.Load()) / math.Max(el, 1e-6)
					fmt.Fprintf(os.Stderr, "[rldata] matches=%d/%d frames=%d (%.0f frames/s, %.1fs)\n",
						done, totalMatches, totalFrames.Load(), fps, el)
				}
			}
		}(wID)
	}

	for m := range totalMatches {
		jobs <- m
	}
	close(jobs)
	wg.Wait()

	if err := trainWriter.Close(); err != nil {
		return err
	}
	if err := valWriter.Close(); err != nil {
		return err
	}
	if v := firstErr.Load(); v != nil {
		return v.(error)
	}

	manifest := map[string]any{
		"schema_version": rlfeat.FeatureSchemaVersion,
		"record_bytes":   rldata.RawFrameBytes,
		"total_matches":  totalMatches,
		"train_matches":  trainMatches,
		"val_matches":    valMatches,
		"train_frames":   trainWriter.total,
		"val_frames":     valWriter.total,
		"base_seed":      baseSeed,
		"ycbk":           ycbk,
		"elapsed_sec":    time.Since(start).Seconds(),
	}
	raw, _ := json.MarshalIndent(manifest, "", "  ")
	if err := os.WriteFile(filepath.Join(outDir, "manifest.json"), raw, 0o644); err != nil {
		return err
	}
	fmt.Printf("Done: train_frames=%d val_frames=%d in %.1fs (%s)\n",
		trainWriter.total, valWriter.total, time.Since(start).Seconds(), outDir)
	return nil
}

// simulateAndCollectMatch plays one exact 8-round match, records V8-seat RawFrames
// with exact Oracle hidden state & V8 soft EVs, and backfills exact round/match returns.
func simulateAndCollectMatch(
	cfg mathai.RuleConfig,
	seed uint64,
	mIdx int,
	v8 *mathai.MathSolver,
	opps []mathai.Player,
	stdBot mathai.Player,
	rng *rand.Rand,
	epsExplore float64,
	isVal bool,
) []rldata.RawFrame {
	// Seat mode: 0 = V8 (recorded), 1 = diverse opponent (not recorded), 2 = V8 Boltzmann explore (recorded with exact V8 target)
	var seatMode [4]int
	var seatOpp [4]mathai.Player

	bucket := mIdx % 10
	switch {
	case isVal || bucket < 5:
		// 50% (and 100% of val): V8 x 4 mirror
		seatMode = [4]int{0, 0, 0, 0}
	case bucket < 8:
		// 30%: 2 V8 seats vs 2 diverse opponents
		o1 := opps[(mIdx/10)%len(opps)]
		var o2 mathai.Player
		if (mIdx/10)%6 == 5 {
			o2 = stdBot
		} else {
			o2 = opps[(mIdx/10+2)%len(opps)]
		}
		if (mIdx/10)%2 == 0 {
			seatMode = [4]int{0, 1, 0, 1}
			seatOpp[1] = o1
			seatOpp[3] = o2
		} else {
			seatMode = [4]int{1, 0, 1, 0}
			seatOpp[0] = o1
			seatOpp[2] = o2
		}
	default:
		// 20%: V8 with slight Boltzmann exploration on 2 seats (DAgger-style state coverage, exact V8 labels!)
		seatMode = [4]int{2, 0, 2, 0}
	}

	env := rlenv.NewMatchEnv(cfg, seed)
	out := make([]rldata.RawFrame, 0, 420)
	roundStartIdx := make([]int, 0, cfg.Rounds+1)
	roundDeltas := make([][4]int, 0, cfg.Rounds)
	roundStartIdx = append(roundStartIdx, 0)

	for !env.MatchDone {
		s := env.ActiveSeat()
		v := env.PublicView()
		mode := seatMode[s]

		if mode == 1 {
			act := seatOpp[s].Decide(&v)
			env.Step(act)
		} else {
			ev := v8.DecideWithEV(&v)
			chosenID, ok := rlfeat.ActionToID(&v, ev.Action)
			if ok {
				if rf, err := rldata.PackRawFrame(&v, env.Hands, env.WallCounts, env.ChainCount, &ev, chosenID); err == nil {
					out = append(out, rf)
				}
			}

			execAct := ev.Action
			if mode == 2 && epsExplore > 0 && rng.Float64() < epsExplore {
				execAct = sampleBoltzmannAction(&v, &ev, rng, 2.0)
			}
			env.Step(execAct)
		}

		if env.RoundJustEnded {
			roundDeltas = append(roundDeltas, env.LastRoundDelta)
			roundStartIdx = append(roundStartIdx, len(out))
		}
	}

	// Compute final match ranks (1..4, averaged on ties)
	var ranks [4]float32
	for i := range 4 {
		better, tied := 0, 0
		for j := range 4 {
			if i == j {
				continue
			}
			if env.Scores[j] > env.Scores[i] {
				better++
			} else if env.Scores[j] == env.Scores[i] {
				tied++
			}
		}
		ranks[i] = float32(better+1) + 0.5*float32(tied)
	}

	// Backfill exact round delta and discounted match future return (gamma_round = 0.95).
	normDiv := float32(24 * max(cfg.BaseScore, 1))
	nRounds := len(roundDeltas)
	var futureRet [16][4]float32
	if nRounds <= len(futureRet) {
		for r := nRounds - 1; r >= 0; r-- {
			for s := range 4 {
				rd := float32(roundDeltas[r][s]) / normDiv
				if r+1 < nRounds {
					futureRet[r][s] = rd + 0.95*futureRet[r+1][s]
				} else {
					futureRet[r][s] = rd
				}
			}
		}
		for r := range nRounds {
			lo, hi := roundStartIdx[r], roundStartIdx[r+1]
			for idx := lo; idx < hi; idx++ {
				s := out[idx].Seat
				out[idx].RoundDelta = float32(roundDeltas[r][s]) / normDiv
				out[idx].MatchFutureReturn = futureRet[r][s]
				out[idx].MatchFinalRank = ranks[s]
			}
		}
	}

	return out
}

func sampleBoltzmannAction(v *mathai.GameView, ev *mathai.ActionEVResult, rng *rand.Rand, temp float64) mathai.Action {
	var mask [rlfeat.NumActions]uint8
	rlfeat.EncodeLegalMask(v, mask[:])
	var ids [rlfeat.NumActions]int
	var qs [rlfeat.NumActions]float64
	n := 0
	maxQ := math.Inf(-1)

	add := func(id int, q float64) {
		if mask[id] == 0 || math.IsInf(q, 0) || math.IsNaN(q) {
			return
		}
		ids[n] = id
		qs[n] = q
		if q > maxQ {
			maxQ = q
		}
		n++
	}
	for t := range mathai.NumTileTypes {
		if ev.DiscardSet[t] {
			add(rlfeat.ActIDDiscardBase+t, ev.DiscardEV[t])
		}
	}
	if ev.HuSet {
		add(rlfeat.ActIDHu, ev.HuEV)
	}
	if ev.PassSet {
		add(rlfeat.ActIDPass, ev.PassEV)
	}
	if ev.PengSet {
		add(rlfeat.ActIDPeng, ev.PengEV)
	}
	if ev.MingGangSet {
		add(rlfeat.ActIDMingGang, ev.MingGangEV)
	}
	for c := range 3 {
		if ev.ChiSet[c] {
			add(rlfeat.ActIDChiLow+c, ev.ChiEV[c])
		}
	}
	for t := range mathai.TileBai {
		if ev.SelfGangSet[t] {
			add(rlfeat.ActIDSelfGangBase+int(t), ev.SelfGangEV[t])
		}
	}
	if n <= 1 {
		return ev.Action
	}

	sumW := 0.0
	var ws [rlfeat.NumActions]float64
	for i := range n {
		diff := (qs[i] - maxQ) / temp
		if diff < -20 {
			continue
		}
		w := math.Exp(diff)
		ws[i] = w
		sumW += w
	}
	if sumW <= 0 {
		return ev.Action
	}
	u := rng.Float64() * sumW
	acc := 0.0
	for i := range n {
		acc += ws[i]
		if u <= acc {
			if a, ok := rlfeat.IDToAction(v, ids[i]); ok {
				return a
			}
			break
		}
	}
	return ev.Action
}

// --- Shared-memory batch server for Stage-1 training ---

type batchOffsets struct {
	Tile       int `json:"tile"`
	Seq        int `json:"seq"`
	Glob       int `json:"glob"`
	Mask       int `json:"mask"`
	OTile      int `json:"o_tile"`
	OGlob      int `json:"o_glob"`
	EVDiff     int `json:"ev_diff"`
	Action     int `json:"action"`
	Weight     int `json:"weight"`
	RoundDelta int `json:"round_delta"`
	MatchRet   int `json:"match_ret"`
	MatchRank  int `json:"match_rank"`
	SpecID     int `json:"spec_id"`
	EraID      int `json:"era_id"`
	SlotBytes  int `json:"slot_bytes"`
}

func align64(n int) int { return (n + 63) &^ 63 }

func computeBatchOffsets(B int) batchOffsets {
	off := 0
	alloc := func(sz int) int {
		cur := off
		off = align64(off + sz)
		return cur
	}
	o := batchOffsets{
		Tile:       alloc(B * rlfeat.TileFeatSize * 4),
		Seq:        alloc(B * rlfeat.SeqFeatSize * 4),
		Glob:       alloc(B * rlfeat.GlobalDim * 4),
		Mask:       alloc(B * rlfeat.NumActions),
		OTile:      alloc(B * rlfeat.OracleTileSize * 4),
		OGlob:      alloc(B * rlfeat.OracleGlobalDim * 4),
		EVDiff:     alloc(B * rlfeat.NumActions * 4),
		Action:     alloc(B * 4),
		Weight:     alloc(B * 4),
		RoundDelta: alloc(B * 4),
		MatchRet:   alloc(B * 4),
		MatchRank:  alloc(B * 4),
		SpecID:     alloc(B * 4),
		EraID:      alloc(B * 4),
	}
	o.SlotBytes = off
	return o
}

func loadAllShards(dir, prefix string) ([]rldata.RawFrame, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var paths []string
	for _, ent := range entries {
		if ent.IsDir() {
			continue
		}
		name := ent.Name()
		if strings.HasPrefix(name, prefix) && strings.HasSuffix(name, ".shard") {
			paths = append(paths, filepath.Join(dir, name))
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("no shards matching %s*.shard in %s", prefix, dir)
	}

	var total uint64
	counts := make([]uint64, len(paths))
	for i, p := range paths {
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		h, err := rldata.ReadShardHeader(f)
		_ = f.Close()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		counts[i] = h.RecordCount
		total += h.RecordCount
	}

	all := make([]rldata.RawFrame, total)
	pos := uint64(0)
	for i, p := range paths {
		if counts[i] == 0 {
			continue
		}
		f, err := os.Open(p)
		if err != nil {
			return nil, err
		}
		if _, err := rldata.ReadShardHeader(f); err != nil {
			_ = f.Close()
			return nil, err
		}
		dstSlice := all[pos : pos+counts[i]]
		br := bufio.NewReaderSize(f, 4<<20)
		for k := range dstSlice {
			if _, err := io.ReadFull(br, rldata.FrameBytesView(&dstSlice[k])); err != nil {
				_ = f.Close()
				return nil, fmt.Errorf("%s rec %d: %w", p, k, err)
			}
		}
		_ = f.Close()
		pos += counts[i]
	}
	return all, nil
}

func runServeShards(dir, prefix string, batchSize, workers int, shmName string, shuffleSeed uint64, actorSchema int) error {
	if actorSchema <= 0 {
		actorSchema = rlfeat.FeatureSchemaVersion
	}
	if actorSchema != rlfeat.FeatureSchemaVersion {
		return fmt.Errorf("serve-shards: unsupported -schema=%d (supported: %d)", actorSchema, rlfeat.FeatureSchemaVersion)
	}
	frames, err := loadAllShards(dir, prefix)
	if err != nil {
		return err
	}
	nFrames := len(frames)
	if nFrames == 0 {
		return fmt.Errorf("zero frames loaded")
	}

	// Warm suit LUT once.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	if shmName == "" {
		shmName = fmt.Sprintf("Local\\hachimitsu_rldata_%d_%s", os.Getpid(), strings.TrimSuffix(prefix, "_"))
	}
	offs := computeBatchOffsets(batchSize)
	const numSlots = 2
	totalBytes := offs.SlotBytes * numSlots

	reg, err := rlshm.Create(shmName, totalBytes)
	if err != nil {
		return err
	}
	defer reg.Close()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port

	readyMsg, _ := json.Marshal(map[string]any{
		"ready":        true,
		"port":         port,
		"shm":          reg.Name(),
		"bytes":        totalBytes,
		"slots":        numSlots,
		"total_frames": nFrames,
		"batch":        batchSize,
		"offsets":      offs,
	})
	fmt.Println(string(readyMsg))

	conn, err := ln.Accept()
	if err != nil {
		return err
	}
	defer conn.Close()
	if tc, ok := conn.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
	}

	perm := make([]int, nFrames)
	for i := range nFrames {
		perm[i] = i
	}
	rng := rand.New(rand.NewPCG(shuffleSeed, shuffleSeed^0x517cc1b727220a95))
	shuffle := func() {
		rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
	}
	if strings.HasPrefix(prefix, "train") {
		shuffle()
	}

	cursor := 0
	encodeSlot := func(slot, count int, indices []int) {
		base := slot * offs.SlotBytes
		tileAll := reg.Float32(base+offs.Tile, batchSize*rlfeat.TileFeatSize)
		seqAll := reg.Int32(base+offs.Seq, batchSize*rlfeat.SeqFeatSize)
		globAll := reg.Float32(base+offs.Glob, batchSize*rlfeat.GlobalDim)
		maskAll := reg.Uint8(base+offs.Mask, batchSize*rlfeat.NumActions)
		oTileAll := reg.Float32(base+offs.OTile, batchSize*rlfeat.OracleTileSize)
		oGlobAll := reg.Float32(base+offs.OGlob, batchSize*rlfeat.OracleGlobalDim)
		evAll := reg.Float32(base+offs.EVDiff, batchSize*rlfeat.NumActions)
		actAll := reg.Int32(base+offs.Action, batchSize)
		wAll := reg.Float32(base+offs.Weight, batchSize)
		rdAll := reg.Float32(base+offs.RoundDelta, batchSize)
		mrAll := reg.Float32(base+offs.MatchRet, batchSize)
		rkAll := reg.Float32(base+offs.MatchRank, batchSize)
		specAll := reg.Int32(base+offs.SpecID, batchSize)
		eraAll := reg.Int32(base+offs.EraID, batchSize)

		nw := min(workers, max(1, count))
		var wg sync.WaitGroup
		wg.Add(nw)
		chunk := (count + nw - 1) / nw
		for w := range nw {
			lo := w * chunk
			hi := min(lo+chunk, count)
			if lo >= hi {
				wg.Done()
				continue
			}
			go func(start, end int) {
				defer wg.Done()
				for i := start; i < end; i++ {
					rf := &frames[indices[i]]
					rldata.EncodeRawFrame(
						rf,
						tileAll[i*rlfeat.TileFeatSize:(i+1)*rlfeat.TileFeatSize],
						seqAll[i*rlfeat.SeqFeatSize:(i+1)*rlfeat.SeqFeatSize],
						globAll[i*rlfeat.GlobalDim:(i+1)*rlfeat.GlobalDim],
						maskAll[i*rlfeat.NumActions:(i+1)*rlfeat.NumActions],
						oTileAll[i*rlfeat.OracleTileSize:(i+1)*rlfeat.OracleTileSize],
						oGlobAll[i*rlfeat.OracleGlobalDim:(i+1)*rlfeat.OracleGlobalDim],
						evAll[i*rlfeat.NumActions:(i+1)*rlfeat.NumActions],
					)
					actAll[i] = int32(rf.ChosenAction)
					wAll[i] = float32(rf.PhaseWeight) / 10.0
					rdAll[i] = rf.RoundDelta
					mrAll[i] = rf.MatchFutureReturn
					rkAll[i] = rf.MatchFinalRank
					specAll[i] = int32(rf.Pad0[0])
					eraAll[i] = int32(rf.Pad0[1])
				}
			}(lo, hi)
		}
		wg.Wait()
	}

	rd := bufio.NewReader(conn)
	wr := bufio.NewWriter(conn)
	idxBuf := make([]int, batchSize)
	curSlot := 0

	for {
		line, err := rd.ReadString('\n')
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		cmd := strings.TrimSpace(line)
		switch cmd {
		case "QUIT":
			_, _ = wr.WriteString("BYE\n")
			_ = wr.Flush()
			return nil
		case "RESET":
			cursor = 0
			if strings.HasPrefix(prefix, "train") {
				shuffle()
			}
			_, _ = fmt.Fprintf(wr, "OK %d\n", nFrames)
			_ = wr.Flush()
		case "NEXT":
			if cursor >= nFrames {
				_, _ = wr.WriteString("EOF\n")
				_ = wr.Flush()
				continue
			}
			cnt := min(batchSize, nFrames-cursor)
			copy(idxBuf[:cnt], perm[cursor:cursor+cnt])
			cursor += cnt
			encodeSlot(curSlot, cnt, idxBuf[:cnt])
			_, _ = fmt.Fprintf(wr, "OK %d %d\n", curSlot, cnt)
			_ = wr.Flush()
			curSlot ^= 1
		default:
			_, _ = wr.WriteString("ERR unknown\n")
			_ = wr.Flush()
		}
	}
}
