package rldata

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

// ReplayExportOptions configures converting archived open-hand aihangma.com
// replay JSON files into standard .shard (RawFrame) files for behavioral cloning
// of top live opponents (e.g. LiveTopBC / LiveV4ApexFanBC / LiveV4ApexCtrlBC).
type ReplayExportOptions struct {
	ReplayDir        string
	OutDir           string
	IncludeNames     map[string]bool      // if non-empty, only export frames for these player names
	ExcludeNames     map[string]bool      // player names to exclude (e.g. "hachimitsu")
	QuarantineNames  map[string]bool      // if ANY seat in a replay matches, skip the entire table/room
	PlayerDirWeights []map[string]float64 // optional per-dir (comma-split ReplayDir index) player weight multipliers (0 skips frame)
	ValRatio             float64              // fraction of rooms routed to val_ shards (strict room-level split)
	ShardFrames          int                  // max frames per shard file (default 250000)
	GammaRound           float64              // inter-round discount for MatchFutureReturn (default 0.95)
	SplitProfile         string               // "" (legacy FNV) | "v5-strict" | "v6-strict" (239/35/15/8 + target-label holdouts)
	EmitSpecialistShards bool                 // when SplitProfile=="v5-strict", also emit 5 specialist subdirs
}

// ReplayExportStats summarizes exported live replay frames and integrity checks.
type ReplayExportStats struct {
	Files            int            `json:"files"`
	UniqueRooms      int            `json:"unique_rooms"`
	RoomsQuarantined int            `json:"rooms_quarantined"`
	RoomsTrain       int            `json:"rooms_train"`
	RoomsVal         int            `json:"rooms_val"`
	RoomsFuture      int            `json:"rooms_future,omitempty"`
	RoomsUIDHoldout  int            `json:"rooms_uid_holdout,omitempty"`
	Rounds           int            `json:"rounds"`
	SkippedMalformed int            `json:"skipped_malformed"`
	TrainFrames      int            `json:"train_frames"`
	ValFrames        int            `json:"val_frames"`
	FutureFrames     int            `json:"future_frames,omitempty"`
	UIDHoldoutFrames int            `json:"uid_holdout_frames,omitempty"`
	DrawFrames       int            `json:"draw_frames"`
	PengFrames       int            `json:"peng_frames"`
	ChiFrames        int            `json:"chi_frames"`
	GangFrames       int            `json:"gang_frames"`
	HuFrames         int            `json:"hu_frames"`
	SkippedTimeout   int            `json:"skipped_timeout"`
	SkippedInvalid   int            `json:"skipped_invalid"`
	ByPlayer         map[string]int `json:"by_player"`
	SpecialistFrames map[string]int `json:"specialist_frames,omitempty"`
}

type replayDocFull struct {
	GameID string `json:"game_id"`
	RoomID string `json:"room_id"`
	Seats  []struct {
		Name   string `json:"name"`
		UserID string `json:"user_id"`
	} `json:"seats"`
	Blocks []struct {
		RoundNo    int        `json:"round_no"`
		Dealer     int        `json:"dealer"`
		StartHands [][]string `json:"start_hands"`
		Events     []replayEv `json:"events"`
	} `json:"blocks"`
}

type replayEv struct {
	Seq  int64           `json:"seq"`
	Type string          `json:"type"`
	Seat int             `json:"seat"`
	Tile string          `json:"tile"`
	TS   *float64        `json:"ts,omitempty"`
	Data json.RawMessage `json:"data"`
}

type simpleShardWriter struct {
	dir       string
	prefix    string
	maxFrames int
	shardIdx  int
	curFile   *os.File
	curBuf    *bufio.Writer
	curCount  uint64
	total     int
}

func newSimpleShardWriter(dir, prefix string, maxFrames int) *simpleShardWriter {
	if maxFrames < 1000 {
		maxFrames = 250000
	}
	return &simpleShardWriter{dir: dir, prefix: prefix, maxFrames: maxFrames}
}

func (w *simpleShardWriter) openNext() error {
	if err := w.Close(); err != nil {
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
	if err := WriteShardHeader(w.curBuf, ShardHeader{}); err != nil {
		_ = f.Close()
		w.curFile = nil
		return err
	}
	return nil
}

func (w *simpleShardWriter) Close() error {
	if w.curFile == nil {
		return nil
	}
	if err := w.curBuf.Flush(); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	if _, err := w.curFile.Seek(0, io.SeekStart); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	if err := WriteShardHeader(w.curFile, ShardHeader{RecordCount: w.curCount}); err != nil {
		_ = w.curFile.Close()
		w.curFile = nil
		return err
	}
	err := w.curFile.Close()
	w.curFile = nil
	w.curBuf = nil
	return err
}

func (w *simpleShardWriter) WriteBatch(frames []RawFrame) error {
	for i := range frames {
		if w.curFile == nil || int(w.curCount) >= w.maxFrames {
			if err := w.openNext(); err != nil {
				return err
			}
		}
		if _, err := w.curBuf.Write(FrameBytesView(&frames[i])); err != nil {
			return err
		}
		w.curCount++
		w.total++
	}
	return nil
}

func roomIsVal(roomID string, valRatio float64) bool {
	if valRatio <= 0 {
		return false
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(roomID))
	frac := float64(h.Sum32()%10000) / 10000.0
	return frac < valRatio
}

// ExportReplaysToShards parses every open-hand replay JSON in opts.ReplayDir,
// reconstructs all 4 hands + remaining wall + exact Hangzhou Mahjong game views,
// verifies action legality against rlfeat.EncodeLegalMask, and writes train_/val_
// .shard files partitioned strictly by room_id.
func ExportReplaysToShards(opts ReplayExportOptions) (ReplayExportStats, error) {
	if strings.TrimSpace(opts.ReplayDir) == "" {
		return ReplayExportStats{}, fmt.Errorf("replay dir is required")
	}
	if strings.TrimSpace(opts.OutDir) == "" {
		return ReplayExportStats{}, fmt.Errorf("out dir is required")
	}
	if opts.GammaRound <= 0 || opts.GammaRound > 1 {
		opts.GammaRound = 0.95
	}
	if opts.ValRatio <= 0 {
		opts.ValRatio = 0.10
	}
	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return ReplayExportStats{}, err
	}

	type taggedFile struct {
		path   string
		dirIdx int
	}
	var files []taggedFile
	for dirIdx, rawDir := range strings.Split(opts.ReplayDir, ",") {
		d := strings.TrimSpace(rawDir)
		if d == "" {
			continue
		}
		matched, err := filepath.Glob(filepath.Join(d, "*.json"))
		if err != nil {
			return ReplayExportStats{}, err
		}
		sort.Strings(matched)
		for _, fp := range matched {
			files = append(files, taggedFile{path: fp, dirIdx: dirIdx})
		}
	}

	// Warm DP LUT once.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	trainW := newSimpleShardWriter(opts.OutDir, "train_", opts.ShardFrames)
	valW := newSimpleShardWriter(opts.OutDir, "val_", opts.ShardFrames)
	defer func() {
		_ = trainW.Close()
		_ = valW.Close()
	}()

	stats := ReplayExportStats{ByPlayer: make(map[string]int)}
	trainRooms := make(map[string]bool)
	valRooms := make(map[string]bool)

	v5Specialists := map[string][]string{
		"ajin":    {"我不是阿进"},
		"fan":     {"时夜", "璎珑", "滨江小龙虾"},
		"control": {"Nomad", "清"},
		"youmiya": {"YoumiyaHina"},
		"field":   {"山顶洞猫", "萌太奇", "hello"},
	}
	v5PlayerToSpec := map[string]string{}
	for spec, plist := range v5Specialists {
		for _, pn := range plist {
			v5PlayerToSpec[pn] = spec
		}
	}

	isV5Strict := opts.SplitProfile == "v5-strict"
	isV6Strict := opts.SplitProfile == "v6-strict"
	const v6GadaUID = "u_d5730c3118a3"
	v6TargetHoldout := map[string]string{
		"hello": "hello",
		"唐完了":   "tang",
	}
	v6NameToSpecID := map[string]uint8{
		"大咪吃大米":       1,
		"我不是阿进":       2,
		"AAA":         3,
		"Nomad":       4,
		"山顶洞猫":        5,
		"时夜":          6,
		"YoumiyaHina": 7,
		"清":           8,
		"萌太奇":         9,
		"恶魔星严肃的桔梗":    10,
		"evilbunking": 11,
		"璎珑":          12,
		"startears":   13,
		"最近有点忙-菜菜子":   14,
		"尼克":          15,
		"大肥鱼终结者":      16,
		"滨江小龙虾":       17,
		"hello":       20,
		"唐完了":         21,
		"嘎嗒嘎达":        22,
	}
	v6SpecIDToKey := map[uint8]string{
		0: "pooled", 1: "dami", 2: "ajin", 3: "aaa", 4: "nomad", 5: "cat",
		6: "shiye", 7: "youmiya", 8: "qing", 9: "meng", 10: "jiegeng",
		11: "evil", 12: "yinglong", 13: "startears", 14: "caicaizi",
		15: "nick", 16: "dafeiyu", 17: "lobster",
		20: "hello", 21: "tang", 22: "gada",
	}

	shouldInclude := func(name string) bool {
		if opts.ExcludeNames[name] {
			return false
		}
		if isV6Strict {
			return name != "hachimitsu"
		}
		if isV5Strict && len(opts.IncludeNames) == 0 {
			_, ok := v5PlayerToSpec[name]
			return ok
		}
		if len(opts.IncludeNames) > 0 {
			return opts.IncludeNames[name]
		}
		return true
	}

	// Pre-scan ALL replay files for fail-closed room + UID quarantine and v5/v6-strict deterministic split.
	quarantinedRooms := make(map[string]bool)
	quarantinedUIDs := make(map[string]bool)
	allRooms := make(map[string]int) // room_id -> era dirIdx
	roomPlayers := make(map[string]map[string]bool)
	roomUIDs := make(map[string]map[string]bool)
	roomFirstTS := make(map[string]float64)
	roomHasTS := make(map[string]bool)
	nameToUIDs := make(map[string]map[string]bool)
	for _, tf := range files {
		raw, err := os.ReadFile(tf.path)
		if err != nil {
			continue
		}
		var rf replayDocFull
		if err := json.Unmarshal(raw, &rf); err != nil || len(rf.Seats) != 4 || rf.RoomID == "" {
			continue
		}
		if _, exists := allRooms[rf.RoomID]; !exists {
			allRooms[rf.RoomID] = tf.dirIdx
			roomPlayers[rf.RoomID] = make(map[string]bool)
			roomUIDs[rf.RoomID] = make(map[string]bool)
			roomFirstTS[rf.RoomID] = math.Inf(1)
		}
		for _, s := range rf.Seats {
			roomPlayers[rf.RoomID][s.Name] = true
			if s.UserID != "" {
				roomUIDs[rf.RoomID][s.UserID] = true
				if nameToUIDs[s.Name] == nil {
					nameToUIDs[s.Name] = make(map[string]bool)
				}
				nameToUIDs[s.Name][s.UserID] = true
			}
			if !isV6Strict && opts.QuarantineNames[s.Name] {
				quarantinedRooms[rf.RoomID] = true
				if s.UserID != "" {
					quarantinedUIDs[s.UserID] = true
				}
			}
		}
		if isV6Strict {
			for _, b := range rf.Blocks {
				for _, ev := range b.Events {
					if ev.TS != nil && *ev.TS < roomFirstTS[rf.RoomID] {
						roomFirstTS[rf.RoomID] = *ev.TS
						roomHasTS[rf.RoomID] = true
					}
				}
			}
		}
	}
	// Second pass: fail-closed quarantine any room sharing a quarantined UserID even under an alias.
	if len(quarantinedUIDs) > 0 {
		for rid, uids := range roomUIDs {
			for u := range uids {
				if quarantinedUIDs[u] {
					quarantinedRooms[rid] = true
					break
				}
			}
		}
	}
	stats.UniqueRooms = len(allRooms)
	stats.RoomsQuarantined = len(quarantinedRooms)

	// Deterministic v5-strict era-stratified split: sort eligible rooms per era by SHA256("v5-7:"+room_id)
	// and take first [3, 3, 3, 6] as dev validation (remaining 74 as train), matching Codex's verified split.
	v5ValRoomSet := make(map[string]bool)
	v5EligibleRoomSet := make(map[string]bool)
	// Per-(player, era) train weight multipliers for v5-strict (era weights [0.35, 0.55, 0.85, 1.50]
	// normalized per player and capped so no single player dominates the shared backbone).
	v5EraBase := [4]float64{0.35, 0.55, 0.85, 1.50}
	v5SharedPlayerEraW := make(map[string][4]float64)
	v5SpecPlayerEraW := make(map[string][4]float64)

	type specWriters struct {
		train *simpleShardWriter
		val   *simpleShardWriter
	}
	specW := make(map[string]*specWriters)
	if isV5Strict {
		byEra := make([][]string, 4)
		for rid, eraIdx := range allRooms {
			if quarantinedRooms[rid] || eraIdx < 0 || eraIdx >= 4 {
				continue
			}
			hasCore := false
			for pn := range roomPlayers[rid] {
				if _, ok := v5PlayerToSpec[pn]; ok {
					hasCore = true
					break
				}
			}
			if !hasCore {
				continue
			}
			v5EligibleRoomSet[rid] = true
			byEra[eraIdx] = append(byEra[eraIdx], rid)
		}
		devQuotas := [4]int{3, 3, 3, 6}
		shaKey := func(rid string) string {
			sum := sha256.Sum256([]byte("v5-7:" + rid))
			return hex.EncodeToString(sum[:])
		}
		for e := range 4 {
			sort.Slice(byEra[e], func(i, j int) bool {
				return shaKey(byEra[e][i]) < shaKey(byEra[e][j])
			})
			q := min(devQuotas[e], len(byEra[e]))
			for i := range q {
				v5ValRoomSet[byEra[e][i]] = true
			}
		}

		// Compute per-player raw room-era mass on train split to normalize within identity + cap at 18% share.
		playerEraRooms := make(map[string][4]int)
		for rid := range v5EligibleRoomSet {
			if v5ValRoomSet[rid] {
				continue
			}
			e := allRooms[rid]
			for pn := range roomPlayers[rid] {
				if _, ok := v5PlayerToSpec[pn]; ok {
					c := playerEraRooms[pn]
					c[e]++
					playerEraRooms[pn] = c
				}
			}
		}
		// Raw per-player weighted room sum: sum_e rooms[p][e] * v5EraBase[e]
		rawPlayerMass := make(map[string]float64)
		totalCappedMass := 0.0
		for pn, cnts := range playerEraRooms {
			m := 0.0
			for e := range 4 {
				m += float64(cnts[e]) * v5EraBase[e]
			}
			rawPlayerMass[pn] = m
			totalCappedMass += m
		}
		// Specialist weights: pure normalized era weights per identity (mean=1.0 over that player's train rooms).
		// Shared weights: normalized era weights per identity, capped so each player contributes <= 15% of total mass.
		maxPlayerTarget := 0.15 * totalCappedMass
		for pn, cnts := range playerEraRooms {
			totRooms := float64(cnts[0] + cnts[1] + cnts[2] + cnts[3])
			rawM := rawPlayerMass[pn]
			if totRooms <= 0 || rawM <= 0 {
				continue
			}
			var sw, shw [4]float64
			capMul := 1.0
			if rawM > maxPlayerTarget && maxPlayerTarget > 0 {
				capMul = maxPlayerTarget / rawM
			}
			for e := range 4 {
				// Specialist weight: mean 1.0 over player's train rooms, preserving era ratio [0.35, 0.55, 0.85, 1.50].
				sw[e] = v5EraBase[e] * (totRooms / rawM)
				// Shared weight: preserves era ratio and caps dominant players cleanly.
				shw[e] = v5EraBase[e] * capMul
			}
			v5SpecPlayerEraW[pn] = sw
			v5SharedPlayerEraW[pn] = shw
		}

		if opts.EmitSpecialistShards {
			stats.SpecialistFrames = make(map[string]int)
			for spec := range v5Specialists {
				sdir := filepath.Join(opts.OutDir, spec)
				if err := os.MkdirAll(sdir, 0o755); err != nil {
					return stats, err
				}
				specW[spec] = &specWriters{
					train: newSimpleShardWriter(sdir, "train_", opts.ShardFrames),
					val:   newSimpleShardWriter(sdir, "val_", opts.ShardFrames),
				}
			}
			defer func() {
				for _, sw := range specW {
					_ = sw.train.Close()
					_ = sw.val.Close()
				}
			}()
		}
	}

	v6RoomPart := make(map[string]string) // room_id -> "train"|"dev"|"future"|"uid_holdout"
	v6EraBase := [5]float64{0.25, 0.40, 0.65, 1.10, 2.20}
	v6SharedPlayerEraW := make(map[string][5]float64)
	v6GadaRoomIdx := make(map[string]int)
	var v6FutureW, v6UIDCoW *simpleShardWriter
	v6HoldW := make(map[string]*simpleShardWriter)
	v6FutureRooms := make(map[string]bool)
	v6UIDRooms := make(map[string]bool)
	v6PartFrames := make(map[string]int)
	if isV6Strict {
		byEra := make([][]string, 5)
		var gadaRooms []string
		for rid, eraIdx := range allRooms {
			if eraIdx < 0 || eraIdx >= 5 {
				return stats, fmt.Errorf("v6-strict requires 5 era dirs (0..4), got dirIdx=%d for room %s", eraIdx, rid)
			}
			hasGada := roomUIDs[rid][v6GadaUID] || roomPlayers[rid]["嘎嗒嘎达"]
			if hasGada {
				if eraIdx != 4 {
					return stats, fmt.Errorf("v6-strict integrity violation: 嘎嗒嘎达 appeared in pre-v5.1 era %d room %s", eraIdx, rid)
				}
				gadaRooms = append(gadaRooms, rid)
				v6RoomPart[rid] = "uid_holdout"
				v6UIDRooms[rid] = true
				continue
			}
			byEra[eraIdx] = append(byEra[eraIdx], rid)
		}
		sort.Strings(gadaRooms)
		for i, rid := range gadaRooms {
			v6GadaRoomIdx[rid] = i
		}
		shaKeyV6 := func(rid string) string {
			sum := sha256.Sum256([]byte("v6-4:" + rid))
			return hex.EncodeToString(sum[:])
		}
		devQuotas := [4]int{4, 6, 5, 5}
		for e := range 4 {
			sort.Slice(byEra[e], func(i, j int) bool { return shaKeyV6(byEra[e][i]) < shaKeyV6(byEra[e][j]) })
			q := min(devQuotas[e], len(byEra[e]))
			for i, rid := range byEra[e] {
				if i < q {
					v6RoomPart[rid] = "dev"
				} else {
					v6RoomPart[rid] = "train"
				}
			}
		}
		for _, rid := range byEra[4] {
			if !roomHasTS[rid] {
				return stats, fmt.Errorf("v6-strict integrity violation: v5.1 room %s missing event ts", rid)
			}
		}
		sort.Slice(byEra[4], func(i, j int) bool {
			ti, tj := roomFirstTS[byEra[4][i]], roomFirstTS[byEra[4][j]]
			if ti != tj {
				return ti < tj
			}
			return byEra[4][i] < byEra[4][j]
		})
		nFut := min(15, len(byEra[4]))
		futStart := len(byEra[4]) - nFut
		for _, rid := range byEra[4][futStart:] {
			v6RoomPart[rid] = "future"
			v6FutureRooms[rid] = true
		}
		pool4 := append([]string(nil), byEra[4][:futStart]...)
		sort.Slice(pool4, func(i, j int) bool { return shaKeyV6(pool4[i]) < shaKeyV6(pool4[j]) })
		q4 := min(15, len(pool4))
		for i, rid := range pool4 {
			if i < q4 {
				v6RoomPart[rid] = "dev"
			} else {
				v6RoomPart[rid] = "train"
			}
		}

		playerEraRooms := make(map[string][5]int)
		for rid, part := range v6RoomPart {
			if part != "train" {
				continue
			}
			e := allRooms[rid]
			for pn := range roomPlayers[rid] {
				if pn == "hachimitsu" || pn == "嘎嗒嘎达" || v6TargetHoldout[pn] != "" {
					continue
				}
				c := playerEraRooms[pn]
				c[e]++
				playerEraRooms[pn] = c
			}
		}
		rawM := make(map[string]float64)
		totM := 0.0
		for pn, cnts := range playerEraRooms {
			m := 0.0
			for e := range 5 {
				m += float64(cnts[e]) * v6EraBase[e]
			}
			rawM[pn] = m
			totM += m
		}
		maxTarget := 0.12 * totM
		for pn := range playerEraRooms {
			capMul := 1.0
			if rawM[pn] > maxTarget && maxTarget > 0 {
				capMul = maxTarget / rawM[pn]
			}
			var arr [5]float64
			for e := range 5 {
				arr[e] = v6EraBase[e] * capMul
			}
			v6SharedPlayerEraW[pn] = arr
		}

		v6FutureW = newSimpleShardWriter(opts.OutDir, "future_", opts.ShardFrames)
		v6UIDCoW = newSimpleShardWriter(opts.OutDir, "uid_holdout_", opts.ShardFrames)
		holdDir := filepath.Join(opts.OutDir, "holdout")
		if err := os.MkdirAll(holdDir, 0o755); err != nil {
			return stats, err
		}
		for _, hk := range []string{"hello_train", "hello_val", "hello_future", "tang_train", "tang_val", "tang_future", "gada_uid"} {
			v6HoldW[hk] = newSimpleShardWriter(holdDir, hk+"_", opts.ShardFrames)
		}
		for i := range gadaRooms {
			rk := fmt.Sprintf("gada_r%02d", i)
			v6HoldW[rk] = newSimpleShardWriter(holdDir, rk+"_", opts.ShardFrames)
		}
		defer func() {
			if v6FutureW != nil {
				_ = v6FutureW.Close()
			}
			if v6UIDCoW != nil {
				_ = v6UIDCoW.Close()
			}
			for _, hw := range v6HoldW {
				_ = hw.Close()
			}
		}()
	}

	cfg := mathai.DefaultRuleConfig()
	normDiv := float32(24 * max(cfg.BaseScore, 1))

	for _, tf := range files {
		raw, err := os.ReadFile(tf.path)
		if err != nil {
			continue
		}
		var rf replayDocFull
		if err := json.Unmarshal(raw, &rf); err != nil || len(rf.Seats) != 4 || len(rf.Blocks) == 0 {
			continue
		}
		if quarantinedRooms[rf.RoomID] {
			continue
		}
		if isV5Strict && !v5EligibleRoomSet[rf.RoomID] {
			continue
		}
		stats.Files++
		dirIdx := tf.dirIdx
		isVal := roomIsVal(rf.RoomID, opts.ValRatio)
		v6Part := ""
		if isV6Strict {
			v6Part = v6RoomPart[rf.RoomID]
			if v6Part == "" {
				continue
			}
			isVal = v6Part == "dev"
			if v6Part == "train" {
				trainRooms[rf.RoomID] = true
			} else if v6Part == "dev" {
				valRooms[rf.RoomID] = true
			}
		} else if isV5Strict {
			isVal = v5ValRoomSet[rf.RoomID]
			if isVal {
				valRooms[rf.RoomID] = true
			} else {
				trainRooms[rf.RoomID] = true
			}
		} else if isVal {
			valRooms[rf.RoomID] = true
		} else {
			trainRooms[rf.RoomID] = true
		}

		names := [4]string{rf.Seats[0].Name, rf.Seats[1].Name, rf.Seats[2].Name, rf.Seats[3].Name}

		// Merge blocks by round_no (preserving exact sequence order).
		type roundData struct {
			dealer     int
			startHands [][]string
			events     []replayEv
		}
		byR := make(map[int]*roundData)
		var rnos []int
		for _, b := range rf.Blocks {
			rd, ok := byR[b.RoundNo]
			if !ok {
				rd = &roundData{dealer: b.Dealer}
				byR[b.RoundNo] = rd
				rnos = append(rnos, b.RoundNo)
			}
			if len(b.StartHands) == 4 && len(b.StartHands[0]) > 0 && len(rd.startHands) == 0 {
				rd.startHands = b.StartHands
			}
			rd.events = append(rd.events, b.Events...)
		}
		sort.Ints(rnos)

		type gameFrame struct {
			frame    RawFrame
			roundIdx int
			player   string
		}
		var gameFrames []gameFrame
		var roundDeltas [][4]int
		var scores [4]int

		for _, rno := range rnos {
			rd := byR[rno]
			if len(rd.startHands) != 4 || rd.dealer < 0 || rd.dealer >= 4 {
				stats.SkippedMalformed++
				continue
			}
			// Strict round integrity: validate 14 dealer + 3x13 non-dealer starting tiles and round_ended presence.
			startValid := true
			for s := range 4 {
				wantLen := 13
				if s == rd.dealer {
					wantLen = 14
				}
				if len(rd.startHands[s]) != wantLen {
					startValid = false
					break
				}
			}
			var endSc [4]int
			hasRoundEnd := false
			for _, e := range rd.events {
				if e.Type == "round_ended" {
					var ed struct {
						Scores []int `json:"scores"`
					}
					if err := json.Unmarshal(e.Data, &ed); err == nil && len(ed.Scores) == 4 {
						copy(endSc[:], ed.Scores)
						hasRoundEnd = true
					}
				}
			}
			if !startValid || !hasRoundEnd {
				stats.SkippedMalformed++
				continue
			}
			stats.Rounds++
			compIdx := len(roundDeltas)
			roundDeltas = append(roundDeltas, endSc)

			var hands [4]mathai.Counts
			var wallCounts mathai.Counts
			for t := range mathai.NumTileTypes {
				wallCounts[t] = 4
			}
			dealerDrawn := mathai.NoTile
			dealerPreBT := false
			for s := range 4 {
				sh := rd.startHands[s]
				if s == rd.dealer && len(sh) == 14 {
					for i := range 13 {
						if t, err := mathai.ParseTile(sh[i]); err == nil {
							hands[s][t]++
							if wallCounts[t] > 0 {
								wallCounts[t]--
							}
						}
					}
					dealerPreBT = mathai.EvaluateHand13(&hands[s], 0).Baotou
					if t, err := mathai.ParseTile(sh[13]); err == nil {
						dealerDrawn = t
						hands[s][t]++
						if wallCounts[t] > 0 {
							wallCounts[t]--
						}
					}
				} else {
					for _, ts := range sh {
						if t, err := mathai.ParseTile(ts); err == nil {
							hands[s][t]++
							if wallCounts[t] > 0 {
								wallCounts[t]--
							}
						}
					}
				}
			}

			var melds [4][]mathai.Meld
			var disc [4][]mathai.Tile
			var chainCount [4]int
			var chainPiao [4]int
			var preBTState [4]bool
			preBTState[rd.dealer] = dealerPreBT
			wall := 136 - 53
			godDisc := -1
			lastDS := -1

			publicMeldsFor := func(viewer int) [4][]mathai.Meld {
				out := melds
				for seat := range 4 {
					if seat == viewer {
						continue
					}
					hasExposedAn := false
					for _, m := range melds[seat] {
						if m.Kind == mathai.MeldAnGang && m.Len > 0 {
							hasExposedAn = true
							break
						}
					}
					if !hasExposedAn {
						continue
					}
					cp := make([]mathai.Meld, len(melds[seat]))
					copy(cp, melds[seat])
					for i := range cp {
						if cp[i].Kind == mathai.MeldAnGang {
							cp[i].Tiles = [4]mathai.Tile{}
							cp[i].Len = 0
						}
					}
					out[seat] = cp
				}
				return out
			}

			emitFrame := func(seat int, v *mathai.GameView, act mathai.Action) {
				if !shouldInclude(names[seat]) {
					return
				}
				wMul := 1.0
				if len(opts.PlayerDirWeights) > 0 {
					if dirIdx < len(opts.PlayerDirWeights) {
						if mw, ok := opts.PlayerDirWeights[dirIdx][names[seat]]; ok {
							wMul = mw
						} else {
							return
						}
					} else {
						return
					}
					if wMul <= 0 {
						return
					}
				}
				v.Melds = publicMeldsFor(seat)
				id, ok := rlfeat.ActionToID(v, act)
				if !ok {
					stats.SkippedInvalid++
					return
				}
				var mask [rlfeat.NumActions]uint8
				rlfeat.EncodeLegalMask(v, mask[:])
				if mask[id] != 1 {
					stats.SkippedInvalid++
					return
				}
				fr, err := PackRawFrame(v, hands, wallCounts, chainCount, nil, id)
				if err != nil {
					stats.SkippedInvalid++
					return
				}
				if isV6Strict {
					fr.Pad0[0] = v6NameToSpecID[names[seat]]
					if rf.Seats[seat].UserID == v6GadaUID {
						fr.Pad0[0] = 22
					}
					if dirIdx >= 0 && dirIdx < 255 {
						fr.Pad0[1] = uint8(dirIdx)
					}
					wVal := 1.0
					if v6Part == "train" && dirIdx >= 0 && dirIdx < 5 {
						if arr, ok := v6SharedPlayerEraW[names[seat]]; ok && arr[dirIdx] > 0 {
							wVal = arr[dirIdx]
						} else if v6TargetHoldout[names[seat]] != "" {
							wVal = v6EraBase[dirIdx]
						}
					}
					pw := int(math.Round(50.0 * wVal))
					if pw < 1 {
						pw = 1
					} else if pw > 250 {
						pw = 250
					}
					fr.PhaseWeight = uint8(pw)
				} else if isV5Strict {
					// Store pure era x player balance weight (50 = 1.0x) without exporter phase boosts!
					// Held-out validation frames always carry uniform weight (50 = 1.0x).
					wVal := 1.0
					if !isVal && dirIdx >= 0 && dirIdx < 4 {
						if arr, ok := v5SharedPlayerEraW[names[seat]]; ok && arr[dirIdx] > 0 {
							wVal = arr[dirIdx]
						}
					}
					pw := int(math.Round(50.0 * wVal))
					if pw < 1 {
						pw = 1
					} else if pw > 250 {
						pw = 250
					}
					fr.PhaseWeight = uint8(pw)
				} else if wMul != 1.0 {
					pw := int(float64(fr.PhaseWeight)*wMul + 0.5)
					if pw < 1 {
						pw = 1
					} else if pw > 250 {
						pw = 250
					}
					fr.PhaseWeight = uint8(pw)
				}
				fr.RoundDelta = float32(endSc[seat]) / normDiv
				gameFrames = append(gameFrames, gameFrame{frame: fr, roundIdx: compIdx, player: names[seat]})
				stats.ByPlayer[names[seat]]++
				switch v.Phase {
				case "draw":
					stats.DrawFrames++
					if act.Kind == mathai.ActHu {
						stats.HuFrames++
					} else if act.Kind == mathai.ActAnGang || act.Kind == mathai.ActBuGang {
						stats.GangFrames++
					}
				case "response_peng":
					stats.PengFrames++
					if act.Kind == mathai.ActMingGang {
						stats.GangFrames++
					}
				case "response_chi":
					stats.ChiFrames++
				}
			}

			// Helper: scan from startIdx to find seat's draw-phase action (discard/gang/hu/timeout).
			findDrawAction := func(startIdx int, seat int) (act mathai.Action, ok bool, timedOut bool) {
				for j := startIdx; j < len(rd.events); j++ {
					ne := rd.events[j]
					if ne.Type == "round_ended" {
						var ed struct {
							Draw bool `json:"draw"`
						}
						_ = json.Unmarshal(ne.Data, &ed)
						if !ed.Draw && ne.Seat == seat {
							return mathai.Action{Kind: mathai.ActHu}, true, false
						}
						return mathai.Action{}, false, false
					}
					if ne.Seat != seat {
						if ne.Type == "tile_drawn" || ne.Type == "peng" || ne.Type == "chi" {
							return mathai.Action{}, false, false
						}
						continue
					}
					switch ne.Type {
					case "timeout":
						return mathai.Action{}, false, true
					case "tile_discarded":
						t, err := mathai.ParseTile(ne.Tile)
						if err != nil {
							return mathai.Action{}, false, false
						}
						return mathai.Action{Kind: mathai.ActDiscard, Tile: t}, true, false
					case "gang", "gang_an", "gang_bu", "an_gang", "bu_gang":
						t, err := mathai.ParseTile(ne.Tile)
						if err != nil {
							return mathai.Action{}, false, false
						}
						var gd struct {
							Kind string `json:"kind"`
						}
						_ = json.Unmarshal(ne.Data, &gd)
						if strings.Contains(ne.Type, "bu") || gd.Kind == "bu" || gd.Kind == "add" {
							return mathai.Action{Kind: mathai.ActBuGang, Tile: t}, true, false
						}
						return mathai.Action{Kind: mathai.ActAnGang, Tile: t}, true, false
					}
				}
				return mathai.Action{}, false, false
			}

			// Dealer's opening 14-tile draw decision (before event 0).
			if act, ok, to := findDrawAction(0, rd.dealer); to {
				stats.SkippedTimeout++
			} else if ok {
				v := mathai.GameView{
					Seat: rd.dealer, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
					Hand: hands[rd.dealer], DrawnTile: dealerDrawn, Melds: melds, Discards: disc,
					LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
					Scores: scores, PreDrawBaotou: dealerPreBT,
					ChainCount: 0, ChainPiao: 0, CatchPlay: false, GodDiscarderSeat: -1, Config: cfg,
				}
				emitFrame(rd.dealer, &v, act)
			}

			for ei, ev := range rd.events {
				switch ev.Type {
				case "tile_drawn":
					if ev.Seat < 0 || ev.Seat >= 4 {
						continue
					}
					t, err := mathai.ParseTile(ev.Tile)
					if err != nil {
						continue
					}
					preBT := mathai.EvaluateHand13(&hands[ev.Seat], len(melds[ev.Seat])).Baotou
					preBTState[ev.Seat] = preBT
					hands[ev.Seat][t]++
					if wallCounts[t] > 0 {
						wallCounts[t]--
					}
					wall--

					if act, ok, to := findDrawAction(ei+1, ev.Seat); to {
						stats.SkippedTimeout++
					} else if ok {
						v := mathai.GameView{
							Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
							Hand: hands[ev.Seat], DrawnTile: t, Melds: melds, Discards: disc,
							LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
							Scores: scores, PreDrawBaotou: preBT,
							ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
							CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
						}
						emitFrame(ev.Seat, &v, act)
					}

				case "tile_discarded":
					if ev.Seat < 0 || ev.Seat >= 4 {
						continue
					}
					t, err := mathai.ParseTile(ev.Tile)
					if err != nil {
						continue
					}
					handBefore := hands[ev.Seat]
					disc[ev.Seat] = append(disc[ev.Seat], t)
					lastDS = ev.Seat
					if hands[ev.Seat][t] > 0 {
						hands[ev.Seat][t]--
					}
					if t == mathai.TileBai {
						if mathai.IsPiaoDiscard(&handBefore, preBTState[ev.Seat] || godDisc == ev.Seat, len(melds[ev.Seat])) {
							chainCount[ev.Seat]++
							chainPiao[ev.Seat]++
						} else {
							chainCount[ev.Seat] = 0
							chainPiao[ev.Seat] = 0
						}
						godDisc = ev.Seat
					} else {
						chainCount[ev.Seat] = 0
						chainPiao[ev.Seat] = 0
						if godDisc == ev.Seat {
							godDisc = -1
						}
					}
					preBTState[ev.Seat] = false

					// Scan immediate response window for other 3 seats.
					var respPass [4]bool
					pengSeat := -1
					mingGangSeat := -1
					chiSeat := -1
					var chiPair [2]mathai.Tile
					for j := ei + 1; j < len(rd.events); j++ {
						ne := rd.events[j]
						if ne.Type == "tile_drawn" || ne.Type == "tile_discarded" || ne.Type == "round_ended" {
							break
						}
						if ne.Seat < 0 || ne.Seat >= 4 {
							continue
						}
						switch ne.Type {
						case "pass":
							respPass[ne.Seat] = true
						case "peng":
							pengSeat = ne.Seat
						case "gang", "gang_ming", "ming_gang":
							var gd struct {
								Kind string `json:"kind"`
							}
							_ = json.Unmarshal(ne.Data, &gd)
							if strings.Contains(ne.Type, "ming") || gd.Kind == "ming" || gd.Kind == "exposed" {
								mingGangSeat = ne.Seat
							}
						case "chi":
							chiSeat = ne.Seat
							var cd struct {
								Tiles []string `json:"tiles"`
							}
							_ = json.Unmarshal(ne.Data, &cd)
							idx := 0
							for _, ts := range cd.Tiles {
								if ct, err := mathai.ParseTile(ts); err == nil && ct != t && idx < 2 {
									chiPair[idx] = ct
									idx++
								}
							}
						}
					}

					for osSeat := range 4 {
						if osSeat == ev.Seat {
							continue
						}
						restricted := godDisc >= 0 && godDisc != osSeat
						if !restricted && t < mathai.TileBai && hands[osSeat][t] >= 2 {
							v := mathai.GameView{
								Seat: osSeat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "response_peng",
								Hand: hands[osSeat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
								LastDiscard: t, LastDiscardSeat: ev.Seat, WallRemaining: max(wall, 0),
								Scores: scores, ChainCount: chainCount[osSeat], ChainPiao: chainPiao[osSeat],
								CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
							}
							act := mathai.Action{Kind: mathai.ActPass}
							if mingGangSeat == osSeat {
								act = mathai.Action{Kind: mathai.ActMingGang, Tile: t}
							} else if pengSeat == osSeat {
								act = mathai.Action{Kind: mathai.ActPeng, Tile: t}
							}
							emitFrame(osSeat, &v, act)
						}
						// Chi only for right seat (osSeat == (ev.Seat+1)%4), and ONLY when NOT preempted by ANY peng/minggang
						// (including same-seat peng/minggang! If osSeat claimed peng/minggang, response_chi never opened).
						if !restricted && osSeat == (ev.Seat+1)%4 && t.IsSuited() && mathai.CountChiMelds(melds[osSeat]) < mathai.MaxChiMelds {
							preempted := pengSeat >= 0 || mingGangSeat >= 0
							if preempted && chiSeat != osSeat {
								continue
							}
							rk := t.Rank()
							canChi := (rk >= 2 && hands[osSeat][t-2] > 0 && hands[osSeat][t-1] > 0) ||
								(rk >= 1 && rk <= 7 && hands[osSeat][t-1] > 0 && hands[osSeat][t+1] > 0) ||
								(rk <= 6 && hands[osSeat][t+1] > 0 && hands[osSeat][t+2] > 0)
							if canChi {
								v := mathai.GameView{
									Seat: osSeat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "response_chi",
									Hand: hands[osSeat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
									LastDiscard: t, LastDiscardSeat: ev.Seat, WallRemaining: max(wall, 0),
									Scores: scores, ChainCount: chainCount[osSeat], ChainPiao: chainPiao[osSeat],
									CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
								}
								act := mathai.Action{Kind: mathai.ActPass}
								if chiSeat == osSeat {
									act = mathai.Action{Kind: mathai.ActChi, Tile: t, ChiTiles: chiPair}
								}
								emitFrame(osSeat, &v, act)
							}
						}
					}

				case "peng":
					if ev.Seat < 0 || ev.Seat >= 4 {
						continue
					}
					t, err := mathai.ParseTile(ev.Tile)
					if err != nil {
						continue
					}
					wasBT := mathai.EvaluateHand13(&hands[ev.Seat], len(melds[ev.Seat])).Baotou
					if lastDS >= 0 && len(disc[lastDS]) > 0 {
						disc[lastDS] = disc[lastDS][:len(disc[lastDS])-1]
					}
					melds[ev.Seat] = append(melds[ev.Seat], mathai.Meld{
						Kind: mathai.MeldPeng, Tiles: [4]mathai.Tile{t, t, t}, Len: 3, FromSeat: int8(lastDS),
					})
					for range 2 {
						if hands[ev.Seat][t] > 0 {
							hands[ev.Seat][t]--
						}
					}
					keepPiao := godDisc == ev.Seat
					if !keepPiao {
						chainCount[ev.Seat] = 0
						chainPiao[ev.Seat] = 0
						godDisc = -1
					}
					preBTState[ev.Seat] = wasBT || keepPiao

					// Post-peng draw-phase decision (discard OR immediate BuGang/AnGang OR post-meld 财飘!).
					if act, ok, to := findDrawAction(ei+1, ev.Seat); to {
						stats.SkippedTimeout++
					} else if ok {
						v := mathai.GameView{
							Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
							Hand: hands[ev.Seat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
							LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
							Scores: scores, PreDrawBaotou: preBTState[ev.Seat],
							ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
							CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
						}
						emitFrame(ev.Seat, &v, act)
					}

				case "chi":
					if ev.Seat < 0 || ev.Seat >= 4 {
						continue
					}
					t, err := mathai.ParseTile(ev.Tile)
					if err != nil {
						continue
					}
					wasBT := mathai.EvaluateHand13(&hands[ev.Seat], len(melds[ev.Seat])).Baotou
					if lastDS >= 0 && len(disc[lastDS]) > 0 {
						disc[lastDS] = disc[lastDS][:len(disc[lastDS])-1]
					}
					var cd struct {
						Tiles []string `json:"tiles"`
					}
					_ = json.Unmarshal(ev.Data, &cd)
					ml := mathai.Meld{Kind: mathai.MeldChi, FromSeat: int8(lastDS)}
					for i, ts := range cd.Tiles {
						if ct, err := mathai.ParseTile(ts); err == nil && i < 4 {
							ml.Tiles[i] = ct
							ml.Len++
							if ct != t && hands[ev.Seat][ct] > 0 {
								hands[ev.Seat][ct]--
							}
						}
					}
					melds[ev.Seat] = append(melds[ev.Seat], ml)
					keepPiao := godDisc == ev.Seat
					if !keepPiao {
						chainCount[ev.Seat] = 0
						chainPiao[ev.Seat] = 0
						godDisc = -1
					}
					preBTState[ev.Seat] = wasBT || keepPiao

					// Post-chi draw-phase decision (discard OR BuGang/AnGang OR post-meld 财飘!).
					if act, ok, to := findDrawAction(ei+1, ev.Seat); to {
						stats.SkippedTimeout++
					} else if ok {
						v := mathai.GameView{
							Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
							Hand: hands[ev.Seat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
							LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
							Scores: scores, PreDrawBaotou: preBTState[ev.Seat],
							ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
							CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
						}
						emitFrame(ev.Seat, &v, act)
					}

				case "gang", "gang_an", "gang_bu", "gang_ming", "an_gang", "bu_gang", "ming_gang":
					if ev.Seat < 0 || ev.Seat >= 4 {
						continue
					}
					t, err := mathai.ParseTile(ev.Tile)
					if err != nil {
						continue
					}
					var gd struct {
						Kind string `json:"kind"`
					}
					_ = json.Unmarshal(ev.Data, &gd)
					k := mathai.MeldAnGang
					if strings.Contains(ev.Type, "ming") || gd.Kind == "ming" || gd.Kind == "exposed" {
						k = mathai.MeldMingGang
						if lastDS >= 0 && len(disc[lastDS]) > 0 {
							disc[lastDS] = disc[lastDS][:len(disc[lastDS])-1]
						}
					} else if strings.Contains(ev.Type, "bu") || gd.Kind == "bu" || gd.Kind == "add" {
						k = mathai.MeldBuGang
					}
					if k == mathai.MeldBuGang {
						for mi := range melds[ev.Seat] {
							if melds[ev.Seat][mi].Kind == mathai.MeldPeng && melds[ev.Seat][mi].Tiles[0] == t {
								melds[ev.Seat][mi].Kind = mathai.MeldBuGang
								melds[ev.Seat][mi].Tiles[3] = t
								melds[ev.Seat][mi].Len = 4
								break
							}
						}
						if hands[ev.Seat][t] > 0 {
							hands[ev.Seat][t]--
						}
					} else {
						melds[ev.Seat] = append(melds[ev.Seat], mathai.Meld{
							Kind: k, Tiles: [4]mathai.Tile{t, t, t, t}, Len: 4, FromSeat: int8(lastDS),
						})
						sub := 4
						if k == mathai.MeldMingGang {
							sub = 3
						}
						if int(hands[ev.Seat][t]) >= sub {
							hands[ev.Seat][t] -= uint8(sub)
						} else {
							hands[ev.Seat][t] = 0
						}
					}
					if k == mathai.MeldMingGang {
						if godDisc != ev.Seat {
							chainPiao[ev.Seat] = 0
							godDisc = -1
						}
					}
					chainCount[ev.Seat]++
					preBTState[ev.Seat] = mathai.EvaluateHand13(&hands[ev.Seat], len(melds[ev.Seat])).Baotou
				}
			}

			for s := range 4 {
				scores[s] += endSc[s]
			}
		}

		// Compute discounted future match return and final rank per seat.
		nR := len(roundDeltas)
		if nR == 0 || len(gameFrames) == 0 {
			continue
		}
		futRet := make([][4]float32, nR)
		for s := range 4 {
			acc := 0.0
			for r := nR - 1; r >= 0; r-- {
				acc = float64(roundDeltas[r][s])/float64(normDiv) + opts.GammaRound*acc
				futRet[r][s] = float32(acc)
			}
		}
		var ranks [4]float32
		for s := range 4 {
			better, tied := 0, 0
			for o := range 4 {
				if scores[o] > scores[s] {
					better++
				} else if scores[o] == scores[s] {
					tied++
				}
			}
			ranks[s] = 1.0 + float32(better) + 0.5*float32(max(tied-1, 0))
		}

		outBatch := make([]RawFrame, len(gameFrames))
		for i, gf := range gameFrames {
			fr := gf.frame
			fr.MatchFutureReturn = futRet[gf.roundIdx][fr.Seat]
			fr.MatchFinalRank = ranks[fr.Seat]
			outBatch[i] = fr
		}
		if isV6Strict {
			var bTrain, bVal, bFut, bUIDCo []RawFrame
			bHold := make(map[string][]RawFrame)
			for i, gf := range gameFrames {
				fr := outBatch[i]
				uid := rf.Seats[fr.Seat].UserID
				isGada := uid == v6GadaUID || gf.player == "嘎嗒嘎达"
				if isGada {
					if v6Part != "uid_holdout" {
						return stats, fmt.Errorf("v6-strict leak: 嘎嗒嘎达 frame in partition %s room %s", v6Part, rf.RoomID)
					}
					bHold["gada_uid"] = append(bHold["gada_uid"], fr)
					rk := fmt.Sprintf("gada_r%02d", v6GadaRoomIdx[rf.RoomID])
					bHold[rk] = append(bHold[rk], fr)
					continue
				}
				if hk, isHold := v6TargetHoldout[gf.player]; isHold {
					switch v6Part {
					case "train":
						bHold[hk+"_train"] = append(bHold[hk+"_train"], fr)
					case "dev":
						bHold[hk+"_val"] = append(bHold[hk+"_val"], fr)
					case "future":
						bHold[hk+"_future"] = append(bHold[hk+"_future"], fr)
					}
					continue
				}
				switch v6Part {
				case "train":
					bTrain = append(bTrain, fr)
				case "dev":
					bVal = append(bVal, fr)
				case "future":
					bFut = append(bFut, fr)
				case "uid_holdout":
					bUIDCo = append(bUIDCo, fr)
				}
			}
			if len(bTrain) > 0 {
				if err := trainW.WriteBatch(bTrain); err != nil {
					return stats, err
				}
			}
			if len(bVal) > 0 {
				if err := valW.WriteBatch(bVal); err != nil {
					return stats, err
				}
			}
			if len(bFut) > 0 {
				if err := v6FutureW.WriteBatch(bFut); err != nil {
					return stats, err
				}
			}
			if len(bUIDCo) > 0 {
				if err := v6UIDCoW.WriteBatch(bUIDCo); err != nil {
					return stats, err
				}
			}
			for hk, hb := range bHold {
				if hw := v6HoldW[hk]; hw != nil && len(hb) > 0 {
					if err := hw.WriteBatch(hb); err != nil {
						return stats, err
					}
					v6PartFrames["holdout/"+hk] += len(hb)
				}
			}
		} else if isVal {
			if err := valW.WriteBatch(outBatch); err != nil {
				return stats, err
			}
		} else {
			if err := trainW.WriteBatch(outBatch); err != nil {
				return stats, err
			}
		}
		if isV5Strict && opts.EmitSpecialistShards {
			bySpec := make(map[string][]RawFrame)
			for i, gf := range gameFrames {
				spec, ok := v5PlayerToSpec[gf.player]
				if !ok {
					continue
				}
				fr := outBatch[i]
				wSpec := 1.0
				if !isVal && dirIdx >= 0 && dirIdx < 4 {
					if arr, ok := v5SpecPlayerEraW[gf.player]; ok && arr[dirIdx] > 0 {
						wSpec = arr[dirIdx]
					}
				}
				pw := int(math.Round(50.0 * wSpec))
				if pw < 1 {
					pw = 1
				} else if pw > 250 {
					pw = 250
				}
				fr.PhaseWeight = uint8(pw)
				bySpec[spec] = append(bySpec[spec], fr)
			}
			for spec, sbatch := range bySpec {
				sw := specW[spec]
				if isVal {
					if err := sw.val.WriteBatch(sbatch); err != nil {
						return stats, err
					}
				} else {
					if err := sw.train.WriteBatch(sbatch); err != nil {
						return stats, err
					}
				}
				stats.SpecialistFrames[spec] += len(sbatch)
			}
		}
	}

	if err := trainW.Close(); err != nil {
		return stats, err
	}
	if err := valW.Close(); err != nil {
		return stats, err
	}
	if isV5Strict && opts.EmitSpecialistShards {
		for _, sw := range specW {
			if err := sw.train.Close(); err != nil {
				return stats, err
			}
			if err := sw.val.Close(); err != nil {
				return stats, err
			}
		}
	}
	if isV6Strict {
		if err := v6FutureW.Close(); err != nil {
			return stats, err
		}
		if err := v6UIDCoW.Close(); err != nil {
			return stats, err
		}
		for _, hw := range v6HoldW {
			if err := hw.Close(); err != nil {
				return stats, err
			}
		}
		for rid := range trainRooms {
			if valRooms[rid] || v6FutureRooms[rid] || v6UIDRooms[rid] {
				return stats, fmt.Errorf("v6-strict overlap on train room %s", rid)
			}
		}
		for rid := range valRooms {
			if v6FutureRooms[rid] || v6UIDRooms[rid] {
				return stats, fmt.Errorf("v6-strict overlap on val room %s", rid)
			}
		}
		for rid := range v6FutureRooms {
			if v6UIDRooms[rid] {
				return stats, fmt.Errorf("v6-strict overlap on future room %s", rid)
			}
		}
		sortedKeys := func(m map[string]bool) []string {
			out := make([]string, 0, len(m))
			for k := range m {
				out = append(out, k)
			}
			sort.Strings(out)
			return out
		}
		uidMap := make(map[string][]string, len(nameToUIDs))
		for nm, us := range nameToUIDs {
			uidMap[nm] = sortedKeys(us)
		}
		specMap := make(map[string]any)
		for nm, sid := range v6NameToSpecID {
			specMap[fmt.Sprintf("%d", sid)] = map[string]any{
				"key":  v6SpecIDToKey[sid],
				"name": nm,
				"uids": uidMap[nm],
			}
		}
		v6PartFrames["train"] = trainW.total
		v6PartFrames["val"] = valW.total
		v6PartFrames["future"] = v6FutureW.total
		v6PartFrames["uid_holdout_coplayers"] = v6UIDCoW.total
		stats.RoomsFuture = len(v6FutureRooms)
		stats.RoomsUIDHoldout = len(v6UIDRooms)
		stats.FutureFrames = v6FutureW.total
		stats.UIDHoldoutFrames = v6UIDCoW.total
		manifest := map[string]any{
			"split_profile":     "v6-strict",
			"unique_rooms":      stats.UniqueRooms,
			"rooms_train":       len(trainRooms),
			"rooms_dev":         len(valRooms),
			"rooms_future":      len(v6FutureRooms),
			"rooms_uid_holdout": len(v6UIDRooms),
			"era_weights":       v6EraBase,
			"target_holdouts":   v6TargetHoldout,
			"uid_holdout_uid":   v6GadaUID,
			"provenance_note":   "hello appeared inside LiveV5 field during RL v5.1 training (target-label holdout for LiveV6/v6-PPO only, not strictly unseen by inherited v5.1 init). 唐完了 was absent from LiveV5. Only 嘎嗒嘎达 (u_d5730c3118a3) is strictly new across v1-v4.",
			"specialists":       specMap,
			"frames":            v6PartFrames,
			"train_rooms":       sortedKeys(trainRooms),
			"dev_rooms":         sortedKeys(valRooms),
			"future_rooms":      sortedKeys(v6FutureRooms),
			"uid_holdout_rooms": sortedKeys(v6UIDRooms),
		}
		if mb, err := json.MarshalIndent(manifest, "", "  "); err == nil {
			_ = os.WriteFile(filepath.Join(opts.OutDir, "split_manifest_v6.json"), mb, 0o644)
		}
	}
	if isV5Strict {
		// Fail-closed verification: zero room or UID overlap between train/val and quarantined sets.
		for rid := range trainRooms {
			if valRooms[rid] || quarantinedRooms[rid] {
				return stats, fmt.Errorf("split integrity violation: room %s overlaps partitions", rid)
			}
		}
		for rid := range valRooms {
			if quarantinedRooms[rid] {
				return stats, fmt.Errorf("split integrity violation: val room %s is quarantined", rid)
			}
		}
		sortedKeys := func(m map[string]bool) []string {
			out := make([]string, 0, len(m))
			for k := range m {
				out = append(out, k)
			}
			sort.Strings(out)
			return out
		}
		manifest := map[string]any{
			"split_profile":      "v5-strict",
			"unique_rooms":       stats.UniqueRooms,
			"rooms_train":        len(trainRooms),
			"rooms_val":          len(valRooms),
			"rooms_quarantined":  len(quarantinedRooms),
			"train_rooms":        sortedKeys(trainRooms),
			"val_rooms":          sortedKeys(valRooms),
			"quarantined_rooms":  sortedKeys(quarantinedRooms),
			"quarantined_uids":   sortedKeys(quarantinedUIDs),
			"specialists":        v5Specialists,
		}
		if mb, err := json.MarshalIndent(manifest, "", "  "); err == nil {
			_ = os.WriteFile(filepath.Join(opts.OutDir, "split_manifest.json"), mb, 0o644)
		}
	}
	stats.RoomsTrain = len(trainRooms)
	stats.RoomsVal = len(valRooms)
	stats.TrainFrames = trainW.total
	stats.ValFrames = valW.total
	return stats, nil
}
