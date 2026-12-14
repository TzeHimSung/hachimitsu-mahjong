package rldata

import (
	"bufio"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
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
	ValRatio         float64              // fraction of rooms routed to val_ shards (strict room-level split)
	ShardFrames      int                  // max frames per shard file (default 250000)
	GammaRound       float64              // inter-round discount for MatchFutureReturn (default 0.95)
}

// ReplayExportStats summarizes exported live replay frames and integrity checks.
type ReplayExportStats struct {
	Files          int            `json:"files"`
	RoomsTrain     int            `json:"rooms_train"`
	RoomsVal       int            `json:"rooms_val"`
	Rounds         int            `json:"rounds"`
	TrainFrames    int            `json:"train_frames"`
	ValFrames      int            `json:"val_frames"`
	DrawFrames     int            `json:"draw_frames"`
	PengFrames     int            `json:"peng_frames"`
	ChiFrames      int            `json:"chi_frames"`
	GangFrames     int            `json:"gang_frames"`
	HuFrames       int            `json:"hu_frames"`
	SkippedTimeout int            `json:"skipped_timeout"`
	SkippedInvalid int            `json:"skipped_invalid"`
	ByPlayer       map[string]int `json:"by_player"`
}

type replayDocFull struct {
	GameID string `json:"game_id"`
	RoomID string `json:"room_id"`
	Seats  []struct {
		Name string `json:"name"`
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

	shouldInclude := func(name string) bool {
		if opts.ExcludeNames[name] {
			return false
		}
		if len(opts.IncludeNames) > 0 {
			return opts.IncludeNames[name]
		}
		return true
	}

	// Pre-scan room quarantine: if ANY table in a room contains a quarantined identity
	// (e.g. held-out blind eval bot 大肥鱼终结者), quarantine the ENTIRE room_id.
	quarantinedRooms := make(map[string]bool)
	if len(opts.QuarantineNames) > 0 {
		for _, tf := range files {
			raw, err := os.ReadFile(tf.path)
			if err != nil {
				continue
			}
			var rf replayDocFull
			if err := json.Unmarshal(raw, &rf); err != nil || len(rf.Seats) != 4 {
				continue
			}
			for _, s := range rf.Seats {
				if opts.QuarantineNames[s.Name] {
					quarantinedRooms[rf.RoomID] = true
					break
				}
			}
		}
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
		stats.Files++
		dirIdx := tf.dirIdx
		isVal := roomIsVal(rf.RoomID, opts.ValRatio)
		if isVal {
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
		}
		var gameFrames []gameFrame
		var roundDeltas [][4]int
		var scores [4]int

		for rIdx, rno := range rnos {
			rd := byR[rno]
			if len(rd.startHands) != 4 || rd.dealer < 0 || rd.dealer >= 4 {
				continue
			}
			stats.Rounds++

			// Extract ground-truth round scores from round_ended.
			var endSc [4]int
			for _, e := range rd.events {
				if e.Type == "round_ended" {
					var ed struct {
						Scores []int `json:"scores"`
					}
					_ = json.Unmarshal(e.Data, &ed)
					if len(ed.Scores) == 4 {
						copy(endSc[:], ed.Scores)
					}
				}
			}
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
				if wMul != 1.0 {
					pw := int(float64(fr.PhaseWeight)*wMul + 0.5)
					if pw < 1 {
						pw = 1
					} else if pw > 250 {
						pw = 250
					}
					fr.PhaseWeight = uint8(pw)
				}
				fr.RoundDelta = float32(endSc[seat]) / normDiv
				gameFrames = append(gameFrames, gameFrame{frame: fr, roundIdx: rIdx})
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
		if isVal {
			if err := valW.WriteBatch(outBatch); err != nil {
				return stats, err
			}
		} else {
			if err := trainW.WriteBatch(outBatch); err != nil {
				return stats, err
			}
		}
	}

	if err := trainW.Close(); err != nil {
		return stats, err
	}
	if err := valW.Close(); err != nil {
		return stats, err
	}
	stats.RoomsTrain = len(trainRooms)
	stats.RoomsVal = len(valRooms)
	stats.TrainFrames = trainW.total
	stats.ValFrames = valW.total
	return stats, nil
}
