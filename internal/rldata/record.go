// Package rldata defines the compact binary shard format for Stage-1 offline
// distillation, live replay style analysis, and multi-threaded shared-memory
// batch serving.
package rldata

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

const (
	ShardMagic     = "HMRD0001"
	ShardHeaderLen = 64
	MaxStoredDisc  = 28
	EVUnsetCenti   = -32768 // sentinel in int16 for illegal or un-evaluated actions
)

// PackedMeld is a 7-byte fixed representation of mathai.Meld.
type PackedMeld struct {
	Kind     uint8
	Len      uint8
	FromSeat int8
	Tiles    [4]int8
}

// RawFrame stores a complete public + Oracle table snapshot along with V8
// soft-EV differences and ground-truth round/match outcomes in a flat
// fixed-size struct (~592 bytes) so 10M frames occupy < 6 GB on disk and can
// be re-encoded on the fly via internal/rlfeat with zero train/serve skew.
type RawFrame struct {
	Seat             uint8
	Dealer           uint8
	RoundNo          uint8
	TotalRounds      uint8
	Phase            uint8 // 0=draw, 1=response_peng, 2=response_chi
	DrawnTile        int8
	LastDiscard      int8
	LastDiscardSeat  int8
	WallRemaining    uint8
	PreDrawBaotou    uint8
	ChainCount       uint8
	ChainPiao        uint8
	CatchPlay        uint8
	GodDiscarderSeat int8
	YouCaiBiKao      uint8
	BaseScore        uint8

	Scores        [4]int16
	Hands         [4][34]uint8
	WallRemCounts [34]uint8
	MeldCnt       [4]uint8
	Melds         [4][4]PackedMeld
	DiscLen       [4]uint8
	Discards      [4][MaxStoredDisc]int8
	OppChain      [4]uint8

	ChosenAction uint8
	PhaseWeight  uint8 // 10=1.0, 20=2.0, 30=3.0 (v5/v6-strict: 50=1.0)
	Pad0         [2]uint8 // v6-strict: Pad0[0]=SpecID (0=pooled/unknown), Pad0[1]=EraID (0..4)

	// Quantized (Q[a] - Q_best) * 100 in [-30000, 0], or EVUnsetCenti if illegal/unscored.
	EVDiffCenti [rlfeat.NumActions]int16

	RoundDelta        float32 // exact seat delta / (24 * base)
	MatchFutureReturn float32 // discounted return from this round through end of 8-round match (gamma_round=0.95)
	MatchFinalRank    float32 // 1.0..4.0
}

// RawFrameBytes returns the exact serialized byte size of RawFrame.
const RawFrameBytes = int(unsafe.Sizeof(RawFrame{}))

// ShardHeader sits at byte 0..63 of every .shard file.
type ShardHeader struct {
	Magic         [8]byte
	SchemaVersion uint32
	RecordSize    uint32
	RecordCount   uint64
	SeedStart     uint64
	SeedCount     uint64
	Flags         uint64
	Reserved      [16]byte
}

func WriteShardHeader(w io.Writer, h ShardHeader) error {
	copy(h.Magic[:], ShardMagic)
	h.SchemaVersion = rlfeat.FeatureSchemaVersion
	h.RecordSize = uint32(RawFrameBytes)
	return binary.Write(w, binary.LittleEndian, &h)
}

func ReadShardHeader(r io.Reader) (ShardHeader, error) {
	var h ShardHeader
	if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
		return ShardHeader{}, err
	}
	if string(h.Magic[:]) != ShardMagic {
		return ShardHeader{}, fmt.Errorf("invalid shard magic %q", string(h.Magic[:]))
	}
	if h.RecordSize != uint32(RawFrameBytes) {
		return ShardHeader{}, fmt.Errorf("shard record size mismatch: file=%d code=%d", h.RecordSize, RawFrameBytes)
	}
	return h, nil
}

// FrameBytesView returns a zero-copy little-endian byte slice over f (safe on amd64 Windows/Linux).
func FrameBytesView(f *RawFrame) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(f)), RawFrameBytes)
}

// PackRawFrame builds a RawFrame from a live GameView, full hidden table state,
// and V8's ActionEVResult. Outcomes (RoundDelta, MatchFutureReturn, MatchFinalRank)
// are backfilled once the round and match finish.
func PackRawFrame(
	v *mathai.GameView,
	hands [4]mathai.Counts,
	wallCounts mathai.Counts,
	chainCount [4]int,
	ev *mathai.ActionEVResult,
	chosenID int,
) (RawFrame, error) {
	if chosenID < 0 || chosenID >= rlfeat.NumActions {
		return RawFrame{}, errors.New("invalid chosen action id")
	}
	f := RawFrame{
		Seat:             uint8(v.Seat),
		Dealer:           uint8(v.Dealer),
		RoundNo:          uint8(v.RoundNo),
		TotalRounds:      uint8(v.TotalRounds),
		DrawnTile:        int8(v.DrawnTile),
		LastDiscard:      int8(v.LastDiscard),
		LastDiscardSeat:  int8(v.LastDiscardSeat),
		WallRemaining:    uint8(v.WallRemaining),
		ChainCount:       uint8(v.ChainCount),
		ChainPiao:        uint8(v.ChainPiao),
		GodDiscarderSeat: int8(v.GodDiscarderSeat),
		BaseScore:        uint8(max(v.Config.BaseScore, 1)),
		ChosenAction:     uint8(chosenID),
		PhaseWeight:      10,
	}
	switch v.Phase {
	case "draw":
		f.Phase = 0
	case "response_peng":
		f.Phase = 1
		f.PhaseWeight = 20
	case "response_chi":
		f.Phase = 2
		f.PhaseWeight = 20
	}
	if v.PreDrawBaotou {
		f.PreDrawBaotou = 1
	}
	if v.CatchPlay {
		f.CatchPlay = 1
	}
	if v.Config.YouCaiBiKao {
		f.YouCaiBiKao = 1
	}

	for s := range 4 {
		sc := v.Scores[s]
		if sc > math.MaxInt16 {
			sc = math.MaxInt16
		} else if sc < math.MinInt16 {
			sc = math.MinInt16
		}
		f.Scores[s] = int16(sc)
		f.Hands[s] = hands[s]
		f.OppChain[s] = uint8(min(chainCount[s], 255))

		mc := min(len(v.Melds[s]), 4)
		f.MeldCnt[s] = uint8(mc)
		for i := range mc {
			m := v.Melds[s][i]
			f.Melds[s][i] = PackedMeld{
				Kind:     uint8(m.Kind),
				Len:      m.Len,
				FromSeat: m.FromSeat,
				Tiles:    [4]int8{int8(m.Tiles[0]), int8(m.Tiles[1]), int8(m.Tiles[2]), int8(m.Tiles[3])},
			}
		}

		riv := v.Discards[s]
		start := 0
		if len(riv) > MaxStoredDisc {
			start = len(riv) - MaxStoredDisc
		}
		dl := len(riv) - start
		f.DiscLen[s] = uint8(dl)
		for i := range dl {
			f.Discards[s][i] = int8(riv[start+i])
		}
	}
	f.WallRemCounts = wallCounts

	// Up-weight rare high-leverage draw frames (Hu opportunity, Baotou, Piao, Self-Gang).
	if f.Phase == 0 {
		var mask [rlfeat.NumActions]uint8
		rlfeat.EncodeLegalMask(v, mask[:])
		hasGang := false
		for id := rlfeat.ActIDSelfGangBase; id < rlfeat.NumActions; id++ {
			if mask[id] == 1 {
				hasGang = true
				break
			}
		}
		if mask[rlfeat.ActIDHu] == 1 || hasGang || f.PreDrawBaotou == 1 || f.CatchPlay == 1 {
			f.PhaseWeight = 30
		}
	}

	for i := range rlfeat.NumActions {
		f.EVDiffCenti[i] = EVUnsetCenti
	}
	if ev != nil {
		var rawQ [rlfeat.NumActions]float64
		var hasQ [rlfeat.NumActions]bool
		for t := range mathai.NumTileTypes {
			if ev.DiscardSet[t] && !math.IsInf(ev.DiscardEV[t], 0) && !math.IsNaN(ev.DiscardEV[t]) {
				rawQ[rlfeat.ActIDDiscardBase+t] = ev.DiscardEV[t]
				hasQ[rlfeat.ActIDDiscardBase+t] = true
			}
		}
		if ev.HuSet && !math.IsInf(ev.HuEV, 0) && !math.IsNaN(ev.HuEV) {
			rawQ[rlfeat.ActIDHu] = ev.HuEV
			hasQ[rlfeat.ActIDHu] = true
		}
		if ev.PassSet && !math.IsInf(ev.PassEV, 0) && !math.IsNaN(ev.PassEV) {
			rawQ[rlfeat.ActIDPass] = ev.PassEV
			hasQ[rlfeat.ActIDPass] = true
		}
		if ev.PengSet && !math.IsInf(ev.PengEV, 0) && !math.IsNaN(ev.PengEV) {
			rawQ[rlfeat.ActIDPeng] = ev.PengEV
			hasQ[rlfeat.ActIDPeng] = true
		}
		if ev.MingGangSet && !math.IsInf(ev.MingGangEV, 0) && !math.IsNaN(ev.MingGangEV) {
			rawQ[rlfeat.ActIDMingGang] = ev.MingGangEV
			hasQ[rlfeat.ActIDMingGang] = true
		}
		for c := range 3 {
			if ev.ChiSet[c] && !math.IsInf(ev.ChiEV[c], 0) && !math.IsNaN(ev.ChiEV[c]) {
				rawQ[rlfeat.ActIDChiLow+c] = ev.ChiEV[c]
				hasQ[rlfeat.ActIDChiLow+c] = true
			}
		}
		for t := range mathai.TileBai {
			if ev.SelfGangSet[t] && !math.IsInf(ev.SelfGangEV[t], 0) && !math.IsNaN(ev.SelfGangEV[t]) {
				rawQ[rlfeat.ActIDSelfGangBase+int(t)] = ev.SelfGangEV[t]
				hasQ[rlfeat.ActIDSelfGangBase+int(t)] = true
			}
		}

		// Anchor reference to chosen action (or max valid Q) so chosen action has diff == 0.
		refQ := math.Inf(-1)
		for i := range rlfeat.NumActions {
			if hasQ[i] && rawQ[i] > refQ {
				refQ = rawQ[i]
			}
		}
		if hasQ[chosenID] && rawQ[chosenID] > refQ {
			refQ = rawQ[chosenID]
		}
		if !math.IsInf(refQ, -1) {
			for i := range rlfeat.NumActions {
				if !hasQ[i] {
					continue
				}
				diff := (rawQ[i] - refQ) * 100.0
				if diff > 0 {
					diff = 0
				}
				if diff < -30000 {
					diff = -30000
				}
				f.EVDiffCenti[i] = int16(math.Round(diff))
			}
			f.EVDiffCenti[chosenID] = 0
		} else {
			f.EVDiffCenti[chosenID] = 0
		}
	}

	return f, nil
}

// ReconstructView unpacks a RawFrame back into a mathai.GameView plus hidden
// table state using caller-provided backing arrays (zero heap allocations).
func (f *RawFrame) ReconstructView(
	meldBacking *[4][4]mathai.Meld,
	discBacking *[4][MaxStoredDisc]mathai.Tile,
) (v mathai.GameView, hands [4]mathai.Counts, wallCounts mathai.Counts, chain [4]int) {
	phase := "draw"
	switch f.Phase {
	case 1:
		phase = "response_peng"
	case 2:
		phase = "response_chi"
	}
	v = mathai.GameView{
		Seat:             int(f.Seat),
		Dealer:           int(f.Dealer),
		RoundNo:          int(f.RoundNo),
		TotalRounds:      int(f.TotalRounds),
		Phase:            phase,
		Hand:             f.Hands[f.Seat],
		DrawnTile:        mathai.Tile(f.DrawnTile),
		LastDiscard:      mathai.Tile(f.LastDiscard),
		LastDiscardSeat:  int(f.LastDiscardSeat),
		WallRemaining:    int(f.WallRemaining),
		PreDrawBaotou:    f.PreDrawBaotou != 0,
		ChainCount:       int(f.ChainCount),
		ChainPiao:        int(f.ChainPiao),
		CatchPlay:        f.CatchPlay != 0,
		GodDiscarderSeat: int(f.GodDiscarderSeat),
		Config: mathai.RuleConfig{
			BaseScore:   int(max(f.BaseScore, 1)),
			Rounds:      int(max(f.TotalRounds, 1)),
			YouCaiBiKao: f.YouCaiBiKao != 0,
		},
	}
	for s := range 4 {
		v.Scores[s] = int(f.Scores[s])
		hands[s] = f.Hands[s]
		chain[s] = int(f.OppChain[s])

		mc := int(min(f.MeldCnt[s], 4))
		for i := range mc {
			pm := f.Melds[s][i]
			meldBacking[s][i] = mathai.Meld{
				Kind:     mathai.MeldKind(pm.Kind),
				Len:      pm.Len,
				FromSeat: pm.FromSeat,
				Tiles: [4]mathai.Tile{
					mathai.Tile(pm.Tiles[0]),
					mathai.Tile(pm.Tiles[1]),
					mathai.Tile(pm.Tiles[2]),
					mathai.Tile(pm.Tiles[3]),
				},
			}
		}
		v.Melds[s] = meldBacking[s][:mc]

		dl := int(min(f.DiscLen[s], MaxStoredDisc))
		for i := range dl {
			discBacking[s][i] = mathai.Tile(f.Discards[s][i])
		}
		v.Discards[s] = discBacking[s][:dl]
	}
	wallCounts = f.WallRemCounts
	return v, hands, wallCounts, chain
}

// EncodeRawFrame runs the exact shared rlfeat.EncodeActor and rlfeat.EncodeOracle
// on f plus writes the quantized soft-EV vector (in base units, -1e4 for unset).
func EncodeRawFrame(
	f *RawFrame,
	tileBuf []float32,
	seqBuf []int32,
	globBuf []float32,
	maskBuf []uint8,
	oTileBuf []float32,
	oGlobBuf []float32,
	evDiffBuf []float32,
) {
	var meldBacking [4][4]mathai.Meld
	var discBacking [4][MaxStoredDisc]mathai.Tile
	v, hands, wallCounts, chain := f.ReconstructView(&meldBacking, &discBacking)
	rlfeat.EncodeActor(&v, tileBuf, seqBuf, globBuf, maskBuf)
	rlfeat.EncodeOracle(hands, wallCounts, v.Seat, v.Melds, chain, oTileBuf, oGlobBuf)

	for i := range rlfeat.NumActions {
		if maskBuf[i] == 0 {
			evDiffBuf[i] = -1e4
			continue
		}
		c := f.EVDiffCenti[i]
		if c == EVUnsetCenti {
			// Legal action not scored (e.g., rejected/pruned gang): assign a large negative gap.
			evDiffBuf[i] = -15.0
		} else {
			evDiffBuf[i] = float32(c) / 100.0
		}
	}
}
