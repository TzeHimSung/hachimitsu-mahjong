package gpubench

import (
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// PolicyKind selects the GPU seat policy in sim_matches_kernel.
type PolicyKind int32

const (
	PolicyV8        PolicyKind = 0
	PolicyTsumogiri PolicyKind = 1
)

// GpuRuleConfig mirrors RuleConfig with fixed 4-byte fields for exact C ABI layout.
type GpuRuleConfig struct {
	BaseScore   int32
	Rounds      int32
	YouCaiBiKao int32
	Pad0        int32
}

// GpuMeld mirrors mathai.Meld in 8 aligned bytes.
type GpuMeld struct {
	Kind     uint8
	Len      uint8
	FromSeat int8
	Pad      uint8
	Tiles    [4]int8
}

// GpuView serializes mathai.GameView for batch GPU oracle evaluation.
type GpuView struct {
	Seat             int32
	Dealer           int32
	RoundNo          int32
	TotalRounds      int32
	Scores           [4]int32
	Phase            int32 // 0=draw, 1=response_peng, 2=response_chi
	DrawnTile        int32
	LastDiscard      int32
	LastDiscardSeat  int32
	WallRemaining    int32
	PreDrawBaotou    int32
	ChainCount       int32
	ChainPiao        int32
	CatchPlay        int32
	GodDiscarderSeat int32
	Config           GpuRuleConfig
	Hand             [34]uint8
	PadH             [2]uint8
	MeldCnt          [4]int32
	Melds            [4][4]GpuMeld
	DiscLen          [4]int32
	Discards         [4][32]int8
}

// GpuAction holds one V8 solver decision returned by eval_views_kernel.
type GpuAction struct {
	Kind int32
	Tile int32
	Chi0 int32
	Chi1 int32
}

// GpuMatchOut holds compact per-match (8-round) statistics returned by sim_matches_kernel.
type GpuMatchOut struct {
	Scores     [4]int32
	PairW      [4]float32
	Ranks      [4]float32
	Wins       [4]int32
	FanSum     [4]int32
	BTWins     [4]int32
	QiduiWins  [4]int32
	Piao1      [4]int32
	Piao2      [4]int32
	Gangs      [4]int32
	FourBai    [4]int32
	MaxFan     [4]int32
	Pengs      [4]int32
	Chis       [4]int32
	WinTurnSum [4]int32
	JCount     [4][3]int32
	JWin       [4][3]int32
	JScore     [4][3]int32
	DlrCnt     [4]int32
	DlrWin     [4]int32
	DlrScore   [4]int32
	NonCnt     [4]int32
	NonWin     [4]int32
	NonScore   [4]int32
	Ryukyoku   int32
	Pad        int32
}

// Compile-time ABI size assertions matching kernel.cu static_asserts.
var (
	_ [16]byte  = [unsafe.Sizeof(GpuRuleConfig{})]byte{}
	_ [8]byte   = [unsafe.Sizeof(GpuMeld{})]byte{}
	_ [412]byte = [unsafe.Sizeof(GpuView{})]byte{}
	_ [16]byte  = [unsafe.Sizeof(GpuAction{})]byte{}
	_ [488]byte = [unsafe.Sizeof(GpuMatchOut{})]byte{}
)

func b2i(v bool) int32 {
	if v {
		return 1
	}
	return 0
}

// ViewToGPU serializes a mathai.GameView into GpuView.
func ViewToGPU(v *mathai.GameView) GpuView {
	gv := GpuView{
		Seat:             int32(v.Seat),
		Dealer:           int32(v.Dealer),
		RoundNo:          int32(v.RoundNo),
		TotalRounds:      int32(v.TotalRounds),
		DrawnTile:        int32(v.DrawnTile),
		LastDiscard:      int32(v.LastDiscard),
		LastDiscardSeat:  int32(v.LastDiscardSeat),
		WallRemaining:    int32(v.WallRemaining),
		PreDrawBaotou:    b2i(v.PreDrawBaotou),
		ChainCount:       int32(v.ChainCount),
		ChainPiao:        int32(v.ChainPiao),
		CatchPlay:        b2i(v.CatchPlay),
		GodDiscarderSeat: int32(v.GodDiscarderSeat),
		Config: GpuRuleConfig{
			BaseScore:   int32(v.Config.BaseScore),
			Rounds:      int32(v.Config.Rounds),
			YouCaiBiKao: b2i(v.Config.YouCaiBiKao),
		},
	}
	switch v.Phase {
	case "draw":
		gv.Phase = 0
	case "response_peng":
		gv.Phase = 1
	case "response_chi":
		gv.Phase = 2
	}
	for s := range 4 {
		gv.Scores[s] = int32(v.Scores[s])
		mc := min(len(v.Melds[s]), 4)
		gv.MeldCnt[s] = int32(mc)
		for i := range mc {
			m := v.Melds[s][i]
			gv.Melds[s][i] = GpuMeld{
				Kind:     uint8(m.Kind),
				Len:      m.Len,
				FromSeat: m.FromSeat,
				Tiles:    [4]int8{int8(m.Tiles[0]), int8(m.Tiles[1]), int8(m.Tiles[2]), int8(m.Tiles[3])},
			}
		}
		dl := min(len(v.Discards[s]), 32)
		gv.DiscLen[s] = int32(dl)
		for i := range dl {
			gv.Discards[s][i] = int8(v.Discards[s][i])
		}
	}
	for t := range 34 {
		gv.Hand[t] = v.Hand[t]
	}
	return gv
}
