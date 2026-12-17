package rldata

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlinfer"
)

// SliceAuditOptions configures frame-level replay forensics comparing hachimitsu
// against Apex live opponents (and counterfactual RL ONNX + V8 predictions).
type SliceAuditOptions struct {
	ReplayDir   string
	ModelPath   string
	ApexPlayers map[string]bool
	MyName      string
	Workers     int
}

type discAgg struct {
	N               int
	OptStdSh        int
	OptMinSh        int
	OptUke          int
	OptBTSh         int
	OptV8           int
	AgreeRL         int
	AgreeV8         int
	UkeLossSum      float64
	BTUkeLossSum    float64
	V8EVLossSum     float64
	RLV8EVLossSum   float64
	UkeDiffVsRLSum  float64 // actual ukeire - RL predicted discard ukeire
	TwoStepN        int
	OptTwoStep      int
	TwoStepLossSum  float64
	TwoStepDiffRL   float64
	TenpaiN         int
	TenpaiUkeSum    float64
	TenpaiFanSum    float64
	TenpaiBT        int
	TenpaiRLUkeSum  float64
	TenpaiRLBT      int
}

func (a *discAgg) merge(b *discAgg) {
	a.N += b.N
	a.OptStdSh += b.OptStdSh
	a.OptMinSh += b.OptMinSh
	a.OptUke += b.OptUke
	a.OptBTSh += b.OptBTSh
	a.OptV8 += b.OptV8
	a.AgreeRL += b.AgreeRL
	a.AgreeV8 += b.AgreeV8
	a.UkeLossSum += b.UkeLossSum
	a.BTUkeLossSum += b.BTUkeLossSum
	a.V8EVLossSum += b.V8EVLossSum
	a.RLV8EVLossSum += b.RLV8EVLossSum
	a.UkeDiffVsRLSum += b.UkeDiffVsRLSum
	a.TwoStepN += b.TwoStepN
	a.OptTwoStep += b.OptTwoStep
	a.TwoStepLossSum += b.TwoStepLossSum
	a.TwoStepDiffRL += b.TwoStepDiffRL
	a.TenpaiN += b.TenpaiN
	a.TenpaiUkeSum += b.TenpaiUkeSum
	a.TenpaiFanSum += b.TenpaiFanSum
	a.TenpaiBT += b.TenpaiBT
	a.TenpaiRLUkeSum += b.TenpaiRLUkeSum
	a.TenpaiRLBT += b.TenpaiRLBT
}

type respAgg struct {
	N             int
	Called        int
	RLCalled      int
	V8Called      int
	AgreeRL       int
	AgreeV8       int
	ActV8EVSum    float64
	RLV8EVSum     float64
	BestV8EVSum   float64
	RealizedCall  float64
	RealizedPass  float64
	CalledN       int
	PassN         int
}

func (a *respAgg) merge(b *respAgg) {
	a.N += b.N
	a.Called += b.Called
	a.RLCalled += b.RLCalled
	a.V8Called += b.V8Called
	a.AgreeRL += b.AgreeRL
	a.AgreeV8 += b.AgreeV8
	a.ActV8EVSum += b.ActV8EVSum
	a.RLV8EVSum += b.RLV8EVSum
	a.BestV8EVSum += b.BestV8EVSum
	a.RealizedCall += b.RealizedCall
	a.RealizedPass += b.RealizedPass
	a.CalledN += b.CalledN
	a.PassN += b.PassN
}

type huAgg struct {
	N             int
	HuCnt         int
	PiaoCnt       int
	OtherRejCnt   int
	RLHuCnt       int
	RLPiaoCnt     int
	V8HuCnt       int
	V8PiaoCnt     int
	HuScoreSum    float64
	PiaoScoreSum  float64
	RejScoreSum   float64
}

func (a *huAgg) merge(b *huAgg) {
	a.N += b.N
	a.HuCnt += b.HuCnt
	a.PiaoCnt += b.PiaoCnt
	a.OtherRejCnt += b.OtherRejCnt
	a.RLHuCnt += b.RLHuCnt
	a.RLPiaoCnt += b.RLPiaoCnt
	a.V8HuCnt += b.V8HuCnt
	a.V8PiaoCnt += b.V8PiaoCnt
	a.HuScoreSum += b.HuScoreSum
	a.PiaoScoreSum += b.PiaoScoreSum
	a.RejScoreSum += b.RejScoreSum
}

type gangAgg struct {
	N        int
	Called   int
	RLCalled int
	V8Called int
	AgreeRL  int
}

func (a *gangAgg) merge(b *gangAgg) {
	a.N += b.N
	a.Called += b.Called
	a.RLCalled += b.RLCalled
	a.V8Called += b.V8Called
	a.AgreeRL += b.AgreeRL
}

type turnProg struct {
	N       int
	MinSh   float64
	StdSh   float64
	BTSh    float64
	Tenpai  int
	Baotou  int
	Melds   float64
}

func (a *turnProg) merge(b *turnProg) {
	a.N += b.N
	a.MinSh += b.MinSh
	a.StdSh += b.StdSh
	a.BTSh += b.BTSh
	a.Tenpai += b.Tenpai
	a.Baotou += b.Baotou
	a.Melds += b.Melds
}

type roundTempoAgg struct {
	Rounds             int
	ReachedTenpai      int
	FirstTenpaiTurnSum float64
	FirstTenpaiUkeSum  float64
	FirstTenpaiBT      int
	TenpaiWon          int
	TenpaiToHuTurns    float64
	ReachedBT          int
	FirstBTTurnSum     float64
	FirstMeldCnt       int
	FirstMeldTurnSum   float64
	WonRounds          int
	WinTurnSum         float64
	ScoreSum           float64
}

func (a *roundTempoAgg) merge(b *roundTempoAgg) {
	a.Rounds += b.Rounds
	a.ReachedTenpai += b.ReachedTenpai
	a.FirstTenpaiTurnSum += b.FirstTenpaiTurnSum
	a.FirstTenpaiUkeSum += b.FirstTenpaiUkeSum
	a.FirstTenpaiBT += b.FirstTenpaiBT
	a.TenpaiWon += b.TenpaiWon
	a.TenpaiToHuTurns += b.TenpaiToHuTurns
	a.ReachedBT += b.ReachedBT
	a.FirstBTTurnSum += b.FirstBTTurnSum
	a.FirstMeldCnt += b.FirstMeldCnt
	a.FirstMeldTurnSum += b.FirstMeldTurnSum
	a.WonRounds += b.WonRounds
	a.WinTurnSum += b.WinTurnSum
	a.ScoreSum += b.ScoreSum
}

type disagreeExample struct {
	Category   string
	Player     string
	GameID     string
	RoundNo    int
	Turn       int
	Wall       int
	Role       string
	Jokers     int
	Melds      int
	HandStr    string
	ActStr     string
	RLStr      string
	V8Str      string
	DeltaInfo  string
	RoundScore int
	ImpactAbs  float64
}

type groupAudit struct {
	DiscAll     discAgg
	DiscByKey   map[string]*discAgg
	RespByKey   map[string]*respAgg
	HuByKey     map[string]*huAgg
	GangByKey   map[string]*gangAgg
	TurnCurve   [14]turnProg
	TempoByKey  map[string]*roundTempoAgg
	DisagreeCnt map[string]int
	Examples    []disagreeExample
}

func newGroupAudit() *groupAudit {
	return &groupAudit{
		DiscByKey:   make(map[string]*discAgg),
		RespByKey:   make(map[string]*respAgg),
		HuByKey:     make(map[string]*huAgg),
		GangByKey:   make(map[string]*gangAgg),
		TempoByKey:  make(map[string]*roundTempoAgg),
		DisagreeCnt: make(map[string]int),
	}
}

func (g *groupAudit) disc(k string) *discAgg {
	v, ok := g.DiscByKey[k]
	if !ok {
		v = &discAgg{}
		g.DiscByKey[k] = v
	}
	return v
}
func (g *groupAudit) resp(k string) *respAgg {
	v, ok := g.RespByKey[k]
	if !ok {
		v = &respAgg{}
		g.RespByKey[k] = v
	}
	return v
}
func (g *groupAudit) hu(k string) *huAgg {
	v, ok := g.HuByKey[k]
	if !ok {
		v = &huAgg{}
		g.HuByKey[k] = v
	}
	return v
}
func (g *groupAudit) gang(k string) *gangAgg {
	v, ok := g.GangByKey[k]
	if !ok {
		v = &gangAgg{}
		g.GangByKey[k] = v
	}
	return v
}
func (g *groupAudit) tempo(k string) *roundTempoAgg {
	v, ok := g.TempoByKey[k]
	if !ok {
		v = &roundTempoAgg{}
		g.TempoByKey[k] = v
	}
	return v
}

func (g *groupAudit) merge(o *groupAudit) {
	g.DiscAll.merge(&o.DiscAll)
	for k, v := range o.DiscByKey {
		g.disc(k).merge(v)
	}
	for k, v := range o.RespByKey {
		g.resp(k).merge(v)
	}
	for k, v := range o.HuByKey {
		g.hu(k).merge(v)
	}
	for k, v := range o.GangByKey {
		g.gang(k).merge(v)
	}
	for i := range g.TurnCurve {
		g.TurnCurve[i].merge(&o.TurnCurve[i])
	}
	for k, v := range o.TempoByKey {
		g.tempo(k).merge(v)
	}
	for k, v := range o.DisagreeCnt {
		g.DisagreeCnt[k] += v
	}
	g.Examples = append(g.Examples, o.Examples...)
}

// computeRemCounts reconstructs publicly visible remaining unseen tile counts.
func computeRemCounts(v *mathai.GameView) (rem mathai.Counts, totalRem int) {
	for t := range rlfeat.NumTiles {
		rem[t] = 4
	}
	sub := func(t mathai.Tile) {
		if t >= 0 && int(t) < rlfeat.NumTiles && rem[t] > 0 {
			rem[t]--
		}
	}
	for t := range rlfeat.NumTiles {
		for range v.Hand[t] {
			sub(mathai.Tile(t))
		}
	}
	for s := range 4 {
		for _, m := range v.Melds[s] {
			for i := range int(m.Len) {
				sub(m.Tiles[i])
			}
		}
		for _, d := range v.Discards[s] {
			sub(d)
		}
	}
	for t := range rlfeat.NumTiles {
		totalRem += int(rem[t])
	}
	return rem, totalRem
}

func deficitAddAudit(h13 *mathai.Counts, ctx *mathai.HandSuitCtx, t mathai.Tile, needMelds int) (stdDef, btDef int) {
	su := t.Suit()
	var sd mathai.SuitDeficit
	if su < 3 {
		var sc [9]uint8
		copy(sc[:], h13[su*9:su*9+9])
		sc[t.Rank()]++
		sd = mathai.LookupSuitDeficit(sc[:])
	} else {
		var hc [6]uint8
		copy(hc[:], h13[27:33])
		hc[t.Rank()]++
		sd = mathai.LookupHonorDeficit(hc[:])
	}
	comp := &ctx.Comp[su]
	best0, best1 := 31, 31
	for i := 0; i <= needMelds; i++ {
		j := needMelds - i
		if v := int(sd.D0[i]) + int(comp.MeldOnly[j]); v < best0 {
			best0 = v
		}
		if v := int(sd.D1[i]) + int(comp.MeldOnly[j]); v < best1 {
			best1 = v
		}
		if v := int(sd.D0[i]) + int(comp.MeldPair[j]); v < best1 {
			best1 = v
		}
	}
	return best1, best0
}

// evalUkeireAudit computes exact 1-step standard ukeire, baotou ukeire, and tenpai fan-weighted win density.
func evalUkeireAudit(
	h13 *mathai.Counts,
	ev *mathai.Hand13Eval,
	rem *mathai.Counts,
	openMelds int,
	cfg mathai.RuleConfig,
	totalRem int,
) (stdUke int, btUke int, sumFan float64) {
	ctx := mathai.NewHandSuitCtx(h13)
	needMelds := 4 - openMelds
	j := int(h13[mathai.TileBai])

	if ev.Baotou {
		stdUke = totalRem
		btUke = totalRem
		for t := range rlfeat.NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			hu := ctx.EvalHuAfterDraw(h13, mathai.Tile(t), openMelds, 0, 0, cfg)
			if hu.CanHu {
				sumFan += float64(r * hu.Fan)
			}
		}
		return stdUke, btUke, sumFan
	}
	if ev.MinShanten == 0 {
		for t := range rlfeat.NumTiles {
			r := int(rem[t])
			if r == 0 || h13[t] >= 4 {
				continue
			}
			tt := mathai.Tile(t)
			hu := ctx.EvalHuAfterDraw(h13, tt, openMelds, 0, 0, cfg)
			if hu.CanHu {
				stdUke += r
				sumFan += float64(r * hu.Fan)
			}
			if ev.StdBTShanten == 1 && (t == int(mathai.TileBai) || (j > 0 && func() bool {
				_, bd := deficitAddAudit(h13, &ctx, tt, needMelds)
				return bd <= j-1
			}())) {
				btUke += r
			}
		}
		return stdUke, btUke, sumFan
	}

	baseStdDef := ev.StdShanten + 1 + j
	baseBTDef := ev.StdBTShanten + max(j-1, 0)
	if j == 0 {
		baseBTDef = ev.StdBTShanten - 1
	}
	for t := range rlfeat.NumTiles {
		r := int(rem[t])
		if r == 0 || h13[t] >= 4 {
			continue
		}
		if t == int(mathai.TileBai) {
			stdUke += r
			btUke += r
			continue
		}
		stdDef14, btDef14 := deficitAddAudit(h13, &ctx, mathai.Tile(t), needMelds)
		if stdDef14 < baseStdDef {
			stdUke += r
		}
		if btDef14 < baseBTDef {
			btUke += r
		}
	}
	return stdUke, btUke, 0
}

// evalTwoStepScore computes expected tenpai wait-width after 1 improving draw + optimal discard
// for 1-shanten hands (measures good-shape vs bad-shape tile efficiency!).
func evalTwoStepScore(h13 *mathai.Counts, ev *mathai.Hand13Eval, rem *mathai.Counts, openMelds int, cfg mathai.RuleConfig, totalRem int) float64 {
	if ev.StdShanten != 1 {
		return 0
	}
	ctx := mathai.NewHandSuitCtx(h13)
	needMelds := 4 - openMelds
	j := int(h13[mathai.TileBai])
	baseStdDef := ev.StdShanten + 1 + j
	score := 0.0
	for t := range rlfeat.NumTiles {
		r := int(rem[t])
		if r == 0 || h13[t] >= 4 {
			continue
		}
		improves := t == int(mathai.TileBai)
		if !improves {
			stdDef14, _ := deficitAddAudit(h13, &ctx, mathai.Tile(t), needMelds)
			improves = stdDef14 < baseStdDef
		}
		if !improves {
			continue
		}
		h14 := *h13
		h14[t]++
		rem2 := *rem
		rem2[t]--
		ctx14 := mathai.NewHandSuitCtx(&h14)
		bestWait := 0.0
		for d := range rlfeat.NumTiles {
			if h14[d] == 0 {
				continue
			}
			ev2 := ctx14.EvalAfterDiscard(&h14, mathai.Tile(d), openMelds)
			if ev2.MinShanten != 0 {
				continue
			}
			if ev2.Baotou {
				w := float64(totalRem-1) * 1.5
				if w > bestWait {
					bestWait = w
				}
				continue
			}
			h13b := h14
			h13b[d]--
			u, _, _ := evalUkeireAudit(&h13b, &ev2, &rem2, openMelds, cfg, totalRem-1)
			if float64(u) > bestWait {
				bestWait = float64(u)
			}
		}
		score += float64(r) * bestWait
	}
	return score / 100.0
}

func actionV8EV(ev *mathai.ActionEVResult, id int) (float64, bool) {
	switch {
	case id >= rlfeat.ActIDDiscardBase && id < rlfeat.ActIDDiscardBase+rlfeat.NumTiles:
		t := id - rlfeat.ActIDDiscardBase
		return ev.DiscardEV[t], ev.DiscardSet[t]
	case id == rlfeat.ActIDHu:
		return ev.HuEV, ev.HuSet
	case id == rlfeat.ActIDPass:
		return ev.PassEV, ev.PassSet
	case id == rlfeat.ActIDPeng:
		return ev.PengEV, ev.PengSet
	case id == rlfeat.ActIDChiLow:
		return ev.ChiEV[0], ev.ChiSet[0]
	case id == rlfeat.ActIDChiMid:
		return ev.ChiEV[1], ev.ChiSet[1]
	case id == rlfeat.ActIDChiHigh:
		return ev.ChiEV[2], ev.ChiSet[2]
	case id == rlfeat.ActIDMingGang:
		return ev.MingGangEV, ev.MingGangSet
	case id >= rlfeat.ActIDSelfGangBase && id < rlfeat.ActIDSelfGangBase+int(mathai.TileBai):
		t := id - rlfeat.ActIDSelfGangBase
		return ev.SelfGangEV[t], ev.SelfGangSet[t]
	}
	return 0, false
}

func formatHandCompact(h mathai.Counts) string {
	var parts []string
	for t := range rlfeat.NumTiles {
		for range h[t] {
			parts = append(parts, mathai.Tile(t).String())
		}
	}
	return strings.Join(parts, " ")
}

func formatActionID(v *mathai.GameView, id int) string {
	if act, ok := rlfeat.IDToAction(v, id); ok {
		switch act.Kind {
		case mathai.ActDiscard:
			return "Dis:" + act.Tile.String()
		case mathai.ActHu:
			return "Hu"
		case mathai.ActPass:
			return "Pass"
		case mathai.ActPeng:
			return "Peng:" + act.Tile.String()
		case mathai.ActChi:
			return fmt.Sprintf("Chi(%s+%s)", act.ChiTiles[0].String(), act.ChiTiles[1].String())
		case mathai.ActMingGang:
			return "MingGang:" + act.Tile.String()
		case mathai.ActAnGang:
			return "AnGang:" + act.Tile.String()
		case mathai.ActBuGang:
			return "BuGang:" + act.Tile.String()
		}
	}
	return fmt.Sprintf("id=%d", id)
}

func postMeldBestShAndUke(h14 *mathai.Counts, newOpenMelds int, rem *mathai.Counts, cfg mathai.RuleConfig, totalRem int) (bestMinSh int, bestBTSh int, anyBT bool, bestUke int) {
	ctx := mathai.NewHandSuitCtx(h14)
	bestMinSh, bestBTSh = 99, 99
	for t := range rlfeat.NumTiles {
		if h14[t] == 0 {
			continue
		}
		ev := ctx.EvalAfterDiscard(h14, mathai.Tile(t), newOpenMelds)
		if ev.MinShanten < bestMinSh {
			bestMinSh = ev.MinShanten
		}
		if ev.MinBTShanten < bestBTSh {
			bestBTSh = ev.MinBTShanten
		}
		if ev.Baotou {
			anyBT = true
		}
	}
	for t := range rlfeat.NumTiles {
		if h14[t] == 0 {
			continue
		}
		ev := ctx.EvalAfterDiscard(h14, mathai.Tile(t), newOpenMelds)
		if ev.MinShanten == bestMinSh {
			h13 := *h14
			h13[t]--
			u, _, _ := evalUkeireAudit(&h13, &ev, rem, newOpenMelds, cfg, totalRem)
			if u > bestUke {
				bestUke = u
			}
		}
	}
	return bestMinSh, bestBTSh, anyBT, bestUke
}

// RunSliceAudit executes frame-level forensic slicing across archived replays.
func RunSliceAudit(opts SliceAuditOptions) (string, error) {
	if opts.MyName == "" {
		opts.MyName = "hachimitsu"
	}
	if opts.Workers <= 0 {
		opts.Workers = runtime.NumCPU()
	}
	var files []string
	for _, rawDir := range strings.Split(opts.ReplayDir, ",") {
		d := strings.TrimSpace(rawDir)
		if d == "" {
			continue
		}
		m, err := filepath.Glob(filepath.Join(d, "*.json"))
		if err != nil {
			return "", err
		}
		files = append(files, m...)
	}
	sort.Strings(files)
	if len(files) == 0 {
		return "", fmt.Errorf("no replay files found in %s", opts.ReplayDir)
	}

	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	var eng *rlinfer.Engine
	if strings.TrimSpace(opts.ModelPath) != "" {
		var err error
		eng, err = rlinfer.NewEngine(opts.ModelPath, rlinfer.Options{})
		if err != nil {
			return "", fmt.Errorf("load model: %w", err)
		}
		defer eng.Close()
	}

	groupNames := []string{"hachimitsu", "TopApex", "OtherOpps"}
	// Also track individual apex players!
	indivNames := make([]string, 0, len(opts.ApexPlayers))
	for nm := range opts.ApexPlayers {
		indivNames = append(indivNames, nm)
	}
	sort.Strings(indivNames)
	allKeys := append(append([]string{}, groupNames...), indivNames...)

	numW := min(opts.Workers, len(files))
	workerAudits := make([]map[string]*groupAudit, numW)
	for w := range numW {
		workerAudits[w] = make(map[string]*groupAudit, len(allKeys))
		for _, k := range allKeys {
			workerAudits[w][k] = newGroupAudit()
		}
	}

	jobs := make(chan string, len(files))
	for _, f := range files {
		jobs <- f
	}
	close(jobs)

	cfg := mathai.DefaultRuleConfig()
	var wg sync.WaitGroup
	wg.Add(numW)
	for wID := range numW {
		go func(wid int) {
			defer wg.Done()
			v8 := mathai.NewMathSolver()
			auds := workerAudits[wid]
			var rlPlayer *rlinfer.RLPlayer
			if eng != nil {
				rlPlayer = rlinfer.NewRLPlayer("rl_v3", eng)
			}

			for fp := range jobs {
				raw, err := os.ReadFile(fp)
				if err != nil {
					continue
				}
				var rf replayDocFull
				if err := json.Unmarshal(raw, &rf); err != nil || len(rf.Seats) != 4 || len(rf.Blocks) == 0 {
					continue
				}
				names := [4]string{rf.Seats[0].Name, rf.Seats[1].Name, rf.Seats[2].Name, rf.Seats[3].Name}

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

				var scores [4]int
				for _, rno := range rnos {
					rd := byR[rno]
					if len(rd.startHands) != 4 || rd.dealer < 0 || rd.dealer >= 4 {
						continue
					}
					var endSc [4]int
					winner := -1
					isDraw := false
					for _, e := range rd.events {
						if e.Type == "round_ended" {
							var ed struct {
								Scores []int `json:"scores"`
								Draw   bool  `json:"draw"`
							}
							_ = json.Unmarshal(e.Data, &ed)
							if len(ed.Scores) == 4 {
								copy(endSc[:], ed.Scores)
							}
							isDraw = ed.Draw
							if !isDraw {
								winner = e.Seat
							}
						}
					}

					var hands [4]mathai.Counts
					dealerDrawn := mathai.NoTile
					dealerPreBT := false
					var startJ [4]int
					for s := range 4 {
						sh := rd.startHands[s]
						if s == rd.dealer && len(sh) == 14 {
							for i := range 13 {
								if t, err := mathai.ParseTile(sh[i]); err == nil {
									hands[s][t]++
								}
							}
							dealerPreBT = mathai.EvaluateHand13(&hands[s], 0).Baotou
							if t, err := mathai.ParseTile(sh[13]); err == nil {
								dealerDrawn = t
								hands[s][t]++
							}
						} else {
							for _, ts := range sh {
								if t, err := mathai.ParseTile(ts); err == nil {
									hands[s][t]++
								}
							}
						}
						startJ[s] = int(hands[s][mathai.TileBai])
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
						for s := range 4 {
							if s == viewer {
								continue
							}
							hasExposedAn := false
							for _, m := range melds[s] {
								if m.Kind == mathai.MeldAnGang && m.Len > 0 {
									hasExposedAn = true
									break
								}
							}
							if !hasExposedAn {
								continue
							}
							cp := make([]mathai.Meld, len(melds[s]))
							copy(cp, melds[s])
							for i := range cp {
								if cp[i].Kind == mathai.MeldAnGang {
									cp[i].Tiles = [4]mathai.Tile{}
									cp[i].Len = 0
								}
							}
							out[s] = cp
						}
						return out
					}

					var seatTurns [4]int
					var firstTenpaiTurn [4]int
					var firstTenpaiUke [4]int
					var firstTenpaiBT [4]bool
					var firstBTTurn [4]int
					var firstMeldTurn [4]int
					for s := range 4 {
						firstTenpaiTurn[s] = -1
						firstBTTurn[s] = -1
						firstMeldTurn[s] = -1
					}

					targetsFor := func(seat int) []*groupAudit {
						nm := names[seat]
						if nm == opts.MyName {
							return []*groupAudit{auds["hachimitsu"]}
						}
						if opts.ApexPlayers[nm] {
							if ind, ok := auds[nm]; ok {
								return []*groupAudit{auds["TopApex"], ind}
							}
							return []*groupAudit{auds["TopApex"]}
						}
						return []*groupAudit{auds["OtherOpps"]}
					}

					analyzeFrame := func(seat int, v *mathai.GameView, act mathai.Action) {
						v.Melds = publicMeldsFor(seat)
						actID, ok := rlfeat.ActionToID(v, act)
						if !ok {
							return
						}
						var mask [rlfeat.NumActions]uint8
						rlfeat.EncodeLegalMask(v, mask[:])
						if mask[actID] != 1 {
							return
						}
						// Check if multiple actions are legal (skip trivial forced 1-choice frames except CanHu)
						legalCnt := 0
						for i := range rlfeat.NumActions {
							if mask[i] == 1 {
								legalCnt++
							}
						}
						if legalCnt <= 1 {
							return
						}

						tgts := targetsFor(seat)
						roleStr := "Non"
						if seat == rd.dealer {
							roleStr = "Dlr"
						}
						jCnt := int(v.Hand[mathai.TileBai])
						jStr := "J2+"
						if jCnt == 0 {
							jStr = "J0"
						} else if jCnt == 1 {
							jStr = "J1"
						}
						turn := seatTurns[seat]
						tBucket := "T9+"
						if turn <= 4 {
							tBucket = "T1-4"
						} else if turn <= 8 {
							tBucket = "T5-8"
						}
						rem, totalRem := computeRemCounts(v)
						openMelds := len(v.Melds[seat])

						// Counterfactual predictions from RL v3 ONNX and Frozen V8
						rlID := -1
						if rlPlayer != nil {
							rlAct := rlPlayer.Decide(v)
							if id, ok2 := rlfeat.ActionToID(v, rlAct); ok2 {
								rlID = id
							}
						}
						v8Res := v8.DecideWithEV(v)
						v8ID, _ := rlfeat.ActionToID(v, v8Res.Action)
						bestV8EV, _ := actionV8EV(&v8Res, v8ID)
						actV8EV, hasActEV := actionV8EV(&v8Res, actID)
						rlV8EV, hasRLEV := actionV8EV(&v8Res, rlID)

						if v.Phase == "draw" {
							// Check if Hu is legal!
							if mask[rlfeat.ActIDHu] == 1 {
								var h13 mathai.Counts
								h13 = v.Hand
								if v.DrawnTile != mathai.NoTile && h13[v.DrawnTile] > 0 {
									h13[v.DrawnTile]--
								}
								huRes := mathai.EvaluateHu(&h13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, cfg)
								preBT := v.PreDrawBaotou || (v.CatchPlay && v.GodDiscarderSeat == v.Seat)
								piaoLegal := mask[rlfeat.ActIDDiscardBase+int(mathai.TileBai)] == 1 && mathai.IsPiaoDiscard(&v.Hand, preBT, openMelds)
								fanKey := "Fan4+"
								if huRes.Fan <= 1 {
									fanKey = "Fan1"
								} else if huRes.Fan == 2 {
									fanKey = "Fan2"
								}
								wallKey := "WallMid"
								if v.WallRemaining > 50 {
									wallKey = "WallEarly"
								} else if v.WallRemaining < 25 {
									wallKey = "WallLate"
								}
								keys := []string{"ALL", fanKey, roleStr, jStr, wallKey}
								if piaoLegal {
									keys = append(keys, "PiaoLegal", "PiaoLegal_"+fanKey, "PiaoLegal_"+roleStr)
								}
								isPiaoAct := act.Kind == mathai.ActDiscard && act.Tile == mathai.TileBai && piaoLegal
								rlIsPiao := rlID == rlfeat.ActIDDiscardBase+int(mathai.TileBai) && piaoLegal
								v8IsPiao := v8ID == rlfeat.ActIDDiscardBase+int(mathai.TileBai) && piaoLegal
								for _, g := range tgts {
									for _, k := range keys {
										ha := g.hu(k)
										ha.N++
										if actID == rlfeat.ActIDHu {
											ha.HuCnt++
											ha.HuScoreSum += float64(endSc[seat])
										} else if isPiaoAct {
											ha.PiaoCnt++
											ha.PiaoScoreSum += float64(endSc[seat])
										} else {
											ha.OtherRejCnt++
											ha.RejScoreSum += float64(endSc[seat])
										}
										if rlID == rlfeat.ActIDHu {
											ha.RLHuCnt++
										} else if rlIsPiao {
											ha.RLPiaoCnt++
										}
										if v8ID == rlfeat.ActIDHu {
											ha.V8HuCnt++
										} else if v8IsPiao {
											ha.V8PiaoCnt++
										}
									}
									if rlID >= 0 && actID != rlID {
										cat := fmt.Sprintf("CanHu:%s_vs_RL:%s", formatActionID(v, actID), formatActionID(v, rlID))
										if isPiaoAct && rlID == rlfeat.ActIDHu {
											cat = "CanHu:ApexPiao_vs_RLHu"
										} else if actID == rlfeat.ActIDHu && rlIsPiao {
											cat = "CanHu:ApexHu_vs_RLPiao"
										}
										g.DisagreeCnt[cat]++
										if len(g.Examples) < 200 && piaoLegal && (isPiaoAct || rlIsPiao) {
											g.Examples = append(g.Examples, disagreeExample{
												Category: cat, Player: names[seat], GameID: rf.GameID, RoundNo: rno,
												Turn: turn, Wall: v.WallRemaining, Role: roleStr, Jokers: jCnt, Melds: openMelds,
												HandStr: formatHandCompact(v.Hand), ActStr: formatActionID(v, actID),
												RLStr: formatActionID(v, rlID), V8Str: formatActionID(v, v8ID),
												DeltaInfo: fmt.Sprintf("HuFan=%d dEV=%.2f", huRes.Fan, actV8EV-rlV8EV),
												RoundScore: endSc[seat], ImpactAbs: math.Abs(float64(endSc[seat])) + 10.0,
											})
										}
									}
								}
							}

							// Check legal SelfGang (AnGang / BuGang) opportunities
							for gt := range int(mathai.TileBai) {
								gid := rlfeat.ActIDSelfGangBase + gt
								if mask[gid] != 1 {
									continue
								}
								kind := "BuGang"
								hAfter := v.Hand
								newMelds := openMelds
								if v.Hand[gt] == 4 {
									kind = "AnGang"
									hAfter[gt] -= 4
									newMelds++
								} else if hAfter[gt] > 0 {
									hAfter[gt]--
								}
								evG := mathai.EvaluateHand13(&hAfter, newMelds)
								pgState := "NonTenpai"
								if evG.Baotou {
									pgState = "PostBT"
								} else if evG.MinShanten == 0 {
									pgState = "PostTenpai"
								}
								keys := []string{kind + "_ALL", kind + "_" + pgState, kind + "_" + jStr}
								for _, g := range tgts {
									for _, k := range keys {
										ga := g.gang(k)
										ga.N++
										if actID == gid {
											ga.Called++
										}
										if rlID == gid {
											ga.RLCalled++
										}
										if v8ID == gid {
											ga.V8Called++
										}
										if (actID == gid) == (rlID == gid) {
											ga.AgreeRL++
										}
									}
								}
							}

							// Discard tile-efficiency audit (when actual action is a Discard and NOT CanHu)
							if act.Kind == mathai.ActDiscard && mask[rlfeat.ActIDHu] == 0 {
								ctx14 := mathai.NewHandSuitCtx(&v.Hand)
								bestStdSh, bestMinSh, bestBTSh := 99, 99, 99
								var candEv [rlfeat.NumTiles]mathai.Hand13Eval
								var candUke [rlfeat.NumTiles]int
								var candBTUke [rlfeat.NumTiles]int
								var candFan [rlfeat.NumTiles]float64
								var valid [rlfeat.NumTiles]bool
								for t := range rlfeat.NumTiles {
									if mask[rlfeat.ActIDDiscardBase+t] == 0 || v.Hand[t] == 0 {
										continue
									}
									ev := ctx14.EvalAfterDiscard(&v.Hand, mathai.Tile(t), openMelds)
									candEv[t] = ev
									valid[t] = true
									if ev.StdShanten < bestStdSh {
										bestStdSh = ev.StdShanten
									}
									if ev.MinShanten < bestMinSh {
										bestMinSh = ev.MinShanten
									}
									if ev.StdBTShanten < bestBTSh {
										bestBTSh = ev.StdBTShanten
									}
								}
								bestUkeAtBestStd := -1
								bestBTUkeAtBestBT := -1
								for t := range rlfeat.NumTiles {
									if !valid[t] {
										continue
									}
									ev := candEv[t]
									if ev.StdShanten <= bestStdSh+1 || ev.StdBTShanten <= bestBTSh+1 || ev.MinShanten == 0 || t == int(act.Tile) || (rlID >= 0 && rlID < rlfeat.NumTiles && t == rlID) {
										h13 := v.Hand
										h13[t]--
										u, btu, sf := evalUkeireAudit(&h13, &ev, &rem, openMelds, cfg, totalRem)
										candUke[t] = u
										candBTUke[t] = btu
										candFan[t] = sf
										if ev.StdShanten == bestStdSh && u > bestUkeAtBestStd {
											bestUkeAtBestStd = u
										}
										if ev.StdBTShanten == bestBTSh && btu > bestBTUkeAtBestBT {
											bestBTUkeAtBestBT = btu
										}
									}
								}

								at := int(act.Tile)
								aev := candEv[at]
								ukeLoss := 0.0
								if aev.StdShanten == bestStdSh && bestUkeAtBestStd >= 0 {
									ukeLoss = float64(bestUkeAtBestStd - candUke[at])
								} else if bestUkeAtBestStd >= 0 {
									ukeLoss = float64(bestUkeAtBestStd) // sacrificed shanten
								}
								btLoss := 0.0
								if aev.StdBTShanten == bestBTSh && bestBTUkeAtBestBT >= 0 {
									btLoss = float64(bestBTUkeAtBestBT - candBTUke[at])
								}
								evLoss := 0.0
								if hasActEV && !math.IsInf(bestV8EV, 0) && !math.IsNaN(bestV8EV) && !math.IsInf(actV8EV, 0) && !math.IsNaN(actV8EV) {
									evLoss = math.Max(0, bestV8EV-actV8EV)
								}
								rlEvLoss := 0.0
								if hasRLEV && !math.IsInf(bestV8EV, 0) && !math.IsNaN(bestV8EV) && !math.IsInf(rlV8EV, 0) && !math.IsNaN(rlV8EV) {
									rlEvLoss = math.Max(0, bestV8EV-rlV8EV)
								}

								// 2-step good-shape audit on StdShanten == 1 (only when >=2 tied bestStdSh discards exist!)
								do2Step := bestStdSh == 1 && aev.StdShanten == 1
								best2S, act2S, rl2S := 0.0, 0.0, 0.0
								if do2Step {
									cnt1 := 0
									for t := range rlfeat.NumTiles {
										if valid[t] && candEv[t].StdShanten == 1 {
											cnt1++
										}
									}
									if cnt1 >= 2 {
										for t := range rlfeat.NumTiles {
											if valid[t] && candEv[t].StdShanten == 1 {
												h13 := v.Hand
												h13[t]--
												s2 := evalTwoStepScore(&h13, &candEv[t], &rem, openMelds, cfg, totalRem)
												if s2 > best2S {
													best2S = s2
												}
												if t == at {
													act2S = s2
												}
												if rlID == t {
													rl2S = s2
												}
											}
										}
									} else {
										do2Step = false
									}
								}

								shKey := fmt.Sprintf("Sh%d", min(bestMinSh, 3))
								if bestMinSh >= 3 {
									shKey = "Sh3+"
								}
								keys := []string{shKey, jStr, roleStr, tBucket, roleStr + "_" + jStr, shKey + "_" + jStr, shKey + "_" + roleStr}
								rlIsDisc := rlID >= 0 && rlID < rlfeat.NumTiles && valid[rlID]

								// Update turn curve & first-tenpai tracking
								if turn >= 1 && turn < len(auds["hachimitsu"].TurnCurve) {
									for _, g := range tgts {
										tc := &g.TurnCurve[turn]
										tc.N++
										tc.MinSh += float64(aev.MinShanten)
										tc.StdSh += float64(aev.StdShanten)
										tc.BTSh += float64(aev.StdBTShanten)
										tc.Melds += float64(openMelds)
										if aev.MinShanten == 0 {
											tc.Tenpai++
										}
										if aev.Baotou {
											tc.Baotou++
										}
									}
								}
								if aev.MinShanten == 0 && firstTenpaiTurn[seat] < 0 {
									firstTenpaiTurn[seat] = turn
									firstTenpaiUke[seat] = candUke[at]
									firstTenpaiBT[seat] = aev.Baotou
								}
								if aev.Baotou && firstBTTurn[seat] < 0 {
									firstBTTurn[seat] = turn
								}

								updDisc := func(da *discAgg) {
									da.N++
									if aev.StdShanten == bestStdSh {
										da.OptStdSh++
									}
									if aev.MinShanten == bestMinSh {
										da.OptMinSh++
									}
									if aev.StdShanten == bestStdSh && candUke[at] == bestUkeAtBestStd {
										da.OptUke++
									}
									if aev.StdBTShanten == bestBTSh {
										da.OptBTSh++
									}
									if actID == v8ID {
										da.OptV8++
										da.AgreeV8++
									}
									if actID == rlID {
										da.AgreeRL++
									}
									da.UkeLossSum += ukeLoss
									da.BTUkeLossSum += btLoss
									da.V8EVLossSum += evLoss
									da.RLV8EVLossSum += rlEvLoss
									if rlIsDisc {
										da.UkeDiffVsRLSum += float64(candUke[at] - candUke[rlID])
									}
									if do2Step {
										da.TwoStepN++
										if act2S >= best2S-1e-6 {
											da.OptTwoStep++
										}
										da.TwoStepLossSum += math.Max(0, best2S-act2S)
										if rlIsDisc && candEv[rlID].StdShanten == 1 {
											da.TwoStepDiffRL += act2S - rl2S
										}
									}
									if bestMinSh == 0 && aev.MinShanten == 0 {
										da.TenpaiN++
										da.TenpaiUkeSum += float64(candUke[at])
										da.TenpaiFanSum += candFan[at]
										if aev.Baotou {
											da.TenpaiBT++
										}
										if rlIsDisc {
											da.TenpaiRLUkeSum += float64(candUke[rlID])
											if candEv[rlID].Baotou {
												da.TenpaiRLBT++
											}
										}
									}
								}
								for _, g := range tgts {
									updDisc(&g.DiscAll)
									for _, k := range keys {
										updDisc(g.disc(k))
									}
									if rlIsDisc && actID != rlID {
										// Classify disagreement!
										rEv := candEv[rlID]
										var cat string
										switch {
										case aev.MinShanten < rEv.MinShanten:
											cat = "Disc:ActualFasterShanten"
										case aev.MinShanten > rEv.MinShanten:
											if aev.Baotou && !rEv.Baotou {
												cat = "Disc:ActualKeepBaotouOverShanten"
											} else if aev.QiduiShanten < rEv.QiduiShanten {
												cat = "Disc:ActualKeepQiduiOverStd"
											} else {
												cat = "Disc:ActualSlowerShanten(DefenseOrValue)"
											}
										case candUke[at] > candUke[rlID]+2:
											cat = "Disc:SameSh_ActualHigherUke(+3+)"
										case candUke[rlID] > candUke[at]+2:
											cat = "Disc:SameSh_RLHigherUke(+3+)"
										default:
											cat = "Disc:SameSh_NearTieUke"
										}
										g.DisagreeCnt[cat]++
										if len(g.Examples) < 200 && hasActEV && hasRLEV && math.Abs(actV8EV-rlV8EV) >= 1.2 {
											g.Examples = append(g.Examples, disagreeExample{
												Category: cat, Player: names[seat], GameID: rf.GameID, RoundNo: rno,
												Turn: turn, Wall: v.WallRemaining, Role: roleStr, Jokers: jCnt, Melds: openMelds,
												HandStr: formatHandCompact(v.Hand), ActStr: formatActionID(v, actID),
												RLStr: formatActionID(v, rlID), V8Str: formatActionID(v, v8ID),
												DeltaInfo: fmt.Sprintf("Sh=%d/%d Uke=%d/%d V8dEV=%+.2f", aev.MinShanten, rEv.MinShanten, candUke[at], candUke[rlID], actV8EV-rlV8EV),
												RoundScore: endSc[seat], ImpactAbs: math.Abs(actV8EV - rlV8EV),
											})
										}
									}
								}
							}
						} else if v.Phase == "response_peng" || v.Phase == "response_chi" {
							// Response-phase call selectivity audit!
							curEv := mathai.EvaluateHand13(&v.Hand, openMelds)
							curUke, _, _ := evalUkeireAudit(&v.Hand, &curEv, &rem, openMelds, cfg, totalRem)
							d := v.LastDiscard

							// Evaluate best meld option available in this window
							bestPostSh := 99
							bestPostUke := 0
							postBT := false
							if v.Phase == "response_peng" && mask[rlfeat.ActIDPeng] == 1 {
								h := v.Hand
								h[d] -= 2
								ps, _, bt, pu := postMeldBestShAndUke(&h, openMelds+1, &rem, cfg, totalRem)
								bestPostSh, bestPostUke, postBT = ps, pu, bt
							} else if v.Phase == "response_chi" {
								for ci := range 3 {
									cid := rlfeat.ActIDChiLow + ci
									if mask[cid] != 1 {
										continue
									}
									h := v.Hand
									switch ci {
									case 0:
										h[d-2]--
										h[d-1]--
									case 1:
										h[d-1]--
										h[d+1]--
									case 2:
										h[d+1]--
										h[d+2]--
									}
									ps, _, bt, pu := postMeldBestShAndUke(&h, openMelds+1, &rem, cfg, totalRem)
									if ps < bestPostSh || (ps == bestPostSh && pu > bestPostUke) {
										bestPostSh, bestPostUke, postBT = ps, pu, bt
									}
								}
							}

							shGain := curEv.MinShanten - bestPostSh // +1 means improves shanten by 1
							shGainKey := "ShSame"
							if shGain >= 1 {
								shGainKey = "ShGain1+"
							} else if shGain < 0 {
								shGainKey = "ShWorse"
							}
							ukeDelta := bestPostUke - curUke
							ukeKey := "UkeFlat"
							if ukeDelta >= 3 {
								ukeKey = "UkeGrow"
							} else if ukeDelta <= -3 {
								ukeKey = "UkeShrink"
							}
							pType := "Peng"
							if v.Phase == "response_chi" {
								pType = "Chi"
							}
							called := actID != rlfeat.ActIDPass
							rlCalled := rlID >= 0 && rlID != rlfeat.ActIDPass
							v8Called := v8ID >= 0 && v8ID != rlfeat.ActIDPass

							keys := []string{
								pType + "_ALL",
								pType + "_" + roleStr,
								pType + "_" + jStr,
								pType + "_" + tBucket,
								pType + "_" + shGainKey,
								pType + "_" + ukeKey,
								pType + "_" + roleStr + "_" + jStr,
								fmt.Sprintf("%s_Melds%d", pType, min(openMelds, 2)),
								fmt.Sprintf("%s_CurSh%d", pType, min(curEv.MinShanten, 3)),
							}
							if postBT {
								keys = append(keys, pType+"_PostBT")
							}
							if bestPostSh == 0 {
								keys = append(keys, pType+"_PostTenpai")
							}
							if openMelds == 0 && curEv.QiduiShanten <= 2 {
								keys = append(keys, pType+"_Qidui2")
							}

							for _, g := range tgts {
								for _, k := range keys {
									ra := g.resp(k)
									ra.N++
									if called {
										ra.Called++
										ra.CalledN++
										ra.RealizedCall += float64(endSc[seat])
									} else {
										ra.PassN++
										ra.RealizedPass += float64(endSc[seat])
									}
									if rlCalled {
										ra.RLCalled++
									}
									if v8Called {
										ra.V8Called++
									}
									if called == rlCalled {
										ra.AgreeRL++
									}
									if called == v8Called {
										ra.AgreeV8++
									}
									if hasActEV && !math.IsInf(actV8EV, 0) && !math.IsNaN(actV8EV) && hasRLEV && !math.IsInf(rlV8EV, 0) && !math.IsNaN(rlV8EV) && !math.IsInf(bestV8EV, 0) {
										ra.ActV8EVSum += actV8EV
										ra.RLV8EVSum += rlV8EV
										ra.BestV8EVSum += bestV8EV
									}
								}
								if rlID >= 0 && called != rlCalled {
									var cat string
									if called && !rlCalled {
										cat = fmt.Sprintf("%s:ActualCall_vs_RLPass(%s,%s)", pType, roleStr, shGainKey)
									} else {
										cat = fmt.Sprintf("%s:ActualPass_vs_RLCall(%s,%s)", pType, roleStr, shGainKey)
									}
									g.DisagreeCnt[cat]++
									finiteEV := hasActEV && hasRLEV && !math.IsInf(actV8EV, 0) && !math.IsInf(rlV8EV, 0)
									if len(g.Examples) < 200 && finiteEV && math.Abs(actV8EV-rlV8EV) >= 1.5 {
										g.Examples = append(g.Examples, disagreeExample{
											Category: cat, Player: names[seat], GameID: rf.GameID, RoundNo: rno,
											Turn: turn, Wall: v.WallRemaining, Role: roleStr, Jokers: jCnt, Melds: openMelds,
											HandStr: formatHandCompact(v.Hand) + " | D=" + d.String(),
											ActStr: formatActionID(v, actID), RLStr: formatActionID(v, rlID), V8Str: formatActionID(v, v8ID),
											DeltaInfo: fmt.Sprintf("CurSh=%d->%d CurUke=%d->%d BT=%v V8dEV=%+.2f", curEv.MinShanten, bestPostSh, curUke, bestPostUke, postBT, actV8EV-rlV8EV),
											RoundScore: endSc[seat], ImpactAbs: math.Abs(actV8EV - rlV8EV),
										})
									}
								}
							}
						}
					}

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

					// Dealer opening draw
					seatTurns[rd.dealer] = 1
					if act, ok, to := findDrawAction(0, rd.dealer); !to && ok {
						v := mathai.GameView{
							Seat: rd.dealer, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
							Hand: hands[rd.dealer], DrawnTile: dealerDrawn, Melds: melds, Discards: disc,
							LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
							Scores: scores, PreDrawBaotou: dealerPreBT,
							ChainCount: 0, ChainPiao: 0, CatchPlay: false, GodDiscarderSeat: -1, Config: cfg,
						}
						analyzeFrame(rd.dealer, &v, act)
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
							wall--
							seatTurns[ev.Seat]++
							if act, ok, to := findDrawAction(ei+1, ev.Seat); !to && ok {
								v := mathai.GameView{
									Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
									Hand: hands[ev.Seat], DrawnTile: t, Melds: melds, Discards: disc,
									LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
									Scores: scores, PreDrawBaotou: preBT,
									ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
									CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
								}
								analyzeFrame(ev.Seat, &v, act)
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

							var respPass [4]bool
							pengSeat, mingGangSeat, chiSeat := -1, -1, -1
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
									analyzeFrame(osSeat, &v, act)
								}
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
										analyzeFrame(osSeat, &v, act)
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
							if firstMeldTurn[ev.Seat] < 0 {
								firstMeldTurn[ev.Seat] = max(seatTurns[ev.Seat], 1)
							}
							for range 2 {
								if hands[ev.Seat][t] > 0 {
									hands[ev.Seat][t]--
								}
							}
							keepPiao := godDisc == ev.Seat
							if !keepPiao {
								chainCount[ev.Seat], chainPiao[ev.Seat], godDisc = 0, 0, -1
							}
							preBTState[ev.Seat] = wasBT || keepPiao
							if act, ok, to := findDrawAction(ei+1, ev.Seat); !to && ok {
								v := mathai.GameView{
									Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
									Hand: hands[ev.Seat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
									LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
									Scores: scores, PreDrawBaotou: preBTState[ev.Seat],
									ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
									CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
								}
								analyzeFrame(ev.Seat, &v, act)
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
							if firstMeldTurn[ev.Seat] < 0 {
								firstMeldTurn[ev.Seat] = max(seatTurns[ev.Seat], 1)
							}
							keepPiao := godDisc == ev.Seat
							if !keepPiao {
								chainCount[ev.Seat], chainPiao[ev.Seat], godDisc = 0, 0, -1
							}
							preBTState[ev.Seat] = wasBT || keepPiao
							if act, ok, to := findDrawAction(ei+1, ev.Seat); !to && ok {
								v := mathai.GameView{
									Seat: ev.Seat, Dealer: rd.dealer, RoundNo: rno, TotalRounds: 8, Phase: "draw",
									Hand: hands[ev.Seat], DrawnTile: mathai.NoTile, Melds: melds, Discards: disc,
									LastDiscard: mathai.NoTile, LastDiscardSeat: -1, WallRemaining: max(wall, 0),
									Scores: scores, PreDrawBaotou: preBTState[ev.Seat],
									ChainCount: chainCount[ev.Seat], ChainPiao: chainPiao[ev.Seat],
									CatchPlay: godDisc >= 0, GodDiscarderSeat: godDisc, Config: cfg,
								}
								analyzeFrame(ev.Seat, &v, act)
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

					// Record per-round tempo summary!
					for s := range 4 {
						jsKey := "JS2+"
						if startJ[s] == 0 {
							jsKey = "JS0"
						} else if startJ[s] == 1 {
							jsKey = "JS1"
						}
						roleKey := "Non"
						if s == rd.dealer {
							roleKey = "Dlr"
						}
						for _, g := range targetsFor(s) {
							for _, k := range []string{"ALL", roleKey, jsKey, roleKey + "_" + jsKey} {
								ta := g.tempo(k)
								ta.Rounds++
								ta.ScoreSum += float64(endSc[s])
								if firstMeldTurn[s] >= 0 {
									ta.FirstMeldCnt++
									ta.FirstMeldTurnSum += float64(firstMeldTurn[s])
								}
								if firstTenpaiTurn[s] >= 0 {
									ta.ReachedTenpai++
									ta.FirstTenpaiTurnSum += float64(firstTenpaiTurn[s])
									ta.FirstTenpaiUkeSum += float64(firstTenpaiUke[s])
									if firstTenpaiBT[s] {
										ta.FirstTenpaiBT++
									}
									if s == winner {
										ta.TenpaiWon++
										ta.TenpaiToHuTurns += float64(max(0, seatTurns[s]-firstTenpaiTurn[s]))
									}
								}
								if firstBTTurn[s] >= 0 {
									ta.ReachedBT++
									ta.FirstBTTurnSum += float64(firstBTTurn[s])
								}
								if s == winner {
									ta.WonRounds++
									ta.WinTurnSum += float64(seatTurns[s])
								}
							}
						}
						scores[s] += endSc[s]
					}
				}
			}
		}(wID)
	}
	wg.Wait()

	merged := make(map[string]*groupAudit, len(allKeys))
	for _, k := range allKeys {
		merged[k] = newGroupAudit()
		for w := range numW {
			merged[k].merge(workerAudits[w][k])
		}
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "============================================================================================================\n")
	fmt.Fprintf(&sb, "FRAME-LEVEL REPLAY SLICE & COUNTERFACTUAL DISAGREEMENT AUDIT (%d tables, model=%s)\n", len(files), filepath.Base(opts.ModelPath))
	fmt.Fprintf(&sb, "============================================================================================================\n")

	// SLICE A: Tempo & Tenpai Speed
	fmt.Fprintf(&sb, "\n[SLICE A] TEMPO, FIRST-MELD TURN, FIRST-TENPAI TURN, TENPAI->HU CONVERSION & WAIT WIDTH\n")
	fmt.Fprintf(&sb, "%-12s %-10s %5s %7s %6s %5s | %6s %6s %6s %5s | %6s %5s | %5s %5s\n",
		"Group", "Slice", "Rds", "Sc/rd", "Win%", "WinT", "Meld%", "1stMT", "Tenp%", "1stTT", "TpUke", "TpBT%", "Tp->W", "Tp2Hu")
	for _, sl := range []string{"ALL", "Dlr", "Non", "JS0", "JS1", "JS2+", "Dlr_JS0", "Dlr_JS1"} {
		for _, gn := range []string{"hachimitsu", "TopApex", "OtherOpps"} {
			ta := merged[gn].tempo(sl)
			if ta.Rounds == 0 {
				continue
			}
			r := float64(ta.Rounds)
			tp := float64(max(1, ta.ReachedTenpai))
			fmt.Fprintf(&sb, "%-12s %-10s %5d %+7.3f %5.1f%% %5.2f | %5.1f%% %6.2f %5.1f%% %5.2f | %6.1f %4.1f%% | %4.1f%% %5.2f\n",
				gn, sl, ta.Rounds, ta.ScoreSum/r, 100*float64(ta.WonRounds)/r, ta.WinTurnSum/float64(max(1, ta.WonRounds)),
				100*float64(ta.FirstMeldCnt)/r, ta.FirstMeldTurnSum/float64(max(1, ta.FirstMeldCnt)),
				100*float64(ta.ReachedTenpai)/r, ta.FirstTenpaiTurnSum/tp,
				ta.FirstTenpaiUkeSum/tp, 100*float64(ta.FirstTenpaiBT)/tp,
				100*float64(ta.TenpaiWon)/tp, ta.TenpaiToHuTurns/float64(max(1, ta.TenpaiWon)))
		}
		fmt.Fprintf(&sb, "------------------------------------------------------------------------------------------------------------\n")
	}

	// Individual Apex Tempo (ALL)
	fmt.Fprintf(&sb, "\n[SLICE A2] PER-APEX-PLAYER TEMPO (ALL ROUNDS)\n")
	for _, nm := range append([]string{"hachimitsu"}, indivNames...) {
		ta := merged[nm].tempo("ALL")
		if ta.Rounds == 0 {
			continue
		}
		r := float64(ta.Rounds)
		tp := float64(max(1, ta.ReachedTenpai))
		fmt.Fprintf(&sb, "%-14s rds=%4d Sc=%+.3f W=%5.1f%% WinT=%.2f | Meld=%4.1f%%(T=%.2f) Tenp=%4.1f%%(T=%.2f,Uke=%.1f,BT=%.1f%%) Tp->W=%4.1f%%(%.2ft)\n",
			nm, ta.Rounds, ta.ScoreSum/r, 100*float64(ta.WonRounds)/r, ta.WinTurnSum/float64(max(1, ta.WonRounds)),
			100*float64(ta.FirstMeldCnt)/r, ta.FirstMeldTurnSum/float64(max(1, ta.FirstMeldCnt)),
			100*float64(ta.ReachedTenpai)/r, ta.FirstTenpaiTurnSum/tp, ta.FirstTenpaiUkeSum/tp, 100*float64(ta.FirstTenpaiBT)/tp,
			100*float64(ta.TenpaiWon)/tp, ta.TenpaiToHuTurns/float64(max(1, ta.TenpaiWon)))
	}

	// Turn-by-turn shanten curve
	sb.WriteString("\n[SLICE A3] TURN-BY-TURN SHANTEN & TENPAI% CURVE (Turns 1..10)\n")
	fmt.Fprintf(&sb, "%-4s | %-34s | %-34s | %-34s\n", "Turn", "hachimitsu (MinSh/Tenp%/BT%/Mld)", "TopApex (MinSh/Tenp%/BT%/Mld)", "OtherOpps (MinSh/Tenp%/BT%/Mld)")
	for t := 1; t <= 10; t++ {
		var cols [3]string
		for i, gn := range []string{"hachimitsu", "TopApex", "OtherOpps"} {
			tc := merged[gn].TurnCurve[t]
			if tc.N == 0 {
				cols[i] = "-"
			} else {
				n := float64(tc.N)
				cols[i] = fmt.Sprintf("%.2f / %4.1f%% / %4.1f%% / %.2f (n=%d)", tc.MinSh/n, 100*float64(tc.Tenpai)/n, 100*float64(tc.Baotou)/n, tc.Melds/n, tc.N)
			}
		}
		fmt.Fprintf(&sb, "T%-3d | %-34s | %-34s | %-34s\n", t, cols[0], cols[1], cols[2])
	}

	// SLICE B: Discard Tile Efficiency & V8 EV & 2-step shape
	fmt.Fprintf(&sb, "\n[SLICE B] DRAW-PHASE DISCARD EFFICIENCY, 2-STEP SHAPE & COUNTERFACTUAL RL/V8 ALIGNMENT\n")
	fmt.Fprintf(&sb, "%-12s %-10s %6s | %6s %6s %6s %6s | %6s %6s | %6s %6s | %6s %6s %6s\n",
		"Group", "Slice", "N", "OptSh%", "OptUk%", "UkLoss", "BTSh%", "2Stp%", "2SLoss", "V8Loss", "RLLoss", "AgrRL%", "AgrV8%", "Uk-RL")
	discSlices := []string{"ALL", "Sh0", "Sh1", "Sh2", "Sh3+", "Sh3+_Dlr", "Sh3+_Non", "J0", "J1", "J2+", "Dlr", "Non", "T1-4", "T5-8", "T9+"}
	for _, sl := range discSlices {
		for _, gn := range []string{"hachimitsu", "TopApex", "OtherOpps"} {
			var da *discAgg
			if sl == "ALL" {
				da = &merged[gn].DiscAll
			} else {
				da = merged[gn].disc(sl)
			}
			if da.N == 0 {
				continue
			}
			n := float64(da.N)
			n2 := float64(max(1, da.TwoStepN))
			fmt.Fprintf(&sb, "%-12s %-10s %6d | %5.1f%% %5.1f%% %6.2f %5.1f%% | %5.1f%% %6.2f | %6.2f %6.2f | %5.1f%% %5.1f%% %+6.2f\n",
				gn, sl, da.N,
				100*float64(da.OptStdSh)/n, 100*float64(da.OptUke)/n, da.UkeLossSum/n, 100*float64(da.OptBTSh)/n,
				100*float64(da.OptTwoStep)/n2, da.TwoStepLossSum/n2,
				da.V8EVLossSum/n, da.RLV8EVLossSum/n,
				100*float64(da.AgreeRL)/n, 100*float64(da.AgreeV8)/n, da.UkeDiffVsRLSum/n)
		}
		fmt.Fprintf(&sb, "------------------------------------------------------------------------------------------------------------\n")
	}

	// Tenpai Wait Quality sub-table
	fmt.Fprintf(&sb, "\n[SLICE B2] TENPAI DISCARD WAIT QUALITY (Actual vs Model on same frames)\n")
	for _, gn := range append([]string{"hachimitsu", "TopApex", "OtherOpps"}, indivNames...) {
		da := &merged[gn].DiscAll
		if da.TenpaiN == 0 {
			continue
		}
		tn := float64(da.TenpaiN)
		fmt.Fprintf(&sb, "%-14s TenpaiN=%5d | Actual: AvgUke=%5.1f BT=%4.1f%% AvgFanDens=%5.1f | Model: AvgUke=%5.1f BT=%4.1f%%\n",
			gn, da.TenpaiN, da.TenpaiUkeSum/tn, 100*float64(da.TenpaiBT)/tn, da.TenpaiFanSum/tn,
			da.TenpaiRLUkeSum/tn, 100*float64(da.TenpaiRLBT)/tn)
	}

	// SLICE C: Response Phase Peng / Chi Selectivity
	fmt.Fprintf(&sb, "\n[SLICE C] RESPONSE-PHASE (PENG / CHI) CALL SELECTIVITY vs Model & V8\n")
	fmt.Fprintf(&sb, "%-12s %-16s %5s | %6s %6s %6s | %6s %6s | %7s %7s | %6s %6s\n",
		"Group", "Slice", "N", "Call%", "RLCl%", "V8Cl%", "AgrRL%", "AgrV8%", "EV-RL", "EV-Bst", "ScCall", "ScPass")
	respSlices := []string{
		"Peng_ALL", "Peng_Dlr", "Peng_Non", "Peng_J0", "Peng_J1", "Peng_J2+",
		"Peng_T1-4", "Peng_T5-8", "Peng_T9+", "Peng_ShGain1+", "Peng_ShSame", "Peng_UkeGrow", "Peng_UkeShrink", "Peng_PostBT", "Peng_PostTenpai", "Peng_Qidui2",
		"Chi_ALL", "Chi_Dlr", "Chi_Non", "Chi_J0", "Chi_J1", "Chi_J2+",
		"Chi_T1-4", "Chi_T5-8", "Chi_T9+", "Chi_ShGain1+", "Chi_ShSame", "Chi_UkeGrow", "Chi_UkeShrink", "Chi_PostBT", "Chi_PostTenpai", "Chi_Qidui2",
	}
	for _, sl := range respSlices {
		for _, gn := range []string{"hachimitsu", "TopApex"} {
			ra := merged[gn].resp(sl)
			if ra.N == 0 {
				continue
			}
			n := float64(ra.N)
			fmt.Fprintf(&sb, "%-12s %-16s %5d | %5.1f%% %5.1f%% %5.1f%% | %5.1f%% %5.1f%% | %+7.2f %+7.2f | %+6.2f %+6.2f\n",
				gn, sl, ra.N,
				100*float64(ra.Called)/n, 100*float64(ra.RLCalled)/n, 100*float64(ra.V8Called)/n,
				100*float64(ra.AgreeRL)/n, 100*float64(ra.AgreeV8)/n,
				(ra.ActV8EVSum-ra.RLV8EVSum)/n, (ra.ActV8EVSum-ra.BestV8EVSum)/n,
				ra.RealizedCall/float64(max(1, ra.CalledN)), ra.RealizedPass/float64(max(1, ra.PassN)))
		}
		fmt.Fprintf(&sb, "------------------------------------------------------------------------------------------------------------\n")
	}

	// SLICE D: CanHu / Piao / Reject Realized EV
	fmt.Fprintf(&sb, "\n[SLICE D] CAN-HU DECISION AUDIT (HU vs PIAO vs REJECT & REALIZED ROUND SCORE)\n")
	fmt.Fprintf(&sb, "%-12s %-16s %5s | %6s %6s %6s | %6s %6s | %7s %7s %7s\n",
		"Group", "Slice", "N", "Hu%", "Piao%", "Rej%", "RLPi%", "V8Pi%", "ScHu", "ScPiao", "ScRej")
	for _, sl := range []string{"ALL", "Fan1", "Fan2", "Fan4+", "Dlr", "Non", "J1", "J2+", "PiaoLegal", "PiaoLegal_Fan1", "PiaoLegal_Fan2", "PiaoLegal_Dlr", "PiaoLegal_Non"} {
		for _, gn := range []string{"hachimitsu", "TopApex", "OtherOpps"} {
			ha := merged[gn].hu(sl)
			if ha.N == 0 {
				continue
			}
			n := float64(ha.N)
			fmt.Fprintf(&sb, "%-12s %-16s %5d | %5.1f%% %5.1f%% %5.1f%% | %5.1f%% %5.1f%% | %+7.2f %+7.2f %+7.2f\n",
				gn, sl, ha.N,
				100*float64(ha.HuCnt)/n, 100*float64(ha.PiaoCnt)/n, 100*float64(ha.OtherRejCnt)/n,
				100*float64(ha.RLPiaoCnt)/n, 100*float64(ha.V8PiaoCnt)/n,
				ha.HuScoreSum/float64(max(1, ha.HuCnt)), ha.PiaoScoreSum/float64(max(1, ha.PiaoCnt)), ha.RejScoreSum/float64(max(1, ha.OtherRejCnt)))
		}
		fmt.Fprintf(&sb, "------------------------------------------------------------------------------------------------------------\n")
	}

	// SLICE E: SelfGang Selectivity
	fmt.Fprintf(&sb, "\n[SLICE E] SELF-GANG (ANGANG / BUGANG) SELECTIVITY vs RL v3 & V8\n")
	for _, sl := range []string{"BuGang_ALL", "BuGang_PostBT", "BuGang_PostTenpai", "BuGang_NonTenpai", "AnGang_ALL", "AnGang_PostBT", "AnGang_PostTenpai", "AnGang_NonTenpai"} {
		for _, gn := range []string{"hachimitsu", "TopApex"} {
			ga := merged[gn].gang(sl)
			if ga.N == 0 {
				continue
			}
			n := float64(ga.N)
			fmt.Fprintf(&sb, "%-12s %-20s N=%4d | Call=%5.1f%% RL=%5.1f%% V8=%5.1f%% AgrRL=%5.1f%%\n",
				gn, sl, ga.N, 100*float64(ga.Called)/n, 100*float64(ga.RLCalled)/n, 100*float64(ga.V8Called)/n, 100*float64(ga.AgreeRL)/n)
		}
	}

	// SLICE F: TopApex vs RL v3 Disagreement Taxonomy + Concrete Case Studies
	fmt.Fprintf(&sb, "\n[SLICE F] TOP-APEX vs RL v3 DISAGREEMENT COUNTS\n")
	topA := merged["TopApex"]
	type kv struct {
		k string
		v int
	}
	var dList []kv
	for k, v := range topA.DisagreeCnt {
		dList = append(dList, kv{k, v})
	}
	sort.Slice(dList, func(i, j int) bool { return dList[i].v > dList[j].v })
	for _, item := range dList {
		if len(dList) > 25 && item.v < 15 {
			continue
		}
		fmt.Fprintf(&sb, "  %-48s : %6d\n", item.k, item.v)
	}

	fmt.Fprintf(&sb, "\n[SLICE F2] HIGH-IMPACT TOP-APEX vs RL v3 CONCRETE EXAMPLES (Top 25 by |V8 dEV| or Piao)\n")
	exs := topA.Examples
	sort.Slice(exs, func(i, j int) bool { return exs[i].ImpactAbs > exs[j].ImpactAbs })
	seenCat := make(map[string]int)
	shown := 0
	for _, ex := range exs {
		if seenCat[ex.Category] >= 4 {
			continue
		}
		seenCat[ex.Category]++
		fmt.Fprintf(&sb, "  [%s] %s (%s R%d T%d W%d %s J=%d M=%d) | Act=%s vs RL=%s vs V8=%s | %s | Sc=%+d\n    Hand: %s\n",
			ex.Category, ex.Player, ex.GameID, ex.RoundNo, ex.Turn, ex.Wall, ex.Role, ex.Jokers, ex.Melds,
			ex.ActStr, ex.RLStr, ex.V8Str, ex.DeltaInfo, ex.RoundScore, ex.HandStr)
		shown++
		if shown >= 25 {
			break
		}
	}

	return sb.String(), nil
}
