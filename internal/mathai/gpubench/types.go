package gpubench

import "github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"

// GpuRuleConfig mirrors RuleConfig with fixed 4-byte fields for exact C ABI layout.
type GpuRuleConfig struct {
	BaseScore   int32
	Rounds      int32
	YouCaiBiKao int32
	Pad0        int32
}

// GpuSolverParams mirrors mathai.SolverParams with fixed int32 / float32 fields
// (zero struct padding ambiguity between Go amd64 and CUDA C++).
type GpuSolverParams struct {
	// Problem 1: Piao & Frozen Circle
	UseSmoothPiaoMargin int32
	DynamicFrozenHazard int32
	PiaoBaseMargin      float32
	PiaoLateMargin      float32
	PiaoLeadMargin      float32
	PiaoTrailMargin     float32
	FrozenHazardRatio   float32
	UpgradeBTLeadMargin float32

	// Problem 2: Shape / Hazard / Melds / Qidui
	EnableShapeQuality  int32
	ZeroJokerSpeedBoost int32
	ShapeOnBaotou       int32
	QiduiDeadPenalty    int32
	ShapeWeight         float32
	ZeroJokerBTDamp     float32
	DealerKeepBonusBase float32
	OppFanBase          float32
	OppFanPerJoker      float32
	OppProgShift        float32
	OppHazardScale      float32
	PengCallMargin      float32
	ChiCallMargin       float32

	// Problem 3: River Reading & Feeding
	EnableRiverReading  int32
	ZeroMeanRiver       int32
	RiverTenpaiWeight   float32
	RiverSuitFeedWeight float32
	FeedPengScale       float32
	FeedChiScale        float32

	// Structural Bellman DP Upgrades (V3)
	EnableV1MeldBackup  int32
	S1ProtectQidui      int32
	EnableTenpaiMeldBT  int32
	EnableV1Shanten3    int32
	EnableTenpaiUpgrade int32
	AllowFreeGang       int32
	EnableExactTenpaiUp int32
	SameShantenV1MaxSh  int32
	SameShantenImmDraw  int32
	MeldEvalTenpaiUp    int32
	V1MeldScale         float32

	// V4 Architectural Upgrades
	EnableMeldToPiao       int32
	EnableV1MeldDecision   int32
	UseEmpiricalLiveHazard int32
	DynamicDefenseFeed     int32
	OpenBaotouBoost        float32
	LiveHazProgShift       float32
	DefenseFeedScale       float32

	// V5 Upgrades
	EnableMeldEvalConsistency    int32
	DisableSingleTableRiskAverse int32
	ExpandDynamicDefenseToDealer int32
	SmartQiduiProtect            int32
	EnableExactV2Sh2             int32
	PruneDominatedV1             int32
	J1OpenBaotouBoost            float32
	DisablePiaoFan8Tax           int32
	EnableExactGangEval          int32
	EnableQiduiDeadSwap          int32

	// V6 First-Principles Upgrades (reserved & active slots)
	ExactWinnerDealerBonus     int32   // V6-0: 谁胡谁坐庄 exact continuation utility & opp loss
	TenpaiMeldBTScale          float32 // V6-A: scale for S2 opponent-discard Peng/Chi -> Baotou in evalTenpai13 (0 -> use V1MeldScale)
	OpenBTLastRateBoost        float32 // V6-A: boost to pLastBT/pMidBT when openMelds>=1 && j>=1 in evalBaotouBranchOnly/V0
	CalibrateV0StdSpeed        int32   // V6-B: empirically calibrated (J, sh, openMelds) Std transition rates in evalAnalyticalV0
	QiduiRateScale             float32 // V6-B: calibration scale on Qidui/QiduiBT transition rates (0 -> 1.0)
	SmartMeldBonusQidui        int32   // V6-B: only apply 0.45x meldBonus penalty when QiduiShanten < StdShanten && deadSingles==0
	JokerPengBonus             float32 // V6-C: selective J>=1 Peng evaluation calibration (0 = pure Bellman)
	JokerChiBonus              float32 // V6-C: selective J>=1 Chi evaluation calibration (0 = pure Bellman)
	BaotouSkipPeng             int32   // V6-C: accurate already-Baotou peng evaluation skipping oppDrawsBeforeMe
	CalibrateLive240Hazard     int32   // V6-D: 240-table empirical fast opponent hazard curve
	ProtectTenpaiFeed          int32   // V6-D: cap feeding penalty so J>=2 / tenpai hands never break tenpai unless opp m>=3/piao
	LateUpgradeBTScale         float32 // V6-E: extra margin on J=1 non-piao UpgradeBaotou against m>=2 late opponents (0 = off)
	QiduiDisableAtJ1M0         int32   // V6-B2 / LiveTopBot: suppress speculative Qidui detour on J>=1 when QiduiShanten >= 2
	LiveTopAggroMeld           int32   // LiveTopBot archetype calibration switch (used strictly for realistic opponent modeling)
	EnableFullTenpaiInV0       int32   // V6-M1: full evalTenpai13 (draw-BT + S2) inside evalV0WithEval when sh=0 && BTSh=1
	EnableV1MeldAtSh2          int32   // V6-M2: depth-matched evalV1 for sh=2 post-meld hands in Peng/Chi
	EnableExactV2Sh1           int32   // V6-M3: exact Depth-2 Bellman V2=T(evalV1) on close sh=1 discards
	QiduiScaleJ1Only           int32   // V6-M4: apply QiduiRateScale strictly when j >= 1
	EnablePostMeldGang         int32
	EnableExactFiniteWall      int32
	EnableExactCompetingRisk   int32
	EnableExactBreakCircleFeed int32
	EnableExactPiaoStock       int32
	UseExactDealerPotential    int32
	ExactDealerPotentialVal    float32
	EnableExactMeldBaotou      int32
	UsePassSh1S1Scale          int32
	PassSh1S1Scale             float32
	EnableImmDrawTenpaiSwitch  int32
	EnableTenpaiMeldExactUnion int32
	V2ChildTopK                int32
	QiduiFirstStepScale        float32
	QiduiRateScaleJ2           float32
	EnableCondWhiteCircle      int32
	EnableNonHomogeneousHazard int32
	NonHomogSlope              float32
	EnablePassPengChiOption    int32 // reuses the final reserved 4-byte ABI slot
	EnableExactChiArgmax       int32

	EnableBranchWiseDrawImp     int32
	EnableBranchWiseS1Imp       int32
	EnableResponsePostMeldGang  int32
	EnableFreeMingGang          int32
	DisableHistoricalGangFanTax int32
	EnableExactMeld4Belief      int32
	CalibrateLive50Fan          int32
	CalibrateLive50Hazard       int32
	EnablePassV1AtSh2           int32
	EnableS1AtSh3               int32
	EnableV1MeldAndPassAtSh3    int32
	EnableBaotouPostMeldGang    int32
	SameShantenV1Core           int32 // existing Go policy; previously missing from the device ABI
	EnableRiverMobility         int32 // public river weights used by V0 and S1
}

func b2i(v bool) int32 {
	if v {
		return 1
	}
	return 0
}

// ParamsToGPU converts a Go mathai.SolverParams to its fixed-ABI GPU counterpart.
func ParamsToGPU(p mathai.SolverParams) GpuSolverParams {
	return GpuSolverParams{
		UseSmoothPiaoMargin: b2i(p.UseSmoothPiaoMargin),
		DynamicFrozenHazard: b2i(p.DynamicFrozenHazard),
		PiaoBaseMargin:      float32(p.PiaoBaseMargin),
		PiaoLateMargin:      float32(p.PiaoLateMargin),
		PiaoLeadMargin:      float32(p.PiaoLeadMargin),
		PiaoTrailMargin:     float32(p.PiaoTrailMargin),
		FrozenHazardRatio:   float32(p.FrozenHazardRatio),
		UpgradeBTLeadMargin: float32(p.UpgradeBTLeadMargin),

		EnableShapeQuality:  b2i(p.EnableShapeQuality),
		ZeroJokerSpeedBoost: b2i(p.ZeroJokerSpeedBoost),
		ShapeOnBaotou:       b2i(p.ShapeOnBaotou),
		QiduiDeadPenalty:    b2i(p.QiduiDeadPenalty),
		ShapeWeight:         float32(p.ShapeWeight),
		ZeroJokerBTDamp:     float32(p.ZeroJokerBTDamp),
		DealerKeepBonusBase: float32(p.DealerKeepBonusBase),
		OppFanBase:          float32(p.OppFanBase),
		OppFanPerJoker:      float32(p.OppFanPerJoker),
		OppProgShift:        float32(p.OppProgShift),
		OppHazardScale:      float32(p.OppHazardScale),
		PengCallMargin:      float32(p.PengCallMargin),
		ChiCallMargin:       float32(p.ChiCallMargin),

		EnableRiverReading:  b2i(p.EnableRiverReading),
		ZeroMeanRiver:       b2i(p.ZeroMeanRiver),
		RiverTenpaiWeight:   float32(p.RiverTenpaiWeight),
		RiverSuitFeedWeight: float32(p.RiverSuitFeedWeight),
		FeedPengScale:       float32(p.FeedPengScale),
		FeedChiScale:        float32(p.FeedChiScale),

		EnableV1MeldBackup:  b2i(p.EnableV1MeldBackup),
		S1ProtectQidui:      b2i(p.S1ProtectQidui),
		EnableTenpaiMeldBT:  b2i(p.EnableTenpaiMeldBT),
		EnableV1Shanten3:    b2i(p.EnableV1Shanten3),
		EnableTenpaiUpgrade: b2i(p.EnableTenpaiUpgrade),
		AllowFreeGang:       b2i(p.AllowFreeGang),
		EnableExactTenpaiUp: b2i(p.EnableExactTenpaiUp),
		SameShantenV1MaxSh:  int32(p.SameShantenV1MaxSh),
		SameShantenImmDraw:  b2i(p.SameShantenImmDraw),
		MeldEvalTenpaiUp:    b2i(p.MeldEvalTenpaiUp),
		V1MeldScale:         float32(p.V1MeldScale),

		EnableMeldToPiao:       b2i(p.EnableMeldToPiao),
		EnableV1MeldDecision:   b2i(p.EnableV1MeldDecision),
		UseEmpiricalLiveHazard: b2i(p.UseEmpiricalLiveHazard),
		DynamicDefenseFeed:     b2i(p.DynamicDefenseFeed),
		OpenBaotouBoost:        float32(p.OpenBaotouBoost),
		LiveHazProgShift:       float32(p.LiveHazProgShift),
		DefenseFeedScale:       float32(p.DefenseFeedScale),

		EnableMeldEvalConsistency:    b2i(p.EnableMeldEvalConsistency),
		DisableSingleTableRiskAverse: b2i(p.DisableSingleTableRiskAverse),
		ExpandDynamicDefenseToDealer: b2i(p.ExpandDynamicDefenseToDealer),
		SmartQiduiProtect:            b2i(p.SmartQiduiProtect),
		EnableExactV2Sh2:             b2i(p.EnableExactV2Sh2),
		PruneDominatedV1:             b2i(p.PruneDominatedV1),
		J1OpenBaotouBoost:            float32(p.J1OpenBaotouBoost),
		DisablePiaoFan8Tax:           b2i(p.DisablePiaoFan8Tax),
		EnableExactGangEval:          b2i(p.EnableExactGangEval),
		EnableQiduiDeadSwap:          b2i(p.EnableQiduiDeadSwap),

		ExactWinnerDealerBonus:     b2i(p.ExactWinnerDealerBonus),
		TenpaiMeldBTScale:          float32(p.TenpaiMeldBTScale),
		OpenBTLastRateBoost:        float32(p.OpenBTLastRateBoost),
		CalibrateV0StdSpeed:        b2i(p.CalibrateV0StdSpeed),
		QiduiRateScale:             float32(p.QiduiRateScale),
		SmartMeldBonusQidui:        b2i(p.SmartMeldBonusQidui),
		JokerPengBonus:             float32(p.JokerPengBonus),
		JokerChiBonus:              float32(p.JokerChiBonus),
		BaotouSkipPeng:             b2i(p.BaotouSkipPeng),
		CalibrateLive240Hazard:     b2i(p.CalibrateLive240Hazard),
		ProtectTenpaiFeed:          b2i(p.ProtectTenpaiFeed),
		LateUpgradeBTScale:         float32(p.LateUpgradeBTScale),
		QiduiDisableAtJ1M0:         b2i(p.QiduiDisableAtJ1M0),
		LiveTopAggroMeld:           b2i(p.LiveTopAggroMeld),
		EnableFullTenpaiInV0:       b2i(p.EnableFullTenpaiInV0),
		EnableV1MeldAtSh2:          b2i(p.EnableV1MeldAtSh2),
		EnableExactV2Sh1:           b2i(p.EnableExactV2Sh1),
		QiduiScaleJ1Only:           b2i(p.QiduiScaleJ1Only),
		EnablePostMeldGang:         b2i(p.EnablePostMeldGang),
		EnableExactFiniteWall:      b2i(p.EnableExactFiniteWall),
		EnableExactCompetingRisk:   b2i(p.EnableExactCompetingRisk),
		EnableExactBreakCircleFeed: b2i(p.EnableExactBreakCircleFeed),
		EnableExactPiaoStock:       b2i(p.EnableExactPiaoStock),
		UseExactDealerPotential:    b2i(p.UseExactDealerPotential),
		ExactDealerPotentialVal:    float32(p.ExactDealerPotentialVal),
		EnableExactMeldBaotou:      b2i(p.EnableExactMeldBaotou),
		UsePassSh1S1Scale:          b2i(p.UsePassSh1S1Scale),
		PassSh1S1Scale:             float32(p.PassSh1S1Scale),
		EnableImmDrawTenpaiSwitch:  b2i(p.EnableImmDrawTenpaiSwitch),
		EnableTenpaiMeldExactUnion: b2i(p.EnableTenpaiMeldExactUnion),
		V2ChildTopK:                int32(p.V2ChildTopK),
		QiduiFirstStepScale:        float32(p.QiduiFirstStepScale),
		QiduiRateScaleJ2:           float32(p.QiduiRateScaleJ2),
		EnableCondWhiteCircle:      b2i(p.EnableCondWhiteCircle),
		EnablePassPengChiOption:    b2i(p.EnablePassPengChiOption),
		EnableExactChiArgmax:       b2i(p.EnableExactChiArgmax),

		EnableBranchWiseDrawImp:     b2i(p.EnableBranchWiseDrawImp),
		EnableBranchWiseS1Imp:       b2i(p.EnableBranchWiseS1Imp),
		EnableResponsePostMeldGang:  b2i(p.EnableResponsePostMeldGang),
		EnableFreeMingGang:          b2i(p.EnableFreeMingGang),
		DisableHistoricalGangFanTax: b2i(p.DisableHistoricalGangFanTax),
		EnableExactMeld4Belief:      b2i(p.EnableExactMeld4Belief),
		CalibrateLive50Fan:          b2i(p.CalibrateLive50Fan),
		CalibrateLive50Hazard:       b2i(p.CalibrateLive50Hazard),
		EnablePassV1AtSh2:           b2i(p.EnablePassV1AtSh2),
		EnableS1AtSh3:               b2i(p.EnableS1AtSh3),
		EnableV1MeldAndPassAtSh3:    b2i(p.EnableV1MeldAndPassAtSh3),
		EnableBaotouPostMeldGang:    b2i(p.EnableBaotouPostMeldGang),
		SameShantenV1Core:           b2i(p.SameShantenV1Core),
		EnableRiverMobility:         b2i(p.EnableRiverMobility),
		EnableNonHomogeneousHazard:  b2i(p.EnableNonHomogeneousHazard),
		NonHomogSlope:               float32(p.NonHomogSlope),
	}
}

// GpuMeld mirrors mathai.Meld in 8 aligned bytes.
type GpuMeld struct {
	Kind     uint8
	Len      uint8
	FromSeat int8
	Pad      uint8
	Tiles    [4]int8
}

// GpuView serializes mathai.GameView for exact CPU-vs-GPU single-decision parity verification.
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

// GpuAction holds one solver decision returned by eval_views_kernel.
type GpuAction struct {
	Kind int32
	Tile int32
	Chi0 int32
	Chi1 int32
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

// GpuMatchOut holds compact per-match (8-round) statistics returned from RTX 5080.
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
