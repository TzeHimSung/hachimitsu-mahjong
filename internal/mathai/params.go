package mathai

// SolverParams holds all explicit mathematical parameters of MathSolver and TableBelief
// so V2 (frozen live baseline) and V3 candidates can be ablated and iterated cleanly.
type SolverParams struct {
	// --- Problem 1: Piao & Frozen Circle Calibration ---
	UseSmoothPiaoMargin bool    // V2: false (hard 1.18/1.35/1.45 step); V3: true (smooth risk-adjusted)
	PiaoBaseMargin      float64 // V2: 1.18; V3: calibrated smooth multiplier on guaranteed huVal
	PiaoLateMargin      float64 // V2: 1.35 (liveWall < 28)
	PiaoLeadMargin      float64 // V2: 1.45 (RiskScale < 0.9)
	PiaoTrailMargin     float64 // V2: 1.05 (RiskScale > 1.1)
	FrozenHazardRatio   float64 // V2: 0.92; V3: base freeze ratio for non-tenpai opponents
	DynamicFrozenHazard bool    // V3: true -> lamF scales between FrozenHazardRatio and 0.94 by pTenpai
	UpgradeBTLeadMargin float64 // V2: 1.15 when RiskScale < 0.9

	// --- Problem 2: 0-Joker / Shape Quality & High-ELO Opponent Scaling ---
	EnableShapeQuality  bool    // V3: fast O(34) live-shape modulator in evalAnalyticalV0
	ShapeWeight         float64 // strength of shape quality modulation (0 = off)
	ZeroJokerSpeedBoost bool    // V3: dampen speculative 0-joker BT optimism & emphasize fast speed
	ZeroJokerBTDamp     float64 // multiplier applied to 0-joker BT winUtil when StdBTShanten >= 2
	DealerKeepBonusBase float64 // V2: 3.5; Markov dealer continuation value in base units
	OppFanBase          float64 // V2: 1.25; baseline expected opponent winning fan
	OppFanPerJoker      float64 // V2: 0.65; additional expected opponent fan per expected joker
	OppProgShift        float64 // V2: 12.5; sigmoid midpoint for opponent tenpai progression
	OppHazardScale      float64 // V2: 1.0; direct calibration multiplier on per-opponent single-turn zimo hazard lam
	PengCallMargin      float64 // V2: 0.15
	ChiCallMargin       float64 // V2: 0.20
	ShapeOnBaotou       bool    // also modulate vBT & Qidui dead-single quality with shape estimator
	QiduiDeadPenalty    bool    // penalize dead odd singles (Rem[t]==0) in Qidui branch

	// --- Problem 3: Bayesian River Reading & Suit-Aware Feeding ---
	EnableRiverReading  bool    // V3: zero-mean river progression + suit activity posterior
	ZeroMeanRiver       bool    // center river progression signal around 0 so mean OppLambda does not inflate
	RiverTenpaiWeight   float64 // weight of river progression features into effProg
	RiverSuitFeedWeight float64 // strength of per-opponent suit activity weight in FeedingPenalty
	FeedPengScale       float64 // V2: 0.014
	FeedChiScale        float64 // V2: 0.009

	// --- Structural Bellman DP Upgrades (V3) ---
	EnableV1MeldBackup  bool    // S1: include exact 3-opp peng + left-opp chi transitions inside evalV1 (sh=1,2)
	S1ProtectQidui      bool    // S1-fix: disable S1 open-meld backup when closed hand is <=2 shanten from Qidui
	V1MeldScale         float64 // calibration scale for opponent discard probability in evalV1 meld backup
	EnableTenpaiMeldBT  bool    // S2: include 3-opp peng / left-opp chi into Baotou inside evalTenpai13
	EnableV1Shanten3    bool    // S3: run exact 1-step Bellman evalV1 on shanten == 3 opening hands
	EnableTenpaiUpgrade bool    // S4: check wait-improving non-winning draws on narrow tenpai hands
	AllowFreeGang       bool    // S5: evaluate exact T_gang(V0) for Bu-Gang & non-Qidui An-Gang at ANY shanten (no 抢杠胡!)
	EnableExactTenpaiUp bool    // S6: exact wait-switching upgrade inside evalTenpai13 for narrow 0-shanten waits
	SameShantenV1MaxSh  int     // S7: exact same-shanten shape/ukeire/quad upgrades inside evalV1 for MinShanten <= N (1 or 2)
	SameShantenImmDraw  bool    // S8: exact same-shanten upgrades inside evalImmediateDrawV0 for shanten == 1
	MeldEvalTenpaiUp    bool    // S9: evaluate checkUpgrade=true in evalTenpai13 when Peng/Chi enters 0-shanten with BTSh==1

	// --- V4 Architectural Upgrades (grounded in 28-room live trace + 240-round open-hand replays) ---
	EnableMeldToPiao       bool    // V4-A: allow Peng/Chi -> discard 白板 -> 财飘爆头 (x4/x8) from any Baotou hand
	EnableV1MeldDecision   bool    // V4-B: depth-matched exact evalV1 inside decideResponsePeng/Chi (fixes flat V0 undervaluation)
	OpenBaotouBoost        float64 // V4-B2: calibrate pMidBT/pLastBT acceleration for openMelds >= 1 && j >= 1
	Depth2TopK             int     // V4-C: exact Depth-2 Bellman DP V2=T(V1) on top-K close discards at shanten 1..Depth2MaxSh
	Depth2MaxSh            int     // V4-C: max MinShanten for Depth-2 (0 -> default 2; 1 -> sh=1 only)
	Depth2Margin           float64 // V4-C: EV margin (in base units) within which close discards get Depth-2 refinement
	UseEmpiricalLiveHazard bool    // V4-D: empirical 240-round live opponent pTenpai/condWin hazard calibration
	LiveHazProgShift       float64 // V4-D: optional override for empirical progShift (0 -> default 10.6)
	DynamicDefenseFeed     bool    // V4-E: self-win-prob-weighted meld-denial defense for slow/0-joker hands
	DefenseFeedScale       float64 // V4-E: extra feeding multiplier for slow 0-joker hands against high-threat opponents

	// --- V5 Mahjong World Knowledge, Unused Public Info & Bellman DP Upgrades (grounded in 1,600 live rounds) ---
	EnablePassedTileBayes          bool    // H1: own-river & global passed-discard feeding discount + Bayesian WallProb duality
	EnablePassedTileFeedOnly       bool    // H1b: own-river & global passed-discard feeding discount ONLY (keeps WallProb unbiased)
	EnableSujiKabeReading          bool    // H2: exact same/adj1/adj2/suji3 opponent river feeding + kabe WallProb posterior
	EnableZeroMeanRiverTenpai      bool    // H3: strictly zero-mean (mCnt,dCnt)-conditioned river speed reading (lateMidCuts/earlyMid)
	EnableMeldDepletionSeatJokers  bool    // H4: fix reverse-sign suitMelds (-0.25 depletion) + non-uniform per-seat OppExpJokers[s]
	EnableNonHomogeneousHazard     bool    // H5: time-inhomogeneous future hazard SurvFuture[k]/OppLossFuture[k] in Markov chains
	NonHomogSlope                  float64 // H5: per-turn effProg slope for future horizon (0 -> default 1.15)
	EnableMeldEvalConsistency      bool    // H6: Qidui-safe S1 meld backup inside evalV1Core(sh=1) + DealerKeepBonus & dynamic feed in meld decisions
	J1OpenBaotouBoost              float64 // H7: targeted pMidBT/pLastBT boost strictly for j==1 && openMelds>=1 (fixes J=1 speed/fan gap)
	DisableSingleTableRiskAverse   bool    // H8: optimize pure total expected score (matches 10-table sum ranking on aihangma.com)
	ExpandDynamicDefenseToDealer   bool    // H8b: extend dynamic feeding defense against high-threat Dealer (2+ melds or lateMid>=2)
	EnableRiverMobility            bool    // N5: use 上家 river for Chi mobility & 3-opp rivers for Peng mobility in evalV1/measureBranchAcceptance
	SameShantenV1Core              bool    // N2b: include exact 1->1 same-shanten upgrades inside evalV1Core(sh=1) for depth-matched meld eval

	// --- V5 Stage 3 First-Principles Structural Upgrades ---
	EnableJokerConditionedV0       bool    // M1: exact Joker- & meld-conditioned transition rates & expected fan in evalAnalyticalV0
	JokerV0KeepJ1Baseline          bool    // M1b: keep V4's fast J=1 baseline rates (avoid J=1 slowdown) while keeping J=0 & J=2+ calibration
	EnableQiduiDeadSwap            bool    // M2: dead odd-single (Rem==0) live-swap transitions inside evalV1 for Qidui hands
	DisablePiaoFan8Tax             bool    // M4: remove arbitrary +0.14 margin tax on Fan>=8 Piao (exact linear score stopping)
	EnableExactGangEval            bool    // M5: depth-matched evalV1Core for post-gang sh=1 hands + zero info tax on free Bu-Gang
	EnableCenteredSujiKabe         bool    // M6: mean-preserving Suji/Kabe defense (1.22x fresh uncut middle tiles + safe/suji discounts)
	SmartQiduiProtect              bool    // P7: protect Qidui in S1 only when QiduiShanten <= StdShanten (eliminates Std=1/Q=2 cliff)
	EnableExactV2Sh2               bool    // P8: exact depth-matched Bellman contraction V2 = T(evalV1) on close shanten==2 discards

	// --- Safe Hot-Path Acceleration ---
	PruneDominatedV1 bool // skip expensive 260-state V1 lookahead on strictly dominated discards
}

// V2SolverParams returns the exact frozen parameters deployed in the 20-room live benchmark
// (main @ 31b364e), guaranteeing bit-for-bit reproducibility in 2v2 experiments.
func V2SolverParams() SolverParams {
	return SolverParams{
		UseSmoothPiaoMargin: false,
		PiaoBaseMargin:      1.18,
		PiaoLateMargin:      1.35,
		PiaoLeadMargin:      1.45,
		PiaoTrailMargin:     1.05,
		FrozenHazardRatio:   0.92,
		DynamicFrozenHazard: false,
		UpgradeBTLeadMargin: 1.15,

		EnableShapeQuality:  false,
		ShapeWeight:         0.0,
		ZeroJokerSpeedBoost: false,
		ZeroJokerBTDamp:     1.0,
		DealerKeepBonusBase: 3.5,
		OppFanBase:          1.25,
		OppFanPerJoker:      0.65,
		OppProgShift:        12.5,
		OppHazardScale:      1.0,
		PengCallMargin:      0.15,
		ChiCallMargin:       0.20,
		ShapeOnBaotou:       false,
		QiduiDeadPenalty:    false,

		EnableRiverReading:  false,
		ZeroMeanRiver:       false,
		RiverTenpaiWeight:   0.0,
		RiverSuitFeedWeight: 0.0,
		FeedPengScale:       0.014,
		FeedChiScale:        0.009,

		PruneDominatedV1: false,
	}
}

// V3SolverParams returns the Stage 1–6 ablation-selected V3 pure-mathematical parameters:
//   - S1 (Qidui-safe): Exact opponent-discard meld transitions (3-opp peng + left-opp chi) inside evalV1,
//     guarded so closed Qidui hands (QiduiShanten <= 2) are never distorted toward open melds
//   - S5: Exact T_gang(V0) free Bu-Gang & non-Qidui An-Gang evaluation at any shanten (no 抢杠胡)
//   - H1: Smooth risk-adjusted 财飘 margin + dynamic tenpai-scaled frozen-circle hazard
//   - Safe lossless V1 pruning on strictly dominated discards (0 allocs/op)
func V3SolverParams() SolverParams {
	p := V2SolverParams()
	// H1: Smooth piao & dynamic frozen circle
	p.UseSmoothPiaoMargin = true
	p.PiaoBaseMargin = 1.04
	p.PiaoLateMargin = 1.16
	p.PiaoLeadMargin = 1.24
	p.PiaoTrailMargin = 0.99
	p.FrozenHazardRatio = 0.68
	p.DynamicFrozenHazard = true
	p.UpgradeBTLeadMargin = 1.10

	// S1 (Qidui-safe) & S5: Structural Bellman DP upgrades (exact V1 meld backup + free gang)
	p.EnableV1MeldBackup = true
	p.S1ProtectQidui = true
	p.V1MeldScale = 0.55
	p.AllowFreeGang = true

	// Safe lossless pruning
	p.PruneDominatedV1 = true
	return p
}

// NewV3MathSolver returns the immutable frozen V3 solver (PR #5, 28-room live baseline).
func NewV3MathSolver() *MathSolver {
	return NewMathSolverWithParams(V3SolverParams())
}

// V4SolverParams returns the Stage 1–3 dual-track ablation-selected V4 pure-mathematical champion:
//   - V4-A (EnableMeldToPiao): unlocks Peng/Chi -> discard 白板 -> 财飘爆头 (x4/x8) from any Baotou hand (t=+4.27)
//   - V4-B (EnableV1MeldDecision): depth-matched exact evalV1Core in decideResponsePeng/Chi (T_draw(V1) vs V1)
//   - V4-D (UseEmpiricalLiveHazard, progShift=10.2): empirical 240-round live opponent pTenpai/condWin hazard curve
//   - V4-E (DynamicDefenseFeed + zero-mean suit-activity river posterior): self-win-prob-weighted meld-denial defense
//   - Retains all proven V3 core upgrades (Qidui-safe S1, S5 FreeGang, H1 Smooth Piao, lossless V1 pruning; ~2ms live)
func V4SolverParams() SolverParams {
	p := V3SolverParams()
	p.EnableMeldToPiao = true
	p.EnableV1MeldDecision = true
	p.UseEmpiricalLiveHazard = true
	p.LiveHazProgShift = 10.2
	p.DynamicDefenseFeed = true
	p.DefenseFeedScale = 1.8
	p.EnableRiverReading = true
	p.ZeroMeanRiver = true
	p.RiverTenpaiWeight = 0.0
	p.RiverSuitFeedWeight = 0.35
	return p
}

// NewV4MathSolver returns the immutable frozen V4 solver (PR #6, 20-room live 1652 ELO / #6 baseline).
func NewV4MathSolver() *MathSolver {
	return NewMathSolverWithParams(V4SolverParams())
}

// V5SolverParams returns the 9.4M-round ablation & Leave-One-Out verified V5 champion:
//   - S3 (EnableV1Shanten3): exact 1-step Bellman V1=T(V0) on sh=3 opening hands (+0.444 standalone, +0.246 LOO)
//   - P8 (EnableExactV2Sh2): exact depth-matched Depth-2 Bellman contraction V2=T(V1) on close sh=2 discards (+0.195 standalone, +0.282 LOO)
//   - S6 (EnableExactTenpaiUp): exact 1-step narrow-wait expansion switching inside evalTenpai13 (+0.087/+2.2 ELO standalone, +0.316 LOO)
//   - H6 (EnableMeldEvalConsistency at mScale=0.55): Qidui-safe S1 meld backup inside evalV1Core(sh=1) + DealerKeepBonus & dynamic feed in Peng/Chi (+0.048 standalone, +0.121 LOO)
//   - P7 (SmartQiduiProtect): protect Qidui in S1 iff QiduiShanten <= StdShanten, removing Std=1/Q=2 cliff (+0.034/+0.8 ELO standalone, +0.103 LOO)
//   - N8 (ExpandDynamicDefenseToDealer): hot-Dealer (2+ melds or lateMid>=2) dynamic anti-feeding (+0.034)
//   - N6 (DisableSingleTableRiskAverse): pure risk-neutral linear total-score Piao objective (+0.008, t=+1.33)
//   - Combined super-additive gain: +1.067 ± 0.314 pts/match (t=+3.39, p=0.00069, +5.0 ELO500, 5/5 strata swept)
func V5SolverParams() SolverParams {
	p := V4SolverParams()
	p.EnableV1Shanten3 = true
	p.EnableExactV2Sh2 = true
	p.EnableExactTenpaiUp = true
	p.EnableMeldEvalConsistency = true
	p.SmartQiduiProtect = true
	p.ExpandDynamicDefenseToDealer = true
	p.DisableSingleTableRiskAverse = true
	return p
}

// NewV5MathSolver returns the V5 pure-mathematical Hangzhou Mahjong solver.
func NewV5MathSolver() *MathSolver {
	return NewMathSolverWithParams(V5SolverParams())
}

// NewV2MathSolver returns the immutable frozen V2 solver used as the 2v2 control baseline.
func NewV2MathSolver() *MathSolver {
	return NewMathSolverWithParams(V2SolverParams())
}

// NewMathSolverWithParams returns a full MathSolver configured with explicit SolverParams.
func NewMathSolverWithParams(p SolverParams) *MathSolver {
	return &MathSolver{
		EnablePiao:          true,
		EnableGangChain:     true,
		EnableUpgradeBaotou: true,
		EnableBaotouDP:      true,
		EnableQiduiDP:       true,
		EnableFeedingModel:  true,
		EnableMelds:         true,
		Params:              p,
	}
}
