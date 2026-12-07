package main

import (
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// The clean-core name reproduces the released V7; the remaining V7 variants are experiments.
func v7PresetParams(name string) (mathai.SolverParams, bool) {
	p := mathai.V6SolverParams()
	switch name {
	case "v7_clean_core":
		return benchpreset.V7CleanCore(), true
	case "v7_clean_k2":
		return benchpreset.V7CleanK2(), true
	case "v7_clean_k2_chi":
		return benchpreset.V7CleanK2Chi(), true
	case "opp_shiye":
		// 560 seat-rounds: seven pairs in 9/163 wins; retain more closed-hand value.
		p.QiduiRateScale = 0.95
		p.JokerPengBonus, p.JokerChiBonus = 0.25, 0.20
		return p, true
	case "opp_youmiya":
		// 320 seat-rounds: 62/65 one-joker peng windows accepted, 36/88 wins were baotou.
		p, _ = v6PresetParams("live_top_v6_fast")
		p.QiduiRateScale = 0.45
		p.TenpaiMeldBTScale = 0.90
		return p, true
	case "opp_aaa":
		// 240 seat-rounds: 7.41 draws/win, j=0 chi 95/194 vs j=1 chi 35/95.
		p, _ = v6PresetParams("live_top_v6")
		p.QiduiRateScale = 0.55
		p.PengCallMargin, p.ChiCallMargin = -0.15, -0.25
		p.JokerPengBonus, p.JokerChiBonus = 0.15, -0.25
		return p, true
	case "v7_p1_postgang":
		p.EnablePostMeldGang = true
		return p, true
	}
	p = benchpreset.V7Phase1()
	switch name {
	case "v7_p1_math":
		p.EnablePostMeldGang, p.UseExactDealerPotential, p.ExactDealerPotentialVal = false, false, 0
	case "v7_p1_all":
		return p, true
	case "v7_p1_b0":
		p.ExactDealerPotentialVal = 0
	case "v7_p1_b125":
		p.ExactDealerPotentialVal = 1.25
	case "v7_h1a_meld_bt":
		p.EnableExactMeldBaotou = true
	case "v7_h1b_passs1_0":
		p.UsePassSh1S1Scale = true
	case "v7_h1b_passs1_25":
		p.UsePassSh1S1Scale, p.PassSh1S1Scale = true, 0.25
	case "v7_h1c_immsw":
		p.EnableImmDrawTenpaiSwitch = true
	case "v7_h1d_union":
		p.EnableTenpaiMeldExactUnion = true
	case "v7_h1d_s2_80":
		p.TenpaiMeldBTScale = 0.80
	case "v7_h2_v2k2":
		p.V2ChildTopK = 2
	case "v7_h2_v2k3":
		p.V2ChildTopK = 3
	case "v7_h3_q1s85":
		p.QiduiFirstStepScale = 0.85
	case "v7_h3_q1s75":
		p.QiduiFirstStepScale = 0.75
	case "v7_h3_qj2_50":
		p.QiduiRateScaleJ2 = 0.50
	case "v7_h5_condbai":
		p.EnableCondWhiteCircle = true
	case "v7_h6_passchi":
		p.EnablePassPengChiOption = true
	default:
		return v7CandidatePreset(name)
	}
	return p, true
}

func v7CandidatePreset(name string) (mathai.SolverParams, bool) {
	p := benchpreset.V7Candidate()
	switch name {
	case "v7_cand":
		return p, true
	case "v7_loo_nopostgang":
		p.EnablePostMeldGang = false
	case "v7_loo_nomath":
		p.EnableExactFiniteWall, p.EnableExactCompetingRisk = false, false
		p.EnableExactBreakCircleFeed, p.EnableExactPiaoStock = false, false
	case "v7_loo_nodealer":
		p.UseExactDealerPotential = false
	case "v7_loo_nov2k2":
		p.V2ChildTopK = 0
	case "v7_loo_nomeldbt":
		p.EnableExactMeldBaotou = false
	case "v7_loo_nopasschi":
		p.EnablePassPengChiOption = false
	default:
		return mathai.SolverParams{}, false
	}
	return p, true
}
