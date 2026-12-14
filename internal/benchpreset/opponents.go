package benchpreset

import "github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"

// LiveTopV6 returns the empirically calibrated daytime Top-9 opponent profile.
func LiveTopV6() mathai.SolverParams {
	p := mathai.V4SolverParams()
	p.ExactWinnerDealerBonus = true
	p.EnableV1Shanten3 = true
	p.EnableMeldEvalConsistency = true
	p.SmartQiduiProtect = true
	p.EnableTenpaiMeldBT = true
	p.TenpaiMeldBTScale = 0.80
	p.OpenBTLastRateBoost = 0.055
	p.CalibrateV0StdSpeed = true
	p.QiduiDeadPenalty = true
	p.QiduiRateScale = 0.65
	p.SmartMeldBonusQidui = true
	p.QiduiDisableAtJ1M0 = true
	p.JokerPengBonus = 0.55
	p.JokerChiBonus = 0.25
	p.BaotouSkipPeng = true
	p.PengCallMargin = -0.05
	p.ChiCallMargin = 0.05
	p.CalibrateLive240Hazard = true
	p.ProtectTenpaiFeed = true
	p.DisableSingleTableRiskAverse = true
	return p
}

// LiveTopV6Fast returns the ultra-fast aggressive melding opponent profile.
func LiveTopV6Fast() mathai.SolverParams {
	p := LiveTopV6()
	p.JokerPengBonus = 0.90
	p.JokerChiBonus = 0.45
	p.PengCallMargin = -0.25
	p.ChiCallMargin = -0.10
	p.DynamicDefenseFeed = false
	return p
}

// OppShiye returns the closed-hand / seven-pairs leaning opponent preset.
func OppShiye() mathai.SolverParams {
	p := mathai.V6SolverParams()
	p.QiduiRateScale = 0.95
	p.JokerPengBonus, p.JokerChiBonus = 0.25, 0.20
	return p
}

// OppYoumiya returns the aggressive 1-joker peng / baotou opponent preset.
func OppYoumiya() mathai.SolverParams {
	p := LiveTopV6Fast()
	p.QiduiRateScale = 0.45
	p.TenpaiMeldBTScale = 0.90
	return p
}

// OppAAA returns the fast 0-joker chi-heavy opponent preset.
func OppAAA() mathai.SolverParams {
	p := LiveTopV6()
	p.QiduiRateScale = 0.55
	p.PengCallMargin, p.ChiCallMargin = -0.15, -0.25
	p.JokerPengBonus, p.JokerChiBonus = 0.15, -0.25
	return p
}
