package main

import (
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

func TestV7AblationPresets(t *testing.T) {
	v6 := mathai.V6SolverParams()
	justGang := v6
	justGang.EnablePostMeldGang = true
	justMath := v6
	justMath.EnableExactFiniteWall = true
	justMath.EnableExactCompetingRisk = true
	justMath.EnableExactBreakCircleFeed = true
	justMath.EnableExactPiaoStock = true
	all := justMath
	all.EnablePostMeldGang = true
	all.UseExactDealerPotential = true
	all.ExactDealerPotentialVal = 0.78
	b0 := all
	b0.ExactDealerPotentialVal = 0
	wants := map[string]mathai.SolverParams{
		"v2": mathai.V2SolverParams(), "v3": mathai.V3SolverParams(), "v4": mathai.V4SolverParams(),
		"v6": v6, "v5": mathai.V5SolverParams(), "v6_final": v6,
		"v7_p1_all": all, "v7_p1_b0": b0, "v7_p1_postgang": justGang, "v7_p1_math": justMath,
	}
	for name, modify := range map[string]func(*mathai.SolverParams){
		"v7_h1a_meld_bt":   func(p *mathai.SolverParams) { p.EnableExactMeldBaotou = true },
		"v7_h1b_passs1_0":  func(p *mathai.SolverParams) { p.UsePassSh1S1Scale = true },
		"v7_h1b_passs1_25": func(p *mathai.SolverParams) { p.UsePassSh1S1Scale, p.PassSh1S1Scale = true, 0.25 },
		"v7_h1c_immsw":     func(p *mathai.SolverParams) { p.EnableImmDrawTenpaiSwitch = true },
		"v7_h1d_union":     func(p *mathai.SolverParams) { p.EnableTenpaiMeldExactUnion = true },
		"v7_h1d_s2_80":     func(p *mathai.SolverParams) { p.TenpaiMeldBTScale = 0.80 },
		"v7_h2_v2k2":       func(p *mathai.SolverParams) { p.V2ChildTopK = 2 },
		"v7_h2_v2k3":       func(p *mathai.SolverParams) { p.V2ChildTopK = 3 },
		"v7_h3_q1s85":      func(p *mathai.SolverParams) { p.QiduiFirstStepScale = 0.85 },
		"v7_h3_q1s75":      func(p *mathai.SolverParams) { p.QiduiFirstStepScale = 0.75 },
		"v7_h3_qj2_50":     func(p *mathai.SolverParams) { p.QiduiRateScaleJ2 = 0.50 },
		"v7_h5_condbai":    func(p *mathai.SolverParams) { p.EnableCondWhiteCircle = true },
		"v7_h6_passchi":    func(p *mathai.SolverParams) { p.EnablePassPengChiOption = true },
		"v7_p1_b125":       func(p *mathai.SolverParams) { p.ExactDealerPotentialVal = 1.25 },
	} {
		p := all
		modify(&p)
		wants[name] = p
	}
	for name, want := range wants {
		if got, ok := presetParams(name); !ok || got != want {
			t.Errorf("%s: not registered with exactly its specified parameter changes", name)
		}
	}
	if _, ok := presetParams("v7_typo"); ok {
		t.Error("unknown preset accepted")
	}
}

func TestV7OpponentProfiles(t *testing.T) {
	shiye, okS := presetParams("opp_shiye")
	youmiya, okY := presetParams("opp_youmiya")
	aaa, okA := presetParams("opp_aaa")
	if !okS || !okY || !okA {
		t.Fatal("an opponent preset is missing")
	}
	if shiye.QiduiRateScale <= youmiya.QiduiRateScale || shiye.QiduiRateScale <= aaa.QiduiRateScale ||
		youmiya.JokerPengBonus <= shiye.JokerPengBonus || youmiya.JokerPengBonus <= aaa.JokerPengBonus ||
		aaa.ChiCallMargin >= shiye.ChiCallMargin || aaa.JokerChiBonus >= youmiya.JokerChiBonus {
		t.Fatal("profiles lost their distinct seven-pairs, joker-meld, or early-speed tendencies")
	}
	for _, name := range []string{"live_top_v6_fast", "live_style_v2"} {
		if _, ok := presetParams(name); !ok {
			t.Errorf("legacy opponent %s unavailable", name)
		}
	}
}

func TestV7CandidateAndLeaveOneOut(t *testing.T) {
	cand, ok := presetParams("v7_p1_all")
	if !ok {
		t.Fatal("missing Phase 1 control")
	}
	cand.EnableExactMeldBaotou = true
	cand.EnablePassPengChiOption = true
	cand.V2ChildTopK = 2
	for _, tc := range []struct {
		name string
		omit func(*mathai.SolverParams)
	}{
		{"v7_cand", nil},
		{"v7_loo_nopostgang", func(p *mathai.SolverParams) { p.EnablePostMeldGang = false }},
		{"v7_loo_nomath", func(p *mathai.SolverParams) {
			p.EnableExactFiniteWall, p.EnableExactCompetingRisk = false, false
			p.EnableExactBreakCircleFeed, p.EnableExactPiaoStock = false, false
		}},
		{"v7_loo_nodealer", func(p *mathai.SolverParams) { p.UseExactDealerPotential = false }},
		{"v7_loo_nov2k2", func(p *mathai.SolverParams) { p.V2ChildTopK = 0 }},
		{"v7_loo_nomeldbt", func(p *mathai.SolverParams) { p.EnableExactMeldBaotou = false }},
		{"v7_loo_nopasschi", func(p *mathai.SolverParams) { p.EnablePassPengChiOption = false }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			want := cand
			if tc.omit != nil {
				tc.omit(&want)
			}
			got, ok := presetParams(tc.name)
			if !ok {
				t.Fatalf("unregistered preset %q", tc.name)
			}
			if got != want {
				t.Errorf("%s differs from the specified full parameter vector", tc.name)
			}
		})
	}
	if _, ok := presetParams("v7_loo_typo"); ok {
		t.Fatal("unknown LOO accepted")
	}
}

func TestCPU2v2RoomsIndependentOfWorkers(t *testing.T) {
	cfg := mathai.DefaultRuleConfig()
	cfg.Rounds = 1
	run := func(workers int) match2v2Summary {
		return run2v2Duplicate("fixture", mathai.GreedyShantenBot{}, mathai.TsumogiriBot{}, cfg, 21, 742, workers)
	}
	a, b := run(1), run(4)
	if a.RoomStats != b.RoomStats {
		t.Fatalf("CPU worker ordering changed room results: %+v vs %+v", a.RoomStats, b.RoomStats)
	}
	if a.RoomCount != 2 || a.TailSeeds != 1 || a.RoomDiff <= 0 ||
		a.matches != 42 || a.rounds != 42 || a.a.matches != 84 || a.b.matches != 84 {
		t.Fatalf("bad CPU aggregation: rooms=%+v, table matches=%d, rounds=%d", a.RoomStats, a.matches, a.rounds)
	}
}

func TestV7CleanPresets(t *testing.T) {
	core := mathai.V6SolverParams()
	core.EnablePostMeldGang = true
	core.EnableExactFiniteWall, core.EnableExactCompetingRisk = true, true
	core.EnableExactBreakCircleFeed, core.EnableExactPiaoStock = true, true
	k2 := core
	k2.V2ChildTopK = 2
	chi := k2
	chi.EnableExactChiArgmax = true
	for name, want := range map[string]mathai.SolverParams{
		"v7_clean_core": core, "v7_clean_k2": k2, "v7_clean_k2_chi": chi,
	} {
		if got, ok := presetParams(name); !ok || got != want {
			t.Errorf("%s: registered=%t; want exactly the clean V6-based parameter vector", name, ok)
		}
	}
}

func TestV7ChampionAliases(t *testing.T) {
	want := mathai.V7SolverParams()
	for _, name := range []string{"v7", "v7_final", "v7_clean_core"} {
		if got, ok := presetParams(name); !ok || got != want {
			t.Errorf("%s is not registered as the clean-core champion", name)
		}
	}
}
