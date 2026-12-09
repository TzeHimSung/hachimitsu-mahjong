package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func v6PresetParams(name string) (mathai.SolverParams, bool) {
	switch name {
	case "live_top_v6":
		// Empirically calibrated real daytime Top-9 opponent pool (240-table open-hand audit):
		// Fast aggressive J>=1 melding, low Qidui ~2%, no V2 overhead, calibrated 240-table hazard.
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
		return p, true

	case "live_top_v6_mod":
		// Moderately aggressive Top-9 variant (less extreme peng bonus) for fingerprint calibration check.
		p, _ := v6PresetParams("live_top_v6")
		p.JokerPengBonus = 0.25
		p.JokerChiBonus = 0.10
		p.PengCallMargin = 0.05
		p.ChiCallMargin = 0.12
		return p, true

	case "live_top_v6_fast":
		// Ultra-fast aggressive Top-9 variant (matching Top-9 ~0.85 peng/rd & ~0.70 chi/rd).
		p, _ := v6PresetParams("live_top_v6")
		p.JokerPengBonus = 0.90
		p.JokerChiBonus = 0.45
		p.PengCallMargin = -0.25
		p.ChiCallMargin = -0.10
		p.DynamicDefenseFeed = false
		return p, true

	// --- V6 Stage 1 Single-Pillar Ablations (strictly 1 change at a time on top of Frozen V5!) ---
	case "v6_0_dealer":
		p := mathai.V5SolverParams()
		p.ExactWinnerDealerBonus = true
		return p, true

	case "v6_a_s2":
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.65
		return p, true

	case "v6_a_openbt":
		p := mathai.V5SolverParams()
		p.OpenBTLastRateBoost = 0.045
		return p, true

	case "v6_a_both":
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.65
		p.OpenBTLastRateBoost = 0.045
		return p, true

	case "v6_b_stdspeed":
		p := mathai.V5SolverParams()
		p.CalibrateV0StdSpeed = true
		return p, true

	case "v6_b_qidui":
		p := mathai.V5SolverParams()
		p.QiduiDeadPenalty = true
		p.QiduiRateScale = 0.80
		p.SmartMeldBonusQidui = true
		return p, true

	case "v6_b_noqj1":
		p := mathai.V5SolverParams()
		p.QiduiDeadPenalty = true
		p.SmartMeldBonusQidui = true
		p.QiduiDisableAtJ1M0 = true
		return p, true

	case "v6_b_all":
		p := mathai.V5SolverParams()
		p.CalibrateV0StdSpeed = true
		p.QiduiDeadPenalty = true
		p.QiduiRateScale = 0.80
		p.SmartMeldBonusQidui = true
		return p, true

	case "v6_c_btskip":
		p := mathai.V5SolverParams()
		p.BaotouSkipPeng = true
		return p, true

	case "v6_c_jokerpeng":
		p := mathai.V5SolverParams()
		p.BaotouSkipPeng = true
		p.JokerPengBonus = 0.35
		return p, true

	case "v6_d_haz240":
		p := mathai.V5SolverParams()
		p.CalibrateLive240Hazard = true
		return p, true

	case "v6_d_prottp":
		p := mathai.V5SolverParams()
		p.ProtectTenpaiFeed = true
		return p, true

	case "v6_d_both":
		p := mathai.V5SolverParams()
		p.CalibrateLive240Hazard = true
		p.ProtectTenpaiFeed = true
		return p, true

	case "v6_e_lateup":
		p := mathai.V5SolverParams()
		p.LateUpgradeBTScale = 0.08
		return p, true

	// --- V6-F: Re-screen V5's 7 pillars under exact 谁胡谁坐庄 rule & against LiveTopV6 ---
	case "v6_f_nov2":
		p := mathai.V5SolverParams()
		p.EnableExactV2Sh2 = false
		return p, true

	case "v6_f_nos6":
		p := mathai.V5SolverParams()
		p.EnableExactTenpaiUp = false
		return p, true

	case "v6_f_nos3":
		p := mathai.V5SolverParams()
		p.EnableV1Shanten3 = false
		return p, true

	case "v6_f_noh6":
		p := mathai.V5SolverParams()
		p.EnableMeldEvalConsistency = false
		return p, true

	case "v6_f_nodlrdef":
		p := mathai.V5SolverParams()
		p.ExpandDynamicDefenseToDealer = false
		return p, true

	case "v6_f_noalldef":
		p := mathai.V5SolverParams()
		p.DynamicDefenseFeed = false
		p.ExpandDynamicDefenseToDealer = false
		return p, true

	case "v6_f_dlrhi":
		p := mathai.V5SolverParams()
		p.ExactWinnerDealerBonus = true
		p.DealerKeepBonusBase = 5.0
		return p, true

	case "v6_f_dlrlo":
		p := mathai.V5SolverParams()
		p.ExactWinnerDealerBonus = true
		p.DealerKeepBonusBase = 2.5
		return p, true

	case "v6_f_gang":
		p := mathai.V5SolverParams()
		p.EnableExactGangEval = true
		p.DisablePiaoFan8Tax = true
		return p, true

	// --- Stage 1C: First-Principles Optimal Stopping, Exact Markov Dealer Value, Calm Hazard & Structural DP ---
	case "v6_c1_exact_dlr105":
		// Exact 1M-round Markov continuation value of becoming Dealer under 谁胡谁坐庄:
		// (E[Dealer] - E[NonDlr]) / (1 - P(DealerWin)) = (0.58 - (-0.19)) / (1 - 0.26) = 1.04!
		p := mathai.V5SolverParams()
		p.ExactWinnerDealerBonus = true
		p.DealerKeepBonusBase = 1.05
		return p, true

	case "v6_c1_exact_dlr0":
		// Pure zero-continuation-bonus linear score benchmark (tests exact lower bound of DealerKeepBonusBase)
		p := mathai.V5SolverParams()
		p.ExactWinnerDealerBonus = true
		p.DealerKeepBonusBase = 0.0
		return p, true

	case "v6_c1_piao_rn":
		// Pure risk-neutral optimal stopping for 财飘 (remove arbitrary 1.04/1.16/+0.14 fan8 risk taxes) + exact sh=1 gang eval
		p := mathai.V5SolverParams()
		p.PiaoBaseMargin = 1.00
		p.PiaoLateMargin = 1.02
		p.DisablePiaoFan8Tax = true
		p.EnableExactGangEval = true
		return p, true

	case "v6_c1_haz_calm":
		// Opposite direction of v6_d_haz240 (-0.503): reduce over-panicky opponent hazard so Baotou/Piao are never under-pursued
		p := mathai.V5SolverParams()
		p.LiveHazProgShift = 11.4
		return p, true

	case "v6_c1_s2_090":
		// S2 scale sweep (0.90 vs 0.65 which already gave +0.353, t=+4.38!)
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.90
		return p, true

	case "v6_c2_qidui_clean":
		// Clean Qidui dead-single penalty + smart meld-bonus guard WITHOUT penalizing J=0 Qidui speed
		p := mathai.V5SolverParams()
		p.QiduiDeadPenalty = true
		p.SmartMeldBonusQidui = true
		return p, true

	case "v6_c2_s7s8":
		// Exact 1->1 same-shanten shape/ukeire/quad improvement inside evalV1 & evalImmediateDraw
		p := mathai.V5SolverParams()
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		return p, true

	case "v6_c2_nov2":
		p := mathai.V5SolverParams()
		p.EnableExactV2Sh2 = false
		return p, true

	case "v6_c2_noalldef":
		p := mathai.V5SolverParams()
		p.DynamicDefenseFeed = false
		p.ExpandDynamicDefenseToDealer = false
		return p, true

	// --- Stage 1D: Pure-Math Structural Bellman DP Upgrades (V6-M1..M4) ---
	case "v6_m1_fulltp":
		// V6-M1: Full evalTenpai13 (draw-BT + S2 meld-BT) inside evalV0WithEval when sh=0 && BTSh=1 (with S2 enabled!)
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.65
		p.EnableFullTenpaiInV0 = true
		return p, true

	case "v6_m2_v1sh2":
		// V6-M2: Depth-matched evalV1 (instead of flat V0) for sh=2 post-meld hands in Peng/Chi
		p := mathai.V5SolverParams()
		p.EnableV1MeldAtSh2 = true
		return p, true

	case "v6_m3_v2sh1":
		// V6-M3: Exact Depth-2 Bellman contraction V2 = T(evalV1) on close sh=1 discards
		p := mathai.V5SolverParams()
		p.EnableExactV2Sh1 = true
		return p, true

	case "v6_m4_qj1":
		// V6-M4: Pure J>=1-only QiduiRateScale=0.78 + SmartMeldBonusQidui (protects J=0 Qidui, eliminates QiduiDeadPenalty live-single inflation!)
		p := mathai.V5SolverParams()
		p.SmartMeldBonusQidui = true
		p.QiduiRateScale = 0.78
		p.QiduiScaleJ1Only = true
		return p, true

	// --- Stage 2A: Multi-Pillar Synergy & Scale Sweep ---
	case "v6_s2_combo_base":
		// Core 4-pillar zero-latency synergy: S2(0.65) + QiduiScaleJ1Only(0.78) + SmartMeldBonusQidui + V1MeldAtSh2 + BaotouSkipPeng
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.65
		p.QiduiRateScale = 0.78
		p.QiduiScaleJ1Only = true
		p.SmartMeldBonusQidui = true
		p.EnableV1MeldAtSh2 = true
		p.BaotouSkipPeng = true
		return p, true

	case "v6_s2_q65":
		// Stronger J>=1 QiduiRateScale=0.65 + S2(0.65) + SmartMeldBonusQidui + V1MeldAtSh2 + BaotouSkipPeng
		p, _ := v6PresetParams("v6_s2_combo_base")
		p.QiduiRateScale = 0.65
		return p, true

	case "v6_s2_q65_nosmb":
		// Check whether dropping SmartMeldBonusQidui eliminates the J=0 dip while keeping J>=1 gains!
		p, _ := v6PresetParams("v6_s2_q65")
		p.SmartMeldBonusQidui = false
		return p, true

	case "v6_s2_q65_s7s8":
		// Full structural synergy adding S7+S8 (SameShantenV1MaxSh=1 + SameShantenImmDraw) + S2(0.55)
		p, _ := v6PresetParams("v6_s2_q65")
		p.TenpaiMeldBTScale = 0.55
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		return p, true

	// --- Stage 2B: Global Peak Discovery (drop SmartMeldBonusQidui + sweep QRate 0.65/0.50/0.35 + S2 0.55/0.65) ---
	case "v6_s2b_clean":
		// Combine Stage 2A's two winners: nosmb + s7s8 (S2=0.55, QRate=0.65 J>=1 only, V1MeldAtSh2, BaotouSkipPeng, S7+S8)
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.55
		p.QiduiRateScale = 0.65
		p.QiduiScaleJ1Only = true
		p.EnableV1MeldAtSh2 = true
		p.BaotouSkipPeng = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		return p, true

	case "v6_s2b_q50":
		p, _ := v6PresetParams("v6_s2b_clean")
		p.QiduiRateScale = 0.50
		return p, true

	case "v6_s2b_q35":
		p, _ := v6PresetParams("v6_s2b_clean")
		p.QiduiRateScale = 0.35
		return p, true

	case "v6_s2b_q50_s265":
		p, _ := v6PresetParams("v6_s2b_q50")
		p.TenpaiMeldBTScale = 0.65
		return p, true

	// --- Stage 3: Strict Same-Seed Leave-One-Out (LOO) Reverse Ablation (seed 2026120671) ---
	case "v6_cand":
		// Full 6-pillar V6 champion candidate (= v6_s2_q65_s7s8: +0.705 ± 0.165, t=+4.28, 5/5 strata positive)
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.55
		p.QiduiRateScale = 0.65
		p.QiduiScaleJ1Only = true
		p.SmartMeldBonusQidui = true
		p.SameShantenV1MaxSh = 1
		p.SameShantenImmDraw = true
		p.EnableV1MeldAtSh2 = true
		p.BaotouSkipPeng = true
		return p, true

	case "v6_cand_s265":
		p, _ := v6PresetParams("v6_cand")
		p.TenpaiMeldBTScale = 0.65
		return p, true

	case "v6_loo_nos7s8":
		p, _ := v6PresetParams("v6_cand")
		p.SameShantenV1MaxSh = 0
		p.SameShantenImmDraw = false
		return p, true

	case "v6_loo_nosmb":
		p, _ := v6PresetParams("v6_cand")
		p.SmartMeldBonusQidui = false
		return p, true

	case "v6_loo_noqr":
		p, _ := v6PresetParams("v6_cand")
		p.QiduiRateScale = 0
		p.QiduiScaleJ1Only = false
		return p, true

	case "v6_loo_nos2":
		p, _ := v6PresetParams("v6_cand")
		p.EnableTenpaiMeldBT = false
		p.TenpaiMeldBTScale = 0
		return p, true

	case "v6_loo_nov1sh2":
		p, _ := v6PresetParams("v6_cand")
		p.EnableV1MeldAtSh2 = false
		return p, true

	case "v6_loo_nobtskip":
		p, _ := v6PresetParams("v6_cand")
		p.BaotouSkipPeng = false
		return p, true

	// --- Stage 3B: Complete Zero-Latency LOO on v6_clean5 (= v6_loo_nos7s8: +0.762, t=+5.32, seed 2026120671) ---
	case "v6_clean5":
		p, _ := v6PresetParams("v6_loo_nos7s8")
		return p, true

	case "v6_3b_nos2":
		p, _ := v6PresetParams("v6_clean5")
		p.EnableTenpaiMeldBT = false
		p.TenpaiMeldBTScale = 0
		return p, true

	case "v6_3b_nosmb":
		p, _ := v6PresetParams("v6_clean5")
		p.SmartMeldBonusQidui = false
		return p, true

	case "v6_3b_nov1sh2":
		p, _ := v6PresetParams("v6_clean5")
		p.EnableV1MeldAtSh2 = false
		return p, true

	case "v6_3b_nobtskip":
		p, _ := v6PresetParams("v6_clean5")
		p.BaotouSkipPeng = false
		return p, true

	case "v6_3b_s265":
		p, _ := v6PresetParams("v6_clean5")
		p.TenpaiMeldBTScale = 0.65
		return p, true

	// --- Stage 4: LOO-Certified Zero-Latency 4-Pillar V6 Final Champion ---
	case "v6_final":
		p := mathai.V5SolverParams()
		p.EnableTenpaiMeldBT = true
		p.TenpaiMeldBTScale = 0.65
		p.QiduiRateScale = 0.65
		p.QiduiScaleJ1Only = true
		p.SmartMeldBonusQidui = true
		p.EnableV1MeldAtSh2 = true
		return p, true

	default:
		return mathai.SolverParams{}, false
	}
}

func runGPUMode(mode, candidate, baseline, opp2, presetList, opps1v3 string, cfg mathai.RuleConfig, totalRounds int, baseSeed uint64, gpuDevice, gpuBatch int) {
	eng, err := gpubench.NewEngine(gpuDevice)
	if err != nil {
		fmt.Fprintf(os.Stderr, "GPU init failed: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()
	fmt.Printf("[GPU] Initialized %s | %s | base_seed=%d mode=%s rounds_per_table=%d YCBK=%t\n",
		eng.DeviceSummary(), eng.KernelStats(), baseSeed, mode, cfg.Rounds, cfg.YouCaiBiKao)

	mustParam := func(name string) gpubench.GpuSolverParams {
		p, ok := presetParams(name)
		if !ok {
			fmt.Fprintf(os.Stderr, "unknown preset %q\n", name)
			os.Exit(2)
		}
		return gpubench.ParamsToGPU(p)
	}

	seedCount2v2 := max(1, totalRounds/(2*cfg.Rounds))
	seedCount1v3 := max(1, totalRounds/(4*cfg.Rounds))

	switch mode {
	case "2v2":
		pA := mustParam(candidate)
		pB := mustParam(baseline)
		s, err := eng.Run2v2Duplicate(fmt.Sprintf("2v2 Duplicate: %s vs %s (YCBK=%v)", candidate, baseline, cfg.YouCaiBiKao),
			candidate, baseline, pA, pB, cfg, seedCount2v2, baseSeed, gpuBatch)
		if err != nil {
			fmt.Fprintf(os.Stderr, "GPU run error: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(s.FormatReport())

	case "v5_list":
		pB := mustParam(baseline)
		names := splitCSV(presetList)
		type row struct {
			name string
			s    gpubench.Summary2v2
		}
		rows := make([]row, 0, len(names))
		for idx, name := range names {
			pA := mustParam(name)
			s, err := eng.Run2v2Duplicate(fmt.Sprintf("[%d/%d] %s vs %s (YCBK=%v)", idx+1, len(names), name, baseline, cfg.YouCaiBiKao),
				name, baseline, pA, pB, cfg, seedCount2v2, baseSeed, gpuBatch)
			if err != nil {
				fmt.Fprintf(os.Stderr, "GPU run error (%s): %v\n", name, err)
				os.Exit(1)
			}
			fmt.Print(s.FormatReport())
			rows = append(rows, row{name: name, s: s})
		}
		fmt.Printf("\n==================== SUMMARY TABLE vs %s (%d rounds each) ====================\n", baseline, seedCount2v2*2*cfg.Rounds)
		fmt.Printf("%-20s | %15s | %6s | %6s | %5s | %5s | %5s | %5s | %5s | %6s\n",
			"Candidate", "Diff ± SE", "t-stat", "ELO500", "Win%", "BT%", "7p%", "Peng", "Chi", "rds/s")
		for _, r := range rows {
			fmt.Printf("%-20s | %+7.3f ± %5.3f | %+6.2f | %+6.1f | %5.2f | %5.1f | %5.1f | %5.3f | %5.3f | %6.0f\n",
				r.name, r.s.PairedDiff, r.s.PairedSE, r.s.TStat, r.s.H2HElo500,
				r.s.A.WinRatePerSeatRound(), r.s.A.BTRate(), r.s.A.QiduiRate(),
				r.s.A.PengPerSeatRound(), r.s.A.ChiPerSeatRound(), r.s.RoundsPerSec())
		}

	case "dual_list":
		pB1 := mustParam(baseline)
		pB2 := mustParam(opp2)
		names := splitCSV(presetList)
		type dualRow struct {
			name string
			s1   gpubench.Summary2v2
			s2   gpubench.Summary2v2
		}
		rows := make([]dualRow, 0, len(names))
		for idx, name := range names {
			pA := mustParam(name)
			s1, err := eng.Run2v2Duplicate(fmt.Sprintf("Dual[%d/%d] Track1: %s vs %s", idx+1, len(names), name, baseline),
				name, baseline, pA, pB1, cfg, seedCount2v2, baseSeed, gpuBatch)
			if err != nil {
				fmt.Fprintf(os.Stderr, "GPU Track1 error (%s): %v\n", name, err)
				os.Exit(1)
			}
			fmt.Print(s1.FormatReport())
			s2, err := eng.Run2v2Duplicate(fmt.Sprintf("Dual[%d/%d] Track2: %s vs %s", idx+1, len(names), name, opp2),
				name, opp2, pA, pB2, cfg, seedCount2v2, baseSeed+500000, gpuBatch)
			if err != nil {
				fmt.Fprintf(os.Stderr, "GPU Track2 error (%s): %v\n", name, err)
				os.Exit(1)
			}
			fmt.Print(s2.FormatReport())
			rows = append(rows, dualRow{name: name, s1: s1, s2: s2})
		}
		fmt.Printf("\n=============== DUAL-TRACK SUMMARY (%d rounds/track) ===============\n", seedCount2v2*2*cfg.Rounds)
		fmt.Printf("%-18s | %-24s | %-24s | %5s | %5s | %5s\n",
			"Candidate", "vs "+baseline+" (t, ELO)", "vs "+opp2+" (t, ELO)", "Peng", "Chi", "7p%")
		for _, r := range rows {
			fmt.Printf("%-18s | %+6.3f(t=%+5.2f,%+5.1f) | %+6.3f(t=%+5.2f,%+5.1f) | %5.3f | %5.3f | %4.1f%%\n",
				r.name,
				r.s1.PairedDiff, r.s1.TStat, r.s1.H2HElo500,
				r.s2.PairedDiff, r.s2.TStat, r.s2.H2HElo500,
				r.s1.A.PengPerSeatRound(), r.s1.A.ChiPerSeatRound(), r.s1.A.QiduiRate())
		}

	case "1v3":
		opps := splitCSV(opps1v3)
		if len(opps) != 3 {
			fmt.Fprintf(os.Stderr, "-opps must list exactly 3 comma-separated opponent presets (got %d)\n", len(opps))
			os.Exit(2)
		}
		names := [4]string{candidate, opps[0], opps[1], opps[2]}
		params := [4]gpubench.GpuSolverParams{
			mustParam(candidate),
			mustParam(opps[0]),
			mustParam(opps[1]),
			mustParam(opps[2]),
		}
		s, err := eng.Run1v3Rotational(fmt.Sprintf("1v3 Mixed: %s vs {%s, %s, %s}", candidate, opps[0], opps[1], opps[2]),
			names, params, cfg, seedCount1v3, baseSeed, gpuBatch)
		if err != nil {
			fmt.Fprintf(os.Stderr, "GPU 1v3 error: %v\n", err)
			os.Exit(1)
		}
		fmt.Print(s.FormatReport())

	default:
		fmt.Fprintf(os.Stderr, "unsupported -gpu mode %q (use: 2v2 | v5_list | dual_list | 1v3)\n", mode)
		os.Exit(2)
	}
}

func splitCSV(s string) []string {
	var out []string
	for _, item := range strings.Split(s, ",") {
		if t := strings.TrimSpace(item); t != "" {
			out = append(out, t)
		}
	}
	return out
}
