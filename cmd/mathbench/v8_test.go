package main

import (
	"reflect"
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai/gpubench"
)

func TestV8AblationVectors(t *testing.T) {
	const a1, a2, b, c1, c2 = "EnableBranchWiseDrawImp ", "EnableBranchWiseS1Imp ", "EnableResponsePostMeldGang ", "EnableFreeMingGang ", "EnableExactGangEval "
	const d1, d2, da, db, e = "DisableHistoricalGangFanTax ", "EnableExactMeld4Belief ", "CalibrateLive50Fan ", "CalibrateLive50Hazard ", "EnablePassV1AtSh2 "
	const core = a1 + a2 + b + c1 + c2 + d1 + d2
	v7 := mathai.V7SolverParams()
	for preset, keys := range map[string]string{
		"v8_a1": a1, "v8_a2": a2, "v8_a": a1 + a2, "v8_b": b, "v8_c1": c1, "v8_c": c1 + c2,
		"v8_d1": d1, "v8_d2": d2, "v8_d3a": da, "v8_d3b": db, "v8_d": d1 + d2 + da + db,
		"v8_e": e, "v8_core": core, "v8_all": core + da + db + e,
	} {
		want := v7
		gpuWant := gpubench.ParamsToGPU(v7)
		for _, f := range strings.Fields(keys) {
			reflect.ValueOf(&want).Elem().FieldByName(f).SetBool(true)
			reflect.ValueOf(&gpuWant).Elem().FieldByName(f).SetInt(1)
		}
		got, ok := presetParams(preset)
		if !ok || got != want || gpubench.ParamsToGPU(got) != gpuWant {
			t.Errorf("%s: missing or not the exact CPU/CUDA vector", preset)
		}
	}
	if _, ok := presetParams("v8_champion"); ok {
		t.Fatal("unexpected V8 alias")
	}
}

func TestV8SecondWaveVectors(t *testing.T) {
	const w1, w2, w3 = "EnableS1AtSh3 ", "EnableV1MeldAndPassAtSh3 ", "EnableBaotouPostMeldGang "
	const ae = "EnableBranchWiseDrawImp EnablePassV1AtSh2 "
	const core, d1 = ae + "EnableExactMeld4Belief ", "DisableHistoricalGangFanTax "
	for name, fields := range map[string]string{
		"v8_w1": w1, "v8_w2": w2, "v8_w3": w3,
		"v8_v2sh1": "EnableExactV2Sh1", "v8_samesh1": "SameShantenV1MaxSh SameShantenV1Core",
		"v8_s2_a1e": ae, "v8_s2_core": core, "v8_s2_core_d1": core + d1,
		"v8_s2_plus_w1": core + w1, "v8_s2_plus_w2": core + w2, "v8_s2_plus_w3": core + w3,
		"v8_s2_plus_w12": core + w1 + w2, "v8_s2_plus_w123": core + w1 + w2 + w3,
		"v8_s2_plus_w123_d1": core + d1 + w1 + w2 + w3,
	} {
		t.Run(name, func(t *testing.T) {
			got, ok := presetParams(name)
			if !ok {
				t.Fatal("missing second-wave policy")
			}
			want := mathai.V7SolverParams()
			dev := gpubench.ParamsToGPU(want)
			for _, field := range strings.Fields(fields) {
				f := reflect.ValueOf(&want).Elem().FieldByName(field)
				if field == "SameShantenV1MaxSh" {
					f.SetInt(1)
				} else {
					f.SetBool(true)
				}
				reflect.ValueOf(&dev).Elem().FieldByName(field).SetInt(1)
			}
			if got != want || gpubench.ParamsToGPU(got) != dev {
				t.Fatal("incorrect parameter vector")
			}
		})
	}
}

func TestV8CandidateVectors(t *testing.T) {
	v7 := mathai.V7SolverParams()
	for _, tc := range []struct {
		name string
		e    bool
	}{{"v8", true}, {"v8_cand", true}, {"v8_cand_noe", false}} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := presetParams(tc.name)
			if !ok {
				t.Fatal("candidate missing from the shared CLI resolver")
			}
			want, dev := v7, gpubench.ParamsToGPU(v7)
			want.EnableBranchWiseDrawImp = true
			want.EnablePassV1AtSh2 = tc.e
			want.EnableBaotouPostMeldGang = true
			want.DisableHistoricalGangFanTax = true
			dev.EnableBranchWiseDrawImp, dev.EnableBaotouPostMeldGang, dev.DisableHistoricalGangFanTax = 1, 1, 1
			if tc.e {
				dev.EnablePassV1AtSh2 = 1
			}
			if got != want || gpubench.ParamsToGPU(got) != dev {
				t.Fatal("unexpected CPU or GPU parameter difference from V7")
			}
		})
	}
	candidate, ok := presetParams("v8_cand")
	if !ok || mathai.NewFullMathSolver().Params != candidate {
		t.Fatal("the production solver must use the validated candidate policy")
	}
	if _, ok := presetParams("v8_final"); ok {
		t.Fatal("unexpected v8_final alias")
	}
}
