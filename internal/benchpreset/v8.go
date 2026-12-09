package benchpreset

import "github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"

const (
	a1 uint16 = 1 << iota
	a2
	b
	c1
	c2
	d1
	d2
	d3a
	d3b
	e
	w1
	w2
	w3
	v2Sh1
	sameSh1
)

const core = a1 | a2 | b | c1 | c2 | d1 | d2
const stage2 = a1 | e | d2
const candidate = a1 | e | w3 | d1

var v8 = map[string]uint16{
	"v8_a1": a1, "v8_a2": a2, "v8_a": a1 | a2,
	"v8_b": b, "v8_c1": c1, "v8_c": c1 | c2,
	"v8_d1": d1, "v8_d2": d2, "v8_d3a": d3a, "v8_d3b": d3b,
	"v8_d": d1 | d2 | d3a | d3b, "v8_e": e,
	"v8_core": core, "v8_all": core | d3a | d3b | e,
	"v8_w1": w1, "v8_w2": w2, "v8_w3": w3,
	"v8_v2sh1": v2Sh1, "v8_samesh1": sameSh1,
	"v8_s2_a1e": a1 | e, "v8_s2_core": stage2, "v8_s2_core_d1": stage2 | d1,
	"v8_s2_plus_w1": stage2 | w1, "v8_s2_plus_w2": stage2 | w2, "v8_s2_plus_w3": stage2 | w3,
	"v8_s2_plus_w12": stage2 | w1 | w2, "v8_s2_plus_w123": stage2 | w1 | w2 | w3,
	"v8_s2_plus_w123_d1": stage2 | w1 | w2 | w3 | d1,

	"v8_cand":     candidate,
	"v8_cand_noe": candidate &^ e,
}

// V8 resolves the locked release or one of the original V7-based experiments.
func V8(name string) (mathai.SolverParams, bool) {
	if name == "v8" {
		return mathai.V8SolverParams(), true
	}
	m, ok := v8[name]
	if !ok {
		return mathai.SolverParams{}, false
	}
	p := mathai.V7SolverParams()
	p.EnableBranchWiseDrawImp = m&a1 != 0
	p.EnableBranchWiseS1Imp = m&a2 != 0
	p.EnableResponsePostMeldGang = m&b != 0
	p.EnableFreeMingGang = m&c1 != 0
	p.EnableExactGangEval = m&c2 != 0
	p.DisableHistoricalGangFanTax = m&d1 != 0
	p.EnableExactMeld4Belief = m&d2 != 0
	p.CalibrateLive50Fan = m&d3a != 0
	p.CalibrateLive50Hazard = m&d3b != 0
	p.EnablePassV1AtSh2 = m&e != 0
	p.EnableS1AtSh3 = m&w1 != 0
	p.EnableV1MeldAndPassAtSh3 = m&w2 != 0
	p.EnableBaotouPostMeldGang = m&w3 != 0
	if m&v2Sh1 != 0 {
		p.EnableExactV2Sh1 = true
	}
	if m&sameSh1 != 0 {
		p.SameShantenV1MaxSh, p.SameShantenV1Core = 1, true
	}
	return p, true
}
