// Package benchpreset holds experimental configurations shared by the offline
// match runner and its measurement tests. It is not a live solver selector.
package benchpreset

import "github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"

func V7CleanCore() mathai.SolverParams {
	return mathai.V7SolverParams()
}

func V7CleanK2() mathai.SolverParams {
	p := V7CleanCore()
	p.V2ChildTopK = 2
	return p
}

func V7CleanK2Chi() mathai.SolverParams {
	p := V7CleanK2()
	p.EnableExactChiArgmax = true
	return p
}

func V7Phase1() mathai.SolverParams {
	p := V7CleanCore()
	p.UseExactDealerPotential = true
	p.ExactDealerPotentialVal = 0.78
	return p
}

func V7Candidate() mathai.SolverParams {
	p := V7Phase1()
	p.EnableExactMeldBaotou = true
	p.EnablePassPengChiOption = true
	p.V2ChildTopK = 2
	return p
}
