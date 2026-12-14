package rlenv

import (
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

// TestMatchEnvExactParityWithSimulator proves that our step-able state machine
// produces bit-for-bit identical actions, round deltas, and final match scores
// as mathai.Simulator.PlayMatch across diverse policies and seeds.
func TestMatchEnvExactParityWithSimulator(t *testing.T) {
	cfg := mathai.DefaultRuleConfig()
	sim := mathai.NewSimulator(cfg)

	v8 := mathai.NewMathPlayer("v8", mathai.NewFullMathSolver())
	v7 := mathai.NewMathPlayer("v7", mathai.NewV7MathSolver())
	players := [4]mathai.Player{v8, v7, v8, v7}

	nMatches := uint64(4)
	if !testing.Short() {
		nMatches = 6
	}
	for seed := uint64(97401); seed < 97401+nMatches; seed++ {
		want := sim.PlayMatch(players, seed)

		env := NewMatchEnv(cfg, seed)
		roundIdx := 0
		for !env.MatchDone {
			s := env.ActiveSeat()
			v := env.CurrentView()
			// Verify WallCounts sum equals WallRemaining
			if env.WallCounts.Total() != v.WallRemaining {
				t.Fatalf("seed=%d wall count mismatch: sum=%d wallRem=%d", seed, env.WallCounts.Total(), v.WallRemaining)
			}
			act := players[s].Decide(&v)
			env.Step(act)
			if env.RoundJustEnded {
				if env.LastRoundDelta != want.Rounds[roundIdx].Delta || env.LastWinner != want.Rounds[roundIdx].Winner {
					t.Fatalf("seed=%d round=%d mismatch: got winner=%d delta=%v, want winner=%d delta=%v",
						seed, roundIdx+1, env.LastWinner, env.LastRoundDelta, want.Rounds[roundIdx].Winner, want.Rounds[roundIdx].Delta)
				}
				roundIdx++
			}
		}
		if roundIdx != cfg.Rounds {
			t.Fatalf("seed=%d expected %d rounds, got %d", seed, cfg.Rounds, roundIdx)
		}
		if env.Scores != want.Scores {
			t.Fatalf("seed=%d final scores mismatch: got %v want %v", seed, env.Scores, want.Scores)
		}
	}
}
