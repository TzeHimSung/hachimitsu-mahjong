# Ten-table room benchmarks

The [released V7](../../docs/measurements/2026-12-08-v7-champion/README.md)
has three equivalent preset names: `v7`, `v7_final`, and `v7_clean_core`.
All use the same parameters as live `--strategy math`. The older
`v7_cand` is a different, experimental policy. To check the release CPU
budget against frozen V6 on identical frames (without race instrumentation):

```powershell
go test -run '^$' -bench '^BenchmarkV7ChampionDecisionLatency$' -benchtime=1x -count=3 ./internal/mathai
```

The existing single-table report includes every simulated table. An additional
candidate report groups ten consecutive wall seeds. With the default eight
rounds per table, these commands run small offline plumbing checks:

```powershell
go run ./cmd/mathbench -mode 2v2 -candidate v7_p1_all -baseline v6 -rounds 336 -seed 7127
go run ./cmd/mathbench -gpu -mode 2v2 -candidate v7_p1_all -baseline v6 -rounds 336 -seed 7127
go run ./cmd/mathbench -gpu -mode 1v3 -candidate v6 -opps opp_shiye,opp_youmiya,opp_aaa -rounds 352 -seed 7127
```

The 2v2 examples have 21 seeds: two independent blocks, four physical rooms,
and one tail seed. The 1v3 example has 11 seeds: one block, four rotated rooms,
and one tail seed. Tail seeds enter the table report only.

Scores are summed separately for each seat in each lane before ranking.
`RoomDiff` compares the mean candidate seat score with the mean opposing seat
score. `RoomPairW` compares only candidate/opponent pairs (four in 2v2, three
in 1v3), with half credit for ties. `Room1st` and `Room4th` give each tied
seat an equal share of one placing; the matching table rates use the same
convention. The legacy single-table first-place column still counts outright
firsts only.

`RoomRankPairW` is the candidate's mean result against **all three** other
seats. In 1v3 it equals `RoomPairW`; in 2v2 it is
`(2 * RoomPairW + 0.5) / 3`, since the two candidate seats play each other.
Ranking the combined scores matches the room objective, not the server's
administrative ordering of tied scores or its rating update. A positive
PairW advantage needs a lower confidence bound above **50%**, not above zero.
Incomplete blocks are not observations; duplicate inputs do not fill them.

Both SEs use the sample variance of independent ten-seed block means, not
individual seats, pairs or lanes. The 95% intervals use Student t with
`RoomCount - 1` degrees of freedom; probability limits are restricted to
0-100%. SEs and intervals are unavailable with fewer than two complete blocks.
The small examples above are not strength estimates.

## Solver controls

- `v7_p1_all` uses a constant next-dealer premium of 0.78 base units with
  games remaining and zero in the last hand; `v7_p1_b0` makes it exactly zero,
  and `v7_p1_b125` separately probes a 1.25 premium.
  The win/lose/draw assignment is exact for this two-state approximation.
  The constant is not the exact finite-horizon Markov solution.
- `v7_p1_math` applies the four wall, competing-risk, circle and stock
  corrections. For ordered risk CUDA also caps the full three-meld posterior
  at 0.88, like Go; the old CUDA control capped only its lower bound.
  The stock correction conditions the root white-tile weight on copies
  remaining in the piao recursion, not on an omniscient wall.
- H1b replaces the absolute S1 weight **only** on the one-away pass/stay
  backup. A later legal claim is not intrinsically a duplicate event.
  H1d removes the shared left-discard opportunity in the tenpai estimator;
  it is not a complete opponent discard model.
- `v7_h6_passchi` independently prices passing a real upstream peng to take
  the subsequent legal chi on the same discard. Two copies in hand plus the
  discard rule out a competing peng/kong. Only a chi the next window would
  actually accept sets a floor for peng and ming-kong; their own hurdle over
  drawing still applies. In this overlap, the chi entry margin is charged
  once, never between two legal chi choices. Frozen/non-overlap behavior is
  unchanged. H6 is independent of both H1d and K2.
- H2 refines up to three V0-ranked **wall-draw** children with V1. This is not
  an exhaustive two-ply search. H3 calibrates seven-pairs transition rates;
  the current count of whites, not the eventual total that appears in a replay,
  chooses the one-/two-white rates.
- H5 treats a first, early, unopened white circle as a mixture. The true
  discarder's intent is not observable. The 50:50 prior and the ordinary
  component's 1% hazard / 1.25 fan are experimental assumptions. Compute
  expected loss as a mixture of hazard times payout, not a product of
  independently averaged hazard and fan.

For a short, local CPU compute-latency check on the same fixed decision
corpus (not network latency), run without the race detector:

```powershell
go test -run '^$' -bench '^BenchmarkV7DecisionLatency$' -benchtime=1x -count=1 ./internal/mathai
```

The five `v7_p1_*` Phase 1 presets and thirteen `v7_h*` single-hypothesis
presets are benchmark options, not production defaults. The three opponent
presets are mathematical approximations, not fitted replicas: Shiye had 9
seven-pairs wins in 163 wins (560 seat-rounds); Youmiya accepted 62 of 65
one-joker peng opportunities (320 seat-rounds); AAA accepted 95 of 194
zero-joker chi opportunities and averaged 7.41 draws/win (240 seat-rounds).

For Stage 3, `v7_cand` is `v7_p1_all` plus H1a (meld baotou), H6 (pass
peng to preserve chi), and K=2. Its six controls are `v7_loo_nopostgang`,
`v7_loo_nomath` (all four math fixes), `v7_loo_nodealer` (legacy dealer
utility, **not** exact B=0), `v7_loo_nov2k2` (K field reset to 0),
`v7_loo_nomeldbt` and `v7_loo_nopasschi`. A LOO measures a pillar in the
presence of the other five, not its isolated effect.
With GPU `-mode v5_list -baseline v7_cand` and the LOO names in `-presets`,
each per-room result is **LOO minus full**: negate it (and reverse the CI
endpoints) to report the value of retaining the pillar. For the H1a/H6
interaction at fixed K=2, `v7_h2_v2k2` is the existing double-off control;
compare all four policies against the same opponent on paired room blocks.

To time the actual CLI candidate on the same frames as P1 and frozen V6,
or check only its CUDA decisions without running a strength benchmark:

```powershell
go test -run '^$' -bench '^BenchmarkV7CandidateDecisionLatency$' -benchtime=1x -count=3 ./internal/mathai
go test -v -count=1 -run '^TestGPUVsCPUDecisionParity$/^v7_cand$' ./internal/mathai/gpubench
```

Stage 3B is a separate V6-based ladder. `v7_clean_core` adds only post-meld
gang and the four math fixes, `v7_clean_k2` adds K=2, and `v7_clean_k2_chi`
also ranks legal chi options by raw EV before applying the entry margin once.
None enables absolute dealer potential, exact meld baotou or the H6 peng-pass
option. `v7_h2_v2k2` is the otherwise matched exact-dealer-on comparator for
`v7_clean_k2`. Old preset names still denote their original policies.
