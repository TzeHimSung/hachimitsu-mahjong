# Sprint 3B: evidence and validation

## What the room reports establish

- The six Stage 3 LOO contrasts all have room-score CIs crossing zero.
  Dealer-off minus full is -0.072 [-2.369, +2.225] pts/room. Stage 4's +3.033
  heterogeneous-pool difference is **not** a dealer-only comparison: H1a and
  H6 differ as well. The reported p=2.142e-18 tests performance against the
  field, not against V6 or the other candidate.
- Equal-weighting the two independent 6,250-block math-only vs V6 batches
  (using the reported seeds and rounded SEs) gives +1.681, SE 0.536,
  nominal 95% CI [+0.63, +2.73] pts/room. The fresh batch alone is
  +0.424 [-1.045, +1.892]. Their combined RoomPairW is about 50.20%
  [49.95%, 50.45%]. Selection used the first batch. On either scale,
  variation of paired differences is not the standalone variance of a policy.
- Sources: `logs/v7-bench/stage3_loo_vs_v7cand.log`,
  `stage4_v7_final.log`, `stage4_nodealer_verify.log` and `stage1a_p1_vs_v6.log`.

## Fixed-state replay check

Reconstructed every physical draw (including the dealer opening and kong
replacements) for all four seats in the 43 archived V6 rooms, without playing
out any new trajectory. Integrity checks include the recorded winners' Hu
legality, fan, score and round boundaries (3,431 wins, 9 dead-wall draws).
Of 106,216 draw decisions, 4,446 allowed immediate Hu. The two policies were
`v7_clean_k2` and the same vector with absolute dealer potential B=0.78.

| Legal Hu decision | Count |
| --- | ---: |
| Both take / both defer | 3,589 / 847 |
| Legacy takes; absolute potential defers | 9 |
| Absolute potential takes; legacy defers | 1 |

Every switch was between taking Hu and discarding to baotou. Dealer:
6 forward / 0 reverse (1,265 legal windows); nondealer: 3/1 (3,181);
holding 2+ whites at decision time: 5/1 (1,582). This supports the
mechanism on these fixed views, not its downstream score impact or a
causal explanation of Stage 4. Current whites are not post-game TotJ.

## Argmax and hardware

- The opening `2w` fixture has V6 values: pass 5.810258095062;
  chi `1w+3w` 7.574025079742; chi `3w+4w` 7.757721775339.
  The later call wins by 0.183696695597, less than the 0.20 entry margin.
  The frozen policy takes the first; the new flag takes the second.
- The `partition_tie` fixture was found by CPU/GPU decision parity. All
  per-tile payoffs were identical, but a 19-vs-17 relevant-tile partition
  made the warp sums differ by one FP32 ULP. Fixed draw-tile order in the
  new multi-option, one-away comparison restores the first-option tie without
  a tolerance. Single-option and flag-off windows retain the old reduction.
- RTX 5080: Go/CUDA solver layouts 372 bytes; sim/eval both 96 registers,
  0 local bytes. The nine golden cases passed on the production warp and a
  diagnostic scalar entry point. Clean K2+chi: 2,610/2,621 decisions
  identical; peng 188/188, chi 281/281; all 11 differing discards were tied
  to within 3.56e-15 CPU EV. Before/after GPU action hashes on 1,339 fixed
  frames matched for V2, V3, V4, V5, V6, P1 and the previous V7 candidate.

```powershell
go test -v -count=1 -run '^TestExactChiArgmax' ./internal/mathai
go test -v -count=1 -run '^TestGPUAbiStructSizes$|^TestGPUVsCPUDecisionParity$' ./internal/mathai/gpubench
go vet ./...
go test -race -short -count=1 ./internal/mathai ./cmd/mathbench
go build -o bin/mathbench.exe ./cmd/mathbench
```
