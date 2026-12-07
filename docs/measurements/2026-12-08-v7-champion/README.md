# V7 clean-core release

Base: `a22b764` plus the V7 worktree; Go 1.26.1, windows/amd64. Production `--strategy math`,
`NewV7MathSolver()` and mathbench `v7`, `v7_final`, `v7_clean_core`
select frozen V6 plus **only** post-meld gang, finite-wall transitions,
ordered competing risks, break-circle feeding and piao white-stock depletion.
The dealer-potential, K2, H1a, H6 and exact chi-argmax experiments are not
enabled. This is zero ML; the established V6 estimators and margins still apply.

## Release gates

- `go vet ./...` exited zero. The uncached full short race suite passed all
  10 packages with tests; `internal/benchpreset` has no separate test files.
  Both production binaries were rebuilt without starting either program.
  SHA-256: `hachimitsu.exe` `997a14a2431fce5a39087e07b90cd0579d58a44877a79adddc7c39f602395e19`;
  `mathbench.exe` `6f91f7547fa8cf8a22e2a598d6fe68c04b805fc2288312f90cf30ea604c763d9`.
- CLI bot: two archived post-chi reconnect snapshots produce the recorded
  added and concealed gangs. In the third replay the default policy elects
  peng on 3w, consumes its acknowledgment, then adds 9w to its earlier peng.
  No solver or `justMelded` override. Replay release tests are offline.
- The V2-V6 parameter function bodies and named constructors match
  `a22b764`; their historical action-stream hashes were not regenerated.
  Version-labelled V4/V5 final benchmarks explicitly bind the named solvers.
- On fixed reference hands evaluated against a common belief, V7 returned
  Bellman EVs **52.0346, 24.2745, 17.8604, 7.5577, 3.8398** in the order
  baotou, then shanten 0, 1, 2 and 3. Each fixture's shanten is checked.
  This is a regression check for those hands, not a universal ordering theorem.

Ryzen 7 9800X3D, non-race, same 1,084 draw / 255 response frames each run.
The two policies alternate order on each frame. Times are solver P99 in ms,
not network or ten-table scheduling latency. The unrounded V7 timings must
be strictly below 25 ms draw and 20 ms response on each run.

| Run | V6 draw | V7 draw | V6 response | V7 response |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 19.04 | 19.32 | 16.52 | 16.54 |
| 2 | 19.53 | 19.68 | 17.03 | 17.01 |
| 3 | 20.07 | 19.96 | 16.06 | 16.55 |

RTX 5080: Go/CUDA solver ABI **372/372 B**, six ABI size checks passed.
Sim/eval both use 96 registers and 0 B local memory (shared: 3,208/1,984 B).
Action identity on the deterministic corpus:

| Policy | Exact actions | Rate |
| --- | ---: | ---: |
| V4 frozen | 2,591/2,598 | 99.731% |
| V5 frozen | 2,650/2,656 | 99.774% |
| V6 champion | 2,639/2,648 | 99.660% |
| V7 champion | 2,600/2,609 | 99.655% |

V7: 2,125/2,134 draws, 192/192 peng, 283/283 chi. Each of the nine different
discard choices was checked at the CPU solver's final decision tier;
maximum absolute EV difference 3.5527136788e-15.

## Strength evidence

The current ten reports under `logs/v7-bench` ([checksums](reports.sha256))
contain 44 result sections: 17.0M + 4.0M + 6.0M + 15.4M = **42.4M reported
rounds** across stages 1-4; 530,000 physical rooms and 249,375 ten-seed block
observations. These are gross workload counts; mirror rooms, rotations and
common seeds across comparisons are not independent replicates. Excluding
`stage4_v7_final.log` gives 38.2M; no exclusion manifest is present.

| Frozen-V6 opponent, default rules | Preset | RoomDiff +/- SE (pts/room) | RoomPairW |
| --- | --- | ---: | ---: |
| stage1a_p1_vs_v6.log:35 | v7_p1_math | +2.938 +/- 0.766 | 50.30% |
| stage4_nodealer_verify.log:13 | v7_p1_math | +0.424 +/- 0.749 | 50.10% |
| stage4_clean_showdown.log:13 | **v7_clean_core** | +1.989 +/- 0.785 | 50.46% |
| stage4_v7_clean_core_multitrack.log:78 | **v7_clean_core** | -0.277 +/- 0.797 | 49.92% |

Only the last two runs include post-meld gang. Using their rounded independent
batch SEs (assuming disjoint base seeds as reported), the mean is **+0.856
+/- 0.559**, nominal 95% CI [-0.240, +1.952]; RoomPairW **50.19%**
[49.94%, 50.44%]. Each batch has 6,250 ten-seed blocks. Pooling all four
would reproduce +1.269 +/- 0.387 but estimates two different policies.
The archived summaries record seed counts, not base seeds or per-block scores.

- Heterogeneous 1v3: +19.065 +/- 2.223 vs the field, RoomPairW 53.52%
  [52.71%, 54.32%], first 28.66%, fourth 22.13%. The +1.708 pts/room vs the
  frozen V6 field report is descriptive; its paired SE was not published.
- Against live_top_v6_fast: +20.921 +/- 1.715 vs that profile. Against V6
  with YCBK enabled: +4.567 +/- 2.435, CI [-0.210, +9.344], on 0.2M rounds.
- The direct clean-room -0.912 +/- 0.852 contrast removes **both K2 and chi
  argmax** (reported as K2+chi minus core, stage4_clean_showdown.log:86).
  The other K2 contrasts use P1 or the earlier full candidate. They support
  choosing a simpler release, not a three-run equivalence proof for K2 alone.

## Recheck

```powershell
go vet ./...
go test -race -short -count=1 ./...
go test -v -count=1 -run '^TestGPUAbiStructSizes$|^TestGPUVsCPUDecisionParity$' ./internal/mathai/gpubench
go test -run '^$' -bench '^BenchmarkV7ChampionDecisionLatency$' -benchtime=1x -count=3 ./internal/mathai
go build -o bin/hachimitsu.exe ./cmd/hachimitsu
go build -o bin/mathbench.exe ./cmd/mathbench
```
