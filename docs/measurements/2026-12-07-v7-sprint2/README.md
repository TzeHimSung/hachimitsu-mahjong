# V7 Sprint 2: pass-peng option and settlement checks

Base: `a22b764`, after Sprint 1. The live solver is still V6. No strength
simulation or online match was run as part of these checks.

## Reading the archived Stage 1 results

Each of the 12 runs compared a candidate with frozen V6: 1,000,000 rounds,
6,250 ten-seed mirror pairs, 12,500 physical rooms. The independent sampling
unit for the room statistics is the mirror pair, not the physical room.

| Candidate vs V6 | RoomDiff (95% CI), pts/room | RoomPairW (95% CI) | Room1st |
| --- | --- | --- | --- |
| Post-meld gang only | +0.351 [-0.074, +0.776] | 50.04% [49.93%, 50.16%] | 25.01% |
| P1 math | +2.938 [+1.437, +4.439] | 50.30% [49.96%, 50.65%] | 25.05% |
| P1 all, B=0.78 | +3.114 [+0.760, +5.467] | 50.79% [50.31%, 51.27%] | 25.38% |
| P1 all + K2 | +3.531 [+1.001, +6.062] | 50.55% [50.04%, 51.05%] | 25.29% |

Sources: `logs/v7-bench/stage1a_p1_vs_v6.log`,
`stage1b_h1_vs_v6.log`, `stage1c_h2h3_vs_v6.log`. The reported K2
`p=0.005819` belongs to a **single-table K2 vs V6** statistic, not K2 vs P1.
The +0.417 pts/room difference is descriptive. The five differences between
the printed K2 and P1 subgroup contrasts are +0.008/+0.001/+0.023/+0.019/+0.001
pts/seat-round (TotJ=0/1/2+, dealer/nondealer). These are overlapping,
partly post-decision strata, not five independent replications. Incremental
inference requires the ten-seed difference for each common block or a direct
matchup. A held-out seed also protects against selecting the best of many runs.

## H6 decision witnesses

Two tiles in hand and the current discard leave at most one for the other
two players. Only the upstream discard can be claimed by chi. A legal chi
window remains reachable with zero live wall or inside one's own circle;
an unverified live discard source must not create that option. Evaluate the
actual chi and its hypothetical continuation with the same helper. Compare
each open action once against drawing with its own margin, then against an
active chi at raw value. The peng-vs-draw hurdle remains a policy constraint
when the custom chi margin is lower. Equal peng/chi leaves the chi option.

| Witness | Draw EV | Peng EV | Chi EV | Ming-gang EV | Decision in peng window |
| --- | ---: | ---: | ---: | ---: | --- |
| First chi witness | 7.771427 | 9.419412 | 10.028679 | n/a | Pass, then chi |
| No second peng margin | 8.317366 | 9.400802 | 9.265978 | n/a | Peng |
| No second gang margin | 2.374043 | 2.037087 | 2.598520 | 2.745252 | Ming-gang |

These are modeled EVs, not measured gains per hand. The deterministic inputs
are in `internal/mathai/testdata/v7_passchi.json`; the simulator test
`TestPassPengReallyOpensChiWindow` checks the hand and board across both
windows. The two new bench presets, `v7_h6_passchi` and `v7_p1_b125`, change
one parameter each relative to P1 all. B=1.25 is a sensitivity probe.

## Operational and hardware checks

- After a room, a complete, same-account, non-regressing rating at target
  closes admission. If the counter is unchanged the log says `settled=false`.
  A stale below-target rating never authorizes another match. The budget is
  eight GETs, normally spanning 0 to 14 s at 2 s intervals, with a shared
  25 s deadline including network and retry waits. Hard cancellation wins.
- RTX 5080: solver ABI 368 bytes on both sides. Runtime attributes:
  sim 96 registers/3,208 B shared/0 B local; eval 96/1,984 B/0 B.
  All 25 checked-in H6 response windows matched their expected actions on
  CPU and GPU, including chi tile identity. A separate scalar/warp probe
  checked 27 windows per entry path. V7 all-flags parity was 2,674/2,686:
  202/202 peng, 301/301 chi, 2,171/2,183 draw. The largest CPU final-choice
  EV difference over the 12 unequal discards was 1.7763568394e-15.
- A before/after GPU decision check used 96 draw, 96 peng and 96 chi views
  per preset. Output hashes matched for V2, V3, V4, V5, V6, P1 and P1+K2.
- Non-race CPU, same 1,084 draw/255 response views, single local sample:
  draw/response p99 in ms: P1 18.51/16.19, P1+H6 18.59/16.52,
  P1+K2 16.01/16.56. These are not hard latency bounds or a speedup claim.

Reproduce the core checks from the repository root:

```powershell
go test -count=1 -run 'TestPassPeng|TestV7FrozenActionStreams' ./internal/mathai
go test -count=1 -run 'TestTargetELO|TestPostRoomELO|TestPassChi' ./internal/bot ./cmd/hachimitsu
go test -v -count=1 -run 'TestGPUAbiStructSizes|TestGPUVsCPUDecisionParity' ./internal/mathai/gpubench
go test -run '^$' -bench '^BenchmarkV7Sprint2DecisionLatency$' -benchtime=1x ./internal/mathai
```
