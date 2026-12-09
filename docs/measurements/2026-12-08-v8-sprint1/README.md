# V8 Sprint 1: correctness and resource gates

Base: `a3d643c`. This is an ablation build, not a new champion. All 14 policies start at frozen V7; `NewFullMathSolver()` still selects V7. No matchmaking or million-round strength trial is part of this report.

## What the switches actually change

| Switch / preset | Scope and limits |
|---|---|
| A1 / A2 | Admit improvement of the active standard/baotou branch that the minimum across standard and seven pairs could mask. A2 does not turn off the seven-pair protection. This improves an approximation: equal shanten can still have unequal tiles, shapes and payout. It is not a proof of lossless pruning or globally monotone EV. |
| B | Compare a legal post-claim concealed/added gang with the discard continuation in the same utility units. Claim the actual river tile, remove the hand tiles once, build a fresh belief. Physical inventory is invariant; the pre-claim wall weights and opponent progress need not be. A peng of the target cannot price an immediate bu of that same target as a second route to ming. |
| C1 / C2 | Nonready ming may compete with a closed seven-pair guard, known unrestricted circle and nonempty live wall. Baotou replacement can choose a legal piao with finite white stock. The V7-sized exposure cost is a policy assumption. C2 (existing flag) refines near-ready replacements using the top two V0 discards and V1Core, not a full-width exact oracle. |
| D1 / D3a / D3b | D1 removes the permanent ordinary-draw fan surcharge of an old gang, not the replacement-chain payout. Ordinary 0-3-meld fan and collected-win calibration are separate empirical hypotheses, not rule constants. D3b updates the frozen/inhomogeneous projections consistently. |
| D2 | Allocate a common finite stock to the wall and hidden slots; let all bare hands compete for the same whites. Nonwhite pair probability is computed without replacement; simultaneous bare waits use the probability conditional on earlier failures. The posterior pins impossible transitions to zero, enforces YCBK, only defers a win on an actually returnable white/white piao, and computes fan conditional on winning. The relative likelihood 16 and 10% eligible deferral are priors. No independent floors, caps or frozen multiplier. Beyond one rotation this is a projected hazard, not full sequential Bayesian filtering. |
| E | Price a two-away pass with V1 at the post-draw wall. Keep one V0-ranked child per potential draw at three-away before refinement; neither exhaustive maximization of V1 nor one call for the entire response window. |
| F1 / F2 (transport) | ACK a pass before arming an opportunity-specific, absolute-deadline chi recheck. Early peng or 304 does not discharge it. An SSE upgrades a queued timer's existing ticket, not its age or its GET count. Dispatch selects again after pace/cooldown. A wake never authorizes a POST; stale/short reconnect reads cannot satisfy a known higher cursor. |

## Public replay fixtures

The input file is `internal/mathai/testdata/v8_cases.json`. It contains the acting seat's hand, public melds/rivers and public rule state only. No opponents' hidden tiles or replay outcomes are supplied to a solver. Seq is the archived event, not an array index.

| Room / board / round / seq | Check |
|---|---|
| R7 `a_02915be2de9f` b1r4 #610 | Frozen V7 and A2 discard 8b; A1 and A discard west. |
| R8 `a_3b64639d7930` b4r6 #1303 | B changes pass to chi with 3b+4b, preserves an existing peng eligible for bu. At least 40 table points on every replacement; modeled utility 41.258 need not equal those points. A real chi phase proves upstream provenance even when another river ends in the same face. |
| R40 `a_5fd68929152d` b2r3 #598 | B changes pass to peng; its post-claim gang is valued at +3.637 utility. Explicitly contradicted or ambiguous peng source cannot manufacture a successor. |
| R1 `a_a99c8fbea520` b3r1 #25 / b7r2 #269 | Pass to ming under C1 / C2 respectively. |
| R16 `a_2d0a1c7bc1ba` b4r7 #1217 | V7 takes chi, E passes. R1 b2r3 #563 also verifies the 3-to-2 backup against explicit child enumeration. |
| R32 `a_3579146e5ebd` b2r2 #550 | Observer 2, before seat 1's draw: estimated hazard 0.238295 to 0.740955, posterior held-white 0.723162, win-conditional fan 1.972436. This is a prediction, not the realized win rate. |
| R1 b7r2 #295 | Ordinary-draw expected fan 2.298569 to 1.585220 on removing historical gang surcharge. #295 and #550 are belief observations, not legal decisions for the observer. The decision matrix uses #278 and R32 #527 instead. |
| R6 `a_020ac57ed1ee` b0r6 #1248 | After discarding 9w, A2 preserves the protected S1 value. With that separate guard deliberately off, the backup changes from -1.448909 to -1.429546. |

## Toolchain and freeze

- Go 1.26.1, Windows/amd64, Ryzen 7 9800X3D; RTX 5080 sm_120, 84 SMs.
- The 12 historical named policy/constructor bodies (V2-V7) and the production constructor have unchanged Go ASTs against the base commit. The new CPU V7 frozen stream hash is `165366a58216688403f7d333942691270601624c0255207a2c6e83676f654dc5`; the V2-V6 golden streams remain unchanged.
- The same 1,341 public decisions evaluated with the pristine and current CUDA sources produced identical action hashes per V2, V3, V4, V5, V6 and V7. V7 hash: `c7259950454c1dc3491446d0b7e09bfc1ad86bded85ee2a751a62ff710e03eab`.
- Six CUDA sizeof checks pass. Solver params are 408 bytes, align 4; the nine new int32 slots start at 372 and end at 404. C2 reuses the existing slot.
- Production uses embedded source and a content-keyed cubin, not a project GPU DLL. Windows NVRTC 12.8 directly compiled the final source (SHA-256 `2c34eb89ab7ef03e934d306abf1f808c7169406b1d615537322d4a9aa8860e1b`), zero log bytes, cubin SHA-256 `841d5355aaa8c8d4b839bd7faa7bfef990ccbfb6ea4265967d237302f6bb6187`. No vendor DLL was replaced.
- Independent native nvcc + ptxas 13.2.78 / GCC 13.3 compiled that identical source, `nvcc --cubin -arch=sm_120 --std=c++17 --maxrregcount=96 -Xptxas=-v`, zero warnings. Cubin SHA-256 `93b8676ba182c0c929dc63ec56ba3d4884bf2e9493d675ff3bbf72b132b07df4`.
- Production driver attributes sim/eval: registers 96/96, shared 3400/2176 bytes, LOCAL 0/0. **LOCAL is not total stack/spill cost.** Native ptxas: stack 4288/3152 bytes, entry spill stores/loads 60/104 and 4/4 bytes. Same-toolchain source baseline (only native stdint include adapted): stack 3872/2896, spills 60/100 and 4/4. There is no whole-program zero-spill or unchanged-throughput claim.

## Measured results

- `go vet ./...` returned 0. The uncached short race suite passed all 10 packages with tests; `internal/benchpreset` has no test files (the CLI checks its full vectors). Elapsed per package: mathai 500.363 s, gpubench 207.840 s, bot 50.988 s. The 20 targeted bot tests also passed separately under race.
- Fake-clock / local HTTP and SSE: ten active tables, 40 dispatches; at least 70 ms between grants and at most 15 in every sliding second. Covered queued timer upgrades, self echoes, simultaneous cooldown/reselection, cancellations, same-face subsequent discards, early 200/304, late ACK, lost ACK and validated 409/5xx recovery. Two short seq25 reads cannot clear a reconnect watermark of 30. This is not a claim that all historical lost calls would have arrived in a real second.
- Frozen hardware raw parity V4 2592/2598, V5 2651/2656, V6 2640/2648, V7 2600/2609. In the V7 comparator the nine unequal discards had a maximum final-tier CPU EV gap of 3.55e-15. All response windows matched.
- Frozen V7 plus the 14 named V8 policies, each on 616 frames: 9218/9240 identical, 2160/2160 responses, 22 unequal discards with a maximum final-tier CPU gap of 1.78e-15. All ten underlying bits in both YCBK modes on ten archived legal decisions: 20224/20480 raw, 16384/16384 responses exactly matched; the 256 unequal discards had max gap 2.78e-17. No non-tie failures in either suite. These are frame tests, not an assertion about all possible game states.
- Belief probe: nine boards x six parameter masks x NH on/off; 113 values per cell, including future, frozen and reduced-wall outcomes, against Go. Synthetic same-label collisions were also checked against an independent small-stock exhaustive enumeration. The four archived gang lines and their mutations checked 198/198 actions both with the shipped warp entry and an independent scalar probe.
- Single GPU match smoke: `v8_all` vs `v7`, seed 20260800, YCBK false; 625 mirrored seeds, 1250 matches, 10000 rounds in **11.95 s (837 rounds/s)**. 62 independent complete room blocks, five leftover seeds excluded. RoomDiff -21.210, 95% CI [-54.919, +12.500]. This is neither a strength gate nor a matched peak-throughput control.
- Independent GPU cost check, **no extra GPU self-play**: the exact same 1341 public views, one warm-up, seven rotated timed batches per policy. Median EvalViews wall times in ms: V7 141.29; A 142.14; B 141.33; C 176.10; D 141.32; E 141.17; all 176.97. Focused repeat V7/C1/C2-only/C: 139.64/139.28/172.68/172.66. C2 explains the difference on these inputs, not a claim about its million-round throughput or win rate.

Final production CPU latency (ms, **without race**). Four eight-round matches played by V7; each configuration sees exactly the same 1088 draw and 253 response frames. Each entry is the median of three separately measured nearest-rank percentiles, not a percentile pooled across simulations. Order is rotated on every frame. Excludes HTTP, shared-gate queueing and server deadlines.

| Preset | Draw P50 | P95 | P99 | Response P50 | P95 | P99 | Worst of three P99 (draw / response) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v7 | 1.00 | 14.50 | 19.80 | 1.00 | 9.52 | 15.51 | 20.01 / 16.03 |
| v8_a | 1.00 | 14.34 | 19.52 | 1.00 | 9.58 | 15.39 | 20.53 / 16.06 |
| v8_b | 1.00 | 14.14 | 19.56 | 1.00 | 9.58 | 15.50 | 20.38 / 15.52 |
| v8_c | 1.00 | 14.39 | 20.10 | 1.00 | 9.51 | 15.02 | 20.53 / 16.14 |
| v8_d | 1.00 | 14.06 | 19.51 | 1.00 | 9.53 | 15.01 | 20.18 / 16.01 |
| v8_e | 1.00 | 14.50 | 19.52 | 1.51 | 9.50 | 15.54 | 19.53 / 16.01 |
| v8_all | 1.00 | 14.30 | 19.61 | 2.00 | 9.70 | 15.50 | 20.01 / 15.57 |

All three runs of all seven policies met the specified draw <25 ms / response <20 ms budgets on this corpus. This is not a worst-case bound for unseen hands. The rebuilt ignored `bin/mathbench.exe` has SHA-256 `a129eebbb431d2167017980e2f9824f706132d646bad3c4c31ee58827407d4b8`.

## Reproduction

Changed files, grouped for review:

- `internal/mathai/`: `params.go`, `rules.go`, `solver.go`, `adapter.go`, `belief.go`, new `belief_meld4.go`; `v7_golden_test.go`, `v7_latency_test.go`, new `v8_{fixture,search,gang,belief,latency}_test.go` and `testdata/v8_cases.json`.
- `internal/mathai/gpubench/`: `types.go`, `kernel.cu`, new `v8_decision_test.go`, `v8_gang_test.go`, `v8_belief_windows_test.go`.
- Bench CLI: `internal/benchpreset/v8.go`, `cmd/mathbench/{main.go,v6_gpu.go,v8_test.go,rooms.md}`. The GPU banner records seed and rule mode.
- Network: `internal/bot/{game,poll,runner,timing}.go`, new `chi_recheck.go` and `read_gate.go`; new `v8_{chi_recheck,read_gate,transport}_test.go`; `internal/platform/{types.go,v8_snapshot_proof_test.go}`, `internal/timing/recorder.go`, `internal/timingreport/report.go`.
- Planning record: `docs/superpowers/plans/2026-12-08-v8-sprint1.md`. The benchmark executable and CUDA compiler artifacts are not tracked.

```powershell
go vet ./...
go test -race -short -count=1 -timeout 20m ./...
go test -count=1 -v -run '^TestV8' ./internal/mathai ./cmd/mathbench
go test -race -short -count=1 -v -run '^TestV8' ./internal/bot
go test -v -count=1 -timeout 15m -run '^(TestGPUAbiStructSizes|TestGPUVsCPUDecisionParity|TestV8GPUDecisionParity|TestV8GPUAllMasks|TestGPUV8BeliefValues|TestGPUV8GangReplayParity|TestV8ABIAppendOnly)$' ./internal/mathai/gpubench
go test -run '^$' -bench '^BenchmarkV8DecisionLatency$' -benchtime=1x -count=3 ./internal/mathai
go build -o bin/mathbench.exe ./cmd/mathbench
.\bin\mathbench.exe -gpu -mode 2v2 -candidate v8_all -baseline v7 -rounds 10000 -seed 20260800 -gpu-batch 625
```
