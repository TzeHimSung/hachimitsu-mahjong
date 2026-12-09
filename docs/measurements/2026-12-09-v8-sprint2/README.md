# V8 Sprint 2: second-wave decision gates

Not a strength release. Working base `a3d643c` plus the existing Sprint 1 tree. New presets are opt-in; V2-V7 and the V7 production entry are not promoted or retuned. The full vectors are in `internal/benchpreset/v8.go` and checked by `TestV8SecondWaveVectors`.

## Stage 1 interpretation

The two archived RTX batch logs (SHA-256 `3504c46a2242a91c534855305d100caf3f3c04195717a6e725fe20022d0b6c93` and `e84fd75c81bf6058543cfc1725c70276d1a174ce0514e251269c41217c9232d8`) are 5+6 contrasts with frozen V7, same seed 20260801, YCBK off. Per contrast: 1M rounds, 6250 paired ten-seed blocks, not 12500 independent paired observations. Only A1 and E cross the nominal 5% match-level threshold (p=.04611, .02181); neither passes Holm correction for eleven contrasts. D2's room CI crosses zero. The overlapping joker and dealer strata are not five independent confirmations. Treat these as screening results for an independent seed, not a championship decision.

B-v7: -0.010 (SE 0.012) points/table, p=.3853; -0.100 (SE .117) points/room, 95% CI [-.331,+.130]. The code takes opponent river length, not total historical discard events. Moving a called tile into a meld can reduce the length and the estimated hazard without undoing any actual discard. Compare **the same legal post-claim hand, stack, horizon and gang**, switching only its belief:

| Public view | Source river length; lambda before/after | Gang EV with root / rebuilt | Pass EV | What changes |
|---|---|---|---:|---|
| R8 b4r6 #1303 | 7→6; .077282→.062935 | 41.223734 / 41.257692 | 20.921836 | Root vs rebuilt wall-distribution TV .00151. W3 still chooses chi 3b+4b, then bu 2b. Every replacement can take at least 40 table points. |
| R40 b2r3 #598 | 14→13; .186112→.183785 | 3.531191 / 3.637443 | -4.599475 | Non-baotou **tenpai**, not a nonready gang. W3 keeps peng 8b then bu 6t. Immediate winning mass .164265. |
| R40 synthetic: swap own 4b for available 1w | not a recorded move | -10.958781 / -10.875985 | -11.910816 | Post-bu sh=1. Old B chooses peng, W3 and B+W3 pass. A subsequent actual draw-phase decision still allows a legal gang. |

The first two differences are +.034 and +.106, not multiple points. Changing just the wall distribution also changes those EVs; a lambda-only causal explanation is not supported. The old V0 replacement-discard path lacks the immediate-discard feeding charge applied in sibling claims. W3 removes the speculative *nonready* calls; it does not invent a new feeding model for a normal tenpai gang that misses. A full-discard-history hazard or a feeding-cost change would need separate experiments.

## Implemented contracts

- W1 extends the existing bounded S1 claim approximation at three away, never on an inactive V1 horizon. Standard improvement in a closed seven-pairs-dominant hand is eligible in the newly opened layer, irrespective of A1; A1 does not change the old sh1/sh2 S1 gates. Existing mobility, two-chi quota and seven-pairs guard remain. Three potential opponents are not three independent guaranteed peng draws; the old claim weights and total cap still apply. After discarding west in R7 #610 the independent oracle sees 51 previously masked candidate children. W1 changes backup -0.715117 to -0.615580 (alone) and -0.228017 to -0.169349 (on A1).
- W2 requires V1 meld decisions and three-away V1. Stay at sh3 and one V0-ranked 4-to-3 child per relevant draw are valued after consuming exactly one wall tile. E retains its own sh2 continuations; W2 does not recursively search new 3-to-3 swaps. At each peng / each separate chi, refine at most two non-baotou sh3 discards at the original wall. Rank on raw V0, stable tile order within the surrogate comparison band; only refined candidates can win, and ordinary costs apply once. At fewer than eight live tiles, V1 has no extra expansion so the new shortlist is not used. This is a bounded decision, not a proof of lossless V0 ranking.
- W3 uses the *response* belief for the gang only; the hand, melds, source river, baotou and circle/gang chain still come from the actual successor. Post-gang baotou or sh0 required; direct ming and a fresh same-tile peng/bu are not two opportunities. W3 takes precedence over historical B when both flags are set. The actual subsequent draw is free to rebuild belief using what is then known.
- GPU ABI extends 408→428 bytes (alignment 4): W1/W2/W3 offsets 408/412/416 plus previously **unwired existing Go** switches `SameShantenV1Core` / `EnableRiverMobility` at 420/424. Both scalar and warp now honor same-shanten V1Core and the public table/left river weights. Scalar sh1 depth-two refinement and its legacy sh2 meld gate were brought into line with Go and the production warp. No hidden tiles or new fitted constants.
- `v8_v2sh1` and `v8_samesh1` are explicit V7-based exploratory vectors, not part of any of the nine Stage 2 combinations. The latter takes the *existing* V1MaxSh=1 semantics (including the existing closed-hand quad upgrade) and also enables same-shanten V1Core.

## Reproduction

Review map: `internal/mathai/{params,solver,adapter}.go`, `internal/mathai/gpubench/{types.go,kernel.cu}`, `internal/benchpreset/v8.go`, and `cmd/mathbench/{v8_test.go,rooms.md}`. CLI registration is through the existing shared preset resolver. CPU oracles: `v8_wave_test.go`, `v8_w2_test.go`, `v8_gang_test.go`, `v8_fixture_test.go`; new public witnesses in `testdata/v8_sprint2_cases.json`. Device tests and timings: `gpubench/v8_{decision_test,belief_windows_test,scalar_windows_test,sprint2_windows_test,wave_latency_test}.go` and `internal/mathai/v8_latency_test.go`. Sprint 2 makes no changes to the live bot transport.

The historical twelve named V2-V7 parameter and constructor bodies and the production constructor have identical AST hashes to `a3d643c`. The V2-V7 CPU golden streams pass. All six frozen GPU decision hashes on the 1341-frame pre-Sprint-1 corpus are unchanged; V7 `c7259950454c1dc3491446d0b7e09bfc1ad86bded85ee2a751a62ff710e03eab`.

Direct device checks on the 14 new policies x 1341 production-warp decisions: 18712/18774 identical actions, all 3542 responses identical; all 62 unequal discards had comparable CPU final-tier EV, absolute gap at most 3.56e-15. This is not a claim about every possible game state.

The separate scalar/warp hard-case suite covers 62 parameter vectors x 88 frames, including YCBK both ways, terminal walls, the 7/8-live horizon, disabled dependencies, both claim types, ambiguous claim sources, two chi options, W1 with non-unit river mobility, and all eight W masks on four foundations. For **each** device path 5456/5456 actions matched CPU literally, including 4216 responses. The previous first-wave 1024-mask gate also still passes (20224/20480 raw, 16384/16384 responses, max CPU EV gap 2.78e-17).

On a new seed, compare `v8_s2_core` directly with `v8_s2_a1e` to isolate D2; compare each `v8_s2_plus_wN` with `v8_s2_core` before judging the full combination. If deriving an increment from common-control runs, subtract matched block observations and estimate the SE of those **differences**, not the difference of the published SEs.

Build: Windows vendor NVRTC 12.8 and independent native nvcc/ptxas 13.2.78 compiled the same sm_120 source (SHA-256 `155569d2cc3260e77eba203b68ef30df66fe579bc59ddaf228e16790544c48ad`). NVRTC log 0 bytes; native warnings 0. Driver sim/eval: registers 96/96, shared 3432/2208 B, LOCAL 0/0 B. Native ptxas cumulative stacks 4352/3184 B and entry spill stores/loads 108/104 B and 4/4 B; zero LOCAL is not a zero-spill guarantee. This checkout uses a content-keyed cubin, not a project-specific DLL.

The full-width W2 prototype had response P99 21.01 and 20.33 ms. With the claim shortlist alone, an extra deeply evaluated same-min-shanten pass branch still gave 19.58, 23.02, 23.76 ms. The released experiment omits that out-of-scope 3-to-3 expansion as well as bounding the claim side; do not attribute the entire latency difference to Top-2 alone. Four archived W2 standalone decisions remained the same across the two prototypes and the final version: R1 b8 #955 peng, R2 b6 #282 pass, R4 b4 #832 peng, R6 b3 #997 chi 7b+9b.

Uncached short race: all ten packages with tests passed (`mathai` 582.017 s, `gpubench` 319.978 s, `bot` 51.293 s; `internal/benchpreset` has no direct test files). Vet passed. Ignored `bin/mathbench.exe` SHA-256: `96a1b79c4603e8b1ab7b2fad6e1dca86bd8cad795febf1845ed80074a2ef2cc5`.

Diagnostic caveat: an **earlier discarded 424-byte scalar test image** returned CUDA 700 in the response-V1 path at R1 #269. Reproduced outside Go; increasing that test context's stack limit did not resolve it. ASan/UBSan of the recovered CPU-emulated scalar functions did not find the failing device instruction. Device memcheck was unavailable under the host's WDDM debugger policy; no host settings were changed. The final **428-byte** scalar image repeatedly returned the expected action with independent Windows and WSL driver harnesses and passed the complete matrix above. This is evidence for the final binary, not a diagnosis of the old instruction. The shipped EvalViews and simulation use the warp path.

## Timing

Ryzen 7 9800X3D, Windows/amd64, non-race. Same 1088 draw and 253 response views per configuration. Nearest-rank P50/P95/P99 per run, median of three runs; the last CPU column is the **worst** P99 of all three. On the RTX 5080, each time is one batch of 1341 frames including transfers, not one frame. Each run warms each policy then times seven rotations; reported GPU time is the median of three run medians.

| V7-based policy | Draw P50 / P95 / P99 (ms) | Response P50 / P95 / P99 (ms) | Max P99 draw / response (ms) | GPU ms/1341 |
|---|---:|---:|---:|---:|
| v7 | 1.00 / 14.05 / 19.58 | 1.00 / 9.08 / 15.51 | 20.27 / 15.61 | 143.8 |
| v8_s2_core | 1.00 / 14.50 / 19.51 | 2.00 / 9.53 / 15.55 | 19.52 / 16.30 | 144.5 |
| v8_w1 | 1.00 / 14.29 / 20.06 | 1.00 / 9.50 / 15.91 | 20.52 / 16.01 | 147.0 |
| v8_w2 | 1.00 / 14.12 / 19.51 | 1.00 / 9.70 / 15.51 | 19.51 / 15.52 | 143.7 |
| v8_w3 | 1.00 / 14.02 / 19.57 | 1.00 / 9.51 / 14.51 | 20.03 / 15.51 | 143.6 |
| v8_s2_plus_w123 | 1.00 / 14.02 / 19.53 | 2.50 / 10.03 / 15.01 | 20.01 / 15.51 | 148.0 |
| v8_v2sh1 | 1.00 / 14.37 / 19.51 | 1.00 / 9.51 / 15.07 | 19.61 / 16.85 | 149.7 |
| v8_samesh1 | 1.00 / 16.56 / **26.11** | 1.00 / 10.53 / **23.03** | **26.52 / 24.11** | 186.8 |

Only `v8_samesh1` exceeds both <25 ms draw and <20 ms response limits. These are decision compute budgets, not server deadlines. As a separate stress check, uniform seeded reservoir (`rand.NewPCG(20260802,703)`) of 384 of 5046 actual sh3/sh4 eligible response frames from the 50-room audit (`gates.jsonl`): median run P99 V7 2.00 ms, W2 7.29 ms, W123 9.00 ms; full-width experimental W2 on those same frames had median P99 29.00 ms. Different conditional sample, not a substitute for the fixed release corpus.

```powershell
go vet ./...
go test -race -short -count=1 -timeout 20m ./...
go test -count=1 -v -run '^TestV8W[123]|^TestV7FrozenActionStreams$' ./internal/mathai
go test -count=1 -v -run '^(TestGPUAbiStructSizes|TestGPUVsCPUDecisionParity|TestGPUV8BeliefValues|TestV8ABIAppendOnly|TestV8Sprint2GPUDecisionParity|TestV8SecondWaveGPUCorpus)$' ./internal/mathai/gpubench
go test -run '^$' -bench '^BenchmarkV8SecondWaveLatency$' -benchtime=1x -count=3 ./internal/mathai
go test -run '^$' -bench '^BenchmarkV8SecondWaveGPU1341$' -benchtime=1x -count=3 ./internal/mathai/gpubench
go build -o bin/mathbench.exe ./cmd/mathbench
```

Both timing harnesses use four frozen V7 eight-round CPU trajectories at seeds 500001 + 17i, i=0..3. The same 1341 public frames are reused; neither parity nor timing runs create GPU games. No million-round run, public room, commit or push is part of this gate.
