# V8 production policy

The default math bot, named V8 solver, and CPU/CUDA `mathbench -candidate v8` now use V7 plus **A1, E, W3, D1 only**. The original `v8_cand` vector is retained independently; `v8_cand_noe` still omits E. No probability fit, new heuristic, or CUDA kernel edit was made to promote the candidate. This is a code release gate, not a live deployment or the planned 200k-round CPU strength test.

- A1: recognize progress in an active hand branch even if its aggregate minimum shanten is unchanged.
- E: value the two-away pass continuation at the corresponding meld-side depth.
- W3: admit a legal ready/baotou post-claim gang under the same belief as the response alternatives.
- D1: do not apply a permanent fan surcharge to an ordinary draw because of an old gang. The immediate gang replacement still earns its normal fan.

## Freeze and replay

The **pre-switch candidate** supplied the expected V8 action SHA-256: `63ff5c06409c6d277c806fb5bfab40c31b4c1b8e78be6bafcd4a73d792d87468`. The reference was generated while production was still V7; the corresponding production-stream test failed with the V7 digest before the switch and then passed with V8. Same frozen stream encoding as the earlier champions: each action contributes four bytes (kind, tile, two chi tiles) in execution order; four seats share one policy, default eight-round rules, PCG seeds 97401/97402. Those seeds produce 349/420 decisions for V8.

Compared the candidate worktree with a clean independent checkout of `a3d643c`. All twelve V2-V7 named parameter functions and solver constructors match source byte-for-byte after line-ending normalization. For each version the 113 original exported parameter/solver-setting fields have identical typed values (including exact float bits), and the twelve new Go policy fields are false. Both the legacy CPU action hashes and the raw GPU action hashes on the same 1341 public V7 frames agree across the two builds.

| Version | CPU stream SHA-256 (seeds 97401/97402) |
|---|---|
| V2 | `76410272f57349c0741b3092cb09d0195f440603985af55028a793110e83d896` |
| V3 | `3f63b22c13ba03498c45af965e06d0e45e26450be6c3472f37d2b3d61f53841f` |
| V4 | `f1cd2b3fde948a73372fe0cd03b496377fc03f0af2fcc955f0c39c760a356172` |
| V5 | `545c392c12db076050e25507feecba67cb53e1a1aa013c86530de7ec367a7954` |
| V6 | `8c75524a3268195c36da214099240a96a53362d7140dd62ac09300962583766f` |
| V7 | `165366a58216688403f7d333942691270601624c0255207a2c6e83676f654dc5` |

The production table adapter, not just a candidate solver, passed the R8 b4r6 #1303 chi (3b+4b on 5b) and R16 b4r7 #1217 pass fixtures with no fallbacks. V7 had respectively passed and taken the chi. The three archived post-claim gang sequences and 20 engineering tests (anchored chi recheck, original-ticket priority upgrades, shared cooldown, cursor/reconnect fences and related boundaries) also passed in the bot race gate.

## RTX 5080 decision gates

Eight deterministic CPU matches per version; feed every observed decision to the shipped GPU evaluation entry. Any unmatched response, incomparable discarded tile, or CPU final-tier EV gap over 1e-9 fails. These are comparisons on held frames, not a claim over all legal game states.

| Policy | Identical / total | Peng + chi windows, all matched |
|---|---:|---:|
| V2 | 2729 / 2735 | 519 |
| V3 | 2712 / 2717 | 510 |
| V4 | 2592 / 2598 | 491 |
| V5 | 2651 / 2656 | 502 |
| V6 | 2640 / 2648 | 487 |
| V7 | 2600 / 2609 | 475 |
| **V8** | **2558 / 2566** | **482** |

Totals: **18482/18529** raw actions, **3466/3466** responses, 47 unequal discards with maximum absolute CPU final-tier EV gap **3.553e-15**, zero non-tie discrepancies. The independent hard-frame suite (both YCBK rules, terminal walls, positive/negative controls) matched literally on both scalar and warp: **616/616** each for V2-V8. On the separate fixed V7 timing corpus, the release alias `v8` matched 1337/1341, all 253 responses; the other four were value ties.

Same final CUDA source SHA-256 `155569d2cc3260e77eba203b68ef30df66fe579bc59ddaf228e16790544c48ad`. Windows production NVRTC 12.8 compiled sm_120 with an empty compiler log; independent native nvcc/ptxas 13.2.78 (C++17, max 96 registers) emitted zero warnings. Go/CUDA SolverParams 428 bytes. Driver sim/eval: 96 registers each, shared 3432/2208 B and LOCAL **0/0 B**. LOCAL is not stack: native ptxas reported cumulative stack 4352/3184 B, spill stores/loads 108/104 and 4/4 bytes respectively.

## Go and binary gates

- Windows/amd64, Go 1.26.1: `go vet ./...` exited 0 with no diagnostics. `go test -race -short -count=1 ./...` passed all 10 packages with tests; `internal/benchpreset` has no direct tests, and its full vectors are exercised in `cmd/mathbench`. Package times: mathai 573.144 s, gpubench 301.637 s, bot 51.359 s. Bot replay/transport subset: 25 top-level tests, 4.028 s under race. The named hard-frame tests also passed separately under race.
- Both ignored executables rebuilt. SHA-256: `c51c65c7012f1e18b69e8cf5ef4b18212ee1ed40e53c964bafb82b24a95794b8` (mathbench); `89f67e44d829b85c2bb89f52dbcc7c0c82cbe49d84a8e2325cff02f239a835ee` (hachimitsu).
- `hachimitsu.exe --help` printed usage with default strategy math and exited 0 with no token and no connection to a loopback proxy sentinel. Help returns before constructing the platform client. CPU and GPU CLI each resolved `v8` in a 16-round local smoke; these do not estimate strength.

## Production CPU latency

Ryzen 7 9800X3D, without race instrumentation or concurrent stress tests. Each run replays the same 1088 draw and 253 response frames from four frozen V7 tables; policy order rotates by frame. Units ms, nearest-rank P50 / P95 / P99; timings exclude HTTP and the shared read gate. All three runs satisfied the strict V8 draw <25 ms / response <20 ms P99 budgets.

| Run | Frozen V7 draw | Frozen V7 response | Production V8 draw | Production V8 response |
|---|---:|---:|---:|---:|
| 1 | 1.00 / 14.50 / 19.01 | 1.00 / 9.506 / 15.02 | 1.00 / 14.01 / 19.01 | 2.00 / 10.05 / 14.68 |
| 2 | 1.00 / 14.50 / 19.03 | 1.00 / 9.505 / 15.50 | 1.00 / 14.02 / 18.55 | 2.00 / 9.556 / 15.56 |
| 3 | 1.00 / 14.03 / 19.04 | 1.00 / 9.004 / 15.47 | 1.00 / 14.01 / 19.09 | 2.00 / 9.506 / 16.01 |

## Archived strength, not rerun here

The two independent standard-rules contrasts against frozen V7 have RoomDiff +5.304 (95% CI [+2.625,+7.983]) and +4.215 ([+1.540,+6.890]) points per ten-table room. The equal-size pooled estimate is +4.760 (SE .966). The direct E-on/off result +.339 [-1.205,+1.882] and YCBK result +4.918 [-2.939,+12.775] favor V8 in point estimate, not at 95% confidence. The +4.004 mixed-pool difference is descriptive; a CI for the increment needs paired block differences. The live-top comparator is not a same-seed V7 increment. The two 200k-round Go CPU strength tracks belong to the next validation step.

## Reproduction

```powershell
go vet ./...
go test -race -short -count=1 ./...
go test -v -count=1 -run '^(TestV7FrozenActionStreams|TestV8ProductionActionStream)$' ./internal/mathai
go test -v -count=1 -run '^(TestGPUAbiStructSizes|TestV8ABIAppendOnly|TestGPUVsCPUDecisionParity|TestV8ChampionGPUCorpus|TestV8Sprint2GPUDecisionParity)$/^(V[2-5]_Frozen|V[6-8]_Champion|v[2-8])$' ./internal/mathai/gpubench
go test -run '^$' -bench '^BenchmarkV8ChampionDecisionLatency$' -benchtime=1x -count=3 ./internal/mathai
go build -o bin/mathbench.exe ./cmd/mathbench
go build -o bin/hachimitsu.exe ./cmd/hachimitsu
.\bin\hachimitsu.exe --help
```
