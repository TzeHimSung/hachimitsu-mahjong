# V7 Sprint 1: correctness and measurement record

Base: `a22b764`. The live math strategy still uses V6. There is no V7
champion. These are functional and numerical checks, not strength results.

## Corrections to the design

| Area | Implemented interpretation |
| --- | --- |
| Post-meld kong | Empty draw is not by itself a license to kong. Require a chi/peng meld and the expected closed-hand size, a live replacement and a legal meld. Frozen V6 continues to discard. |
| Finite wall | Keep the actual probability **and** payout of taking the win separately from upgrades, synthetic exits and the 0.98 exit cap. No ordinary personal draw remains on the final step. A real kong replacement is evaluated separately. A pass that exhausts the wall receives only surviving draw value minus intervening losses; this does not remove the legal claim. |
| Hazard | Per-seat hazard is conditional on the game surviving to that seat. Apply the same ordered event mass to payouts, including the frozen case and nonhomogeneous future schedule. The hazards themselves remain estimates. |
| Piao | Deplete unseen whites drawn on the hypothetical path, including the entry draw on a hypothetical kong or immediate draw. Discarding a previously held white is not another draw. Renormalize posterior weights; this is not omniscient full-deck enumeration. |
| Dealer | With k remaining hands the two-state contraction is pD + pDraw - pN. The 0.78 preset approximates the finite-horizon premium, rather than evaluating an exact calibrated chain. Use absolute next-state rewards; don't charge an opponent win again. Zero means zero. |
| H1 | Future S1 claims are not intrinsically double-counted. The pass/stay scale is an absolute experimental override; 0.55 reproduces its usual weight. J=0 alone does not imply that future wait upgrades were disabled. Compare alternative waits at identical remaining wall, including a sole future draw. Two non-left peng opportunities remain; a given left discard offers a choice, not two payouts. |
| H2/H3 | Top-K widens V1 refinements on wall draws, not every legal tree branch. Calibrating the seven-pairs first jump is an ablation, not a correction to tile frequencies. J=2+ can have its own *later* rate. |
| H5 | In the 43-room audit 66/68 non-baotou white discards were opponents', two were ours. The simulator/online view cannot know private intent. Use public features, counting claimed river tiles where their source is known. Mix hazard times fan before conditioning on a win. |
| Room evaluation | One independent observation is ten wall seeds, not the correlated two mirrors or four rotations. Score by competitor before ranking. Split score ties; administrative tie-breaking may differ. Report both cross-policy and all-rival two-player comparisons. A positive pairwise advantage means a lower CI above 50%, not merely above zero. |
| ELO / drain | Require a usable rating and an increased account games_played count before another admission. A stale below-target rating cannot authorize a new room. The count is account-wide, not a room ID; do not concurrently run another rated batch on the account. The last permitted room logs unknown settlement rather than claiming the target. SIGINT drains admitted work, including a known private room whose READY reply may have been lost; a second interrupt cancels. |

There is a **separate** pass-model hypothesis for later: an upper seat's
discard can offer chi if peng is declined. In an offline witness the omitted
chi beat the selected peng by about 0.61 modeled EV. H1d fixes the prospective
tenpai-event union, not this immediate response-tree option; adding both to
one preset would confound the proposed single-variable experiment.

## Checked on RTX 5080

* The two archived post-chi kong states give a supplement kong of East and a
  concealed kong of Red, respectively. Both archived replacement tiles win
  four fan, +40. CPU, wire policy and CUDA agree on the kong; at zero live
  wall the same states discard. A third archived round reaches the last legal
  peng with zero live wall and settles as a zero-point draw.
* The P1 stress sample exposed a 0.002637 final discard-value mismatch.
  A roughly 3.33e-16 difference in the **V0 surrogate** chose between children
  that differ by about 0.056 in V1. The V7 refinement comparator stabilizes
  this inner choice, not the final action. On 7,312 P1 states from 21
  duplicate seeds, the remaining 28 action differences have maximum CPU
  final-tier cost 3.56e-15.
* Standard V7 all-flags parity: 2,698/2,710 actions; 203/203 peng and 303/303
  chi windows. All 12 differing discards were comparable at their final CPU
  tier; maximum difference 1.78e-15. Numeric probes exercised scalar and warp
  children, not just the exported action. In particular, all 20 future hazard
  offsets were checked with ordered risk both off and on.
* Freeze is a **within-engine** claim, not a promise of CPU/GPU identity.
  V2 through V6 CPU action fingerprints match the base tree for seeds 97401
  and 97402. Across the five policies, the GPU's 3,766 action fixtures and 30
  complete eight-round matches match the corresponding original GPU outputs.
  Another 7,353 identical V6 inputs gave identical original/new GPU action
  hashes, including the previously differing CPU/GPU results.
* Release CPU, Ryzen 7 9800X3D, common corpus of 1,084 draws / 255 responses:
  draw/response P99 in ms was V6 **19.01/16.01**, V7 K2 **16.06/16.81**,
  V7 K3 **21.01/15.85**. Widening the search initially exceeded 25 ms; a
  per-decision cache reuses identical V0/V1 states under the same belief
  without changing EV. These are local, warm compute timings, not network
  response times or a production SLA.

See [offline commands and room metric definitions](../../../cmd/mathbench/rooms.md).
The tiny room samples intentionally include one leftover seed and a one-block
case whose standard error is undefined. Do not infer an Elo gain from them.

## Local acceptance

On Windows/amd64, the following all returned zero. The solver-parameters ABI
was 368 bytes on both Go and CUDA; the previously CPU-only optional future
hazard controls are now represented explicitly. Local HTTP fixtures exercise
public/private admission and drain. None of these commands enters matchmaking.

```powershell
go vet ./...
go test -race -short -count=1 ./...
go test -v -count=1 -run "TestGPUAbiStructSizes|TestGPUVsCPUDecisionParity" ./internal/mathai/gpubench
go build -o bin\mathbench.exe ./cmd/mathbench
go build -o bin\hachimitsu.exe ./cmd/hachimitsu
```
