# V8 production lock

Baseline: mathai-v8-opt on a3d643c, retaining Sprints 1-3A. No public connection, commit, push, or 200k CPU evaluation.

1. Record the established V2-V7 stream and compute the candidate's reference SHA-256 using the pre-switch binary policy, not the prospective production constructor. Test an exact four-field delta and distinguishing public replay windows.
2. Add the two named V8 functions, route the live factory and the shared CPU/GPU bench preset to them; keep every previous version and candidate distinct. Move historical V7 benchmarks/assertions to its named constructor.
3. Run vet, the complete uncached short race suite, dedicated bot replay and fake-clock gates, strict named CPU/GPU decision checks, the old/current CUDA action hashes, native nvcc and Windows NVRTC builds and three non-race production latency runs. Rebuild both ignored executables and invoke only hachimitsu --help. Publish observations separately from previously archived match statistics.
