# Communication timing implementation plan

Goal: attribute a slow pass to a measured client-side stage without sending extra requests or blocking on diagnostic file I/O. Ship a four-seat, one-round private measurement and a separate local baseline.

1. Test and implement bounded summaries, versioned per-process JSONL, monotonic durations, clock and ID correlation in `internal/timing`.
2. Instrument existing HTTP/SSE, game wakes, state pacing, retries, decisions and receipts without changing dispatch/dedup rules. Verify against injected local delays and the ten-table deadline with tracing enabled.
3. Add CLI flags and an offline report: state coverage, stage distributions, five slowest passes, and conservative replay-sequence joins across four same-host seats. Redact identifiers and omit unsupported timings.
4. Run the uncached race suite, build the actual binary, run exactly one private 1x1 room with four processes, validate its replay, and deliver measured results separately from local fixtures. Do not publicly match or auto-repeat a failed live measurement.

Completed. [Measurement and acceptance report](../../measurements/2026-11-27/README.md): all 232 explicit passes matched, all 64 discards acknowledged, no server auto-discards or lost detail. The ten-table local deadline was verified separately.
