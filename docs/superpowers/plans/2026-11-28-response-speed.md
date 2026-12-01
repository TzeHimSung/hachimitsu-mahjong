# Response speed implementation plan

Goal: reduce live time to an authoritative actionable snapshot without guessing an action, exceeding the state budget, or changing OS routing. The existing executable was retained under the ignored bin directory (SHA-256 3ede08cef3a89b4f0e422844287bb83846a922d3f9056e4f001c256d4b232aac).

1. Test and implement a fixed env/direct Go transport and a read-only, alternating 20-pair /api/me comparison. Default to env unless every predeclared winning criterion holds.
2. Test and implement per-table notification coverage, absolute fallback and observed peng-boundary read hints. Keep the existing shared state gate, authoritative decision checks, receipt recovery and legacy scheduling.
3. Connect command-line modes and additive trace/report fields; slow room-detail polling only while every expected worker is attached. Test a fixed silent-window fixture before/after with injected transport latency, and the existing ten-table and recovery cases under both modes.
4. Build and run one four-seat private hand using the recommended route and the adaptive candidate. Compare replay-matched phase P95, state reads per discard and correct receipts to the saved 2026-11-27 baseline. Promote adaptive only on passing all gates; otherwise keep it opt-in and do not start another hand.

Completed. The [acceptance report](../../measurements/2026-11-28/README.md) records all four gates passing on env, 220/220 matched passes and no auto-discards. Adaptive is now the default and legacy remains selectable.
