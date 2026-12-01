# Communication timing report

Trace files: 4; complete and lossless: 4; missing footer: 0; malformed files: 0; duplicate-run files: 0; reported dropped records: 0.

Unstable clocks: 0; missing host tags: 0. Cross-seat comparisons require the same host and wall/monotonic agreement within 5 ms of each process header.

Detail coverage: 1 table(s), 1160 eligible observations, 1382 notification watermarks, 173 coalesced notifications, 0 HTTP attempts numbered above one. Wakes: startup 4, SSE 946, timer 1394, resync 0.

Routing: env; polling: adaptive. Suppressed watermarks: stale 0, covered in flight 263. Window hints armed 241, merged with ordinary reads 0; boundary checks 224, second checks 0, reconnect wakes 0. Hints schedule reads only.

| Semantic record | Operation | Outcome | Count |
|---|---|---|---:|
| state | state.full | snapshot | 2564 |

Local distributions use available records once per run, even when partial. Units: ms. Percentiles are approximate (logarithmic buckets); maxima are exact to microseconds. P99 is shown only for n >= 100. A dash means not observed, not zero.

## Local stage distributions

Successful/completed outcomes. HTTP total includes observed request phases; do not sum it with its components. TTFB includes network and server waiting, not pure handler time.

| Kind | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| action | discard | ok | action | 64 | 39.423 | 41.983 | - | 42.804 |
| action | discard | ok | cooldown | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | decide | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | local_other | 64 | 0.000 | 0.000 | - | 0.593 |
| action | discard | ok | observed_to_submit | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | pace | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | queue | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | schedule | 64 | 0.000 | 0.343 | - | 0.611 |
| action | discard | ok | state_full | 64 | 39.423 | 41.983 | - | 61.037 |
| action | discard | ok | wake_to_ack | 64 | 78.847 | 83.967 | - | 96.688 |
| action | pass | ok | action | 220 | 39.935 | 43.519 | 49.663 | 53.588 |
| action | pass | ok | cooldown | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | decide | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | local_other | 220 | 0.000 | 0.000 | 0.000 | 0.671 |
| action | pass | ok | observed_to_submit | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | pace | 220 | 0.000 | 1.071 | 2.031 | 2.536 |
| action | pass | ok | queue | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | schedule | 220 | 0.000 | 0.663 | 0.943 | 1.102 |
| action | pass | ok | state_full | 220 | 39.423 | 44.031 | 95.231 | 253.742 |
| action | pass | ok | wake_to_ack | 220 | 79.871 | 88.063 | 137.215 | 296.198 |
| gate | state.full | ok | cooldown | 2564 | 0.000 | 0.000 | 0.000 | 0.000 |
| gate | state.full | ok | pace | 2564 | 0.000 | 0.000 | 1.071 | 5.098 |
| gate | state.full | ok | queue | 2564 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.discard | ok | acquire | 64 | 0.000 | 0.000 | - | 0.000 |
| http | action.discard | ok | body | 64 | 0.000 | 0.631 | - | 1.112 |
| http | action.discard | ok | json | 64 | 0.000 | 0.000 | - | 0.000 |
| http | action.discard | ok | total | 64 | 39.423 | 41.983 | - | 42.804 |
| http | action.discard | ok | ttfb | 64 | 39.423 | 41.983 | - | 42.300 |
| http | action.discard | ok | write | 64 | 0.000 | 0.503 | - | 0.516 |
| http | action.pass | ok | acquire | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.pass | ok | body | 220 | 0.000 | 0.519 | 0.711 | 1.004 |
| http | action.pass | ok | json | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.pass | ok | total | 220 | 39.935 | 43.519 | 49.663 | 53.588 |
| http | action.pass | ok | ttfb | 220 | 39.423 | 43.519 | 49.663 | 53.076 |
| http | action.pass | ok | write | 220 | 0.000 | 0.000 | 0.527 | 0.803 |
| http | me | ok | acquire | 8 | 0.000 | 103.128 | - | 103.128 |
| http | me | ok | body | 8 | 0.000 | 0.000 | - | 0.000 |
| http | me | ok | json | 8 | 0.000 | 0.000 | - | 0.000 |
| http | me | ok | tcp | 4 | 0.527 | 1.051 | - | 1.051 |
| http | me | ok | tls | 4 | 101.375 | 102.090 | - | 102.090 |
| http | me | ok | total | 8 | 39.935 | 147.202 | - | 147.202 |
| http | me | ok | ttfb | 8 | 39.423 | 44.935 | - | 44.935 |
| http | me | ok | write | 8 | 0.000 | 0.000 | - | 0.000 |
| http | notify.open | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | notify.open | ok | total | 4 | 38.911 | 39.353 | - | 39.353 |
| http | notify.open | ok | ttfb | 4 | 38.911 | 39.353 | - | 39.353 |
| http | notify.open | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | total | 4 | 38.911 | 43.305 | - | 43.305 |
| http | ready | ok | ttfb | 4 | 38.911 | 42.740 | - | 42.740 |
| http | ready | ok | write | 4 | 0.000 | 0.565 | - | 0.565 |
| http | rules | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | total | 4 | 188.415 | 388.812 | - | 388.812 |
| http | rules | ok | ttfb | 4 | 188.415 | 388.812 | - | 388.812 |
| http | rules | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| http | state.full | ok | acquire | 2564 | 0.000 | 0.000 | 0.000 | 0.518 |
| http | state.full | ok | body | 2564 | 0.000 | 0.000 | 0.791 | 4.454 |
| http | state.full | ok | json | 2564 | 0.000 | 0.000 | 0.519 | 1.098 |
| http | state.full | ok | total | 2564 | 39.423 | 43.007 | 51.199 | 253.742 |
| http | state.full | ok | ttfb | 2564 | 39.423 | 43.007 | 51.199 | 253.236 |
| http | state.full | ok | write | 2564 | 0.000 | 0.000 | 0.503 | 1.001 |
| http | tournament | ok | acquire | 257 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | tournament | ok | body | 257 | 0.000 | 0.000 | 0.623 | 1.503 |
| http | tournament | ok | json | 257 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | tournament | ok | total | 257 | 38.911 | 41.983 | 50.687 | 52.706 |
| http | tournament | ok | ttfb | 257 | 38.911 | 41.983 | 50.687 | 52.706 |
| http | tournament | ok | write | 257 | 0.000 | 0.000 | 0.000 | 1.501 |
| http | warmup.me | ok | acquire | 12 | 0.000 | 0.000 | - | 0.000 |
| http | warmup.me | ok | body | 12 | 0.000 | 0.000 | - | 0.000 |
| http | warmup.me | ok | json | 12 | 0.000 | 0.000 | - | 0.000 |
| http | warmup.me | ok | total | 12 | 40.447 | 308.306 | - | 308.306 |
| http | warmup.me | ok | ttfb | 12 | 40.447 | 308.306 | - | 308.306 |
| http | warmup.me | ok | write | 12 | 0.000 | 0.521 | - | 0.521 |
| lifecycle | room.admission | running | wall | 4 | 311.295 | 499.099 | - | 499.099 |
| lifecycle | warmup | ok | wall | 4 | 40.447 | 308.822 | - | 308.822 |
| stream | notify.first_frame | ok | first_frame | 4 | 0.000 | 0.000 | - | 0.000 |
| stream | notify.lifetime | closed | lifetime | 4 | 120962.582 | 120962.582 | - | 120962.582 |
| wake | phase_probe | selected | schedule | 224 | 0.495 | 0.815 | 1.407 | 1.783 |
| wake | sse | selected | schedule | 946 | 0.000 | 11.007 | 13.439 | 16.462 |
| wake | startup | selected | schedule | 4 | 0.000 | 0.000 | - | 0.000 |
| wake | timer | selected | schedule | 1394 | 0.439 | 0.847 | 1.215 | 1.544 |

## Other outcomes and errors

| Kind | Operation | Outcome | HTTP status | API code | Count |
|---|---|---|---:|---|---:|
| gate | state.full | canceled | - | - | 4 |

| Kind | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| gate | state.full | canceled | cooldown | 4 | 0.000 | 0.000 | - | 0.000 |
| gate | state.full | canceled | pace | 4 | 0.000 | 0.000 | - | 0.000 |
| gate | state.full | canceled | queue | 4 | 0.000 | 0.000 | - | 0.000 |

## Cold vs reused

HTTP by connection acquisition; unknown means no unambiguous transport hook. Absent DNS/TCP/TLS samples are not zero. Compare the same operation and outcome.

| Connection | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| cold | me | ok | acquire | 4 | 102.399 | 103.128 | - | 103.128 |
| cold | me | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| cold | me | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| cold | me | ok | tcp | 4 | 0.527 | 1.051 | - | 1.051 |
| cold | me | ok | tls | 4 | 101.375 | 102.090 | - | 102.090 |
| cold | me | ok | total | 4 | 145.407 | 147.202 | - | 147.202 |
| cold | me | ok | ttfb | 4 | 41.983 | 44.935 | - | 44.935 |
| cold | me | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | action.discard | ok | acquire | 64 | 0.000 | 0.000 | - | 0.000 |
| reused | action.discard | ok | body | 64 | 0.000 | 0.631 | - | 1.112 |
| reused | action.discard | ok | json | 64 | 0.000 | 0.000 | - | 0.000 |
| reused | action.discard | ok | total | 64 | 39.423 | 41.983 | - | 42.804 |
| reused | action.discard | ok | ttfb | 64 | 39.423 | 41.983 | - | 42.300 |
| reused | action.discard | ok | write | 64 | 0.000 | 0.503 | - | 0.516 |
| reused | action.pass | ok | acquire | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | action.pass | ok | body | 220 | 0.000 | 0.519 | 0.711 | 1.004 |
| reused | action.pass | ok | json | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | action.pass | ok | total | 220 | 39.935 | 43.519 | 49.663 | 53.588 |
| reused | action.pass | ok | ttfb | 220 | 39.423 | 43.519 | 49.663 | 53.076 |
| reused | action.pass | ok | write | 220 | 0.000 | 0.000 | 0.527 | 0.803 |
| reused | me | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | me | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | me | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | me | ok | total | 4 | 39.423 | 39.454 | - | 39.454 |
| reused | me | ok | ttfb | 4 | 39.423 | 39.454 | - | 39.454 |
| reused | me | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | notify.open | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | notify.open | ok | total | 4 | 38.911 | 39.353 | - | 39.353 |
| reused | notify.open | ok | ttfb | 4 | 38.911 | 39.353 | - | 39.353 |
| reused | notify.open | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | total | 4 | 38.911 | 43.305 | - | 43.305 |
| reused | ready | ok | ttfb | 4 | 38.911 | 42.740 | - | 42.740 |
| reused | ready | ok | write | 4 | 0.000 | 0.565 | - | 0.565 |
| reused | rules | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | total | 4 | 188.415 | 388.812 | - | 388.812 |
| reused | rules | ok | ttfb | 4 | 188.415 | 388.812 | - | 388.812 |
| reused | rules | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | acquire | 2564 | 0.000 | 0.000 | 0.000 | 0.518 |
| reused | state.full | ok | body | 2564 | 0.000 | 0.000 | 0.791 | 4.454 |
| reused | state.full | ok | json | 2564 | 0.000 | 0.000 | 0.519 | 1.098 |
| reused | state.full | ok | total | 2564 | 39.423 | 43.007 | 51.199 | 253.742 |
| reused | state.full | ok | ttfb | 2564 | 39.423 | 43.007 | 51.199 | 253.236 |
| reused | state.full | ok | write | 2564 | 0.000 | 0.000 | 0.503 | 1.001 |
| reused | tournament | ok | acquire | 257 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | tournament | ok | body | 257 | 0.000 | 0.000 | 0.623 | 1.503 |
| reused | tournament | ok | json | 257 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | tournament | ok | total | 257 | 38.911 | 41.983 | 50.687 | 52.706 |
| reused | tournament | ok | ttfb | 257 | 38.911 | 41.983 | 50.687 | 52.706 |
| reused | tournament | ok | write | 257 | 0.000 | 0.000 | 0.000 | 1.501 |
| reused | warmup.me | ok | acquire | 12 | 0.000 | 0.000 | - | 0.000 |
| reused | warmup.me | ok | body | 12 | 0.000 | 0.000 | - | 0.000 |
| reused | warmup.me | ok | json | 12 | 0.000 | 0.000 | - | 0.000 |
| reused | warmup.me | ok | total | 12 | 40.447 | 308.306 | - | 308.306 |
| reused | warmup.me | ok | ttfb | 12 | 40.447 | 308.306 | - | 308.306 |
| reused | warmup.me | ok | write | 12 | 0.000 | 0.521 | - | 0.521 |

## Five slowest successful passes

The first buffered notice (possibly a stale initial SSE frame) can precede an actionable state. wake_to_ack starts at the first notice or recorded timer/startup/resync wake, not at server window opening. worker_selected_to_ack starts at the exact root-cycle worker selection, using its same-process monotonic stamp. Neither interval measures the server deadline. Explicit retries can include prior action time and the wait between cycles. Run and table numbers are report-local. Times are milliseconds.

| Run | Table | Cycle | Root cycle | Previous cycle | Round | Seat | Phase | Snapshot seq | Wake | buffered notices | first seq | last seq | wake_to_ack | worker_selected_to_ack | schedule | queue | pace | cooldown | state_full | state_delta | backoff | prior_action | continuation_wait | decide | local_other | action |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 944 | 944 | - | 1 | 3 | response_chi | 232 | timer | 0 | - | - | 296.198 | 295.649 | 0.549 | 0.000 | 0.000 | 0.000 | 253.742 | - | - | - | - | 0.000 | 0.000 | 41.906 |
| 1 | 1 | 934 | 934 | - | 1 | 3 | response_peng | 229 | timer | 0 | - | - | 282.733 | 282.367 | 0.366 | 0.000 | 0.000 | 0.000 | 243.516 | - | - | - | - | 0.000 | 0.000 | 38.850 |
| 2 | 1 | 1256 | 1256 | - | 1 | 2 | response_peng | 307 | sse | 1 | 307 | 307 | 136.610 | 136.611 | 0.000 | 0.000 | 0.000 | 0.000 | 94.154 | - | - | - | - | 0.000 | 0.000 | 42.455 |
| 3 | 1 | 1257 | 1257 | - | 1 | 1 | response_peng | 307 | sse | 1 | 307 | 307 | 136.581 | 136.582 | 0.000 | 0.000 | 0.000 | 0.000 | 95.160 | - | - | - | - | 0.000 | 0.000 | 41.421 |
| 4 | 1 | 1254 | 1254 | - | 1 | 0 | response_peng | 307 | sse | 1 | 307 | 307 | 122.783 | 122.784 | 0.000 | 0.000 | 0.000 | 0.000 | 86.330 | - | - | - | - | 0.000 | 0.000 | 36.453 |

## Cross-seat response timing

Matched explicit passes: 220/220. Denominator: all explicit server pass events, including excluded windows.

Server auto-discards: 0; unanchored discard timeouts: 0; response timers (not auto-discards): 0; tiles drawn: 63; drawn rounds: 1; non-drawn rounds: 0; claims: 0.

Replay sequence gaps: 0; invalid round sequences: 0; unrecognized events/barriers: 0. Joins require a common game, round, ordered discard, responder and locally observed response phase. Timings below start at A's discard SUBMIT, not its ACK. The first interval includes all waiting until B first observed eligibility; it is not server processing time.

No exclusions.

| Responder | Stage (ms) | n | P50 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| All | discard_submit_to_observe | 220 | 79.871 | 1081.343 | 1097.727 | 1202.130 |
| All | observe_to_pass_submit | 220 | 0.000 | 0.000 | 0.000 | 0.000 |
| All | pass_submit_to_ack | 220 | 39.935 | 43.519 | 49.663 | 53.588 |
| All | discard_submit_to_pass_ack | 220 | 119.807 | 1130.495 | 1146.879 | 1241.843 |
| 0 (52/52) | discard_submit_to_observe | 52 | 71.679 | 1074.740 | - | 1074.740 |
| 0 (52/52) | observe_to_pass_submit | 52 | 0.000 | 0.000 | - | 0.000 |
| 0 (52/52) | pass_submit_to_ack | 52 | 34.303 | 40.959 | - | 53.588 |
| 0 (52/52) | discard_submit_to_pass_ack | 52 | 107.519 | 1111.328 | - | 1111.328 |
| 1 (56/56) | discard_submit_to_observe | 56 | 80.895 | 1081.343 | - | 1202.130 |
| 1 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 1 (56/56) | pass_submit_to_ack | 56 | 39.935 | 43.519 | - | 45.936 |
| 1 (56/56) | discard_submit_to_pass_ack | 56 | 120.831 | 1130.495 | - | 1241.843 |
| 2 (56/56) | discard_submit_to_observe | 56 | 79.871 | 1081.343 | - | 1081.399 |
| 2 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 2 (56/56) | pass_submit_to_ack | 56 | 39.935 | 43.519 | - | 51.774 |
| 2 (56/56) | discard_submit_to_pass_ack | 56 | 120.831 | 1120.299 | - | 1120.299 |
| 3 (56/56) | discard_submit_to_observe | 56 | 79.871 | 1097.727 | - | 1132.461 |
| 3 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 3 (56/56) | pass_submit_to_ack | 56 | 39.935 | 44.031 | - | 49.662 |
| 3 (56/56) | discard_submit_to_pass_ack | 56 | 119.807 | 1130.495 | - | 1174.367 |

**By phase observed by B.** The group is B's eligible snapshot before sending, not a server-confirmed acceptance phase: a generic pass carries no window ID, and a silent phase change can occur in flight. Known conflicting boundaries are excluded. Waiting for the preceding peng window can lengthen discard-to-chi observation without increasing network latency.

| B observed phase | Stage (ms) | n | P50 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| response_peng | discard_submit_to_observe | 165 | 77.823 | 86.015 | 137.055 | 137.055 |
| response_peng | observe_to_pass_submit | 165 | 0.000 | 0.000 | 0.000 | 0.000 |
| response_peng | pass_submit_to_ack | 165 | 39.935 | 43.519 | 52.223 | 53.588 |
| response_peng | discard_submit_to_pass_ack | 165 | 118.783 | 127.999 | 179.007 | 179.007 |
| response_chi | discard_submit_to_observe | 55 | 1081.343 | 1097.727 | - | 1202.130 |
| response_chi | observe_to_pass_submit | 55 | 0.000 | 0.000 | - | 0.000 |
| response_chi | pass_submit_to_ack | 55 | 39.423 | 43.007 | - | 43.428 |
| response_chi | discard_submit_to_pass_ack | 55 | 1130.495 | 1146.879 | - | 1241.843 |

Examples: up to ten slowest verified responses, ordered by discard submit to pass ACK. Each row identifies one public replay event pair, not a player.

| Round | Discard seq | Pass seq | A seat | B seat | B observed phase | Submit to observe | Observe to submit | Pass to ACK | End to end (ms) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 1 | 5 | 0 | 1 | response_chi | 1202.130 | 0.000 | 39.713 | 1241.843 |
| 1 | 229 | 233 | 2 | 3 | response_chi | 1132.461 | 0.000 | 41.906 | 1174.367 |
| 1 | 61 | 65 | 2 | 3 | response_chi | 1093.187 | 0.000 | 41.445 | 1134.633 |
| 1 | 109 | 113 | 2 | 3 | response_chi | 1084.762 | 0.000 | 39.198 | 1123.960 |
| 1 | 49 | 53 | 0 | 1 | response_chi | 1079.493 | 0.000 | 43.428 | 1122.922 |
| 1 | 277 | 281 | 2 | 3 | response_chi | 1079.352 | 0.000 | 42.589 | 1121.941 |
| 1 | 37 | 41 | 2 | 3 | response_chi | 1078.575 | 0.000 | 42.810 | 1121.386 |
| 1 | 247 | 251 | 1 | 2 | response_chi | 1081.399 | 0.000 | 38.900 | 1120.299 |
| 1 | 271 | 275 | 1 | 2 | response_chi | 1080.720 | 0.000 | 39.530 | 1120.251 |
| 1 | 301 | 305 | 2 | 3 | response_chi | 1078.525 | 0.000 | 41.681 | 1120.206 |
