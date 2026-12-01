# Communication timing report

Trace files: 4; complete and lossless: 4; missing footer: 0; malformed files: 0; duplicate-run files: 0; reported dropped records: 0.

Unstable clocks: 0; missing host tags: 0. Cross-seat comparisons require the same host and wall/monotonic agreement within 5 ms of each process header.

Detail coverage: 1 table(s), 1287 eligible observations, 1436 notification watermarks, 291 coalesced notifications, 0 HTTP attempts numbered above one. Wakes: startup 4, SSE 1145, timer 1460, resync 0.

| Semantic record | Operation | Outcome | Count |
|---|---|---|---:|
| state | state.full | snapshot | 2605 |

Local distributions use available records once per run, even when partial. Units: ms. Percentiles are approximate (logarithmic buckets); maxima are exact to microseconds. P99 is shown only for n >= 100. A dash means not observed, not zero.

## Local stage distributions

Successful/completed outcomes. HTTP total includes observed request phases; do not sum it with its components. TTFB includes network and server waiting, not pure handler time.

| Kind | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| action | discard | ok | action | 64 | 38.399 | 52.223 | - | 73.449 |
| action | discard | ok | cooldown | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | decide | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | local_other | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | observed_to_submit | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | pace | 64 | 0.000 | 12.415 | - | 28.034 |
| action | discard | ok | queue | 64 | 0.000 | 0.000 | - | 0.000 |
| action | discard | ok | schedule | 64 | 0.000 | 0.503 | - | 0.572 |
| action | discard | ok | state_full | 64 | 37.887 | 45.567 | - | 253.077 |
| action | discard | ok | wake_to_ack | 64 | 76.799 | 105.471 | - | 290.337 |
| action | pass | ok | action | 232 | 38.399 | 44.543 | 90.111 | 349.843 |
| action | pass | ok | cooldown | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | decide | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | local_other | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | observed_to_submit | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | pace | 232 | 0.000 | 27.391 | 32.255 | 32.984 |
| action | pass | ok | queue | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| action | pass | ok | schedule | 232 | 0.000 | 1.807 | 41.983 | 69.335 |
| action | pass | ok | state_full | 232 | 38.911 | 44.543 | 59.391 | 86.879 |
| action | pass | ok | wake_to_ack | 232 | 78.847 | 127.999 | 176.127 | 408.227 |
| gate | state.full | ok | cooldown | 2605 | 0.000 | 0.000 | 0.000 | 0.000 |
| gate | state.full | ok | pace | 2605 | 0.000 | 29.951 | 32.511 | 33.602 |
| gate | state.full | ok | queue | 2605 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.discard | ok | acquire | 64 | 0.000 | 0.000 | - | 0.000 |
| http | action.discard | ok | body | 64 | 0.000 | 0.018 | - | 0.569 |
| http | action.discard | ok | json | 64 | 0.000 | 0.000 | - | 0.000 |
| http | action.discard | ok | total | 64 | 38.399 | 52.223 | - | 73.449 |
| http | action.discard | ok | ttfb | 64 | 38.399 | 52.223 | - | 73.449 |
| http | action.discard | ok | write | 64 | 0.000 | 0.000 | - | 0.999 |
| http | action.pass | ok | acquire | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.pass | ok | body | 232 | 0.000 | 0.503 | 0.591 | 1.003 |
| http | action.pass | ok | json | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | action.pass | ok | total | 232 | 38.399 | 44.543 | 90.111 | 349.843 |
| http | action.pass | ok | ttfb | 232 | 38.399 | 44.031 | 90.111 | 349.843 |
| http | action.pass | ok | write | 232 | 0.000 | 0.000 | 0.599 | 1.014 |
| http | me | ok | acquire | 8 | 0.000 | 104.784 | - | 104.784 |
| http | me | ok | body | 8 | 0.000 | 0.522 | - | 0.522 |
| http | me | ok | json | 8 | 0.000 | 0.000 | - | 0.000 |
| http | me | ok | tcp | 4 | 0.527 | 1.048 | - | 1.048 |
| http | me | ok | tls | 4 | 98.303 | 103.750 | - | 103.750 |
| http | me | ok | total | 8 | 44.031 | 144.979 | - | 144.979 |
| http | me | ok | ttfb | 8 | 38.399 | 43.619 | - | 43.619 |
| http | me | ok | write | 8 | 0.000 | 0.520 | - | 0.520 |
| http | notify.open | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | notify.open | ok | total | 4 | 37.887 | 44.555 | - | 44.555 |
| http | notify.open | ok | ttfb | 4 | 37.887 | 44.555 | - | 44.555 |
| http | notify.open | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| http | ready | ok | total | 4 | 42.495 | 59.644 | - | 59.644 |
| http | ready | ok | ttfb | 4 | 42.495 | 59.123 | - | 59.123 |
| http | ready | ok | write | 4 | 0.000 | 0.520 | - | 0.520 |
| http | rules | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| http | rules | ok | total | 4 | 40.447 | 41.986 | - | 41.986 |
| http | rules | ok | ttfb | 4 | 40.447 | 41.986 | - | 41.986 |
| http | rules | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| http | state.full | ok | acquire | 2605 | 0.000 | 0.000 | 0.000 | 85.227 |
| http | state.full | ok | body | 2605 | 0.000 | 0.000 | 0.791 | 12.894 |
| http | state.full | ok | json | 2605 | 0.000 | 0.000 | 0.000 | 1.503 |
| http | state.full | ok | tcp | 1 | 0.000 | 0.000 | - | 0.000 |
| http | state.full | ok | tls | 1 | 84.673 | 84.673 | - | 84.673 |
| http | state.full | ok | total | 2605 | 37.887 | 45.567 | 68.607 | 305.935 |
| http | state.full | ok | ttfb | 2605 | 37.887 | 45.567 | 68.607 | 305.935 |
| http | state.full | ok | write | 2605 | 0.000 | 0.000 | 0.000 | 1.502 |
| http | tournament | ok | acquire | 1036 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | tournament | ok | body | 1036 | 0.000 | 0.000 | 0.711 | 29.501 |
| http | tournament | ok | json | 1036 | 0.000 | 0.000 | 0.000 | 1.502 |
| http | tournament | ok | total | 1036 | 37.887 | 44.543 | 81.919 | 260.279 |
| http | tournament | ok | ttfb | 1036 | 37.887 | 44.543 | 81.919 | 260.279 |
| http | tournament | ok | write | 1036 | 0.000 | 0.000 | 0.000 | 0.000 |
| http | warmup.me | ok | acquire | 12 | 0.000 | 0.000 | - | 0.000 |
| http | warmup.me | ok | body | 12 | 0.000 | 0.610 | - | 0.610 |
| http | warmup.me | ok | json | 12 | 0.000 | 0.000 | - | 0.000 |
| http | warmup.me | ok | total | 12 | 41.471 | 44.172 | - | 44.172 |
| http | warmup.me | ok | ttfb | 12 | 41.471 | 43.638 | - | 43.638 |
| http | warmup.me | ok | write | 12 | 0.000 | 0.000 | - | 0.000 |
| lifecycle | room.admission | running | wall | 4 | 127.999 | 141.269 | - | 141.269 |
| lifecycle | warmup | ok | wall | 4 | 41.983 | 44.172 | - | 44.172 |
| stream | notify.first_frame | ok | first_frame | 4 | 0.000 | 0.000 | - | 0.000 |
| stream | notify.lifetime | closed | lifetime | 4 | 125133.436 | 125133.436 | - | 125133.436 |
| wake | sse | selected | schedule | 1145 | 0.000 | 40.959 | 72.703 | 370.329 |
| wake | startup | selected | schedule | 4 | 0.000 | 0.000 | - | 0.000 |
| wake | timer | selected | schedule | 1460 | 0.375 | 0.735 | 0.959 | 1.852 |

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
| cold | me | ok | acquire | 4 | 99.327 | 104.784 | - | 104.784 |
| cold | me | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| cold | me | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| cold | me | ok | tcp | 4 | 0.527 | 1.048 | - | 1.048 |
| cold | me | ok | tls | 4 | 98.303 | 103.750 | - | 103.750 |
| cold | me | ok | total | 4 | 137.215 | 144.979 | - | 144.979 |
| cold | me | ok | ttfb | 4 | 37.375 | 40.194 | - | 40.194 |
| cold | me | ok | write | 4 | 0.000 | 0.520 | - | 0.520 |
| cold | state.full | ok | acquire | 1 | 85.227 | 85.227 | - | 85.227 |
| cold | state.full | ok | body | 1 | 0.000 | 0.000 | - | 0.000 |
| cold | state.full | ok | json | 1 | 0.000 | 0.000 | - | 0.000 |
| cold | state.full | ok | tcp | 1 | 0.000 | 0.000 | - | 0.000 |
| cold | state.full | ok | tls | 1 | 84.673 | 84.673 | - | 84.673 |
| cold | state.full | ok | total | 1 | 125.963 | 125.963 | - | 125.963 |
| cold | state.full | ok | ttfb | 1 | 40.223 | 40.223 | - | 40.223 |
| cold | state.full | ok | write | 1 | 0.512 | 0.512 | - | 0.512 |
| reused | action.discard | ok | acquire | 64 | 0.000 | 0.000 | - | 0.000 |
| reused | action.discard | ok | body | 64 | 0.000 | 0.018 | - | 0.569 |
| reused | action.discard | ok | json | 64 | 0.000 | 0.000 | - | 0.000 |
| reused | action.discard | ok | total | 64 | 38.399 | 52.223 | - | 73.449 |
| reused | action.discard | ok | ttfb | 64 | 38.399 | 52.223 | - | 73.449 |
| reused | action.discard | ok | write | 64 | 0.000 | 0.000 | - | 0.999 |
| reused | action.pass | ok | acquire | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | action.pass | ok | body | 232 | 0.000 | 0.503 | 0.591 | 1.003 |
| reused | action.pass | ok | json | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | action.pass | ok | total | 232 | 38.399 | 44.543 | 90.111 | 349.843 |
| reused | action.pass | ok | ttfb | 232 | 38.399 | 44.031 | 90.111 | 349.843 |
| reused | action.pass | ok | write | 232 | 0.000 | 0.000 | 0.599 | 1.014 |
| reused | me | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | me | ok | body | 4 | 0.000 | 0.522 | - | 0.522 |
| reused | me | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | me | ok | total | 4 | 38.399 | 43.619 | - | 43.619 |
| reused | me | ok | ttfb | 4 | 38.399 | 43.619 | - | 43.619 |
| reused | me | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | notify.open | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | notify.open | ok | total | 4 | 37.887 | 44.555 | - | 44.555 |
| reused | notify.open | ok | ttfb | 4 | 37.887 | 44.555 | - | 44.555 |
| reused | notify.open | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | ready | ok | total | 4 | 42.495 | 59.644 | - | 59.644 |
| reused | ready | ok | ttfb | 4 | 42.495 | 59.123 | - | 59.123 |
| reused | ready | ok | write | 4 | 0.000 | 0.520 | - | 0.520 |
| reused | rules | ok | acquire | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | body | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | json | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | rules | ok | total | 4 | 40.447 | 41.986 | - | 41.986 |
| reused | rules | ok | ttfb | 4 | 40.447 | 41.986 | - | 41.986 |
| reused | rules | ok | write | 4 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | acquire | 2604 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | state.full | ok | body | 2604 | 0.000 | 0.000 | 0.791 | 12.894 |
| reused | state.full | ok | json | 2604 | 0.000 | 0.000 | 0.000 | 1.503 |
| reused | state.full | ok | total | 2604 | 37.887 | 45.567 | 68.607 | 305.935 |
| reused | state.full | ok | ttfb | 2604 | 37.887 | 45.567 | 68.607 | 305.935 |
| reused | state.full | ok | write | 2604 | 0.000 | 0.000 | 0.000 | 1.502 |
| reused | tournament | ok | acquire | 1036 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | tournament | ok | body | 1036 | 0.000 | 0.000 | 0.711 | 29.501 |
| reused | tournament | ok | json | 1036 | 0.000 | 0.000 | 0.000 | 1.502 |
| reused | tournament | ok | total | 1036 | 37.887 | 44.543 | 81.919 | 260.279 |
| reused | tournament | ok | ttfb | 1036 | 37.887 | 44.543 | 81.919 | 260.279 |
| reused | tournament | ok | write | 1036 | 0.000 | 0.000 | 0.000 | 0.000 |
| reused | warmup.me | ok | acquire | 12 | 0.000 | 0.000 | - | 0.000 |
| reused | warmup.me | ok | body | 12 | 0.000 | 0.610 | - | 0.610 |
| reused | warmup.me | ok | json | 12 | 0.000 | 0.000 | - | 0.000 |
| reused | warmup.me | ok | total | 12 | 41.471 | 44.172 | - | 44.172 |
| reused | warmup.me | ok | ttfb | 12 | 41.471 | 43.638 | - | 43.638 |
| reused | warmup.me | ok | write | 12 | 0.000 | 0.000 | - | 0.000 |

## Five slowest successful passes

The first buffered notice (possibly a stale initial SSE frame) can precede an actionable state. wake_to_ack starts at the first notice or recorded timer/startup/resync wake, not at server window opening. worker_selected_to_ack starts at the exact root-cycle worker selection, using its same-process monotonic stamp. Neither interval measures the server deadline. Explicit retries can include prior action time and the wait between cycles. Run and table numbers are report-local. Times are milliseconds.

| Run | Table | Cycle | Root cycle | Previous cycle | Round | Seat | Phase | Snapshot seq | Wake | buffered notices | first seq | last seq | wake_to_ack | worker_selected_to_ack | schedule | queue | pace | cooldown | state_full | state_delta | backoff | prior_action | continuation_wait | decide | local_other | action |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 16 | 16 | - | 1 | 1 | response_peng | 2 | sse | 1 | 1 | 1 | 408.227 | 408.228 | 0.000 | 0.000 | 20.926 | 0.000 | 37.457 | - | - | - | - | 0.000 | 0.000 | 349.843 |
| 2 | 1 | 624 | 624 | - | 1 | 0 | response_peng | 139 | sse | 1 | 139 | 139 | 332.040 | 332.040 | 0.000 | 0.000 | 0.000 | 0.000 | 41.332 | - | - | - | - | 0.000 | 0.000 | 290.708 |
| 3 | 1 | 608 | 608 | - | 1 | 1 | response_peng | 135 | sse | 1 | 133 | 133 | 176.022 | 176.022 | 0.000 | 0.000 | 0.000 | 0.000 | 86.879 | - | - | - | - | 0.000 | 0.000 | 89.143 |
| 2 | 1 | 859 | 859 | - | 1 | 0 | response_peng | 195 | sse | 1 | 194 | 194 | 149.737 | 107.762 | 41.974 | 0.000 | 25.425 | 0.000 | 40.389 | - | - | - | - | 0.000 | 0.000 | 41.948 |
| 4 | 1 | 531 | 531 | - | 1 | 2 | response_peng | 115 | sse | 1 | 114 | 114 | 147.739 | 78.404 | 69.335 | 0.000 | 0.000 | 0.000 | 40.872 | - | - | - | - | 0.000 | 0.000 | 37.532 |

## Cross-seat response timing

Matched explicit passes: 232/232. Denominator: all explicit server pass events, including excluded windows.

Server auto-discards: 0; unanchored discard timeouts: 0; response timers (not auto-discards): 0; tiles drawn: 63; drawn rounds: 1; non-drawn rounds: 0; claims: 0.

Replay sequence gaps: 0; invalid round sequences: 0; unrecognized events/barriers: 0. Joins require a common game, round, ordered discard, responder and locally observed response phase. Timings below start at A's discard SUBMIT, not its ACK. The first interval includes all waiting until B first observed eligibility; it is not server processing time.

No exclusions.

| Responder | Stage (ms) | n | P50 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| All | discard_submit_to_observe | 232 | 78.847 | 1261.567 | 1294.335 | 1312.328 |
| All | observe_to_pass_submit | 232 | 0.000 | 0.000 | 0.000 | 0.000 |
| All | pass_submit_to_ack | 232 | 38.399 | 44.543 | 90.111 | 349.843 |
| All | discard_submit_to_pass_ack | 232 | 118.783 | 1310.719 | 1327.103 | 1350.659 |
| 0 (64/64) | discard_submit_to_observe | 64 | 80.895 | 1212.415 | - | 1280.501 |
| 0 (64/64) | observe_to_pass_submit | 64 | 0.000 | 0.000 | - | 0.000 |
| 0 (64/64) | pass_submit_to_ack | 64 | 40.447 | 45.055 | - | 290.708 |
| 0 (64/64) | discard_submit_to_pass_ack | 64 | 121.855 | 1261.567 | - | 1320.652 |
| 1 (56/56) | discard_submit_to_observe | 56 | 75.775 | 1294.335 | - | 1312.328 |
| 1 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 1 (56/56) | pass_submit_to_ack | 56 | 37.887 | 75.775 | - | 349.843 |
| 1 (56/56) | discard_submit_to_pass_ack | 56 | 115.711 | 1327.103 | - | 1350.659 |
| 2 (56/56) | discard_submit_to_observe | 56 | 78.847 | 1277.951 | - | 1285.562 |
| 2 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 2 (56/56) | pass_submit_to_ack | 56 | 38.399 | 41.983 | - | 75.345 |
| 2 (56/56) | discard_submit_to_pass_ack | 56 | 116.735 | 1310.719 | - | 1322.412 |
| 3 (56/56) | discard_submit_to_observe | 56 | 76.799 | 1245.183 | - | 1252.237 |
| 3 (56/56) | observe_to_pass_submit | 56 | 0.000 | 0.000 | - | 0.000 |
| 3 (56/56) | pass_submit_to_ack | 56 | 35.839 | 39.935 | - | 44.015 |
| 3 (56/56) | discard_submit_to_pass_ack | 56 | 111.615 | 1287.140 | - | 1287.140 |

**By phase observed by B.** The group is B's eligible snapshot before sending, not a server-confirmed acceptance phase: a generic pass carries no window ID, and a silent phase change can occur in flight. Known conflicting boundaries are excluded. Waiting for the preceding peng window can lengthen discard-to-chi observation without increasing network latency.

| B observed phase | Stage (ms) | n | P50 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|
| response_peng | discard_submit_to_observe | 174 | 77.823 | 94.207 | 112.639 | 166.655 |
| response_peng | observe_to_pass_submit | 174 | 0.000 | 0.000 | 0.000 | 0.000 |
| response_peng | pass_submit_to_ack | 174 | 38.911 | 46.591 | 290.815 | 349.843 |
| response_peng | discard_submit_to_pass_ack | 174 | 115.711 | 141.311 | 372.735 | 450.936 |
| response_chi | discard_submit_to_observe | 58 | 1245.183 | 1294.335 | - | 1312.328 |
| response_chi | observe_to_pass_submit | 58 | 0.000 | 0.000 | - | 0.000 |
| response_chi | pass_submit_to_ack | 58 | 38.399 | 44.031 | - | 44.670 |
| response_chi | discard_submit_to_pass_ack | 58 | 1277.951 | 1327.103 | - | 1350.659 |

Examples: up to ten slowest verified responses, ordered by discard submit to pass ACK. Each row identifies one public replay event pair, not a player.

| Round | Discard seq | Pass seq | A seat | B seat | B observed phase | Submit to observe | Observe to submit | Pass to ACK | End to end (ms) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 205 | 209 | 0 | 1 | response_chi | 1312.328 | 0.000 | 38.330 | 1350.659 |
| 1 | 1 | 5 | 0 | 1 | response_chi | 1289.985 | 0.000 | 37.082 | 1327.067 |
| 1 | 271 | 275 | 1 | 2 | response_chi | 1285.562 | 0.000 | 36.849 | 1322.412 |
| 1 | 223 | 227 | 3 | 0 | response_chi | 1280.501 | 0.000 | 40.151 | 1320.652 |
| 1 | 241 | 245 | 0 | 1 | response_chi | 1279.463 | 0.000 | 38.639 | 1318.103 |
| 1 | 43 | 47 | 3 | 0 | response_chi | 1271.468 | 0.000 | 39.965 | 1311.433 |
| 1 | 55 | 59 | 1 | 2 | response_chi | 1270.974 | 0.000 | 37.662 | 1308.636 |
| 1 | 7 | 11 | 1 | 2 | response_chi | 1268.125 | 0.000 | 38.159 | 1306.285 |
| 1 | 289 | 293 | 0 | 1 | response_chi | 1264.732 | 0.000 | 38.752 | 1303.484 |
| 1 | 79 | 83 | 1 | 2 | response_chi | 1264.902 | 0.000 | 38.321 | 1303.223 |
