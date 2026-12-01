# Communication timing report

Trace files: 1; complete and lossless: 1; missing footer: 0; malformed files: 0; duplicate-run files: 0; reported dropped records: 0.

Unstable clocks: 0; missing host tags: 0. Cross-seat comparisons require the same host and wall/monotonic agreement within 5 ms of each process header.

Detail coverage: 10 table(s), 10 eligible observations, 30 notification watermarks, 11 coalesced notifications, 0 HTTP attempts numbered above one. Wakes: startup 10, SSE 19, timer 1, resync 0.

| Semantic record | Operation | Outcome | Count |
|---|---|---|---:|
| state | state.full | snapshot | 20 |
| state | state.full | terminal | 10 |

Local distributions use available records once per run, even when partial. Units: ms. Percentiles are approximate (logarithmic buckets); maxima are exact to microseconds. P99 is shown only for n >= 100. A dash means not observed, not zero.

## Local stage distributions

Successful/completed outcomes. HTTP total includes observed request phases; do not sum it with its components. TTFB includes network and server waiting, not pure handler time.

| Kind | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| action | pass | ok | action | 10 | 0.000 | 0.509 | - | 0.509 |
| action | pass | ok | cooldown | 10 | 0.000 | 0.000 | - | 0.000 |
| action | pass | ok | decide | 10 | 0.000 | 0.000 | - | 0.000 |
| action | pass | ok | local_other | 10 | 0.000 | 0.000 | - | 0.000 |
| action | pass | ok | observed_to_submit | 10 | 0.000 | 0.000 | - | 0.000 |
| action | pass | ok | pace | 10 | 67.583 | 67.659 | - | 67.659 |
| action | pass | ok | queue | 10 | 606.207 | 606.473 | - | 606.473 |
| action | pass | ok | schedule | 10 | 270.335 | 603.297 | - | 603.297 |
| action | pass | ok | state_full | 10 | 0.000 | 0.000 | - | 0.000 |
| action | pass | ok | wake_to_ack | 10 | 942.079 | 1276.235 | - | 1276.235 |
| gate | state.full | ok | cooldown | 30 | 0.000 | 0.000 | - | 0.000 |
| gate | state.full | ok | pace | 30 | 67.583 | 67.583 | - | 67.659 |
| gate | state.full | ok | queue | 30 | 606.207 | 606.473 | - | 606.473 |
| http | action.pass | ok | acquire | 10 | 0.000 | 0.000 | - | 0.000 |
| http | action.pass | ok | body | 10 | 0.000 | 0.000 | - | 0.000 |
| http | action.pass | ok | json | 10 | 0.000 | 0.000 | - | 0.000 |
| http | action.pass | ok | total | 10 | 0.000 | 0.509 | - | 0.509 |
| http | action.pass | ok | ttfb | 10 | 0.000 | 0.509 | - | 0.509 |
| http | action.pass | ok | write | 10 | 0.000 | 0.000 | - | 0.000 |
| http | notify.open | ok | acquire | 10 | 0.535 | 1.053 | - | 1.053 |
| http | notify.open | ok | tcp | 10 | 0.535 | 1.051 | - | 1.051 |
| http | notify.open | ok | total | 10 | 1.583 | 2.098 | - | 2.098 |
| http | notify.open | ok | ttfb | 10 | 0.527 | 1.046 | - | 1.046 |
| http | notify.open | ok | write | 10 | 0.000 | 0.528 | - | 0.528 |
| http | state.full | ok | acquire | 30 | 0.000 | 0.000 | - | 1.051 |
| http | state.full | ok | body | 30 | 0.000 | 0.000 | - | 0.000 |
| http | state.full | ok | json | 30 | 0.000 | 0.000 | - | 0.521 |
| http | state.full | ok | tcp | 1 | 1.051 | 1.051 | - | 1.051 |
| http | state.full | ok | total | 30 | 0.000 | 0.000 | - | 2.098 |
| http | state.full | ok | ttfb | 30 | 0.000 | 0.000 | - | 0.000 |
| http | state.full | ok | write | 30 | 0.000 | 0.000 | - | 0.525 |
| stream | notify.first_frame | ok | first_frame | 10 | 0.000 | 0.000 | - | 0.000 |
| wake | sse | selected | schedule | 19 | 335.871 | 605.770 | - | 605.770 |
| wake | startup | selected | schedule | 10 | 0.000 | 0.000 | - | 0.000 |
| wake | timer | selected | schedule | 1 | 0.100 | 0.100 | - | 0.100 |

## Other outcomes and errors

| Kind | Operation | Outcome | HTTP status | API code | Count |
|---|---|---|---:|---|---:|
| stream | notify.lifetime | canceled | 200 | - | 10 |

| Kind | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| stream | notify.lifetime | canceled | lifetime | 10 | 1622.015 | 1949.020 | - | 1949.020 |

## Cold vs reused

HTTP by connection acquisition; unknown means no unambiguous transport hook. Absent DNS/TCP/TLS samples are not zero. Compare the same operation and outcome.

| Connection | Operation | Outcome | Stage | n | P50 | P95 | P99 | Max |
|---|---|---|---|---:|---:|---:|---:|---:|
| cold | notify.open | ok | acquire | 10 | 0.535 | 1.053 | - | 1.053 |
| cold | notify.open | ok | tcp | 10 | 0.535 | 1.051 | - | 1.051 |
| cold | notify.open | ok | total | 10 | 1.583 | 2.098 | - | 2.098 |
| cold | notify.open | ok | ttfb | 10 | 0.527 | 1.046 | - | 1.046 |
| cold | notify.open | ok | write | 10 | 0.000 | 0.528 | - | 0.528 |
| cold | state.full | ok | acquire | 1 | 1.051 | 1.051 | - | 1.051 |
| cold | state.full | ok | body | 1 | 0.000 | 0.000 | - | 0.000 |
| cold | state.full | ok | json | 1 | 0.521 | 0.521 | - | 0.521 |
| cold | state.full | ok | tcp | 1 | 1.051 | 1.051 | - | 1.051 |
| cold | state.full | ok | total | 1 | 2.098 | 2.098 | - | 2.098 |
| cold | state.full | ok | ttfb | 1 | 0.000 | 0.000 | - | 0.000 |
| cold | state.full | ok | write | 1 | 0.525 | 0.525 | - | 0.525 |
| reused | action.pass | ok | acquire | 10 | 0.000 | 0.000 | - | 0.000 |
| reused | action.pass | ok | body | 10 | 0.000 | 0.000 | - | 0.000 |
| reused | action.pass | ok | json | 10 | 0.000 | 0.000 | - | 0.000 |
| reused | action.pass | ok | total | 10 | 0.000 | 0.509 | - | 0.509 |
| reused | action.pass | ok | ttfb | 10 | 0.000 | 0.509 | - | 0.509 |
| reused | action.pass | ok | write | 10 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | acquire | 29 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | body | 29 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | json | 29 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | total | 29 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | ttfb | 29 | 0.000 | 0.000 | - | 0.000 |
| reused | state.full | ok | write | 29 | 0.000 | 0.000 | - | 0.000 |

## Five slowest successful passes

The first buffered notice (possibly a stale initial SSE frame) can precede an actionable state. wake_to_ack starts at the first notice or recorded timer/startup/resync wake, not at server window opening. worker_selected_to_ack starts at the exact root-cycle worker selection, using its same-process monotonic stamp. Neither interval measures the server deadline. Explicit retries can include prior action time and the wait between cycles. Run and table numbers are report-local. Times are milliseconds.

| Run | Table | Cycle | Root cycle | Previous cycle | Round | Seat | Phase | Snapshot seq | Wake | buffered notices | first seq | last seq | wake_to_ack | worker_selected_to_ack | schedule | queue | pace | cooldown | state_full | state_delta | backoff | prior_action | continuation_wait | decide | local_other | action |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 49 | 49 | - | 1 | 0 | response_peng | 2 | sse | 3 | 1 | 2 | 1276.235 | 672.938 | 603.297 | 605.770 | 67.167 | 0.000 | 0.000 | - | - | - | - | 0.000 | 0.000 | 0.000 |
| 1 | 9 | 47 | 47 | - | 1 | 0 | response_peng | 2 | sse | 1 | 1 | 1 | 1209.582 | 673.076 | 536.506 | 605.798 | 67.277 | 0.000 | 0.000 | - | - | - | - | 0.000 | 0.000 | 0.000 |
| 1 | 8 | 45 | 45 | - | 1 | 0 | response_peng | 2 | sse | 1 | 1 | 1 | 1142.826 | 673.063 | 469.762 | 605.826 | 67.236 | 0.000 | 0.000 | - | - | - | - | 0.000 | 0.000 | 0.000 |
| 1 | 7 | 43 | 43 | - | 1 | 0 | response_peng | 2 | sse | 1 | 1 | 1 | 1076.099 | 673.859 | 402.240 | 605.987 | 67.361 | 0.000 | 0.000 | - | - | - | - | 0.000 | 0.000 | 0.509 |
| 1 | 6 | 41 | 41 | - | 1 | 0 | response_peng | 2 | sse | 1 | 1 | 1 | 1008.227 | 673.513 | 334.715 | 606.408 | 67.103 | 0.000 | 0.000 | - | - | - | - | 0.000 | 0.000 | 0.000 |

## Cross-seat response timing

No replay available. Explicit server passes and cross-seat latency cannot be verified.
