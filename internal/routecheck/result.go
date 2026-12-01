package routecheck

import (
	"slices"
	"time"
)

// Empty distributions have null percentiles, distinct from a measured zero.
type Distribution struct {
	N     int      `json:"n"`
	P50MS *float64 `json:"p50_ms"`
	P95MS *float64 `json:"p95_ms"`
}

type Route struct {
	Cold         Distribution `json:"cold"`
	Warm         Distribution `json:"warm"`
	Failed       int          `json:"failed"`
	Unclassified int          `json:"unclassified"`
}

// Pair contains only classifiable warm observations in measurement order.
type Pair struct {
	First    string   `json:"first"`
	EnvMS    *float64 `json:"env_ms"`
	DirectMS *float64 `json:"direct_ms"`
}

type Result struct {
	Recommended  string `json:"recommended"`
	Reason       string `json:"reason"`
	Env          Route  `json:"env"`
	Direct       Route  `json:"direct"`
	Pairs        int    `json:"pairs"`
	DirectWins   int    `json:"direct_wins"`
	WarmPairs    []Pair `json:"warm_pairs"`
	RetryAfterMS int64  `json:"retry_after_ms,omitempty"`
}

func fallback(reason string) Result {
	return Result{Recommended: "env", Reason: reason, WarmPairs: []Pair{}}
}

type observations struct {
	cold, warm           []time.Duration
	failed, unclassified int
}

type quantiles struct {
	n        int
	medianNS float64 // An even sample count can have a half-nanosecond median.
	p95      time.Duration
}

func milliseconds(d time.Duration) *float64 {
	ms := float64(d) / float64(time.Millisecond)
	return &ms
}

func summarize(values []time.Duration) quantiles {
	n := len(values)
	if n == 0 {
		return quantiles{}
	}
	slices.Sort(values)
	lo, hi := values[(n-1)/2], values[n/2]
	return quantiles{n, (float64(lo) + float64(hi)) / 2, values[(95*n+99)/100-1]}
}

func (q quantiles) distribution() Distribution {
	if q.n == 0 {
		return Distribution{}
	}
	p50 := q.medianNS / float64(time.Millisecond)
	return Distribution{q.n, &p50, milliseconds(q.p95)}
}

func (o observations) report(warm quantiles) Route {
	return Route{summarize(o.cold).distribution(), warm.distribution(), o.failed, o.unclassified}
}

func (s *campaign) finish() Result {
	r := s.result
	env, d := summarize(s.data[environment].warm), summarize(s.data[direct].warm)
	r.Env, r.Direct = s.data[environment].report(env), s.data[direct].report(d)
	if r.Reason != "" {
		return r
	}
	gainNS := env.medianNS - d.medianNS
	switch {
	case r.Env.Failed != 0 || r.Direct.Failed != 0:
		r.Reason = "probe_failed"
	case r.Env.Unclassified != 0 || r.Direct.Unclassified != 0 || r.Env.Cold.N != 1 || r.Direct.Cold.N != 1 || r.Pairs != warmPairs:
		r.Reason = "inconclusive_reuse"
	case r.DirectWins < 15:
		r.Reason = "insufficient_wins"
	case gainNS < float64(5*time.Millisecond) || gainNS*100 < env.medianNS*15:
		r.Reason = "insufficient_median_gain"
	case d.p95 > env.p95:
		r.Reason = "p95_regression"
	default:
		r.Recommended, r.Reason = "direct", "thresholds_met"
	}
	return r
}
