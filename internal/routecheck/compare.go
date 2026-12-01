// Package routecheck compares two isolated player API pools using only GET /api/me.
package routecheck

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

const (
	environment = iota
	direct
)

const (
	warmPairs    = 20
	spacing      = 251 * time.Millisecond
	probeTimeout = 4 * time.Second
)

var (
	errConfig   = errors.New("route check: invalid endpoint, proxy configuration or missing token")
	errIdentity = errors.New("route check: identity could not be verified")
	errBackoff  = errors.New("route check: server requested backoff; no further probes were made")
	errProbe    = errors.New("route check: identity request failed")
)

// Compare does not change any other client or system setting. A fatal result
// (bad identity, backpressure, configuration, unavailable env or cancellation)
// also returns an error so automatic callers can stop rather than starting gameplay.
func Compare(ctx context.Context, baseURL, token string) (Result, error) {
	env, err := platform.NewRoutedClient(baseURL, token, "env")
	if err != nil {
		return fallback("invalid_configuration"), errConfig
	}
	defer env.Close()
	target, err := url.Parse(baseURL)
	if err != nil {
		return fallback("invalid_configuration"), errConfig
	}
	proxy, err := http.ProxyFromEnvironment(&http.Request{URL: target})
	if err != nil {
		return fallback("invalid_configuration"), errConfig
	}
	c := clock{time.Now, pause}
	if proxy == nil {
		return compare(ctx, env, nil, true, c)
	}
	d, err := platform.NewRoutedClient(baseURL, token, "direct")
	if err != nil {
		return fallback("invalid_configuration"), errConfig
	}
	defer d.Close()
	return compare(ctx, env, d, false, c)
}

type reader interface {
	Me(context.Context) (platform.Me, error)
}

type clock struct {
	now  func() time.Time
	wait func(context.Context, time.Duration) error
}

func pause(ctx context.Context, duration time.Duration) error {
	t := time.NewTimer(duration)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

type campaign struct {
	clock   clock
	pools   [2]reader
	data    [2]observations
	result  Result
	started bool
	userID  string // Consistency check only; never included in the result.
}

func compare(ctx context.Context, env, d reader, same bool, c clock) (Result, error) {
	s := campaign{clock: c, pools: [2]reader{env, d}, result: fallback("")}
	err := s.collect(ctx, same)
	return s.finish(), err
}

func (s *campaign) collect(ctx context.Context, same bool) error {
	if _, _, err := s.measure(ctx, environment, false); err != nil || s.result.Reason != "" {
		return err
	}
	if same {
		s.result.Reason = "same_route"
		return nil
	}
	if _, _, err := s.measure(ctx, direct, false); err != nil || s.result.Reason != "" {
		return err
	}
	for i := range warmPairs {
		first := i % 2
		row := Pair{First: "env"}
		if first == direct {
			row.First = "direct"
		}
		var elapsed [2]time.Duration
		for _, route := range [2]int{first, 1 - first} {
			d, valid, err := s.measure(ctx, route, true)
			if valid {
				elapsed[route] = d
				if route == environment {
					row.EnvMS = milliseconds(d)
				} else {
					row.DirectMS = milliseconds(d)
				}
			}
			if err != nil || s.result.Reason != "" {
				if row.EnvMS != nil || row.DirectMS != nil {
					s.result.WarmPairs = append(s.result.WarmPairs, row)
				}
				return err
			}
		}
		s.result.WarmPairs = append(s.result.WarmPairs, row)
		if row.EnvMS != nil && row.DirectMS != nil {
			s.result.Pairs++
			if elapsed[direct] < elapsed[environment] {
				s.result.DirectWins++
			}
		}
	}
	return nil
}

// The gap is measured from completion, not from a ticking schedule: slow
// responses never accumulate permits or cause two starts to bunch together.
func (s *campaign) measure(ctx context.Context, route int, warm bool) (time.Duration, bool, error) {
	if s.started {
		if err := s.clock.wait(ctx, spacing); err != nil {
			s.result.Reason = "canceled"
			return 0, false, err
		}
	}
	if err := ctx.Err(); err != nil {
		s.result.Reason = "canceled"
		return 0, false, err
	}
	s.started = true
	probe, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	var acquire, got atomic.Int32
	var reused atomic.Bool
	trace := &httptrace.ClientTrace{
		GetConn: func(string) { acquire.Add(1) },
		GotConn: func(info httptrace.GotConnInfo) {
			// Transport may transparently retry a read-only GET. Pace that
			// attempt too, then exclude the ambiguous sample.
			if got.Add(1) > 1 {
				_ = s.clock.wait(probe, spacing)
			}
			reused.Store(info.Reused)
		},
	}
	probe = httptrace.WithClientTrace(probe, trace)
	start := s.clock.now()
	me, err := s.pools[route].Me(probe)
	duration := s.clock.now().Sub(start)
	if err == nil {
		err = probe.Err()
	}
	side := &s.data[route]
	if err != nil {
		side.failed++
		return 0, false, s.handleError(ctx, route, err)
	}
	if strings.TrimSpace(me.UserID) == "" || s.userID != "" && me.UserID != s.userID {
		side.failed++
		s.result.Reason = "identity_unverified"
		return 0, false, errIdentity
	}
	s.userID = me.UserID
	if acquire.Load() != 1 || got.Load() != 1 || reused.Load() != warm {
		side.unclassified++
		return 0, false, nil
	}
	if warm {
		side.warm = append(side.warm, duration)
	} else {
		side.cold = append(side.cold, duration)
	}
	return duration, true, nil
}

func (s *campaign) handleError(ctx context.Context, route int, err error) error {
	var api *platform.APIError
	var tunnel *platform.ProxyConnectError
	if errors.As(err, &tunnel) {
		api = &platform.APIError{Status: tunnel.Status, RetryAfter: tunnel.RetryAfter}
	} else {
		errors.As(err, &api)
	}
	if api != nil {
		if api.RetryAfter > 0 {
			// Round up without overflowing even if Retry-After was saturated.
			s.result.RetryAfterMS = int64((api.RetryAfter-1)/time.Millisecond) + 1
		}
		switch {
		case api.Status == http.StatusTooManyRequests || api.Code == "RATE_LIMITED" || api.Code == "NEW_CONNECTION_LIMIT":
			s.result.Reason = "rate_limited"
			return errBackoff
		case api.Status == http.StatusUnauthorized || api.Status == http.StatusForbidden || api.Status == http.StatusProxyAuthRequired ||
			api.Code == "UNAUTHORIZED" || api.Code == "FORBIDDEN" || api.Code == "AUTH_UNAVAILABLE":
			s.result.Reason = "auth_rejected"
			return errIdentity
		case api.RetryAfter > 0:
			s.result.Reason = "retry_after"
			return errBackoff
		}
	}
	if ctx.Err() != nil {
		s.result.Reason = "canceled"
		return ctx.Err()
	}
	if api == nil && !errors.Is(err, platform.ErrTransport) && !errors.Is(err, context.DeadlineExceeded) {
		s.result.Reason = "identity_unverified"
		return errIdentity
	}
	// Once a probe fails the acceptance rule is impossible. Don't probe
	// again. Only a healthy, already validated env is a usable fallback.
	s.result.Reason = "probe_failed"
	if route == environment {
		return errProbe
	}
	return nil
}
