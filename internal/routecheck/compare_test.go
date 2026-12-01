package routecheck

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

type meFunc func(context.Context) (platform.Me, error)

func (f meFunc) Me(ctx context.Context) (platform.Me, error) { return f(ctx) }

type step struct {
	duration time.Duration
	conn     string
	identity string
	err      error
}

type start struct {
	route string
	at    time.Time
}

type simulation struct {
	t      *testing.T
	now    time.Time
	starts []start
	change func(route string, index int, step *step)
}

func (s *simulation) reader(route string) meFunc {
	index := 0
	return func(ctx context.Context) (platform.Me, error) {
		s.t.Helper()
		deadline, ok := ctx.Deadline()
		if !ok || time.Until(deadline) > 5*time.Second {
			s.t.Fatal("probe lacks a short independent deadline")
		}
		v := step{duration: 40 * time.Millisecond, conn: "reused", identity: "private-user-id"}
		if route == "direct" {
			v.duration = 22 * time.Millisecond
		}
		if index == 0 {
			v.conn = "fresh"
			v.duration += 80 * time.Millisecond
		}
		if s.change != nil {
			s.change(route, index, &v)
		}
		index++
		trace := httptrace.ContextClientTrace(ctx)
		if trace == nil || trace.GotConn == nil || trace.GetConn == nil {
			s.t.Fatal("probe lacks connection evidence")
		}
		attempt := func(reused bool) {
			trace.GetConn("fixture-address")
			trace.GotConn(httptrace.GotConnInfo{Reused: reused})
			s.starts = append(s.starts, start{route, s.now})
		}
		if v.conn != "unknown" {
			attempt(v.conn == "reused" || v.conn == "retry")
			if v.conn == "retry" {
				attempt(true)
			}
		} else {
			s.starts = append(s.starts, start{route, s.now})
		}
		s.now = s.now.Add(v.duration)
		return platform.Me{UserID: v.identity}, v.err
	}
}

func (s *simulation) run(ctx context.Context, same bool) (Result, error) {
	return compare(ctx, s.reader("env"), s.reader("direct"), same, clock{
		now: func() time.Time { return s.now },
		wait: func(ctx context.Context, d time.Duration) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			s.now = s.now.Add(d)
			return nil
		},
	})
}

func TestPairsAlternateStayPacedAndSeparateColdFromWarm(t *testing.T) {
	s := simulation{t: t}
	result, err := s.run(t.Context(), false)
	if err != nil || result.Recommended != "direct" || result.Pairs != 20 || result.DirectWins != 20 ||
		result.Env.Cold.N != 1 || result.Direct.Cold.N != 1 || result.Env.Warm.N != 20 || result.Direct.Warm.N != 20 ||
		*result.Env.Cold.P50MS != 120 || *result.Direct.Cold.P95MS != 102 || *result.Env.Warm.P50MS != 40 || *result.Direct.Warm.P95MS != 22 {
		t.Fatalf("bad evidence or recommendation: %+v, %v", result, err)
	}
	want := []string{"env", "direct"}
	for i := range 20 {
		if i%2 == 0 {
			want = append(want, "env", "direct")
		} else {
			want = append(want, "direct", "env")
		}
	}
	if len(s.starts) != len(want) || len(result.WarmPairs) != 20 {
		t.Fatalf("got %d starts, %d pair records", len(s.starts), len(result.WarmPairs))
	}
	for i, st := range s.starts {
		if st.route != want[i] || i > 0 && st.at.Sub(s.starts[i-1].at) < 251*time.Millisecond ||
			i >= 4 && st.at.Sub(s.starts[i-4].at) <= time.Second {
			t.Fatalf("pacing or order at request %d: %+v", i, st)
		}
	}
	for i, p := range result.WarmPairs {
		if p.First != want[2+2*i] || p.EnvMS == nil || *p.EnvMS != 40 || p.DirectMS == nil || *p.DirectMS != 22 {
			t.Fatalf("pair %d: %+v", i, p)
		}
	}
}

func TestAllFourDecisionThresholdsUseUnroundedWarmLatency(t *testing.T) {
	for _, tc := range []struct {
		name         string
		env, direct  time.Duration
		faster, tail int
		recommend    string
	}{
		{"exactly 15 wins and 15 percent; tail ties", 40e6, 34e6, 15, 0, "direct"},
		{"ties are not wins", 40e6, 34e6, 14, 0, "env"},
		{"exactly five milliseconds", 20e6, 15e6, 20, 0, "direct"},
		{"below five milliseconds", 20e6, 15e6 + 1, 20, 0, "env"},
		{"below fifteen percent", 40e6, 34e6 + 1, 20, 0, "env"},
		{"95th percentile regressed despite 18 wins", 40e6, 25e6, 18, 2, "env"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := simulation{t: t, change: func(route string, index int, v *step) {
				if index == 0 {
					return
				}
				v.duration = tc.env
				if route == "direct" && index <= tc.faster {
					v.duration = tc.direct
				}
				if route == "direct" && index > 20-tc.tail {
					v.duration = tc.env + 1
				}
			}}
			r, err := s.run(t.Context(), false)
			if err != nil || r.Recommended != tc.recommend || r.DirectWins != tc.faster || r.Reason == "" {
				t.Fatalf("result=%+v err=%v", r, err)
			}
		})
	}
}

func TestMedianGatePreservesHalfNanosecondForEvenSampleCounts(t *testing.T) {
	s := simulation{t: t, change: func(route string, index int, v *step) {
		if index == 0 {
			return
		}
		v.duration = 20 * time.Millisecond
		if route == "direct" {
			v.duration = 15 * time.Millisecond
			if index > 10 {
				v.duration++
			}
		}
	}}
	r, err := s.run(t.Context(), false)
	if err != nil || r.Recommended != "env" || r.Reason != "insufficient_median_gain" || *r.Direct.Warm.P50MS != 15.0000005 {
		t.Fatalf("rounded an insufficient median gain into a passing one: %+v, %v", r, err)
	}
}

func TestMissingReuseRetriesAndFailuresCannotRecommendDirect(t *testing.T) {
	for _, tc := range []struct {
		name, route, conn string
		index             int
		err               error
	}{
		{"reused cold", "direct", "reused", 0, nil},
		{"fresh warm", "direct", "fresh", 3, nil},
		{"unknown warm", "env", "unknown", 4, nil},
		{"transparent retry", "direct", "retry", 5, nil},
		{"direct transport failure", "direct", "unknown", 2, platform.ErrTransport},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := simulation{t: t, change: func(route string, index int, v *step) {
				if route == tc.route && index == tc.index {
					v.conn, v.err = tc.conn, tc.err
				}
			}}
			r, err := s.run(t.Context(), false)
			side := r.Direct
			if tc.route == "env" {
				side = r.Env
			}
			invalid := side.Unclassified
			if tc.err != nil {
				invalid = side.Failed
			}
			if err != nil || r.Recommended != "env" || invalid != 1 ||
				tc.index == 0 && (side.Cold.N != 0 || side.Cold.P50MS != nil) ||
				tc.index > 0 && tc.err == nil && (side.Warm.N != 19 || r.Pairs != 19) ||
				tc.err != nil && (side.Warm.N != 1 || r.Pairs != 1 || len(s.starts) != 5) {
				t.Fatalf("invalid observations counted as good: %+v, %v", r, err)
			}
			for i := 1; i < len(s.starts); i++ {
				if s.starts[i].at.Sub(s.starts[i-1].at) < 251*time.Millisecond {
					t.Fatal("transparent GET retry exceeded the rate limit")
				}
			}
		})
	}
}

func TestFailureStopsTrafficAndRetainsOnlyMeasuredSamples(t *testing.T) {
	for _, tc := range []struct {
		name, side, reason string
		index, calls       int
		err                error
		fatal              bool
	}{
		{"env unreachable at start", "env", "probe_failed", 0, 1, platform.ErrTransport, true},
		{"env unavailable after warmup", "env", "probe_failed", 2, 6, platform.ErrTransport, true},
		{"direct unavailable after env validated", "direct", "probe_failed", 0, 2, platform.ErrTransport, false},
		{"env proxy refuses tunnel", "env", "auth_rejected", 0, 1, &platform.ProxyConnectError{Status: 407}, true},
		{"proxy throttles tunnel", "env", "rate_limited", 1, 3, &platform.ProxyConnectError{Status: 429, RetryAfter: 9 * time.Second}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := simulation{t: t, change: func(route string, index int, v *step) {
				if route == tc.side && index == tc.index {
					v.err = tc.err
				}
			}}
			r, err := s.run(t.Context(), false)
			if (err != nil) != tc.fatal || r.Recommended != "env" || r.Reason != tc.reason || len(s.starts) != tc.calls ||
				tc.reason == "rate_limited" && r.RetryAfterMS != 9000 {
				t.Fatalf("starts=%d result=%+v err=%v", len(s.starts), r, err)
			}
		})
	}
}

func TestAuthCancellationAndBackpressureStopWithoutLeaking(t *testing.T) {
	for _, tc := range []struct {
		name, reason string
		status       int
		delay        time.Duration
	}{
		{"invalid identity", "auth_rejected", 401, 0},
		{"forbidden", "auth_rejected", 403, 0},
		{"proxy auth", "auth_rejected", 407, 0},
		{"429 with hint", "rate_limited", 429, 3*time.Second + 1},
		{"429 without hint", "rate_limited", 429, 0},
		{"unavailable with hint", "retry_after", 503, 2 * time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := simulation{t: t, change: func(route string, index int, v *step) {
				if route == "env" && index == 0 {
					v.err = &platform.APIError{Status: tc.status, Code: "PRIVATE_ID", RetryAfter: tc.delay}
				}
			}}
			r, err := s.run(t.Context(), false)
			b, _ := json.Marshal(r)
			if err == nil || r.Recommended != "env" || r.Reason != tc.reason || len(s.starts) != 1 ||
				r.RetryAfterMS != int64((tc.delay+time.Millisecond-1)/time.Millisecond) ||
				strings.Contains(string(b)+err.Error(), "PRIVATE") {
				t.Fatalf("bad fatal result: %s (%v)", b, err)
			}
		})
	}
	t.Run("identity mismatch", func(t *testing.T) {
		s := simulation{t: t, change: func(route string, index int, v *step) {
			if route == "direct" && index == 0 {
				v.identity = "another-private-id"
			}
		}}
		r, err := s.run(t.Context(), false)
		b, _ := json.Marshal(r)
		if err == nil || r.Recommended != "env" || len(s.starts) != 2 || strings.Contains(string(b)+err.Error(), "private") {
			t.Fatalf("identity mismatch was not private and terminal: %+v, %v", r, err)
		}
	})
	t.Run("canceled before a probe", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		s := simulation{t: t}
		r, err := s.run(ctx, false)
		if !errors.Is(err, context.Canceled) || r.Recommended != "env" || len(s.starts) != 0 {
			t.Fatalf("canceled result=%+v err=%v", r, err)
		}
	})
}

func TestCompareSameRouteValidatesIdentityWithoutInventingSamples(t *testing.T) {
	for _, status := range []int{200, 401} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != http.MethodGet || r.URL.Path != "/api/me" || r.Header.Get("Authorization") != "Bearer fixture-only" {
					t.Error("unexpected identity request")
				}
				w.WriteHeader(status)
				fmt.Fprint(w, `{"user_id":"private-id","code":"PRIVATE_ID"}`)
			}))
			t.Cleanup(server.Close)
			r, err := Compare(t.Context(), server.URL, "fixture-only")
			b, _ := json.Marshal(r)
			if calls.Load() != 1 || r.Recommended != "env" || r.Direct.Cold.N != 0 || r.Direct.Cold.P50MS != nil || r.Direct.Cold.P95MS != nil ||
				r.Direct.Warm.N != 0 || r.Env.Warm.N != 0 || r.Pairs != 0 || len(r.WarmPairs) != 0 ||
				status == 200 && (err != nil || r.Reason != "same_route" || r.Env.Cold.N != 1) ||
				status == 401 && (err == nil || r.Reason != "auth_rejected") {
				t.Fatalf("same route result=%s err=%v calls=%d", b, err, calls.Load())
			}
			for _, secret := range []string{server.URL, "127.0.0.1", "private-id", "fixture-only", "PRIVATE_ID", "/api/me", "Bearer"} {
				if strings.Contains(string(b)+fmt.Sprint(err), secret) {
					t.Fatal("exposed address, identity, credential or wire body")
				}
			}
		})
	}
}

func TestLocalHTTPCampaignUsesOnlyTwoPersistentIdentityPools(t *testing.T) {
	var mu sync.Mutex
	peers := map[string]int{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		peers[r.RemoteAddr]++
		mu.Unlock()
		if r.Method != http.MethodGet || r.URL.RequestURI() != "/api/me" {
			t.Errorf("unexpected probe %s %s", r.Method, r.URL.RequestURI())
		}
		fmt.Fprint(w, `{"user_id":"fixture"}`)
	}))
	t.Cleanup(server.Close)
	env, err := platform.NewRoutedClient(server.URL, "fixture-only", "env")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(env.Close)
	direct, err := platform.NewRoutedClient(server.URL, "fixture-only", "direct")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(direct.Close)
	r, err := compare(t.Context(), env, direct, false, clock{time.Now, func(context.Context, time.Duration) error { return nil }})
	mu.Lock()
	defer mu.Unlock()
	if err != nil || len(peers) != 2 || r.Env.Cold.N != 1 || r.Direct.Cold.N != 1 || r.Pairs != 20 {
		t.Fatalf("got %d peers and result %+v err=%v", len(peers), r, err)
	}
	for _, n := range peers {
		if n != 21 {
			t.Fatalf("unexpected reuse: %d requests on one pool", n)
		}
	}
}
