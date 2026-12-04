package platform

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

type observation struct {
	Kind              string
	Op                string
	Route             string
	Outcome           string
	Code              string
	RequestID         uint64 `json:"request_id"`
	Status            int
	Method            string
	Proto             string
	Reused            *bool
	US                map[string]int64
	Count             int
	ResponseBodyBytes *int64 `json:"response_body_bytes"`
	Conditional       bool
}

func recordCalls(t *testing.T, run func(context.Context)) ([]observation, string) {
	t.Helper()
	dir := t.TempDir()
	rec, err := timing.Open(dir, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = rec.Close() })
	run(timing.WithRecorder(t.Context(), rec))
	if err := rec.Close(); err != nil {
		t.Fatal(err)
	}
	paths, err := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("timing files: %v (%v)", paths, err)
	}
	b, err := os.ReadFile(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	var got []observation
	lines := bufio.NewScanner(bytes.NewReader(b))
	for lines.Scan() {
		var event observation
		if err := json.Unmarshal(lines.Bytes(), &event); err != nil {
			t.Fatal(err)
		}
		if event.Kind == "http" || event.Kind == "stream" {
			got = append(got, event)
		}
	}
	if err := lines.Err(); err != nil {
		t.Fatal(err)
	}
	return got, string(b)
}

func TestHTTPDurationsSeparateHeadersGzipReadAndJSON(t *testing.T) {
	const delay = 35 * time.Millisecond
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(delay)
		w.Header().Set("Content-Encoding", "gzip")
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
		time.Sleep(delay)
		z := gzip.NewWriter(w)
		fmt.Fprint(z, `{"seq":1,"snapshot":{"drawn_tile":"sensitive-tile"}}`)
		_ = z.Close()
	})
	events, text := recordCalls(t, func(ctx context.Context) {
		if _, err := c.State(ctx, "sensitive/game", 0); err != nil {
			t.Fatal(err)
		}
	})
	if len(events) != 1 {
		t.Fatalf("want one HTTP event, got %v", events)
	}
	e := events[0]
	if e.Kind != "http" || e.Op != "state.full" || e.Method != "GET" || e.RequestID == 0 ||
		e.Status != 200 || e.Proto != "HTTP/1.1" || e.Outcome != "ok" || e.Reused == nil || *e.Reused {
		t.Fatalf("wrong request metadata: %+v", e)
	}
	for _, phase := range []string{"total", "acquire", "tcp", "write", "ttfb", "body", "json"} {
		if n, ok := e.US[phase]; !ok || n < 0 {
			t.Errorf("missing/negative %s: %v", phase, e.US)
		}
	}
	for _, phase := range []string{"ttfb", "body"} {
		if time.Duration(e.US[phase])*time.Microsecond < delay*3/4 {
			t.Errorf("%s missed its injected delay: %v", phase, e.US)
		}
	}
	if e.US["total"] < e.US["body"]+e.US["ttfb"] {
		t.Errorf("total too small: %v", e.US)
	}
	for _, forbidden := range []string{testToken, "sensitive", "/api/", c.baseURL, "drawn_tile", "Authorization"} {
		if strings.Contains(text, forbidden) {
			t.Errorf("timing leaked %q", forbidden)
		}
	}
}

func TestWarmupAndMeRecordRealReuseAcrossProtocols(t *testing.T) {
	for _, h2 := range []bool{false, true} {
		t.Run(fmt.Sprint("h2=", h2), func(t *testing.T) {
			server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				time.Sleep(8 * time.Millisecond) // WroteRequest and first byte are distinct boundaries.
				fmt.Fprint(w, `{"user_id":"local"}`)
			}))
			server.EnableHTTP2 = h2
			server.StartTLS()
			t.Cleanup(server.Close)
			c := NewClient(server.URL, testToken)
			t.Cleanup(c.Close)
			roots := x509.NewCertPool()
			roots.AddCert(server.Certificate())
			c.http.Transport.(*http.Transport).TLSClientConfig = &tls.Config{RootCAs: roots}
			events, _ := recordCalls(t, func(ctx context.Context) {
				if err := c.Warmup(ctx, 1); err != nil {
					t.Fatal(err)
				}
				if _, err := c.Me(ctx); err != nil {
					t.Fatal(err)
				}
			})
			proto := "HTTP/1.1"
			if h2 {
				proto = "HTTP/2.0"
			}
			if len(events) != 2 {
				t.Fatalf("want a cold and warm request: %+v", events)
			}
			cold, warm := events[0], events[1]
			if cold.Op != "warmup.me" || warm.Op != "me" || cold.Proto != proto || warm.Proto != proto ||
				cold.Reused == nil || *cold.Reused || warm.Reused == nil || !*warm.Reused || cold.RequestID == warm.RequestID {
				t.Fatalf("wrong reuse metadata: %+v", events)
			}
			if _, ok := cold.US["tls"]; !ok {
				t.Errorf("missing cold TLS handshake: %+v", cold)
			}
			for _, e := range []observation{cold, warm} {
				for _, k := range []string{"acquire", "write", "ttfb"} {
					if _, ok := e.US[k]; !ok {
						t.Errorf("missing %s %s phase: %+v", e.Proto, k, e)
					}
				}
			}
			for _, k := range []string{"dns", "tcp", "tls"} {
				if _, ok := warm.US[k]; ok {
					t.Errorf("reused connection invented %s timing: %+v", k, warm)
				}
			}
		})
	}
}

func TestHTTPFailuresAreTimedWithoutExposingErrorText(t *testing.T) {
	var actions atomic.Int32
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/action"):
			actions.Add(1)
			conn, _, err := w.(http.Hijacker).Hijack()
			if err != nil {
				t.Error(err)
				return
			}
			_ = conn.Close()
		case strings.HasSuffix(r.URL.Path, "/state"):
			gzipBody(w, 429, `{"code":"RATE_LIMITED","message":"SECRET_BODY"}`)
		case strings.HasSuffix(r.URL.Path, "/match"):
			gzipBody(w, 409, `{"code":"SECRET_IDENTIFIER","message":"SECRET_BODY"}`)
		default:
			gzipBody(w, 200, `{"unexpected":"SECRET_BODY"}`)
		}
	})
	events, text := recordCalls(t, func(ctx context.Context) {
		if _, err := c.State(ctx, "raw-game", 31); err == nil {
			t.Fatal("wanted api error")
		}
		if _, err := c.Match(ctx); err == nil {
			t.Fatal("wanted rejection")
		}
		if _, err := c.Me(ctx); !errors.Is(err, ErrProtocol) {
			t.Fatalf("wanted identity validation error: %v", err)
		}
		if err := c.Act(ctx, "raw-game", Action{Action: "discard", Tile: "SECRET_TILE"}); !errors.Is(err, ErrTransport) {
			t.Fatalf("wanted lost reply: %v", err)
		}
		ended, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := c.Me(ended); !errors.Is(err, context.Canceled) {
			t.Fatalf("wanted canceled request: %v", err)
		}
	})
	if actions.Load() != 1 || len(events) != 5 {
		t.Fatalf("action calls=%d, timing events=%+v", actions.Load(), events)
	}
	want := []struct {
		op, outcome string
		status      int
	}{
		{"state.delta", "limited", 429}, {"match", "api", 409}, {"me", "protocol", 200},
		{"action.discard", "uncertain", 0}, {"me", "canceled", 0},
	}
	for i, w := range want {
		e := events[i]
		if _, ok := e.US["total"]; !ok || e.Op != w.op || e.Outcome != w.outcome || e.Status != w.status || e.RequestID == 0 {
			t.Errorf("event %d: %+v", i, e)
		}
	}
	if e := events[0]; e.Code != "RATE_LIMITED" {
		t.Errorf("lost known safe code: %+v", e)
	}
	for _, key := range []string{"body", "json"} {
		if _, ok := events[0].US[key]; !ok {
			t.Errorf("missing error %s: %+v", key, events[0])
		}
	}
	for _, forbidden := range []string{"SECRET", testToken, c.baseURL, "raw-game"} {
		if strings.Contains(text, forbidden) {
			t.Errorf("timing leaked %q", forbidden)
		}
	}
}

func TestNotifySeparatesOpenFirstDataAndHeartbeatLifetime(t *testing.T) {
	const delay = 45 * time.Millisecond
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Encoding", "gzip")
		w.WriteHeader(200)
		w.(http.Flusher).Flush()
		time.Sleep(delay)
		z := gzip.NewWriter(w)
		fmt.Fprint(z, ": secret-heartbeat\n\n: secret-heartbeat\n\ndata: {\"seq\":4}\n")
		_ = z.Flush()
		w.(http.Flusher).Flush()
		time.Sleep(delay)
		fmt.Fprint(z, "\n")
		_ = z.Flush()
		w.(http.Flusher).Flush()
		time.Sleep(delay)
		fmt.Fprint(z, "data: {\"seq\":5,\"closed\":true}\n\n")
		_ = z.Close()
	})
	var notices []Notice
	events, text := recordCalls(t, func(ctx context.Context) {
		if err := c.Notify(ctx, "raw-game", func(n Notice) { notices = append(notices, n) }); err != nil {
			t.Fatal(err)
		}
	})
	if len(notices) != 2 || notices[0].Seq != 4 || !notices[1].Closed {
		t.Fatalf("comments or split frame changed delivery: %+v", notices)
	}
	if notices[0].ReceivedAt.IsZero() || !notices[1].ReceivedAt.After(notices[0].ReceivedAt) {
		t.Fatalf("missing local frame timestamps: %+v", notices)
	}
	if len(events) != 3 {
		t.Fatalf("want open, first frame and lifecycle: %+v", events)
	}
	open, first, life := events[0], events[1], events[2]
	if open.Kind != "http" || open.Op != "notify.open" || open.Outcome != "ok" || open.RequestID == 0 ||
		first.Kind != "stream" || first.Op != "notify.first_frame" || first.RequestID != open.RequestID ||
		life.Kind != "stream" || life.Op != "notify.lifetime" || life.RequestID != open.RequestID || life.Outcome != "closed" || life.Count != 2 {
		t.Fatalf("wrong stream metadata: %+v", events)
	}
	if first.US["first_frame"] < (delay*3/2).Microseconds() || life.US["lifetime"] < first.US["first_frame"]+(delay/2).Microseconds() {
		t.Fatalf("first frame must wait for the delimiter, lifetime for terminal: %+v", events)
	}
	if _, ok := open.US["lifetime"]; ok {
		t.Errorf("stream lifetime in open request: %+v", open)
	}
	if strings.Contains(text, "secret-heartbeat") || strings.Contains(text, "raw-game") {
		t.Error("leaked stream comments or identifier")
	}
}

type fixtureTimeout struct{}

func (fixtureTimeout) Error() string   { return "SECRET_SOCKET_TIMEOUT" }
func (fixtureTimeout) Timeout() bool   { return true }
func (fixtureTimeout) Temporary() bool { return true }

func TestWireDistinguishesTransportTimeoutBeforeContextDeadline(t *testing.T) {
	c := NewClient("http://fixture.invalid", testToken)
	t.Cleanup(c.Close)
	c.http.Transport = inspectRequest(func(*http.Request) (*http.Response, error) { return nil, fixtureTimeout{} })
	events, text := recordCalls(t, func(ctx context.Context) {
		if _, err := c.Me(ctx); !errors.Is(err, ErrTransport) || ctx.Err() != nil {
			t.Fatalf("changed error behavior: %v (ctx: %v)", err, ctx.Err())
		}
	})
	if len(events) != 1 || events[0].Outcome != "deadline" || strings.Contains(text, "SECRET_SOCKET_TIMEOUT") {
		t.Fatalf("missing safe timeout classification: %+v", events)
	}
}

func TestWireDoesNotPairOverlappingDialHooksOrTransparentGETRetries(t *testing.T) {
	for _, repeatedGet := range []bool{false, true} {
		t.Run(fmt.Sprint("retry=", repeatedGet), func(t *testing.T) {
			c := NewClient("http://fixture.invalid", testToken)
			t.Cleanup(c.Close)
			c.http.Transport = inspectRequest(func(req *http.Request) (*http.Response, error) {
				tr := httptrace.ContextClientTrace(req.Context())
				if tr == nil {
					t.Fatal("no trace installed for measured request")
				}
				tr.GetConn("ignored")
				if repeatedGet {
					tr.GetConn("ignored")
				}
				tr.DNSStart(httptrace.DNSStartInfo{})
				tr.DNSDone(httptrace.DNSDoneInfo{})
				tr.ConnectStart("tcp", "ignored1")
				tr.ConnectStart("tcp", "ignored2")
				tr.ConnectDone("tcp", "ignored1", nil)
				tr.ConnectDone("tcp", "ignored2", nil)
				tr.GotConn(httptrace.GotConnInfo{})
				tr.WroteRequest(httptrace.WroteRequestInfo{})
				tr.GotFirstResponseByte()
				return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"user_id":"local"}`))}, nil
			})
			events, _ := recordCalls(t, func(ctx context.Context) {
				if _, err := c.Me(ctx); err != nil {
					t.Fatal(err)
				}
			})
			if len(events) != 1 {
				t.Fatalf("want one logical request: %+v", events)
			}
			e := events[0]
			if _, ok := e.US["tcp"]; ok {
				t.Errorf("paired ambiguous Happy Eyeballs attempts: %+v", e)
			}
			for _, k := range []string{"acquire", "write", "ttfb", "dns"} {
				if _, ok := e.US[k]; ok == repeatedGet {
					t.Errorf("wrong %s handling (retry=%t): %+v", k, repeatedGet, e)
				}
			}
		})
	}
}

func TestWireOmitsHookFinishingAfterTheMeasuredBoundary(t *testing.T) {
	end := time.Now()
	r := readings{
		get:   hit{at: end.Add(-5 * time.Millisecond), count: 1},
		got:   hit{at: end.Add(-4 * time.Millisecond), count: 1},
		wrote: hit{at: end.Add(2 * time.Millisecond), count: 1},
		first: hit{at: end.Add(-1 * time.Millisecond), count: 1},
	}
	e := timing.Event{At: end, US: map[string]int64{}}
	r.add(&e)
	if _, ok := e.US["write"]; ok {
		t.Fatalf("late asynchronous WroteRequest was outside the sample: %+v", e.US)
	}
	if _, ok := e.US["ttfb"]; ok {
		t.Fatalf("first byte preceded WroteRequest: %+v", e.US)
	}
	if _, ok := e.US["acquire"]; !ok {
		t.Fatal("lost independently observed acquisition")
	}
}

func TestNotifyIdleHasNoFirstFrameAndIsNotASlowRequest(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, ": heartbeat\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	})
	c.streamIdle = 100 * time.Millisecond
	events, _ := recordCalls(t, func(ctx context.Context) {
		if err := c.Notify(ctx, "g", func(Notice) { t.Error("heartbeat woke game") }); !errors.Is(err, errNotifyIdle) {
			t.Fatalf("expected idle close, got %v", err)
		}
	})
	if len(events) != 2 || events[0].Op != "notify.open" || events[1].Op != "notify.lifetime" ||
		events[0].Outcome != "ok" || events[1].Outcome != "idle" || events[1].Count != 1 {
		t.Fatalf("want successful open, idle close and no data: %+v", events)
	}
	if events[0].US["total"] >= events[1].US["lifetime"] || events[1].US["lifetime"] < (c.streamIdle/2).Microseconds() {
		t.Fatalf("idle time leaked into HTTP duration: %+v", events)
	}
}
