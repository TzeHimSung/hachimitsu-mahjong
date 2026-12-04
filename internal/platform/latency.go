package platform

import (
	"context"
	"crypto/tls"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptrace"
	"sync"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

// One span belongs to one API call, not to its pooled connection. Only the
// httptrace readings are shared with transport goroutines.
type wireTiming struct {
	ctx       context.Context
	started   time.Time
	headersAt time.Time
	event     timing.Event
	hooks     wireHooks
	timedOut  bool
}

func (c *Client) beginWire(ctx context.Context, method, op string) (context.Context, *wireTiming) {
	if !timing.Enabled(ctx) {
		return ctx, nil
	}
	ctx = timing.WithRoute(ctx, c.route)
	s := &wireTiming{
		ctx:     ctx,
		started: time.Now(),
		event:   timing.Event{Kind: "http", Op: op, Method: method, RequestID: timing.RequestID(ctx), US: make(map[string]int64)},
	}
	return httptrace.WithClientTrace(ctx, s.hooks.trace()), s
}

func (s *wireTiming) now() time.Time {
	if s == nil {
		return time.Time{}
	}
	return time.Now()
}

func (s *wireTiming) endStep(key string, start time.Time) {
	if s != nil {
		s.event.US[key] = time.Since(start).Microseconds()
	}
}

func (s *wireTiming) headers(res *http.Response) {
	if s == nil {
		return
	}
	s.headersAt = time.Now()
	s.event.Status = res.StatusCode
	if s.event.Op == "state.full" {
		counter := &countedBody{ReadCloser: res.Body}
		res.Body = counter
		s.event.ResponseBodyBytes = &counter.n
	}
	// Derive the label from parsed numbers rather than copying a wire string.
	switch {
	case res.ProtoMajor == 2 && res.ProtoMinor == 0:
		s.event.Proto = "HTTP/2.0"
	case res.ProtoMajor == 1 && res.ProtoMinor == 1:
		s.event.Proto = "HTTP/1.1"
	case res.ProtoMajor == 1 && res.ProtoMinor == 0:
		s.event.Proto = "HTTP/1.0"
	}
}

// Count the actual HTTP entity before gzip decoding, not Content-Length (which
// may be absent or describe a 304's corresponding 200 response).
type countedBody struct {
	io.ReadCloser
	n int64
}

func (b *countedBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.n += int64(n)
	return n, err
}

func (s *wireTiming) finish(err error) {
	if s == nil {
		return
	}
	end := time.Now()
	if s.event.Op == "notify.open" && !s.headersAt.IsZero() {
		// Opening stops at headers. Reading a gzip member can wait indefinitely
		// for the first stream bytes. Error bodies aren't part of opening either.
		end = s.headersAt
		delete(s.event.US, "body")
		delete(s.event.US, "json")
	}
	s.event.At = end
	s.event.US["total"] = end.Sub(s.started).Microseconds()
	s.event.Outcome, s.event.Code = s.outcome(err)
	s.hooks.snapshot().add(&s.event)
	timing.Emit(s.ctx, s.event)
}

func (s *wireTiming) stream(op, outcome, phase string, end time.Time, seq int64, heartbeats int) {
	if s == nil {
		return
	}
	timing.Emit(s.ctx, timing.Event{
		Kind: "stream", Op: op, Outcome: outcome, At: end, RequestID: s.event.RequestID,
		Status: s.event.Status, Proto: s.event.Proto, Seq: seq, Count: heartbeats,
		US: map[string]int64{phase: end.Sub(s.headersAt).Microseconds()},
	})
}

// The public transport error deliberately discards the raw socket error. Retain
// only the timeout bit for display when a dial/TLS/header limit fires first.
func (s *wireTiming) noteIO(err error) {
	var n net.Error
	if s != nil && errors.As(err, &n) && n.Timeout() {
		s.timedOut = true
	}
}

func (s *wireTiming) outcome(err error) (string, string) {
	var api *APIError
	code := ""
	if errors.As(err, &api) {
		// safeCode protects normal API errors; a syntactically safe but unknown
		// string could still be an identifier. Keep wire labels finite here.
		code = timing.SafeCode(api.Code)
	}
	switch {
	case err == nil:
		return "ok", code
	case errors.Is(err, errNotifyIdle):
		return "idle", code
	case errors.Is(err, errNotifyEOF):
		return "eof", code
	case errors.Is(err, context.Canceled):
		return "canceled", code
	case errors.Is(err, context.DeadlineExceeded) || s.timedOut:
		return "deadline", code
	case s.event.Method == http.MethodPost && (api != nil && api.Status >= 500 ||
		api == nil && (errors.Is(err, ErrTransport) || errors.Is(err, ErrProtocol))):
		return "uncertain", code
	case api != nil && api.Status == http.StatusTooManyRequests:
		return "limited", code
	case api != nil:
		return "api", code
	case errors.Is(err, ErrTransport):
		return "transport", code
	case errors.Is(err, ErrProtocol):
		return "protocol", code
	default:
		return "invalid", code
	}
}

// A repeated hook can mean a transparent GET retry or a speculative parallel
// dial. Don't manufacture a phase from timestamps that might be different tries.
type hit struct {
	at    time.Time
	count int
}

func (h *hit) record() { h.at = time.Now(); h.count++ }

type readings struct {
	get, got, wrote, first               hit
	dnsStart, dnsDone, tcpStart, tcpDone hit
	tlsStart, tlsDone                    hit
	reused, writeFailed                  bool
}

type wireHooks struct {
	mu sync.Mutex
	readings
}

func (h *wireHooks) record(point *hit) {
	h.mu.Lock()
	point.record()
	h.mu.Unlock()
}

func (h *wireHooks) trace() *httptrace.ClientTrace {
	return &httptrace.ClientTrace{
		GetConn: func(string) { h.record(&h.get) },
		GotConn: func(info httptrace.GotConnInfo) {
			h.mu.Lock()
			h.got.record()
			h.reused = info.Reused
			h.mu.Unlock()
		},
		DNSStart:          func(httptrace.DNSStartInfo) { h.record(&h.dnsStart) },
		DNSDone:           func(httptrace.DNSDoneInfo) { h.record(&h.dnsDone) },
		ConnectStart:      func(string, string) { h.record(&h.tcpStart) },
		ConnectDone:       func(string, string, error) { h.record(&h.tcpDone) },
		TLSHandshakeStart: func() { h.record(&h.tlsStart) },
		TLSHandshakeDone:  func(tls.ConnectionState, error) { h.record(&h.tlsDone) },
		WroteRequest: func(info httptrace.WroteRequestInfo) {
			h.mu.Lock()
			h.wrote.record()
			h.writeFailed = info.Err != nil
			h.mu.Unlock()
		},
		GotFirstResponseByte: func() { h.record(&h.first) },
	}
}

func (h *wireHooks) snapshot() readings {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.readings
}

func (h readings) add(e *timing.Event) {
	if h.get.count > 1 || h.got.count > 1 || h.wrote.count > 1 || h.first.count > 1 {
		return
	}
	between := func(key string, a, b hit) {
		if a.count == 1 && b.count == 1 && !b.at.Before(a.at) && !b.at.After(e.At) {
			e.US[key] = b.at.Sub(a.at).Microseconds()
		}
	}
	if h.got.count == 1 && !h.got.at.After(e.At) {
		reused := h.reused
		e.Reused = &reused
	}
	between("acquire", h.get, h.got)
	between("write", h.got, h.wrote)
	if !h.writeFailed {
		between("ttfb", h.wrote, h.first)
	}
	if h.reused {
		return
	}
	// A dial which completes after GotConn did not supply that connection.
	dialPhase := func(key string, a, b hit) {
		if !a.at.Before(h.get.at) && (h.got.count == 0 || !b.at.After(h.got.at)) {
			between(key, a, b)
		}
	}
	dialPhase("dns", h.dnsStart, h.dnsDone)
	dialPhase("tcp", h.tcpStart, h.tcpDone)
	dialPhase("tls", h.tlsStart, h.tlsDone)
}
