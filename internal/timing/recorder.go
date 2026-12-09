// Package timing records only structured, client-observable measurements.
package timing

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// US is a map of stage name to elapsed microseconds. Missing is different from zero.
type Event struct {
	Version           int              `json:"v"`
	Run               string           `json:"run"`
	Host              string           `json:"host,omitempty"`
	At                time.Time        `json:"at"`
	MonoUS            int64            `json:"mono_us"`
	Kind              string           `json:"kind"`
	Op                string           `json:"op,omitempty"`
	Outcome           string           `json:"outcome,omitempty"`
	Game              string           `json:"game,omitempty"`
	Cycle             uint64           `json:"cycle,omitempty"`
	RootCycle         uint64           `json:"root_cycle,omitempty"`
	PreviousCycle     uint64           `json:"previous_cycle,omitempty"`
	SinceSeq          int64            `json:"since_seq,omitempty"`
	SnapshotSeq       int64            `json:"snapshot_seq,omitempty"`
	RequestID         uint64           `json:"request_id,omitempty"`
	ResponseBodyBytes *int64           `json:"response_body_bytes,omitempty"`
	Conditional       bool             `json:"conditional,omitempty"`
	Attempt           int              `json:"attempt,omitempty"`
	Method            string           `json:"method,omitempty"`
	Code              string           `json:"code,omitempty"`
	Status            int              `json:"status,omitempty"`
	Proto             string           `json:"proto,omitempty"`
	Reused            *bool            `json:"reused,omitempty"`
	Source            string           `json:"source,omitempty"`
	EffectiveSource   string           `json:"effective_source,omitempty"`
	Route             string           `json:"route,omitempty"`
	PollMode          string           `json:"poll_mode,omitempty"`
	Round             int              `json:"round,omitempty"`
	Seat              int              `json:"seat"`
	Phase             string           `json:"phase,omitempty"`
	Seq               int64            `json:"seq,omitempty"`
	Count             int              `json:"count,omitempty"`
	FirstSeq          int64            `json:"first_seq,omitempty"`
	LastSeq           int64            `json:"last_seq,omitempty"`
	FirstAt           time.Time        `json:"first_at,omitzero"`
	LastAt            time.Time        `json:"last_at,omitzero"`
	ObservedAt        time.Time        `json:"observed_at,omitzero"`
	SubmittedAt       time.Time        `json:"submitted_at,omitzero"`
	US                map[string]int64 `json:"us,omitempty"`
	Dropped           uint64           `json:"dropped,omitempty"`
}

func tag(domain, s string) string {
	if s == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(domain + "\x00" + s))
	return hex.EncodeToString(sum[:16])
}
func GameTag(id string) string { return tag("game", id) }

type scope struct {
	r           *Recorder
	game        string
	cycle       uint64
	attempt     int
	request     uint64
	route, poll string
}
type scopeKey struct{}

func get(ctx context.Context) scope { s, _ := ctx.Value(scopeKey{}).(scope); return s }
func WithRecorder(ctx context.Context, r *Recorder) context.Context {
	return context.WithValue(ctx, scopeKey{}, scope{r: r})
}
func WithGame(ctx context.Context, id string) context.Context {
	s := get(ctx)
	if s.r == nil {
		return ctx
	}
	s.game = GameTag(id)
	return context.WithValue(ctx, scopeKey{}, s)
}
func WithCycle(ctx context.Context, id uint64) context.Context {
	s := get(ctx)
	if s.r == nil {
		return ctx
	}
	s.cycle = id
	return context.WithValue(ctx, scopeKey{}, s)
}
func WithAttempt(ctx context.Context, n int) context.Context {
	s := get(ctx)
	if s.r == nil {
		return ctx
	}
	s.attempt = n
	return context.WithValue(ctx, scopeKey{}, s)
}
func Enabled(ctx context.Context) bool { return get(ctx).r != nil }
func WithRoute(ctx context.Context, route string) context.Context {
	s := get(ctx)
	if s.r == nil || s.route == route || (route != "env" && route != "direct") {
		return ctx
	}
	s.route = route
	return context.WithValue(ctx, scopeKey{}, s)
}
func WithPollMode(ctx context.Context, mode string) context.Context {
	s := get(ctx)
	if s.r == nil || s.poll == mode || (mode != "legacy" && mode != "adaptive") {
		return ctx
	}
	s.poll = mode
	return context.WithValue(ctx, scopeKey{}, s)
}
func WithRequest(ctx context.Context) context.Context {
	s := get(ctx)
	if s.r == nil {
		return ctx
	}
	s.request = NextID(ctx)
	return context.WithValue(ctx, scopeKey{}, s)
}
func RequestID(ctx context.Context) uint64 {
	if id := get(ctx).request; id != 0 {
		return id
	}
	return NextID(ctx)
}
func NextID(ctx context.Context) uint64 {
	if r := get(ctx).r; r != nil {
		return r.id.Add(1)
	}
	return 0
}

type Recorder struct {
	run, host string
	origin    time.Time
	id        atomic.Uint64
	mu        sync.Mutex
	all       Summary
	games     map[string]Summary
	closed    bool
	dropped   atomic.Uint64
	queue     chan Event
	done      chan struct{}
	err       error
	output    io.Writer
	printMu   sync.Mutex
	closeOnce sync.Once
}

func Open(dir string, summary io.Writer) (*Recorder, error) {
	var f io.WriteCloser
	run := rand.Text()
	if dir != "" {
		if err := os.MkdirAll(dir, 0700); err != nil {
			return nil, fmt.Errorf("create timing directory: %w", err)
		}
		file, err := os.OpenFile(filepath.Join(dir, "trace-"+run+".jsonl"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			return nil, fmt.Errorf("create timing file: %w", err)
		}
		f = file
	}
	return startRecorder(run, f, summary, 2048), nil
}

func newRecorder(detail io.WriteCloser, summary io.Writer, capacity int) *Recorder {
	return startRecorder(rand.Text(), detail, summary, capacity)
}
func startRecorder(run string, detail io.WriteCloser, summary io.Writer, capacity int) *Recorder {
	if summary == nil {
		summary = io.Discard
	}
	r := &Recorder{run: run, origin: time.Now(), output: summary, all: Summary{}, games: map[string]Summary{}}
	if detail != nil {
		r.host = hostTag()
		r.queue = make(chan Event, max(1, capacity))
		r.done = make(chan struct{})
		r.queue <- r.stamp(Event{Kind: "start", At: r.origin})
		go r.write(detail)
	}
	return r
}

func (r *Recorder) stamp(e Event) Event {
	if e.At.IsZero() {
		e.At = time.Now()
	}
	e.Version, e.Run, e.Host, e.MonoUS = 1, r.run, r.host, e.At.Sub(r.origin).Microseconds()
	e.At = e.At.UTC()
	e.ObservedAt, e.SubmittedAt, e.FirstAt, e.LastAt = e.ObservedAt.UTC(), e.SubmittedAt.UTC(), e.FirstAt.UTC(), e.LastAt.UTC()
	e.Code = SafeCode(e.Code)
	if e.Kind != "action" && e.Kind != "observe" {
		e.Seat = -1
	}
	return e
}

// Do not promote arbitrary upstream strings, even syntactically valid ones, into logs.
func SafeCode(code string) string {
	switch code {
	case "INVALID_ACTION", "RATE_LIMITED", "NEW_CONNECTION_LIMIT", "TOURNAMENT_STARTED", "MATCH_BUSY", "MATCH_UNAVAILABLE", "AUTH_UNAVAILABLE", "TRANSPORT_UNAVAILABLE", "INTERNAL", "ACTION_UNCONFIRMED", "GAME_UNAVAILABLE", "GAME_CRASHED", "GAME_NOT_FOUND", "UNAUTHORIZED", "FORBIDDEN", "TIMEOUT", "FEATURE_DISABLED", "BAD_REQUEST", "GZIP_REQUIRED", "TOURNAMENT_NOT_FOUND", "TOKEN_NOT_SCOPED", "GLOBAL_TOKEN_REQUIRED", "NOT_REGISTERED", "MATCH_CONFIG_UNSUPPORTED", "MATCH_LIMIT_REACHED", "PROTOCOL_ERROR", "TOURNAMENT_UNAVAILABLE":
		return code
	case "GAME_NOT_FINISHED", "METHOD_NOT_ALLOWED", "OPERATION_UNCONFIRMED", "TOURNAMENT_CLOSED", "TOURNAMENT_REGISTRATION_CLOSED", "NOT_QUALIFIED", "PORTAL_BINDING_REQUIRED", "AUTO_MATCH_ONLY":
		return code
	}
	return ""
}

func (r *Recorder) write(dst io.WriteCloser) {
	defer close(r.done)
	enc := json.NewEncoder(dst)
	for e := range r.queue {
		if r.err != nil || enc.Encode(e) != nil {
			r.err = errors.New("timing detail write failed")
			r.dropped.Add(1)
		}
	}
	if r.err == nil {
		if err := enc.Encode(r.stamp(Event{Kind: "end", Dropped: r.Dropped()})); err != nil {
			r.err = errors.New("timing footer write failed")
		}
	}
	if err := dst.Close(); err != nil && r.err == nil {
		r.err = errors.New("timing file close failed")
	}
}

// Emit takes ownership of US; the caller must not modify it after publication.
func Emit(ctx context.Context, e Event) {
	s := get(ctx)
	r := s.r
	if r == nil {
		return
	}
	e.Game, e.Cycle, e.Attempt = s.game, s.cycle, s.attempt
	e.Route, e.PollMode = s.route, s.poll
	if e.RequestID == 0 {
		e.RequestID = s.request
	}
	e = r.stamp(e)
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	r.all.Add(e)
	if e.Kind == "action" && e.Game != "" {
		g := r.games[e.Game]
		if g == nil {
			g = Summary{}
			r.games[e.Game] = g
		}
		g.Add(e)
	}
	if r.queue != nil {
		select {
		case r.queue <- e:
		default:
			r.dropped.Add(1)
		}
	}
}

func GameDone(ctx context.Context) {
	s := get(ctx)
	r := s.r
	if r == nil {
		return
	}
	r.mu.Lock()
	g := r.games[s.game]
	delete(r.games, s.game)
	r.mu.Unlock()
	if len(g) > 0 {
		r.printTable(g, fmt.Sprintf("Timing for table %s (actions only)", s.game))
	}
}

func (r *Recorder) printTable(s Summary, heading string) {
	var table bytes.Buffer
	fmt.Fprintln(&table, heading)
	s.Write(&table)
	r.printMu.Lock()
	defer r.printMu.Unlock()
	_, _ = r.output.Write(table.Bytes())
}

func (r *Recorder) Dropped() uint64 { return r.dropped.Load() }
func (r *Recorder) Close() error {
	r.closeOnce.Do(func() {
		r.mu.Lock()
		r.closed = true
		if r.queue != nil {
			close(r.queue)
		}
		r.mu.Unlock()
		if r.done != nil {
			<-r.done
		}
		r.printTable(r.all, fmt.Sprintf("Process timing (ms); detail_dropped=%d", r.Dropped()))
	})
	return r.err
}
