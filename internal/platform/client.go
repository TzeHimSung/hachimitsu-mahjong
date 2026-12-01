package platform

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

const (
	poolSize     = 64
	readTimeout  = 45 * time.Second
	maxResponse  = 8 << 20
	maxErrorBody = 64 << 10
	clientName   = "hachimitsu-go/1"
)

var (
	ErrTransport = errors.New("player API transport failure")
	errProtocol  = errors.New("invalid player API response")
	errConfig    = errors.New("invalid player API endpoint or missing token")
)

// APIError exposes only machine-readable error data, never a response body or URL.
type APIError struct {
	Status     int
	Code       string
	RetryAfter time.Duration
}

func (e *APIError) Error() string {
	return strings.TrimSpace(fmt.Sprintf("player API: HTTP %d %s", e.Status, e.Code))
}

// ProxyConnectError is a transport failure, not a response from the player
// API. Route probes can honor tunnel backpressure without changing API retries.
type ProxyConnectError struct {
	Status     int
	RetryAfter time.Duration
}

func (*ProxyConnectError) Error() string { return ErrTransport.Error() }
func (*ProxyConnectError) Unwrap() error { return ErrTransport }

// Client binds one player's token to a pool shared by all of that player's games.
type Client struct {
	baseURL    string
	token      string
	route      string
	http       *http.Client
	streamIdle time.Duration
	lifetime   context.Context
	shutdown   context.CancelFunc
}

func NewClient(baseURL, token string) *Client {
	return newClient(baseURL, token, "env")
}

// NewRoutedClient pins a single proxy policy to all requests on a new pool.
func NewRoutedClient(baseURL, token, route string) (*Client, error) {
	if route != "env" && route != "direct" {
		return nil, errors.New("player API route must be env or direct")
	}
	c := newClient(baseURL, token, route)
	if c.baseURL == "" || strings.TrimSpace(token) == "" {
		c.Close()
		return nil, errConfig
	}
	if route == "env" {
		c.http.Transport.(*http.Transport).OnProxyConnectResponse = func(_ context.Context, _ *url.URL, _ *http.Request, res *http.Response) error {
			if res.StatusCode == http.StatusOK {
				return nil
			}
			return &ProxyConnectError{Status: res.StatusCode, RetryAfter: parseDelay(res.Header.Get("Retry-After"))}
		}
	}
	return c, nil
}

func newClient(baseURL, token, route string) *Client {
	u, err := url.Parse(baseURL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		baseURL = ""
	}
	tr := &http.Transport{
		DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          poolSize,
		MaxIdleConnsPerHost:   poolSize,
		MaxConnsPerHost:       poolSize,
		IdleConnTimeout:       time.Minute,
		TLSHandshakeTimeout:   5 * time.Second,
		ResponseHeaderTimeout: readTimeout,
		DisableCompression:    true, // Explicit gzip handles error bodies and SSE too.
	}
	if route == "env" {
		tr.Proxy = http.ProxyFromEnvironment
	}
	lifetime, shutdown := context.WithCancel(context.Background())
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		token:   token, route: route, streamIdle: readTimeout,
		lifetime: lifetime, shutdown: shutdown,
		http: &http.Client{
			Transport:     tr,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}
}

func (c *Client) Close() {
	c.shutdown()
	c.http.CloseIdleConnections()
}

// A closed client also interrupts outstanding reads, including indefinite SSE.
func (c *Client) cancelWhenClosed(cancel func()) func() {
	stop := context.AfterFunc(c.lifetime, cancel)
	if c.lifetime.Err() != nil {
		cancel()
	}
	return func() { stop(); cancel() }
}

func (c *Client) Me(ctx context.Context) (Me, error) {
	return c.me(ctx, "me")
}

func (c *Client) me(ctx context.Context, op string) (Me, error) {
	var me Me
	err := c.json(ctx, op, http.MethodGet, "/api/me", nil, &me, func() bool {
		if strings.TrimSpace(me.UserID) != "" {
			return true
		}
		me = Me{}
		return false
	})
	return me, err
}

// Warmup primes the existing pool with concurrent read-only identity requests.
func (c *Client) Warmup(ctx context.Context, connections int) error {
	if connections < 1 || connections > poolSize {
		return fmt.Errorf("warmup connections must be between 1 and %d", poolSize)
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	start := make(chan struct{})
	done := make(chan error, connections)
	for range connections {
		go func() {
			<-start
			_, err := c.me(ctx, "warmup.me")
			done <- err
		}()
	}
	close(start)
	var first error
	for range connections {
		if err := <-done; first == nil && err != nil {
			first = err
			cancel()
		}
	}
	return first
}

func (c *Client) Rules(ctx context.Context) (Config, error) {
	var result struct{ Config *Config }
	if err := c.json(ctx, "rules", http.MethodGet, "/api/tournaments/me/rules", nil, &result, func() bool { return result.Config != nil }); err != nil {
		return Config{}, err
	}
	return *result.Config, nil
}

func (c *Client) Ready(ctx context.Context) error {
	return c.json(ctx, "ready", http.MethodPost, "/api/tournaments/me/ready", nil, nil, nil)
}

func (c *Client) Match(ctx context.Context) (string, error) {
	var result struct {
		RoomID string `json:"room_id"`
	}
	err := c.json(ctx, "match", http.MethodPost, "/api/match", nil, &result, func() bool {
		if strings.TrimSpace(result.RoomID) != "" {
			return true
		}
		result.RoomID = ""
		return false
	})
	return result.RoomID, err
}

func (c *Client) Tournament(ctx context.Context, id string) (Tournament, error) {
	var result Tournament
	err := c.json(ctx, "tournament", http.MethodGet, "/api/tournaments/"+url.PathEscape(id), nil, &result, nil)
	if result.Kind == "" {
		result.Kind = result.Config.Kind
	}
	return result, err
}

// CheckTestRoom verifies that the room exposes a test/auto-room game listing.
// The caller separately establishes scoped identity to exclude public auto rooms.
func (c *Client) CheckTestRoom(ctx context.Context, id string) error {
	var raw json.RawMessage
	return c.json(ctx, "test.games", http.MethodGet, "/api/test-rooms/"+url.PathEscape(id)+"/games", nil, &raw, func() bool {
		return validGameList(raw)
	})
}

func validGameList(raw json.RawMessage) bool {
	if len(raw) > 0 && raw[0] == '{' {
		var obj struct{ Games json.RawMessage }
		if err := json.Unmarshal(raw, &obj); err != nil {
			return false
		}
		raw = obj.Games
	}
	var games []Game
	if len(raw) == 0 || raw[0] != '[' || json.Unmarshal(raw, &games) != nil {
		return false
	}
	for _, g := range games {
		if g.Status == "" {
			return false
		}
	}
	return true
}

func (c *Client) State(ctx context.Context, id string, seq int64) (State, error) {
	var result State
	path := "/api/games/" + url.PathEscape(id) + "/state?seq=" + strconv.FormatInt(seq, 10)
	op := "state.full"
	if seq != 0 {
		op = "state.delta"
	}
	err := c.json(timing.WithGame(ctx, id), op, http.MethodGet, path, nil, &result, nil)
	return result, err
}

func (c *Client) Act(ctx context.Context, id string, a Action) error {
	op := "action.other"
	switch a.Action {
	case "pass", "discard":
		op = "action." + a.Action
	}
	return c.json(timing.WithGame(ctx, id), op, http.MethodPost, "/api/games/"+url.PathEscape(id)+"/action", &a, nil, nil)
}

func (c *Client) json(ctx context.Context, op, method, path string, action *Action, out any, valid func() bool) (err error) {
	ctx, cancel := context.WithTimeout(ctx, readTimeout)
	release := c.cancelWhenClosed(cancel)
	defer release()
	ctx, span := c.beginWire(ctx, method, op)
	defer func() { span.finish(err) }()
	var payload []byte
	if action != nil {
		payload, err = json.Marshal(action)
		if err != nil {
			return errProtocol
		}
	}
	res, err := c.request(ctx, method, path, payload, "application/json", span)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	b, err := readBody(ctx, res, maxResponse, span)
	if err != nil {
		return err
	}
	start := span.now()
	defer span.endStep("json", start)
	if out == nil {
		if len(bytes.TrimSpace(b)) == 0 || json.Valid(b) {
			return nil
		}
	} else if len(b) > 0 && !bytes.Equal(bytes.TrimSpace(b), []byte("null")) && json.Unmarshal(b, out) == nil && (valid == nil || valid()) {
		return nil
	}
	return errProtocol
}

func (c *Client) request(ctx context.Context, method, path string, payload []byte, accept string, span *wireTiming) (*http.Response, error) {
	if c.baseURL == "" || strings.TrimSpace(c.token) == "" {
		return nil, errConfig
	}
	var body io.Reader
	if payload != nil {
		body = bytes.NewReader(payload)
	} else if method == http.MethodPost {
		// A nil/http.NoBody POST is replayable by net/http's HTTP/2 transport.
		// Keep the wire payload empty, but require our caller to decide on retries.
		body = io.NopCloser(strings.NewReader(""))
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, body)
	if err != nil {
		return nil, errors.New("invalid player API request")
	}
	req.GetBody = nil // In particular, never give the transport a replayable action body.
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Accept", accept)
	req.Header.Set("Accept-Encoding", "gzip")
	req.Header.Set("User-Agent", clientName)
	req.Header.Set("X-Majiang-Client", clientName)
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	res, err := c.http.Do(req)
	if err != nil {
		span.noteIO(err)
		var tunnel *ProxyConnectError
		if ctx.Err() == nil && errors.As(err, &tunnel) {
			return nil, tunnel
		}
		return nil, ioFailure(ctx)
	}
	span.headers(res)
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		defer res.Body.Close()
		return nil, c.apiError(ctx, res, span)
	}
	return res, nil
}

func ioFailure(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("%w: %w", ErrTransport, err)
	}
	return ErrTransport
}

func readError(ctx context.Context, err error, span *wireTiming) error {
	span.noteIO(err)
	if errors.Is(err, gzip.ErrHeader) || errors.Is(err, gzip.ErrChecksum) {
		return errProtocol
	}
	return ioFailure(ctx)
}

func decodedBody(ctx context.Context, res *http.Response, span *wireTiming) (io.ReadCloser, error) {
	switch strings.ToLower(strings.TrimSpace(res.Header.Get("Content-Encoding"))) {
	case "", "identity":
		return io.NopCloser(res.Body), nil
	case "gzip":
		r, err := gzip.NewReader(res.Body)
		if err != nil {
			return nil, readError(ctx, err, span)
		}
		return r, nil
	default:
		return nil, errProtocol
	}
}

func readBody(ctx context.Context, res *http.Response, limit int64, span *wireTiming) ([]byte, error) {
	defer span.endStep("body", span.now())
	r, err := decodedBody(ctx, res, span)
	if err != nil {
		return nil, err
	}
	defer r.Close()
	b, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, readError(ctx, err, span)
	}
	if int64(len(b)) > limit {
		return nil, errProtocol
	}
	return b, nil
}

func (c *Client) apiError(ctx context.Context, res *http.Response, span *wireTiming) error {
	var wire struct {
		Code       string          `json:"code"`
		RetryAfter json.RawMessage `json:"retry_after"`
	}
	b, err := readBody(ctx, res, maxErrorBody, span)
	if err == nil {
		start := span.now()
		defer span.endStep("json", start)
		_ = json.Unmarshal(b, &wire)
	}
	delay := res.Header.Get("Retry-After")
	if delay == "" && len(wire.RetryAfter) > 0 {
		if wire.RetryAfter[0] == '"' {
			_ = json.Unmarshal(wire.RetryAfter, &delay)
		} else {
			delay = string(wire.RetryAfter)
		}
	}
	api := &APIError{Status: res.StatusCode, Code: safeCode(wire.Code, c.token), RetryAfter: parseDelay(delay)}
	if errors.Is(err, ErrTransport) {
		return errors.Join(api, err)
	}
	return api
}

func safeCode(code, token string) string {
	if len(code) == 0 || len(code) > 64 || code[0] < 'A' || code[0] > 'Z' || (token != "" && strings.Contains(code, token)) {
		return ""
	}
	for _, r := range code {
		if (r < 'A' || r > 'Z') && (r < '0' || r > '9') && r != '_' {
			return ""
		}
	}
	return code
}

func parseDelay(s string) time.Duration {
	s = strings.TrimSpace(s)
	if n, err := strconv.ParseFloat(s, 64); err == nil {
		if n <= 0 || math.IsNaN(n) || math.IsInf(n, 0) {
			return 0
		}
		if n >= float64(math.MaxInt64)/float64(time.Second) {
			return time.Duration(math.MaxInt64)
		}
		return time.Duration(n * float64(time.Second))
	}
	if t, err := http.ParseTime(s); err == nil {
		return max(0, time.Until(t))
	}
	return 0
}
