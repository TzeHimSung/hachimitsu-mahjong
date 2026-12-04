package platform

import (
	"compress/gzip"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testToken = "local-fixture-only"

func fixture(t *testing.T, serve http.HandlerFunc) *Client {
	t.Helper()
	server := httptest.NewServer(serve)
	t.Cleanup(server.Close)
	c := NewClient(server.URL+"/", testToken)
	t.Cleanup(c.Close)
	return c
}

func gzipBody(w http.ResponseWriter, status int, body string) {
	w.Header().Set("Content-Encoding", "gzip")
	w.WriteHeader(status)
	z := gzip.NewWriter(w)
	_, _ = io.WriteString(z, body)
	_ = z.Close()
}

func TestPlayerEndpoints(t *testing.T) {
	const config = `{"M":10,"Rounds":8,"PengTimeoutSec":1,"ChiTimeoutSec":2,"DiscardTimeoutSec":3}`
	cfg := Config{M: 10, Rounds: 8, PengTimeoutSec: 1, ChiTimeoutSec: 2, DiscardTimeoutSec: 3}
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+testToken || r.Header.Get("Accept-Encoding") != "gzip" {
			t.Error("missing bearer authorization or gzip advertisement")
		}
		var response string
		switch r.Method + " " + r.URL.EscapedPath() {
		case "GET /api/me":
			response = `{"user_id":"seat-A","tournament_id":"room","active_games":[{"game_id":"g"}]}`
		case "GET /api/tournaments/me/rules":
			response = `{"tournament_id":"room","config":` + config + `}`
		case "GET /api/tournaments/room":
			response = `{"kind":"test","status":"running","config":` + config + `,"my_games":[{"game_id":"g","status":"running"}]}`
		case "POST /api/tournaments/me/ready", "POST /api/match":
			b, _ := io.ReadAll(r.Body)
			if len(b) != 0 {
				t.Errorf("unexpected readiness/match body: %s", b)
			}
			response = `{"room_id":"room"}`
		case "GET /api/games/g%2F1/state":
			switch r.URL.RawQuery {
			case "seq=0":
				response = `{"seq":7,"gap":true,"snapshot":{"phase":"draw","turn":0,"seat":0,"round_no":2,"drawn_tile":"1w","my_hand":["1w"],"responding_seats":[2],"wall_remaining":0,"discards":[[],["2w"]],"last_discard":"2w"}}`
			case "seq=7":
				response = `{"seq":8,"events":[{"seq":8,"type":"round_ended","data":{"round_no":2}}]}`
			case "seq=8":
				response = `{"pending":true}`
			default:
				t.Errorf("unexpected cursor: %q", r.URL.RawQuery)
			}
		case "POST /api/games/g/action":
			if r.Header.Get("Content-Type") != "application/json" {
				t.Error("action must be JSON")
			}
			b, _ := io.ReadAll(r.Body)
			if string(b) != `{"action":"pass"}` && string(b) != `{"action":"discard","tile":"1w"}` {
				t.Errorf("bad action payload: %s", b)
			}
			response = `{"ok":true}`
		default:
			t.Errorf("unexpected route: %s %s", r.Method, r.URL.EscapedPath())
			w.WriteHeader(http.StatusNotFound)
			return
		}
		gzipBody(w, http.StatusOK, response)
	})
	ctx := t.Context()
	me, err := c.Me(ctx)
	if err != nil || me.UserID != "seat-A" || me.TournamentID != "room" || !reflect.DeepEqual(me.ActiveGames, []Game{{GameID: "g"}}) {
		t.Fatalf("Me = %+v, %v", me, err)
	}
	rules, err := c.Rules(ctx)
	if err != nil || rules != cfg {
		t.Fatalf("Rules = %+v, %v", rules, err)
	}
	room, err := c.Tournament(ctx, "room")
	if err != nil || room.Kind != "test" || room.Status != "running" || room.Config != cfg || !reflect.DeepEqual(room.MyGames, []Game{{GameID: "g", Status: "running"}}) {
		t.Fatalf("Tournament = %+v, %v", room, err)
	}
	if err := c.Ready(ctx); err != nil {
		t.Fatal(err)
	}
	if id, err := c.Match(ctx); err != nil || id != "room" {
		t.Fatalf("Match = %q, %v", id, err)
	}
	state, err := c.State(ctx, "g/1", 0)
	if err != nil || state.Seq != 7 || !state.Gap || state.Snapshot == nil {
		t.Fatalf("snapshot envelope = %+v, %v", state, err)
	}
	s := state.Snapshot
	if s.Seat != 0 || s.Turn != 0 || s.RoundNo != 2 || s.Phase != "draw" || s.DrawnTile != "1w" || !reflect.DeepEqual(s.MyHand, []string{"1w"}) || !reflect.DeepEqual(s.RespondingSeats, []int{2}) || s.WallRemaining == nil || *s.WallRemaining != 0 || !reflect.DeepEqual(s.Discards, [][]string{{}, {"2w"}}) || s.LastDiscard != "2w" {
		t.Fatalf("snapshot = %+v", s)
	}
	state, err = c.State(ctx, "g/1", 7)
	if err != nil || state.Snapshot != nil || !reflect.DeepEqual(state.Events, []Event{{Seq: 8, Type: "round_ended"}}) {
		t.Fatalf("delta = %+v, %v", state, err)
	}
	state, err = c.State(ctx, "g/1", 8)
	if err != nil || !state.Pending {
		t.Fatalf("pending = %+v, %v", state, err)
	}
	for _, action := range []Action{{Action: "pass"}, {Action: "discard", Tile: "1w"}} {
		if err := c.Act(ctx, "g", action); err != nil {
			t.Fatal(err)
		}
	}
}

type inspectRequest func(*http.Request) (*http.Response, error)

func (f inspectRequest) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestAdmissionsNeverOfferAReplayableBody(t *testing.T) {
	c := NewClient("https://example.invalid", "local-token")
	defer c.Close()
	c.http.Transport = inspectRequest(func(r *http.Request) (*http.Response, error) {
		// Go's HTTP/2 transport can silently replay nil/NoBody requests after
		// a stream error, even for POST. Admission retries belong to the room loop.
		if r.Body == nil || r.Body == http.NoBody || r.GetBody != nil {
			t.Errorf("%s: replayable POST", r.URL.Path)
		} else {
			b, _ := io.ReadAll(r.Body)
			r.Body.Close()
			if len(b) != 0 {
				t.Errorf("unexpected payload %q", b)
			}
		}
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{"room_id":"r"}`))}, nil
	})
	if err := c.Ready(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Match(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestMissingSeatsAndTerminals(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"finished":true,"status":"closed","snapshot":{"turn":null}}`)
	})
	s, err := c.State(t.Context(), "g", 0)
	if err != nil || !s.Finished || s.Status != "closed" || s.Snapshot == nil || s.Snapshot.Seat != -1 || s.Snapshot.Turn != -1 || s.Snapshot.WallRemaining != nil {
		t.Fatalf("missing seats must not mean dealer: %+v, %v", s, err)
	}
}

func TestIdentityAndMatchFailClosedOnMissingIDs(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, "{}")
	})
	if _, err := c.Me(t.Context()); err == nil {
		t.Error("missing user_id must not be mistaken for a global identity")
	}
	if _, err := c.Match(t.Context()); err == nil {
		t.Error("missing room_id must not start discovery")
	}
}

func TestCheckTestRoom(t *testing.T) {
	for _, tt := range []struct {
		body string
		ok   bool
	}{
		{`[]`, true}, {`[{"batch":0,"game_id":"g","status":"running"}]`, true},
		{`{"games":[]}`, true}, {`{}`, false}, {`null`, false}, {`{"games":null}`, false}, {`{"games":"no"}`, false},
	} {
		t.Run(tt.body, func(t *testing.T) {
			c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				if r.Method != "GET" || r.URL.Path != "/api/test-rooms/room/games" {
					t.Errorf("wrong test room probe: %s %s", r.Method, r.URL.Path)
				}
				fmt.Fprint(w, tt.body)
			})
			if err := c.CheckTestRoom(t.Context(), "room"); (err == nil) != tt.ok {
				t.Fatalf("CheckTestRoom err = %v, want ok=%t", err, tt.ok)
			}
		})
	}
}

func TestErrorUsesCodeAndRetryAfterButNeverResponseText(t *testing.T) {
	for _, tc := range []struct {
		name, header, body, code string
		delay                    time.Duration
	}{
		{"header-wins", "3", `{"code":"RATE_LIMITED","retry_after":7,"message":"` + testToken + `"}`, "RATE_LIMITED", 3 * time.Second},
		{"json-number", "", `{"code":"MATCH_BUSY","retry_after":1.25,"error":"` + testToken + `"}`, "MATCH_BUSY", 1250 * time.Millisecond},
		{"json-string", "", `{"code":"NEW_CONNECTION_LIMIT","retry_after":"2"}`, "NEW_CONNECTION_LIMIT", 2 * time.Second},
		{"unsafe-code", "", `{"code":"Bearer ` + testToken + `"}`, "", 0},
		{"html", "", "<html>" + testToken + "</html>", "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
				calls.Add(1)
				w.Header().Set("Retry-After", tc.header)
				gzipBody(w, http.StatusTooManyRequests, tc.body)
			})
			_, err := c.Me(t.Context())
			var api *APIError
			if !errors.As(err, &api) || api.Status != 429 || api.Code != tc.code || api.RetryAfter != tc.delay || strings.Contains(err.Error(), testToken) || calls.Load() != 1 {
				t.Fatalf("wrong or leaking error, or extra request: %v (calls=%d)", err, calls.Load())
			}
		})
	}
}

func TestActionsNeverReplayOrFollowRedirects(t *testing.T) {
	for _, tt := range []struct {
		name   string
		status int
	}{
		{"redirect", 307}, {"transport-unavailable", 503}, {"ambiguous-receipt", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				if calls.Add(1) > 1 || r.URL.Path != "/api/games/g/action" {
					t.Error("action replayed or redirected")
					w.WriteHeader(404)
					return
				}
				_, _ = io.Copy(io.Discard, r.Body)
				if tt.status == 0 {
					conn, _, err := w.(http.Hijacker).Hijack()
					if err != nil {
						t.Error(err)
						return
					}
					_ = conn.Close()
					return
				}
				w.Header().Set("Location", "/elsewhere")
				w.WriteHeader(tt.status)
			})
			if err := c.Act(t.Context(), "g", Action{Action: "pass"}); err == nil || calls.Load() != 1 {
				t.Fatalf("Act err = %v, calls = %d", err, calls.Load())
			}
		})
	}
}

func TestProtocolAndTransportErrorsStayDistinct(t *testing.T) {
	for _, tt := range []struct {
		name       string
		incomplete bool
	}{
		{"bad-json", false}, {"truncated-response", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
				if tt.incomplete {
					w.Header().Set("Content-Length", "599")
				}
				fmt.Fprint(w, "bad json: "+testToken)
			})
			_, err := c.Me(t.Context())
			if err == nil || errors.Is(err, ErrTransport) != tt.incomplete || strings.Contains(err.Error(), testToken) {
				t.Fatalf("wrong transport category or leaking err %v", err)
			}
		})
	}
}

func TestTruncatedErrorStillExposesStatusAndRetryHint(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", "4")
		w.Header().Set("Content-Length", "999")
		w.WriteHeader(http.StatusServiceUnavailable)
		fmt.Fprint(w, testToken)
	})
	_, err := c.Me(t.Context())
	var api *APIError
	if !errors.Is(err, ErrTransport) || !errors.As(err, &api) || api.Status != 503 || api.RetryAfter != 4*time.Second || strings.Contains(err.Error(), testToken) {
		t.Fatalf("lost status/transport distinction: %v", err)
	}
}

func TestRetryAfterHTTPDate(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", time.Now().UTC().Add(time.Minute).Format(http.TimeFormat))
		w.WriteHeader(http.StatusServiceUnavailable)
	})
	_, err := c.Me(t.Context())
	var api *APIError
	if !errors.As(err, &api) || api.RetryAfter < 58*time.Second || api.RetryAfter > time.Minute {
		t.Fatalf("wrong HTTP-date backoff: %v", err)
	}
}

func TestWarmupKeepsConcurrentConnectionsAvailable(t *testing.T) {
	const n = 3
	var calls atomic.Int32
	var peers sync.Map
	gate := make(chan struct{})
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/me" || r.Method != "GET" {
			t.Error("warmup must only read identity")
		}
		peers.Store(r.RemoteAddr, true)
		if calls.Add(1) == n {
			close(gate)
		}
		select {
		case <-gate:
		case <-r.Context().Done():
			return
		}
		fmt.Fprint(w, `{"user_id":"local"}`)
	})
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	for _, invalid := range []int{0, 65} {
		if err := c.Warmup(ctx, invalid); err == nil || calls.Load() != 0 {
			t.Fatalf("accepted invalid warmup size %d", invalid)
		}
	}
	if err := c.Warmup(ctx, n); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Me(ctx); err != nil {
		t.Fatal(err)
	}
	var sockets int
	peers.Range(func(_, _ any) bool { sockets++; return true })
	if calls.Load() != n+1 || sockets != n {
		t.Fatalf("%d requests / %d sockets after HTTP/1.1 warmup, want %d / %d", calls.Load(), sockets, n+1, n)
	}
}

func TestHTTP2SharesVerifiedTLSConnection(t *testing.T) {
	var peers sync.Map
	var calls atomic.Int32
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 {
			t.Errorf("negotiated %s, not HTTP/2", r.Proto)
		}
		peers.Store(r.RemoteAddr, true)
		calls.Add(1)
		fmt.Fprint(w, `{"user_id":"local"}`)
	}))
	server.EnableHTTP2 = true
	server.StartTLS()
	t.Cleanup(server.Close)
	c := NewClient(server.URL, testToken)
	t.Cleanup(c.Close)
	roots := x509.NewCertPool()
	roots.AddCert(server.Certificate())
	c.http.Transport.(*http.Transport).TLSClientConfig = &tls.Config{RootCAs: roots}
	if _, err := c.Me(t.Context()); err != nil {
		t.Fatal(err)
	}
	if err := c.Warmup(t.Context(), 5); err != nil {
		t.Fatal(err)
	}
	var sockets int
	peers.Range(func(_, _ any) bool { sockets++; return true })
	if sockets != 1 || calls.Load() != 1 {
		t.Fatalf("HTTP/2 used %d physical connections and %d requests; initial identity already warmed it", sockets, calls.Load())
	}
}
