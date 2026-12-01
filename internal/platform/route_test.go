package platform

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func TestRoutedClientOnlyChangesProxyPolicy(t *testing.T) {
	base := "https://example.invalid"
	legacy := NewClient(base, testToken)
	t.Cleanup(legacy.Close)
	env, err := NewRoutedClient(base, testToken, "env")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(env.Close)
	direct, err := NewRoutedClient(base, testToken, "direct")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(direct.Close)
	proxy := reflect.ValueOf(http.ProxyFromEnvironment).Pointer()
	for i, c := range []*Client{legacy, env, direct} {
		tr := c.http.Transport.(*http.Transport)
		if i == 2 && tr.Proxy != nil || i != 2 && (tr.Proxy == nil || reflect.ValueOf(tr.Proxy).Pointer() != proxy) {
			t.Fatalf("client %d: incorrect proxy function", i)
		}
		if !tr.ForceAttemptHTTP2 || !tr.DisableCompression || tr.TLSClientConfig != nil && tr.TLSClientConfig.InsecureSkipVerify ||
			c.http.CheckRedirect(nil, nil) != http.ErrUseLastResponse || tr.MaxConnsPerHost != poolSize {
			t.Fatalf("client %d: route changed more than proxy policy", i)
		}
	}
	if env.http.Transport == direct.http.Transport || env.http.Transport == legacy.http.Transport {
		t.Fatal("route pools must not share a transport")
	}
	for _, bad := range []struct{ base, token, route string }{
		{base, testToken, ""}, {base, testToken, "auto"}, {base, testToken, "secret.invalid"},
		{"https://userinfo@example.invalid", testToken, "direct"}, {base, "", "env"},
	} {
		c, err := NewRoutedClient(bad.base, bad.token, bad.route)
		if c != nil || err == nil || strings.Contains(err.Error(), "secret") || strings.Contains(err.Error(), testToken) {
			t.Fatalf("invalid client accepted or exposed configuration")
		}
	}
}

func TestRoutedTunnelRejectionKeepsBackoffButIsNotAGameplayAPIResponse(t *testing.T) {
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodConnect || r.Header.Get("Authorization") != "" {
			t.Error("unexpected method or bearer on proxy tunnel request")
		}
		w.Header().Set("Retry-After", "2")
		w.WriteHeader(http.StatusTooManyRequests)
		fmt.Fprint(w, "PRIVATE_PROXY_BODY")
	}))
	t.Cleanup(proxy.Close)
	u, err := url.Parse(proxy.URL)
	if err != nil {
		t.Fatal(err)
	}
	for _, routed := range []bool{false, true} {
		var c *Client
		const target = "https://fixture.invalid"
		if routed {
			c, err = NewRoutedClient(target, testToken, "env")
			if err != nil {
				t.Fatal(err)
			}
		} else {
			c = NewClient(target, testToken)
		}
		t.Cleanup(c.Close)
		c.http.Transport.(*http.Transport).Proxy = http.ProxyURL(u)
		_, err := c.Me(t.Context())
		var tunnel *ProxyConnectError
		var api *APIError
		if !errors.Is(err, ErrTransport) || errors.As(err, &api) || errors.As(err, &tunnel) != routed ||
			err.Error() != ErrTransport.Error() || routed && (tunnel.Status != 429 || tunnel.RetryAfter != 2*time.Second) {
			t.Fatalf("routed=%t: did not preserve transport semantics and safe hints: %v", routed, err)
		}
	}
}

func TestClientRouteTagsHTTPAndStreamWithoutRelyingOnCaller(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/me":
			fmt.Fprint(w, `{"user_id":"fixture"}`)
		case "/api/games/g/notify":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"seq\":1,\"closed\":true}\n\n")
		default:
			t.Error("unexpected path")
		}
	}))
	t.Cleanup(server.Close)
	for _, route := range []string{"env", "direct"} {
		t.Run(route, func(t *testing.T) {
			c, err := NewRoutedClient(server.URL, testToken, route)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(c.Close)
			events, _ := recordCalls(t, func(ctx context.Context) {
				if _, err := c.Me(ctx); err != nil {
					t.Fatal(err)
				}
				opposite := "env"
				if route == "env" {
					opposite = "direct"
				}
				if err := c.Notify(timing.WithRoute(ctx, opposite), "g", func(Notice) {}); err != nil {
					t.Fatal(err)
				}
			})
			if len(events) != 4 {
				t.Fatalf("got %d request and stream events, want 4", len(events))
			}
			for _, e := range events {
				if e.Route != route {
					t.Errorf("%s has route %q, want %q", e.Op, e.Route, route)
				}
			}
		})
	}
}
