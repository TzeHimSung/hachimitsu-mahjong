package platform

import (
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestNotifyDecodesGzipCommentsAndMultilineFrames(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "GET" || r.URL.Path != "/api/games/g/notify" || r.Header.Get("Accept") != "text/event-stream" || r.Header.Get("Authorization") != "Bearer "+testToken {
			t.Error("wrong notification request")
		}
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.Header().Set("Content-Encoding", "gzip")
		z := gzip.NewWriter(w)
		fmt.Fprint(z, "\ufeff: keepalive\r\n\r\nevent: message\r\ndata: {\"seq\":0}\r\n\r\ndata: {\"seq\":9,\ndata: \"closed\":true}\n\n")
		_ = z.Flush()
		w.(http.Flusher).Flush()
		// The client must stop on the terminal frame, not wait for an EOF.
		<-r.Context().Done()
		_ = z.Close()
	})
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	var got []Notice
	err := c.Notify(ctx, "g", func(n Notice) { got = append(got, n) })
	if err != nil || !reflect.DeepEqual(got, []Notice{{Seq: 0}, {Seq: 9, Closed: true}}) {
		t.Fatalf("Notify = %v; notices = %+v", err, got)
	}
}

func TestNotifyKeepalivesExtendInactivityDeadline(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for range 10 {
			fmt.Fprint(w, ": keepalive\n\n")
			w.(http.Flusher).Flush()
			select {
			case <-r.Context().Done():
				return
			case <-time.After(40 * time.Millisecond):
			}
		}
		fmt.Fprint(w, "data: {\"seq\":2,\"closed\":true}\n\n")
	})
	c.streamIdle = 225 * time.Millisecond
	if c.http.Timeout != 0 {
		t.Fatal("SSE must not use an HTTP client with a total timeout")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	var got []Notice
	if err := c.Notify(ctx, "g", func(n Notice) { got = append(got, n) }); err != nil || !reflect.DeepEqual(got, []Notice{{Seq: 2, Closed: true}}) {
		t.Fatalf("healthy stream expired: err=%v, notices=%+v", err, got)
	}
}

func TestNotifyInactivityAndCallerCancellation(t *testing.T) {
	for _, mode := range []string{"idle", "caller-cancel"} {
		t.Run(mode, func(t *testing.T) {
			c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, "data: {\"seq\":1}\n\n")
				w.(http.Flusher).Flush()
				<-r.Context().Done()
			})
			c.streamIdle = 100 * time.Millisecond
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			var frames int
			err := c.Notify(ctx, "g", func(Notice) {
				frames++
				if mode == "caller-cancel" {
					cancel()
				}
			})
			if frames != 1 || err == nil {
				t.Fatalf("frames=%d err=%v", frames, err)
			}
			if mode == "caller-cancel" && !errors.Is(err, context.Canceled) {
				t.Fatalf("lost cancellation: %v", err)
			}
			if mode == "idle" && (!errors.Is(err, ErrTransport) || ctx.Err() != nil) {
				t.Fatalf("idle transport not interrupted: %v (ctx: %v)", err, ctx.Err())
			}
		})
	}
}

func TestMalformedNoticeAndPrematureEOF(t *testing.T) {
	for _, tt := range []struct {
		name, wire string
		transient  bool
	}{
		{"premature-eof", "data: {\"seq\":3}\n\n", true},
		{"missing-watermark", "data: {\"x\":\"" + testToken + "\"}\n\n", false},
		{"not-json", "data: " + testToken + "\n\n", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprint(w, tt.wire)
			})
			err := c.Notify(t.Context(), "g", func(Notice) {})
			if err == nil || errors.Is(err, ErrTransport) != tt.transient || strings.Contains(err.Error(), testToken) {
				t.Fatalf("unexpected EOF/protocol result: %v", err)
			}
		})
	}
}

func TestCloseCancelsActiveStreamAndRejectsFurtherRequests(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/games/g/notify" {
			t.Error("unexpected request after Close")
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"seq\":1}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	})
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	started := make(chan struct{})
	done := make(chan error, 1)
	go func() {
		done <- c.Notify(ctx, "g", func(Notice) { close(started) })
	}()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal("missing initial frame")
	}
	c.Close()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Close err = %v", err)
		}
	case <-time.After(750 * time.Millisecond):
		t.Fatal("Close left an active stream")
	}
	if _, err := c.Me(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("closed client issued a request: %v", err)
	}
}
