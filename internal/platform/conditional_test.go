package platform

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"
)

func TestUndelimitedEventIsNeverDelivered(t *testing.T) {
	for _, wire := range []string{"data: {\"seq\":3", "data: {\"seq\":3}\n", "data: {\"seq\":4,\"closed\":true}\n"} {
		c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, wire)
		})
		calls := 0
		err := c.Notify(t.Context(), "g", func(Notice) { calls++ })
		if calls != 0 || !errors.Is(err, ErrTransport) {
			t.Fatalf("wire=%q callbacks=%d err=%v", wire, calls, err)
		}
	}
}

func TestConditionalStateConsumesOnlyRepresentationBytes(t *testing.T) {
	const tag = "W/\"private-etag-123\""
	var body bytes.Buffer
	gz := gzip.NewWriter(&body)
	fmt.Fprint(gz, "{\"seq\":7,\"snapshot\":{\"phase\":\"settled\",\"round_no\":1}}")
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	c := fixture(t, func(w http.ResponseWriter, q *http.Request) {
		if q.URL.Query().Get("seq") != "0" {
			t.Error("conditional delta")
		}
		w.Header().Set("ETag", tag)
		if q.Header.Get("If-None-Match") == tag {
			w.WriteHeader(304)
			return
		}
		w.Header().Set("Content-Encoding", "gzip")
		w.Write(body.Bytes())
	})
	events, logs := recordCalls(t, func(ctx context.Context) {
		s, got, hit, err := c.StateConditional(ctx, "g", "")
		if err != nil || got != tag || hit || s.Seq != 7 {
			t.Fatalf("200 tag=%q hit=%t seq=%d err=%v", got, hit, s.Seq, err)
		}
		s, _, hit, err = c.StateConditional(ctx, "g", got)
		if err != nil || !hit || s.Snapshot != nil {
			t.Fatalf("304 hit=%t state=%v err=%v", hit, s, err)
		}
	})
	if len(events) != 2 || events[0].Conditional || !events[1].Conditional || events[0].ResponseBodyBytes == nil || *events[0].ResponseBodyBytes != int64(body.Len()) ||
		events[1].ResponseBodyBytes == nil || *events[1].ResponseBodyBytes != 0 || events[1].Status != 304 || strings.Contains(logs, "private-etag") {
		t.Fatalf("bad byte counts or privacy: %+v", events)
	}
}

func TestUnsolicitedOrMismatchedNotModifiedCannotAuthenticateState(t *testing.T) {
	c := fixture(t, func(w http.ResponseWriter, q *http.Request) {
		w.Header().Set("ETag", "\"different\"")
		w.WriteHeader(304)
	})
	for _, tag := range []string{"", "W/\"requested\""} {
		_, _, hit, err := c.StateConditional(t.Context(), "g", tag)
		if !errors.Is(err, ErrProtocol) || hit {
			t.Fatalf("tag=%q hit=%t err=%v", tag, hit, err)
		}
	}
}

func TestInvalidStateCannotSupplyAValidator(t *testing.T) {
	for _, tc := range []struct {
		status    int
		body, tag string
		wantError bool
	}{
		{200, "{", "\"s\"", true}, {206, "{\"seq\":1}", "\"partial\"", true},
		{200, "{\"seq\":1}", "*", false}, {200, "{\"seq\":1}", "\"a\", \"b\"", false},
	} {
		c := fixture(t, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("ETag", tc.tag)
			w.WriteHeader(tc.status)
			fmt.Fprint(w, tc.body)
		})
		_, tag, hit, err := c.StateConditional(t.Context(), "g", "")
		if (err != nil) != tc.wantError || hit || tag != "" {
			t.Fatalf("status=%d validator=%q hit=%t err=%v", tc.status, tag, hit, err)
		}
	}
}
