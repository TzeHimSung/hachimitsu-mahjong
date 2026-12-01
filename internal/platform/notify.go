package platform

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"net/url"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

const maxNotice = 16 << 10

var (
	errNotifyIdle = fmt.Errorf("%w: notification stream idle", ErrTransport)
	errNotifyEOF  = fmt.Errorf("%w: notification stream ended before terminal notice", ErrTransport)
)

// Notify calls receive synchronously for each watermark. A terminal notice
// returns nil; an unexpected disconnect must not be mistaken for game over.
func (c *Client) Notify(parent context.Context, id string, receive func(Notice)) (err error) {
	if receive == nil {
		return errors.New("notification callback is required")
	}
	ctx, cancel := context.WithCancelCause(timing.WithGame(parent, id))
	release := c.cancelWhenClosed(func() { cancel(nil) })
	defer release()
	timer := time.AfterFunc(c.streamIdle, func() { cancel(errNotifyIdle) })
	defer timer.Stop()
	ioErr := func(err error) error {
		if context.Cause(ctx) == errNotifyIdle {
			return errNotifyIdle
		}
		if ctx.Err() != nil {
			return ioFailure(ctx)
		}
		return err
	}
	ctx, span := c.beginWire(ctx, http.MethodGet, "notify.open")
	res, err := c.request(ctx, http.MethodGet, "/api/games/"+url.PathEscape(id)+"/notify", nil, "text/event-stream", span)
	if err != nil {
		err = ioErr(err)
		span.finish(err)
		return err
	}
	defer res.Body.Close()
	media, _, err := mime.ParseMediaType(res.Header.Get("Content-Type"))
	if err != nil || media != "text/event-stream" {
		span.finish(errProtocol)
		return errProtocol
	}
	span.finish(nil)
	heartbeats := 0
	if span != nil {
		defer func() {
			outcome, _ := span.outcome(err)
			if err == nil {
				outcome = "closed"
			}
			span.stream("notify.lifetime", outcome, "lifetime", time.Now(), 0, heartbeats)
		}()
	}
	body, err := decodedBody(ctx, res, span)
	if err != nil {
		return ioErr(err)
	}
	defer body.Close()
	r := bufio.NewReaderSize(body, maxNotice)
	var data []byte
	firstFrame := true
	dispatch := func(delimited bool) (bool, error) {
		if len(bytes.TrimSpace(data)) == 0 {
			data = data[:0]
			return false, nil
		}
		var n struct {
			Seq    *int64 `json:"seq"`
			Closed bool   `json:"closed"`
		}
		received := span.now()
		valid := json.Unmarshal(data, &n) == nil && n.Seq != nil && *n.Seq >= 0
		if span != nil && firstFrame && delimited {
			firstFrame = false
			if valid {
				span.stream("notify.first_frame", "ok", "first_frame", received, *n.Seq, 0)
			} else {
				span.stream("notify.first_frame", "protocol", "first_frame", received, 0, 0)
			}
		}
		if !valid {
			return false, errProtocol
		}
		data = data[:0]
		receive(Notice{Seq: *n.Seq, Closed: n.Closed, ReceivedAt: received})
		return n.Closed, nil
	}
	first := true
	for {
		line, err := r.ReadSlice('\n')
		if ctx.Err() != nil {
			return ioErr(nil)
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			return errProtocol
		}
		if len(line) != 0 {
			timer.Reset(c.streamIdle) // A comment is a heartbeat, not a watermark.
			line = bytes.TrimSuffix(bytes.TrimSuffix(line, []byte("\n")), []byte("\r"))
			if first {
				line = bytes.TrimPrefix(line, []byte("\xef\xbb\xbf"))
				first = false
			}
			switch {
			case len(line) == 0:
				if closed, e := dispatch(true); closed || e != nil {
					return e
				}
			case line[0] == ':':
				heartbeats++
			case bytes.HasPrefix(line, []byte("data:")):
				value := bytes.TrimPrefix(line[len("data:"):], []byte(" "))
				if len(data)+len(value)+1 > maxNotice {
					return errProtocol
				}
				data = append(data, value...)
				data = append(data, '\n')
			}
		}
		if err != nil {
			if !errors.Is(err, io.EOF) {
				return ioErr(readError(ctx, err, span))
			}
			if closed, e := dispatch(false); closed || e != nil {
				return e
			}
			return errNotifyEOF
		}
	}
}
