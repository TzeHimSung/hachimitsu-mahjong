package bot

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
)

func TestPendingFullCannotSubmitOrEndEitherMode(t *testing.T) {
	for _, mode := range []string{"legacy", "adaptive"} {
		t.Run(mode, func(t *testing.T) {
			var reads, posts atomic.Int32
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch {
				case strings.HasSuffix(q.URL.Path, "/notify"):
					silentStream(w, q)
				case strings.HasSuffix(q.URL.Path, "/action"):
					posts.Add(1)
					jsonOut(w, map[string]bool{"ok": true})
				default:
					switch reads.Add(1) {
					case 1, 2:
						phase := "response_peng"
						if reads.Load() == 2 {
							phase = "finished"
						}
						f := frame(2, 1, phase, "")
						f["pending"] = true
						jsonOut(w, f)
					default:
						jsonOut(w, map[string]bool{"finished": true})
					}
				}
			})
			r.pollMode = mode
			r.fallback = time.Millisecond
			if err := r.play(t.Context(), "g"); err != nil {
				t.Fatal(err)
			}
			if reads.Load() != 3 || posts.Load() != 0 {
				t.Fatalf("reads=%d posts=%d", reads.Load(), posts.Load())
			}
		})
	}
}

func TestPendingDeltaCannotEndTableFromSnapshot(t *testing.T) {
	for _, seq := range []int{5, 8} {
		r := testRunner(t, func(w http.ResponseWriter, _ *http.Request) {
			f := frame(seq, 1, "finished", "")
			f["pending"] = true
			jsonOut(w, f)
		})
		got, err := r.reconcile(t.Context(), "g", &attempt{checked: 4}, platform.State{Seq: 5})
		if err != nil || got != inconclusive {
			t.Fatalf("seq=%d result=%v err=%v", seq, got, err)
		}
	}
}

func TestConditionalReadRetriesRateLimitWithoutOldTag(t *testing.T) {
	var reads atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch reads.Add(1) {
		case 1:
			w.Header().Set("ETag", "\"a\"")
			jsonOut(w, frame(5, 1, "settled", ""))
		case 2:
			if q.Header.Get("If-None-Match") != "\"a\"" {
				t.Error("missing initial validator")
			}
			w.Header().Set("Retry-After", "0.001")
			w.WriteHeader(429)
			jsonOut(w, map[string]string{"code": "RATE_LIMITED"})
		default:
			if q.Header.Get("If-None-Match") != "" {
				t.Error("validator reused on retry")
			}
			jsonOut(w, frame(6, 1, "response_chi", ""))
		}
	})
	cache := &snapshotCache{}
	if _, _, err := r.state(t.Context(), "g", 0, cache); err != nil {
		t.Fatal(err)
	}
	if st, _, err := r.state(t.Context(), "g", 0, cache); err != nil || st.Seq != 6 || reads.Load() != 3 {
		t.Fatalf("seq=%d reads=%d err=%v", st.Seq, reads.Load(), err)
	}
}

func TestConditionalReadClearsUnusableSnapshot(t *testing.T) {
	normal := func(round, intSeq int) platform.State {
		return platform.State{Seq: int64(intSeq), Snapshot: &platform.Snapshot{Phase: "settled", Seat: 1, Turn: -1, RoundNo: round}}
	}
	for _, reason := range []string{"pending", "gap", "unknown-phase", "regressed", "missing-draw", "wrong-seat", "unknown-round", "missing-snapshot", "closed"} {
		t.Run(reason, func(t *testing.T) {
			c := &snapshotCache{}
			c.remember(normal(1, 9), "\"a\"")
			st := normal(1, 10)
			switch reason {
			case "pending":
				st.Pending = true
			case "gap":
				st.Gap = true
			case "unknown-phase":
				st.Snapshot.Phase = "unrecognized"
			case "regressed":
				st.Seq = 7
			case "missing-draw":
				st.Snapshot.Phase = "draw"
				st.Snapshot.Turn = 1
			case "wrong-seat":
				st.Snapshot.Seat = 2
			case "unknown-round":
				st.Snapshot.RoundNo = 0
			case "missing-snapshot":
				st.Snapshot = nil
			case "closed":
				st.Status = "closed"
			}
			c.remember(st, "\"b\"")
			if c.tag != "" || c.st.Snapshot != nil {
				t.Fatal("invalid snapshot retained")
			}
		})
	}
}

func TestUnverified304GetsOneUnconditionalReplacement(t *testing.T) {
	var reads atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		n := reads.Add(1)
		if n == 1 {
			w.Header().Set("ETag", "\"a\"")
			jsonOut(w, frame(5, 1, "settled", ""))
			return
		}
		if n == 2 {
			if q.Header.Get("If-None-Match") != "\"a\"" {
				t.Error("not conditional")
			}
			w.Header().Set("ETag", "\"b\"")
			w.WriteHeader(304)
			return
		}
		if q.Header.Get("If-None-Match") != "" {
			t.Error("replacement was conditional")
		}
		w.WriteHeader(304)
	})
	cache := &snapshotCache{}
	if _, _, err := r.state(t.Context(), "g", 0, cache); err != nil {
		t.Fatal(err)
	}
	st, _, err := r.state(t.Context(), "g", 0, cache)
	if err == nil || st.Snapshot != nil || reads.Load() != 3 {
		t.Fatalf("unverified result=%v reads=%d err=%v", st, reads.Load(), err)
	}
}

func TestUnconfirmedCannotReplayAfterSameSeqForeignChi(t *testing.T) {
	var reads, posts atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		switch {
		case strings.HasSuffix(q.URL.Path, "/notify"):
			silentStream(w, q)
		case strings.HasSuffix(q.URL.Path, "/action"):
			posts.Add(1)
			w.WriteHeader(504)
			jsonOut(w, map[string]string{"code": "ACTION_UNCONFIRMED"})
		default:
			n := reads.Add(1)
			if n > 3 {
				jsonOut(w, map[string]bool{"finished": true})
				return
			}
			f := frame(20, 1, "response_peng", "")
			if n == 2 {
				s := f["snapshot"].(map[string]any)
				s["phase"], s["responding_seats"] = "response_chi", []int{1}
			}
			jsonOut(w, f)
		}
	})
	r.fallback = time.Millisecond
	if err := r.play(t.Context(), "g"); err != nil || posts.Load() != 1 {
		t.Fatalf("posts=%d err=%v", posts.Load(), err)
	}
}

func TestCanceledReadSlotAndSaturatedCooldown(t *testing.T) {
	ctx, stop := context.WithCancel(t.Context())
	stop()
	r := NewRunner(nil, nil)
	for range 100 {
		if _, err := r.waitForRead(ctx); err == nil || !r.nextRead.IsZero() {
			t.Fatal("canceled context consumed a read slot")
		}
	}
	r.coolReads(time.Duration(math.MaxInt64))
	if r.cooldown.Load() != math.MaxInt64 {
		t.Fatalf("deadline was not saturated: %d", r.cooldown.Load())
	}
	r.coolReads(time.Second)
	if r.cooldown.Load() != math.MaxInt64 {
		t.Fatal("a shorter limit replaced a longer cooldown")
	}
}

func TestNotifyStopsAfterThreeProtocolErrors(t *testing.T) {
	var opens atomic.Int32
	r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
		opens.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: invalid\n\n")
	})
	var logs bytes.Buffer
	r.log = slog.New(slog.NewTextHandler(&logs, nil))
	ctx, stop := context.WithTimeout(t.Context(), 2*time.Second)
	defer stop()
	finished := false
	r.notices(ctx, "private-room", newInbox(), func() { finished = true })
	if ctx.Err() != nil || finished || opens.Load() != 3 || strings.Count(logs.String(), "WARN") != 1 || strings.Contains(logs.String(), "private-room") {
		t.Fatalf("ctx=%v opens=%d finished=%t logs=%s", ctx.Err(), opens.Load(), finished, logs.String())
	}
}

func TestOnlyHealthyNotifyStreamResetsBackoff(t *testing.T) {
	base := time.Now()
	h := streamHealth{}
	if h.stable(base.Add(time.Hour)) {
		t.Fatal("failed open is not a healthy stream")
	}
	h.frame(20, base)
	h.frame(19, base.Add(time.Millisecond))
	h.frame(20, base.Add(2*time.Millisecond))
	if h.stable(base.Add(29*time.Second)) || !h.stable(base.Add(30*time.Second)) {
		t.Fatal("wrong age threshold")
	}
	h.frame(21, base.Add(3*time.Millisecond))
	if !h.stable(base.Add(4 * time.Millisecond)) {
		t.Fatal("new watermark did not reset backoff")
	}
}

func TestReconnectWatermarkBypassesValidatorInBothModes(t *testing.T) {
	for _, mode := range []string{"adaptive", "legacy"} {
		t.Run(mode, func(t *testing.T) {
			var reads, opens atomic.Int32
			drop := make(chan struct{})
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				if strings.HasSuffix(q.URL.Path, "/notify") {
					n := opens.Add(1)
					w.Header().Set("Content-Type", "text/event-stream")
					fmt.Fprint(w, "data: {\"seq\":3}\n\n")
					w.(http.Flusher).Flush()
					if n == 1 {
						select {
						case <-drop:
						case <-q.Context().Done():
						}
					} else {
						<-q.Context().Done()
					}
					return
				}
				switch reads.Add(1) {
				case 1:
					w.Header().Set("ETag", "\"s\"")
					jsonOut(w, frame(3, 1, "settled", ""))
				case 2:
					if q.Header.Get("If-None-Match") != "\"s\"" {
						t.Error("second read was not conditional")
					}
					w.WriteHeader(304)
					close(drop)
				default:
					if opens.Load() != 2 || q.Header.Get("If-None-Match") != "" {
						t.Errorf("opens=%d tag=%q", opens.Load(), q.Header.Get("If-None-Match"))
					}
					jsonOut(w, map[string]bool{"finished": true})
				}
			})
			r.pollMode = mode
			r.fallback = 800 * time.Millisecond
			if err := r.SetStateCache("etag"); err != nil {
				t.Fatal(err)
			}
			ctx, stop := context.WithTimeout(t.Context(), 4*time.Second)
			defer stop()
			if err := r.play(ctx, "g"); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestConditionalWorkerStillFindsSilentChiAndDropsTagOnRecovery(t *testing.T) {
	const peng = "W/\"peng\""
	const chi = "W/\"chi\""
	for _, status := range []int{409, 429, 504} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			var reads, posts atomic.Int32
			r := testRunner(t, func(w http.ResponseWriter, q *http.Request) {
				switch {
				case strings.HasSuffix(q.URL.Path, "/notify"):
					silentStream(w, q)
				case strings.HasSuffix(q.URL.Path, "/action"):
					if posts.Add(1) == 2 {
						w.WriteHeader(status)
						jsonOut(w, map[string]string{"code": map[int]string{409: "INVALID_ACTION", 429: "RATE_LIMITED", 504: "ACTION_UNCONFIRMED"}[status]})
						return
					}
					jsonOut(w, map[string]bool{"ok": true})
				default:
					n, tag := reads.Add(1), q.Header.Get("If-None-Match")
					switch n {
					case 1:
						if tag != "" {
							t.Error("tag on startup")
						}
						w.Header().Set("ETag", peng)
						jsonOut(w, frame(20, 1, "response_peng", ""))
					case 2:
						if tag != peng {
							t.Errorf("no valid peng tag: %q", tag)
						}
						w.Header().Set("ETag", peng)
						w.WriteHeader(304)
					case 3:
						if tag != peng {
							t.Errorf("lost cache: %q", tag)
						}
						w.Header().Set("ETag", chi)
						jsonOut(w, frame(20, 1, "response_chi", ""))
					case 4:
						if tag != "" {
							t.Errorf("conditional read after HTTP %d", status)
						}
						w.Header().Set("ETag", chi)
						jsonOut(w, frame(20, 1, "response_chi", ""))
					default:
						jsonOut(w, map[string]bool{"finished": true})
					}
				}
			})
			r.fallback = time.Millisecond
			if err := r.SetStateCache("etag"); err != nil {
				t.Fatal(err)
			}
			ctx, stop := context.WithTimeout(t.Context(), 3*time.Second)
			defer stop()
			if err := r.play(ctx, "g"); err != nil {
				t.Fatal(err)
			}
			want := int32(2)
			if status == 429 {
				want = 3
			}
			if posts.Load() != want {
				t.Fatalf("posts=%d want=%d", posts.Load(), want)
			}
		})
	}
}
