package timing

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestDetailSeparatesProcessesAndExcludesRawGame(t *testing.T) {
	dir := t.TempDir()
	var summary bytes.Buffer
	for range 2 {
		r, err := Open(dir, &summary)
		if err != nil {
			t.Fatal(err)
		}
		ctx := WithGame(WithCycle(WithRecorder(context.Background(), r), 7), "secret-room/concrete-game")
		Emit(WithRoute(WithPollMode(WithAttempt(ctx, 2), "adaptive"), "direct"), Event{Kind: "http", Op: "state.full", RequestID: NextID(ctx), Outcome: "ok", US: map[string]int64{"total": 883}})
		if err := r.Close(); err != nil {
			t.Fatal(err)
		}
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.jsonl"))
	if len(files) != 2 {
		t.Fatal(files)
	}
	for _, f := range files {
		b, _ := os.ReadFile(f)
		if bytes.Contains(b, []byte("secret-room")) {
			t.Fatal("raw identifier")
		}
		lines := strings.Split(strings.TrimSpace(string(b)), "\n")
		if len(lines) != 3 {
			t.Fatalf("%d records", len(lines))
		}
		var e Event
		if err := json.Unmarshal([]byte(lines[1]), &e); err != nil {
			t.Fatal(err)
		}
		if e.Route != "direct" || e.PollMode != "adaptive" || e.Game != GameTag("secret-room/concrete-game") || e.Cycle != 7 || e.Attempt != 2 || e.RequestID == 0 || e.Run == "" || e.Host == "" || e.Version != 1 {
			t.Fatalf("missing correlation: %+v", e)
		}
		var end Event
		_ = json.Unmarshal([]byte(lines[2]), &end)
		if end.Kind != "end" || end.Dropped != 0 {
			t.Fatal(end)
		}
	}
	if !strings.Contains(summary.String(), "state.full") {
		t.Fatal(summary.String())
	}
}

type blockedSink struct {
	entered, release chan struct{}
	once             sync.Once
}

func (s *blockedSink) Write(p []byte) (int, error) {
	s.once.Do(func() { close(s.entered) })
	<-s.release
	return len(p), nil
}
func (*blockedSink) Close() error { return nil }

func TestSlowWriterDoesNotBlockSamplesOrHideDrops(t *testing.T) {
	sink := &blockedSink{entered: make(chan struct{}), release: make(chan struct{})}
	var summary bytes.Buffer
	r := newRecorder(sink, &summary, 2)
	ctx := WithRecorder(context.Background(), r)
	<-sink.entered
	done := make(chan struct{})
	go func() {
		for range 50 {
			Emit(ctx, Event{Kind: "http", Op: "me", Outcome: "ok", US: map[string]int64{"total": 17}})
		}
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		close(sink.release)
		t.Fatal("trace blocked caller")
	}
	close(sink.release)
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if r.Dropped() == 0 || !strings.Contains(summary.String(), "50") {
		t.Fatalf("dropped=%d %s", r.Dropped(), summary.String())
	}
}

func TestSummaryOnlyAndPercentiles(t *testing.T) {
	var s Stats
	for i := 1; i <= 99; i++ {
		s.Add(int64(i))
	}
	if s.N != 99 || s.Quantile(50) != 50 || s.Quantile(95) != 95 || s.Max != 99 {
		t.Fatalf("%+v", s)
	}
	var b bytes.Buffer
	r, _ := Open("", &b)
	ctx := WithRecorder(context.Background(), r)
	Emit(ctx, Event{Kind: "action", Op: "pass", Outcome: "ok", US: map[string]int64{"wake_to_ack": 121045}})
	if err := r.Close(); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "pass") || !strings.Contains(b.String(), "121.") {
		t.Fatal(b.String())
	}
	if Enabled(context.Background()) || NextID(context.Background()) != 0 {
		t.Fatal("unexpected observer")
	}
}
