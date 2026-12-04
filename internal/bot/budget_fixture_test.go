package bot

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func TestBudgetFixtureWindowsAndArithmetic(t *testing.T) {
	start := time.Unix(100, 0)
	for _, tc := range []struct {
		offset time.Duration
		index  int
		phase  string
	}{
		{0, 0, "dealer_opening"}, {3 * time.Second, 1, "response_peng"},
		{4 * time.Second, 2, "response_chi"}, {5 * time.Second, 3, "draw"},
		{8 * time.Second, 4, "finished"},
	} {
		w := budgetWindowAt(start, start.Add(tc.offset), 1)
		if w.index != tc.index || w.label != tc.phase {
			t.Fatalf("%s: %+v", tc.offset, w)
		}
	}
	d := start.Add(time.Second)
	o := d.Add(-40 * time.Millisecond)
	a, b, c := budgetSpare(d, o, o.Add(time.Millisecond), o.Add(21*time.Millisecond), o.Add(61*time.Millisecond))
	if a != 40 || b != 20 || c != -20 {
		t.Fatalf("signed budgets: %v %v %v", a, b, c)
	}
}

// The synthetic opponent waits until the scheduled boundary after an acknowledged
// discard. A missing discard retains its full three-second deadline. Neither
// case moves the next opportunity, so all three builds get the same load.
type budgetWindow struct {
	index, seq     int
	label          string
	open, deadline time.Time
}

func budgetWindowAt(start, now time.Time, rounds int) budgetWindow {
	d := max(time.Duration(0), now.Sub(start))
	i := int(d / (5 * time.Second))
	in := d % (5 * time.Second)
	open := start.Add(time.Duration(i) * 5 * time.Second)
	if i > rounds || i == rounds && in >= 3*time.Second {
		return budgetWindow{index: 3*rounds + 1, seq: rounds*4 + 3, label: "finished"}
	}
	if in < 3*time.Second {
		label := "draw"
		if i == 0 {
			label = "dealer_opening"
		}
		return budgetWindow{i * 3, i * 4, label, open, open.Add(3 * time.Second)}
	}
	if in < 4*time.Second {
		return budgetWindow{i*3 + 1, i*4 + 1, "response_peng", open.Add(3 * time.Second), open.Add(4 * time.Second)}
	}
	return budgetWindow{i*3 + 2, i*4 + 1, "response_chi", open.Add(4 * time.Second), open.Add(5 * time.Second)}
}

func budgetMS(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
func budgetSpare(deadline, observe, submit, accept, ack time.Time) (float64, float64, float64) {
	r := deadline.Sub(observe)
	return budgetMS(r), budgetMS(r - accept.Sub(submit)), budgetMS(r - ack.Sub(submit))
}

type budgetPost struct {
	at     time.Time
	window int
	ok     bool
}
type budgetSimulation struct {
	mu                     sync.Mutex
	start                  time.Time
	games, rounds          int
	posts                  map[string][]budgetPost
	accepted               map[string]map[int]bool
	bytes, hits, stateGets int
}

func (s *budgetSimulation) notify(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	start := s.start
	s.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	prevSeq := -1
	for {
		win := budgetWindowAt(start, time.Now(), s.rounds)
		if win.seq != prevSeq {
			fmt.Fprintf(w, "data: {\"seq\":%d,\"closed\":%t}\n\n", win.seq, win.label == "finished")
			w.(http.Flusher).Flush()
			prevSeq = win.seq
		}
		if win.label == "finished" {
			return
		}
		select {
		case <-r.Context().Done():
			return
		case <-time.After(time.Until(win.deadline) + time.Millisecond):
		}
	}
}

func (s *budgetSimulation) serve(w http.ResponseWriter, q *http.Request) {
	if strings.HasSuffix(q.URL.Path, "/notify") {
		s.notify(w, q)
		return
	}
	time.Sleep(20 * time.Millisecond)
	h := http.Header{"Content-Type": []string{"application/json"}}
	code := 200
	var data any = map[string]bool{"ok": true}
	var wire []byte
	s.mu.Lock()
	now := time.Now()
	switch q.URL.Path {
	case "/api/me":
		list := []string{}
		if !s.start.IsZero() {
			for i := range s.games {
				list = append(list, strconv.Itoa(i))
			}
		}
		data = map[string]any{"user_id": "fixture-seat", "tournament_id": "fixture-room", "active_games": list}
	case "/api/tournaments/me/rules":
		data = map[string]any{"config": map[string]int{"M": s.games, "Rounds": 1, "PengTimeoutSec": 1, "ChiTimeoutSec": 1, "DiscardTimeoutSec": 3}}
	case "/api/tournaments/me/ready":
		if s.start.IsZero() {
			s.start = now
		}
	case "/api/tournaments/fixture-room":
		status := "registering"
		var games []string
		if !s.start.IsZero() {
			status = "running"
			for i := range s.games {
				games = append(games, strconv.Itoa(i))
			}
			if now.Sub(s.start) >= time.Duration(s.rounds*5+3)*time.Second {
				status = "finished"
			}
		}
		data = map[string]any{"kind": "test", "status": status, "config": map[string]int{"M": s.games, "PengTimeoutSec": 1}, "my_games": games}
	default:
		path := strings.Split(q.URL.Path, "/")
		if len(path) != 5 || path[2] != "games" {
			code = 404
			break
		}
		id := path[3]
		win := budgetWindowAt(s.start, now, s.rounds)
		done := s.accepted[id][win.index]
		isDraw := win.label == "draw" || win.label == "dealer_opening"
		tile := []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w"}[(win.index/3)%9]
		switch path[4] {
		case "action":
			var a struct{ Action, Tile string }
			err := json.NewDecoder(q.Body).Decode(&a)
			ok := err == nil && !done && win.label != "finished" && ((isDraw && a.Action == "discard" && a.Tile == tile) || (!isDraw && a.Action == "pass"))
			if ok {
				if s.accepted[id] == nil {
					s.accepted[id] = map[int]bool{}
				}
				s.accepted[id][win.index] = true
			} else {
				code = 409
				data = map[string]string{"code": "INVALID_ACTION"}
			}
			s.posts[id] = append(s.posts[id], budgetPost{now, win.index, ok})
		case "state":
			s.stateGets++
			if win.label == "finished" {
				data = map[string]any{"finished": true, "seq": win.seq}
			} else {
				p := win.label
				if isDraw {
					p = "draw"
				}
				turn := 0
				drawn := tile
				if !isDraw || done {
					turn = 1
					drawn = ""
				}
				n := (win.index + 2) / 3
				river := make([]string, n)
				for j := range river {
					river[j] = "2b"
				}
				data = map[string]any{"seq": win.seq, "snapshot": map[string]any{"seat": 0, "turn": turn, "phase": p, "round_no": 1, "drawn_tile": drawn, "responding_seats": []int{0}, "wall_remaining": 100 - n, "discards": [][]string{{}, river, {}, {}}, "melds": [][]string{{}, {}, {}, {}}, "last_discard": "2b", "my_hand": []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b", "4b"}}}
			}
			b, _ := json.Marshal(data)
			tag := fmt.Sprintf("W/\"%x\"", sha256.Sum256(b))
			h.Set("ETag", tag)
			if q.Header.Get("If-None-Match") == tag {
				code = 304
				s.hits++
			} else {
				var buf bytes.Buffer
				z := gzip.NewWriter(&buf)
				_, _ = z.Write(b)
				_ = z.Close()
				wire = buf.Bytes()
				s.bytes += len(wire)
				h.Set("Content-Encoding", "gzip")
			}
		default:
			code = 404
		}
	}
	s.mu.Unlock()
	time.Sleep(20 * time.Millisecond)
	for k, v := range h {
		w.Header()[k] = v
	}
	w.WriteHeader(code)
	if code == 304 {
		return
	}
	if wire != nil {
		_, _ = w.Write(wire)
	} else {
		_ = json.NewEncoder(w).Encode(data)
	}
}

// Opt-in; running ordinary unit tests never starts a timed measurement.
func TestMeasureWindowBudget(t *testing.T) {
	dir := os.Getenv("HACHIMITSU_BUDGET_DIR")
	if dir == "" {
		t.Skip("set HACHIMITSU_BUDGET_DIR for an isolated local measurement")
	}
	m, e := strconv.Atoi(os.Getenv("HACHIMITSU_BUDGET_TABLES"))
	if e != nil || (m != 1 && m != 10) {
		t.Fatal("tables must be 1 or 10")
	}
	n, e := strconv.Atoi(os.Getenv("HACHIMITSU_BUDGET_CYCLES"))
	if e != nil || n < 1 || n > 30 {
		t.Fatal("cycles must be 1..30")
	}
	mode := os.Getenv("HACHIMITSU_BUDGET_CACHE")
	if mode != "off" && mode != "etag" {
		t.Fatal("choose cache off or etag")
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 0 {
		t.Fatal("measurement requires a new directory")
	}
	s := &budgetSimulation{games: m, rounds: n, posts: map[string][]budgetPost{}, accepted: map[string]map[int]bool{}}
	r := testRunner(t, s.serve)
	// The very same fixture also builds over the archived pre-ETag baseline.
	if configurable, ok := any(r).(interface{ SetStateCache(string) error }); ok {
		if err := configurable.SetStateCache(mode); err != nil {
			t.Fatal(err)
		}
	} else if mode != "off" {
		t.Fatal("baseline does not support ETag")
	}
	if err := r.SetPollMode("adaptive"); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Duration(n*5+15)*time.Second)
	defer cancel()
	ctx, read := captureTrace(t, ctx, dir)
	if err := r.Run(ctx, "test-room"); err != nil {
		t.Fatal(err)
	}
	evs := read()
	s.mu.Lock()
	defer s.mu.Unlock()
	csvFile, err := os.OpenFile(filepath.Join(dir, "opportunities.csv"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	cw := csv.NewWriter(csvFile)
	_ = cw.Write([]string{"table", "window", "phase", "outcome", "snapshot_remaining_ms", "compute_to_accept_ms", "compute_full_rtt_ms", "open_to_accept_ms"})
	gates := []time.Time{}
	missed, bad, dropped := 0, 0, 0
	for _, ev := range evs {
		if ev.Kind == "gate" && ev.Outcome == "ok" {
			gates = append(gates, ev.At)
		}
		if ev.Kind == "end" {
			dropped += int(ev.Dropped)
		}
	}
	sort.Slice(gates, func(i, j int) bool { return gates[i].Before(gates[j]) })
	peak, lo := 0, 0
	for i, at := range gates {
		for !gates[lo].After(at.Add(-time.Second)) {
			lo++
		}
		peak = max(peak, i-lo+1)
	}
	num := func(v float64) string { return strconv.FormatFloat(v, 'f', 3, 64) }
	for table := range m {
		id := strconv.Itoa(table)
		tag := timing.GameTag(id)
		for _, p := range s.posts[id] {
			if !p.ok {
				bad++
			}
		}
		for index := 0; index <= 3*n; index++ {
			offset := time.Duration(index/3)*5*time.Second + []time.Duration{0, 3 * time.Second, 4 * time.Second}[index%3]
			win := budgetWindowAt(s.start, s.start.Add(offset), n)
			row := []string{id, strconv.Itoa(index), win.label, "missing", "", "", "", ""}
			phase := win.label
			if phase == "dealer_opening" {
				phase = "draw"
			}
			var observed time.Time
			for _, ev := range evs {
				if ev.Game != tag || ev.Seq != int64(win.seq) || ev.Phase != phase || ev.Kind != "observe" || ev.Outcome != "eligible" {
					continue
				}
				if observed.IsZero() || ev.At.Before(observed) {
					observed = ev.At
				}
			}
			matches := 0
			for _, ev := range evs {
				if ev.Game != tag || ev.Kind != "action" || ev.Seq != int64(win.seq) || ev.Phase != phase || ev.Outcome != "ok" {
					continue
				}
				for _, p := range s.posts[id] {
					if p.window != index || !p.ok || p.at.Before(ev.SubmittedAt) || p.at.After(ev.At) || observed.IsZero() || observed.Before(win.open) || observed.After(ev.SubmittedAt) {
						continue
					}
					matches++
					a, b, c := budgetSpare(win.deadline, observed, ev.SubmittedAt, p.at, ev.At)
					row[3], row[4], row[5], row[6], row[7] = "ok", num(a), num(b), num(c), num(budgetMS(p.at.Sub(win.open)))
				}
			}
			if matches != 1 {
				missed++
				row[3] = "unmatched"
				for i := 4; i < len(row); i++ {
					row[i] = ""
				}
			}
			if err := cw.Write(row); err != nil {
				t.Fatal(err)
			}
		}
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		t.Fatal(err)
	}
	if err := csvFile.Close(); err != nil {
		t.Fatal(err)
	}
	meta := map[string]any{"tables": m, "cycles": n, "cache": mode, "network_rtt_ms": 40, "state_http_reads": s.stateGets, "state_body_bytes": s.bytes, "state_304": s.hits, "peak_state_admissions_in_1s": peak, "expected": m * (3*n + 1), "unmatched": missed, "rejected_or_duplicate": bad, "trace_dropped": dropped}
	f, err := os.OpenFile(filepath.Join(dir, "local.json"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	encErr := json.NewEncoder(f).Encode(meta)
	closeErr := f.Close()
	if encErr != nil || closeErr != nil {
		t.Fatal(encErr, closeErr)
	}
	t.Logf("%v", meta)
	if missed+bad+dropped != 0 || peak > 15 {
		t.Fatal("local correctness/pace gate failed; retained evidence")
	}
}
