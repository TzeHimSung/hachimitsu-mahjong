package timingreport

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"os"
	"sort"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

// Decode only fields that establish public event order. Tiles, hands, player
// identities, raw URLs and server timestamps are neither decoded nor reported.
type wireEvent struct {
	Seq  *int64 `json:"seq"`
	Type string `json:"type"`
	Seat *int   `json:"seat"`
	Data struct {
		Kind string `json:"kind"`
		Draw *bool  `json:"draw"`
	} `json:"data"`
}
type replayBlock struct {
	Round  *int        `json:"round_no"`
	Events []wireEvent `json:"events"`
}
type replayDocument struct {
	ID     string        `json:"game_id"`
	Tag    string        `json:"game_tag"`
	Blocks []replayBlock `json:"blocks"`
	Rounds []struct {
		Round *int `json:"round_no"`
	} `json:"rounds"`
}
type window struct {
	round        *roundIndex
	seq          int64
	seat         int
	auto, unsafe bool
	draw         *serverDraw
}
type serverDraw struct {
	round             *roundIndex
	seq               int64
	seat              int
	previous, discard *window
}
type serverPass struct {
	round *roundIndex
	seq   int64
	seat  int
	w     *window
}
type mark struct {
	index, segment, turn, responseInterval int
	w                                      *window
}
type roundIndex struct {
	no, index, segment, turn, responseInterval int
	last                                       int64
	invalid                                    bool
	at                                         map[int64]mark
	windows                                    []*window
	current                                    *window
	draw                                       *serverDraw
}
type replayIndex struct {
	game                                                                           string
	rounds                                                                         map[int]*roundIndex
	passes                                                                         []*serverPass
	drawEvents                                                                     []*serverDraw
	auto, responseTimers, drawn, draws, won, claims, gaps, unknown, unanchoredAuto int
}

func validTag(s string) bool {
	if len(s) != 32 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func loadReplay(path string) (*replayIndex, error) {
	if path == "" {
		return nil, nil
	}
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, errors.New("cannot open replay")
	}
	defer f.Close()
	var doc replayDocument
	dec := json.NewDecoder(f)
	if dec.Decode(&doc) != nil || dec.Decode(new(json.RawMessage)) != io.EOF || doc.Blocks == nil {
		return nil, errors.New("invalid replay document or missing event blocks")
	}
	tag := doc.Tag
	if doc.ID != "" {
		hash := timing.GameTag(doc.ID)
		if tag != "" && tag != hash {
			return nil, errors.New("inconsistent replay game identity")
		}
		tag = hash
	}
	if !validTag(tag) {
		return nil, errors.New("missing or invalid replay game identity")
	}
	rp := &replayIndex{game: tag, rounds: map[int]*roundIndex{}}
	declared := map[int]bool{}
	for _, round := range doc.Rounds {
		if round.Round != nil {
			declared[*round.Round] = true
		}
	}
	for _, b := range doc.Blocks {
		if b.Round != nil {
			declared[*b.Round] = true
		}
	}
	started := false
	for _, b := range doc.Blocks {
		n := -1
		if b.Round != nil {
			n = *b.Round
		} else if len(declared) == 1 {
			for k := range declared {
				n = k
			}
		}
		if n < 0 || b.Events == nil {
			return nil, errors.New("replay block lacks events or an unambiguous round number")
		}
		r := rp.rounds[n]
		if r == nil {
			r = &roundIndex{no: n, at: map[int64]mark{}}
			rp.rounds[n] = r
		}
		for _, ev := range b.Events {
			// The dealer is dealt a playable hand before event 1; its snapshot
			// legitimately has cursor 0 without a preceding tile_drawn event.
			if !started && n == 1 && ev.Seq != nil && *ev.Seq == 1 && ev.Type == "tile_discarded" && ev.Seat != nil && validSeat(*ev.Seat) {
				r.at[0] = mark{}
			}
			started = true
			rp.add(r, ev)
		}
	}
	return rp, nil
}

func (rp *replayIndex) add(r *roundIndex, ev wireEvent) {
	seat := -1
	if ev.Seat != nil {
		seat = *ev.Seat
	}
	seq := int64(-1)
	if ev.Seq != nil {
		seq = *ev.Seq
	}
	if seq < 0 || ev.Type == "" || (r.index != 0 && r.last >= seq) {
		r.invalid = true
	}
	if r.index != 0 && r.last >= 0 && seq > r.last && seq-r.last > 1 {
		rp.gaps++
		r.segment++
	}
	r.last = seq
	r.index++
	switch ev.Type {
	case "tile_discarded":
		w := &window{round: r, seq: seq, seat: seat}
		if d := r.draw; d != nil && validSeat(seat) && d.seat == seat && d.discard == nil {
			w.draw, d.discard = d, w
		}
		r.draw = nil
		r.windows = append(r.windows, w)
		r.current = w
	case "pass":
		rp.passes = append(rp.passes, &serverPass{r, seq, seat, r.current})
	case "timeout":
		switch ev.Data.Kind {
		case "discard":
			// The only unambiguous evidence is an adjacent discard by this seat.
			// A late timer after another draw or win is not proof against the last discard.
			if w := r.current; w != nil && validSeat(seat) && w.seat == seat && seq > w.seq && seq-w.seq == 1 && !r.invalid {
				w.auto = true
				rp.auto++
			} else {
				rp.unanchoredAuto++
			}
		case "response":
			rp.responseTimers++
			r.responseInterval++
		default:
			rp.unknown++
			r.segment++
			if r.current != nil {
				r.current.unsafe = true
			}
		}
	case "tile_drawn":
		rp.draws++
		r.draw = &serverDraw{round: r, seq: seq, seat: seat, previous: r.current}
		rp.drawEvents = append(rp.drawEvents, r.draw)
		r.current = nil
		r.turn++
	case "chi", "peng", "gang", "hu":
		rp.claims++
		r.draw = nil
		r.current = nil
		r.turn++
	case "round_ended":
		r.draw = nil
		if ev.Data.Draw != nil {
			if *ev.Data.Draw {
				rp.drawn++
			} else {
				rp.won++
			}
		}
		r.current = nil
		r.turn++
	case "game_started", "round_started", "game_ended":
		r.draw = nil
		r.current = nil
		r.turn++
	default:
		// Do not carry a response window through an event whose semantics are unknown.
		rp.unknown++
		r.draw = nil
		r.segment++
		r.current = nil
		r.turn++
	}
	r.at[seq] = mark{r.index, r.segment, r.turn, r.responseInterval, r.current}
}

func (r *roundIndex) continuous(from, to int64) bool {
	a, ok := r.at[from]
	b, ok2 := r.at[to]
	return !r.invalid && ok && ok2 && from <= to && a.index <= b.index && a.segment == b.segment
}

// A base snapshot can only authorize the first subsequent discard, in the same
// turn and by the recorded seat. Never search ahead for a matching tile or seat.
func (r *roundIndex) nextDiscard(base int64, seat int) *window {
	if r.invalid {
		return nil
	}
	i := sort.Search(len(r.windows), func(i int) bool { return r.windows[i].seq > base })
	if i == len(r.windows) {
		return nil
	}
	w := r.windows[i]
	if w.seat != seat || !r.continuous(base, w.seq) || r.at[base].turn != r.at[w.seq].turn {
		return nil
	}
	return w
}
