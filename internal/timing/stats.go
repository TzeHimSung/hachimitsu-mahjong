package timing

import (
	"fmt"
	"io"
	"math/bits"
	"slices"
	"sort"
	"strings"
)

// Logarithmic buckets retain exact small timings and up to 1.6% tail resolution.
type Stats struct {
	N, Max int64
	bins   map[int64]int64
}

func (s *Stats) Add(us int64) {
	if us < 0 {
		return
	}
	if s.bins == nil {
		s.bins = map[int64]int64{}
	}
	shift := max(0, bits.Len64(uint64(us))-7)
	upper := us | (int64(1)<<shift - 1)
	s.bins[upper]++
	s.Max = max(s.Max, us)
	s.N++
}
func (s *Stats) Quantile(pct int64) int64 {
	keys := make([]int64, 0, len(s.bins))
	for k := range s.bins {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	need := (s.N*pct + 99) / 100
	for _, k := range keys {
		need -= s.bins[k]
		if need <= 0 {
			return min(k, s.Max)
		}
	}
	return 0
}

type Group struct{ Kind, Op, Outcome string }
type Row struct {
	N      int64
	Stages map[string]*Stats
}
type Summary map[Group]*Row

func (s Summary) Add(e Event) {
	if len(e.US) == 0 && e.Kind != "http" && e.Kind != "action" {
		return
	}
	k := Group{e.Kind, e.Op, e.Outcome}
	r := s[k]
	if r == nil {
		r = &Row{Stages: map[string]*Stats{}}
		s[k] = r
	}
	r.N++
	for stage, us := range e.US {
		if us < 0 {
			continue
		}
		v := r.Stages[stage]
		if v == nil {
			v = &Stats{}
			r.Stages[stage] = v
		}
		v.Add(us)
	}
}
func (s Summary) Write(w io.Writer) {
	keys := make([]Group, 0, len(s))
	for k := range s {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := keys[i], keys[j]
		if a.Kind != b.Kind {
			return a.Kind < b.Kind
		}
		if a.Op != b.Op {
			return a.Op < b.Op
		}
		return a.Outcome < b.Outcome
	})
	fmt.Fprintln(w, "kind/op outcome count | stage:n p50/p95/p99/max (ms; approximate percentiles)")
	for _, k := range keys {
		row := s[k]
		names := make([]string, 0, len(row.Stages))
		for n := range row.Stages {
			names = append(names, n)
		}
		slices.Sort(names)
		var line strings.Builder
		fmt.Fprintf(&line, "%s/%s %s %d", k.Kind, k.Op, k.Outcome, row.N)
		for _, n := range names {
			v := row.Stages[n]
			p99 := "-"
			if v.N >= 100 {
				p99 = fmt.Sprintf("%.3f", float64(v.Quantile(99))/1000)
			}
			fmt.Fprintf(&line, " | %s:%d %.3f/%.3f/%s/%.3f", n, v.N, float64(v.Quantile(50))/1000, float64(v.Quantile(95))/1000, p99, float64(v.Max)/1000)
		}
		fmt.Fprintln(w, line.String())
	}
}
