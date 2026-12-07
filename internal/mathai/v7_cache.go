package mathai

import "sync"

// All entries share one immutable root view, belief and policy. Two different
// discard orders can reach exactly the same hand, open count, chi quota and wall.
type valueKey struct {
	hand            Counts
	open, chi, wall int
}
type decisionCache struct {
	v0, v1 map[valueKey]float64
}

var valueCaches = sync.Pool{New: func() any {
	return &decisionCache{v0: make(map[valueKey]float64, 256), v1: make(map[valueKey]float64, 64)}
}}

func (c *decisionCache) release() {
	clear(c.v0)
	clear(c.v1)
	valueCaches.Put(c)
}
