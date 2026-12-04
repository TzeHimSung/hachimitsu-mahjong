// Package mathai implements a pure-mathematical (zero-ML) AI and exact rule
// engine for Hangzhou Mahjong (aihangma.com ruleset).
package mathai

import (
	"fmt"
)

const (
	NumTileTypes = 34
	TileWan1     = 0  // 0..8: 1w..9w
	TileBing1    = 9  // 9..17: 1b..9b
	TileTiao1    = 18 // 18..26: 1t..9t
	TileEast     = 27
	TileSouth    = 28
	TileWest     = 29
	TileNorth    = 30
	TileZhong    = 31
	TileFa       = 32
	TileBai      = 33 // 白板 = 财神 (wild card / joker)

	DeadWallTiles = 20 // Last 10 stacks (20 tiles) are never drawn and no gang is allowed.
	MaxChiMelds   = 2  // Maximum number of chi melds per hand.
)

// Tile represents one of the 34 distinct mahjong tile types (0..33), or -1 if invalid.
type Tile int8

const NoTile Tile = -1

var tileNames = [NumTileTypes]string{
	"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w",
	"1b", "2b", "3b", "4b", "5b", "6b", "7b", "8b", "9b",
	"1t", "2t", "3t", "4t", "5t", "6t", "7t", "8t", "9t",
	"东", "南", "西", "北", "中", "发", "白",
}

var nameToTile map[string]Tile

func init() {
	nameToTile = make(map[string]Tile, NumTileTypes)
	for i, name := range tileNames {
		nameToTile[name] = Tile(i)
	}
}

// ParseTile converts a protocol tile string ("1w".."9t", "东".."白") to a Tile.
func ParseTile(s string) (Tile, error) {
	if t, ok := nameToTile[s]; ok {
		return t, nil
	}
	return NoTile, fmt.Errorf("unknown tile %q", s)
}

// String returns the canonical wire name for t.
func (t Tile) String() string {
	if t < 0 || int(t) >= NumTileTypes {
		return "?"
	}
	return tileNames[t]
}

// IsJoker reports whether t is 白板 (财神).
func (t Tile) IsJoker() bool { return t == TileBai }

// IsSuited reports whether t is a numbered suit tile (Wan/Bing/Tiao).
func (t Tile) IsSuited() bool { return t >= 0 && t < TileEast }

// Suit returns 0 for Wan, 1 for Bing, 2 for Tiao, 3 for Honors.
func (t Tile) Suit() int {
	if t < 9 {
		return 0
	}
	if t < 18 {
		return 1
	}
	if t < 27 {
		return 2
	}
	return 3
}

// Rank returns 0..8 for suited tiles (representing 1..9), or 0..6 for honors.
func (t Tile) Rank() int {
	if t < 27 {
		return int(t) % 9
	}
	return int(t) - 27
}

// Counts holds the count (0..4) of each of the 34 tile types.
type Counts [NumTileTypes]uint8

// Total returns the total number of tiles in c.
func (c *Counts) Total() int {
	n := 0
	for i := range NumTileTypes {
		n += int(c[i])
	}
	return n
}

// ParseCounts parses a slice of tile strings into Counts.
func ParseCounts(tiles []string) (Counts, error) {
	var c Counts
	for _, s := range tiles {
		t, err := ParseTile(s)
		if err != nil {
			return Counts{}, err
		}
		if c[t] >= 4 {
			return Counts{}, fmt.Errorf("more than 4 copies of %s", s)
		}
		c[t]++
	}
	return c, nil
}

// MeldKind identifies an open or concealed meld.
type MeldKind uint8

const (
	MeldChi MeldKind = iota + 1
	MeldPeng
	MeldMingGang
	MeldAnGang
	MeldBuGang
)

func (k MeldKind) String() string {
	switch k {
	case MeldChi:
		return "chi"
	case MeldPeng:
		return "peng"
	case MeldMingGang:
		return "ming_gang"
	case MeldAnGang:
		return "an_gang"
	case MeldBuGang:
		return "bu_gang"
	default:
		return "unknown"
	}
}

// IsGang reports whether the meld is any kind of kong.
func (k MeldKind) IsGang() bool {
	return k == MeldMingGang || k == MeldAnGang || k == MeldBuGang
}

// Meld represents a declared meld on the table.
type Meld struct {
	Kind     MeldKind
	Tiles    [4]Tile // 3 tiles for chi/peng, 4 tiles for gang
	Len      uint8   // 3 or 4
	FromSeat int8    // seat that supplied the claimed tile, or own seat for an_gang/bu_gang
}

// ActionKind enumerates all legal player actions in Hangzhou Mahjong.
type ActionKind uint8

const (
	ActPass ActionKind = iota
	ActDiscard
	ActHu
	ActPeng
	ActChi
	ActAnGang
	ActBuGang
	ActMingGang
)

func (a ActionKind) String() string {
	switch a {
	case ActPass:
		return "pass"
	case ActDiscard:
		return "discard"
	case ActHu:
		return "hu"
	case ActPeng:
		return "peng"
	case ActChi:
		return "chi"
	case ActAnGang, ActBuGang, ActMingGang:
		return "gang"
	default:
		return "unknown"
	}
}

// Action is a concrete decision made by a player.
type Action struct {
	Kind     ActionKind
	Tile     Tile    // discarded tile, gang tile, or claimed tile
	ChiTiles [2]Tile // exact two tiles from hand used for ActChi
}

// RuleConfig captures the configurable match parameters from /api/tournaments/me/rules.
type RuleConfig struct {
	BaseScore   int
	Rounds      int
	YouCaiBiKao bool // If true, cannot win plain pinghu when holding >=1 joker (must baotou, chain>0, or qidui).
}

// DefaultRuleConfig returns the standard aihangma.com free-match config.
func DefaultRuleConfig() RuleConfig {
	return RuleConfig{
		BaseScore:   1,
		Rounds:      8,
		YouCaiBiKao: false,
	}
}
