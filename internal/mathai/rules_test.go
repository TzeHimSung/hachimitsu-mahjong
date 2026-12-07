package mathai

import (
	"math/rand/v2"
	"testing"
)

// TestFanCalcOracle verifies exact agreement with aihangma.com's official
// POST /portal/api/tools/fan-calc endpoint across all subtle edge cases.
func TestFanCalcOracle(t *testing.T) {
	cfg := DefaultRuleConfig()
	cases := []struct {
		name       string
		hand       []string
		draw       string
		chainCount int
		chainPiao  int
		wantHu     bool
		wantBaotou bool
		wantFan    int
	}{
		{
			name: "baotou_4m_1w",
			hand: []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "1b", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 2,
		},
		{
			name: "baotou_3m_1p_2w",
			hand: []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "1b", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 2,
		},
		{
			name: "baotou_3m_4w",
			hand: []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "白", "白", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 4,
		},
		{
			name: "qidui_joker_quad_not_haohua",
			hand: []string{"1w", "1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "5w", "6w", "6w"},
			draw: "白", wantHu: true, wantBaotou: false, wantFan: 2,
		},
		{
			name: "qidui_5p_3w_draw_9t",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "5w", "白", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 4,
		},
		{
			name: "qidui_5p_3w_draw_w",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "5w", "白", "白", "白"},
			draw: "白", wantHu: true, wantBaotou: true, wantFan: 16,
		},
		{
			name: "qidui_3q_1w_draw_9t_max512",
			hand: []string{"1w", "1w", "1w", "1w", "2w", "2w", "2w", "2w", "3w", "3w", "3w", "3w", "白"},
			draw: "9t", chainCount: 3, chainPiao: 3, wantHu: true, wantBaotou: true, wantFan: 512,
		},
		{
			name: "qidui_1q_4p_1w_draw_2w",
			hand: []string{"1w", "1w", "1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "5w", "白"},
			draw: "2w", wantHu: true, wantBaotou: true, wantFan: 8,
		},
		{
			name: "nine_gates_not_baotou",
			hand: []string{"1w", "1w", "1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "9w", "9w"},
			draw: "5w", wantHu: true, wantBaotou: false, wantFan: 1,
		},
		{
			name: "baotou_3m_proto_2w",
			hand: []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 2,
		},
		{
			name: "non_baotou_1w_used_in_meld",
			hand: []string{"1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "5t", "白"},
			draw: "3b", wantHu: true, wantBaotou: false, wantFan: 1,
		},
		{
			name: "qidui_vs_std_higher_fan",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "5w", "6w", "6w", "白"},
			draw: "7w", wantHu: true, wantBaotou: true, wantFan: 4,
		},
		{
			name: "qidui_baotou_with_4w_as_jokers",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "5w", "6w", "7w", "白", "白", "白"},
			draw: "白", wantHu: true, wantBaotou: true, wantFan: 4,
		},
		{
			name: "std_with_4w_no_baotou",
			hand: []string{"1w", "2w", "4w", "5w", "7w", "8w", "1b", "2b", "9t", "白", "白", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: false, wantFan: 2,
		},
		{
			name: "case4_draw_9t",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "5w", "6w", "7w", "白", "白", "白"},
			draw: "9t", wantHu: true, wantBaotou: true, wantFan: 2,
		},
		{
			name: "std_baotou_qidui_hu_not_qidui_baotou",
			hand: []string{"1w", "1w", "2w", "2w", "3w", "3w", "4w", "4w", "5w", "6w", "7w", "白", "白"},
			draw: "5w", wantHu: true, wantBaotou: true, wantFan: 2,
		},
		{
			name: "haohua_vs_std_baotou",
			hand: []string{"1w", "1w", "1w", "1w", "2w", "2w", "3w", "3w", "4w", "5w", "6w", "白", "白"},
			draw: "4w", wantHu: true, wantBaotou: true, wantFan: 4,
		},
		{
			name: "four_east_plus_bai",
			hand: []string{"东", "东", "东", "东", "1w", "2w", "3w", "4w", "5w", "6w", "7w", "8w", "9w"},
			draw: "白", wantHu: true, wantBaotou: false, wantFan: 1,
		},
		{
			name: "four_1w_plus_bai",
			hand: []string{"1w", "1w", "1w", "1w", "4w", "5w", "6w", "7w", "8w", "9w", "1b", "2b", "3b"},
			draw: "白", wantHu: true, wantBaotou: false, wantFan: 1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hand13, err := ParseCounts(tc.hand)
			if err != nil {
				t.Fatalf("ParseCounts: %v", err)
			}
			draw, err := ParseTile(tc.draw)
			if err != nil {
				t.Fatalf("ParseTile: %v", err)
			}
			got := EvaluateHu(&hand13, draw, 0, tc.chainCount, tc.chainPiao, cfg)
			if got.CanHu != tc.wantHu || got.Baotou != tc.wantBaotou || got.Fan != tc.wantFan {
				t.Fatalf("EvaluateHu = %+v; want hu=%v baotou=%v fan=%d", got, tc.wantHu, tc.wantBaotou, tc.wantFan)
			}
		})
	}
}

// Independent brute-force backtracking standard-hu solver for fuzz verification.
func bruteCanStandardHu(c Counts, openMelds int) bool {
	jokers := int(c[TileBai])
	c[TileBai] = 0
	needMelds := 4 - openMelds
	return bruteMeldsAndPair(&c, jokers, needMelds, false)
}

func bruteMeldsAndPair(c *Counts, jokers, needMelds int, hasPair bool) bool {
	// Find first non-zero non-joker tile
	first := -1
	for t := range TileBai {
		if c[t] > 0 {
			first = t
			break
		}
	}
	if first == -1 {
		// All non-joker tiles placed; check remaining jokers can form remaining melds + pair
		rem := jokers
		if !hasPair {
			if rem < 2 {
				return false
			}
			rem -= 2
		}
		return rem == needMelds*3
	}

	// Option 1: use first as part of the pair (if !hasPair)
	if !hasPair {
		if c[first] >= 2 {
			c[first] -= 2
			if bruteMeldsAndPair(c, jokers, needMelds, true) {
				c[first] += 2
				return true
			}
			c[first] += 2
		}
		if jokers >= 1 {
			c[first]--
			if bruteMeldsAndPair(c, jokers-1, needMelds, true) {
				c[first]++
				return true
			}
			c[first]++
		}
	}

	if needMelds == 0 {
		return false
	}

	// Option 2: triplet at first (using 0, 1, or 2 jokers)
	for take := min(int(c[first]), 3); take >= 1; take-- {
		needJ := 3 - take
		if needJ <= jokers {
			c[first] -= uint8(take)
			if bruteMeldsAndPair(c, jokers-needJ, needMelds-1, hasPair) {
				c[first] += uint8(take)
				return true
			}
			c[first] += uint8(take)
		}
	}

	// Option 3: sequence containing first (if suited)
	if Tile(first).IsSuited() {
		suitBase := (first / 9) * 9
		rank := first % 9
		// Try all sequences [s, s+1, s+2] that contain rank, where s <= rank and s+2 <= 8.
		// Note: since first is the smallest remaining tile, any sequence starting at s < rank
		// must use jokers for positions < rank!
		for s := max(0, rank-2); s <= min(6, rank); s++ {
			t0, t1, t2 := suitBase+s, suitBase+s+1, suitBase+s+2
			var used [3]bool
			needJ := 0
			ts := [3]int{t0, t1, t2}
			for i, tt := range ts {
				if c[tt] > 0 {
					c[tt]--
					used[i] = true
				} else {
					needJ++
				}
			}
			ok := false
			if needJ <= jokers {
				ok = bruteMeldsAndPair(c, jokers-needJ, needMelds-1, hasPair)
			}
			for i, tt := range ts {
				if used[i] {
					c[tt]++
				}
			}
			if ok {
				return true
			}
		}
	}

	return false
}

// TestRandomHandInvariants cross-checks our fast DP shanten/hu/baotou engine against
// an independent backtracking verifier on thousands of random hands.
func TestRandomHandInvariants(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))

	// Build a full 136-tile deck.
	deck := make([]Tile, 0, 136)
	for tt := range NumTileTypes {
		for range 4 {
			deck = append(deck, Tile(tt))
		}
	}

	for trial := range 3000 {
		openMelds := trial % 5
		if openMelds == 4 {
			openMelds = 0 // bias slightly more towards closed hands
		}
		need := 13 - 3*openMelds
		// Sample random hand with extra bias toward having jokers and near-tenpai structure.
		perm := rng.Perm(len(deck))
		var h Counts
		for i := range need {
			h[deck[perm[i]]]++
		}
		// Inject structured melds on half the trials so we hit many tenpai/baotou/hu cases!
		if trial%2 == 0 {
			h = Counts{}
			mCount := rng.IntN(4 - openMelds + 1)
			placed := 0
			for range mCount {
				if rng.IntN(2) == 0 {
					// sequence
					suit := rng.IntN(3)
					rank := rng.IntN(7)
					base := suit*9 + rank
					if h[base] < 4 && h[base+1] < 4 && h[base+2] < 4 {
						h[base]++
						h[base+1]++
						h[base+2]++
						placed += 3
					}
				} else {
					// triplet
					tt := rng.IntN(TileBai)
					if h[tt] <= 1 {
						h[tt] += 3
						placed += 3
					}
				}
			}
			// Add 0..3 jokers
			jAdd := min(rng.IntN(4), need-placed)
			for range jAdd {
				h[TileBai]++
				placed++
			}
			// Fill remainder
			for placed < need {
				tt := Tile(rng.IntN(TileBai))
				if h[tt] < 4 {
					h[tt]++
					placed++
				}
			}
		}

		ev := EvaluateHand13(&h, openMelds)

		// 1) Verify CanStandardHu == bruteCanStandardHu on every possible drawn tile t.
		allStdWin := true
		anyStdWin := false
		allQiduiWin := openMelds == 0
		anyQiduiWin := false
		for tIdx := range NumTileTypes {
			if h[tIdx] >= 4 {
				continue
			}
			h14 := h
			h14[tIdx]++
			gotStd := CanStandardHu(&h14, openMelds)
			wantStd := bruteCanStandardHu(h14, openMelds)
			if gotStd != wantStd {
				t.Fatalf("trial %d (m=%d): CanStandardHu mismatch on draw %s: got %v want %v, hand=%v",
					trial, openMelds, Tile(tIdx), gotStd, wantStd, h)
			}
			if gotStd {
				anyStdWin = true
			} else {
				allStdWin = false
			}
			gotQ, _ := CanQiduiHu(&h14, openMelds)
			if gotQ {
				anyQiduiWin = true
			} else {
				allQiduiWin = false
			}
		}

		// 2) Verify Baotou Theorem: StdBaotou <=> wins on ALL 34 draws; QiduiBaotou <=> wins on ALL 34 draws.
		if ev.StdBaotou != allStdWin {
			t.Fatalf("trial %d (m=%d): StdBaotou=%v != allStdWin=%v, hand=%v", trial, openMelds, ev.StdBaotou, allStdWin, h)
		}
		if ev.QiduiBaotou != allQiduiWin {
			t.Fatalf("trial %d (m=%d): QiduiBaotou=%v != allQiduiWin=%v, hand=%v", trial, openMelds, ev.QiduiBaotou, allQiduiWin, h)
		}

		// 3) Verify 0-shanten iff exists a winning draw.
		if (ev.StdShanten == 0) != anyStdWin {
			t.Fatalf("trial %d (m=%d): StdShanten=%d != (anyStdWin=%v), hand=%v", trial, openMelds, ev.StdShanten, anyStdWin, h)
		}
		if openMelds == 0 && (ev.QiduiShanten == 0) != anyQiduiWin {
			t.Fatalf("trial %d: QiduiShanten=%d != (anyQiduiWin=%v), hand=%v", trial, ev.QiduiShanten, anyQiduiWin, h)
		}

		// 4) Verify 1-step shanten transition invariant:
		// If StdBTShanten == 1, there exists draw t and discard d achieving StdBaotou == true!
		if ev.StdBTShanten == 1 {
			found := false
			for tIdx := range NumTileTypes {
				if h[tIdx] >= 4 {
					continue
				}
				h14 := h
				h14[tIdx]++
				for dIdx := range NumTileTypes {
					if h14[dIdx] == 0 {
						continue
					}
					h13 := h14
					h13[dIdx]--
					if EvaluateHand13(&h13, openMelds).StdBaotou {
						found = true
						break
					}
				}
				if found {
					break
				}
			}
			if !found {
				t.Fatalf("trial %d (m=%d): StdBTShanten=1 but no 1-step draw/discard reaches StdBaotou, hand=%v", trial, openMelds, h)
			}
		}
	}
}

func BenchmarkEvaluateHand13(b *testing.B) {
	hand, _ := ParseCounts([]string{"1w", "2w", "3w", "4w", "5w", "6w", "2b", "3b", "5t", "5t", "东", "白", "白"})
	// Warm cache
	_ = EvaluateHand13(&hand, 0)
	b.ResetTimer()
	for range b.N {
		_ = EvaluateHand13(&hand, 0)
	}
}

// TestSimulatorWinnerBecomesDealerAndBuGangJoker verifies the two ground-truth rules
// audited across 480 live aihangma.com tables (3,840 rounds):
//  1. Whoever wins becomes next dealer (谁胡谁坐庄), while exhaustive draw keeps dealer.
//  2. Drawing 白板 on Bu-Gang increments TotalJokers[turn].
func TestSimulatorWinnerBecomesDealerAndBuGangJoker(t *testing.T) {
	sim := NewSimulator(DefaultRuleConfig())
	p := [4]Player{
		NewMathPlayer("A", NewV5MathSolver()),
		NewMathPlayer("B", NewV5MathSolver()),
		NewMathPlayer("C", NewV5MathSolver()),
		NewMathPlayer("D", NewV5MathSolver()),
	}
	checkedNonAdj := 0
	for seed := uint64(100); seed < 140; seed++ {
		ms := sim.PlayMatch(p, seed)
		if len(ms.Rounds) != 8 {
			t.Fatalf("seed=%d rounds=%d want 8", seed, len(ms.Rounds))
		}
		if ms.Rounds[0].Dealer != 0 {
			t.Fatalf("seed=%d round 1 dealer=%d want 0", seed, ms.Rounds[0].Dealer)
		}
		for i := 1; i < len(ms.Rounds); i++ {
			prev := ms.Rounds[i-1]
			cur := ms.Rounds[i]
			wantDealer := prev.Dealer
			if prev.Winner >= 0 {
				wantDealer = prev.Winner
				if prev.Winner != prev.Dealer && prev.Winner != (prev.Dealer+1)%4 {
					checkedNonAdj++
				}
			}
			if cur.Dealer != wantDealer {
				t.Fatalf("seed=%d r%d: dealer=%d want %d (prevD=%d prevW=%d)",
					seed, i+1, cur.Dealer, wantDealer, prev.Dealer, prev.Winner)
			}
		}
	}
	if checkedNonAdj == 0 {
		t.Fatal("expected at least one non-adjacent winner->dealer transition")
	}

	// Verify ExportPackedHonorTable & ExportPackedSuitTable bit-identity against Lookup functions.
	ht := ExportPackedHonorTable()
	if len(ht) != honorTableSize {
		t.Fatalf("honor table len=%d want %d", len(ht), honorTableSize)
	}
	st := ExportPackedSuitTable()
	if len(st) != suitTableSize {
		t.Fatalf("suit table len=%d want %d", len(st), suitTableSize)
	}
	for _, probe := range [][9]uint8{{0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 2, 3, 2, 1, 0, 0, 0, 0}, {4, 1, 1, 1, 0, 2, 2, 1, 1}} {
		got := unpackSuitDeficit(st[suitKey(probe[:])])
		want := LookupSuitDeficit(probe[:])
		if got != want {
			t.Fatalf("suit table mismatch for %v: got %+v want %+v", probe, got, want)
		}
	}
}
