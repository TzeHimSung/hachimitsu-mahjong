package rlenv

import (
	"sync"
	"sync/atomic"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/benchpreset"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

// Seat controller slots. Slots < NativeSlotStart require neural inference in Python;
// slots >= NativeSlotStart execute directly inside Go worker goroutines.
const (
	SlotLearner     int32 = 0
	SlotV8Student   int32 = 1 // V1: Stage-1 V8 neural student | V2/V3: Frozen prior champion (RL v1 / RL v2)
	SlotHistA       int32 = 2
	SlotHistB       int32 = 3
	SlotSelfEMA     int32 = 4 // Deterministic latest EMA self-play opponent (zero slow-T=1.0 distortion)
	SlotLiveTop     int32 = 5 // V2: LiveTopBC | V3/V4: LiveApexFanBC | V5: LiveSpecA (cycling)
	SlotLiveCtrl    int32 = 6 // V3/V4: LiveApexCtrlBC | V5/V6: LiveSpecB
	SlotLiveC       int32 = 7 // V5/V6: LiveSpecC
	SlotFrozenV51   int32 = 8 // V6: Frozen RL v5.1 incumbent (Schema v3)
	SlotFrozenV4    int32 = 9 // V6: Frozen RL v4 incumbent (Schema v3)
	NativeSlotStart int32 = 10

	SlotNativeV8      int32 = 10
	SlotNativeV7      int32 = 11
	SlotNativeShiye   int32 = 12
	SlotNativeYoumiya int32 = 13
	SlotNativeAAA     int32 = 14
	SlotNativeStdEV   int32 = 15
	SlotNativeGreedy  int32 = 16

	MaxRoundEventsPerStep = 8
)

// EnvTableConfig assigns each of the 4 seats in one parallel match to a policy slot
// and tracks a category tag (0=selfplay_ema, 1=hist, 2=v8student, 3=real_v8, 4=archetypes).
type EnvTableConfig struct {
	Seats    [4]int32
	Category int32
}

// DefaultLeagueConfig builds the 100%-deterministic-opponent 44/18/12/16/10 league mix
// with even block sizes so every 2v2 category forms exact (2k, 2k+1) antithetic duplicate pairs:
//   - 44% 2v2 vs latest deterministic actor_ema (pure self-play without stochastic opponent lag)
//   - 18% 2v2 vs deterministic PFSP historical snapshots
//   - 12% 2v2 vs deterministic Stage-1 V8 neural student
//   - 16% 2v2 vs exact native Go V8 solver
//   - 10% 1v3 vs native live archetypes (4-seat rotated duplicate blocks)
func DefaultLeagueConfig(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nSelf := int(float64(numEnvs)*0.44) &^ 1
	nHist := int(float64(numEnvs)*0.18) &^ 1
	nStu := int(float64(numEnvs)*0.12) &^ 1
	nV8 := max(2, int(float64(numEnvs)*0.16)&^1)
	if numEnvs < 10 {
		nV8 = 0
	}
	if nSelf+nHist+nStu+nV8 > numEnvs {
		nV8 = max(0, (numEnvs-nSelf-nHist-nStu)&^1)
	}

	archetypes := [][3]int32{
		{SlotNativeShiye, SlotNativeYoumiya, SlotNativeAAA},
		{SlotNativeV7, SlotNativeShiye, SlotNativeAAA},
		{SlotNativeYoumiya, SlotNativeStdEV, SlotNativeGreedy},
		{SlotNativeAAA, SlotNativeShiye, SlotNativeStdEV},
	}

	for i := range numEnvs {
		switch {
		case i < nSelf:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotSelfEMA, SlotLearner, SlotSelfEMA}, Category: 0}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotSelfEMA, SlotLearner, SlotSelfEMA, SlotLearner}, Category: 0}
			}
		case i < nSelf+nHist:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistA, SlotLearner, SlotHistB}, Category: 1}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistA, SlotLearner, SlotHistB, SlotLearner}, Category: 1}
			}
		case i < nSelf+nHist+nStu:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotV8Student, SlotLearner, SlotV8Student}, Category: 2}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotV8Student, SlotLearner, SlotV8Student, SlotLearner}, Category: 2}
			}
		case i < nSelf+nHist+nStu+nV8:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotNativeV8, SlotLearner, SlotNativeV8}, Category: 3}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotNativeV8, SlotLearner, SlotNativeV8, SlotLearner}, Category: 3}
			}
		default:
			k := i - (nSelf + nHist + nStu + nV8)
			// Group into 4-seat rotated blocks so every 4 consecutive archetype envs
			// play the exact same archetype lineup from all 4 seat positions on duplicate seeds.
			op := archetypes[(k/4)%len(archetypes)]
			rot := k & 3
			var seats [4]int32
			seats[rot] = SlotLearner
			seats[(rot+1)&3] = op[0]
			seats[(rot+2)&3] = op[1]
			seats[(rot+3)&3] = op[2]
			cfgs[i] = EnvTableConfig{Seats: seats, Category: 4}
		}
	}
	return cfgs
}

// DefaultLeagueConfigV2 builds the RL v2 100%-deterministic-opponent league mix
// with antithetic (2k, 2k+1) duplicate pairs for all 2v2 categories and 4-seat
// rotated duplicate blocks for 1v3 mixed tables (placing slow native Go envs at
// high indices for optimal LPT dynamic work-stealing):
//   - 36% 2v2 vs latest deterministic actor_ema (Category 0: selfplay)
//   - 16% 2v2 vs deterministic PFSP historical snapshots (Category 1: hist)
//   - 14% 2v2 vs frozen RL v1 champion (SlotV8Student=1, Category 2: rl_v1)
//   - 16% 2v2 vs real 430-replay LiveTopBC opponent (SlotLiveTop=5, Category 5: live_top)
//   - 10% 2v2 vs exact native Go V8 solver (Category 3: real_v8)
//   -  8% 1v3 vs mixed live/native archetypes (Category 4: archetypes)
func DefaultLeagueConfigV2(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nSelf := int(float64(numEnvs)*0.36) &^ 1
	nHist := int(float64(numEnvs)*0.16) &^ 1
	nRLv1 := int(float64(numEnvs)*0.14) &^ 1
	nLive := int(float64(numEnvs)*0.16) &^ 1
	nV8 := max(2, int(float64(numEnvs)*0.10)&^1)
	if numEnvs < 12 {
		nV8 = 0
	}
	if nSelf+nHist+nRLv1+nLive+nV8 > numEnvs {
		nV8 = max(0, (numEnvs-nSelf-nHist-nRLv1-nLive)&^1)
	}

	archetypes := [][3]int32{
		{SlotLiveTop, SlotNativeShiye, SlotNativeAAA},
		{SlotLiveTop, SlotV8Student, SlotNativeYoumiya},
		{SlotNativeShiye, SlotNativeYoumiya, SlotNativeAAA},
		{SlotLiveTop, SlotNativeV7, SlotNativeAAA},
	}

	for i := range numEnvs {
		switch {
		case i < nSelf:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotSelfEMA, SlotLearner, SlotSelfEMA}, Category: 0}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotSelfEMA, SlotLearner, SlotSelfEMA, SlotLearner}, Category: 0}
			}
		case i < nSelf+nHist:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistA, SlotLearner, SlotHistB}, Category: 1}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistA, SlotLearner, SlotHistB, SlotLearner}, Category: 1}
			}
		case i < nSelf+nHist+nRLv1:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotV8Student, SlotLearner, SlotV8Student}, Category: 2}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotV8Student, SlotLearner, SlotV8Student, SlotLearner}, Category: 2}
			}
		case i < nSelf+nHist+nRLv1+nLive:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotLiveTop, SlotLearner, SlotLiveTop}, Category: 5}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLiveTop, SlotLearner, SlotLiveTop, SlotLearner}, Category: 5}
			}
		case i < nSelf+nHist+nRLv1+nLive+nV8:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotNativeV8, SlotLearner, SlotNativeV8}, Category: 3}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotNativeV8, SlotLearner, SlotNativeV8, SlotLearner}, Category: 3}
			}
		default:
			k := i - (nSelf + nHist + nRLv1 + nLive + nV8)
			op := archetypes[(k/4)%len(archetypes)]
			rot := k & 3
			var seats [4]int32
			seats[rot] = SlotLearner
			seats[(rot+1)&3] = op[0]
			seats[(rot+2)&3] = op[1]
			seats[(rot+3)&3] = op[2]
			cfgs[i] = EnvTableConfig{Seats: seats, Category: 4}
		}
	}
	return cfgs
}

// DefaultLeagueConfigV3 builds the RL v3 1v3-dominant (60% 1v3 + 40% 2v2)
// heterogeneous league fixing the 92%-2v2 live-train mismatch while keeping
// slow native-Go envs at high indices for optimal LPT dynamic work-stealing:
//   - 20% 2v2 vs latest deterministic actor_ema (Category 0: selfplay)
//   - 10% 2v2 vs deterministic PFSP historical snapshots (Category 1: hist)
//   - 28% 1v3 vs GPU top-live heterogeneous trios [LiveApexFan, LiveApexCtrl, SelfEMA/RLv2] (Category 6: live_1v3_top)
//   - 10% 2v2 vs exact native Go V8 solver (Category 3: real_v8)
//   - 20% 1v3 vs mixed GPU-live + native Go V8/archetypes (Category 7: live_1v3_mix)
//   - 12% 1v3 vs classic native/mixed archetypes (Category 4: archetypes)
func DefaultLeagueConfigV3(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nSelf := int(float64(numEnvs)*0.20) &^ 1
	nHist := int(float64(numEnvs)*0.10) &^ 1
	nLiveTop1v3 := int(float64(numEnvs)*0.28) &^ 3
	nV8 := max(2, int(float64(numEnvs)*0.10)&^1)
	nLiveMix1v3 := int(float64(numEnvs)*0.20) &^ 3
	if numEnvs < 16 {
		nV8 = 0
		nLiveMix1v3 = 0
	}
	if nSelf+nHist+nLiveTop1v3+nV8+nLiveMix1v3 > numEnvs {
		nLiveMix1v3 = max(0, (numEnvs-nSelf-nHist-nLiveTop1v3-nV8)&^3)
	}

	topTrios := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotSelfEMA},
		{SlotLiveTop, SlotLiveCtrl, SlotV8Student},
		{SlotLiveTop, SlotLiveTop, SlotLiveCtrl},
		{SlotLiveCtrl, SlotLiveCtrl, SlotLiveTop},
	}
	mixTrios := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotNativeV8},
		{SlotLiveTop, SlotNativeShiye, SlotNativeAAA},
		{SlotLiveCtrl, SlotNativeYoumiya, SlotNativeV8},
		{SlotLiveTop, SlotLiveCtrl, SlotHistA},
	}
	archTrios := [][3]int32{
		{SlotNativeShiye, SlotNativeYoumiya, SlotNativeAAA},
		{SlotNativeV7, SlotNativeShiye, SlotNativeAAA},
		{SlotLiveTop, SlotNativeV7, SlotNativeAAA},
		{SlotLiveCtrl, SlotNativeShiye, SlotNativeYoumiya},
	}

	fill1v3 := func(idx, localK int, trios [][3]int32, cat int32) {
		op := trios[(localK/4)%len(trios)]
		rot := localK & 3
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = op[0]
		seats[(rot+2)&3] = op[1]
		seats[(rot+3)&3] = op[2]
		cfgs[idx] = EnvTableConfig{Seats: seats, Category: cat}
	}

	c1 := nSelf
	c2 := c1 + nHist
	c3 := c2 + nLiveTop1v3
	c4 := c3 + nV8
	c5 := c4 + nLiveMix1v3

	for i := range numEnvs {
		switch {
		case i < c1:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotSelfEMA, SlotLearner, SlotSelfEMA}, Category: 0}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotSelfEMA, SlotLearner, SlotSelfEMA, SlotLearner}, Category: 0}
			}
		case i < c2:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistA, SlotLearner, SlotHistB}, Category: 1}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistA, SlotLearner, SlotHistB, SlotLearner}, Category: 1}
			}
		case i < c3:
			fill1v3(i, i-c2, topTrios, 6)
		case i < c4:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotNativeV8, SlotLearner, SlotNativeV8}, Category: 3}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotNativeV8, SlotLearner, SlotNativeV8, SlotLearner}, Category: 3}
			}
		case i < c5:
			fill1v3(i, i-c4, mixTrios, 7)
		default:
			fill1v3(i, i-c5, archTrios, 4)
		}
	}
	return cfgs
}

// DefaultLeagueConfigV4 builds the RL v4 75%-1v3 / 25%-2v2 heterogeneous league
// with complete 4-seat x 6-permutation opponent-order rotations, single-snapshot
// PFSP credit assignment (Cat 1=HistA, Cat 2=HistB), and slow native-Go tables
// placed at the highest indices for optimal LPT dynamic work-stealing.
// For numEnvs=512 (exact production layout):
//   -  64 (12.50%): 2v2 vs SelfEMA (Cat 0)
//   -  16 ( 3.12%): 2v2 vs PFSP HistA (Cat 1)
//   -  16 ( 3.12%): 2v2 vs PFSP HistB (Cat 2)
//   - 192 (37.50%): 1v3 [LiveV4ApexFan, LiveV4ApexCtrl, FrozenRLv3] (Cat 6, 8x24 full rotations)
//   -  96 (18.75%): 1v3 [LiveV4ApexFan, LiveV4ApexCtrl, SelfEMA]    (Cat 7, 4x24 full rotations)
//   -  32 ( 6.25%): 2v2 vs Frozen Native V8 (Cat 3)
//   -  72 (14.06%): 1v3 Mixed [LiveV4Fan/Ctrl, NativeV8, NativeArch] (Cat 8, 18x4 rotations)
//   -  24 ( 4.69%): 1v3 Classic Native [Shiye, Youmiya, AAA]         (Cat 4, 1x24 full rotation)
func DefaultLeagueConfigV4(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nSelf := max(2, int(float64(numEnvs)*0.125)&^1)
	nHistA := max(2, int(float64(numEnvs)*0.03125)&^1)
	nHistB := max(2, int(float64(numEnvs)*0.03125)&^1)
	nLiveV3 := max(4, int(float64(numEnvs)*0.375)&^3)
	nLiveEMA := max(4, int(float64(numEnvs)*0.1875)&^3)
	nV8 := max(2, int(float64(numEnvs)*0.0625)&^1)
	nNatArch := max(4, int(float64(numEnvs)*0.046875)&^3)
	if numEnvs == 512 {
		nSelf, nHistA, nHistB, nLiveV3, nLiveEMA, nV8, nNatArch = 64, 16, 16, 192, 96, 32, 24
	}
	used := nSelf + nHistA + nHistB + nLiveV3 + nLiveEMA + nV8 + nNatArch
	nMix := max(0, (numEnvs-used)&^3)
	// Put any tiny remainder (when numEnvs is not a multiple of 4) into nSelf (always even if numEnvs even).
	rem := numEnvs - (used + nMix)
	nSelf += rem

	perms6 := [6][3]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	fill1v3Perm := func(idx, localK int, base [3]int32, cat int32) {
		rot := localK & 3
		p := perms6[(localK/4)%6]
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = base[p[0]]
		seats[(rot+2)&3] = base[p[1]]
		seats[(rot+3)&3] = base[p[2]]
		cfgs[idx] = EnvTableConfig{Seats: seats, Category: cat}
	}

	mixTrios := [][3]int32{
		{SlotLiveTop, SlotNativeV8, SlotNativeShiye},
		{SlotLiveCtrl, SlotNativeV8, SlotNativeYoumiya},
		{SlotLiveTop, SlotLiveCtrl, SlotNativeV8},
		{SlotLiveTop, SlotNativeShiye, SlotNativeAAA},
		{SlotLiveCtrl, SlotNativeYoumiya, SlotNativeAAA},
		{SlotLiveTop, SlotNativeV8, SlotNativeAAA},
	}
	fill1v3Mix := func(idx, localK int, cat int32) {
		rot := localK & 3
		block := localK / 4
		base := mixTrios[block%len(mixTrios)]
		p := perms6[(block/len(mixTrios))%6]
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = base[p[0]]
		seats[(rot+2)&3] = base[p[1]]
		seats[(rot+3)&3] = base[p[2]]
		cfgs[idx] = EnvTableConfig{Seats: seats, Category: cat}
	}

	c1 := nSelf
	c2 := c1 + nHistA
	c3 := c2 + nHistB
	c4 := c3 + nLiveV3
	c5 := c4 + nLiveEMA
	c6 := c5 + nV8
	c7 := c6 + nMix

	for i := range numEnvs {
		switch {
		case i < c1:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotSelfEMA, SlotLearner, SlotSelfEMA}, Category: 0}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotSelfEMA, SlotLearner, SlotSelfEMA, SlotLearner}, Category: 0}
			}
		case i < c2:
			if (i-c1)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistA, SlotLearner, SlotHistA}, Category: 1}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistA, SlotLearner, SlotHistA, SlotLearner}, Category: 1}
			}
		case i < c3:
			if (i-c2)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistB, SlotLearner, SlotHistB}, Category: 2}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistB, SlotLearner, SlotHistB, SlotLearner}, Category: 2}
			}
		case i < c4:
			fill1v3Perm(i, i-c3, [3]int32{SlotLiveTop, SlotLiveCtrl, SlotV8Student}, 6)
		case i < c5:
			fill1v3Perm(i, i-c4, [3]int32{SlotLiveTop, SlotLiveCtrl, SlotSelfEMA}, 7)
		case i < c6:
			if (i-c5)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotNativeV8, SlotLearner, SlotNativeV8}, Category: 3}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotNativeV8, SlotLearner, SlotNativeV8, SlotLearner}, Category: 3}
			}
		case i < c7:
			fill1v3Mix(i, i-c6, 8)
		default:
			fill1v3Perm(i, i-c7, [3]int32{SlotNativeShiye, SlotNativeYoumiya, SlotNativeAAA}, 4)
		}
	}
	return cfgs
}

// DefaultLeagueConfigV5 builds the RL v5 75%-1v3 / 25%-2v2 heterogeneous league
// with 3 cycling neural live BC specialist slots (SlotLiveTop=5, SlotLiveCtrl=6,
// SlotLiveC=7), ZERO quarantined AAA native tables, complete 4-seat x 6-permutation
// rotations, and slow native-Go tables placed at high indices for optimal LPT scheduling.
// Exact 512-env production layout:
//   -  48 ( 9.38%): 2v2 vs SelfEMA (Cat 0)
//   -  16 ( 3.12%): 2v2 vs PFSP HistA/HistB (Cat 1: 8 HistA, Cat 2: 8 HistB -> scaled cleanly)
//   -  32 ( 6.25%): 2v2 vs Frozen RL v4 (SlotV8Student=1, Cat 5)
//   - 144 (28.12%): 1v3 Three Live BC Specialists [LiveA, LiveB, LiveC] (Cat 6, 6x24 rotations)
//   -  72 (14.06%): 1v3 Two Live BC + Frozen RL v4 (Cat 8, 3 pairings x 24 rotations)
//   -  72 (14.06%): 1v3 Two Live BC + SelfEMA (Cat 9, 3 pairings x 24 rotations)
//   -  32 ( 6.25%): 2v2 vs Native V8 (Cat 3)
//   -  48 ( 9.38%): 1v3 One Live BC + Two Native [LiveX, Shiye/Youmiya, V8] (Cat 7, 12x4 blocks)
//   -  48 ( 9.38%): 1v3 Native [Shiye, Youmiya, V8] (Cat 4, 2x24 rotations, ZERO AAA)
func DefaultLeagueConfigV5(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nSelf := max(2, int(float64(numEnvs)*0.09375)&^1)
	nHistA := max(2, int(float64(numEnvs)*0.015625)&^1)
	nHistB := max(2, int(float64(numEnvs)*0.015625)&^1)
	nV4 := max(2, int(float64(numEnvs)*0.0625)&^1)
	nLive3 := max(4, int(float64(numEnvs)*0.28125)&^3)
	nLive2V4 := max(4, int(float64(numEnvs)*0.140625)&^3)
	nLive2EMA := max(4, int(float64(numEnvs)*0.140625)&^3)
	nV8 := max(2, int(float64(numEnvs)*0.0625)&^1)
	nNat3 := max(4, int(float64(numEnvs)*0.09375)&^3)
	if numEnvs == 512 {
		nSelf, nHistA, nHistB, nV4 = 48, 8, 8, 32
		nLive3, nLive2V4, nLive2EMA = 144, 72, 72
		nV8, nNat3 = 32, 48
	}
	used := nSelf + nHistA + nHistB + nV4 + nLive3 + nLive2V4 + nLive2EMA + nV8 + nNat3
	nLive1Nat2 := max(0, (numEnvs-used)&^3)
	rem := numEnvs - (used + nLive1Nat2)
	if rem < 0 {
		// Small test sizes (e.g. N=32): shrink nLive3 proportionally.
		nLive3 = max(4, nLive3+rem)
		rem = numEnvs - (nSelf + nHistA + nHistB + nV4 + nLive3 + nLive2V4 + nLive2EMA + nV8 + nNat3 + nLive1Nat2)
	}
	nSelf += rem

	perms6 := [6][3]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	fill1v3List := func(idx, localK int, bases [][3]int32, cat int32) {
		rot := localK & 3
		block := localK / 4
		base := bases[block%len(bases)]
		p := perms6[(block/len(bases))%6]
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = base[p[0]]
		seats[(rot+2)&3] = base[p[1]]
		seats[(rot+3)&3] = base[p[2]]
		cfgs[idx] = EnvTableConfig{Seats: seats, Category: cat}
	}

	live3Bases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotLiveC},
	}
	live2V4Bases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotV8Student},
		{SlotLiveTop, SlotLiveC, SlotV8Student},
		{SlotLiveCtrl, SlotLiveC, SlotV8Student},
	}
	live2EMABases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotSelfEMA},
		{SlotLiveTop, SlotLiveC, SlotSelfEMA},
		{SlotLiveCtrl, SlotLiveC, SlotSelfEMA},
	}
	live1Nat2Bases := [][3]int32{
		{SlotLiveTop, SlotNativeShiye, SlotNativeV8},
		{SlotLiveCtrl, SlotNativeYoumiya, SlotNativeV8},
		{SlotLiveC, SlotNativeShiye, SlotNativeYoumiya},
		{SlotLiveTop, SlotNativeYoumiya, SlotNativeV8},
		{SlotLiveCtrl, SlotNativeShiye, SlotNativeV8},
		{SlotLiveC, SlotNativeShiye, SlotNativeV8},
	}
	nat3Bases := [][3]int32{
		{SlotNativeShiye, SlotNativeYoumiya, SlotNativeV8},
	}

	c1 := nSelf
	c2 := c1 + nHistA
	c3 := c2 + nHistB
	c4 := c3 + nV4
	c5 := c4 + nLive3
	c6 := c5 + nLive2V4
	c7 := c6 + nLive2EMA
	c8 := c7 + nV8
	c9 := c8 + nLive1Nat2

	for i := range numEnvs {
		switch {
		case i < c1:
			if i%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotSelfEMA, SlotLearner, SlotSelfEMA}, Category: 0}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotSelfEMA, SlotLearner, SlotSelfEMA, SlotLearner}, Category: 0}
			}
		case i < c2:
			if (i-c1)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistA, SlotLearner, SlotHistA}, Category: 1}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistA, SlotLearner, SlotHistA, SlotLearner}, Category: 1}
			}
		case i < c3:
			if (i-c2)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotHistB, SlotLearner, SlotHistB}, Category: 2}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotHistB, SlotLearner, SlotHistB, SlotLearner}, Category: 2}
			}
		case i < c4:
			if (i-c3)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotV8Student, SlotLearner, SlotV8Student}, Category: 5}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotV8Student, SlotLearner, SlotV8Student, SlotLearner}, Category: 5}
			}
		case i < c5:
			fill1v3List(i, i-c4, live3Bases, 6)
		case i < c6:
			fill1v3List(i, i-c5, live2V4Bases, 8)
		case i < c7:
			fill1v3List(i, i-c6, live2EMABases, 9)
		case i < c8:
			if (i-c7)%2 == 0 {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotLearner, SlotNativeV8, SlotLearner, SlotNativeV8}, Category: 3}
			} else {
				cfgs[i] = EnvTableConfig{Seats: [4]int32{SlotNativeV8, SlotLearner, SlotNativeV8, SlotLearner}, Category: 3}
			}
		case i < c9:
			fill1v3List(i, i-c8, live1Nat2Bases, 7)
		default:
			fill1v3List(i, i-c9, nat3Bases, 4)
		}
	}
	return cfgs
}

// DefaultLeagueConfigV6 builds the RL v6 100%-1v3 heterogeneous league with
// complete 4-seat rotated duplicate blocks across every category and slow
// native-Go tables placed at high indices for optimal LPT dynamic work-stealing.
// Exact 512-env production layout (matches Codex-locked Phase 1 schedule):
//   - 160 (31.25%): 1v3 Three LiveV6 specialists [LiveA, LiveB, LiveC] (Cat 6)
//   - 112 (21.88%): 1v3 Two LiveV6 + frozen v5.1/v4 (Cat 8)
//   -  96 (18.75%): 1v3 Two LiveV6 + deterministic SelfEMA (Cat 9)
//   -  80 (15.63%): 1v3 SelfEMA + PFSP HistA + frozen v5.1/v4 (Cat 1)
//   -  32 ( 6.25%): 1v3 Mixed GPU V8 student / LiveV6 / frozen (Cat 2)
//   -  32 ( 6.25%): 1v3 Real native V8 / archetype verification (Cat 4, highest indices)
func DefaultLeagueConfigV6(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	nLive3 := max(4, int(float64(numEnvs)*0.3125)&^3)
	nLive2Frz := max(4, int(float64(numEnvs)*0.21875)&^3)
	nLive2EMA := max(4, int(float64(numEnvs)*0.1875)&^3)
	nEmaPFSP := max(4, int(float64(numEnvs)*0.15625)&^3)
	nGpuV8 := max(4, int(float64(numEnvs)*0.0625)&^3)
	nNat3 := max(4, int(float64(numEnvs)*0.0625)&^3)
	if numEnvs == 512 {
		nLive3, nLive2Frz, nLive2EMA, nEmaPFSP, nGpuV8, nNat3 = 160, 112, 96, 80, 32, 32
	} else if numEnvs == 768 {
		nLive3, nLive2Frz, nLive2EMA, nEmaPFSP, nGpuV8, nNat3 = 240, 168, 144, 120, 48, 48
	}
	if numEnvs < 24 {
		for i := range numEnvs {
			rot := i & 3
			var seats [4]int32
			seats[rot] = SlotLearner
			seats[(rot+1)&3] = SlotLiveTop
			seats[(rot+2)&3] = SlotLiveCtrl
			seats[(rot+3)&3] = SlotLiveC
			cfgs[i] = EnvTableConfig{Seats: seats, Category: 6}
		}
		return cfgs
	}
	rem := numEnvs - (nLive3 + nLive2Frz + nLive2EMA + nEmaPFSP + nGpuV8 + nNat3)
	nLive3 += rem

	perms6 := [6][3]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	fill1v3 := func(idx, localK int, bases [][3]int32, cat int32) {
		rot := localK & 3
		block := localK / 4
		base := bases[block%len(bases)]
		p := perms6[(block/len(bases))%6]
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = base[p[0]]
		seats[(rot+2)&3] = base[p[1]]
		seats[(rot+3)&3] = base[p[2]]
		cfgs[idx] = EnvTableConfig{Seats: seats, Category: cat}
	}

	live3Bases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotLiveC},
	}
	live2FrzBases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotFrozenV51},
		{SlotLiveTop, SlotLiveC, SlotFrozenV4},
		{SlotLiveCtrl, SlotLiveC, SlotFrozenV51},
		{SlotLiveTop, SlotLiveCtrl, SlotFrozenV4},
		{SlotLiveTop, SlotLiveC, SlotFrozenV51},
		{SlotLiveCtrl, SlotLiveC, SlotFrozenV4},
	}
	live2EMABases := [][3]int32{
		{SlotLiveTop, SlotLiveCtrl, SlotSelfEMA},
		{SlotLiveTop, SlotLiveC, SlotSelfEMA},
		{SlotLiveCtrl, SlotLiveC, SlotSelfEMA},
	}
	emaPFSPBases := [][3]int32{
		{SlotSelfEMA, SlotHistA, SlotFrozenV51},
		{SlotSelfEMA, SlotHistA, SlotFrozenV4},
	}
	gpuV8Bases := [][3]int32{
		{SlotV8Student, SlotV8Student, SlotV8Student},
		{SlotV8Student, SlotLiveTop, SlotLiveCtrl},
		{SlotV8Student, SlotLiveC, SlotFrozenV51},
		{SlotV8Student, SlotLiveTop, SlotSelfEMA},
	}
	nat3Bases := [][3]int32{
		{SlotNativeV8, SlotNativeShiye, SlotNativeYoumiya},
		{SlotNativeV8, SlotNativeV8, SlotNativeV8},
		{SlotNativeV8, SlotLiveTop, SlotNativeShiye},
		{SlotNativeV8, SlotLiveCtrl, SlotNativeYoumiya},
	}

	c1 := nLive3
	c2 := c1 + nLive2Frz
	c3 := c2 + nLive2EMA
	c4 := c3 + nEmaPFSP
	c5 := c4 + nGpuV8

	for i := range numEnvs {
		switch {
		case i < c1:
			fill1v3(i, i, live3Bases, 6)
		case i < c2:
			fill1v3(i, i-c1, live2FrzBases, 8)
		case i < c3:
			fill1v3(i, i-c2, live2EMABases, 9)
		case i < c4:
			fill1v3(i, i-c3, emaPFSPBases, 1)
		case i < c5:
			fill1v3(i, i-c4, gpuV8Bases, 2)
		default:
			fill1v3(i, i-c5, nat3Bases, 4)
		}
	}
	return cfgs
}

// DefaultLeagueConfigV6Live builds a 100% 1v3 uniform LiveV6 league (Category 6)
// with complete 4-seat rotated duplicate blocks and zero native-Go slow tables.
func DefaultLeagueConfigV6Live(numEnvs int) []EnvTableConfig {
	cfgs := make([]EnvTableConfig, numEnvs)
	perms6 := [6][3]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	base := [3]int32{SlotLiveTop, SlotLiveCtrl, SlotLiveC}
	for i := range numEnvs {
		rot := i & 3
		p := perms6[(i/4)%6]
		var seats [4]int32
		seats[rot] = SlotLearner
		seats[(rot+1)&3] = base[p[0]]
		seats[(rot+2)&3] = base[p[1]]
		seats[(rot+3)&3] = base[p[2]]
		cfgs[i] = EnvTableConfig{Seats: seats, Category: 6}
	}
	return cfgs
}

// StepBuffers holds flat caller-owned slices (backed by Windows shared memory)
// written by VecEnv.ResetAll and VecEnv.StepAll.
type StepBuffers struct {
	Tile          []float32 // [N * TileFeatSize]
	Seq           []int32   // [N * SeqFeatSize]
	Glob          []float32 // [N * GlobalDim]
	Mask          []uint8   // [N * NumActions]
	OTile         []float32 // [N * OracleTileSize]
	OGlob         []float32 // [N * OracleGlobalDim]
	ActiveSeat    []int32   // [N]
	PolicySlot    []int32   // [N] (0..6 NN slot active right now)
	RoundNo       []int32   // [N] (1..8 of current obs)
	Category      []int32   // [N]
	RoundDone     []uint8   // [N] (number of rounds completed during this step, usually 0 or 1)
	MatchDone     []uint8   // [N] (1 if 8-round match finished during this step)
	RoundDelta    []float32 // [N * 4] summed normalized delta / (24*base) of completed rounds
	MatchScores   []float32 // [N * 4] final scores of finished match (valid when MatchDone[e]==1)
	LearnerSeats  []uint8   // [N * 4] 1 where seat is SlotLearner

	// Exact per-round event ring buffer & complete-match drain flag (optional/nil-safe for legacy tests).
	EnvActive         []uint8   // [N] 1 while env match is still running, 0 once MatchDone in CompleteMatch mode
	EventCount        []uint8   // [N] number of individual round completions recorded in this step (0..MaxRoundEventsPerStep)
	EventRoundNo      []uint8   // [N * MaxRoundEventsPerStep] 1-based round number of each completed round
	EventDealerBefore []uint8   // [N * MaxRoundEventsPerStep] dealer seat before the round ended
	EventNextDealer   []uint8   // [N * MaxRoundEventsPerStep] next dealer seat after the round ended
	EventMatchEnd     []uint8   // [N * MaxRoundEventsPerStep] 1 if this round ended the 8-round match
	EventDelta        []float32 // [N * MaxRoundEventsPerStep * 4] normalized delta per seat for each individual round
}

// VecEnv manages N independent 8-round Hangzhou Mahjong matches in parallel
// across a pool of Go worker goroutines.
type VecEnv struct {
	NumEnvs       int
	Workers       int
	Cfg           mathai.RuleConfig
	Tables        []EnvTableConfig
	CompleteMatch bool // when true, envs pause at MatchDone until ResetAll (zero trajectory truncation!)

	envs    []*MatchEnv
	seeds   []uint64
	natives []*nativeBank
}

type nativeBank struct {
	v8      *mathai.MathSolver
	shiye   mathai.Player
	youmiya mathai.Player
	aaa     mathai.Player
	greedy  mathai.GreedyShantenBot
}

func newNativeBank() *nativeBank {
	return &nativeBank{
		v8:      mathai.NewMathSolver(),
		shiye:   benchpreset.NewOppShiye(),
		youmiya: benchpreset.NewOppYoumiya(),
		aaa:     benchpreset.NewOppAAA(),
	}
}

func (b *nativeBank) decide(slot int32, v *mathai.GameView) mathai.Action {
	switch slot {
	case SlotNativeV8, SlotNativeV7:
		return b.v8.Decide(v)
	case SlotNativeShiye:
		return b.shiye.Decide(v)
	case SlotNativeYoumiya:
		return b.youmiya.Decide(v)
	case SlotNativeAAA:
		return b.aaa.Decide(v)
	case SlotNativeStdEV:
		return b.greedy.Decide(v)
	default:
		return b.greedy.Decide(v)
	}
}

// NewVecEnv constructs a vectorized environment pool with deterministic per-env seed streams.
func NewVecEnv(numEnvs, workers int, cfg mathai.RuleConfig, baseSeed uint64, tables []EnvTableConfig) *VecEnv {
	if workers <= 0 {
		workers = 8
	}
	if len(tables) != numEnvs {
		tables = DefaultLeagueConfig(numEnvs)
	}
	// Warm suit LUT once before spawning workers.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)

	ve := &VecEnv{
		NumEnvs: numEnvs,
		Workers: min(workers, max(1, numEnvs)),
		Cfg:     cfg,
		Tables:  tables,
		envs:    make([]*MatchEnv, numEnvs),
		seeds:   make([]uint64, numEnvs),
		natives: make([]*nativeBank, min(workers, max(1, numEnvs))),
	}
	for w := range ve.natives {
		ve.natives[w] = newNativeBank()
	}
	catStart := map[int32]int{}
	for i := range numEnvs {
		cat := tables[i].Category
		if _, ok := catStart[cat]; !ok {
			catStart[cat] = i
		}
		seedGroup := i
		learnerSeats := 0
		for s := range 4 {
			if tables[i].Seats[s] == SlotLearner {
				learnerSeats++
			}
		}
		is1v3Cat := learnerSeats == 1
		if !is1v3Cat {
			// Antithetic 2v2 duplicate pairing: (2k, 2k+1) share the exact same dealt-wall
			// sequence with swapped [L,O,L,O] vs [O,L,O,L] seats, cancelling draw-order luck.
			pairIdx := catStart[cat] + ((i - catStart[cat]) &^ 1)
			if pairIdx+1 < numEnvs && tables[pairIdx].Category == tables[pairIdx+1].Category {
				seedGroup = pairIdx
			}
		} else {
			// 4-seat rotated duplicate pairing for all 1v3 categories (4, 6, 7).
			blockIdx := catStart[cat] + ((i - catStart[cat]) &^ 3)
			if blockIdx+3 < numEnvs && tables[blockIdx].Category == tables[blockIdx+3].Category {
				seedGroup = blockIdx
			}
		}
		ve.seeds[i] = baseSeed + uint64(seedGroup)*1000003 + 97
		ve.envs[i] = NewMatchEnv(cfg, ve.seeds[i])
	}
	return ve
}

func (ve *VecEnv) nextSeed(envIdx int) uint64 {
	ve.seeds[envIdx] += uint64(ve.NumEnvs)*1000003 + 17
	return ve.seeds[envIdx]
}

// ResetAll resets all N environments, advances past any initial native-Go seats,
// and writes the first NN-ready observations into buf.
func (ve *VecEnv) ResetAll(buf *StepBuffers) {
	ve.runParallelLPT(func(wID, e int) {
		bank := ve.natives[wID]
		ve.envs[e].Reset(ve.nextSeed(e))
		buf.RoundDone[e] = 0
		buf.MatchDone[e] = 0
		if len(buf.EventCount) > e {
			buf.EventCount[e] = 0
		}
		for s := range 4 {
			buf.RoundDelta[e*4+s] = 0
			buf.MatchScores[e*4+s] = 0
			if ve.Tables[e].Seats[s] == SlotLearner {
				buf.LearnerSeats[e*4+s] = 1
			} else {
				buf.LearnerSeats[e*4+s] = 0
			}
		}
		ve.advanceUntilNN(e, bank, buf, true)
		if len(buf.EnvActive) > e {
			if ve.CompleteMatch && ve.envs[e].MatchDone {
				buf.EnvActive[e] = 0
			} else {
				buf.EnvActive[e] = 1
			}
		}
		if !ve.envs[e].MatchDone {
			ve.encodeEnv(e, buf)
		}
	})
}

// StepAll applies actions[e] (unified 0..73 action ID) to every active env e in parallel,
// runs any intervening native-Go opponent turns, auto-resets completed matches (unless
// CompleteMatch is enabled), and encodes the next NN-ready observations + exact round/match outcomes.
func (ve *VecEnv) StepAll(actions []int32, buf *StepBuffers) {
	normDiv := float32(24 * max(ve.Cfg.BaseScore, 1))
	ve.runParallelLPT(func(wID, e int) {
		bank := ve.natives[wID]
		buf.RoundDone[e] = 0
		buf.MatchDone[e] = 0
		if len(buf.EventCount) > e {
			buf.EventCount[e] = 0
		}
		for s := range 4 {
			buf.RoundDelta[e*4+s] = 0
			buf.MatchScores[e*4+s] = 0
		}

		env := ve.envs[e]
		if ve.CompleteMatch && env.MatchDone {
			if len(buf.EnvActive) > e {
				buf.EnvActive[e] = 0
			}
			return
		}

		v := env.CurrentView()
		act, ok := rlfeat.IDToAction(&v, int(actions[e]))
		if !ok {
			act = mathai.Action{Kind: mathai.ActPass}
		}
		env.Step(act)
		ve.recordEndEvents(e, env, buf, normDiv)

		if env.MatchDone {
			if ve.CompleteMatch {
				if len(buf.EnvActive) > e {
					buf.EnvActive[e] = 0
				}
				return
			}
			env.Reset(ve.nextSeed(e))
		}

		ve.advanceUntilNN(e, bank, buf, true)
		if ve.CompleteMatch && env.MatchDone {
			if len(buf.EnvActive) > e {
				buf.EnvActive[e] = 0
			}
			return
		}
		if len(buf.EnvActive) > e {
			buf.EnvActive[e] = 1
		}
		ve.encodeEnv(e, buf)
	})
}

func (ve *VecEnv) recordEndEvents(e int, env *MatchEnv, buf *StepBuffers, normDiv float32) {
	if env.RoundJustEnded {
		if buf.RoundDone[e] < 255 {
			buf.RoundDone[e]++
		}
		for s := range 4 {
			buf.RoundDelta[e*4+s] += float32(env.LastRoundDelta[s]) / normDiv
		}
		if len(buf.EventCount) > e {
			k := int(buf.EventCount[e])
			if k < MaxRoundEventsPerStep {
				idx := e*MaxRoundEventsPerStep + k
				buf.EventRoundNo[idx] = uint8(env.LastRoundNo)
				buf.EventDealerBefore[idx] = uint8(env.LastDealerBefore)
				buf.EventNextDealer[idx] = uint8(env.LastNextDealer)
				if env.MatchDone {
					buf.EventMatchEnd[idx] = 1
				} else {
					buf.EventMatchEnd[idx] = 0
				}
				for s := range 4 {
					buf.EventDelta[idx*4+s] = float32(env.LastRoundDelta[s]) / normDiv
				}
				buf.EventCount[e] = uint8(k + 1)
			}
		}
	}
	if env.MatchDone {
		buf.MatchDone[e] = 1
		for s := range 4 {
			buf.MatchScores[e*4+s] = float32(env.Scores[s])
		}
	}
}

func (ve *VecEnv) advanceUntilNN(e int, bank *nativeBank, buf *StepBuffers, recordRewards bool) {
	env := ve.envs[e]
	normDiv := float32(24 * max(ve.Cfg.BaseScore, 1))
	for guard := 0; guard < 10000; guard++ {
		if env.MatchDone {
			if ve.CompleteMatch {
				return
			}
			env.Reset(ve.nextSeed(e))
		}
		seat := env.ActiveSeat()
		slot := ve.Tables[e].Seats[seat]
		if slot < NativeSlotStart {
			return
		}
		v := env.PublicView()
		act := bank.decide(slot, &v)
		env.Step(act)
		if recordRewards {
			ve.recordEndEvents(e, env, buf, normDiv)
		}
	}
}

func (ve *VecEnv) encodeEnv(e int, buf *StepBuffers) {
	env := ve.envs[e]
	seat := env.ActiveSeat()
	slot := ve.Tables[e].Seats[seat]
	v := env.PublicView()
	rlfeat.EncodeActor(
		&v,
		buf.Tile[e*rlfeat.TileFeatSize:(e+1)*rlfeat.TileFeatSize],
		buf.Seq[e*rlfeat.SeqFeatSize:(e+1)*rlfeat.SeqFeatSize],
		buf.Glob[e*rlfeat.GlobalDim:(e+1)*rlfeat.GlobalDim],
		buf.Mask[e*rlfeat.NumActions:(e+1)*rlfeat.NumActions],
	)
	// Skip privileged oracle encoding for non-learner neural opponents (critic runs on learner only).
	if slot == SlotLearner {
		rlfeat.EncodeOracle(
			env.Hands,
			env.WallCounts,
			seat,
			env.Melds,
			env.ChainCount,
			buf.OTile[e*rlfeat.OracleTileSize:(e+1)*rlfeat.OracleTileSize],
			buf.OGlob[e*rlfeat.OracleGlobalDim:(e+1)*rlfeat.OracleGlobalDim],
		)
	}
	buf.ActiveSeat[e] = int32(seat)
	buf.PolicySlot[e] = slot
	buf.RoundNo[e] = int32(env.RoundNo)
	buf.Category[e] = ve.Tables[e].Category
}

// runParallelLPT uses lock-free Longest-Processing-Time-First dynamic work-stealing
// (dispatching high indices first where native-Go V8/archetype envs sit) so slow
// native tables spread 1-per-core instead of piling onto a single straggler worker.
func (ve *VecEnv) runParallelLPT(fn func(wID, e int)) {
	var next atomic.Int64
	next.Store(int64(ve.NumEnvs))
	nw := ve.Workers
	var wg sync.WaitGroup
	wg.Add(nw)
	for w := range nw {
		go func(id int) {
			defer wg.Done()
			for {
				idx := int(next.Add(-1))
				if idx < 0 {
					return
				}
				fn(id, idx)
			}
		}(w)
	}
	wg.Wait()
}
