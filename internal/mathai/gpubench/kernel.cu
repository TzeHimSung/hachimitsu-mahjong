// Exact Hangzhou Mahjong Pure-Mathematical V8 Simulator & Solver for NVIDIA CUDA GPUs.
// Compiled at runtime via NVRTC (C++17) with zero external headers and zero recursion.

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#endif

#define NUM_TILES 34
#define TILE_EAST 27
#define TILE_BAI 33
#define NO_TILE (-1)
#define DEAD_WALL_TILES 20
#define MAX_CHI_MELDS 2
#define INF_DEF 31
#define NEG_INF (-1e30f)

#define MELD_CHI 1
#define MELD_PENG 2
#define MELD_MING_GANG 3
#define MELD_AN_GANG 4
#define MELD_BU_GANG 5

#define ACT_PASS 0
#define ACT_DISCARD 1
#define ACT_HU 2
#define ACT_PENG 3
#define ACT_CHI 4
#define ACT_AN_GANG 5
#define ACT_BU_GANG 6
#define ACT_MING_GANG 7

#define POLICY_V8 0
#define POLICY_TSUMOGIRI 1

// Pure-mathematical V8 belief & solver calibration constants.
constexpr float PIAO_BASE_MARGIN       = 1.04f;
constexpr float PIAO_LATE_MARGIN       = 1.16f;
constexpr float PIAO_TRAIL_MARGIN      = 0.99f;
constexpr float PIAO_FAN8_TAX          = 0.14f;
constexpr float FROZEN_HAZARD_RATIO    = 0.68f;
constexpr float DEALER_KEEP_BONUS_BASE = 3.5f;
constexpr float OPP_FAN_BASE           = 1.25f;
constexpr float OPP_FAN_PER_JOKER      = 0.65f;
constexpr float LIVE_HAZ_PROG_SHIFT    = 10.2f;
constexpr float PENG_CALL_MARGIN       = 0.15f;
constexpr float CHI_CALL_MARGIN        = 0.20f;
constexpr float RIVER_SUIT_FEED_WEIGHT = 0.35f;
constexpr float FEED_PENG_SCALE        = 0.014f;
constexpr float FEED_CHI_SCALE         = 0.009f;
constexpr float V1_MELD_SCALE          = 0.55f;
constexpr float DEFENSE_FEED_SCALE     = 1.8f;
constexpr float TENPAI_MELD_BT_SCALE   = 0.65f;
constexpr float QIDUI_RATE_SCALE       = 0.65f;

// -------------------- Host-Device ABI Structs --------------------

struct GpuRuleConfig {
    int32_t BaseScore;
    int32_t Rounds;
    int32_t YouCaiBiKao;
    int32_t Pad0;
};

struct GpuMeld {
    uint8_t Kind;
    uint8_t Len;
    int8_t FromSeat;
    uint8_t Pad;
    int8_t Tiles[4];
};

struct GpuView {
    int32_t Seat;
    int32_t Dealer;
    int32_t RoundNo;
    int32_t TotalRounds;
    int32_t Scores[4];
    int32_t Phase; // 0=draw, 1=response_peng, 2=response_chi
    int32_t DrawnTile;
    int32_t LastDiscard;
    int32_t LastDiscardSeat;
    int32_t WallRemaining;
    int32_t PreDrawBaotou;
    int32_t ChainCount;
    int32_t ChainPiao;
    int32_t CatchPlay;
    int32_t GodDiscarderSeat;
    GpuRuleConfig Config;
    uint8_t Hand[34];
    uint8_t PadH[2];
    int32_t MeldCnt[4];
    GpuMeld Melds[4][4];
    int32_t DiscLen[4];
    int8_t Discards[4][32];
};

struct GpuAction {
    int32_t Kind;
    int32_t Tile;
    int32_t Chi0;
    int32_t Chi1;
};

struct GpuMatchOut {
    int32_t Scores[4];
    float PairW[4];
    float Ranks[4];
    int32_t Wins[4];
    int32_t FanSum[4];
    int32_t BTWins[4];
    int32_t QiduiWins[4];
    int32_t Piao1[4];
    int32_t Piao2[4];
    int32_t Gangs[4];
    int32_t FourBai[4];
    int32_t MaxFan[4];
    int32_t Pengs[4];
    int32_t Chis[4];
    int32_t WinTurnSum[4];
    int32_t JCount[4][3];
    int32_t JWin[4][3];
    int32_t JScore[4][3];
    int32_t DlrCnt[4];
    int32_t DlrWin[4];
    int32_t DlrScore[4];
    int32_t NonCnt[4];
    int32_t NonWin[4];
    int32_t NonScore[4];
    int32_t Ryukyoku;
    int32_t Pad;
};

static_assert(sizeof(GpuRuleConfig) == 16, "GpuRuleConfig ABI mismatch");
static_assert(sizeof(GpuMeld) == 8, "GpuMeld ABI mismatch");
static_assert(sizeof(GpuView) == 412, "GpuView ABI mismatch");
static_assert(sizeof(GpuAction) == 16, "GpuAction ABI mismatch");
static_assert(sizeof(GpuMatchOut) == 488, "GpuMatchOut ABI mismatch");

// -------------------- Small Helpers --------------------

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ bool tileIsSuited(int t) { return t >= 0 && t < TILE_EAST; }
__device__ __forceinline__ int tileSuit(int t) { return t < 9 ? 0 : (t < 18 ? 1 : (t < 27 ? 2 : 3)); }
__device__ __forceinline__ bool meldIsGang(uint8_t k) {
    return k == MELD_MING_GANG || k == MELD_AN_GANG || k == MELD_BU_GANG;
}
__device__ __forceinline__ int viewLiveWall(const GpuView& v) {
    int r = v.WallRemaining - DEAD_WALL_TILES;
    return r > 0 ? r : 0;
}
__device__ __forceinline__ bool viewRestricted(const GpuView& v) {
    return v.CatchPlay != 0 && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != v.Seat;
}
__device__ __forceinline__ int countChiMelds(const GpuMeld* melds, int cnt) {
    int n = 0;
    for (int i = 0; i < cnt; ++i) {
        if (melds[i].Kind == MELD_CHI) n++;
    }
    return n;
}
__device__ __forceinline__ bool hasChiOption(const uint8_t* c, int target) {
    if (!tileIsSuited(target)) return false;
    int r = target % 9;
    if (r >= 2 && c[target - 2] > 0 && c[target - 1] > 0) return true;
    if (r >= 1 && r <= 7 && c[target - 1] > 0 && c[target + 1] > 0) return true;
    if (r <= 6 && c[target + 1] > 0 && c[target + 2] > 0) return true;
    return false;
}
__device__ __forceinline__ bool isTileRelevant(const uint8_t* h, int t) {
    if (t == TILE_BAI || h[t] > 0) return true;
    if (t >= TILE_EAST) return false;
    int r = t % 9;
    if (r >= 1 && h[t - 1] > 0) return true;
    if (r >= 2 && h[t - 2] > 0) return true;
    if (r <= 7 && h[t + 1] > 0) return true;
    if (r <= 6 && h[t + 2] > 0) return true;
    return false;
}
__device__ __forceinline__ bool isPostMeldDiscard(const GpuView& v, int m) {
    if (v.DrawnTile != NO_TILE || m < 1 || m > 4) return false;
    int kind = v.Melds[v.Seat][m - 1].Kind;
    if (kind != MELD_PENG && kind != MELD_CHI) return false;
    int n = 0;
    for (int t = 0; t < NUM_TILES; ++t) n += v.Hand[t];
    return n == 14 - 3 * m;
}
__device__ __forceinline__ float discardMobility(int t) {
    if (t >= TILE_EAST) return 0.72f;
    int r = t % 9;
    if (r == 0 || r == 8) return 0.68f;
    if (r == 1 || r == 7) return 0.56f;
    return 0.44f;
}

// -------------------- Exact Go math/rand/v2 PCG64 DXSM --------------------

struct GoPCG {
    uint64_t hi;
    uint64_t lo;

    __device__ __forceinline__ void seed(uint64_t s1, uint64_t s2) {
        hi = s1;
        lo = s2;
    }

    __device__ __forceinline__ uint64_t nextU64() {
        const uint64_t mulHi = 2549297995355413924ULL;
        const uint64_t mulLo = 4865540595714422341ULL;
        const uint64_t incHi = 6364136223846793005ULL;
        const uint64_t incLo = 1442695040888963407ULL;

        uint64_t pLo = lo * mulLo;
        uint64_t pHi = __umul64hi(lo, mulLo) + hi * mulLo + lo * mulHi;
        uint64_t nLo = pLo + incLo;
        uint64_t carry = (nLo < pLo) ? 1ULL : 0ULL;
        uint64_t nHi = pHi + incHi + carry;
        lo = nLo;
        hi = nHi;

        const uint64_t cheapMul = 0xda942042e4dd58b5ULL;
        uint64_t x = nHi;
        x ^= x >> 32;
        x *= cheapMul;
        x ^= x >> 48;
        x *= (nLo | 1ULL);
        return x;
    }

    __device__ __forceinline__ uint64_t uint64n(uint64_t n) {
        if ((n & (n - 1ULL)) == 0ULL) {
            return nextU64() & (n - 1ULL);
        }
        uint64_t r = nextU64();
        uint64_t mHi = __umul64hi(r, n);
        uint64_t mLo = r * n;
        if (mLo < n) {
            uint64_t thresh = (0ULL - n) % n;
            while (mLo < thresh) {
                r = nextU64();
                mHi = __umul64hi(r, n);
                mLo = r * n;
            }
        }
        return mHi;
    }

    __device__ __forceinline__ void shuffleDeck(uint8_t* deck) {
        int idx = 0;
        for (int t = 0; t < NUM_TILES; ++t) {
            deck[idx++] = (uint8_t)t;
            deck[idx++] = (uint8_t)t;
            deck[idx++] = (uint8_t)t;
            deck[idx++] = (uint8_t)t;
        }
        for (int i = 135; i > 0; --i) {
            int j = (int)uint64n((uint64_t)(i + 1));
            uint8_t tmp = deck[i];
            deck[i] = deck[j];
            deck[j] = tmp;
        }
    }
};

// -------------------- L2-Resident Suit & Honor DP --------------------

struct SuitDef {
    uint8_t d0[5];
    uint8_t d1[5];
};

__device__ __forceinline__ SuitDef unpackDef(uint64_t v) {
    SuitDef d;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        d.d0[k] = (uint8_t)((v >> (k * 5)) & 0x1fULL);
        d.d1[k] = (uint8_t)((v >> (25 + k * 5)) & 0x1fULL);
    }
    return d;
}

__device__ __forceinline__ SuitDef lookupSuit(const uint64_t* __restrict__ suitTbl, const uint8_t* c) {
    int key = 0;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        key = key * 5 + (int)c[i];
    }
    return unpackDef(__ldg(&suitTbl[key]));
}

__device__ __forceinline__ SuitDef lookupSuitDelta(const uint64_t* __restrict__ suitTbl, const uint8_t* c, int rank, int delta) {
    int key = 0;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int v = (int)c[i] + (i == rank ? delta : 0);
        key = key * 5 + v;
    }
    return unpackDef(__ldg(&suitTbl[key]));
}

__device__ __forceinline__ SuitDef lookupHonor(const uint64_t* __restrict__ honorTbl, const uint8_t* c) {
    int key = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        key = key * 5 + (int)c[i];
    }
    return unpackDef(__ldg(&honorTbl[key]));
}

__device__ __forceinline__ SuitDef lookupHonorDelta(const uint64_t* __restrict__ honorTbl, const uint8_t* c, int rank, int delta) {
    int key = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int v = (int)c[i] + (i == rank ? delta : 0);
        key = key * 5 + v;
    }
    return unpackDef(__ldg(&honorTbl[key]));
}

__device__ __forceinline__ SuitDef conv2(const SuitDef& a, const SuitDef& b) {
    SuitDef o;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        o.d0[k] = INF_DEF;
        o.d1[k] = INF_DEF;
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            if (i + j <= 4) {
                uint8_t v0 = a.d0[i] + b.d0[j];
                if (v0 < o.d0[i + j]) o.d0[i + j] = v0;
                uint8_t v1 = a.d1[i] + b.d0[j];
                if (v1 < o.d1[i + j]) o.d1[i + j] = v1;
                uint8_t v2 = a.d0[i] + b.d1[j];
                if (v2 < o.d1[i + j]) o.d1[i + j] = v2;
            }
        }
    }
    return o;
}

__device__ __forceinline__ void combineOne(const SuitDef& sd, const SuitDef& comp, int needMelds, int& stdDef, int& btDef) {
    int bMin = INF_DEF, sMin = INF_DEF;
    auto step = [&](int i, int j) {
        int vb = (int)sd.d0[i] + (int)comp.d0[j];
        if (vb < bMin) bMin = vb;
        int vs1 = (int)sd.d1[i] + (int)comp.d0[j];
        if (vs1 < sMin) sMin = vs1;
        int vs2 = (int)sd.d0[i] + (int)comp.d1[j];
        if (vs2 < sMin) sMin = vs2;
    };
    switch (needMelds) {
    case 4: step(0, 4); step(1, 3); step(2, 2); step(3, 1); step(4, 0); break;
    case 3: step(0, 3); step(1, 2); step(2, 1); step(3, 0); break;
    case 2: step(0, 2); step(1, 1); step(2, 0); break;
    case 1: step(0, 1); step(1, 0); break;
    default: step(0, 0); break;
    }
    stdDef = sMin;
    btDef = bMin;
}

struct HandSuitCtx {
    SuitDef suits[4];
    SuitDef pair[6]; // 0:(0,1) 1:(0,2) 2:(0,3) 3:(1,2) 4:(1,3) 5:(2,3)
    SuitDef comp[4];
    int16_t pairs;
    int16_t odds;
    int16_t quads;
};

__device__ __forceinline__ int pairIdx(int a, int b) {
    if (a > b) { int t = a; a = b; b = t; }
    if (a == 0) return b - 1;
    if (a == 1) return b + 1;
    return 5;
}

__device__ __noinline__ void buildHandSuitCtx(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              const uint8_t* c, HandSuitCtx& ctx) {
    ctx.suits[0] = lookupSuit(suitTbl, c);
    ctx.suits[1] = lookupSuit(suitTbl, c + 9);
    ctx.suits[2] = lookupSuit(suitTbl, c + 18);
    ctx.suits[3] = lookupHonor(honorTbl, c + 27);

    ctx.pair[0] = conv2(ctx.suits[0], ctx.suits[1]);
    ctx.pair[1] = conv2(ctx.suits[0], ctx.suits[2]);
    ctx.pair[2] = conv2(ctx.suits[0], ctx.suits[3]);
    ctx.pair[3] = conv2(ctx.suits[1], ctx.suits[2]);
    ctx.pair[4] = conv2(ctx.suits[1], ctx.suits[3]);
    ctx.pair[5] = conv2(ctx.suits[2], ctx.suits[3]);

    ctx.comp[0] = conv2(ctx.suits[1], ctx.pair[5]);
    ctx.comp[1] = conv2(ctx.suits[0], ctx.pair[5]);
    ctx.comp[2] = conv2(ctx.suits[3], ctx.pair[0]);
    ctx.comp[3] = conv2(ctx.suits[2], ctx.pair[0]);

    int p = 0, o = 0, q = 0;
    for (int t = 0; t < TILE_BAI; ++t) {
        int cnt = (int)c[t];
        p += cnt >> 1;
        o += cnt & 1;
        if (cnt == 4) q++;
    }
    ctx.pairs = (int16_t)p;
    ctx.odds = (int16_t)o;
    ctx.quads = (int16_t)q;
}

__device__ __noinline__ void ctxWithTileAdded(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              const HandSuitCtx& src, const uint8_t* c, int t, HandSuitCtx& out) {
    out = src;
    if (t == TILE_BAI || t < 0 || t >= NUM_TILES) return;
    int oldCnt = (int)c[t];
    int newCnt = oldCnt + 1;
    out.pairs += (int16_t)((newCnt >> 1) - (oldCnt >> 1));
    out.odds += (int16_t)((newCnt & 1) - (oldCnt & 1));
    if (oldCnt == 4) out.quads--;
    if (newCnt == 4) out.quads++;

    int su = tileSuit(t);
    SuitDef sd = (su < 3) ? lookupSuitDelta(suitTbl, c + su * 9, t % 9, +1)
                          : lookupHonorDelta(honorTbl, c + 27, t - 27, +1);
    out.suits[su] = sd;
    for (int os = 0; os < 4; ++os) {
        if (os == su) continue;
        int r1 = -1, r2 = -1;
        for (int k = 0; k < 4; ++k) {
            if (k != os && k != su) {
                if (r1 < 0) r1 = k; else r2 = k;
            }
        }
        out.comp[os] = conv2(sd, src.pair[pairIdx(r1, r2)]);
    }
}

struct Hand13Eval {
    int8_t StdShanten;
    int8_t StdBTShanten;
    int8_t QiduiShanten;
    int8_t QiduiBTShan;
    int8_t MinShanten;
    int8_t MinBTShanten;
    int8_t Jokers;
    int8_t Pairs;
    int8_t Quads;
    bool StdBaotou;
    bool QiduiBaotou;
    bool Baotou;
};

__device__ __forceinline__ bool branchGain(const Hand13Eval& e, const Hand13Eval& child, bool closedQ) {
    return child.StdShanten < e.StdShanten || child.StdBTShanten < e.StdBTShanten ||
           (closedQ && child.QiduiBTShan < e.QiduiBTShan);
}

__device__ __forceinline__ Hand13Eval makeEvalFromDefs(int stdDefRaw, int btDefRaw, int j, int pairs, int odds, int quads, int openMelds) {
    int stdDef = stdDefRaw - j;
    if (stdDef < 1) stdDef = 1;
    int stdSh = stdDef - 1;
    int stdBT = (j == 0) ? (btDefRaw + 1) : imax(0, btDefRaw - (j - 1));

    Hand13Eval ev;
    ev.StdShanten = (int8_t)stdSh;
    ev.StdBTShanten = (int8_t)stdBT;
    ev.QiduiShanten = 99;
    ev.QiduiBTShan = 99;
    ev.StdBaotou = (j >= 1 && btDefRaw <= j - 1);
    ev.QiduiBaotou = false;
    ev.Jokers = (int8_t)j;
    ev.Pairs = (int8_t)pairs;
    ev.Quads = (int8_t)quads;

    if (openMelds == 0) {
        int k2 = imin(pairs, 7);
        int k1 = imin(odds, 7 - k2);
        int qDef = 14 - 2 * k2 - k1 - j;
        if (qDef < 1) qDef = 1;
        ev.QiduiShanten = (int8_t)(qDef - 1);

        int k2b = imin(pairs, 6);
        int k1b = imin(odds, 6 - k2b);
        if (j == 0) {
            ev.QiduiBTShan = (int8_t)((12 - 2 * k2b - k1b) + 1);
        } else {
            ev.QiduiBTShan = (int8_t)imax(0, (12 - 2 * k2b - k1b) - (j - 1));
        }
        ev.QiduiBaotou = (j >= 1 && odds <= j - 1);
    }
    ev.MinShanten = (int8_t)imin(ev.StdShanten, ev.QiduiShanten);
    ev.MinBTShanten = (int8_t)imin(ev.StdBTShanten, ev.QiduiBTShan);
    ev.Baotou = ev.StdBaotou || ev.QiduiBaotou;
    return ev;
}

__device__ Hand13Eval evalHand13(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                 const uint8_t* c, int openMelds) {
    int needMelds = 4 - openMelds;
    SuitDef sw = lookupSuit(suitTbl, c);
    SuitDef sb = lookupSuit(suitTbl, c + 9);
    SuitDef st = lookupSuit(suitTbl, c + 18);
    SuitDef sh = lookupHonor(honorTbl, c + 27);
    SuitDef wb = conv2(sw, sb);
    SuitDef th = conv2(st, sh);
    int stdDefRaw, btDefRaw;
    combineOne(wb, th, needMelds, stdDefRaw, btDefRaw);
    int pairs = 0, odds = 0, quads = 0;
    for (int t = 0; t < TILE_BAI; ++t) {
        int cnt = (int)c[t];
        pairs += cnt >> 1;
        odds += cnt & 1;
        if (cnt == 4) quads++;
    }
    return makeEvalFromDefs(stdDefRaw, btDefRaw, (int)c[TILE_BAI], pairs, odds, quads, openMelds);
}

__device__ Hand13Eval ctxEvalAfterDiscard(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                          const HandSuitCtx& ctx, const uint8_t* h14, int d, int openMelds) {
    int needMelds = 4 - openMelds;
    int j = (int)h14[TILE_BAI];
    int pairs = ctx.pairs, odds = ctx.odds, quads = ctx.quads;
    int stdDefRaw, btDefRaw;
    if (d == TILE_BAI) {
        j--;
        combineOne(ctx.suits[0], ctx.comp[0], needMelds, stdDefRaw, btDefRaw);
    } else {
        int oldCnt = (int)h14[d];
        int newCnt = oldCnt - 1;
        pairs += (newCnt >> 1) - (oldCnt >> 1);
        odds += (newCnt & 1) - (oldCnt & 1);
        if (oldCnt == 4) quads--;
        if (newCnt == 4) quads++;
        int su = tileSuit(d);
        SuitDef sd = (su < 3) ? lookupSuitDelta(suitTbl, h14 + su * 9, d % 9, -1)
                              : lookupHonorDelta(honorTbl, h14 + 27, d - 27, -1);
        combineOne(sd, ctx.comp[su], needMelds, stdDefRaw, btDefRaw);
    }
    return makeEvalFromDefs(stdDefRaw, btDefRaw, j, pairs, odds, quads, openMelds);
}

struct HuResult {
    bool CanHu;
    bool IsQidui;
    bool Baotou;
    bool BranchBaotou;
    bool HasFourBaiban;
    int16_t Fan;
    int8_t QiduiQuads;
};

__device__ HuResult ctxEvalHuAfterDraw(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                       const HandSuitCtx& ctx, const uint8_t* hand13, int draw,
                                       int openMelds, int chainCount, int chainPiao, int youCaiBiKao) {
    int j13 = (int)hand13[TILE_BAI];
    int needMelds = 4 - openMelds;
    int tmpStd, btDef13;
    combineOne(ctx.suits[0], ctx.comp[0], needMelds, tmpStd, btDef13);
    bool stdBT13 = (j13 >= 1 && btDef13 <= j13 - 1);
    bool qBT13 = (openMelds == 0 && j13 >= 1 && ctx.odds <= j13 - 1);

    int j14 = j13 + (draw == TILE_BAI ? 1 : 0);
    bool has4Bai = (j14 + chainPiao) == 4;
    int chainMult = 1 << chainCount;
    int baiMult = has4Bai ? 2 : 1;

    HuResult best;
    best.CanHu = false;
    best.IsQidui = false;
    best.Baotou = stdBT13 || qBT13;
    best.BranchBaotou = false;
    best.HasFourBaiban = has4Bai;
    best.Fan = 0;
    best.QiduiQuads = 0;

    int stdDef14, dummyBT;
    if (draw == TILE_BAI) {
        stdDef14 = tmpStd;
    } else {
        int su = tileSuit(draw);
        SuitDef sd = (su < 3) ? lookupSuitDelta(suitTbl, hand13 + su * 9, draw % 9, +1)
                              : lookupHonorDelta(honorTbl, hand13 + 27, draw - 27, +1);
        combineOne(sd, ctx.comp[su], needMelds, stdDef14, dummyBT);
    }
    if (stdDef14 <= j14) {
        bool stdLegal = (!youCaiBiKao) || j14 == 0 || stdBT13 || chainCount > 0;
        if (stdLegal) {
            int fan = chainMult * baiMult * (stdBT13 ? 2 : 1);
            best.CanHu = true;
            best.Fan = (int16_t)fan;
            best.IsQidui = false;
            best.BranchBaotou = stdBT13;
        }
    }

    if (openMelds == 0) {
        int odds14 = ctx.odds;
        int quads14 = ctx.quads;
        if (draw < TILE_BAI) {
            int oldCnt = (int)hand13[draw];
            int newCnt = oldCnt + 1;
            odds14 += (newCnt & 1) - (oldCnt & 1);
            if (newCnt == 4) quads14++;
        }
        if (odds14 <= j14) {
            if (j14 == 4 && odds14 == 0) quads14++;
            int fan = (1 << (1 + quads14)) * chainMult * baiMult * (qBT13 ? 2 : 1);
            if (!best.CanHu || fan > best.Fan || (fan == best.Fan && !best.IsQidui)) {
                best.CanHu = true;
                best.Fan = (int16_t)fan;
                best.IsQidui = true;
                best.QiduiQuads = (int8_t)quads14;
                best.BranchBaotou = qBT13;
            }
        }
    }
    return best;
}

__device__ __noinline__ HuResult evalHuFull(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                            const uint8_t* hand13, int draw, int openMelds, int chainCount, int chainPiao, int youCaiBiKao) {
    HandSuitCtx ctx;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx);
    return ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx, hand13, draw, openMelds, chainCount, chainPiao, youCaiBiKao);
}

__device__ __noinline__ bool isPiaoDiscard(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                           const uint8_t* hand14, bool preDrawBaotou, int openMelds) {
    if (!preDrawBaotou || hand14[TILE_BAI] == 0) return false;
    uint8_t after[34];
    for (int i = 0; i < 34; ++i) after[i] = hand14[i];
    after[TILE_BAI]--;
    return evalHand13(suitTbl, honorTbl, after, openMelds).Baotou;
}

// -------------------- V8 TableBelief (exact port of belief.go) --------------------

struct TableBelief {
    uint8_t Rem[34];
    int32_t TotalUnseen;
    float WallProb[34];
    float ExpOppJokers;
    float OppLambda[4];
    float OppFrozenLambda[4];
    float OppExpFan[4];
    float frozenFanDelta[4];
    int32_t OppHandSize[4];
    uint64_t OppDiscMask[4];
    int32_t OppLateMidCuts[4];
    float OppSuitWeight[4][4];
    float WinMult;
    float LossMult[4];
    float DealerKeepBonus;
    float DrawValue;
    float SurvTurn;
    float SurvFrozen;
    float OppLossTurn;
    float OppLossFrozen;
    float RiskScale;
};

__device__ __forceinline__ float beliefWinUtility(const TableBelief& b, const GpuView& v, int fan) {
    float u = b.WinMult * (float)fan;
    if (v.Seat == v.Dealer) {
        u += b.DealerKeepBonus;
    } else if (((v.Dealer + 1) & 3) == v.Seat) {
        u += 0.65f * b.DealerKeepBonus;
    } else {
        u += 0.20f * b.DealerKeepBonus;
    }
    return u;
}

__device__ __forceinline__ float beliefOppLossCost(const TableBelief& b, const GpuView& v, int oppSeat, float fan) {
    float lossCost = b.LossMult[oppSeat] * fan;
    if (v.Seat == v.Dealer) {
        lossCost += b.DealerKeepBonus;
    } else if (oppSeat == v.Dealer) {
        lossCost += 0.5f * b.DealerKeepBonus;
    } else if (((v.Dealer + 1) & 3) == v.Seat) {
        lossCost -= 0.65f * b.DealerKeepBonus;
    } else {
        lossCost -= 0.20f * b.DealerKeepBonus;
    }
    return lossCost;
}

__device__ __forceinline__ void opponentDrawRisk(const TableBelief& b, int s, bool frozen, float& lam, float& fan) {
    lam = frozen ? b.OppFrozenLambda[s] : b.OppLambda[s];
    fan = b.OppExpFan[s] + (frozen ? b.frozenFanDelta[s] : 0.0f);
}

__device__ float beliefEndgameLoss(const TableBelief& b, const GpuView& v, int remOppDraws, bool frozen) {
    if (remOppDraws <= 0) return b.DrawValue;
    if (remOppDraws > 3) remOppDraws = 3;
    float surv = 1.0f;
    float expLoss = 0.0f;
    for (int step = 1; step <= remOppDraws; ++step) {
        int o = (v.Seat + step) & 3;
        float lam, fan;
        opponentDrawRisk(b, o, frozen, lam, fan);
        float lossCost = beliefOppLossCost(b, v, o, fan);
        expLoss += surv * lam * lossCost;
        surv *= (1.0f - lam);
    }
    return surv * b.DrawValue - expLoss;
}

__device__ __noinline__ void buildBelief(const GpuView& v, TableBelief& b) {
    for (int s = 0; s < 4; ++s) {
        b.OppDiscMask[s] = 0ULL;
        b.OppLateMidCuts[s] = 0;
        b.OppLambda[s] = 0.0f;
        b.OppFrozenLambda[s] = 0.0f;
        b.OppExpFan[s] = 0.0f;
        b.frozenFanDelta[s] = 0.0f;
        b.OppHandSize[s] = 0;
        b.LossMult[s] = 0.0f;
        for (int su = 0; su < 4; ++su) b.OppSuitWeight[s][su] = 1.0f;
    }
    for (int t = 0; t < NUM_TILES; ++t) {
        b.Rem[t] = 4;
        b.WallProb[t] = 0.0f;
    }
    auto sub = [&](int t) {
        if (t >= 0 && t < NUM_TILES && b.Rem[t] > 0) b.Rem[t]--;
    };
    for (int t = 0; t < NUM_TILES; ++t) {
        for (int k = 0; k < (int)v.Hand[t]; ++k) sub(t);
    }
    for (int s = 0; s < 4; ++s) {
        int dl = v.DiscLen[s];
        for (int i = 0; i < dl; ++i) {
            int d = (int)v.Discards[s][i];
            sub(d);
            if (d >= 0 && d < NUM_TILES) b.OppDiscMask[s] |= (1ULL << d);
        }
        int mc = v.MeldCnt[s];
        for (int i = 0; i < mc; ++i) {
            int ml = (int)v.Melds[s][i].Len;
            for (int k = 0; k < ml; ++k) sub((int)v.Melds[s][i].Tiles[k]);
        }
    }

    int totalUnseen = 0;
    for (int t = 0; t < NUM_TILES; ++t) totalUnseen += (int)b.Rem[t];
    b.TotalUnseen = imax(totalUnseen, 1);

    int totalOppHand = 0, totalOppDiscards = 0;
    int oppBaiDiscards[4] = {0, 0, 0, 0};
    for (int s = 0; s < 4; ++s) {
        if (s == v.Seat) continue;
        int hSz = 13 - 3 * v.MeldCnt[s];
        if (hSz < 1) hSz = 1;
        b.OppHandSize[s] = hSz;
        totalOppHand += hSz;
        totalOppDiscards += v.DiscLen[s];
        for (int i = 0; i < v.DiscLen[s]; ++i) {
            if (v.Discards[s][i] == TILE_BAI) oppBaiDiscards[s]++;
        }
    }

    float W = (float)imax(v.WallRemaining, 1);
    float oppSeen = (float)imax(totalOppHand + totalOppDiscards, 1);
    float qBaiWall = W / (W + oppSeen);
    float baseWallFrac = W / (W + (float)imax(totalOppHand, 1));
    float alphaBai = qBaiWall / baseWallFrac;
    b.ExpOppJokers = (float)b.Rem[TILE_BAI] * (1.0f - qBaiWall);

    float progress = fminf(1.0f, (float)totalOppDiscards / 45.0f);
    float weights[34];
    float sumW = 0.0f;
    for (int t = 0; t < NUM_TILES; ++t) {
        float cnt = (float)b.Rem[t];
        if (cnt == 0.0f) { weights[t] = 0.0f; continue; }
        float w = cnt;
        if (t == TILE_BAI) {
            w *= alphaBai;
        } else {
            int discardedCnt = 0;
            uint64_t bit = 1ULL << t;
            for (int s = 0; s < 4; ++s) {
                if (s != v.Seat && (b.OppDiscMask[s] & bit)) discardedCnt++;
            }
            if (tileIsSuited(t)) {
                int r = t % 9;
                if (r >= 2 && r <= 6 && discardedCnt == 0) w *= (1.0f - 0.08f * progress);
                else if ((r == 0 || r == 8) && discardedCnt > 0) w *= (1.0f + 0.06f * progress);
            } else if (discardedCnt > 0) {
                w *= (1.0f + 0.08f * progress);
            }
        }
        weights[t] = w;
        sumW += w;
    }
    if (sumW > 0.0f) {
        float invW = 1.0f / sumW;
        for (int t = 0; t < NUM_TILES; ++t) b.WallProb[t] = weights[t] * invW;
    }

    float base = (float)imax(v.Config.BaseScore, 1);
    if (v.Seat == v.Dealer) {
        b.WinMult = 24.0f * base;
        for (int s = 0; s < 4; ++s) if (s != v.Seat) b.LossMult[s] = 8.0f * base;
    } else {
        b.WinMult = 10.0f * base;
        for (int s = 0; s < 4; ++s) {
            if (s == v.Seat) continue;
            b.LossMult[s] = (s == v.Dealer) ? (8.0f * base) : (1.0f * base);
        }
    }

    int remRounds = 0;
    if (v.TotalRounds > 0 && v.RoundNo > 0 && v.RoundNo < v.TotalRounds) {
        remRounds = v.TotalRounds - v.RoundNo;
    }
    b.DealerKeepBonus = DEALER_KEEP_BONUS_BASE * base * fminf(1.0f, (float)remRounds / 2.0f);
    if (v.Seat == v.Dealer) {
        b.DrawValue = b.DealerKeepBonus;
    } else {
        b.DrawValue = -0.33f * b.DealerKeepBonus;
    }

    b.RiskScale = 1.0f;
    if (v.TotalRounds > 1 && v.RoundNo >= v.TotalRounds - 1) {
        int myScore = v.Scores[v.Seat];
        int bestOpp = -2147483647, secondOpp = -2147483647;
        for (int s = 0; s < 4; ++s) {
            if (s == v.Seat) continue;
            int sc = v.Scores[s];
            if (sc > bestOpp) { secondOpp = bestOpp; bestOpp = sc; }
            else if (sc > secondOpp) { secondOpp = sc; }
        }
        float margin = (float)(myScore - bestOpp) / base;
        if (v.RoundNo == v.TotalRounds) {
            if (margin < -25.0f) b.RiskScale = 1.25f;
        } else if (margin < -45.0f && (float)(myScore - secondOpp) / base < -20.0f) {
            b.RiskScale = 1.12f;
        }
    }

    float perOppJokers = b.ExpOppJokers / 3.0f;
    b.SurvTurn = 1.0f;
    b.SurvFrozen = 1.0f;
    b.OppLossTurn = 0.0f;
    b.OppLossFrozen = 0.0f;

    for (int i = 0; i < 4; ++i) {
        int s = (v.Seat + i) & 3;
        if (s == v.Seat) continue;
        int mCnt = v.MeldCnt[s];
        int gCnt = 0;
        int suitMelds[4] = {0, 0, 0, 0};
        for (int k = 0; k < mCnt; ++k) {
            if (meldIsGang(v.Melds[s][k].Kind)) gCnt++;
            if (v.Melds[s][k].Len > 0 && v.Melds[s][k].Tiles[0] >= 0 && v.Melds[s][k].Tiles[0] < NUM_TILES) {
                suitMelds[tileSuit((int)v.Melds[s][k].Tiles[0])]++;
            }
        }
        int dCnt = v.DiscLen[s];
        if (dCnt > 0) {
            int suitDisc[4] = {0, 0, 0, 0};
            int suitedDiscTotal = 0, lateMidCuts = 0;
            int recentStart = imax(0, dCnt - 3);
            for (int idx = 0; idx < dCnt; ++idx) {
                int dt = (int)v.Discards[s][idx];
                if (dt < 0 || dt >= NUM_TILES) continue;
                int su = tileSuit(dt);
                suitDisc[su]++;
                if (su < 3) {
                    suitedDiscTotal++;
                    int rk = dt % 9;
                    if (idx >= recentStart && rk >= 2 && rk <= 6) lateMidCuts++;
                }
            }
            b.OppLateMidCuts[s] = lateMidCuts;
            float denom = (float)suitedDiscTotal + 4.5f;
            for (int su = 0; su < 3; ++su) {
                float frac = ((float)suitDisc[su] + 1.5f) / denom;
                float w = 1.0f + RIVER_SUIT_FEED_WEIGHT * 1.8f * (1.0f / 3.0f - frac) + RIVER_SUIT_FEED_WEIGHT * 0.30f * (float)suitMelds[su];
                b.OppSuitWeight[s][su] = clampf(w, 0.60f, 1.40f);
            }
            float hw = 1.0f;
            if (suitDisc[3] >= 3 && mCnt >= 1) hw -= 0.22f * RIVER_SUIT_FEED_WEIGHT;
            else if (dCnt >= 6 && suitDisc[3] == 0) hw += 0.15f * RIVER_SUIT_FEED_WEIGHT;
            b.OppSuitWeight[s][3] = clampf(hw, 0.70f, 1.30f);
        }

        float lam, lamF, fan;
        if (v.CatchPlay && v.GodDiscarderSeat == s) {
            lam = 0.85f;
            lamF = 0.85f;
            int piaoCount = imax(1, oppBaiDiscards[s]);
            fan = 4.0f * (float)(1 << imin(piaoCount - 1, 2));
        } else {
            float effProg = (float)dCnt + 2.75f * (float)mCnt + 1.1f * perOppJokers;
            float pTenpai = 1.0f / (1.0f + expf(-(effProg - LIVE_HAZ_PROG_SHIFT) / 2.7f));
            if (mCnt >= 4) {
                pTenpai = fmaxf(pTenpai, 0.80f);
            } else if (mCnt == 3) {
                pTenpai = fmaxf(pTenpai, fminf(0.88f, 0.40f + 0.040f * (float)dCnt));
                pTenpai = fminf(pTenpai, 0.88f);
            }
            float pBaotouGivenTenpai = fminf(0.32f, 0.14f * perOppJokers);
            float baseCond = (mCnt == 2) ? 0.125f : (mCnt >= 3 ? 0.165f : 0.105f);
            float condWin = (1.0f - pBaotouGivenTenpai) * baseCond + pBaotouGivenTenpai * 0.85f;
            if (mCnt >= 4) {
                float pHoldBai = fminf(0.55f, perOppJokers * 0.30f);
                condWin = pHoldBai * 0.90f + (1.0f - pHoldBai) * 0.055f;
            }
            lam = clampf(pTenpai * condWin, 0.002f, 0.32f);

            float freezeMult = clampf(FROZEN_HAZARD_RATIO + (1.0f - FROZEN_HAZARD_RATIO) * pTenpai * 0.65f, FROZEN_HAZARD_RATIO, 0.94f);
            lamF = lam * freezeMult;

            bool ordinary = !v.CatchPlay && oppBaiDiscards[s] == 0;
            float historical = 1.0f + 0.45f * (float)gCnt;
            fan = (OPP_FAN_BASE + OPP_FAN_PER_JOKER * perOppJokers) * historical;
            if (ordinary) {
                float legacy = fan;
                fan = OPP_FAN_BASE + OPP_FAN_PER_JOKER * perOppJokers;
                b.frozenFanDelta[s] = legacy - fan;
            }
            if (mCnt == 0) fan += 0.20f;
            if (oppBaiDiscards[s] > 0) {
                lam = fmaxf(lam, 0.25f);
                fan = fmaxf(fan, 2.5f);
            }
        }

        b.OppLambda[s] = lam;
        b.OppFrozenLambda[s] = lamF;
        b.OppExpFan[s] = fan;
        float lossCost = beliefOppLossCost(b, v, s, fan);
        float frozenCost = lossCost + b.LossMult[s] * b.frozenFanDelta[s];
        b.OppLossTurn += b.SurvTurn * lam * lossCost;
        b.OppLossFrozen += b.SurvFrozen * lamF * frozenCost;
        b.SurvTurn *= (1.0f - lam);
        b.SurvFrozen *= (1.0f - lamF);
    }
}

__device__ __noinline__ float feedingPenaltyDynamic(const TableBelief& b, const GpuView& v, int d, float selfDefMult) {
    if (d == TILE_BAI || d < 0 || d >= NUM_TILES || selfDefMult <= 0.0f) return 0.0f;
    float U = (float)b.TotalUnseen;
    if (U < 3.0f) return 0.0f;
    int rd = (int)b.Rem[d];
    int nextSeat = (v.Seat + 1) & 3;
    float totalPenalty = 0.0f;
    uint64_t dBit = 1ULL << d;

    for (int o = 0; o < 4; ++o) {
        if (o == v.Seat) continue;
        if (v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != o && v.GodDiscarderSeat != v.Seat) continue;
        float h = (float)b.OppHandSize[o];
        if (h < 2.0f) continue;

        float baseThreat = b.LossMult[o] * b.OppExpFan[o];
        if (v.Seat != v.Dealer && o != v.Dealer) baseThreat *= 0.85f;

        int mCnt = v.MeldCnt[o];
        float meldEagerness = 0.72f;
        if (mCnt > 0) {
            meldEagerness = 1.0f + 0.18f * (float)mCnt;
            if (mCnt == 2) meldEagerness *= 1.35f;
            else if (mCnt >= 3) meldEagerness *= 1.65f;
        }
        if (o == v.Dealer && selfDefMult > 1.0f && (mCnt >= 2 || b.OppLateMidCuts[o] >= 2)) {
            meldEagerness *= 1.25f;
        }

        // 1) Peng / Ming-Gang hypergeometric probability
        if (rd >= 2 && h >= 2.0f && U >= (float)rd) {
            float pPeng = 0.0f;
            if (rd == 2) {
                pPeng = (h * (h - 1.0f)) / (U * (U - 1.0f));
            } else if (rd == 3) {
                float denom = U * (U - 1.0f) * (U - 2.0f);
                float p2 = 3.0f * h * (h - 1.0f) * (U - h) / denom;
                float p3 = (h >= 3.0f) ? (h * (h - 1.0f) * (h - 2.0f) / denom) : 0.0f;
                pPeng = p2 + 1.8f * p3;
            } else if (rd == 4) {
                float denom = U * (U - 1.0f) * (U - 2.0f) * (U - 3.0f);
                if (denom > 0.0f) {
                    float p2 = 6.0f * h * (h - 1.0f) * (U - h) * (U - h - 1.0f) / denom;
                    float p3 = (h >= 3.0f) ? (4.0f * h * (h - 1.0f) * (h - 2.0f) * (U - h) / denom) : 0.0f;
                    pPeng = p2 + 1.8f * p3;
                }
            }
            if (b.OppDiscMask[o] & dBit) pPeng *= 0.15f;
            totalPenalty += pPeng * meldEagerness * b.OppSuitWeight[o][tileSuit(d)] * FEED_PENG_SCALE * baseThreat;
        }

        // 2) Chi probability for next seat
        if (o == nextSeat && tileIsSuited(d) && countChiMelds(v.Melds[o], v.MeldCnt[o]) < MAX_CHI_MELDS) {
            int rk = d % 9;
            float pNoChi = 1.0f;
            float ratio = fmaxf(0.0f, (U - h) / U);
            auto checkPair = [&](int t1, int t2) {
                float r1 = (float)b.Rem[t1];
                float r2 = (float)b.Rem[t2];
                if (r1 == 0.0f || r2 == 0.0f) return;
                float p1 = 1.0f - powf(ratio, r1);
                float p2 = 1.0f - powf(ratio, r2);
                float pPair = p1 * p2;
                if ((b.OppDiscMask[o] & (1ULL << t1)) || (b.OppDiscMask[o] & (1ULL << t2))) pPair *= 0.25f;
                pNoChi *= (1.0f - pPair);
            };
            if (rk >= 2) checkPair(d - 2, d - 1);
            if (rk >= 1 && rk <= 7) checkPair(d - 1, d + 1);
            if (rk <= 6) checkPair(d + 1, d + 2);
            float pChi = 1.0f - pNoChi;
            if (b.OppDiscMask[o] & dBit) pChi *= 0.25f;
            totalPenalty += pChi * meldEagerness * b.OppSuitWeight[o][tileSuit(d)] * FEED_CHI_SCALE * baseThreat;
        }
    }
    return totalPenalty * selfDefMult;
}

// -------------------- Pure-Math V8 Per-Lane Evaluators --------------------

__device__ __forceinline__ float piaoUpsideFactor(int j) {
    if (j >= 4) return 2.15f;
    if (j == 3) return 1.25f;
    if (j == 2) return 1.10f;
    if (j == 1) return 1.02f;
    return 1.0f;
}

__device__ float solveLinearChain(int T, int s, float pFirst, float pMid, float pLast, float pTenpaiWin,
                                  float surv, float oppLoss, float winUtil, float endVal) {
    if (T <= 0) return endVal;
    if (s > T) {
        float st = powf(surv, (float)T);
        float geom = (fabsf(1.0f - surv) < 1e-6f) ? (float)T : ((1.0f - st) / (1.0f - surv));
        return -oppLoss * geom + st * endVal;
    }
    if (s < 0) s = 0;
    if (s > 6) s = 6;
    pFirst = clampf(pFirst, 0.0f, 0.85f);
    pMid = clampf(pMid, 0.0f, 0.80f);
    pLast = clampf(pLast, 0.0f, 0.80f);
    pTenpaiWin = clampf(pTenpaiWin, 0.001f, 1.0f);

    float prob[7] = {0, 0, 0, 0, 0, 0, 0};
    prob[s] = 1.0f;
    float totalVal = 0.0f;

    for (int step = 0; step < T; ++step) {
        float alive = 0.0f;
        for (int k = 0; k <= s; ++k) alive += prob[k];
        if (alive < 1e-7f) break;
        totalVal -= alive * oppLoss;

        float nxt[7] = {0, 0, 0, 0, 0, 0, 0};
        if (prob[0] > 0.0f) {
            totalVal += prob[0] * surv * pTenpaiWin * winUtil;
            nxt[0] += prob[0] * surv * (1.0f - pTenpaiWin);
        }
        for (int k = 1; k <= s; ++k) {
            if (prob[k] <= 0.0f) continue;
            float pk = (k == s) ? pFirst : ((k == 1) ? pLast : pMid);
            nxt[k - 1] += prob[k] * surv * pk;
            nxt[k] += prob[k] * surv * (1.0f - pk);
        }
        for (int k = 0; k <= s; ++k) prob[k] = nxt[k];
    }
    float remAlive = 0.0f;
    for (int k = 0; k <= s; ++k) remAlive += prob[k];
    return totalVal + remAlive * endVal;
}

__device__ float evalBaotouFast(const GpuView& v, const TableBelief& b,
                                const Hand13Eval& e, int openMelds, int liveWall) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, false);
    float fan = 2.0f;
    if (e.QiduiBaotou && openMelds == 0) {
        float qFan = (float)(1 << (2 + imin((int)e.Quads, 3)));
        if (qFan > fan) fan = qFan;
    }
    if (e.Jokers == 4) fan *= 2.0f;
    float piaoBoost = 1.0f;
    if (liveWall >= 8) {
        piaoBoost += 0.85f * b.WallProb[TILE_BAI];
        if (e.Jokers >= 2) piaoBoost += 0.14f;
    }
    float winUtil = b.WinMult * fan * piaoBoost + (beliefWinUtility(b, v, 1) - b.WinMult);
    return b.SurvTurn * winUtil - b.OppLossTurn;
}

__device__ __forceinline__ float stockDrawWeight(const TableBelief& b, int t, int usedBai) {
    float pt = b.WallProb[t];
    if (t == TILE_BAI) {
        int rem = (int)b.Rem[t];
        if (rem <= usedBai) return 0.0f;
        if (usedBai) pt *= (float)(rem - usedBai) / (float)rem;
    }
    return pt;
}

// Non-recursive 3-tier evalBaotou13 (depth 0, 1, 2) with physical white-tile stock depletion.
__device__ __noinline__ float evalBaotou13_d0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              const GpuView& v, const TableBelief& b,
                                              const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, frozen);
    float surv = frozen ? b.SurvFrozen : b.SurvTurn;
    float oppLoss = frozen ? b.OppLossFrozen : b.OppLossTurn;
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        expDrawVal += pt * val;
        sumP += pt;
    }
    if (sumP > 0.0f) expDrawVal /= sumP;
    return surv * expDrawVal - oppLoss;
}

__device__ __noinline__ float evalBaotou13_d1(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              const GpuView& v, const TableBelief& b,
                                              const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, frozen);
    float surv = frozen ? b.SurvFrozen : b.SurvTurn;
    float oppLoss = frozen ? b.OppLossFrozen : b.OppLossTurn;
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d0(suitTbl, honorTbl, v, b, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, usedBai + (t == TILE_BAI));
                if (pVal > val) val = pVal;
            }
        }
        expDrawVal += pt * val;
        sumP += pt;
    }
    if (sumP > 0.0f) expDrawVal /= sumP;
    return surv * expDrawVal - oppLoss;
}

__device__ __noinline__ float evalBaotou13_d2(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              const GpuView& v, const TableBelief& b,
                                              const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, frozen);
    float surv = frozen ? b.SurvFrozen : b.SurvTurn;
    float oppLoss = frozen ? b.OppLossFrozen : b.OppLossTurn;
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, usedBai + (t == TILE_BAI));
                if (pVal > val) val = pVal;
            }
        }
        expDrawVal += pt * val;
        sumP += pt;
    }
    if (sumP > 0.0f) expDrawVal /= sumP;
    return surv * expDrawVal - oppLoss;
}

__device__ __noinline__ bool bestBaotouDiscardFrom14(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     const GpuView& v, const TableBelief& b,
                                                     const uint8_t* h14, int openMelds, int remWall, float& outBest) {
    if (h14[TILE_BAI] == 0) return false;
    HandSuitCtx ctx14;
    buildHandSuitCtx(suitTbl, honorTbl, h14, ctx14);
    float best = NEG_INF;
    bool found = false;
    for (int d = 0; d < TILE_BAI; ++d) {
        if (h14[d] == 0) continue;
        Hand13Eval ev = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        if (ev.Baotou) {
            float val = evalBaotouFast(v, b, ev, openMelds, remWall);
            if (val > best) { best = val; found = true; }
        }
    }
    outBest = best;
    return found;
}

__device__ __noinline__ bool bestBaotouUpgrade(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                               const GpuView& v, const TableBelief& b,
                                               const uint8_t* hand13, int draw, int openMelds, int remWall, float& outBest) {
    uint8_t h14[34];
    for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
    h14[draw]++;
    return bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, h14, openMelds, remWall, outBest);
}

__device__ __noinline__ bool bestChiBaotouUpgrade(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                  const GpuView& v, const TableBelief& b,
                                                  const uint8_t* hand13, int target, int openMelds, int remWall, float& outBest) {
    if (!tileIsSuited(target) || hand13[TILE_BAI] == 0) return false;
    int rk = target % 9;
    float best = NEG_INF;
    bool found = false;
    auto tryPair = [&](int c0, int c1) {
        if (hand13[c0] == 0 || hand13[c1] == 0) return;
        uint8_t hChi[34];
        for (int i = 0; i < 34; ++i) hChi[i] = hand13[i];
        hChi[c0]--; hChi[c1]--;
        float val;
        if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, hChi, openMelds + 1, remWall, val) && val > best) {
            best = val; found = true;
        }
    };
    if (rk >= 2) tryPair(target - 2, target - 1);
    if (rk >= 1 && rk <= 7) tryPair(target - 1, target + 1);
    if (rk <= 6) tryPair(target + 1, target + 2);
    outBest = best;
    return found;
}

__device__ __noinline__ void measureBranchAcceptance(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     const TableBelief& b,
                                                     const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed,
                                                     float& pStd, float& pBT, float& pQ, float& pQBT) {
    int needMelds = 4 - openMelds;
    SuitDef sw = lookupSuit(suitTbl, hand13);
    SuitDef sb = lookupSuit(suitTbl, hand13 + 9);
    SuitDef st = lookupSuit(suitTbl, hand13 + 18);
    SuitDef sh = lookupHonor(honorTbl, hand13 + 27);
    SuitDef p01 = conv2(sw, sb);
    SuitDef p23 = conv2(st, sh);
    SuitDef c0 = conv2(sb, p23);
    SuitDef c1 = conv2(sw, p23);
    SuitDef c2 = conv2(sh, p01);
    SuitDef c3 = conv2(st, p01);

    int baseStdDef, baseBTDef;
    combineOne(sw, c0, needMelds, baseStdDef, baseBTDef);
    int j = (int)hand13[TILE_BAI];

    float pBai = b.WallProb[TILE_BAI];
    pStd = pBai;
    pBT = pBai;
    pQ = (openMelds == 0) ? pBai : 0.0f;
    pQBT = (openMelds == 0) ? pBai : 0.0f;

    bool applyQiduiMeldDamp = (openMelds == 0 && e.QiduiShanten <= 2);
    if (applyQiduiMeldDamp) {
        int deadSingles = 0;
        for (int x = 0; x < TILE_BAI; ++x) {
            if ((hand13[x] & 1) == 1 && b.Rem[x] == 0) deadSingles++;
        }
        applyQiduiMeldDamp = (e.QiduiShanten < e.StdShanten && deadSingles == 0);
    }

    for (int t = 0; t < TILE_BAI; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        if (openMelds == 0 && (hand13[t] & 1) == 1) {
            pQ += pt;
            pQBT += pt;
        }
        if (!isTileRelevant(hand13, t)) continue;
        int su = tileSuit(t);
        SuitDef sd = (su < 3) ? lookupSuitDelta(suitTbl, hand13 + su * 9, t % 9, +1)
                              : lookupHonorDelta(honorTbl, hand13 + 27, t - 27, +1);
        int newStdDef, newBTDef;
        if (su == 0) combineOne(sd, c0, needMelds, newStdDef, newBTDef);
        else if (su == 1) combineOne(sd, c1, needMelds, newStdDef, newBTDef);
        else if (su == 2) combineOne(sd, c2, needMelds, newStdDef, newBTDef);
        else combineOne(sd, c3, needMelds, newStdDef, newBTDef);
        bool stdImp = newStdDef < baseStdDef;
        bool btImp = newBTDef < baseBTDef;
        if (stdImp) pStd += pt;
        if (btImp) pBT += pt;

        if (stdImp || btImp) {
            float mob = discardMobility(t);
            float meldBonus = 0.0f;
            if (hand13[t] >= 2) meldBonus += 1.25f * pt * mob;
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) meldBonus += 0.45f * pt * mob;
            if (applyQiduiMeldDamp) meldBonus *= 0.45f;
            if (stdImp) pStd += meldBonus;
            if (btImp && j >= 1) pBT += meldBonus * 0.85f;
        }
    }
}

__device__ __noinline__ float evalTenpai13_static(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                  const GpuView& v, const TableBelief& b,
                                                  const uint8_t* hand13, int openMelds, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    float pWin = 0.0f, sumWinVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        sumP += pt;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao);
        if (hr.CanHu) {
            pWin += pt;
            sumWinVal += pt * beliefWinUtility(b, v, hr.Fan);
        }
    }
    if (sumP > 0.0f && sumP < 0.999f) {
        float inv = 1.0f / sumP;
        pWin *= inv;
        sumWinVal *= inv;
    }
    const float sumTake = sumWinVal;
    float pExit = pWin;
    if (pExit > 0.98f) {
        float sc = 0.98f / pExit;
        pExit = 0.98f;
        sumWinVal *= sc;
    }
    float val = 0.0f, reach = 1.0f;
    for (int k = 1; k <= T; ++k) {
        const bool last = (k == T);
        val += reach * (b.SurvTurn * (last ? sumTake : sumWinVal) - b.OppLossTurn);
        reach *= b.SurvTurn * (1.0f - (last ? pWin : pExit));
    }
    return val + reach * beliefEndgameLoss(b, v, liveWall - 4 * T, false);
}

__device__ __noinline__ float bestStaticWaitSwitch(const uint64_t* suitTbl, const uint64_t* honorTbl,
                                                   const GpuView& v, const TableBelief& b, const HandSuitCtx& ctx13,
                                                   const uint8_t* hand13, int t, int openMelds, int wall, float best) {
    uint8_t h14[34];
    for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
    h14[t]++;
    HandSuitCtx ctx14;
    ctxWithTileAdded(suitTbl, honorTbl, ctx13, hand13, t, ctx14);
    #pragma unroll 1
    for (int d = 0; d < TILE_BAI; ++d) {
        if (!h14[d] || d == t) continue;
        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        if (en.MinShanten != 0) continue;
        h14[d]--;
        float val = evalTenpai13_static(suitTbl, honorTbl, v, b, h14, openMelds, wall);
        h14[d]++;
        if (val > best) best = val;
    }
    return best;
}

__device__ __noinline__ float evalTenpai13_full(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                const GpuView& v, const TableBelief& b,
                                                const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);

    float pWin = 0.0f, sumWinVal = 0.0f, sumTake = 0.0f;
    float pUp = 0.0f, sumUpVal = 0.0f;
    bool canUpgradeBT = (e.MinBTShanten == 1 && T >= 2);
    int midWall = imax(4, liveWall - 4 * imin(T - 1, 2));
    float sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        sumP += pt;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao);
        if (hr.CanHu) {
            float wVal = beliefWinUtility(b, v, hr.Fan);
            sumTake += pt * wVal;
            if (liveWall >= 8 && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal) && btVal > wVal) {
                    wVal = btVal;
                }
            }
            pWin += pt;
            sumWinVal += pt * wVal;
        } else if (canUpgradeBT && (t == TILE_BAI || isTileRelevant(hand13, t))) {
            float btVal;
            if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal)) {
                pUp += pt;
                sumUpVal += pt * btVal;
            }
        }
    }
    if (sumP > 0.0f && sumP < 0.999f) {
        float inv = 1.0f / sumP;
        pWin *= inv; sumWinVal *= inv; pUp *= inv; sumUpVal *= inv; sumTake *= inv;
    }

    const float pTake = pWin;
    // S2: Opponent discard peng/chi directly into Baotou from 0-shanten.
    if (canUpgradeBT && hand13[TILE_BAI] > 0) {
        for (int t = 0; t < TILE_BAI; ++t) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                uint8_t hPeng[34];
                for (int i = 0; i < 34; ++i) hPeng[i] = hand13[i];
                hPeng[t] -= 2;
                float btVal;
                if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, hPeng, openMelds + 1, midWall, btVal)) {
                    float pM = fminf(0.24f, 3.0f * pt * mob * TENPAI_MELD_BT_SCALE);
                    pUp += pM;
                    sumUpVal += pM * btVal;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) {
                float btVal;
                if (bestChiBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal)) {
                    float pM = fminf(0.12f, pt * mob * TENPAI_MELD_BT_SCALE);
                    pUp += pM;
                    sumUpVal += pM * btVal;
                }
            }
        }
    }

    // S6: Exact 1-step narrow-wait expansion.
    if (pWin < 0.095f && T >= 3) {
        float curStatic = evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, midWall);
        for (int t = 0; t < TILE_BAI; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4 || !isTileRelevant(hand13, t)) continue;
            if (ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao).CanHu) continue;
            if (canUpgradeBT) {
                float dummy;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, dummy)) continue;
            }
            float bestSwitch = bestStaticWaitSwitch(suitTbl, honorTbl, v, b, ctx13, hand13, t, openMelds, midWall, curStatic);
            if (bestSwitch > curStatic + 0.5f) {
                pUp += pt;
                sumUpVal += pt * bestSwitch;
            }
        }
    }

    float pExit = pWin + pUp;
    if (pExit > 0.98f) {
        float sc = 0.98f / pExit;
        pExit = 0.98f;
        sumWinVal *= sc;
        sumUpVal *= sc;
    }
    float val = 0.0f, reach = 1.0f;
    for (int k = 1; k <= T; ++k) {
        if (k < T) {
            val += reach * (b.SurvTurn * (sumWinVal + sumUpVal) - b.OppLossTurn);
            reach *= b.SurvTurn * (1.0f - pExit);
        } else {
            val += reach * (b.SurvTurn * sumTake - b.OppLossTurn);
            reach *= b.SurvTurn * (1.0f - pTake);
        }
    }
    return val + reach * beliefEndgameLoss(b, v, liveWall - 4 * T, false);
}

__device__ __noinline__ float evalBaotouBranchOnly(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                   const GpuView& v, const TableBelief& b,
                                                   const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    float pStd, pBT, pQ, pQBT;
    measureBranchAcceptance(suitTbl, honorTbl, b, hand13, e, openMelds, chiUsed, pStd, pBT, pQ, pQBT);
    float endVal = beliefEndgameLoss(b, v, liveWall - 4 * T, false);
    int j = e.Jokers;
    float piaoFactor = piaoUpsideFactor(j);
    float best = NEG_INF;

    if (e.StdBTShanten <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        float btFan = 2.0f * piaoFactor;
        float btWinUtil = b.WinMult * btFan + (beliefWinUtility(b, v, 1) - b.WinMult);
        float pMidBT = 0.115f, pLastBT = 0.095f;
        float pFirstBT = pBT;
        if (j == 0) {
            pLastBT = b.WallProb[TILE_BAI];
            if (e.StdBTShanten == 1) pFirstBT = b.WallProb[TILE_BAI];
        }
        float vBT = solveLinearChain(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90f, b.SurvTurn, b.OppLossTurn, btWinUtil, endVal);
        if (vBT > best) best = vBT;
    }

    if (openMelds == 0 && e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        float quadMult = (float)(1 << imin((int)e.Quads, 3));
        float qbtFan = 4.0f * quadMult * piaoFactor;
        float qbtWinUtil = b.WinMult * qbtFan + (beliefWinUtility(b, v, 1) - b.WinMult);
        float qScale = (j >= 1) ? QIDUI_RATE_SCALE : 1.0f;
        float pMidQBT = 0.085f * qScale;
        float pLastQ = 0.065f * qScale;
        float pFirstQBT = pQBT;
        if (j == 0) {
            pLastQ = b.WallProb[TILE_BAI];
            if (e.QiduiBTShan == 1) pFirstQBT = b.WallProb[TILE_BAI];
        }
        float vQBT = solveLinearChain(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQ, 0.90f, b.SurvTurn, b.OppLossTurn, qbtWinUtil, endVal);
        if (vQBT > best) best = vQBT;
    }
    return best;
}

__device__ __noinline__ float evalAnalyticalV0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                               const GpuView& v, const TableBelief& b,
                                               const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (e.Baotou) return evalBaotou13_d1(suitTbl, honorTbl, v, b, hand13, openMelds, 0, 0, liveWall, false);
    if (e.MinShanten == 0) return evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, liveWall);

    float pStd, pBT, pQ, pQBT;
    measureBranchAcceptance(suitTbl, honorTbl, b, hand13, e, openMelds, chiUsed, pStd, pBT, pQ, pQBT);
    float endVal = beliefEndgameLoss(b, v, liveWall - 4 * T, false);
    int j = e.Jokers;
    float piaoFactor = piaoUpsideFactor(j);

    float vStd = NEG_INF;
    if (!(v.Config.YouCaiBiKao && j > 0)) {
        int stdFan = (j >= 4) ? 2 : 1;
        float stdWinUtil = beliefWinUtility(b, v, stdFan);
        vStd = solveLinearChain(T, e.StdShanten, pStd, 0.22f, 0.16f, 0.105f, b.SurvTurn, b.OppLossTurn, stdWinUtil, endVal);
    }

    float vBT = NEG_INF;
    if (e.StdBTShanten <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        float btFan = 2.0f * piaoFactor;
        float btWinUtil = b.WinMult * btFan + (beliefWinUtility(b, v, 1) - b.WinMult);
        float pMidBT = 0.115f, pLastBT = 0.095f;
        float pFirstBT = pBT;
        if (j == 0) {
            pLastBT = b.WallProb[TILE_BAI];
            if (e.StdBTShanten == 1) pFirstBT = b.WallProb[TILE_BAI];
        }
        vBT = solveLinearChain(T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90f, b.SurvTurn, b.OppLossTurn, btWinUtil, endVal);
    }

    float vQ = NEG_INF, vQBT = NEG_INF;
    if (openMelds == 0 && e.QiduiShanten <= 4) {
        float quadMult = (float)(1 << imin((int)e.Quads, 3));
        float qFan = 2.0f * quadMult * (j == 4 ? 2.0f : 1.0f);
        float qWinUtil = b.WinMult * qFan + (beliefWinUtility(b, v, 1) - b.WinMult);
        float qScale = (j >= 1) ? QIDUI_RATE_SCALE : 1.0f;
        float pMidQ = 0.13f * qScale, pLastQ = 0.09f * qScale, pWinQ = 0.055f * qScale;
        vQ = solveLinearChain(T, e.QiduiShanten, pQ, pMidQ, pLastQ, pWinQ, b.SurvTurn, b.OppLossTurn, qWinUtil, endVal);

        if (e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
            float qbtFan = 4.0f * quadMult * piaoFactor;
            float qbtWinUtil = b.WinMult * qbtFan + (beliefWinUtility(b, v, 1) - b.WinMult);
            float pMidQBT = 0.085f * qScale;
            float pLastQBT = 0.065f * qScale;
            float pFirstQBT = pQBT;
            if (j == 0) {
                pLastQBT = b.WallProb[TILE_BAI];
                if (e.QiduiBTShan == 1) pFirstQBT = b.WallProb[TILE_BAI];
            }
            vQBT = solveLinearChain(T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQBT, 0.90f, b.SurvTurn, b.OppLossTurn, qbtWinUtil, endVal);
        }
    }

    float vals[4] = {vStd, vBT, vQ, vQBT};
    float best1 = NEG_INF, best2 = NEG_INF;
    for (int i = 0; i < 4; ++i) {
        if (vals[i] > best1) { best2 = best1; best1 = vals[i]; }
        else if (vals[i] > best2) { best2 = vals[i]; }
    }
    if (best2 > -1e20f && best1 - best2 < 10.0f) {
        float gap = best1 - best2;
        best1 += 0.08f * fmaxf(0.0f, 1.0f - gap / 10.0f) * fmaxf(0.0f, best2 - b.DrawValue);
    }
    return best1;
}

__device__ __noinline__ float evalV0WithEval(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                             const GpuView& v, const TableBelief& b,
                                             const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (e.Baotou) return evalBaotouFast(v, b, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        float vTenpai = evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    return evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
}

__device__ __noinline__ float evalV1(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                     const GpuView& v, const TableBelief& b,
                                     const uint8_t* hand13, int openMelds, int chiUsed, int liveWall) {
    Hand13Eval e = evalHand13(suitTbl, honorTbl, hand13, openMelds);
    if (e.Baotou) return evalBaotou13_d2(suitTbl, honorTbl, v, b, hand13, openMelds, 0, 0, liveWall, false);
    if (e.MinShanten == 0) {
        float vTenpai = evalTenpai13_full(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (T == 1) return b.SurvTurn * beliefEndgameLoss(b, v, liveWall - 4, false) - b.OppLossTurn;
    if (e.MinShanten > 3) return evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);

    int nextWall = liveWall - 4;
    float baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, nextWall);
    bool checkQidui = (openMelds == 0);
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    uint8_t workH[34];
    #pragma unroll 1
    for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    HandSuitCtx workCtx;

    float expDraw = 0.0f, sumP = 0.0f;
    #pragma unroll 1
    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        sumP += pt;
        float valT = baseStay;
        if (isTileRelevant(hand13, t)) {
            workH[t]++;
            ctxWithTileAdded(suitTbl, honorTbl, ctx13, hand13, t, workCtx);
            #pragma unroll 1
            for (int d = 0; d < TILE_BAI; ++d) {
                if (workH[d] == 0 || d == t) continue;
                Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                bool imp = branchGain(e, en, checkQidui) ||
                           (en.MinShanten < e.MinShanten) ||
                           (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                           (checkQidui && en.QiduiShanten < e.QiduiShanten);
                if (!imp) continue;
                workH[d]--;
                float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, nextWall);
                workH[d]++;
                if (vn > valT) valT = vn;
            }
            workH[t]--;
        }
        expDraw += pt * valT;
    }
    if (sumP > 0.0f) expDraw /= sumP;

    float expNext = expDraw;
    bool qiduiProtected = checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten;
    if (e.MinShanten <= 2 && !qiduiProtected) {
        float pClaim = 0.0f, claimVal = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < TILE_BAI; ++t) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                workH[t] -= 2;
                buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                float bestM = expDraw;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if (en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * V1_MELD_SCALE);
                    pClaim += pm;
                    claimVal += pm * bestM;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t)) {
                int rk = t % 9;
                float bestM = expDraw;
                int cPairs[3][2];
                int nPairs = 0;
                if (rk >= 2 && hand13[t - 2] > 0 && hand13[t - 1] > 0) { cPairs[nPairs][0] = t - 2; cPairs[nPairs][1] = t - 1; nPairs++; }
                if (rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && hand13[t + 1] > 0) { cPairs[nPairs][0] = t - 1; cPairs[nPairs][1] = t + 1; nPairs++; }
                if (rk <= 6 && hand13[t + 1] > 0 && hand13[t + 2] > 0) { cPairs[nPairs][0] = t + 1; cPairs[nPairs][1] = t + 2; nPairs++; }
                #pragma unroll 1
                for (int pi = 0; pi < nPairs; ++pi) {
                    int c0 = cPairs[pi][0], c1 = cPairs[pi][1];
                    workH[c0]--; workH[c1]--;
                    buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                    #pragma unroll 1
                    for (int d = 0; d < TILE_BAI; ++d) {
                        if (workH[d] == 0) continue;
                        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                        if (en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * V1_MELD_SCALE);
                    pClaim += pm;
                    claimVal += pm * bestM;
                }
            }
        }
        if (pClaim > 0.0f) {
            if (pClaim > 0.65f) {
                float sc = 0.65f / pClaim;
                pClaim = 0.65f;
                claimVal *= sc;
            }
            expNext = claimVal + (1.0f - pClaim) * expDraw;
        }
    }
    return b.SurvTurn * expNext - b.OppLossTurn;
}

__device__ __noinline__ float evalV1Core(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                         const GpuView& v, const TableBelief& b,
                                         const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    if (e.Baotou) return evalBaotouFast(v, b, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        bool checkUp = (e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0));
        float vTenpai = checkUp ? evalTenpai13_full(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall)
                                : evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (T == 1) return b.SurvTurn * beliefEndgameLoss(b, v, liveWall - 4, false) - b.OppLossTurn;
    if (e.MinShanten > 1) return evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);

    int nextWall = liveWall - 4;
    float baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, nextWall);
    bool checkQidui = (openMelds == 0);
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    uint8_t workH[34];
    #pragma unroll 1
    for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    HandSuitCtx workCtx;

    float expDraw = 0.0f, sumP = 0.0f;
    #pragma unroll 1
    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        sumP += pt;
        float valT = baseStay;
        if (isTileRelevant(hand13, t)) {
            workH[t]++;
            ctxWithTileAdded(suitTbl, honorTbl, ctx13, hand13, t, workCtx);
            #pragma unroll 1
            for (int d = 0; d < TILE_BAI; ++d) {
                if (workH[d] == 0 || d == t) continue;
                Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                bool imp = branchGain(e, en, checkQidui) ||
                           (en.MinShanten == 0) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                           (checkQidui && en.QiduiShanten < e.QiduiShanten);
                if (!imp) continue;
                workH[d]--;
                float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, nextWall);
                workH[d]++;
                if (vn > valT) valT = vn;
            }
            workH[t]--;
        }
        expDraw += pt * valT;
    }
    if (sumP > 0.0f) expDraw /= sumP;

    float expNext = expDraw;
    bool qiduiProtected = checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten;
    if (!qiduiProtected) {
        float pClaim = 0.0f, claimVal = 0.0f;
        #pragma unroll 1
        for (int t = 0; t < TILE_BAI; ++t) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                workH[t] -= 2;
                buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                float bestM = expDraw;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if (en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * V1_MELD_SCALE);
                    pClaim += pm;
                    claimVal += pm * bestM;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t)) {
                int rk = t % 9;
                float bestM = expDraw;
                int cPairs[3][2];
                int nPairs = 0;
                if (rk >= 2 && hand13[t - 2] > 0 && hand13[t - 1] > 0) { cPairs[nPairs][0] = t - 2; cPairs[nPairs][1] = t - 1; nPairs++; }
                if (rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && hand13[t + 1] > 0) { cPairs[nPairs][0] = t - 1; cPairs[nPairs][1] = t + 1; nPairs++; }
                if (rk <= 6 && hand13[t + 1] > 0 && hand13[t + 2] > 0) { cPairs[nPairs][0] = t + 1; cPairs[nPairs][1] = t + 2; nPairs++; }
                #pragma unroll 1
                for (int pi = 0; pi < nPairs; ++pi) {
                    int c0 = cPairs[pi][0], c1 = cPairs[pi][1];
                    workH[c0]--; workH[c1]--;
                    buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                    #pragma unroll 1
                    for (int d = 0; d < TILE_BAI; ++d) {
                        if (workH[d] == 0) continue;
                        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                        if (en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * V1_MELD_SCALE);
                    pClaim += pm;
                    claimVal += pm * bestM;
                }
            }
        }
        if (pClaim > 0.0f) {
            if (pClaim > 0.65f) {
                float sc = 0.65f / pClaim;
                pClaim = 0.65f;
                claimVal *= sc;
            }
            expNext = claimVal + (1.0f - pClaim) * expDraw;
        }
    }
    return b.SurvTurn * expNext - b.OppLossTurn;
}

// Match Go's relative eight-FP32-epsilon band for V0 surrogate selection.
__device__ __forceinline__ bool betterV0Child(float challenger, float incumbent) {
    return challenger > incumbent && (challenger - incumbent > 0x1p-20f * fmaxf(1.0f, fabsf(challenger)));
}

__device__ __noinline__ float v2DrawChild(const uint64_t* suitTbl, const uint64_t* honorTbl,
                                          const GpuView& v, const TableBelief& b, const Hand13Eval& e,
                                          const HandSuitCtx& ctx14, uint8_t* h14, int t, int openMelds, int chiUsed,
                                          int nextWall, bool checkQidui, float stay) {
    int bestD = -1;
    float bestScore = NEG_INF;
    #pragma unroll 1
    for (int d = 0; d < TILE_BAI; ++d) {
        if (!h14[d] || d == t) continue;
        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        if (!(branchGain(e, en, checkQidui) ||
              en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten ||
              (checkQidui && en.QiduiShanten < e.QiduiShanten))) continue;
        h14[d]--;
        float score = evalV0WithEval(suitTbl, honorTbl, v, b, h14, en, openMelds, chiUsed, nextWall);
        h14[d]++;
        if (bestD < 0 || betterV0Child(score, bestScore)) {
            bestD = d;
            bestScore = score;
        }
    }
    if (bestD >= 0) {
        h14[bestD]--;
        float value = evalV1(suitTbl, honorTbl, v, b, h14, openMelds, chiUsed, nextWall);
        h14[bestD]++;
        if (value > stay) stay = value;
    }
    return stay;
}

__device__ __noinline__ float bestDiscardV0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                            const GpuView& v, const TableBelief& b,
                                            const uint8_t* h14, int openMelds, int chiUsed, int liveWall) {
    HandSuitCtx ctx14;
    buildHandSuitCtx(suitTbl, honorTbl, h14, ctx14);
    float best = NEG_INF;
    uint8_t h13[34];
    for (int i = 0; i < 34; ++i) h13[i] = h14[i];
    for (int d = 0; d < TILE_BAI; ++d) {
        if (h14[d] == 0) continue;
        h13[d]--;
        Hand13Eval ev = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        float val = evalV0WithEval(suitTbl, honorTbl, v, b, h13, ev, openMelds, chiUsed, liveWall);
        h13[d]++;
        if (val > best) best = val;
    }
    if (best <= -1e20f && h14[TILE_BAI] > 0) {
        h13[TILE_BAI]--;
        Hand13Eval ev = evalHand13(suitTbl, honorTbl, h13, openMelds);
        return evalV0WithEval(suitTbl, honorTbl, v, b, h13, ev, openMelds, chiUsed, liveWall);
    }
    return best;
}

// One immediate replacement draw: zero opponent turns and no standalone gang payment.
__device__ __forceinline__ float gangDrawValue(const uint64_t* suitTbl, const uint64_t* honorTbl,
                                               const GpuView& v, const TableBelief& b, const uint8_t* h,
                                               const HandSuitCtx& ctx, const Hand13Eval& e, int open, int chi, int chain, int piao,
                                               int remWall, int t, bool allowPiao) {
    HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx, h, t, open, chain, piao, v.Config.YouCaiBiKao);
    if (e.Baotou) {
        float val = beliefWinUtility(b, v, hr.Fan);
        if (allowPiao && remWall >= 4 && (t == TILE_BAI || h[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = h[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, open)) {
                h14[TILE_BAI]--;
                float pv = evalBaotou13_d1(suitTbl, honorTbl, v, b, h14, open, chain + 1, piao + 1, remWall, true, t == TILE_BAI);
                if (pv > val) val = pv;
            }
        }
        return val;
    }
    float best = hr.CanHu ? beliefWinUtility(b, v, hr.Fan) : NEG_INF;
    if (!hr.CanHu || hr.Fan <= 2) {
        uint8_t h14[34];
        for (int i = 0; i < 34; ++i) h14[i] = h[i];
        h14[t]++;
        float dv = bestDiscardV0(suitTbl, honorTbl, v, b, h14, open, chi, remWall);
        if (dv > best) best = dv;
    }
    return best;
}

__device__ __forceinline__ bool allowMingGang(const Hand13Eval& e, const Hand13Eval& cur, int open) {
    if (e.Baotou) return true;
    if (e.MinShanten > 0) return false;
    return open != 0 || cur.QiduiShanten > 1;
}

__device__ float postMeldDefMult(const GpuView& v, const Hand13Eval& en) {
    if (en.MinShanten == 0 || en.Baotou || en.Jokers >= 2) return 0.85f;
    if (en.MinShanten >= 2 && en.Jokers == 0) {
        int oppDisc = 0;
        for (int o = 0; o < 4; ++o) if (o != v.Seat) oppDisc += v.DiscLen[o];
        float prog = clampf((float)oppDisc / 36.0f, 0.25f, 1.0f);
        return 1.0f + DEFENSE_FEED_SCALE * prog;
    }
    return 1.0f;
}

__device__ int fallbackDiscard(const GpuView& v) {
    if (v.DrawnTile != NO_TILE && v.Hand[v.DrawnTile] > 0) return v.DrawnTile;
    for (int t = 0; t < TILE_BAI; ++t) if (v.Hand[t] > 0) return t;
    return TILE_BAI;
}

struct ChiChoice {
    float value;
    int first, second;
};

__device__ __forceinline__ bool chiOptionAt(const uint8_t* hand, int target, int option, int& a, int& b) {
    int rk = target % 9;
    if (option == 0) {
        if (rk < 2) return false;
        a = target - 2; b = target - 1;
    } else if (option == 1) {
        if (rk < 1 || rk > 7) return false;
        a = target - 1; b = target + 1;
    } else {
        if (rk > 6) return false;
        a = target + 1; b = target + 2;
    }
    return hand[a] && hand[b];
}

__device__ __forceinline__ uint64_t postGangMask(const GpuView& v, const uint8_t* h, int kind) {
    if (viewLiveWall(v) <= 0 || (v.CatchPlay && v.GodDiscarderSeat != v.Seat) || v.MeldCnt[v.Seat] >= 4) return 0;
    uint64_t mask = 0;
    for (int t = 0; t < TILE_BAI; ++t) {
        if (h[t] == 4) mask |= 1ULL << t;
    }
    for (int i = 0; i < v.MeldCnt[v.Seat]; ++i) {
        const GpuMeld& m = v.Melds[v.Seat][i];
        int t = (int)m.Tiles[0];
        if (m.Kind == MELD_PENG && t >= 0 && t < TILE_BAI && h[t] && !(kind == MELD_PENG && t == v.LastDiscard))
            mask |= 1ULL << t;
    }
    return mask;
}

struct ClaimUndo {
    int target, from, phase, drawn, preBT, chain, piao, stated;
    GpuMeld spare;
};

__device__ __forceinline__ int postClaimSource(const GpuView& v, int kind) {
    int from = v.LastDiscardSeat;
    if (from == -1 && kind == MELD_CHI && v.Phase == 2) from = (v.Seat + 3) & 3;
    if (from == -1) {
        for (int i = 0; i < 4; ++i) {
            if (i == v.Seat || !v.DiscLen[i] || v.Discards[i][v.DiscLen[i] - 1] != v.LastDiscard) continue;
            if (from != -1) return -1;
            from = i;
        }
    }
    if (from < 0 || from >= 4 || from == v.Seat || !v.DiscLen[from] ||
        v.Discards[from][v.DiscLen[from] - 1] != v.LastDiscard ||
        (kind == MELD_CHI && from != ((v.Seat + 3) & 3))) return -1;
    return from;
}

__device__ __forceinline__ ClaimUndo applyResponseClaim(GpuView& v, int kind, int c0, int c1, bool wasBT, int from) {
    const int seat = v.Seat, target = v.LastDiscard;
    const int n = v.MeldCnt[seat];
    ClaimUndo u = {target, from, v.Phase, v.DrawnTile, v.PreDrawBaotou, v.ChainCount, v.ChainPiao, v.LastDiscardSeat, v.Melds[seat][n]};
    --v.DiscLen[from];
    --v.Hand[c0]; --v.Hand[c1];
    v.Melds[seat][n] = {(uint8_t)kind, 3, (int8_t)from, 0, {(int8_t)c0, (int8_t)target, (int8_t)c1, NO_TILE}};
    ++v.MeldCnt[seat];
    v.Phase = 0;
    v.DrawnTile = v.LastDiscard = v.LastDiscardSeat = NO_TILE;
    if (!(v.CatchPlay && v.GodDiscarderSeat == seat)) {
        v.ChainCount = v.ChainPiao = 0;
        v.PreDrawBaotou = wasBT;
    }
    return u;
}

__device__ __forceinline__ void undoResponseClaim(GpuView& v, const ClaimUndo& u, int c0, int c1) {
    ++v.DiscLen[u.from];
    ++v.Hand[c0]; ++v.Hand[c1];
    v.Melds[v.Seat][--v.MeldCnt[v.Seat]] = u.spare;
    v.Phase = u.phase;
    v.LastDiscard = u.target; v.LastDiscardSeat = u.stated; v.DrawnTile = u.drawn;
    v.ChainCount = u.chain; v.ChainPiao = u.piao; v.PreDrawBaotou = u.preBT;
}

// =========================================================================
// WARP-COOPERATIVE V8 SOLVER (1 Warp = 32 Threads = 1 Match / 1 Decision)
// =========================================================================

#ifndef HACHIMITSU_SYCL
__device__ __forceinline__ float warpSum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}
#endif

struct WarpSolverShared {
    GpuView gv;
    TableBelief b;
    HandSuitCtx ctx13;
    Hand13Eval candEval[TILE_BAI];
    float candV1[TILE_BAI];
    float candFeed[TILE_BAI];
    uint8_t candPruned[TILE_BAI];
    uint8_t hand13[34];
    uint8_t relTiles[34];
    uint8_t meldTiles[34];
    int32_t nRel;
    int32_t nMeld;
    int32_t earlyDone;
    float earlyVal;
    float baseStay;
    float nonRelP;
    float totalSumP;
    Hand13Eval curEval;
    GpuAction outAct;
};

__device__ __noinline__ float evalTenpai13_full_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws,
                                                     const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
    }
    __syncwarp();

    bool canUpgradeBT = (e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0) && T >= 2);
    int midWall = imax(4, liveWall - 4 * imin(2, T - 1));

    float myTake = 0.0f;
    float myPWin = 0.0f, mySumWin = 0.0f, myPUp = 0.0f, mySumUp = 0.0f, mySumP = 0.0f;
    #pragma unroll 1
    for (int t = lane; t < NUM_TILES; t += 32) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        mySumP += pt;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao);
        if (hr.CanHu) {
            float wVal = beliefWinUtility(b, v, hr.Fan);
            myTake += pt * wVal;
            if (canUpgradeBT && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal) && btVal > wVal) {
                    wVal = btVal;
                }
            }
            myPWin += pt;
            mySumWin += pt * wVal;
        } else if (canUpgradeBT && (t == TILE_BAI || isTileRelevant(hand13, t))) {
            float btVal;
            if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal)) {
                myPUp += pt;
                mySumUp += pt * btVal;
            }
        }
    }
    float pWin = warpSum(myPWin);
    float sumWinVal = warpSum(mySumWin);
    float sumTake = warpSum(myTake);
    float pUp = warpSum(myPUp);
    float sumUpVal = warpSum(mySumUp);
    float sumP = warpSum(mySumP);
    if (sumP > 0.0f && sumP < 0.999f) {
        float inv = 1.0f / sumP;
        pWin *= inv; sumWinVal *= inv; pUp *= inv; sumUpVal *= inv; sumTake *= inv;
    }

    const float pTake = pWin;
    // S2: Opponent discard peng/chi -> Baotou
    if (canUpgradeBT && hand13[TILE_BAI] > 0) {
        float mp = 0.0f, mv = 0.0f;
        #pragma unroll 1
        for (int t = lane; t < TILE_BAI; t += 32) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                uint8_t hPeng[34];
                for (int i = 0; i < 34; ++i) hPeng[i] = hand13[i];
                hPeng[t] -= 2;
                float btVal;
                if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, hPeng, openMelds + 1, midWall, btVal)) {
                    float pM = fminf(0.24f, 3.0f * pt * mob * TENPAI_MELD_BT_SCALE);
                    mp += pM;
                    mv += pM * btVal;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) {
                float btVal;
                if (bestChiBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, btVal)) {
                    float pM = fminf(0.12f, pt * mob * TENPAI_MELD_BT_SCALE);
                    mp += pM;
                    mv += pM * btVal;
                }
            }
        }
        pUp += warpSum(mp);
        sumUpVal += warpSum(mv);
    }

    // S6: Exact 1-step narrow-wait expansion
    if (pWin < 0.095f && T >= 3) {
        if (lane == 0) {
            ws.earlyVal = evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, midWall);
        }
        __syncwarp();
        float curStatic = ws.earlyVal;
        float mp = 0.0f, mv = 0.0f;
        #pragma unroll 1
        for (int t = lane; t < TILE_BAI; t += 32) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4 || !isTileRelevant(hand13, t)) continue;
            if (ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao).CanHu) continue;
            if (canUpgradeBT) {
                float dummy;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, midWall, dummy)) continue;
            }
            float bestSwitch = bestStaticWaitSwitch(suitTbl, honorTbl, v, b, ws.ctx13, hand13, t, openMelds, midWall, curStatic);
            if (bestSwitch > curStatic + 0.5f) {
                mp += pt;
                mv += pt * bestSwitch;
            }
        }
        pUp += warpSum(mp);
        sumUpVal += warpSum(mv);
    }

    float pExit = pWin + pUp;
    if (pExit > 0.98f) {
        float sc = 0.98f / pExit;
        pExit = 0.98f;
        sumWinVal *= sc;
        sumUpVal *= sc;
    }
    float val = 0.0f, reach = 1.0f;
    for (int k = 1; k <= T; ++k) {
        if (k < T) {
            val += reach * (b.SurvTurn * (sumWinVal + sumUpVal) - b.OppLossTurn);
            reach *= b.SurvTurn * (1.0f - pExit);
        } else {
            val += reach * (b.SurvTurn * sumTake - b.OppLossTurn);
            reach *= b.SurvTurn * (1.0f - pTake);
        }
    }
    return val + reach * beliefEndgameLoss(b, v, liveWall - 4 * T, false);
}

__device__ __noinline__ float evalBaotou13_d2_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                   WarpSolverShared& ws,
                                                   int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;
    if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, frozen);
    float surv = frozen ? b.SurvFrozen : b.SurvTurn;
    float oppLoss = frozen ? b.OppLossFrozen : b.OppLossTurn;
    int nextWall = liveWall - 4;
    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
    }
    __syncwarp();

    float myExp = 0.0f, myP = 0.0f;
    #pragma unroll 1
    for (int t = lane; t < NUM_TILES; t += 32) {
        float pt = stockDrawWeight(b, t, 0);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, t == TILE_BAI);
                if (pVal > val) val = pVal;
            }
        }
        myExp += pt * val;
        myP += pt;
    }
    float expDrawVal = warpSum(myExp);
    float sumP = warpSum(myP);
    if (sumP > 0.0f) expDrawVal /= sumP;
    return surv * expDrawVal - oppLoss;
}

__device__ __noinline__ float evalGangEV_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              WarpSolverShared& ws,
                                              int gTile, bool isAnGang, bool readyOnly = false) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    int liveWall = viewLiveWall(v);
    if (liveWall <= 0) return NEG_INF;
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    int newOpenMelds = isAnGang ? (openMelds + 1) : openMelds;

    if (lane == 0) {
        ws.earlyDone = 0;
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
        if (isAnGang) ws.hand13[gTile] -= 4;
        else ws.hand13[gTile]--;
        Hand13Eval eAfter = evalHand13(suitTbl, honorTbl, ws.hand13, newOpenMelds);
        ws.curEval = eAfter;
        if (!eAfter.Baotou) {
            if (readyOnly && eAfter.MinShanten > 0) {
                ws.earlyDone = 1;
            } else if (isAnGang && openMelds == 0) {
                int minQSh = 99;
                HandSuitCtx ctxCur;
                buildHandSuitCtx(suitTbl, honorTbl, v.Hand, ctxCur);
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (v.Hand[d] == 0) continue;
                    int qs = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxCur, v.Hand, d, 0).QiduiShanten;
                    if (qs < minQSh) minQSh = qs;
                }
                int qGuard = (eAfter.MinShanten > 0) ? 2 : 1;
                if (minQSh <= qGuard) ws.earlyDone = 1;
            }
        }
        if (!ws.earlyDone) {
            buildHandSuitCtx(suitTbl, honorTbl, ws.hand13, ws.ctx13);
        }
    }
    __syncwarp();
    if (ws.earlyDone) return NEG_INF;

    Hand13Eval eAfter = ws.curEval;
    int newChain = v.ChainCount + 1;
    int newPiao = v.ChainPiao;
    int remWall = liveWall - 1;
    const uint8_t* hAfter = ws.hand13;

    float myExp = 0.0f, myP = 0.0f;
    #pragma unroll 1
    for (int t = lane; t < NUM_TILES; t += 32) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hAfter[t] >= 4) continue;
        myExp += pt * gangDrawValue(suitTbl, honorTbl, v, b, hAfter, ws.ctx13, eAfter,
                                    newOpenMelds, chiUsed, newChain, newPiao, remWall, t, true);
        myP += pt;
    }
    float expVal = warpSum(myExp);
    float sumP = warpSum(myP);
    if (sumP > 0.0f) expVal /= sumP;
    if (!eAfter.Baotou && eAfter.MinShanten > 0) {
        expVal -= 0.15f * (float)imax(v.Config.BaseScore, 1);
    }
    return expVal;
}

__device__ __noinline__ float evalV1_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                          WarpSolverShared& ws,
                                          int openMelds, int chiUsed, int liveWall) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    if (lane == 0) {
        Hand13Eval e = evalHand13(suitTbl, honorTbl, hand13, openMelds);
        ws.curEval = e;
        ws.earlyDone = 0;
        if (e.Baotou) {
            ws.earlyDone = 2;
        } else if (e.MinShanten == 0) {
            ws.earlyDone = 3;
        } else {
            int T = liveWall / 4;
            if (T <= 0) {
                ws.earlyVal = beliefEndgameLoss(b, v, liveWall, false);
                ws.earlyDone = 1;
            } else if (T == 1) {
                ws.earlyVal = b.SurvTurn * beliefEndgameLoss(b, v, liveWall - 4, false) - b.OppLossTurn;
                ws.earlyDone = 1;
            } else if (e.MinShanten > 3) {
                ws.earlyVal = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
                ws.earlyDone = 1;
            } else {
                ws.baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall - 4);
                buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
                int nR = 0, nM = 0;
                float nonP = 0.0f, totP = 0.0f;
                for (int t = 0; t < NUM_TILES; ++t) {
                    float pt = b.WallProb[t];
                    if (pt <= 0.0f || hand13[t] >= 4) continue;
                    totP += pt;
                    if (isTileRelevant(hand13, t)) ws.relTiles[nR++] = (uint8_t)t;
                    else nonP += pt;
                }
                bool checkQidui = (openMelds == 0);
                bool qiduiProtected = checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten;
                if (e.MinShanten <= 2 && !qiduiProtected) {
                    for (int t = 0; t < TILE_BAI; ++t) {
                        if (b.Rem[t] == 0 || b.WallProb[t] <= 0.0f) continue;
                        if (hand13[t] >= 2 || (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t))) {
                            ws.meldTiles[nM++] = (uint8_t)t;
                        }
                    }
                }
                ws.nRel = nR;
                ws.nMeld = nM;
                ws.nonRelP = nonP;
                ws.totalSumP = totP;
            }
        }
    }
    __syncwarp();

    Hand13Eval e = ws.curEval;
    if (ws.earlyDone == 1) return ws.earlyVal;
    if (ws.earlyDone == 2) return evalBaotou13_d2_warp(suitTbl, honorTbl, ws, openMelds, 0, 0, liveWall, false);
    if (ws.earlyDone == 3) {
        float vTenpai = evalTenpai13_full_warp(suitTbl, honorTbl, ws, e, openMelds, chiUsed, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            if (lane == 0) {
                ws.earlyVal = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
            }
            __syncwarp();
            if (ws.earlyVal > vTenpai) return ws.earlyVal;
        }
        return vTenpai;
    }

    int nextWall = liveWall - 4;
    float baseStay = ws.baseStay;
    bool checkQidui = (openMelds == 0);

    uint8_t workH[34];
    if (lane < ws.nRel || lane < ws.nMeld) {
        for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    }
    HandSuitCtx workCtx;

    float myDraw = 0.0f;
    #pragma unroll 1
    for (int idx = lane; idx < ws.nRel; idx += 32) {
        int t = (int)ws.relTiles[idx];
        float pt = b.WallProb[t];
        float valT = baseStay;
        workH[t]++;
        ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
        #pragma unroll 1
        for (int d = 0; d < TILE_BAI; ++d) {
            if (workH[d] == 0 || d == t) continue;
            Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
            bool imp = branchGain(e, en, checkQidui) ||
                       (en.MinShanten < e.MinShanten) ||
                       (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                       (checkQidui && en.QiduiShanten < e.QiduiShanten);
            if (!imp) continue;
            workH[d]--;
            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, nextWall);
            workH[d]++;
            if (vn > valT) valT = vn;
        }
        workH[t]--;
        myDraw += pt * valT;
    }
    float expDraw = warpSum(myDraw) + ws.nonRelP * baseStay;
    if (ws.totalSumP > 0.0f) expDraw /= ws.totalSumP;

    float expNext = expDraw;
    if (ws.nMeld > 0) {
        float myPClaim = 0.0f, myClaimVal = 0.0f;
        #pragma unroll 1
        for (int idx = lane; idx < ws.nMeld; idx += 32) {
            int t = (int)ws.meldTiles[idx];
            float pt = b.WallProb[t];
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                workH[t] -= 2;
                buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                float bestM = expDraw;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if (en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * V1_MELD_SCALE);
                    myPClaim += pm;
                    myClaimVal += pm * bestM;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t)) {
                int rk = t % 9;
                float bestM = expDraw;
                int cPairs[3][2];
                int nPairs = 0;
                if (rk >= 2 && hand13[t - 2] > 0 && hand13[t - 1] > 0) { cPairs[nPairs][0] = t - 2; cPairs[nPairs][1] = t - 1; nPairs++; }
                if (rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && hand13[t + 1] > 0) { cPairs[nPairs][0] = t - 1; cPairs[nPairs][1] = t + 1; nPairs++; }
                if (rk <= 6 && hand13[t + 1] > 0 && hand13[t + 2] > 0) { cPairs[nPairs][0] = t + 1; cPairs[nPairs][1] = t + 2; nPairs++; }
                #pragma unroll 1
                for (int pi = 0; pi < nPairs; ++pi) {
                    int c0 = cPairs[pi][0], c1 = cPairs[pi][1];
                    workH[c0]--; workH[c1]--;
                    buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                    #pragma unroll 1
                    for (int d = 0; d < TILE_BAI; ++d) {
                        if (workH[d] == 0) continue;
                        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                        if (en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * V1_MELD_SCALE);
                    myPClaim += pm;
                    myClaimVal += pm * bestM;
                }
            }
        }
        float pClaim = warpSum(myPClaim);
        float claimVal = warpSum(myClaimVal);
        if (pClaim > 0.0f) {
            if (pClaim > 0.65f) {
                float sc = 0.65f / pClaim;
                pClaim = 0.65f;
                claimVal *= sc;
            }
            expNext = claimVal + (1.0f - pClaim) * expDraw;
        }
    }
    return b.SurvTurn * expNext - b.OppLossTurn;
}

__device__ __noinline__ float evalV1Core_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              WarpSolverShared& ws,
                                              const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    if (e.Baotou) return evalBaotouFast(v, b, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        bool checkUp = (e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0));
        float vTenpai;
        if (checkUp) {
            vTenpai = evalTenpai13_full_warp(suitTbl, honorTbl, ws, e, openMelds, chiUsed, liveWall);
        } else {
            if (lane == 0) ws.earlyVal = evalTenpai13_static(suitTbl, honorTbl, v, b, hand13, openMelds, liveWall);
            __syncwarp();
            vTenpai = ws.earlyVal;
        }
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            if (lane == 0) ws.earlyVal = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
            __syncwarp();
            if (ws.earlyVal > vTenpai) return ws.earlyVal;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, liveWall, false);
    if (T == 1) return b.SurvTurn * beliefEndgameLoss(b, v, liveWall - 4, false) - b.OppLossTurn;
    if (e.MinShanten > 1) {
        if (lane == 0) ws.earlyVal = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, liveWall);
        __syncwarp();
        return ws.earlyVal;
    }

    int nextWall = liveWall - 4;
    bool checkQidui = (openMelds == 0);
    if (lane == 0) {
        ws.baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, hand13, e, openMelds, chiUsed, nextWall);
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
        int nR = 0, nM = 0;
        float nonP = 0.0f, totP = 0.0f;
        for (int t = 0; t < NUM_TILES; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            totP += pt;
            if (isTileRelevant(hand13, t)) ws.relTiles[nR++] = (uint8_t)t;
            else nonP += pt;
        }
        bool qiduiProtected = checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten;
        if (!qiduiProtected) {
            for (int t = 0; t < TILE_BAI; ++t) {
                if (b.Rem[t] == 0 || b.WallProb[t] <= 0.0f) continue;
                if (hand13[t] >= 2 || (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t))) {
                    ws.meldTiles[nM++] = (uint8_t)t;
                }
            }
        }
        ws.nRel = nR;
        ws.nMeld = nM;
        ws.nonRelP = nonP;
        ws.totalSumP = totP;
    }
    __syncwarp();

    float baseStay = ws.baseStay;
    uint8_t workH[34];
    if (lane < ws.nRel || lane < ws.nMeld) {
        for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    }
    HandSuitCtx workCtx;

    float myDraw = 0.0f;
    #pragma unroll 1
    for (int idx = lane; idx < ws.nRel; idx += 32) {
        int t = (int)ws.relTiles[idx];
        float pt = b.WallProb[t];
        float valT = baseStay;
        workH[t]++;
        ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
        #pragma unroll 1
        for (int d = 0; d < TILE_BAI; ++d) {
            if (workH[d] == 0 || d == t) continue;
            Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
            bool imp = branchGain(e, en, checkQidui) ||
                       (en.MinShanten == 0) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                       (checkQidui && en.QiduiShanten < e.QiduiShanten);
            if (!imp) continue;
            workH[d]--;
            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, nextWall);
            workH[d]++;
            if (vn > valT) valT = vn;
        }
        workH[t]--;
        myDraw += pt * valT;
    }
    float expDraw = warpSum(myDraw) + ws.nonRelP * baseStay;
    if (ws.totalSumP > 0.0f) expDraw /= ws.totalSumP;

    float expNext = expDraw;
    if (ws.nMeld > 0) {
        float myPClaim = 0.0f, myClaimVal = 0.0f;
        #pragma unroll 1
        for (int idx = lane; idx < ws.nMeld; idx += 32) {
            int t = (int)ws.meldTiles[idx];
            float pt = b.WallProb[t];
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                workH[t] -= 2;
                buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                float bestM = expDraw;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if (en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * V1_MELD_SCALE);
                    myPClaim += pm;
                    myClaimVal += pm * bestM;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t)) {
                int rk = t % 9;
                float bestM = expDraw;
                int cPairs[3][2];
                int nPairs = 0;
                if (rk >= 2 && hand13[t - 2] > 0 && hand13[t - 1] > 0) { cPairs[nPairs][0] = t - 2; cPairs[nPairs][1] = t - 1; nPairs++; }
                if (rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && hand13[t + 1] > 0) { cPairs[nPairs][0] = t - 1; cPairs[nPairs][1] = t + 1; nPairs++; }
                if (rk <= 6 && hand13[t + 1] > 0 && hand13[t + 2] > 0) { cPairs[nPairs][0] = t + 1; cPairs[nPairs][1] = t + 2; nPairs++; }
                #pragma unroll 1
                for (int pi = 0; pi < nPairs; ++pi) {
                    int c0 = cPairs[pi][0], c1 = cPairs[pi][1];
                    workH[c0]--; workH[c1]--;
                    buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                    #pragma unroll 1
                    for (int d = 0; d < TILE_BAI; ++d) {
                        if (workH[d] == 0) continue;
                        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                        if (en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * V1_MELD_SCALE);
                    myPClaim += pm;
                    myClaimVal += pm * bestM;
                }
            }
        }
        float pClaim = warpSum(myPClaim);
        float claimVal = warpSum(myClaimVal);
        if (pClaim > 0.0f) {
            if (pClaim > 0.65f) {
                float sc = 0.65f / pClaim;
                pClaim = 0.65f;
                claimVal *= sc;
            }
            expNext = claimVal + (1.0f - pClaim) * expDraw;
        }
    }
    return b.SurvTurn * expNext - b.OppLossTurn;
}

__device__ __noinline__ float evalExactV2Sh2_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                  WarpSolverShared& ws,
                                                  const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    int T = liveWall / 4;
    if (T <= 1 || e.MinShanten != 2) return evalV1_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, liveWall);
    int nextWall = liveWall - 4;
    float baseStay = evalV1_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, nextWall);
    bool checkQidui = (openMelds == 0);

    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
        int nR = 0, nM = 0;
        float nonP = 0.0f, totP = 0.0f;
        for (int t = 0; t < NUM_TILES; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            totP += pt;
            if (isTileRelevant(hand13, t)) ws.relTiles[nR++] = (uint8_t)t;
            else nonP += pt;
        }
        bool qiduiProtected = checkQidui && e.QiduiShanten <= 2 && e.QiduiShanten <= e.StdShanten;
        if (!qiduiProtected) {
            for (int t = 0; t < TILE_BAI; ++t) {
                if (b.Rem[t] == 0 || b.WallProb[t] <= 0.0f) continue;
                if (hand13[t] >= 2 || (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t))) {
                    ws.meldTiles[nM++] = (uint8_t)t;
                }
            }
        }
        ws.nRel = nR;
        ws.nMeld = nM;
        ws.nonRelP = nonP;
        ws.totalSumP = totP;
    }
    __syncwarp();

    uint8_t workH[34];
    if (lane < ws.nRel || lane < ws.nMeld) {
        for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    }
    HandSuitCtx workCtx;

    float myDraw = 0.0f;
    #pragma unroll 1
    for (int idx = lane; idx < ws.nRel; idx += 32) {
        int t = (int)ws.relTiles[idx];
        float pt = b.WallProb[t];
        float valT = baseStay;
        workH[t]++;
        ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
        valT = v2DrawChild(suitTbl, honorTbl, v, b, e, workCtx, workH, t, openMelds, chiUsed, nextWall, checkQidui, valT);
        workH[t]--;
        myDraw += pt * valT;
    }
    float expDraw = warpSum(myDraw) + ws.nonRelP * baseStay;
    if (ws.totalSumP > 0.0f) expDraw /= ws.totalSumP;

    float expNext = expDraw;
    if (ws.nMeld > 0) {
        float myPClaim = 0.0f, myClaimVal = 0.0f;
        #pragma unroll 1
        for (int idx = lane; idx < ws.nMeld; idx += 32) {
            int t = (int)ws.meldTiles[idx];
            float pt = b.WallProb[t];
            float mob = discardMobility(t);
            if (hand13[t] >= 2) {
                workH[t] -= 2;
                buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                int bestMD = -1;
                float bestMV0 = NEG_INF;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if (en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (betterV0Child(v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                    }
                }
                if (bestMD >= 0) {
                    workH[bestMD]--;
                    float v1 = evalV1(suitTbl, honorTbl, v, b, workH, openMelds + 1, chiUsed, nextWall);
                    workH[bestMD]++;
                    if (v1 > expDraw) {
                        float pm = fminf(0.24f, 3.0f * pt * mob * V1_MELD_SCALE);
                        myPClaim += pm;
                        myClaimVal += pm * v1;
                    }
                }
                workH[t] += 2;
            }
            if (chiUsed < MAX_CHI_MELDS && tileIsSuited(t) && hasChiOption(hand13, t)) {
                int rk = t % 9;
                float bestM = expDraw;
                int cPairs[3][2];
                int nPairs = 0;
                if (rk >= 2 && hand13[t - 2] > 0 && hand13[t - 1] > 0) { cPairs[nPairs][0] = t - 2; cPairs[nPairs][1] = t - 1; nPairs++; }
                if (rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && hand13[t + 1] > 0) { cPairs[nPairs][0] = t - 1; cPairs[nPairs][1] = t + 1; nPairs++; }
                if (rk <= 6 && hand13[t + 1] > 0 && hand13[t + 2] > 0) { cPairs[nPairs][0] = t + 1; cPairs[nPairs][1] = t + 2; nPairs++; }
                #pragma unroll 1
                for (int pi = 0; pi < nPairs; ++pi) {
                    int c0 = cPairs[pi][0], c1 = cPairs[pi][1];
                    workH[c0]--; workH[c1]--;
                    buildHandSuitCtx(suitTbl, honorTbl, workH, workCtx);
                    int bestMD = -1;
                    float bestMV0 = NEG_INF;
                    #pragma unroll 1
                    for (int d = 0; d < TILE_BAI; ++d) {
                        if (workH[d] == 0) continue;
                        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                        if (en.MinShanten < 2 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (betterV0Child(v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                        }
                    }
                    if (bestMD >= 0) {
                        workH[bestMD]--;
                        float v1 = evalV1(suitTbl, honorTbl, v, b, workH, openMelds + 1, chiUsed + 1, nextWall);
                        workH[bestMD]++;
                        if (v1 > bestM) bestM = v1;
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * V1_MELD_SCALE);
                    myPClaim += pm;
                    myClaimVal += pm * bestM;
                }
            }
        }
        float pClaim = warpSum(myPClaim);
        float claimVal = warpSum(myClaimVal);
        if (pClaim > 0.0f) {
            if (pClaim > 0.65f) {
                float sc = 0.65f / pClaim;
                pClaim = 0.65f;
                claimVal *= sc;
            }
            expNext = claimVal + (1.0f - pClaim) * expDraw;
        }
    }
    return b.SurvTurn * expNext - b.OppLossTurn;
}

__device__ __noinline__ float evalImmediateDraw_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws,
                                                     int openMelds, int chiUsed, int liveWall,
                                                     int chainCount, int chainPiao) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;
    if (liveWall <= 0) return b.DrawValue;
    int remAfterDraw = liveWall - 1;

    if (lane == 0) {
        ws.curEval = evalHand13(suitTbl, honorTbl, hand13, openMelds);
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
    }
    __syncwarp();
    Hand13Eval e = ws.curEval;

    if (e.Baotou) {
        float myExp = 0.0f, myP = 0.0f;
        #pragma unroll 1
        for (int t = lane; t < NUM_TILES; t += 32) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
            float val = beliefWinUtility(b, v, hr.Fan);
            if (remAfterDraw >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
                uint8_t h14[34];
                for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
                h14[t]++;
                if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                    h14[TILE_BAI]--;
                    float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, h14, openMelds, chainCount + 1, chainPiao + 1, remAfterDraw, true, t == TILE_BAI);
                    if (pVal > val) val = pVal;
                }
            }
            myExp += pt * val;
            myP += pt;
        }
        float expVal = warpSum(myExp);
        float sumP = warpSum(myP);
        return (sumP > 0.0f) ? (expVal / sumP) : expVal;
    }

    float baseNoImp = (e.MinShanten == 2)
                      ? evalV1_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, remAfterDraw)
                      : evalV1Core_warp(suitTbl, honorTbl, ws, e, openMelds, chiUsed, remAfterDraw);
    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
        int nR = 0;
        float nonP = 0.0f, totP = 0.0f;
        for (int t = 0; t < NUM_TILES; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            totP += pt;
            if (e.MinShanten == 0 || isTileRelevant(hand13, t)) ws.relTiles[nR++] = (uint8_t)t;
            else nonP += pt;
        }
        ws.nRel = nR;
        ws.nonRelP = nonP;
        ws.totalSumP = totP;
    }
    __syncwarp();

    bool checkQidui = (openMelds == 0);
    uint8_t workH[34];
    if (lane < ws.nRel) {
        for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    }
    HandSuitCtx workCtx;

    float myExp = 0.0f;
    #pragma unroll 1
    for (int idx = lane; idx < ws.nRel; idx += 32) {
        int t = (int)ws.relTiles[idx];
        float pt = b.WallProb[t];
        float val = baseNoImp;
        if (e.MinShanten == 0) {
            HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
            if (hr.CanHu) {
                val = beliefWinUtility(b, v, hr.Fan);
                if (remAfterDraw >= 4 && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                    float btVal;
                    if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                        val = btVal;
                    }
                }
            } else if (e.MinBTShanten == 1 && (t == TILE_BAI || isTileRelevant(hand13, t))) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                    val = btVal;
                }
            }
        } else {
            workH[t]++;
            ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
            if (e.MinShanten == 2 || e.MinShanten == 3) {
                int bestD = -1;
                float bestV0 = NEG_INF;
                Hand13Eval bestEv;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                    bool imp = branchGain(e, en, checkQidui) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && en.QiduiShanten < e.QiduiShanten);
                    if (!imp) continue;
                    workH[d]--;
                    float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, remAfterDraw);
                    workH[d]++;
                    if (betterV0Child(v0, bestV0)) { bestV0 = v0; bestD = d; bestEv = en; }
                }
                if (bestD >= 0) {
                    workH[bestD]--;
                    float vNext = (!bestEv.Baotou && bestEv.MinShanten == 2)
                        ? evalV1(suitTbl, honorTbl, v, b, workH, openMelds, chiUsed, remAfterDraw)
                        : evalV1Core(suitTbl, honorTbl, v, b, workH, bestEv, openMelds, chiUsed, remAfterDraw);
                    workH[bestD]++;
                    if (vNext > val) val = vNext;
                }
            } else {
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                    bool imp = branchGain(e, en, checkQidui) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && en.QiduiShanten < e.QiduiShanten);
                    if (!imp) continue;
                    workH[d]--;
                    float vNext = evalV1Core(suitTbl, honorTbl, v, b, workH, en, openMelds, chiUsed, remAfterDraw);
                    workH[d]++;
                    if (vNext > val) val = vNext;
                }
            }
            workH[t]--;
        }
        myExp += pt * val;
    }
    float expVal = warpSum(myExp) + ws.nonRelP * baseNoImp;
    return (ws.totalSumP > 0.0f) ? (expVal / ws.totalSumP) : baseNoImp;
}

__device__ __noinline__ float evalDiscardEVDetailed_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                         WarpSolverShared& ws,
                                                         int d, int openMelds, int chiUsed, int liveWall,
                                                         bool canHu, const HuResult& huRes, bool skipV1, float selfDefMult, float& outFeed) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    if (lane == 0) {
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
        ws.hand13[d]--;
    }
    __syncwarp();
    outFeed = 0.0f;

    if (d == TILE_BAI) {
        if (lane == 0) {
            bool preBT = (v.PreDrawBaotou != 0) || (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
            ws.earlyDone = isPiaoDiscard(suitTbl, honorTbl, v.Hand, preBT, openMelds) ? 1 : 0;
        }
        __syncwarp();
        if (ws.earlyDone) {
            if (liveWall < 4) return beliefEndgameLoss(b, v, liveWall, true);
            float piaoEV = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, openMelds, v.ChainCount + 1, v.ChainPiao + 1, liveWall, true);
            if (canHu) {
                float huVal = beliefWinUtility(b, v, huRes.Fan);
                float minMargin = PIAO_BASE_MARGIN;
                if (liveWall < 28) {
                    float tLate = (float)(28 - liveWall) / 24.0f;
                    minMargin += tLate * (PIAO_LATE_MARGIN - PIAO_BASE_MARGIN);
                }
                if (huRes.Fan >= 8) minMargin += PIAO_FAN8_TAX;
                if (b.RiskScale > 1.1f) minMargin = fminf(minMargin, PIAO_TRAIL_MARGIN);
                if (piaoEV < huVal * minMargin) return huVal - 1.0f;
            }
            return piaoEV;
        }
        if (lane == 0) {
            Hand13Eval e13 = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds);
            ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, ws.hand13, e13, openMelds, chiUsed, liveWall) - 25.0f;
        }
        __syncwarp();
        return ws.earlyVal;
    }

    if (canHu) {
        if (lane == 0) {
            ws.curEval = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds);
        }
        __syncwarp();
        Hand13Eval e13 = ws.curEval;
        if (!e13.Baotou || liveWall < 4) return NEG_INF;
        float btVal = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, openMelds, 0, 0, liveWall, false);
        outFeed = feedingPenaltyDynamic(b, v, d, selfDefMult);
        return btVal - outFeed;
    }

    float val;
    if (skipV1) {
        if (lane == 0) {
            Hand13Eval e13 = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds);
            ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, ws.hand13, e13, openMelds, chiUsed, liveWall);
        }
        __syncwarp();
        val = ws.earlyVal;
    } else {
        val = evalV1_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, liveWall);
    }
    outFeed = feedingPenaltyDynamic(b, v, d, selfDefMult);
    return val - outFeed;
}

__device__ __noinline__ void decideDraw_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                             WarpSolverShared& ws) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    int liveWall = viewLiveWall(v);
    bool restricted = viewRestricted(v);

    GpuAction bestAct = {ACT_DISCARD, fallbackDiscard(v), NO_TILE, NO_TILE};
    float bestVal = NEG_INF;

    bool canHu = false;
    HuResult huRes;
    huRes.CanHu = false; huRes.Fan = 0;
    if (v.DrawnTile != NO_TILE) {
        if (lane == 0) {
            for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
            ws.hand13[v.DrawnTile]--;
            HuResult hr = evalHuFull(suitTbl, honorTbl, ws.hand13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config.YouCaiBiKao);
            ws.earlyDone = hr.CanHu ? 1 : 0;
            ws.nRel = (int32_t)hr.Fan;
        }
        __syncwarp();
        if (ws.earlyDone) {
            canHu = true;
            huRes.CanHu = true;
            huRes.Fan = (int16_t)ws.nRel;
            float huVal = beliefWinUtility(b, v, huRes.Fan);
            if (huVal > bestVal) {
                bestVal = huVal;
                bestAct = {ACT_HU, NO_TILE, NO_TILE, NO_TILE};
            }
        }
    }

    if (liveWall > 0 && (v.DrawnTile != NO_TILE || isPostMeldDiscard(v, openMelds))) {
        #pragma unroll 1
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 4) {
                float val = evalGangEV_warp(suitTbl, honorTbl, ws, t, true, false);
                if (val > bestVal) {
                    bestVal = val;
                    bestAct = {ACT_AN_GANG, t, NO_TILE, NO_TILE};
                }
            }
        }
        if (!restricted) {
            #pragma unroll 1
            for (int i = 0; i < openMelds; ++i) {
                if (v.Melds[v.Seat][i].Kind == MELD_PENG) {
                    int gt = (int)v.Melds[v.Seat][i].Tiles[0];
                    if (gt >= 0 && gt < TILE_BAI && v.Hand[gt] > 0) {
                        float val = evalGangEV_warp(suitTbl, honorTbl, ws, gt, false, false);
                        if (val > bestVal) {
                            bestVal = val;
                            bestAct = {ACT_BU_GANG, gt, NO_TILE, NO_TILE};
                        }
                    }
                }
            }
        }
    }

    if (restricted) {
        if (v.DrawnTile != NO_TILE && v.Hand[v.DrawnTile] > 0) {
            float dummyFeed;
            float val = evalDiscardEVDetailed_warp(suitTbl, honorTbl, ws, v.DrawnTile, openMelds, chiUsed, liveWall, canHu, huRes, false, 1.0f, dummyFeed);
            if (val > bestVal) {
                bestVal = val;
                bestAct = {ACT_DISCARD, v.DrawnTile, NO_TILE, NO_TILE};
            }
        }
        if (lane == 0) ws.outAct = bestAct;
        return;
    }

    int bestStdSh = 99, bestBTSh = 99, bestQSh = 99, bestQBTSh = 99, bestMinSh = 99;
    if (!canHu) {
        if (lane == 0) {
            buildHandSuitCtx(suitTbl, honorTbl, v.Hand, ws.ctx13);
        }
        __syncwarp();
        #pragma unroll 1
        for (int t = lane; t < TILE_BAI; t += 32) {
            ws.candPruned[t] = 0;
            if (v.Hand[t] > 0) {
                ws.candEval[t] = ctxEvalAfterDiscard(suitTbl, honorTbl, ws.ctx13, v.Hand, t, openMelds);
            }
        }
        __syncwarp();
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 0) continue;
            const Hand13Eval& ev = ws.candEval[t];
            if (ev.StdShanten < bestStdSh) bestStdSh = ev.StdShanten;
            if (ev.StdBTShanten < bestBTSh) bestBTSh = ev.StdBTShanten;
            if (ev.QiduiShanten < bestQSh) bestQSh = ev.QiduiShanten;
            if (ev.QiduiBTShan < bestQBTSh) bestQBTSh = ev.QiduiBTShan;
            if (ev.MinShanten < bestMinSh) bestMinSh = ev.MinShanten;
        }
    }

    float selfDefMult = 1.0f;
    if (!canHu) {
        if (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TILE_BAI] >= 2) {
            selfDefMult = 0.85f;
        } else if (bestMinSh >= 2 && v.Hand[TILE_BAI] == 0) {
            int oppDisc = 0;
            for (int o = 0; o < 4; ++o) if (o != v.Seat) oppDisc += v.DiscLen[o];
            float prog = clampf((float)oppDisc / 36.0f, 0.25f, 1.0f);
            selfDefMult = 1.0f + DEFENSE_FEED_SCALE * prog;
        } else if (v.Seat != v.Dealer &&
                   (v.MeldCnt[v.Dealer] >= 2 || b.OppLateMidCuts[v.Dealer] >= 2) &&
                   ((v.Hand[TILE_BAI] == 0 && bestMinSh >= 1) || (v.Hand[TILE_BAI] == 1 && bestMinSh >= 3))) {
            selfDefMult = 1.35f;
        }
    }

    float bestDiscVal = NEG_INF;
    #pragma unroll 1
    for (int t = 0; t < NUM_TILES; ++t) {
        if (v.Hand[t] == 0) continue;
        bool skipV1 = false;
        if (!canHu && t < TILE_BAI && bestStdSh >= 1) {
            const Hand13Eval& ev = ws.candEval[t];
            bool worseStd = ev.StdShanten > bestStdSh && ev.StdBTShanten > bestBTSh;
            bool worseQ = (openMelds > 0) || (ev.QiduiShanten > bestQSh && ev.QiduiBTShan > bestQBTSh);
            if (worseStd && worseQ) skipV1 = true;
        }
        float feed = 0.0f;
        float val = evalDiscardEVDetailed_warp(suitTbl, honorTbl, ws, t, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, selfDefMult, feed);
        if (t < TILE_BAI) {
            if (lane == 0) {
                ws.candV1[t] = val;
                ws.candFeed[t] = feed;
                ws.candPruned[t] = skipV1 ? 1 : 0;
            }
            if (val > bestDiscVal) bestDiscVal = val;
        }
        if (val > bestVal) {
            bestVal = val;
            bestAct = {ACT_DISCARD, t, NO_TILE, NO_TILE};
        }
    }
    __syncwarp();

    bool qiduiDom = (openMelds == 0 && bestQSh <= 2);
    if (bestMinSh == 2 && !canHu && !qiduiDom &&
        bestAct.Kind == ACT_DISCARD && bestAct.Tile < TILE_BAI && ws.candEval[bestAct.Tile].MinShanten == 2) {
        float margin = 1.5f * (float)imax(v.Config.BaseScore, 1);
        int closeTiles[TILE_BAI];
        int nClose = 0;
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 0 || ws.candPruned[t] || ws.candEval[t].MinShanten != 2) continue;
            if (ws.candV1[t] >= bestDiscVal - margin) closeTiles[nClose++] = t;
        }
        if (nClose >= 2) {
            for (int i = 1; i < nClose; ++i) {
                int key = closeTiles[i];
                int j = i - 1;
                while (j >= 0 && ws.candV1[closeTiles[j]] < ws.candV1[key]) {
                    closeTiles[j + 1] = closeTiles[j];
                    j--;
                }
                closeTiles[j + 1] = key;
            }
            int k = imin(nClose, 3);
            float bestV2 = NEG_INF;
            int bestV2Tile = bestAct.Tile;
            #pragma unroll 1
            for (int i = 0; i < k; ++i) {
                int t = closeTiles[i];
                if (lane == 0) {
                    for (int x = 0; x < 34; ++x) ws.hand13[x] = v.Hand[x];
                    ws.hand13[t]--;
                }
                __syncwarp();
                float v2 = evalExactV2Sh2_warp(suitTbl, honorTbl, ws, ws.candEval[t], openMelds, chiUsed, liveWall) - ws.candFeed[t];
                if (v2 > bestV2) { bestV2 = v2; bestV2Tile = t; }
            }
            bestAct = {ACT_DISCARD, bestV2Tile, NO_TILE, NO_TILE};
        }
    }
    if (lane == 0) ws.outAct = bestAct;
}

__device__ __noinline__ float responsePostMeldGang_warp(const uint64_t* suitTbl, const uint64_t* honorTbl,
                                                        WarpSolverShared& ws, const uint8_t* h,
                                                        int kind, int c0, int c1, bool wasBT) {
    uint64_t mask = postGangMask(ws.gv, h, kind);
    if (!mask) return NEG_INF;
    int from = postClaimSource(ws.gv, kind);
    if (from < 0) return NEG_INF;
    const int lane = (int)threadIdx.x;
    ClaimUndo u;
    __syncwarp();
    if (lane == 0) {
        u = applyResponseClaim(ws.gv, kind, c0, c1, wasBT, from);
    }
    __syncwarp();
    float best = NEG_INF;
    for (; mask; mask &= mask - 1) {
        int g = __ffsll(mask) - 1;
        best = fmaxf(best, evalGangEV_warp(suitTbl, honorTbl, ws, g, h[g] == 4, true));
        __syncwarp();
    }
    if (lane == 0) {
        undoResponseClaim(ws.gv, u, c0, c1);
    }
    __syncwarp();
    return best;
}

__device__ __noinline__ void decideResponsePeng_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    GpuAction passAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    if (viewRestricted(v) || v.LastDiscard == NO_TILE || v.LastDiscard == TILE_BAI || v.Hand[v.LastDiscard] < 2) {
        if (lane == 0) ws.outAct = passAct;
        return;
    }
    int target = v.LastDiscard;
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    int liveWall = viewLiveWall(v);
    int turnsToMe = (v.Seat - v.LastDiscardSeat + 4) & 3;
    int oppDrawsBeforeMe = imin(imax(0, turnsToMe - 1), imax(0, liveWall));
    bool inOwnCircle = (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
    int cCount = inOwnCircle ? v.ChainCount : 0;
    int cPiao = inOwnCircle ? v.ChainPiao : 0;

    float survBeforeMe = 1.0f, lossBeforeMe = 0.0f;
    for (int step = 1; step <= oppDrawsBeforeMe; ++step) {
        int o = (v.LastDiscardSeat + step) & 3;
        float lam, fan;
        opponentDrawRisk(b, o, inOwnCircle, lam, fan);
        float lossCost = beliefOppLossCost(b, v, o, fan);
        lossBeforeMe += survBeforeMe * lam * lossCost;
        survBeforeMe *= (1.0f - lam);
    }

    if (lane == 0) {
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
    }
    __syncwarp();
    float nextVal = b.DrawValue;
    if (liveWall > oppDrawsBeforeMe) {
        nextVal = evalImmediateDraw_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, liveWall - oppDrawsBeforeMe, cCount, cPiao);
    }
    float passVal = survBeforeMe * nextVal - lossBeforeMe;

    GpuAction bestAct = passAct;
    float bestVal = passVal;

    if (lane == 0) {
        ws.curEval = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    }
    __syncwarp();
    Hand13Eval eCur = ws.curEval;
    bool preMeldBT = (v.Hand[TILE_BAI] >= 2 && eCur.Baotou);

    uint8_t hPengBase[34];
    for (int i = 0; i < 34; ++i) hPengBase[i] = v.Hand[i];
    hPengBase[target] -= 2;
    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hPengBase, ws.ctx13);
    }
    __syncwarp();
    #pragma unroll 1
    for (int d = lane; d < TILE_BAI; d += 32) {
        if (hPengBase[d] > 0) {
            ws.candEval[d] = ctxEvalAfterDiscard(suitTbl, honorTbl, ws.ctx13, hPengBase, d, openMelds + 1);
        }
    }
    __syncwarp();

    float bestPengVal = NEG_INF;
    #pragma unroll 1
    for (int d = 0; d < NUM_TILES; ++d) {
        if (hPengBase[d] == 0) continue;
        if (lane == 0) {
            for (int i = 0; i < 34; ++i) ws.hand13[i] = hPengBase[i];
            ws.hand13[d]--;
        }
        __syncwarp();
        float val = NEG_INF;
        if (d == TILE_BAI) {
            if ((inOwnCircle || preMeldBT) && liveWall >= 4) {
                if (lane == 0) {
                    ws.earlyDone = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds + 1).Baotou ? 1 : 0;
                }
                __syncwarp();
                if (ws.earlyDone) {
                    int nc = inOwnCircle ? (v.ChainCount + 1) : 1;
                    int np = inOwnCircle ? (v.ChainPiao + 1) : 1;
                    val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, openMelds + 1, nc, np, liveWall, true);
                }
            }
        } else {
            Hand13Eval en = ws.candEval[d];
            if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, en, openMelds + 1, chiUsed, liveWall);
            } else if (!en.Baotou && en.MinShanten == 2) {
                val = evalV1_warp(suitTbl, honorTbl, ws, openMelds + 1, chiUsed, liveWall);
            } else {
                val = evalV1Core_warp(suitTbl, honorTbl, ws, en, openMelds + 1, chiUsed, liveWall);
            }
            val -= feedingPenaltyDynamic(b, v, d, postMeldDefMult(v, en));
        }
        if (val > bestPengVal) bestPengVal = val;
    }

    bestPengVal = fmaxf(bestPengVal, responsePostMeldGang_warp(suitTbl, honorTbl, ws, hPengBase, MELD_PENG, target, target, eCur.Baotou));
    if (bestPengVal > bestVal + PENG_CALL_MARGIN) {
        bestVal = bestPengVal;
        bestAct = {ACT_PENG, target, NO_TILE, NO_TILE};
    }

    if (v.Hand[target] == 3 && liveWall > 0) {
        if (lane == 0) {
            for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
            ws.hand13[target] -= 3;
            Hand13Eval eAfter = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds + 1);
            ws.curEval = eAfter;
            bool allowMG = allowMingGang(eAfter, eCur, openMelds);
            ws.earlyDone = allowMG ? 1 : 0;
            if (allowMG) buildHandSuitCtx(suitTbl, honorTbl, ws.hand13, ws.ctx13);
        }
        __syncwarp();
        if (ws.earlyDone) {
            Hand13Eval eAfter = ws.curEval;
            int newChain = inOwnCircle ? (v.ChainCount + 1) : 1;
            int newPiao = inOwnCircle ? v.ChainPiao : 0;
            int remWall = liveWall - 1;
            float myMG = 0.0f, myP = 0.0f;
            #pragma unroll 1
            for (int t = lane; t < NUM_TILES; t += 32) {
                float pt = b.WallProb[t];
                if (pt <= 0.0f || ws.hand13[t] >= 4) continue;
                myMG += pt * gangDrawValue(suitTbl, honorTbl, v, b, ws.hand13, ws.ctx13, eAfter,
                                           openMelds + 1, chiUsed, newChain, newPiao, remWall, t, false);
                myP += pt;
            }
            float mgVal = warpSum(myMG);
            float sumP = warpSum(myP);
            if (sumP > 0.0f) mgVal /= sumP;
            if (mgVal > bestVal + PENG_CALL_MARGIN) {
                bestAct = {ACT_MING_GANG, target, NO_TILE, NO_TILE};
            }
        }
    }
    if (lane == 0) ws.outAct = bestAct;
}

__device__ __noinline__ ChiChoice bestChiOption_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws, int openMelds, int chiUsed, int liveWall, float passVal) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const int target = v.LastDiscard;
    const bool inOwnCircle = v.CatchPlay && v.GodDiscarderSeat == v.Seat;
    ChiChoice best = {passVal, NO_TILE, NO_TILE};

    if (lane == 0) {
        ws.curEval = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    }
    __syncwarp();
    Hand13Eval eCur = ws.curEval;
    bool preMeldBT = (v.Hand[TILE_BAI] >= 2 && eCur.Baotou);
    float chiQuotaPenalty = (chiUsed == 1) ? (0.5f * (float)imax(v.Config.BaseScore, 1)) : 0.0f;

    #pragma unroll 1
    for (int oi = 0; oi < 3; ++oi) {
        int c0, c1;
        if (!chiOptionAt(v.Hand, target, oi, c0, c1)) continue;
        uint8_t hChiBase[34];
        for (int i = 0; i < 34; ++i) hChiBase[i] = v.Hand[i];
        hChiBase[c0]--; hChiBase[c1]--;
        if (lane == 0) {
            buildHandSuitCtx(suitTbl, honorTbl, hChiBase, ws.ctx13);
        }
        __syncwarp();
        #pragma unroll 1
        for (int d = lane; d < TILE_BAI; d += 32) {
            if (hChiBase[d] > 0) {
                ws.candEval[d] = ctxEvalAfterDiscard(suitTbl, honorTbl, ws.ctx13, hChiBase, d, openMelds + 1);
            }
        }
        __syncwarp();

        float bestOptVal = NEG_INF;
        #pragma unroll 1
        for (int d = 0; d < NUM_TILES; ++d) {
            if (hChiBase[d] == 0) continue;
            if (lane == 0) {
                for (int i = 0; i < 34; ++i) ws.hand13[i] = hChiBase[i];
                ws.hand13[d]--;
            }
            __syncwarp();
            float val = NEG_INF;
            if (d == TILE_BAI) {
                if ((inOwnCircle || preMeldBT) && liveWall >= 4) {
                    if (lane == 0) {
                        ws.earlyDone = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds + 1).Baotou ? 1 : 0;
                    }
                    __syncwarp();
                    if (ws.earlyDone) {
                        int nc = inOwnCircle ? (v.ChainCount + 1) : 1;
                        int np = inOwnCircle ? (v.ChainPiao + 1) : 1;
                        val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, openMelds + 1, nc, np, liveWall, true);
                    }
                }
            } else {
                Hand13Eval en = ws.candEval[d];
                if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                    val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, en, openMelds + 1, chiUsed + 1, liveWall);
                } else if (!en.Baotou && en.MinShanten == 2) {
                    val = evalV1_warp(suitTbl, honorTbl, ws, openMelds + 1, chiUsed + 1, liveWall);
                } else {
                    val = evalV1Core_warp(suitTbl, honorTbl, ws, en, openMelds + 1, chiUsed + 1, liveWall);
                }
                if (en.MinShanten >= 2) val -= chiQuotaPenalty;
                val -= feedingPenaltyDynamic(b, v, d, postMeldDefMult(v, en));
            }
            if (val > bestOptVal) bestOptVal = val;
        }
        bestOptVal = fmaxf(bestOptVal, responsePostMeldGang_warp(suitTbl, honorTbl, ws, hChiBase, MELD_CHI, c0, c1, eCur.Baotou));
        if (bestOptVal > best.value + CHI_CALL_MARGIN) {
            best = {bestOptVal, c0, c1};
        }
    }
    return best;
}

__device__ __noinline__ void decideResponseChi_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                    WarpSolverShared& ws) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    GpuAction passAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    if (viewRestricted(v) || v.LastDiscard == NO_TILE || v.LastDiscard == TILE_BAI || !tileIsSuited(v.LastDiscard)) {
        if (lane == 0) ws.outAct = passAct;
        return;
    }
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    if (chiUsed >= MAX_CHI_MELDS) {
        if (lane == 0) ws.outAct = passAct;
        return;
    }
    int target = v.LastDiscard;
    if (!hasChiOption(v.Hand, target)) {
        if (lane == 0) ws.outAct = passAct;
        return;
    }

    int liveWall = viewLiveWall(v);
    bool inOwnCircle = (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
    int cCount = inOwnCircle ? v.ChainCount : 0;
    int cPiao = inOwnCircle ? v.ChainPiao : 0;

    if (lane == 0) {
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
    }
    __syncwarp();
    float passVal = evalImmediateDraw_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, liveWall, cCount, cPiao);

    ChiChoice choice = bestChiOption_warp(suitTbl, honorTbl, ws, openMelds, chiUsed, liveWall, passVal);
    if (lane == 0) ws.outAct = (choice.first == NO_TILE) ? passAct : GpuAction{ACT_CHI, target, choice.first, choice.second};
}

__device__ __noinline__ void solverDecideWarp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              WarpSolverShared& ws) {
    if (threadIdx.x == 0) {
        buildBelief(ws.gv, ws.b);
        ws.outAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    }
    __syncwarp();
    if (ws.gv.Phase == 0) decideDraw_warp(suitTbl, honorTbl, ws);
    else if (ws.gv.Phase == 1) decideResponsePeng_warp(suitTbl, honorTbl, ws);
    else if (ws.gv.Phase == 2) decideResponseChi_warp(suitTbl, honorTbl, ws);
    __syncwarp();
}

__device__ __forceinline__ void policyDecideWarp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                 WarpSolverShared& ws, int32_t policy) {
    if (policy == POLICY_TSUMOGIRI) {
        if (threadIdx.x == 0) {
            const GpuView& v = ws.gv;
            if (v.Phase == 0) {
                int d = NO_TILE;
                if (v.DrawnTile != NO_TILE && v.Hand[v.DrawnTile] > 0) {
                    d = v.DrawnTile;
                } else {
                    for (int t = 0; t < NUM_TILES; ++t) {
                        if (v.Hand[t] > 0) { d = t; break; }
                    }
                }
                ws.outAct = {ACT_DISCARD, d, NO_TILE, NO_TILE};
            } else {
                ws.outAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
            }
        }
        __syncwarp();
        return;
    }
    solverDecideWarp(suitTbl, honorTbl, ws);
}

// -------------------- Exact Simulator Helpers --------------------

__device__ int safeDefaultDiscard(const uint8_t* h, int drawn, bool restricted) {
    if (restricted && drawn != NO_TILE && h[drawn] > 0) return drawn;
    if (drawn != NO_TILE && h[drawn] > 0) return drawn;
    for (int t = 0; t < NUM_TILES; ++t) if (h[t] > 0) return t;
    return 0;
}

__device__ void addWinPayoffs(int winner, int dealer, int fan, int base, int32_t* delta) {
    int unit = base * fan;
    if (winner == dealer) {
        for (int s = 0; s < 4; ++s) delta[s] = (s == winner) ? (24 * unit) : (-8 * unit);
    } else {
        for (int s = 0; s < 4; ++s) delta[s] = (s == winner) ? (10 * unit) : ((s == dealer) ? (-8 * unit) : (-1 * unit));
    }
}

// -------------------- Kernel 1: Batch View Evaluation (1 Warp = 1 View) --------------------
__device__ __forceinline__ void eval_views_body(const uint64_t* __restrict__ suitTbl,
                                                const uint64_t* __restrict__ honorTbl,
                                                const GpuView* __restrict__ views,
                                                int32_t count,
                                                GpuAction* __restrict__ outActs,
                                                WarpSolverShared& ws,
                                                int vid) {
    if (vid >= count) return;
    if (threadIdx.x == 0) {
        ws.gv = views[vid];
    }
    __syncwarp();
    solverDecideWarp(suitTbl, honorTbl, ws);
    if (threadIdx.x == 0) {
        outActs[vid] = ws.outAct;
    }
}

#ifndef HACHIMITSU_SYCL
extern "C" __global__ void eval_views_kernel(const uint64_t* __restrict__ suitTbl,
                                             const uint64_t* __restrict__ honorTbl,
                                             const GpuView* __restrict__ views,
                                             int32_t count,
                                             GpuAction* __restrict__ outActs) {
    int vid = (int)blockIdx.x;
    if (vid >= count) return;
    __shared__ WarpSolverShared ws;
    eval_views_body(suitTbl, honorTbl, views, count, outActs, ws, vid);
}
#endif

// -------------------- Kernel 2: Warp-Cooperative Match Simulator (1 Warp = 1 Match) --------------------
// mode == 0: 4x V8 Self-Play (lanesPerSeed = 1)
// mode == 1: 2v2 Duplicate (lanesPerSeed = 2; lane 0 = [V8, B, V8, B], lane 1 = [B, V8, B, V8])
struct WarpMatchState {
    WarpSolverShared s;
    GpuMatchOut out;
    GoPCG rng;
    uint8_t wall[136];
    uint8_t hands[4][34];
    GpuMeld melds[4][4];
    int32_t meldCnt[4];
    int8_t discards[4][32];
    int32_t discLen[4];
    int32_t chainCount[4];
    int32_t chainPiao[4];
    uint8_t preDrawBT[4];
    uint8_t totalJokers[4];
    int32_t drawCnt[4];
    int32_t seatPolicy[4];
    int32_t delta[4];
    int32_t dealer;
    int32_t wallPos;
    int32_t turn;
    int32_t drawn;
    int32_t catchPlay;
    int32_t godDiscarder;
    int32_t winner;
    int32_t winFan;
    HuResult winRes;
    int32_t curPolicy;
    int32_t roundOver;
    int32_t turnContinue;
    int32_t needDecide;
    int32_t claimed;
    int32_t lastDisc;
    int32_t respSeat;
};

__device__ __forceinline__ void fillSharedView(WarpMatchState& m, const GpuRuleConfig& cfg, int roundNo,
                                               int seat, int phase, int drawnT, int lastD, int lastDSeat) {
    GpuView& gv = m.s.gv;
    gv.Seat = seat;
    gv.Dealer = m.dealer;
    gv.RoundNo = roundNo;
    gv.TotalRounds = cfg.Rounds;
    for (int s = 0; s < 4; ++s) gv.Scores[s] = m.out.Scores[s];
    gv.Phase = phase;
    gv.DrawnTile = drawnT;
    gv.LastDiscard = lastD;
    gv.LastDiscardSeat = lastDSeat;
    gv.WallRemaining = 136 - m.wallPos;
    gv.PreDrawBaotou = m.preDrawBT[seat] ? 1 : 0;
    gv.ChainCount = m.chainCount[seat];
    gv.ChainPiao = m.chainPiao[seat];
    gv.CatchPlay = m.catchPlay;
    gv.GodDiscarderSeat = m.godDiscarder;
    gv.Config = cfg;
    for (int t = 0; t < 34; ++t) gv.Hand[t] = m.hands[seat][t];
    for (int s = 0; s < 4; ++s) {
        gv.MeldCnt[s] = m.meldCnt[s];
        for (int i = 0; i < m.meldCnt[s]; ++i) gv.Melds[s][i] = m.melds[s][i];
        gv.DiscLen[s] = m.discLen[s];
        for (int i = 0; i < m.discLen[s]; ++i) gv.Discards[s][i] = m.discards[s][i];
    }
}

__device__ __forceinline__ void sim_matches_body(const uint64_t* __restrict__ suitTbl,
                                                 const uint64_t* __restrict__ honorTbl,
                                                 int32_t policyB,
                                                 GpuRuleConfig cfg,
                                                 uint64_t baseSeed,
                                                 uint64_t seedStride,
                                                 int32_t numSeeds,
                                                 int32_t mode,
                                                 GpuMatchOut* __restrict__ outMatches,
                                                 WarpMatchState& m,
                                                 int mid) {
    int lanesPerSeed = (mode == 1) ? 2 : 1;
    if (mid >= numSeeds * lanesPerSeed) return;
    const int lane = (int)threadIdx.x;

    if (lane == 0) {
        int seedIdx = mid / lanesPerSeed;
        int mLane = mid % lanesPerSeed;
        uint64_t mSeed = baseSeed + (uint64_t)seedIdx * seedStride;
        if (mode == 0) {
            m.seatPolicy[0] = POLICY_V8;
            m.seatPolicy[1] = POLICY_V8;
            m.seatPolicy[2] = POLICY_V8;
            m.seatPolicy[3] = POLICY_V8;
        } else if (mLane == 0) {
            m.seatPolicy[0] = POLICY_V8; m.seatPolicy[1] = policyB;
            m.seatPolicy[2] = POLICY_V8; m.seatPolicy[3] = policyB;
        } else {
            m.seatPolicy[0] = policyB; m.seatPolicy[1] = POLICY_V8;
            m.seatPolicy[2] = policyB; m.seatPolicy[3] = POLICY_V8;
        }
        m.rng.seed(mSeed, mSeed ^ 0x9e3779b97f4a7c15ULL);
        for (int s = 0; s < 4; ++s) {
            m.out.Scores[s] = 0; m.out.PairW[s] = 0.0f; m.out.Ranks[s] = 0.0f;
            m.out.Wins[s] = 0; m.out.FanSum[s] = 0; m.out.BTWins[s] = 0; m.out.QiduiWins[s] = 0;
            m.out.Piao1[s] = 0; m.out.Piao2[s] = 0; m.out.Gangs[s] = 0; m.out.FourBai[s] = 0;
            m.out.MaxFan[s] = 0; m.out.Pengs[s] = 0; m.out.Chis[s] = 0; m.out.WinTurnSum[s] = 0;
            m.out.DlrCnt[s] = 0; m.out.DlrWin[s] = 0; m.out.DlrScore[s] = 0;
            m.out.NonCnt[s] = 0; m.out.NonWin[s] = 0; m.out.NonScore[s] = 0;
            for (int j = 0; j < 3; ++j) { m.out.JCount[s][j] = 0; m.out.JWin[s][j] = 0; m.out.JScore[s][j] = 0; }
        }
        m.out.Ryukyoku = 0; m.out.Pad = 0;
        m.dealer = 0;
    }
    __syncwarp();

    for (int r = 1; r <= cfg.Rounds; ++r) {
        if (lane == 0) {
            m.rng.shuffleDeck(m.wall);
            for (int s = 0; s < 4; ++s) {
                for (int t = 0; t < 34; ++t) m.hands[s][t] = 0;
                m.meldCnt[s] = 0; m.discLen[s] = 0;
                m.chainCount[s] = 0; m.chainPiao[s] = 0;
                m.preDrawBT[s] = 0; m.totalJokers[s] = 0;
                m.drawCnt[s] = 0; m.delta[s] = 0;
            }
            m.wallPos = 0;
            for (int k = 0; k < 13; ++k) {
                for (int off = 0; off < 4; ++off) {
                    int s = (m.dealer + off) & 3;
                    int t = (int)m.wall[m.wallPos++];
                    m.hands[s][t]++;
                    if (t == TILE_BAI) m.totalJokers[s]++;
                }
            }
            m.preDrawBT[m.dealer] = evalHand13(suitTbl, honorTbl, m.hands[m.dealer], 0).Baotou ? 1 : 0;
            m.drawn = (int)m.wall[m.wallPos++];
            m.hands[m.dealer][m.drawn]++;
            if (m.drawn == TILE_BAI) m.totalJokers[m.dealer]++;
            m.drawCnt[m.dealer]++;
            m.turn = m.dealer;
            m.catchPlay = 0;
            m.godDiscarder = -1;
            m.winner = -1;
            m.winFan = 0;
        }
        __syncwarp();

        for (int turns = 1; turns <= 400; ++turns) {
            if (lane == 0) {
                fillSharedView(m, cfg, r, m.turn, 0, m.drawn, NO_TILE, -1);
                m.curPolicy = m.seatPolicy[m.turn];
                m.roundOver = 0;
                m.turnContinue = 0;
                m.claimed = 0;
            }
            __syncwarp();

            policyDecideWarp(suitTbl, honorTbl, m.s, m.curPolicy);

            if (lane == 0) {
                int turn = m.turn;
                int drawn = m.drawn;
                int liveRem = 136 - m.wallPos - DEAD_WALL_TILES;
                if (liveRem < 0) liveRem = 0;
                bool restricted = (m.catchPlay != 0 && m.godDiscarder >= 0 && m.godDiscarder != turn);
                GpuAction act = m.s.outAct;

                if (act.Kind == ACT_HU) {
                    if (drawn != NO_TILE) {
                        uint8_t h13[34];
                        for (int i = 0; i < 34; ++i) h13[i] = m.hands[turn][i];
                        h13[drawn]--;
                        HuResult hr = evalHuFull(suitTbl, honorTbl, h13, drawn, m.meldCnt[turn], m.chainCount[turn], m.chainPiao[turn], cfg.YouCaiBiKao);
                        if (hr.CanHu) {
                            m.winner = turn;
                            m.winFan = hr.Fan;
                            m.winRes = hr;
                            addWinPayoffs(m.winner, m.dealer, m.winFan, cfg.BaseScore, m.delta);
                            m.roundOver = 1;
                        }
                    }
                    if (!m.roundOver) {
                        act.Kind = ACT_DISCARD;
                        act.Tile = safeDefaultDiscard(m.hands[turn], drawn, restricted);
                    }
                } else if (act.Kind == ACT_AN_GANG) {
                    int t = act.Tile;
                    if (liveRem > 0 && t >= 0 && t < TILE_BAI && m.hands[turn][t] == 4 && m.meldCnt[turn] < 4) {
                        m.hands[turn][t] -= 4;
                        GpuMeld gm = {MELD_AN_GANG, 4, (int8_t)turn, 0, {(int8_t)t, (int8_t)t, (int8_t)t, (int8_t)t}};
                        m.melds[turn][m.meldCnt[turn]++] = gm;
                        m.chainCount[turn]++;
                        m.out.Gangs[turn]++;
                        m.preDrawBT[turn] = evalHand13(suitTbl, honorTbl, m.hands[turn], m.meldCnt[turn]).Baotou ? 1 : 0;
                        m.drawn = (int)m.wall[m.wallPos++];
                        m.hands[turn][m.drawn]++;
                        if (m.drawn == TILE_BAI) m.totalJokers[turn]++;
                        m.drawCnt[turn]++;
                        m.turnContinue = 1;
                    } else {
                        act.Kind = ACT_DISCARD;
                        act.Tile = safeDefaultDiscard(m.hands[turn], drawn, restricted);
                    }
                } else if (act.Kind == ACT_BU_GANG) {
                    int t = act.Tile;
                    bool upgraded = false;
                    if (!restricted && liveRem > 0 && t >= 0 && t < TILE_BAI && m.hands[turn][t] >= 1) {
                        for (int i = 0; i < m.meldCnt[turn]; ++i) {
                            if (m.melds[turn][i].Kind == MELD_PENG && m.melds[turn][i].Tiles[0] == t) {
                                m.hands[turn][t]--;
                                m.melds[turn][i].Kind = MELD_BU_GANG;
                                m.melds[turn][i].Tiles[3] = (int8_t)t;
                                m.melds[turn][i].Len = 4;
                                upgraded = true;
                                break;
                            }
                        }
                    }
                    if (upgraded) {
                        m.chainCount[turn]++;
                        m.out.Gangs[turn]++;
                        m.preDrawBT[turn] = evalHand13(suitTbl, honorTbl, m.hands[turn], m.meldCnt[turn]).Baotou ? 1 : 0;
                        m.drawn = (int)m.wall[m.wallPos++];
                        m.hands[turn][m.drawn]++;
                        if (m.drawn == TILE_BAI) m.totalJokers[turn]++;
                        m.drawCnt[turn]++;
                        m.turnContinue = 1;
                    } else {
                        act.Kind = ACT_DISCARD;
                        act.Tile = safeDefaultDiscard(m.hands[turn], drawn, restricted);
                    }
                }

                if (!m.roundOver && !m.turnContinue) {
                    int d = restricted ? drawn : act.Tile;
                    if (d < 0 || d >= NUM_TILES || m.hands[turn][d] == 0) {
                        d = safeDefaultDiscard(m.hands[turn], drawn, restricted);
                    }
                    uint8_t handBefore[34];
                    for (int i = 0; i < 34; ++i) handBefore[i] = m.hands[turn][i];
                    m.hands[turn][d]--;
                    if (m.discLen[turn] < 32) m.discards[turn][m.discLen[turn]++] = (int8_t)d;
                    m.lastDisc = d;

                    if (d == TILE_BAI) {
                        if (isPiaoDiscard(suitTbl, honorTbl, handBefore, m.preDrawBT[turn] != 0, m.meldCnt[turn])) {
                            m.chainCount[turn]++;
                            m.chainPiao[turn]++;
                        } else {
                            m.chainCount[turn] = 0;
                            m.chainPiao[turn] = 0;
                        }
                        m.catchPlay = 1;
                        m.godDiscarder = turn;
                    } else {
                        m.chainCount[turn] = 0;
                        m.chainPiao[turn] = 0;
                        if (m.catchPlay && m.godDiscarder == turn) {
                            m.catchPlay = 0;
                            m.godDiscarder = -1;
                        }
                    }
                }
            }
            __syncwarp();
            if (m.roundOver) break;
            if (m.turnContinue) continue;

            // Peng / Ming-Gang responses
            if (m.lastDisc != TILE_BAI) {
                for (int off = 1; off <= 3; ++off) {
                    if (lane == 0) {
                        int s = (m.turn + off) & 3;
                        int d = m.lastDisc;
                        m.needDecide = 0;
                        if (!(m.catchPlay && m.godDiscarder >= 0 && m.godDiscarder != s) &&
                            m.hands[s][d] >= 2 && m.meldCnt[s] < 4) {
                            fillSharedView(m, cfg, r, s, 1, NO_TILE, d, m.turn);
                            m.curPolicy = m.seatPolicy[s];
                            m.respSeat = s;
                            m.needDecide = 1;
                        }
                    }
                    __syncwarp();
                    if (!m.needDecide) continue;

                    policyDecideWarp(suitTbl, honorTbl, m.s, m.curPolicy);

                    if (lane == 0) {
                        int s = m.respSeat;
                        int d = m.lastDisc;
                        int turn = m.turn;
                        int liveRem = 136 - m.wallPos - DEAD_WALL_TILES;
                        if (liveRem < 0) liveRem = 0;
                        GpuAction ra = m.s.outAct;
                        if (ra.Kind == ACT_MING_GANG && m.hands[s][d] == 3 && liveRem > 0) {
                            if (m.discLen[turn] > 0) m.discLen[turn]--;
                            m.hands[s][d] -= 3;
                            GpuMeld gm = {MELD_MING_GANG, 4, (int8_t)turn, 0, {(int8_t)d, (int8_t)d, (int8_t)d, (int8_t)d}};
                            m.melds[s][m.meldCnt[s]++] = gm;
                            if (m.catchPlay && m.godDiscarder == s) m.chainCount[s]++;
                            else { m.chainCount[s] = 1; m.chainPiao[s] = 0; }
                            m.out.Gangs[s]++;
                            m.preDrawBT[s] = evalHand13(suitTbl, honorTbl, m.hands[s], m.meldCnt[s]).Baotou ? 1 : 0;
                            m.drawn = (int)m.wall[m.wallPos++];
                            m.hands[s][m.drawn]++;
                            if (m.drawn == TILE_BAI) m.totalJokers[s]++;
                            m.drawCnt[s]++;
                            m.turn = s;
                            m.claimed = 1;
                        } else if (ra.Kind == ACT_PENG) {
                            bool wasBT = evalHand13(suitTbl, honorTbl, m.hands[s], m.meldCnt[s]).Baotou;
                            if (m.discLen[turn] > 0) m.discLen[turn]--;
                            m.hands[s][d] -= 2;
                            GpuMeld gm = {MELD_PENG, 3, (int8_t)turn, 0, {(int8_t)d, (int8_t)d, (int8_t)d, (int8_t)NO_TILE}};
                            m.melds[s][m.meldCnt[s]++] = gm;
                            if (!(m.catchPlay && m.godDiscarder == s)) {
                                m.chainCount[s] = 0;
                                m.chainPiao[s] = 0;
                                m.preDrawBT[s] = wasBT ? 1 : 0;
                            }
                            m.out.Pengs[s]++;
                            m.turn = s;
                            m.drawn = NO_TILE;
                            m.claimed = 1;
                        }
                    }
                    __syncwarp();
                    if (m.claimed) break;
                }

                // Chi response
                if (!m.claimed) {
                    if (lane == 0) {
                        int next = (m.turn + 1) & 3;
                        int d = m.lastDisc;
                        m.needDecide = 0;
                        if ((!m.catchPlay || m.godDiscarder == next) && tileIsSuited(d) && m.meldCnt[next] < 4 &&
                            countChiMelds(m.melds[next], m.meldCnt[next]) < MAX_CHI_MELDS && hasChiOption(m.hands[next], d)) {
                            fillSharedView(m, cfg, r, next, 2, NO_TILE, d, m.turn);
                            m.curPolicy = m.seatPolicy[next];
                            m.respSeat = next;
                            m.needDecide = 1;
                        }
                    }
                    __syncwarp();
                    if (m.needDecide) {
                        policyDecideWarp(suitTbl, honorTbl, m.s, m.curPolicy);
                        if (lane == 0) {
                            int next = m.respSeat;
                            int d = m.lastDisc;
                            int turn = m.turn;
                            GpuAction ra = m.s.outAct;
                            if (ra.Kind == ACT_CHI && ra.Chi0 >= 0 && ra.Chi1 >= 0 &&
                                m.hands[next][ra.Chi0] > 0 && m.hands[next][ra.Chi1] > 0) {
                                bool wasBT = evalHand13(suitTbl, honorTbl, m.hands[next], m.meldCnt[next]).Baotou;
                                if (m.discLen[turn] > 0) m.discLen[turn]--;
                                m.hands[next][ra.Chi0]--;
                                m.hands[next][ra.Chi1]--;
                                GpuMeld gm = {MELD_CHI, 3, (int8_t)turn, 0, {(int8_t)ra.Chi0, (int8_t)d, (int8_t)ra.Chi1, (int8_t)NO_TILE}};
                                m.melds[next][m.meldCnt[next]++] = gm;
                                if (!(m.catchPlay && m.godDiscarder == next)) {
                                    m.chainCount[next] = 0;
                                    m.chainPiao[next] = 0;
                                    m.preDrawBT[next] = wasBT ? 1 : 0;
                                }
                                m.out.Chis[next]++;
                                m.turn = next;
                                m.drawn = NO_TILE;
                                m.claimed = 1;
                            }
                        }
                        __syncwarp();
                    }
                }
            }

            if (m.claimed) continue;

            if (lane == 0) {
                int liveRem = 136 - m.wallPos - DEAD_WALL_TILES;
                if (liveRem <= 0) {
                    m.out.Ryukyoku++;
                    m.roundOver = 1;
                } else {
                    m.turn = (m.turn + 1) & 3;
                    m.preDrawBT[m.turn] = evalHand13(suitTbl, honorTbl, m.hands[m.turn], m.meldCnt[m.turn]).Baotou ? 1 : 0;
                    m.drawn = (int)m.wall[m.wallPos++];
                    m.hands[m.turn][m.drawn]++;
                    if (m.drawn == TILE_BAI) m.totalJokers[m.turn]++;
                    m.drawCnt[m.turn]++;
                }
            }
            __syncwarp();
            if (m.roundOver) break;
        }

        if (lane == 0) {
            for (int s = 0; s < 4; ++s) {
                m.out.Scores[s] += m.delta[s];
                int jb = imin((int)m.totalJokers[s], 2);
                m.out.JCount[s][jb]++;
                m.out.JScore[s][jb] += m.delta[s];
                if (s == m.dealer) {
                    m.out.DlrCnt[s]++;
                    m.out.DlrScore[s] += m.delta[s];
                } else {
                    m.out.NonCnt[s]++;
                    m.out.NonScore[s] += m.delta[s];
                }
            }
            if (m.winner >= 0) {
                int w = m.winner;
                m.out.Wins[w]++;
                m.out.FanSum[w] += m.winFan;
                m.out.WinTurnSum[w] += m.drawCnt[w];
                if (m.winFan > m.out.MaxFan[w]) m.out.MaxFan[w] = m.winFan;
                if (m.winRes.BranchBaotou) m.out.BTWins[w]++;
                if (m.winRes.IsQidui) m.out.QiduiWins[w]++;
                if (m.winRes.HasFourBaiban) m.out.FourBai[w]++;
                if (m.chainPiao[w] >= 1) m.out.Piao1[w]++;
                if (m.chainPiao[w] >= 2) m.out.Piao2[w]++;
                int jb = imin((int)m.totalJokers[w], 2);
                m.out.JWin[w][jb]++;
                if (w == m.dealer) m.out.DlrWin[w]++;
                else m.out.NonWin[w]++;
                m.dealer = w;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        for (int i = 0; i < 4; ++i) {
            float w = 0.0f;
            int better = 0, tied = 0;
            for (int j = 0; j < 4; ++j) {
                if (i == j) continue;
                if (m.out.Scores[i] > m.out.Scores[j]) w += 1.0f;
                else if (m.out.Scores[i] == m.out.Scores[j]) { w += 0.5f; tied++; }
                else better++;
            }
            m.out.PairW[i] = w;
            m.out.Ranks[i] = (float)(better + 1) + 0.5f * (float)tied;
        }
        outMatches[mid] = m.out;
    }
}

#ifndef HACHIMITSU_SYCL
extern "C" __global__ void sim_matches_kernel(const uint64_t* __restrict__ suitTbl,
                                              const uint64_t* __restrict__ honorTbl,
                                              int32_t policyB,
                                              GpuRuleConfig cfg,
                                              uint64_t baseSeed,
                                              uint64_t seedStride,
                                              int32_t numSeeds,
                                              int32_t mode,
                                              GpuMatchOut* __restrict__ outMatches) {
    int lanesPerSeed = (mode == 1) ? 2 : 1;
    int mid = (int)blockIdx.x;
    if (mid >= numSeeds * lanesPerSeed) return;
    __shared__ WarpMatchState m;
    sim_matches_body(suitTbl, honorTbl, policyB, cfg, baseSeed, seedStride, numSeeds, mode, outMatches, m, mid);
}
#endif
