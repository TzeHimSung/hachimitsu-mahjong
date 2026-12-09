// Exact Hangzhou Mahjong Pure-Mathematical Simulator & Solver for NVIDIA RTX 5080 (Blackwell sm_120).
// Compiled at runtime via NVRTC with zero external headers and zero recursion.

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

struct GpuRuleConfig {
    int32_t BaseScore;
    int32_t Rounds;
    int32_t YouCaiBiKao;
    int32_t Pad0;
};

struct GpuSolverParams {
    int32_t UseSmoothPiaoMargin;
    int32_t DynamicFrozenHazard;
    float PiaoBaseMargin;
    float PiaoLateMargin;
    float PiaoLeadMargin;
    float PiaoTrailMargin;
    float FrozenHazardRatio;
    float UpgradeBTLeadMargin;

    int32_t EnableShapeQuality;
    int32_t ZeroJokerSpeedBoost;
    int32_t ShapeOnBaotou;
    int32_t QiduiDeadPenalty;
    float ShapeWeight;
    float ZeroJokerBTDamp;
    float DealerKeepBonusBase;
    float OppFanBase;
    float OppFanPerJoker;
    float OppProgShift;
    float OppHazardScale;
    float PengCallMargin;
    float ChiCallMargin;

    int32_t EnableRiverReading;
    int32_t ZeroMeanRiver;
    float RiverTenpaiWeight;
    float RiverSuitFeedWeight;
    float FeedPengScale;
    float FeedChiScale;

    int32_t EnableV1MeldBackup;
    int32_t S1ProtectQidui;
    int32_t EnableTenpaiMeldBT;
    int32_t EnableV1Shanten3;
    int32_t EnableTenpaiUpgrade;
    int32_t AllowFreeGang;
    int32_t EnableExactTenpaiUp;
    int32_t SameShantenV1MaxSh;
    int32_t SameShantenImmDraw;
    int32_t MeldEvalTenpaiUp;
    float V1MeldScale;

    int32_t EnableMeldToPiao;
    int32_t EnableV1MeldDecision;
    int32_t UseEmpiricalLiveHazard;
    int32_t DynamicDefenseFeed;
    float OpenBaotouBoost;
    float LiveHazProgShift;
    float DefenseFeedScale;

    int32_t EnableMeldEvalConsistency;
    int32_t DisableSingleTableRiskAverse;
    int32_t ExpandDynamicDefenseToDealer;
    int32_t SmartQiduiProtect;
    int32_t EnableExactV2Sh2;
    int32_t PruneDominatedV1;
    float J1OpenBaotouBoost;
    int32_t DisablePiaoFan8Tax;
    int32_t EnableExactGangEval;
    int32_t EnableQiduiDeadSwap;

    int32_t ExactWinnerDealerBonus;
    float TenpaiMeldBTScale;
    float OpenBTLastRateBoost;
    int32_t CalibrateV0StdSpeed;
    float QiduiRateScale;
    int32_t SmartMeldBonusQidui;
    float JokerPengBonus;
    float JokerChiBonus;
    int32_t BaotouSkipPeng;
    int32_t CalibrateLive240Hazard;
    int32_t ProtectTenpaiFeed;
    float LateUpgradeBTScale;
    int32_t QiduiDisableAtJ1M0;
    int32_t LiveTopAggroMeld;
    int32_t EnableFullTenpaiInV0;
    int32_t EnableV1MeldAtSh2;
    int32_t EnableExactV2Sh1;
    int32_t QiduiScaleJ1Only;
    int32_t EnablePostMeldGang;
    int32_t EnableExactFiniteWall;
    int32_t EnableExactCompetingRisk;
    int32_t EnableExactBreakCircleFeed;
    int32_t EnableExactPiaoStock;
    int32_t UseExactDealerPotential;
    float ExactDealerPotentialVal;
    int32_t EnableExactMeldBaotou;
    int32_t UsePassSh1S1Scale;
    float PassSh1S1Scale;
    int32_t EnableImmDrawTenpaiSwitch;
    int32_t EnableTenpaiMeldExactUnion;
    int32_t V2ChildTopK;
    float QiduiFirstStepScale;
    float QiduiRateScaleJ2;
    int32_t EnableCondWhiteCircle;
    int32_t EnableNonHomogeneousHazard;
    float NonHomogSlope;
    int32_t EnablePassPengChiOption;
    int32_t EnableExactChiArgmax;
    int32_t EnableBranchWiseDrawImp;
    int32_t EnableBranchWiseS1Imp;
    int32_t EnableResponsePostMeldGang;
    int32_t EnableFreeMingGang;
    int32_t DisableHistoricalGangFanTax;
    int32_t EnableExactMeld4Belief;
    int32_t CalibrateLive50Fan;
    int32_t CalibrateLive50Hazard;
    int32_t EnablePassV1AtSh2;
    int32_t EnableS1AtSh3;
    int32_t EnableV1MeldAndPassAtSh3;
    int32_t EnableBaotouPostMeldGang;
    int32_t SameShantenV1Core;
    int32_t EnableRiverMobility;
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

// -------------------- Small helpers --------------------

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__device__ __forceinline__ bool tileIsSuited(int t) { return t >= 0 && t < TILE_EAST; }
__device__ __forceinline__ int tileSuit(int t) { return t < 9 ? 0 : (t < 18 ? 1 : (t < 27 ? 2 : 3)); }
__device__ __forceinline__ int tileRank(int t) { return t < 27 ? (t % 9) : (t - 27); }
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
    int kind = v.Melds[v.Seat][m-1].Kind;
    if (kind != MELD_PENG && kind != MELD_CHI) return false;
    int n = 0;
    for (int t=0; t<NUM_TILES; ++t) n += v.Hand[t];
    return n == 14 - 3*m;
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
    case 4: step(0,4); step(1,3); step(2,2); step(3,1); step(4,0); break;
    case 3: step(0,3); step(1,2); step(2,1); step(3,0); break;
    case 2: step(0,2); step(1,1); step(2,0); break;
    case 1: step(0,1); step(1,0); break;
    default: step(0,0); break;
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
    if (a == 0) return b - 1;       // (0,1)->0, (0,2)->1, (0,3)->2
    if (a == 1) return b + 1;       // (1,2)->3, (1,3)->4
    return 5;                       // (2,3)->5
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

// -------------------- TableBelief (exact port of belief.go) --------------------

struct BareOdds { float win, fan; };
struct TurnEstimate { float surv, loss; };
struct TableBelief {
    uint8_t Rem[34];
    int32_t TotalUnseen;
    float WallProb[34];
    float ExpOppJokers;
    float OppLambda[4];
    float OppFrozenLambda[4];
    float OppExpFan[4];
    float frozenFanDelta[4];
    int bareMask, bareRootLive;
    BareOdds bareNext[3][4];
    TurnEstimate bareEdge[3][3];
    int32_t OppHandSize[4];
    uint64_t OppDiscMask[4];
    int32_t OppLateMidCuts[4];
    float OppSuitWeight[4][4];
    float TableSuitMob[4], LeftSuitMob[4];
    float WinMult;
    float LossMult[4];
    float DealerKeepBonus;
    float DrawValue;
    float SurvTurn;
    float SurvFrozen;
    float OppLossTurn;
    float OppLossFrozen;
    float RiskScale;
    float SurvFuture[20];
    float OppLossFuture[20];
};

__device__ __forceinline__ int hazardOffset(const GpuView& v, int liveWall) {
    return imax(0, (viewLiveWall(v) - liveWall) / 4);
}

__device__ __forceinline__ void turnRisk(const TableBelief& b, const GpuSolverParams& p, int step, int live,
                                          bool frozen, float& surv, float& loss) {
    if (b.bareMask && live >= 4 && live <= 6) {
        int mode = frozen ? 1 : (p.EnableNonHomogeneousHazard && step >= 0 ? 2 : 0);
        TurnEstimate z = b.bareEdge[mode][live-4];
        surv = z.surv; loss = z.loss;
    } else if (frozen) {
        surv = b.SurvFrozen;
        loss = b.OppLossFrozen;
    } else if (p.EnableNonHomogeneousHazard && step >= 0) {
        int idx = imin(step, 19);
        surv = b.SurvFuture[idx];
        loss = b.OppLossFuture[idx];
    } else {
        surv = b.SurvTurn;
        loss = b.OppLossTurn;
    }
}

__device__ __forceinline__ float homogeneousBackup(const TableBelief& b,const GpuSolverParams& p,int live,float child) {
    float sv,ls;
    turnRisk(b,p,-1,live,false,sv,ls);
    return sv*child-ls;
}

__device__ __forceinline__ float beliefWinUtility(const TableBelief& b, const GpuView& v, const GpuSolverParams& p, int fan) {
    float u = b.WinMult * (float)fan;
    if (p.UseExactDealerPotential || p.ExactWinnerDealerBonus) {
        // V6-0: Whoever wins becomes next dealer (谁胡谁坐庄) -> full DealerKeepBonus for ALL seats!
        u += b.DealerKeepBonus;
    } else {
        if (v.Seat == v.Dealer) {
            u += b.DealerKeepBonus;
        } else if (((v.Dealer + 1) & 3) == v.Seat) {
            u += 0.65f * b.DealerKeepBonus;
        } else {
            u += 0.20f * b.DealerKeepBonus;
        }
    }
    return u;
}

__device__ __forceinline__ float beliefOppLossCost(const TableBelief& b, const GpuView& v, const GpuSolverParams& p, int oppSeat, float fan) {
    float lossCost = b.LossMult[oppSeat] * fan;
    if (p.UseExactDealerPotential) return lossCost;
    if (p.ExactWinnerDealerBonus) {
        // V6-0: Whoever wins becomes dealer!
        // If I am dealer, losing knocks me off dealer (+1.0 bonus).
        // If I am non-dealer, opponent winning gives THEM dealer (modest +0.33 dealer continuation loss).
        if (v.Seat == v.Dealer) {
            lossCost += b.DealerKeepBonus;
        } else {
            lossCost += 0.33f * b.DealerKeepBonus;
        }
    } else {
        if (v.Seat == v.Dealer) {
            lossCost += b.DealerKeepBonus;
        } else if (oppSeat == v.Dealer) {
            lossCost += 0.5f * b.DealerKeepBonus;
        } else {
            if (((v.Dealer + 1) & 3) == v.Seat) {
                lossCost -= 0.65f * b.DealerKeepBonus;
            } else {
                lossCost -= 0.20f * b.DealerKeepBonus;
            }
        }
    }
    return lossCost;
}

__device__ __forceinline__ void opponentDrawRisk(const TableBelief& b, int first, int s, int live, bool frozen,
                                                  float& lam, float& fan) {
    if (b.bareMask & (1 << s)) {
        int distance = (s-first)&3;
        live = imin(live,b.bareRootLive);
        if (live <= distance) { lam = fan = 0; return; }
        int n=0, eligible=0;
        for (int i=0; i<=distance; ++i) if (b.bareMask & (1 << ((first+i)&3))) {
            ++n;
            if (live-i >= 5) ++eligible;
        }
        BareOdds o = b.bareNext[n-1][eligible];
        lam = o.win; fan = o.fan;
        return;
    }
    lam = frozen ? b.OppFrozenLambda[s] : b.OppLambda[s];
    fan = b.OppExpFan[s] + (frozen ? b.frozenFanDelta[s] : 0.0f);
}

__device__ float beliefEndgameLoss(const TableBelief& b, const GpuView& v, const GpuSolverParams& p, int remOppDraws, bool frozen) {
    if (remOppDraws <= 0) return b.DrawValue;
    if (remOppDraws > 3) remOppDraws = 3;
    float surv = 1.0f;
    float expLoss = 0.0f;
    for (int step = 1; step <= remOppDraws; ++step) {
        int o = (v.Seat + step) & 3;
        float lam, fan;
        opponentDrawRisk(b,(v.Seat+1)&3,o,remOppDraws,frozen,lam,fan);
        float lossCost = b.LossMult[o] * fan;
        if (p.EnableExactCompetingRisk || p.UseExactDealerPotential) {
            lossCost = beliefOppLossCost(b, v, p, o, fan);
        } else if (p.ExactWinnerDealerBonus) {
            if (v.Seat == v.Dealer) lossCost += b.DealerKeepBonus;
            else lossCost += 0.33f * b.DealerKeepBonus;
        } else {
            if (v.Seat == v.Dealer) lossCost += b.DealerKeepBonus;
            else if (o == v.Dealer) lossCost += 0.5f * b.DealerKeepBonus;
        }
        expLoss += surv * lam * lossCost;
        surv *= (1.0f - lam);
    }
    return surv * b.DrawValue - expLoss;
}

__device__ __forceinline__ bool earlyRiver(const GpuView& v, int s, int count) {
    for (int o = 0; o < 4; ++o) {
        if (o == s) continue;
        for (int i = 0; i < v.MeldCnt[o]; ++i) {
            const GpuMeld& m = v.Melds[o][i];
            if (m.FromSeat == s && m.Kind != MELD_AN_GANG) ++count;
        }
    }
    return count <= 2;
}

struct Meld4Posterior {
    float held, wall, otherPerSlot, doubleWhite, plainWhite, plainPair;

    __device__ void risk(bool ycbk, int liveBeforeDraw, float& lambda, float& fan) const {
        if (liveBeforeDraw <= 0) { lambda = fan = 0; return; }
        float bt = held - (liveBeforeDraw >= 5 ? 0.10f * doubleWhite : 0.0f);
        float plain = plainPair + (ycbk ? 0.0f : plainWhite);
        lambda = bt + plain;
        fan = lambda > 0 ? (2.0f * bt + plain) / lambda : 0.0f;
    }
};

__device__ __forceinline__ int chooseStock(int n, int k) {
    if (k < 0 || k > n) return 0;
    int c = 1;
    for (int i = 1; i <= k; ++i) c = c * (n - i + 1) / i;
    return c;
}

// Three exchangeable pools of labeled slots; mirror meld4Stock in belief.go.
__device__ Meld4Posterior meld4Stock(const uint8_t* rem, int wall, int hand, int discards, int singles) {
    Meld4Posterior p{};
    if (hand < singles || singles <= 0 || wall <= 0) return p;
    int other = hand - singles, j = rem[TILE_BAI];
    float rho = (float)(hand + discards) / (float)hand;
    float z = 0, sameColor = 0, pwBare = 1;
    for (int a = 0; a <= imin(singles, j); ++a) {
        float pref = chooseStock(singles, a) * pwBare, pwOther = 1;
        for (int b = 0; b <= imin(other, j-a); ++b) {
            int c = j-a-b;
            float w = pref * chooseStock(other, b) * pwOther * chooseStock(wall, c);
            z += w;
            float x = (float)a / singles, y = (float)c / wall;
            p.held += w*x; p.wall += w*y; p.otherPerSlot += w*b;
            p.doubleWhite += w*x*y;
            p.plainWhite += w*(1-x)*y;
            sameColor += w*(1-x)*(1-y);
            pwOther *= rho;
        }
        pwBare *= 16*rho;
    }
    if (z == 0) return Meld4Posterior{};
    p.held /= z; p.wall /= z; p.doubleWhite /= z; p.plainWhite /= z;
    if (other > 0) p.otherPerSlot /= z*other;
    int n = 0, pairs = 0;
    for (int t = 0; t < TILE_BAI; ++t) {
        int r = rem[t];
        n += r; pairs += r*(r-1);
    }
    if (n >= 2) p.plainPair = (sameColor/z) * (float)pairs/(float)(n*(n-1));
    return p;
}

__device__ double whitePartition(int singles, int other, int wall, int j, double rho) {
    if (j < 0) return 0;
    double z=0, sa=1;
    for (int a=0; a<=imin(singles,j); ++a) {
        double sb=1;
        for (int b=0; b<=imin(other,j-a); ++b) {
            z+=sa*chooseStock(singles,a)*sb*chooseStock(other,b)*chooseStock(wall,j-a-b);
            sb*=rho;
        }
        sa*=16*rho;
    }
    return z;
}

// Exact conditional first win/fan for the next bare seat in a rotation.
// This small enumeration only runs for >=2 predictable four-open opponents.
__device__ __noinline__ void populateBare(TableBelief& b, int wall, int hand, int discards, int singles, bool ycbk,
                                          const Meld4Posterior& one) {
    for (int e=0; e<2; ++e) one.risk(ycbk,1+4*e,b.bareNext[0][e].win,b.bareNext[0][e].fan);
    int nBare=__popc(b.bareMask);
    if (nBare<2) return;
    double pair[4]={1,0,0,0};
    int total=0;
    for (int t=0;t<TILE_BAI;++t) {
        int r=b.Rem[t]; total+=r;
        double two=r*(r-1),four=r*(r-1)*(r-2)*(r-3)/2.0;
        pair[3]+=two*pair[2]+four*pair[1]; pair[2]+=two*pair[1]+four; pair[1]+=two;
    }
    double den=1,f=1;
    for (int k=1;k<=3;++k) {
        if (total<2*k) {pair[k]=0;continue;}
        f*=k; den*=(total-2*k+2)*(total-2*k+1); pair[k]*=f/den;
    }
    int j=b.Rem[TILE_BAI], other=hand-singles;
    double rho=(double)(hand+discards)/hand, z=whitePartition(singles,other,wall,j,rho);
    double previous[4]={1.0-b.bareNext[0][0].win,1.0-b.bareNext[0][1].win,0,0};
    for (int n=2;n<=nBare;++n) {
        double first[4]={},extra[4]={},tailZ[5]={};
        for (int fixed=0;fixed<=j;++fixed) tailZ[fixed]=z>0 ? whitePartition(singles-n,other,wall-n,j-fixed,rho)/z : 0;
        int last=1<<(n-1),pre=last-1;
        for (int x=0;x<2*last;++x) {
            int nx=__popc(x);
            double sel=1;
            for (int k=0;k<nx;++k) sel*=16*rho;
            for (int y=0;y<2*last;++y) {
                int fixed=nx+__popc(y);
                if (fixed>j || tailZ[fixed]==0 || (pre&x&~y) || (!ycbk && (pre&y&~x))) continue;
                bool lastX=(x&last)!=0,lastY=(y&last)!=0;
                if (!lastX && lastY && ycbk) continue;
                int mustMatch=(!lastX && !lastY), fails=__popc(pre&~(x|y));
                double labelProb=0;
                for (int k=0;k<=fails;++k) labelProb+=((k&1)?-1.0:1.0)*chooseStock(fails,k)*pair[mustMatch+k];
                double mass=sel*tailZ[fixed]*labelProb;
                int prevBT=pre&x;
                for (int k=prevBT;k;k&=k-1) mass*=0.10;
                for (int e=0;e<=n;++e) {
                    if (prevBT&~((1<<e)-1)) continue;
                    double take=mass*(lastX && lastY && e==n ? .90 : 1.0);
                    first[e]+=take;
                    if (lastX) extra[e]+=take;
                }
            }
        }
        double next[4]={};
        for (int e=0;e<=n;++e) {
            double reach=previous[imin(e,n-1)];
            BareOdds o{};
            if (first[e]>0 && reach>0) {
                o.win=(float)fmin(1.0,first[e]/reach);
                o.fan=(float)(1.0+fmin(1.0,fmax(0.0,extra[e]/first[e])));
            }
            b.bareNext[n-1][e]=o;
            next[e]=fmax(0.0,reach-first[e]);
        }
        for(int e=0;e<4;++e) previous[e]=next[e];
    }
}

__device__ __noinline__ void readClaimMobility(const GpuView& v, int totalDiscards, TableBelief& b) {
    int table[4] = {}, left[4] = {};
    for (int s = 0; s < 4; ++s) {
        if (s == v.Seat) continue;
        for (int i = 0; i < v.DiscLen[s]; ++i) {
            int t = v.Discards[s][i];
            if (t < 0 || t >= NUM_TILES) continue;
            int su = tileSuit(t);
            table[su]++;
            if (s == ((v.Seat + 3) & 3)) left[su]++;
        }
    }
    float td = (float)(table[0] + table[1] + table[2]) + 9.0f;
    float ld = (float)(left[0] + left[1] + left[2]) + 4.5f;
    for (int su = 0; su < 3; ++su) {
        b.TableSuitMob[su] = clampf(1.0f + .75f*((table[su]+3.0f)/td - 1.0f/3), .78f, 1.28f);
        b.LeftSuitMob[su] = clampf(1.0f + .85f*((left[su]+1.5f)/ld - 1.0f/3), .72f, 1.35f);
    }
    if (totalDiscards >= 6) b.TableSuitMob[3] = clampf(1.0f + .60f*((float)table[3]/totalDiscards - .22f), .82f, 1.22f);
}

__device__ __noinline__ void buildBelief(const GpuView& v, const GpuSolverParams& p, TableBelief& b) {
    for (int s = 0; s < 4; ++s) {
        b.TableSuitMob[s] = b.LeftSuitMob[s] = 1.0f;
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

    if (p.EnableRiverMobility) readClaimMobility(v, totalOppDiscards, b);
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
    float dealerBase = p.DealerKeepBonusBase > 0.0f ? p.DealerKeepBonusBase : 3.5f;
    b.DealerKeepBonus = dealerBase * base * fminf(1.0f, (float)remRounds / 2.0f);
    if (v.Seat == v.Dealer) {
        b.DrawValue = b.DealerKeepBonus;
    } else {
        b.DrawValue = -0.33f * b.DealerKeepBonus;
    }

    if (p.UseExactDealerPotential) {
        b.DealerKeepBonus = remRounds > 0 ? p.ExactDealerPotentialVal * base : 0.0f;
        b.DrawValue = v.Seat == v.Dealer ? b.DealerKeepBonus : 0.0f;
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
            if (margin > 25.0f && !p.DisableSingleTableRiskAverse) b.RiskScale = 0.80f;
            else if (margin < -25.0f) b.RiskScale = 1.25f;
        } else if (margin < -45.0f && (float)(myScore - secondOpp) / base < -20.0f) {
            b.RiskScale = 1.12f;
        }
    }

    Meld4Posterior bare{};
    b.bareMask = 0;
    b.bareRootLive = viewLiveWall(v);
    if (p.EnableExactMeld4Belief) {
        int singles = 0;
        for (int s=0; s<4; ++s) if (b.OppHandSize[s] == 1) {
            ++singles;
            if (!v.CatchPlay || v.GodDiscarderSeat != s) b.bareMask |= 1<<s;
        }
        if (b.bareMask) {
            bare = meld4Stock(b.Rem, v.WallRemaining, totalOppHand, totalOppDiscards, singles);
            populateBare(b,v.WallRemaining,totalOppHand,totalOppDiscards,singles,v.Config.YouCaiBiKao,bare);
            int j = b.Rem[TILE_BAI];
            b.ExpOppJokers = (float)j - (float)v.WallRemaining*bare.wall;
            float old=b.WallProb[TILE_BAI];
            if (j>0 && old!=bare.wall) {
                if(old<1.0f) {
                    float scale=(1.0f-bare.wall)/(1.0f-old);
                    for(int t=0;t<TILE_BAI;++t) b.WallProb[t]*=scale;
                }
                b.WallProb[TILE_BAI]=bare.wall;
            }
            for(int mode=0;mode<3;++mode) for(int w=0;w<3;++w) b.bareEdge[mode][w]={1.0f,0.0f};
        }
    }
    bool ordered = p.EnableExactCompetingRisk || (b.bareMask & (b.bareMask-1));
    b.SurvTurn = 1.0f;
    b.SurvFrozen = 1.0f;
    b.OppLossTurn = 0.0f;
    b.OppLossFrozen = 0.0f;
    if (p.EnableNonHomogeneousHazard) {
        for (int k = 1; k < 20; ++k) { b.SurvFuture[k] = 1.0f; b.OppLossFuture[k] = 0.0f; }
    }

    for (int i = 0; i < 4; ++i) {
        int s = ordered ? (v.Seat + i) & 3 : i;
        if (s == v.Seat) continue;
        int mCnt = v.MeldCnt[s];
        float perOppJokers = b.bareMask ?
            (b.OppHandSize[s] == 1 ? bare.held : bare.otherPerSlot*b.OppHandSize[s]) : b.ExpOppJokers/3.0f;
        int gCnt = 0, chiCnt = 0;
        int suitMelds[4] = {0, 0, 0, 0};
        for (int i = 0; i < mCnt; ++i) {
            if (meldIsGang(v.Melds[s][i].Kind)) gCnt++;
            if (v.Melds[s][i].Kind == MELD_CHI) chiCnt++;
            if (v.Melds[s][i].Len > 0 && v.Melds[s][i].Tiles[0] >= 0 && v.Melds[s][i].Tiles[0] < NUM_TILES) {
                suitMelds[tileSuit((int)v.Melds[s][i].Tiles[0])]++;
            }
        }
        int dCnt = v.DiscLen[s];
        float riverSignal = 0.0f;
        int lateMidCuts = 0;
        if ((p.EnableRiverReading || p.ExpandDynamicDefenseToDealer) && dCnt > 0) {
            int suitDisc[4] = {0, 0, 0, 0};
            int suitedDiscTotal = 0, earlyHonorTerm = 0;
            int recentStart = imax(0, dCnt - 3);
            for (int idx = 0; idx < dCnt; ++idx) {
                int dt = (int)v.Discards[s][idx];
                if (dt < 0 || dt >= NUM_TILES) continue;
                int su = tileSuit(dt);
                suitDisc[su]++;
                if (su < 3) {
                    suitedDiscTotal++;
                    int rk = dt % 9;
                    if (idx < 4 && (rk == 0 || rk == 8)) earlyHonorTerm++;
                    if (idx >= recentStart && rk >= 2 && rk <= 6) lateMidCuts++;
                } else if (idx < 4) {
                    earlyHonorTerm++;
                }
            }
            b.OppLateMidCuts[s] = lateMidCuts;
            if (p.EnableRiverReading && p.RiverSuitFeedWeight > 0.0f) {
                float denom = (float)suitedDiscTotal + 4.5f;
                for (int su = 0; su < 3; ++su) {
                    float frac = ((float)suitDisc[su] + 1.5f) / denom;
                    float w = 1.0f + p.RiverSuitFeedWeight * 1.8f * (1.0f / 3.0f - frac) + p.RiverSuitFeedWeight * 0.30f * (float)suitMelds[su];
                    b.OppSuitWeight[s][su] = clampf(w, 0.60f, 1.40f);
                }
                float hw = 1.0f;
                if (suitDisc[3] >= 3 && mCnt >= 1) hw -= 0.22f * p.RiverSuitFeedWeight;
                else if (dCnt >= 6 && suitDisc[3] == 0) hw += 0.15f * p.RiverSuitFeedWeight;
                b.OppSuitWeight[s][3] = clampf(hw, 0.70f, 1.30f);
            }
            if (p.EnableRiverReading && p.RiverTenpaiWeight > 0.0f) {
                if (p.ZeroMeanRiver) {
                    if (dCnt >= 5) {
                        if (lateMidCuts >= 2) riverSignal += 0.50f * p.RiverTenpaiWeight * (float)(lateMidCuts - 1);
                        else if (lateMidCuts == 0 && mCnt == 0) riverSignal -= 0.65f * p.RiverTenpaiWeight;
                    }
                    if (chiCnt >= MAX_CHI_MELDS && mCnt == 2) riverSignal -= 0.45f * p.RiverTenpaiWeight;
                    if (gCnt > 0) riverSignal += 0.35f * p.RiverTenpaiWeight;
                } else {
                    if (dCnt >= 5 && lateMidCuts >= 2) riverSignal += 0.65f * p.RiverTenpaiWeight * (float)lateMidCuts;
                    if (dCnt >= 5 && earlyHonorTerm >= 3 && lateMidCuts >= 1) riverSignal += 0.55f * p.RiverTenpaiWeight;
                    if (chiCnt >= MAX_CHI_MELDS && mCnt == 2) riverSignal -= 0.40f * p.RiverTenpaiWeight;
                    if (gCnt > 0) riverSignal += 0.45f * p.RiverTenpaiWeight;
                }
            }
        }

        float lam, lamF, fan;
        float futureProg = 0, futureShift = 0, futureTemp = 1, futureCond = 0, futureScale = 1;
        bool exactBare = false, live50 = false;
        if (v.CatchPlay && v.GodDiscarderSeat == s) {
            lam = 0.85f;
            lamF = 0.85f;
            int piaoCount = imax(1, oppBaiDiscards[s]);
            fan = 4.0f * (float)(1 << imin(piaoCount - 1, 2));
            if (p.EnableCondWhiteCircle && dCnt <= 2 && mCnt == 0 && oppBaiDiscards[s] == 1 && earlyRiver(v,s,dCnt)) {
                constexpr float q = 0.5f, normal = 0.01f;
                float eventCost = q * lam * fan + (1.0f - q) * normal * 1.25f;
                lamF = lam = q * lam + (1.0f - q) * normal;
                fan = eventCost / lam;
            }
            futureProg = (float)dCnt + 2.75f * (float)mCnt + 1.1f * perOppJokers + riverSignal;
            futureShift = 10.2f;
            futureTemp = 2.7f;
            futureCond = 0.25f;
            futureScale = 1.0f;
        } else if (p.EnableExactMeld4Belief && mCnt >= 4) {
            exactBare = true;
            bare.risk(v.Config.YouCaiBiKao, viewLiveWall(v), lam, fan);
            lamF = lam;
        } else {
            float progShift = p.OppProgShift > 0.0f ? p.OppProgShift : 12.5f;
            float meldProgWeight = 2.4f;
            float progTemp = 3.0f;
            if (p.CalibrateLive240Hazard) {
                // V6-D: Fitted directly to 240 live tables (1,920 rounds) fast daytime pool:
                // m=0: d3-5=0.90%, d6-8=3.79%, d9-11=7.34%
                // m=1: d3-5=2.20%, d6-8=6.59%, d9-11=9.86%
                // m=2: d3-5=4.35%, d6-8=8.31%, d9-11=11.10%
                // m=3: d3-5=6.38%, d6-8=14.38%, d9-11=19.20%
                progShift = (p.LiveHazProgShift > 0.0f) ? p.LiveHazProgShift : 9.4f;
                meldProgWeight = 2.90f;
                progTemp = 2.5f;
            } else if (p.UseEmpiricalLiveHazard) {
                progShift = (p.LiveHazProgShift > 0.0f) ? p.LiveHazProgShift : 10.6f;
                meldProgWeight = 2.75f;
                progTemp = 2.7f;
            }
            float effProg = (float)dCnt + meldProgWeight * (float)mCnt + 1.1f * perOppJokers + riverSignal;
            float pTenpai = 1.0f / (1.0f + expf(-(effProg - progShift) / progTemp));
            if (mCnt >= 4) {
                pTenpai = fmaxf(pTenpai, 0.80f);
            } else if (mCnt == 3) {
                pTenpai = fmaxf(pTenpai, fminf(0.88f, 0.40f + 0.040f * (float)dCnt));
                // The CPU caps the posterior, not just its lower bound. Keep frozen GPU controls intact.
                if (p.EnableExactCompetingRisk || p.EnableNonHomogeneousHazard) pTenpai = fminf(pTenpai, 0.88f);
            }
            float pBaotouGivenTenpai = fminf(0.32f, 0.14f * perOppJokers);
            float condWin = (1.0f - pBaotouGivenTenpai) * 0.095f + pBaotouGivenTenpai * 0.85f;
            if (p.CalibrateLive240Hazard) {
                float baseCond = (mCnt == 0) ? 0.105f : (mCnt == 1 ? 0.120f : (mCnt == 2 ? 0.145f : 0.210f));
                condWin = (1.0f - pBaotouGivenTenpai) * baseCond + pBaotouGivenTenpai * 0.85f;
            } else if (p.UseEmpiricalLiveHazard) {
                float baseCond = (mCnt == 2) ? 0.125f : (mCnt >= 3 ? 0.165f : 0.105f);
                condWin = (1.0f - pBaotouGivenTenpai) * baseCond + pBaotouGivenTenpai * 0.85f;
            }
            if (mCnt >= 4) {
                float pHoldBai = fminf(0.55f, perOppJokers * 0.30f);
                condWin = pHoldBai * 0.90f + (1.0f - pHoldBai) * 0.055f;
            }
            float hazScale = p.OppHazardScale > 0.0f ? p.OppHazardScale : 1.0f;
            futureProg = effProg;
            futureShift = progShift;
            futureTemp = progTemp;
            futureCond = condWin;
            futureScale = hazScale;
            lam = clampf(pTenpai * condWin * hazScale, 0.002f, 0.32f);

            float frozenRatio = p.FrozenHazardRatio > 0.0f ? p.FrozenHazardRatio : 0.92f;
            if (p.DynamicFrozenHazard) {
                float freezeMult = clampf(frozenRatio + (1.0f - frozenRatio) * pTenpai * 0.65f, frozenRatio, 0.94f);
                lamF = lam * freezeMult;
            } else {
                lamF = lam * frozenRatio;
            }

            float fanBase = p.OppFanBase > 0.0f ? p.OppFanBase : 1.25f;
            float fanPerJ = p.OppFanPerJoker > 0.0f ? p.OppFanPerJoker : 0.65f;
            bool ordinary = !v.CatchPlay && oppBaiDiscards[s] == 0;
            float historical = 1.0f+0.45f*gCnt, closed = .20f;
            fan = (fanBase + fanPerJ * perOppJokers) * historical;
            if (ordinary && (p.DisableHistoricalGangFanTax || (mCnt < 4 && p.CalibrateLive50Fan))) {
                float legacy = fan;
                if (p.CalibrateLive50Fan && mCnt < 4) {
                    fanBase = 1.05f; fanPerJ = .52f; closed = .12f;
                }
                if (p.DisableHistoricalGangFanTax) historical = 1.0f;
                fan = (fanBase + fanPerJ*perOppJokers)*historical;
                b.frozenFanDelta[s] = legacy-fan;
                if (mCnt == 0) b.frozenFanDelta[s] += .20f-closed;
            }
            if (mCnt == 0) {
                fan += closed;
                if (p.EnableRiverReading && !p.ZeroMeanRiver && dCnt >= 7 && lateMidCuts >= 2) fan += 0.18f;
            }
            if (oppBaiDiscards[s] > 0) {
                lam = fmaxf(lam, 0.25f);
                fan = fmaxf(fan, 2.5f);
            }
            if (ordinary && mCnt < 4 && p.CalibrateLive50Hazard) {
                live50 = true;
                futureProg = (float)dCnt + 2.20f*mCnt + 1.1f*perOppJokers + riverSignal;
                futureShift = 9.8f; futureTemp = 2.35f;
                float baseCond = (mCnt == 0) ? .108f : (mCnt == 3 ? .112f : .102f);
                futureCond = (1.0f-pBaotouGivenTenpai)*baseCond + .78f*pBaotouGivenTenpai;
                float tp = 1.0f/(1.0f+expf(-(futureProg-futureShift)/futureTemp));
                if (mCnt == 3) tp = fmaxf(tp, fminf(.88f, .45f+.035f*dCnt));
                lam = clampf(tp*futureCond*hazScale, .002f,.32f);
            }
        }

        b.OppLambda[s] = lam;
        b.OppFrozenLambda[s] = lamF;
        b.OppExpFan[s] = fan;
        float lossCost = beliefOppLossCost(b, v, p, s, fan);
        float frozenCost = lossCost + b.LossMult[s]*b.frozenFanDelta[s];
        if (exactBare) {
            opponentDrawRisk(b,(v.Seat+1)&3,s,viewLiveWall(v),false,lam,fan);
            lamF = lam;
            lossCost = beliefOppLossCost(b, v, p, s, fan);
            frozenCost = lossCost;
        }
        float slope = p.NonHomogSlope > 0.0f ? p.NonHomogSlope : 1.15f;
        bool white = oppBaiDiscards[s] > 0 || (v.CatchPlay && v.GodDiscarderSeat == s);
        auto futureSeat = [&](int k,int live,float& hazard,float& cost) {
                cost=lossCost;
                if (exactBare) {
                    float fk;
                    opponentDrawRisk(b,(v.Seat+1)&3,s,live,false,hazard,fk);
                    cost=beliefOppLossCost(b,v,p,s,fk);
                } else if (k==0) hazard=lam;
                else {
                    float advance = (float)k*slope;
                    float z = futureProg + advance;
                    float tp = 1.0f / (1.0f + expf(-(z - futureShift) / futureTemp));
                    if (mCnt >= 4) tp = fmaxf(tp, 0.80f);
                    else if (mCnt == 3) {
                        float lb = live50 ? .45f+.035f*((float)dCnt+advance) : 0.40f+0.040f*(float)(dCnt+k);
                        tp = fmaxf(tp, fminf(0.88f, lb));
                    }
                    hazard = clampf(tp * futureCond * futureScale, 0.002f, 0.32f);
                    if (white) hazard = fmaxf(hazard, 0.25f);
                }
        };
        if (p.EnableNonHomogeneousHazard) {
            for (int k = 1; k < 20; ++k) {
                float hazard,cost;
                futureSeat(k,viewLiveWall(v)-4*k,hazard,cost);
                float reach = b.SurvFuture[k];
                b.OppLossFuture[k] += (ordered ? reach * hazard : hazard) * cost;
                b.SurvFuture[k] = reach * (1.0f - hazard);
            }
        }
        if (b.bareMask) {
            for(int mode=0;mode<(p.EnableNonHomogeneousHazard?3:2);++mode) {
                for(int w=4;w<=6;++w) {
                    float l,c;
                    if(mode==1 && !exactBare) {l=lamF;c=frozenCost;}
                    else futureSeat(mode==2 ? imin(19,imax(0,(viewLiveWall(v)-w)/4)) : 0,w,l,c);
                    TurnEstimate& r=b.bareEdge[mode][w-4];
                    r.loss+=(ordered ? r.surv*l : l)*c; r.surv*=1.0f-l;
                }
            }
        }
        if (ordered) {
            b.OppLossTurn += b.SurvTurn * lam * lossCost;
            b.OppLossFrozen += b.SurvFrozen * lamF * frozenCost;
        } else {
            b.OppLossTurn += lam * lossCost;
            b.OppLossFrozen += lamF * frozenCost;
        }
        b.SurvTurn *= (1.0f - lam);
        b.SurvFrozen *= (1.0f - lamF);
    }
    if (p.EnableNonHomogeneousHazard) {
        b.SurvFuture[0] = b.SurvTurn;
        b.OppLossFuture[0] = b.OppLossTurn;
    }
}

extern "C" __global__ void v8_belief_probe_kernel(GpuView v, GpuSolverParams p, float* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    __shared__ TableBelief b;
    buildBelief(v,p,b);
    for (int i=0; i<4; ++i) *out++ = b.OppLambda[i];
    for (int i=0; i<4; ++i) *out++ = b.OppFrozenLambda[i];
    for (int i=0; i<4; ++i) *out++ = b.OppExpFan[i];
    for (int t=0; t<NUM_TILES; ++t) *out++ = b.WallProb[t];
    *out++ = b.ExpOppJokers;
    *out++ = b.SurvTurn; *out++ = b.OppLossTurn;
    *out++ = b.SurvFrozen; *out++ = b.OppLossFrozen;
    for (int k=0; k<20; ++k) *out++ = p.EnableNonHomogeneousHazard ? b.SurvFuture[k] : 0.0f;
    for (int k=0; k<20; ++k) *out++ = p.EnableNonHomogeneousHazard ? b.OppLossFuture[k] : 0.0f;
    for (int r=1; r<=3; ++r) *out++ = beliefEndgameLoss(b,v,p,r,false);
    for (int r=1; r<=3; ++r) *out++ = beliefEndgameLoss(b,v,p,r,true);
    for (int frozen=0; frozen<2; ++frozen) for (int w=4; w<=7; ++w) {
        float sv,ls;
        turnRisk(b,p,hazardOffset(v,w),w,frozen!=0,sv,ls);
        *out++=sv; *out++=ls;
    }
    for (int s=0; s<4; ++s) *out++ = b.TableSuitMob[s];
    for (int s=0; s<4; ++s) *out++ = b.LeftSuitMob[s];
}

__device__ __noinline__ float feedingPenaltyDynamic(const TableBelief& b, const GpuView& v, const GpuSolverParams& p, int d, float selfDefMult) {
    if (d == TILE_BAI || d < 0 || d >= NUM_TILES || selfDefMult <= 0.0f) return 0.0f;
    float U = (float)b.TotalUnseen;
    if (U < 3.0f) return 0.0f;
    int rd = (int)b.Rem[d];
    int nextSeat = (v.Seat + 1) & 3;
    float totalPenalty = 0.0f;
    uint64_t dBit = 1ULL << d;

    for (int o = 0; o < 4; ++o) {
        if (o == v.Seat) continue;
        if (v.CatchPlay && v.GodDiscarderSeat >= 0 && v.GodDiscarderSeat != o &&
            !(p.EnableExactBreakCircleFeed && v.GodDiscarderSeat == v.Seat)) continue;
        float h = (float)b.OppHandSize[o];
        if (h < 2.0f) continue;

        float baseThreat = b.LossMult[o] * b.OppExpFan[o];
        if (v.Seat != v.Dealer && o != v.Dealer) baseThreat *= 0.85f;

        int mCnt = v.MeldCnt[o];
        float meldEagerness = 0.72f;
        if (mCnt > 0) {
            meldEagerness = 1.0f + 0.18f * (float)mCnt;
            if (p.DynamicDefenseFeed) {
                if (mCnt == 2) meldEagerness *= 1.35f;
                else if (mCnt >= 3) meldEagerness *= 1.65f;
            }
        }
        if (p.ExpandDynamicDefenseToDealer && o == v.Dealer && selfDefMult > 1.0f && (mCnt >= 2 || b.OppLateMidCuts[o] >= 2)) {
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
            float pengScale = p.FeedPengScale > 0.0f ? p.FeedPengScale : 0.014f;
            totalPenalty += pPeng * meldEagerness * b.OppSuitWeight[o][tileSuit(d)] * pengScale * baseThreat;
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
            float chiScale = p.FeedChiScale > 0.0f ? p.FeedChiScale : 0.009f;
            totalPenalty += pChi * meldEagerness * b.OppSuitWeight[o][tileSuit(d)] * chiScale * baseThreat;
        }
    }
    return totalPenalty * selfDefMult;
}

// -------------------- Pure-Math Solver (exact non-recursive port of solver.go) --------------------

__device__ __forceinline__ float piaoUpsideFactor(int j) {
    if (j >= 4) return 2.15f;
    if (j == 3) return 1.25f;
    if (j == 2) return 1.10f;
    if (j == 1) return 1.02f;
    return 1.0f;
}

__device__ float evalShapeQuality(const uint8_t* h, const TableBelief& b) {
    float score = 0.0f;
    for (int su = 0; su < 3; ++su) {
        int base = su * 9;
        for (int r = 0; r < 9; ++r) {
            int t = base + r;
            int c = (int)h[t];
            if (c == 0) continue;
            if (r >= 1 && r <= 6 && h[t + 1] > 0) {
                float liveOuts = (float)((int)b.Rem[t - 1] + (int)b.Rem[t + 2]);
                if (liveOuts >= 4.0f) score += 0.075f * (liveOuts / 8.0f);
                else if (liveOuts <= 1.0f) score -= 0.04f;
            }
            if ((r == 0 && h[t + 1] > 0 && h[t + 2] == 0) || (r == 7 && h[t + 1] > 0 && h[t - 1] == 0)) {
                int need = (r == 0) ? (t + 2) : (t - 1);
                score -= (b.Rem[need] <= 1) ? 0.06f : 0.02f;
            }
            if (r <= 6 && h[t + 1] == 0 && h[t + 2] > 0) {
                score -= (b.Rem[t + 1] <= 1) ? 0.055f : 0.015f;
            }
            if (c == 2) {
                if (b.Rem[t] >= 2) score += 0.035f;
                else if (b.Rem[t] == 0) score -= 0.03f;
            }
            if (c == 1) {
                bool hasNear = (r >= 1 && h[t - 1] > 0) || (r >= 2 && h[t - 2] > 0) ||
                               (r <= 7 && h[t + 1] > 0) || (r <= 6 && h[t + 2] > 0);
                if (!hasNear) {
                    if (r == 0 || r == 8) score -= 0.045f;
                    else if (r >= 2 && r <= 6) {
                        int nearRem = (int)b.Rem[t - 1] + (int)b.Rem[t + 1];
                        if (nearRem >= 5) score += 0.025f;
                    }
                }
            }
        }
    }
    for (int t = TILE_EAST; t < TILE_BAI; ++t) {
        if (h[t] == 1) score -= (b.Rem[t] <= 1) ? 0.065f : 0.040f;
        else if (h[t] == 2) {
            if (b.Rem[t] >= 2) score += 0.04f;
            else if (b.Rem[t] == 0) score -= 0.04f;
        }
    }
    return clampf(score, -0.35f, 0.35f);
}

template<bool future>
__device__ float solveLinearChain(int T, int s, float pFirst, float pMid, float pLast, float pTenpaiWin,
                                  const TableBelief& b, const GpuSolverParams& p, int offset, int liveWall, float winUtil, float endVal) {
    if (T <= 0) return endVal;
    float surv = b.SurvTurn, oppLoss = b.OppLossTurn;
    if (s > T) {
        if (future) {
            float reach = 1.0f, total = 0.0f;
            for (int k = 0; k < T; ++k) {
                turnRisk(b,p,offset+k,liveWall-4*k,false,surv,oppLoss);
                total-=reach*oppLoss;
                reach*=surv;
            }
            return total + reach * endVal;
        }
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
        if (alive < (future ? 1e-9f : 1e-7f)) break;
        if (future) {
            turnRisk(b,p,offset+step,liveWall-4*step,false,surv,oppLoss);
        }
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

__device__ __forceinline__ float solveLinearChainBelief(const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
        int liveWall, int T, int sh, float first, float mid, float last, float win, float utility, float endVal) {
    if (p.EnableNonHomogeneousHazard || b.bareMask)
        return solveLinearChain<true>(T, sh, first, mid, last, win, b, p, hazardOffset(v, liveWall), liveWall, utility, endVal);
    return solveLinearChain<false>(T, sh, first, mid, last, win, b, p, 0, liveWall, utility, endVal);
}

__device__ float evalBaotouFast(const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                const Hand13Eval& e, int openMelds, int liveWall) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, false);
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
    float winUtil = b.WinMult * fan * piaoBoost + (beliefWinUtility(b, v, p, 1) - b.WinMult);
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, false, surv, oppLoss);
    return surv * winUtil - oppLoss;
}

__device__ __forceinline__ float stockDrawWeight(const TableBelief& b, const GpuSolverParams& p, int t, int usedBai) {
    float pt = b.WallProb[t];
    if (t == TILE_BAI && p.EnableExactPiaoStock) {
        int rem = (int)b.Rem[t];
        if (rem <= usedBai) return 0.0f;
        if (usedBai) pt *= (float)(rem - usedBai) / (float)rem;
    }
    return pt;
}

// Non-recursive 3-tier evalBaotou13 (depth 0, 1, 2)
__device__ __noinline__ float evalBaotou13_d0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                 const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                 const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, frozen);
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, frozen, surv, oppLoss);
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, p, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, p, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, p, stdFan);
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
                                 const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                 const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, frozen);
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, frozen, surv, oppLoss);
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, p, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, p, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, p, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d0(suitTbl, honorTbl, v, b, p, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, usedBai + (t == TILE_BAI));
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
                                 const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                 const uint8_t* hand13, int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen, int usedBai = 0) {
    if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, frozen);
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, frozen, surv, oppLoss);
    int nextWall = liveWall - 4;
    float expDrawVal = 0.0f, sumP = 0.0f;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = stockDrawWeight(b, p, t, usedBai);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, p, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, p, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, p, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, usedBai + (t == TILE_BAI));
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
                                        const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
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
            float val = evalBaotouFast(v, b, p, ev, openMelds, remWall);
            if (val > best) { best = val; found = true; }
        }
    }
    outBest = best;
    return found;
}

__device__ __noinline__ bool bestBaotouUpgrade(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                  const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                  const uint8_t* hand13, int draw, int openMelds, int remWall, float& outBest) {
    uint8_t h14[34];
    for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
    h14[draw]++;
    return bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, p, h14, openMelds, remWall, outBest);
}

__device__ __noinline__ bool bestChiBaotouUpgrade(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                     const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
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
        if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, p, hChi, openMelds + 1, remWall, val) && val > best) {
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
                                        const TableBelief& b, const GpuSolverParams& p,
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
    if (p.SmartMeldBonusQidui && applyQiduiMeldDamp) {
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
            if (hand13[t] >= 2) meldBonus += 1.25f * pt * mob * b.TableSuitMob[tileSuit(t)];
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) meldBonus += 0.45f * pt * mob * b.LeftSuitMob[tileSuit(t)];
            if (applyQiduiMeldDamp) meldBonus *= 0.45f;
            if (stdImp) pStd += meldBonus;
            if (btImp && j >= 1) pBT += meldBonus * 0.85f;
        }
    }
}

__device__ __noinline__ float evalTenpai13_static(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                     const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                     const uint8_t* hand13, int openMelds, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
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
            sumWinVal += pt * beliefWinUtility(b, v, p, hr.Fan);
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
    int stepOff = p.EnableNonHomogeneousHazard ? hazardOffset(v, liveWall) : 0;
    for (int k = 1; k <= T; ++k) {
        float surv, oppLoss;
        turnRisk(b, p, stepOff + k - 1, liveWall-4*(k-1), false, surv, oppLoss);
        const bool last = p.EnableExactFiniteWall && k == T;
        val += reach * (surv * (last ? sumTake : sumWinVal) - oppLoss);
        reach *= surv * (1.0f - (last ? pWin : pExit));
    }
    return val + reach * beliefEndgameLoss(b, v, p, liveWall - 4 * T, false);
}

__device__ __noinline__ float bestStaticWaitSwitch(const uint64_t* suitTbl, const uint64_t* honorTbl,
        const GpuView& v, const TableBelief& b, const GpuSolverParams& p, const HandSuitCtx& ctx13,
        const uint8_t* hand13, int t, int openMelds, int wall, float best) {
    uint8_t h14[34];
    for (int i=0; i<34; ++i) h14[i] = hand13[i];
    h14[t]++;
    HandSuitCtx ctx14;
    ctxWithTileAdded(suitTbl, honorTbl, ctx13, hand13, t, ctx14);
    #pragma unroll 1
    for (int d=0; d<TILE_BAI; ++d) {
        if (!h14[d] || d == t) continue;
        Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        if (en.MinShanten != 0) continue;
        h14[d]--;
        float val = evalTenpai13_static(suitTbl,honorTbl,v,b,p,h14,openMelds,wall);
        h14[d]++;
        if (val > best) best = val;
    }
    return best;
}

__device__ __noinline__ bool narrowWinMass(const uint64_t* suitTbl, const uint64_t* honorTbl, const GpuView& v,
        const TableBelief& b, const HandSuitCtx& ctx13, const uint8_t* h, int open, int chain, int piao) {
    float mass=0.0f, win=0.0f;
    #pragma unroll 1
    for (int t=0; t<NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || h[t]>=4) continue;
        mass += pt;
        if (ctxEvalHuAfterDraw(suitTbl,honorTbl,ctx13,h,t,open,chain,piao,v.Config.YouCaiBiKao).CanHu) win += pt;
    }
    if (mass>0.0f && mass<0.999f) win /= mass;
    return win < 0.095f;
}

__device__ __noinline__ float evalTenpai13_full(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                   const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                   const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);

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
            float wVal = beliefWinUtility(b, v, p, hr.Fan);
            if (p.EnableExactFiniteWall) sumTake += pt * wVal;
            if (liveWall >= 8 && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal) && btVal > wVal) {
                    wVal = btVal;
                }
            }
            pWin += pt;
            sumWinVal += pt * wVal;
        } else if (canUpgradeBT && (t == TILE_BAI || isTileRelevant(hand13, t))) {
            float btVal;
            if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal)) {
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
    // S2 / V6-A: Opponent discard peng/chi directly into Baotou from 0-shanten!
    if (canUpgradeBT && p.EnableTenpaiMeldBT && hand13[TILE_BAI] > 0) {
        float mScale = (p.TenpaiMeldBTScale > 0.0f) ? p.TenpaiMeldBTScale : (p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f);
        for (int t = 0; t < TILE_BAI; ++t) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            float leftPeng=0.0f, pengValue=0.0f;
            if (hand13[t] >= 2) {
                uint8_t hPeng[34];
                for (int i = 0; i < 34; ++i) hPeng[i] = hand13[i];
                hPeng[t] -= 2;
                float btVal;
                if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, p, hPeng, openMelds + 1, midWall, btVal)) {
                    float pM = fminf(0.24f, 3.0f * pt * mob * mScale);
                    leftPeng = pM / 3.0f; pengValue=btVal;
                    pUp += pM;
                    sumUpVal += pM * btVal;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) {
                float btVal;
                if (bestChiBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal)) {
                    float pM = fminf(0.12f, pt * mob * mScale);
                    if (p.EnableTenpaiMeldExactUnion && leftPeng > 0.0f) {
                        float prob = fmaxf(leftPeng, pM);
                        pUp += prob - leftPeng;
                        sumUpVal += prob*fmaxf(pengValue,btVal) - leftPeng*pengValue;
                    } else {
                        pUp += pM;
                        sumUpVal += pM * btVal;
                    }
                }
            }
        }
    }

    // S4 heuristic narrow-wait boost
    if (p.EnableTenpaiUpgrade && pWin < 0.085f && T >= 3) {
        float impProb = 0.0f;
        for (int t = 0; t < TILE_BAI; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4 || !isTileRelevant(hand13, t)) continue;
            if (ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao).CanHu) continue;
            if (tileIsSuited(t)) {
                int rk = t % 9;
                if ((rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && (int)b.Rem[t - 1] + (int)b.Rem[t + 1] >= 4) ||
                    (rk >= 1 && rk <= 7 && hand13[t + 1] > 0 && (int)b.Rem[t - 1] + (int)b.Rem[t + 1] >= 4)) {
                    impProb += pt;
                }
            }
        }
        if (impProb > 0.01f) {
            float boost = fminf(0.035f, impProb * 0.28f);
            float avgWinU = (pWin > 1e-6f) ? (sumWinVal / pWin) : beliefWinUtility(b, v, p, 1);
            pWin += boost;
            sumWinVal += boost * avgWinU;
        }
    }

    // S6 exact 1-step narrow-wait expansion
    if (p.EnableExactTenpaiUp && pWin < 0.095f && T >= 3) {
        float curStatic = evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, midWall);
        for (int t = 0; t < TILE_BAI; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4 || !isTileRelevant(hand13, t)) continue;
            if (ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao).CanHu) continue;
            if (canUpgradeBT) {
                float dummy;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, dummy)) continue;
            }
            float bestSwitch = bestStaticWaitSwitch(suitTbl, honorTbl, v, b, p, ctx13, hand13, t, openMelds, midWall, curStatic);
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
    int stepOff = p.EnableNonHomogeneousHazard ? hazardOffset(v, liveWall) : 0;
    for (int k = 1; k <= T; ++k) {
        float surv, oppLoss;
        turnRisk(b, p, stepOff + k - 1, liveWall-4*(k-1), false, surv, oppLoss);
        if (k < T) {
            val += reach * (surv * (sumWinVal + sumUpVal) - oppLoss);
            reach *= surv * (1.0f - pExit);
        } else if (p.EnableExactFiniteWall) {
            val += reach * (surv * sumTake - oppLoss);
            reach *= surv * (1.0f - pTake);
        } else {
            val += reach * (surv * sumWinVal - oppLoss);
            reach *= surv * (1.0f - fminf(0.98f, pWin));
        }
    }
    return val + reach * beliefEndgameLoss(b, v, p, liveWall - 4 * T, false);
}

__device__ __noinline__ float evalBaotouBranchOnly(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                      const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                      const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    float pStd, pBT, pQ, pQBT;
    measureBranchAcceptance(suitTbl, honorTbl, b, p, hand13, e, openMelds, chiUsed, pStd, pBT, pQ, pQBT);
    float endVal = beliefEndgameLoss(b, v, p, liveWall - 4 * T, false);
    int j = e.Jokers;
    float piaoFactor = piaoUpsideFactor(j);
    float best = NEG_INF;

    if (e.StdBTShanten <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        float btFan = 2.0f * piaoFactor;
        float btWinUtil = b.WinMult * btFan + (beliefWinUtility(b, v, p, 1) - b.WinMult);
        float pMidBT = 0.115f, pLastBT = 0.095f;
        if (p.OpenBTLastRateBoost > 0.0f && openMelds >= 1 && j >= 1) {
            float boost = p.OpenBTLastRateBoost * (float)imin(openMelds, 2);
            pMidBT = clampf(pMidBT + boost * 0.7f, 0.115f, 0.28f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.30f);
        } else if (p.OpenBaotouBoost > 0.0f && openMelds >= 1 && j >= 1) {
            float boost = p.OpenBaotouBoost * (float)openMelds;
            pMidBT = clampf(pMidBT + boost, 0.115f, 0.24f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.22f);
        } else if (p.J1OpenBaotouBoost > 0.0f && openMelds >= 1 && j == 1) {
            float boost = p.J1OpenBaotouBoost * (float)imin(openMelds, 2);
            pMidBT = clampf(pMidBT + boost, 0.115f, 0.20f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.18f);
        }
        float pFirstBT = pBT;
        if (j == 0) {
            pLastBT = b.WallProb[TILE_BAI];
            if (e.StdBTShanten == 1) pFirstBT = b.WallProb[TILE_BAI];
        }
        float vBT = solveLinearChainBelief(v, b, p, liveWall, T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90f, btWinUtil, endVal);
        if (vBT > best) best = vBT;
    }

    if (openMelds == 0 && e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        if (!(p.QiduiDisableAtJ1M0 && j >= 1 && e.QiduiShanten >= 2)) {
            float quadMult = (float)(1 << imin((int)e.Quads, 3));
            float qbtFan = 4.0f * quadMult * piaoFactor;
            float qbtWinUtil = b.WinMult * qbtFan + (beliefWinUtility(b, v, p, 1) - b.WinMult);
            float qScale = (p.QiduiRateScale > 0.0f && (!p.QiduiScaleJ1Only || j >= 1)) ? p.QiduiRateScale : 1.0f;
            if (j >= 2 && p.QiduiRateScaleJ2 > 0.0f) qScale = p.QiduiRateScaleJ2;
            float pMidQBT = 0.085f * qScale;
            float pLastQ = 0.065f * qScale;
            float pFirstQBT = pQBT;
            if (j >= 1 && p.QiduiFirstStepScale > 0.0f) pFirstQBT *= p.QiduiFirstStepScale;
            if (j == 0) {
                pLastQ = b.WallProb[TILE_BAI];
                if (e.QiduiBTShan == 1) pFirstQBT = b.WallProb[TILE_BAI];
            }
            float vQBT = solveLinearChainBelief(v, b, p, liveWall, T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQ, 0.90f, qbtWinUtil, endVal);
            if (vQBT > best) best = vQBT;
        }
    }
    return best;
}

__device__ __noinline__ float evalAnalyticalV0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                  const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                  const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    if (e.Baotou) return evalBaotou13_d1(suitTbl, honorTbl, v, b, p, hand13, openMelds, 0, 0, liveWall, false);
    if (e.MinShanten == 0) return evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, liveWall);

    float pStd, pBT, pQ, pQBT;
    measureBranchAcceptance(suitTbl, honorTbl, b, p, hand13, e, openMelds, chiUsed, pStd, pBT, pQ, pQBT);
    float endVal = beliefEndgameLoss(b, v, p, liveWall - 4 * T, false);
    int j = e.Jokers;
    float piaoFactor = piaoUpsideFactor(j);

    float pMidStd = 0.22f, pLastStd = 0.16f, pWinStd = 0.105f;
    if (p.CalibrateV0StdSpeed) {
        // V6-B: Empirical 240-table Joker- & open-hand-calibrated Std advancement rates!
        if (j == 0) {
            pMidStd = 0.22f; pLastStd = 0.16f; pWinStd = 0.095f;
        } else if (j == 1) {
            pMidStd = 0.31f; pLastStd = 0.23f; pWinStd = 0.145f;
        } else {
            pMidStd = 0.38f; pLastStd = 0.29f; pWinStd = 0.205f;
        }
    }
    float shapeQ = 0.0f;
    if (p.EnableShapeQuality && p.ShapeWeight > 0.0f) {
        shapeQ = evalShapeQuality(hand13, b);
        float w = p.ShapeWeight;
        pMidStd = clampf(pMidStd * (1.0f + w * 0.50f * shapeQ), 0.12f, 0.45f);
        pLastStd = clampf(pLastStd * (1.0f + w * 0.85f * shapeQ), 0.08f, 0.36f);
        pWinStd = clampf(pWinStd * (1.0f + w * 1.15f * shapeQ), 0.04f, 0.28f);
    }

    float vStd = NEG_INF;
    if (!(v.Config.YouCaiBiKao && j > 0)) {
        int stdFan = (j >= 4) ? 2 : 1;
        float stdWinUtil = beliefWinUtility(b, v, p, stdFan);
        vStd = solveLinearChainBelief(v, b, p, liveWall, T, e.StdShanten, pStd, pMidStd, pLastStd, pWinStd, stdWinUtil, endVal);
    }

    float vBT = NEG_INF;
    if (e.StdBTShanten <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
        float btFan = 2.0f * piaoFactor;
        float btWinUtil = b.WinMult * btFan + (beliefWinUtility(b, v, p, 1) - b.WinMult);
        if (j == 0 && p.ZeroJokerSpeedBoost && e.StdBTShanten >= 2 && p.ZeroJokerBTDamp > 0.0f && p.ZeroJokerBTDamp < 1.0f) {
            btWinUtil *= p.ZeroJokerBTDamp;
        }
        float pMidBT = 0.115f, pLastBT = 0.095f;
        if (p.OpenBTLastRateBoost > 0.0f && openMelds >= 1 && j >= 1) {
            float boost = p.OpenBTLastRateBoost * (float)imin(openMelds, 2);
            pMidBT = clampf(pMidBT + boost * 0.7f, 0.115f, 0.28f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.30f);
        } else if (p.OpenBaotouBoost > 0.0f && openMelds >= 1 && j >= 1) {
            float boost = p.OpenBaotouBoost * (float)openMelds;
            pMidBT = clampf(pMidBT + boost, 0.115f, 0.24f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.22f);
        } else if (p.J1OpenBaotouBoost > 0.0f && openMelds >= 1 && j == 1) {
            float boost = p.J1OpenBaotouBoost * (float)imin(openMelds, 2);
            pMidBT = clampf(pMidBT + boost, 0.115f, 0.20f);
            pLastBT = clampf(pLastBT + boost, 0.095f, 0.18f);
        }
        if (p.ShapeOnBaotou && p.EnableShapeQuality && p.ShapeWeight > 0.0f) {
            float w = p.ShapeWeight;
            pMidBT = clampf(pMidBT * (1.0f + w * 0.55f * shapeQ), 0.07f, 0.26f);
            pLastBT = clampf(pLastBT * (1.0f + w * 0.80f * shapeQ), 0.05f, 0.26f);
        }
        float pFirstBT = pBT;
        if (j == 0) {
            pLastBT = b.WallProb[TILE_BAI];
            if (e.StdBTShanten == 1) pFirstBT = b.WallProb[TILE_BAI];
        }
        vBT = solveLinearChainBelief(v, b, p, liveWall, T, e.StdBTShanten, pFirstBT, pMidBT, pLastBT, 0.90f, btWinUtil, endVal);
    }

    float vQ = NEG_INF, vQBT = NEG_INF;
    if (openMelds == 0 && e.QiduiShanten <= 4 && !(p.QiduiDisableAtJ1M0 && j >= 1 && e.QiduiShanten >= 2)) {
        float quadMult = (float)(1 << imin((int)e.Quads, 3));
        float qFan = 2.0f * quadMult * (j == 4 ? 2.0f : 1.0f);
        float qWinUtil = b.WinMult * qFan + (beliefWinUtility(b, v, p, 1) - b.WinMult);
        float qScale = (p.QiduiRateScale > 0.0f && (!p.QiduiScaleJ1Only || j >= 1)) ? p.QiduiRateScale : 1.0f;
        if (j >= 2 && p.QiduiRateScaleJ2 > 0.0f) qScale = p.QiduiRateScaleJ2;
        float pMidQ = 0.13f * qScale, pLastQ = 0.09f * qScale, pWinQ = 0.055f * qScale;
        if (p.QiduiDeadPenalty) {
            int liveSingles = 0, deadSingles = 0, oddTotal = 0;
            for (int t = 0; t < TILE_BAI; ++t) {
                if ((hand13[t] & 1) == 1) {
                    oddTotal++;
                    if (b.Rem[t] == 0) deadSingles++;
                    else if (b.Rem[t] >= 2) liveSingles++;
                }
            }
            if (oddTotal > 0) {
                float qQual = clampf((float)(liveSingles - 2 * deadSingles) / (float)oddTotal, -0.55f, 0.35f);
                pMidQ = clampf(pMidQ * (1.0f + 0.35f * qQual), 0.04f, 0.18f);
                pLastQ = clampf(pLastQ * (1.0f + 0.50f * qQual), 0.025f, 0.14f);
                pWinQ = clampf(pWinQ * (1.0f + 0.60f * qQual), 0.015f, 0.09f);
            }
        }
        if (j >= 1 && p.QiduiFirstStepScale > 0.0f) pQ *= p.QiduiFirstStepScale;
        vQ = solveLinearChainBelief(v, b, p, liveWall, T, e.QiduiShanten, pQ, pMidQ, pLastQ, pWinQ, qWinUtil, endVal);

        if (e.QiduiBTShan <= 4 && (j > 0 || b.Rem[TILE_BAI] > 0)) {
            float qbtFan = 4.0f * quadMult * piaoFactor;
            float qbtWinUtil = b.WinMult * qbtFan + (beliefWinUtility(b, v, p, 1) - b.WinMult);
            float pMidQBT = 0.085f * qScale;
            float pLastQBT = 0.065f * qScale;
            float pFirstQBT = pQBT;
            if (j >= 1 && p.QiduiFirstStepScale > 0.0f) pFirstQBT *= p.QiduiFirstStepScale;
            if (j == 0) {
                pLastQBT = b.WallProb[TILE_BAI];
                if (e.QiduiBTShan == 1) pFirstQBT = b.WallProb[TILE_BAI];
            }
            vQBT = solveLinearChainBelief(v, b, p, liveWall, T, e.QiduiBTShan, pFirstQBT, pMidQBT, pLastQBT, 0.90f, qbtWinUtil, endVal);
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
                                const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    if (e.Baotou) return evalBaotouFast(v, b, p, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        bool checkUp = p.EnableFullTenpaiInV0 && e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0);
        float vTenpai = checkUp ? evalTenpai13_full(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall)
                                : evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    return evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
}

__device__ __noinline__ float evalV1(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                        const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                        const uint8_t* hand13, int openMelds, int chiUsed, int liveWall) {
    Hand13Eval e = evalHand13(suitTbl, honorTbl, hand13, openMelds);
    if (e.Baotou) return evalBaotou13_d2(suitTbl, honorTbl, v, b, p, hand13, openMelds, 0, 0, liveWall, false);
    if (e.MinShanten == 0) {
        float vTenpai = evalTenpai13_full(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    if (T == 1) return homogeneousBackup(b,p,liveWall,beliefEndgameLoss(b,v,p,liveWall-4,false));

    int maxV1Sh = p.EnableV1Shanten3 ? 3 : 2;
    if (e.MinShanten > maxV1Sh) {
        return evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
    }

    int nextWall = liveWall - 4;
    float baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, nextWall);
    bool checkQidui = (openMelds == 0);
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    uint8_t workH[34];
    #pragma unroll 1
    for (int i = 0; i < 34; ++i) workH[i] = hand13[i];
    HandSuitCtx workCtx;
    bool qiduiNear = checkQidui && e.QiduiShanten <= 2;
    bool allowSame = p.SameShantenV1MaxSh > 0 && e.MinShanten <= p.SameShantenV1MaxSh && !qiduiNear;
    bool allowQQuad = p.SameShantenV1MaxSh > 0 && checkQidui;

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
                bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                           (en.MinShanten < e.MinShanten) ||
                           (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                           (checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)));
                bool sameImp = allowSame && en.MinShanten == e.MinShanten;
                if (!imp && !sameImp) continue;
                workH[d]--;
                float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, nextWall);
                workH[d]++;
                if (vn > valT) valT = vn;
            }
            workH[t]--;
        }
        expDraw += pt * valT;
    }
    if (sumP > 0.0f) expDraw /= sumP;

    float expNext = expDraw;
    bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                          (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
    if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
    bool sh3Calls = p.EnableS1AtSh3 && e.MinShanten == 3;
    if (p.EnableV1MeldBackup && (e.MinShanten <= 2 || sh3Calls) && !qiduiProtected) {
        float mScale = p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f;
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
                    if (((p.EnableBranchWiseS1Imp || sh3Calls) && branchGain(e, en, false)) ||
                        en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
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
                        if (((p.EnableBranchWiseS1Imp || sh3Calls) && branchGain(e, en, false)) ||
                            en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    return homogeneousBackup(b,p,liveWall,expNext);
}

__device__ __noinline__ float evalV1Core(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                            const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                            const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall, float passScale = -1.0f) {
    if (e.Baotou) return evalBaotouFast(v, b, p, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        bool checkUp = (e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) ||
                       (p.EnableImmDrawTenpaiSwitch && p.EnableExactTenpaiUp);
        float vTenpai = checkUp ? evalTenpai13_full(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall)
                                : evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            float vBT = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
            if (vBT > vTenpai) return vBT;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    if (T == 1) return homogeneousBackup(b,p,liveWall,beliefEndgameLoss(b,v,p,liveWall-4,false));
    if (e.MinShanten > 1) return evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);

    int nextWall = liveWall - 4;
    float baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, nextWall);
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
                bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                           (en.MinShanten == 0) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                           (checkQidui && en.QiduiShanten < e.QiduiShanten);
                if (!imp && !(p.SameShantenV1Core && !(checkQidui && e.QiduiShanten <= 2) && en.MinShanten == 1)) continue;
                workH[d]--;
                float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, nextWall);
                workH[d]++;
                if (vn > valT) valT = vn;
            }
            workH[t]--;
        }
        expDraw += pt * valT;
    }
    if (sumP > 0.0f) expDraw /= sumP;

    float expNext = expDraw;
    bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                          (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
    if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
    if (passScale != 0.0f && p.EnableMeldEvalConsistency && p.EnableV1MeldBackup && !qiduiProtected) {
        float mScale = passScale >= 0.0f ? passScale : (p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f);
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
                    if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                        en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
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
                        if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                            en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, false, surv, oppLoss);
    return surv * expNext - oppLoss;
}

// Match Go's relative eight-FP32-epsilon band only for V0 surrogate selection.
__device__ __forceinline__ bool betterV0Child(const GpuSolverParams& p, float challenger, float incumbent) {
    return challenger > incumbent && (!(p.EnableExactFiniteWall || p.V2ChildTopK > 1) ||
        challenger - incumbent > 0x1p-20f * fmaxf(1.0f, fabsf(challenger)));
}

// Widen only wall-draw children. Ascending tile order breaks equal V0 scores.
__device__ __noinline__ float v2DrawChild(const uint64_t* suitTbl, const uint64_t* honorTbl,
        const GpuView& v, const TableBelief& b, const GpuSolverParams& p, const Hand13Eval& e,
        const HandSuitCtx& ctx14, uint8_t* h14, int t, int openMelds, int chiUsed,
        int nextWall, int targetSh, bool checkQidui, float stay) {
    int picks[3], n = 0, k = imin(3, imax(1, p.V2ChildTopK));
    float values[3];
    #pragma unroll 1
    for (int d = 0; d < TILE_BAI; ++d) {
        if (!h14[d] || d == t) continue;
        Hand13Eval en = ctxEvalAfterDiscard(suitTbl,honorTbl,ctx14,h14,d,openMelds);
        if (!((p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
             en.MinShanten < targetSh || en.Baotou || en.MinBTShanten < e.MinBTShanten ||
             (checkQidui && en.QiduiShanten < e.QiduiShanten))) continue;
        h14[d]--;
        float score = evalV0WithEval(suitTbl,honorTbl,v,b,p,h14,en,openMelds,chiUsed,nextWall);
        h14[d]++;
        int j = n;
        while (j > 0 && betterV0Child(p, score, values[j-1])) --j;
        if (j >= k) continue;
        n = imin(k,n+1);
        for (int i=n-1; i>j; --i) {picks[i]=picks[i-1]; values[i]=values[i-1];}
        picks[j]=d; values[j]=score;
    }
    #pragma unroll 1
    for (int j=0; j<n; ++j) {
        int d=picks[j];
        h14[d]--;
        float value=evalV1(suitTbl,honorTbl,v,b,p,h14,openMelds,chiUsed,nextWall);
        h14[d]++;
        if (value > stay) stay=value;
    }
    return stay;
}

__device__ __noinline__ float evalExactV2AtSh(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                const uint8_t* hand13, const Hand13Eval& e, int openMelds, int chiUsed, int liveWall, int targetSh) {
    int T = liveWall / 4;
    if (T <= 1 || e.MinShanten != targetSh) return evalV1(suitTbl, honorTbl, v, b, p, hand13, openMelds, chiUsed, liveWall);
    int nextWall = liveWall - 4;
    bool checkQidui = (openMelds == 0);
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);
    float baseStay = evalV1(suitTbl, honorTbl, v, b, p, hand13, openMelds, chiUsed, nextWall);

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
            valT = v2DrawChild(suitTbl,honorTbl,v,b,p,e,workCtx,workH,t,openMelds,chiUsed,nextWall,targetSh,checkQidui,valT);
            workH[t]--;
        }
        expDraw += pt * valT;
    }
    if (sumP > 0.0f) expDraw /= sumP;

    float expNext = expDraw;
    bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                          (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
    if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
    if (p.EnableV1MeldBackup && !qiduiProtected) {
        float mScale = p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f;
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
                int bestMD = -1;
                float bestMV0 = NEG_INF;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds + 1);
                    if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                        en.MinShanten < targetSh || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (betterV0Child(p, v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                    }
                }
                if (bestMD >= 0) {
                    workH[bestMD]--;
                    float v1 = evalV1(suitTbl, honorTbl, v, b, p, workH, openMelds + 1, chiUsed, nextWall);
                    workH[bestMD]++;
                    if (v1 > expDraw) {
                        float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
                        pClaim += pm;
                        claimVal += pm * v1;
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
                        if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                            en.MinShanten < targetSh || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (betterV0Child(p, v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                        }
                    }
                    if (bestMD >= 0) {
                        workH[bestMD]--;
                        float v1 = evalV1(suitTbl, honorTbl, v, b, p, workH, openMelds + 1, chiUsed + 1, nextWall);
                        workH[bestMD]++;
                        if (v1 > bestM) bestM = v1;
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    return homogeneousBackup(b,p,liveWall,expNext);
}

__device__ __noinline__ float bestDiscardV0(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                               const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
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
        float val = evalV0WithEval(suitTbl, honorTbl, v, b, p, h13, ev, openMelds, chiUsed, liveWall);
        h13[d]++;
        if (val > best) best = val;
    }
    if (best <= -1e20f && h14[TILE_BAI] > 0) {
        h13[TILE_BAI]--;
        Hand13Eval ev = evalHand13(suitTbl, honorTbl, h13, openMelds);
        return evalV0WithEval(suitTbl, honorTbl, v, b, p, h13, ev, openMelds, chiUsed, liveWall);
    }
    return best;
}

__device__ __noinline__ float bestDiscardV1Core(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                   const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                   const uint8_t* h14, int openMelds, int chiUsed, int liveWall) {
    HandSuitCtx ctx14;
    buildHandSuitCtx(suitTbl, honorTbl, h14, ctx14);
    float best = NEG_INF;
    uint8_t h13[34];
    #pragma unroll 1
    for (int i = 0; i < 34; ++i) h13[i] = h14[i];
    #pragma unroll 1
    for (int d = 0; d < TILE_BAI; ++d) {
        if (h14[d] == 0) continue;
        h13[d]--;
        Hand13Eval ev = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
        float val = evalV1Core(suitTbl, honorTbl, v, b, p, h13, ev, openMelds, chiUsed, liveWall);
        h13[d]++;
        if (val > best) best = val;
    }
    if (best <= -1e20f && h14[TILE_BAI] > 0) {
        h13[TILE_BAI]--;
        Hand13Eval ev = evalHand13(suitTbl, honorTbl, h13, openMelds);
        return evalV1Core(suitTbl, honorTbl, v, b, p, h13, ev, openMelds, chiUsed, liveWall);
    }
    return best;
}

// One immediate replacement draw: no opponent turn and no standalone gang
// payment. The outer response call margin is not a replacement-draw cost.
__device__ __forceinline__ float gangDrawValue(const uint64_t* suitTbl, const uint64_t* honorTbl,
        const GpuView& v, const TableBelief& b, const GpuSolverParams& p, const uint8_t* h,
        const HandSuitCtx& ctx, const Hand13Eval& e, int open, int chi, int chain, int piao,
        int remWall, int t, bool allowPiao) {
    HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx, h, t, open, chain, piao, v.Config.YouCaiBiKao);
    if (e.Baotou) {
        float val = beliefWinUtility(b, v, p, hr.Fan);
        if (allowPiao && remWall >= 4 && (t == TILE_BAI || h[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = h[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, open)) {
                h14[TILE_BAI]--;
                float pv = evalBaotou13_d1(suitTbl, honorTbl, v, b, p, h14, open, chain + 1, piao + 1, remWall, true, t == TILE_BAI);
                if (pv > val) val = pv;
            }
        }
        return val;
    }
    float best = hr.CanHu ? beliefWinUtility(b, v, p, hr.Fan) : NEG_INF;
    if (!hr.CanHu || hr.Fan <= 2) {
        uint8_t h14[34];
        for (int i = 0; i < 34; ++i) h14[i] = h[i];
        h14[t]++;
        float dv = p.EnableExactGangEval && e.MinShanten <= 1
            ? bestDiscardV1Core(suitTbl, honorTbl, v, b, p, h14, open, chi, remWall)
            : bestDiscardV0(suitTbl, honorTbl, v, b, p, h14, open, chi, remWall);
        if (dv > best) best = dv;
    }
    return best;
}

__device__ __forceinline__ bool allowMingGang(const Hand13Eval& e, const Hand13Eval& cur, int open, const GpuView& v, const GpuSolverParams& p) {
    if (e.Baotou) return true;
    if (e.MinShanten > 0 && (!p.EnableFreeMingGang || (v.CatchPlay && v.GodDiscarderSeat != v.Seat))) return false;
    return open != 0 || cur.QiduiShanten > (e.MinShanten > 0 ? 2 : 1);
}

__device__ __noinline__ float evalGangEV(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                            const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                            int gTile, bool isAnGang, float chiQuotaPenalty = 0.0f, bool readyOnly = false) {
    int liveWall = viewLiveWall(v);
    if (liveWall <= 0) return NEG_INF;
    uint8_t hAfter[34];
    for (int i = 0; i < 34; ++i) hAfter[i] = v.Hand[i];
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    int newOpenMelds = openMelds;
    if (isAnGang) {
        hAfter[gTile] -= 4;
        newOpenMelds++;
    } else {
        hAfter[gTile]--;
    }

    Hand13Eval eAfter = evalHand13(suitTbl, honorTbl, hAfter, newOpenMelds);
    if (!eAfter.Baotou) {
        if ((readyOnly || !p.AllowFreeGang) && eAfter.MinShanten > 0) return NEG_INF;
        if (isAnGang && openMelds == 0) {
            int minQSh = 99;
            HandSuitCtx ctxCur;
            buildHandSuitCtx(suitTbl, honorTbl, v.Hand, ctxCur);
            #pragma unroll 1
            for (int d = 0; d < TILE_BAI; ++d) {
                if (v.Hand[d] == 0) continue;
                int qs = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxCur, v.Hand, d, 0).QiduiShanten;
                if (qs < minQSh) minQSh = qs;
            }
            int qGuard = (eAfter.MinShanten > 0) ? 2 : 1;
            if (minQSh <= qGuard) return NEG_INF;
        }
    }

    int newChain = v.ChainCount + 1;
    int newPiao = v.ChainPiao;
    int remWall = liveWall - 1;
    HandSuitCtx ctxAfter;
    buildHandSuitCtx(suitTbl, honorTbl, hAfter, ctxAfter);

    float expVal = 0.0f, sumP = 0.0f;
    #pragma unroll 1
    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hAfter[t] >= 4) continue;
        expVal += pt * gangDrawValue(suitTbl, honorTbl, v, b, p, hAfter, ctxAfter, eAfter,
                                    newOpenMelds, chiUsed, newChain, newPiao, remWall, t, true);
        sumP += pt;
    }
    if (sumP > 0.0f) expVal /= sumP;
    if (p.AllowFreeGang && !eAfter.Baotou && eAfter.MinShanten > 0) {
        if (!p.EnableExactGangEval || isAnGang) expVal -= 0.15f * (float)imax(v.Config.BaseScore, 1);
    }
    if (!eAfter.Baotou && eAfter.MinShanten >= 2) expVal -= chiQuotaPenalty;
    return expVal;
}

__device__ __noinline__ float evalDiscardEVDetailed(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                       const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                       int d, int openMelds, int chiUsed, int liveWall,
                                       bool canHu, const HuResult& huRes, bool skipV1, float selfDefMult, float& outFeed) {
    uint8_t h13[34];
    for (int i = 0; i < 34; ++i) h13[i] = v.Hand[i];
    h13[d]--;
    outFeed = 0.0f;

    if (d == TILE_BAI) {
        bool preBT = (v.PreDrawBaotou != 0) || (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
        bool isPiao = isPiaoDiscard(suitTbl, honorTbl, v.Hand, preBT, openMelds);
        if (isPiao) {
            if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, true);
            float piaoEV = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, h13, openMelds, v.ChainCount + 1, v.ChainPiao + 1, liveWall, true);
            if (canHu) {
                float huVal = beliefWinUtility(b, v, p, huRes.Fan);
                float minMargin = p.PiaoBaseMargin;
                if (p.UseSmoothPiaoMargin) {
                    if (liveWall < 28) {
                        float tLate = (float)(28 - liveWall) / 24.0f;
                        minMargin += tLate * (p.PiaoLateMargin - p.PiaoBaseMargin);
                    }
                    if (huRes.Fan >= 8 && !p.DisablePiaoFan8Tax) minMargin += 0.14f;
                    if (b.RiskScale < 0.9f) minMargin = fmaxf(minMargin, p.PiaoLeadMargin);
                    else if (b.RiskScale > 1.1f) minMargin = fminf(minMargin, p.PiaoTrailMargin);
                } else {
                    if (liveWall < 28) minMargin = p.PiaoLateMargin;
                    if (b.RiskScale < 0.9f) minMargin = p.PiaoLeadMargin;
                    else if (b.RiskScale > 1.1f) minMargin = p.PiaoTrailMargin;
                }
                if (piaoEV < huVal * minMargin) return huVal - 1.0f;
            }
            return piaoEV;
        }
        Hand13Eval e13 = evalHand13(suitTbl, honorTbl, h13, openMelds);
        return evalV0WithEval(suitTbl, honorTbl, v, b, p, h13, e13, openMelds, chiUsed, liveWall) - 25.0f;
    }

    if (canHu) {
        Hand13Eval e13 = evalHand13(suitTbl, honorTbl, h13, openMelds);
        if (!e13.Baotou || liveWall < 4) return NEG_INF;
        float btVal = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, h13, openMelds, 0, 0, liveWall, false);
        float huVal = beliefWinUtility(b, v, p, huRes.Fan);
        float leadMargin = p.UpgradeBTLeadMargin > 0.0f ? p.UpgradeBTLeadMargin : 1.15f;
        if (b.RiskScale < 0.9f && btVal < huVal * leadMargin) return huVal - 1.0f;
        // V6-E: Optional risk margin on J=1 non-piao UpgradeBaotou against dangerous m>=2 late opponents
        if (p.LateUpgradeBTScale > 0.0f && e13.Jokers == 1 && huRes.Fan == 1) {
            int hotOpps = 0;
            for (int o = 0; o < 4; ++o) {
                if (o != v.Seat && (v.MeldCnt[o] >= 2 || v.DiscLen[o] >= 8)) hotOpps++;
            }
            if (hotOpps > 0 && btVal < huVal * (1.0f + p.LateUpgradeBTScale * (float)hotOpps)) {
                return huVal - 1.0f;
            }
        }
        outFeed = feedingPenaltyDynamic(b, v, p, d, selfDefMult);
        return btVal - outFeed;
    }

    float val;
    if (skipV1) {
        Hand13Eval e13 = evalHand13(suitTbl, honorTbl, h13, openMelds);
        val = evalV0WithEval(suitTbl, honorTbl, v, b, p, h13, e13, openMelds, chiUsed, liveWall);
    } else {
        val = evalV1(suitTbl, honorTbl, v, b, p, h13, openMelds, chiUsed, liveWall);
    }
    outFeed = feedingPenaltyDynamic(b, v, p, d, selfDefMult);
    return val - outFeed;
}

__device__ float postMeldDefMult(const GpuView& v, const GpuSolverParams& p, const Hand13Eval& en) {
    if (en.MinShanten == 0 || en.Baotou || en.Jokers >= 2) {
        return p.ProtectTenpaiFeed ? 0.35f : 0.85f;
    }
    if (en.MinShanten >= 2 && en.Jokers == 0) {
        int oppDisc = 0;
        for (int o = 0; o < 4; ++o) if (o != v.Seat) oppDisc += v.DiscLen[o];
        float prog = clampf((float)oppDisc / 36.0f, 0.25f, 1.0f);
        float scale = p.DefenseFeedScale > 0.0f ? p.DefenseFeedScale : 1.8f;
        return 1.0f + scale * prog;
    }
    return 1.0f;
}

__device__ __noinline__ float evalImmediateDraw(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                   const GpuView& v, const TableBelief& b, const GpuSolverParams& p,
                                   const uint8_t* hand13, int openMelds, int chiUsed, int liveWall,
                                   int chainCount, int chainPiao, bool useV1) {
    if (liveWall <= 0) return b.DrawValue;
    Hand13Eval e = evalHand13(suitTbl, honorTbl, hand13, openMelds);
    int remAfterDraw = liveWall - 1;
    HandSuitCtx ctx13;
    buildHandSuitCtx(suitTbl, honorTbl, hand13, ctx13);

    if (e.Baotou) {
        float expVal = 0.0f, sumP = 0.0f;
        for (int t = 0; t < NUM_TILES; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
            float val = beliefWinUtility(b, v, p, hr.Fan);
            if (remAfterDraw >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
                uint8_t h14[34];
                for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
                h14[t]++;
                if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                    h14[TILE_BAI]--;
                    float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, p, h14, openMelds, chainCount + 1, chainPiao + 1, remAfterDraw, true, t == TILE_BAI);
                    if (pVal > val) val = pVal;
                }
            }
            expVal += pt * val;
            sumP += pt;
        }
        return (sumP > 0.0f) ? (expVal / sumP) : expVal;
    }

    float passScale = p.UsePassSh1S1Scale && e.MinShanten == 1 ? fmaxf(0.0f, p.PassSh1S1Scale) : -1.0f;
    const bool deepPassSh2 = useV1 && p.EnablePassV1AtSh2 && p.EnableV1MeldAtSh2;
    const bool deepPassSh3 = useV1 && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3;
    float baseNoImp = ((deepPassSh2 && e.MinShanten == 2) || (deepPassSh3 && e.MinShanten == 3))
                      ? evalV1(suitTbl, honorTbl, v, b, p, hand13, openMelds, chiUsed, remAfterDraw)
                      : useV1 ? evalV1Core(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, remAfterDraw, passScale)
                            : evalV0WithEval(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, remAfterDraw);
    bool canSwitch = p.EnableImmDrawTenpaiSwitch && p.EnableExactTenpaiUp && e.MinShanten == 0 && remAfterDraw >= 4 &&
        narrowWinMass(suitTbl,honorTbl,v,b,ctx13,hand13,openMelds,chainCount,chainPiao);
    float staticStay = canSwitch ? evalTenpai13_static(suitTbl,honorTbl,v,b,p,hand13,openMelds,remAfterDraw) : 0.0f;
    bool checkQidui = (openMelds == 0);
    float expVal = 0.0f, sumP = 0.0f;

    for (int t = 0; t < NUM_TILES; ++t) {
        float pt = b.WallProb[t];
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        sumP += pt;
        float val = baseNoImp;

        if (e.MinShanten == 0) {
            HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
            if (hr.CanHu) {
                val = beliefWinUtility(b, v, p, hr.Fan);
                if (remAfterDraw >= 4 && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                    float btVal;
                    if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                        val = btVal;
                    }
                }
            } else if (e.MinBTShanten == 1 && (t == TILE_BAI || isTileRelevant(hand13, t))) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                    val = btVal;
                }
            }
            if (canSwitch && !hr.CanHu && t != TILE_BAI && isTileRelevant(hand13,t)) {
                float sw = bestStaticWaitSwitch(suitTbl,honorTbl,v,b,p,ctx13,hand13,t,openMelds,remAfterDraw,staticStay);
                if (sw > staticStay + 0.5f && sw > val) val = sw;
            }
        } else if (isTileRelevant(hand13, t)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            HandSuitCtx ctx14;
            ctxWithTileAdded(suitTbl, honorTbl, ctx13, hand13, t, ctx14);
            bool qiduiNear = checkQidui && e.QiduiShanten <= 2;
            bool allowSame = p.SameShantenImmDraw && e.MinShanten == 1 && !qiduiNear;
            bool allowQQuad = p.SameShantenImmDraw && checkQidui;

            if (useV1 && (e.MinShanten == 2 || (deepPassSh2 && e.MinShanten == 3) || (deepPassSh3 && e.MinShanten == 4))) {
                int bestD = -1;
                float bestV0 = NEG_INF;
                Hand13Eval bestEv;
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (h14[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
                    bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && en.QiduiShanten < e.QiduiShanten);
                    if (!imp) continue;
                    h14[d]--;
                    float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, h14, en, openMelds, chiUsed, remAfterDraw);
                    h14[d]++;
                    if (betterV0Child(p, v0, bestV0)) { bestV0 = v0; bestD = d; bestEv = en; }
                }
                if (bestD >= 0) {
                    h14[bestD]--;
                    float vNext = !bestEv.Baotou && ((deepPassSh2 && bestEv.MinShanten == 2) ||
                        (deepPassSh3 && e.MinShanten == 4 && bestEv.MinShanten == 3))
                        ? evalV1(suitTbl, honorTbl, v, b, p, h14, openMelds, chiUsed, remAfterDraw)
                        : evalV1Core(suitTbl, honorTbl, v, b, p, h14, bestEv, openMelds, chiUsed, remAfterDraw);
                    if (vNext > val) val = vNext;
                }
            } else {
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (h14[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, h14, d, openMelds);
                    bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)));
                    bool sameImp = allowSame && en.MinShanten == e.MinShanten;
                    if (!imp && !sameImp) continue;
                    h14[d]--;
                    float vNext = useV1 ? evalV1Core(suitTbl, honorTbl, v, b, p, h14, en, openMelds, chiUsed, remAfterDraw)
                                        : evalV0WithEval(suitTbl, honorTbl, v, b, p, h14, en, openMelds, chiUsed, remAfterDraw);
                    h14[d]++;
                    if (vNext > val) val = vNext;
                }
            }
        }
        expVal += pt * val;
    }
    return (sumP > 0.0f) ? (expVal / sumP) : baseNoImp;
}

__device__ int fallbackDiscard(const GpuView& v) {
    if (v.DrawnTile != NO_TILE && v.Hand[v.DrawnTile] > 0) return v.DrawnTile;
    for (int t = 0; t < TILE_BAI; ++t) if (v.Hand[t] > 0) return t;
    return TILE_BAI;
}

__device__ __noinline__ GpuAction decideDraw(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                const GpuView& v, const TableBelief& b, const GpuSolverParams& p) {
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
        uint8_t h13[34];
        for (int i = 0; i < 34; ++i) h13[i] = v.Hand[i];
        h13[v.DrawnTile]--;
        huRes = evalHuFull(suitTbl, honorTbl, h13, v.DrawnTile, openMelds, v.ChainCount, v.ChainPiao, v.Config.YouCaiBiKao);
        if (huRes.CanHu) {
            canHu = true;
            float huVal = beliefWinUtility(b, v, p, huRes.Fan);
            if (huVal > bestVal) {
                bestVal = huVal;
                bestAct = {ACT_HU, NO_TILE, NO_TILE, NO_TILE};
            }
        }
    }

    if (liveWall > 0 && (v.DrawnTile != NO_TILE || (p.EnablePostMeldGang && isPostMeldDiscard(v, openMelds)))) {
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 4) {
                float val = evalGangEV(suitTbl, honorTbl, v, b, p, t, true);
                if (val > bestVal) {
                    bestVal = val;
                    bestAct = {ACT_AN_GANG, t, NO_TILE, NO_TILE};
                }
            }
        }
        if (!restricted) {
            for (int i = 0; i < openMelds; ++i) {
                if (v.Melds[v.Seat][i].Kind == MELD_PENG) {
                    int gt = (int)v.Melds[v.Seat][i].Tiles[0];
                    if (gt >= 0 && gt < TILE_BAI && v.Hand[gt] > 0) {
                        float val = evalGangEV(suitTbl, honorTbl, v, b, p, gt, false);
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
            float val = evalDiscardEVDetailed(suitTbl, honorTbl, v, b, p, v.DrawnTile, openMelds, chiUsed, liveWall, canHu, huRes, false, 1.0f, dummyFeed);
            if (val > bestVal) {
                bestVal = val;
                bestAct = {ACT_DISCARD, v.DrawnTile, NO_TILE, NO_TILE};
            }
        }
        return bestAct;
    }

    Hand13Eval candEval[TILE_BAI];
    float candV1[TILE_BAI];
    float candFeed[TILE_BAI];
    bool candPruned[TILE_BAI];
    int bestStdSh = 99, bestBTSh = 99, bestQSh = 99, bestQBTSh = 99, bestMinSh = 99;
    bool needPrescan = !canHu && (p.PruneDominatedV1 || p.DynamicDefenseFeed || p.EnableExactV2Sh2 || p.EnableExactV2Sh1 || p.ProtectTenpaiFeed || p.LiveTopAggroMeld);
    bool usePrune = p.PruneDominatedV1 && !canHu;
    if (needPrescan) {
        HandSuitCtx ctx14;
        buildHandSuitCtx(suitTbl, honorTbl, v.Hand, ctx14);
        for (int t = 0; t < TILE_BAI; ++t) {
            candPruned[t] = false;
            if (v.Hand[t] == 0) continue;
            Hand13Eval ev = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx14, v.Hand, t, openMelds);
            candEval[t] = ev;
            if (ev.StdShanten < bestStdSh) bestStdSh = ev.StdShanten;
            if (ev.StdBTShanten < bestBTSh) bestBTSh = ev.StdBTShanten;
            if (ev.QiduiShanten < bestQSh) bestQSh = ev.QiduiShanten;
            if (ev.QiduiBTShan < bestQBTSh) bestQBTSh = ev.QiduiBTShan;
            if (ev.MinShanten < bestMinSh) bestMinSh = ev.MinShanten;
        }
    }

    float selfDefMult = 1.0f;
    if (p.DynamicDefenseFeed && !canHu) {
        if (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TILE_BAI] >= 2) {
            selfDefMult = p.ProtectTenpaiFeed ? 0.35f : 0.85f;
        } else if (bestMinSh >= 2 && v.Hand[TILE_BAI] == 0) {
            int oppDisc = 0;
            for (int o = 0; o < 4; ++o) if (o != v.Seat) oppDisc += v.DiscLen[o];
            float prog = clampf((float)oppDisc / 36.0f, 0.25f, 1.0f);
            float scale = p.DefenseFeedScale > 0.0f ? p.DefenseFeedScale : 1.8f;
            selfDefMult = 1.0f + scale * prog;
        } else if (p.ExpandDynamicDefenseToDealer && v.Seat != v.Dealer &&
                   (v.MeldCnt[v.Dealer] >= 2 || b.OppLateMidCuts[v.Dealer] >= 2) &&
                   ((v.Hand[TILE_BAI] == 0 && bestMinSh >= 1) || (v.Hand[TILE_BAI] == 1 && bestMinSh >= 3))) {
            selfDefMult = 1.35f;
        }
    }
    if (p.ProtectTenpaiFeed && !canHu && (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TILE_BAI] >= 2)) {
        // Check if any opponent has m>=3 or active piao; otherwise keep offense clean!
        bool extremeThreat = false;
        for (int o = 0; o < 4; ++o) {
            if (o != v.Seat && (v.MeldCnt[o] >= 3 || (v.CatchPlay && v.GodDiscarderSeat == o))) extremeThreat = true;
        }
        if (!extremeThreat) selfDefMult = fminf(selfDefMult, 0.25f);
    }

    float bestDiscVal = NEG_INF;
    for (int t = 0; t < NUM_TILES; ++t) {
        if (v.Hand[t] == 0) continue;
        bool skipV1 = false;
        if (usePrune && t < TILE_BAI && bestStdSh >= 1) {
            const Hand13Eval& ev = candEval[t];
            bool worseStd = ev.StdShanten > bestStdSh && ev.StdBTShanten > bestBTSh;
            bool worseQ = (openMelds > 0) || (ev.QiduiShanten > bestQSh && ev.QiduiBTShan > bestQBTSh);
            if (worseStd && worseQ) skipV1 = true;
        }
        float feed = 0.0f;
        float val = evalDiscardEVDetailed(suitTbl, honorTbl, v, b, p, t, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, selfDefMult, feed);
        // V6-D: Protect J>=2 / tenpai hands from breaking min-shanten solely due to small feeding penalty!
        if (p.ProtectTenpaiFeed && !canHu && t < TILE_BAI && bestMinSh == 0 && candEval[t].MinShanten > 0 && v.Hand[TILE_BAI] >= 2) {
            val -= 4.0f * (float)imax(v.Config.BaseScore, 1);
        }
        if (t < TILE_BAI) {
            candV1[t] = val;
            candFeed[t] = feed;
            candPruned[t] = skipV1;
            if (val > bestDiscVal) bestDiscVal = val;
        }
        if (val > bestVal) {
            bestVal = val;
            bestAct = {ACT_DISCARD, t, NO_TILE, NO_TILE};
        }
    }

    bool qiduiDom = (openMelds == 0 && bestQSh <= 2);
    bool runExactV2 = (p.EnableExactV2Sh2 && bestMinSh == 2) || (p.EnableExactV2Sh1 && bestMinSh == 1);
    if (runExactV2 && !canHu && !qiduiDom &&
        bestAct.Kind == ACT_DISCARD && bestAct.Tile < TILE_BAI && candEval[bestAct.Tile].MinShanten == bestMinSh) {
        float margin = 1.5f * (float)imax(v.Config.BaseScore, 1);
        int closeTiles[TILE_BAI];
        int nClose = 0;
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 0 || candPruned[t] || candEval[t].MinShanten != bestMinSh) continue;
            if (candV1[t] >= bestDiscVal - margin) closeTiles[nClose++] = t;
        }
        if (nClose >= 2) {
            for (int i = 1; i < nClose; ++i) {
                int key = closeTiles[i];
                int j = i - 1;
                while (j >= 0 && candV1[closeTiles[j]] < candV1[key]) {
                    closeTiles[j + 1] = closeTiles[j];
                    j--;
                }
                closeTiles[j + 1] = key;
            }
            int k = imin(nClose, 3);
            float bestV2 = NEG_INF;
            int bestV2Tile = bestAct.Tile;
            for (int i = 0; i < k; ++i) {
                int t = closeTiles[i];
                uint8_t h13[34];
                for (int x = 0; x < 34; ++x) h13[x] = v.Hand[x];
                h13[t]--;
                float v2 = evalExactV2AtSh(suitTbl, honorTbl, v, b, p, h13, candEval[t], openMelds, chiUsed, liveWall, bestMinSh) - candFeed[t];
                if (v2 > bestV2) { bestV2 = v2; bestV2Tile = t; }
            }
            bestAct = {ACT_DISCARD, bestV2Tile, NO_TILE, NO_TILE};
        }
    }
    return bestAct;
}

struct ChiChoice {
    float value;
    int first, second;
};

__device__ __forceinline__ bool upstreamPair(const GpuView& v) {
    return v.LastDiscardSeat == ((v.Seat + 3) & 3) && (!v.CatchPlay || v.GodDiscarderSeat == v.Seat) &&
           tileIsSuited(v.LastDiscard) && v.Hand[v.LastDiscard] >= 2;
}

// Same order as LegalChiOptions: never index a neighbouring suit.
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

__device__ __forceinline__ bool exactChiArgmax(const GpuView& v, const GpuSolverParams& p) {
    return p.EnableExactChiArgmax || (p.EnablePassPengChiOption && upstreamPair(v));
}

__device__ __forceinline__ void considerChi(ChiChoice& best, float val, int a, int b, float margin, bool exact) {
    float threshold = exact ? best.value : best.value + margin;
    if (val > threshold) best = {val, a, b};
}

__device__ __forceinline__ ChiChoice finishChi(ChiChoice best, float passVal, float margin, bool exact) {
    if (exact && (best.first == NO_TILE || !(best.value > passVal + margin))) return {passVal, NO_TILE, NO_TILE};
    return best;
}

__device__ __forceinline__ uint64_t postGangMask(const GpuView& v, const GpuSolverParams& p,
                                                  const uint8_t* h, int kind) {
    if (!(p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang) || !p.EnablePostMeldGang || viewLiveWall(v) <= 0 ||
        (v.CatchPlay && v.GodDiscarderSeat != v.Seat) || v.MeldCnt[v.Seat] >= 4) return 0;
    uint64_t mask = 0;
    for (int t = 0; t < TILE_BAI; ++t) {
        if (h[t] == 4) mask |= 1ULL << t;
    }
    // The newly formed same-target peng must not re-enter as a bu-gang.
    for (int i = 0; i < v.MeldCnt[v.Seat]; ++i) {
        const GpuMeld& m = v.Melds[v.Seat][i];
        int t = (int)m.Tiles[0];
        if (m.Kind == MELD_PENG && t >= 0 && t < TILE_BAI && h[t] && !(kind == MELD_PENG && t == v.LastDiscard))
            mask |= 1ULL << t;
    }
    return mask;
}

// A reversible public claim in private decision scratch, not a per-lane copy
// of the entire view/belief. Rebuild the posterior: the river tail is gone.
struct ClaimUndo {
    int target, from, phase, drawn, preBT, chain, piao, stated;
    GpuMeld spare;
};

__device__ __forceinline__ int postClaimSource(const GpuView& v, int kind) {
    int from = v.LastDiscardSeat;
    if (from == -1 && kind == MELD_CHI && v.Phase == 2) from = (v.Seat + 3) & 3;
    if (from == -1) {
        for (int i = 0; i < 4; ++i) {
            if (i == v.Seat || !v.DiscLen[i] || v.Discards[i][v.DiscLen[i]-1] != v.LastDiscard) continue;
            if (from != -1) return -1;
            from = i;
        }
    }
    if (from < 0 || from >= 4 || from == v.Seat || !v.DiscLen[from] ||
        v.Discards[from][v.DiscLen[from]-1] != v.LastDiscard ||
        (kind == MELD_CHI && from != ((v.Seat+3)&3))) return -1;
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

__device__ __noinline__ float responsePostMeldGang(const uint64_t* suitTbl, const uint64_t* honorTbl,
        GpuView& v, TableBelief& b, const GpuSolverParams& p, const uint8_t* h,
        int kind, int c0, int c1, bool wasBT, float chiQuotaPenalty) {
    uint64_t mask = postGangMask(v, p, h, kind);
    if (!mask) return NEG_INF;
    int from = postClaimSource(v, kind);
    if (from < 0) return NEG_INF;
    ClaimUndo u = applyResponseClaim(v, kind, c0, c1, wasBT, from);
    if (!p.EnableBaotouPostMeldGang) buildBelief(v, p, b);
    float best = NEG_INF;
    for (; mask; mask &= mask - 1) {
        int g = __ffsll(mask) - 1;
        best = fmaxf(best, evalGangEV(suitTbl, honorTbl, v, b, p, g, h[g] == 4, chiQuotaPenalty, p.EnableBaotouPostMeldGang));
    }
    undoResponseClaim(v, u, c0, c1);
    if (!p.EnableBaotouPostMeldGang) buildBelief(v, p, b);
    return best;
}

__device__ __noinline__ ChiChoice bestChiOption(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        GpuView& v, TableBelief& b, const GpuSolverParams& p, int openMelds, int chiUsed, int liveWall, float passVal);

struct W2MeldPicks {
    uint64_t skip;
    int first, second;
    float vFirst, vSecond;
};

__device__ __forceinline__ void w2Consider(const GpuSolverParams& p, W2MeldPicks& picks, int d, float v0) {
    picks.skip |= 1ULL << d;
    if (betterV0Child(p, v0, picks.vFirst)) {
        picks.second = picks.first; picks.vSecond = picks.vFirst;
        picks.first = d; picks.vFirst = v0;
    } else if (betterV0Child(p, v0, picks.vSecond)) {
        picks.second = d; picks.vSecond = v0;
    }
}

__device__ __forceinline__ uint64_t w2Skipped(W2MeldPicks& picks) {
    if (picks.first >= 0) picks.skip &= ~(1ULL << picks.first);
    if (picks.second >= 0) picks.skip &= ~(1ULL << picks.second);
    return picks.skip;
}

__device__ __noinline__ uint64_t w2MeldSkip(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        const GpuView& v, const TableBelief& b, const GpuSolverParams& p, uint8_t* h, const HandSuitCtx& ctx,
        int open, int chi, int wall) {
    W2MeldPicks picks = {0, -1, -1, NEG_INF, NEG_INF};
    for (int d = 0; d < TILE_BAI; ++d) {
        if (!h[d]) continue;
        Hand13Eval e = ctxEvalAfterDiscard(suitTbl, honorTbl, ctx, h, d, open);
        if (e.Baotou || e.MinShanten != 3) continue;
        --h[d];
        float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, h, e, open, chi, wall);
        ++h[d];
        w2Consider(p, picks, d, v0);
    }
    return w2Skipped(picks);
}

__device__ __noinline__ GpuAction decideResponsePeng(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                        GpuView& v, TableBelief& b, const GpuSolverParams& p) {
    GpuAction passAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    if (viewRestricted(v) || v.LastDiscard == NO_TILE || v.LastDiscard == TILE_BAI) return passAct;
    int target = v.LastDiscard;
    if (v.Hand[target] < 2) return passAct;

    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    int liveWall = viewLiveWall(v);
    int turnsToMe = (v.Seat - v.LastDiscardSeat + 4) & 3;
    int oppDrawsBeforeMe = turnsToMe - 1;
    if (p.EnableExactFiniteWall) oppDrawsBeforeMe = imin(imax(0, oppDrawsBeforeMe), imax(0, liveWall));
    bool inOwnCircle = (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
    int cCount = inOwnCircle ? v.ChainCount : 0;
    int cPiao = inOwnCircle ? v.ChainPiao : 0;

    float survBeforeMe = 1.0f, lossBeforeMe = 0.0f;
    for (int step = 1; step <= oppDrawsBeforeMe; ++step) {
        int o = (v.LastDiscardSeat + step) & 3;
        float lam, fan;
        opponentDrawRisk(b,(v.LastDiscardSeat+1)&3,o,liveWall,inOwnCircle,lam,fan);
        float lossCost = (p.EnableMeldEvalConsistency || p.EnableExactCompetingRisk) ? beliefOppLossCost(b, v, p, o, fan)
                                                                                   : (b.LossMult[o] * fan);
        lossBeforeMe += survBeforeMe * lam * lossCost;
        survBeforeMe *= (1.0f - lam);
    }

    bool useV1Meld = (p.EnableV1MeldDecision != 0);
    float nextVal = b.DrawValue;
    if (!p.EnableExactFiniteWall || liveWall > oppDrawsBeforeMe) {
        nextVal = evalImmediateDraw(suitTbl, honorTbl, v, b, p, v.Hand, openMelds, chiUsed, liveWall - oppDrawsBeforeMe, cCount, cPiao, useV1Meld);
    }
    float passVal = survBeforeMe * nextVal - lossBeforeMe;

    float chiFloor = NEG_INF;
    const bool h6Overlap = p.EnablePassPengChiOption && upstreamPair(v) && chiUsed < MAX_CHI_MELDS && hasChiOption(v.Hand, target);
    if (h6Overlap) {
        ChiChoice chi = bestChiOption(suitTbl, honorTbl, v, b, p, openMelds, chiUsed, liveWall, passVal);
        if (chi.first != NO_TILE) chiFloor = chi.value;
    }
    GpuAction bestAct = passAct;
    float bestVal = passVal;

    Hand13Eval eCur = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    bool preMeldBT = p.EnableMeldToPiao && v.Hand[TILE_BAI] >= 2 && eCur.Baotou;

    uint8_t hPeng[34];
    for (int i = 0; i < 34; ++i) hPeng[i] = v.Hand[i];
    hPeng[target] -= 2;
    HandSuitCtx ctxPeng;
    buildHandSuitCtx(suitTbl, honorTbl, hPeng, ctxPeng);

    const bool deepMeld3 = useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8;
    uint64_t skip = deepMeld3 ? w2MeldSkip(suitTbl, honorTbl, v, b, p, hPeng, ctxPeng, openMelds+1, chiUsed, liveWall) : 0;
    float bestPengVal = NEG_INF;
    for (int d = 0; d < NUM_TILES; ++d) {
        if (hPeng[d] == 0 || (skip & (1ULL << d))) continue;
        hPeng[d]--;
        float val = NEG_INF;
        if (d == TILE_BAI) {
            if ((inOwnCircle || preMeldBT) && liveWall >= 4) {
                hPeng[d]++;
                bool btA = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxPeng, hPeng, TILE_BAI, openMelds + 1).Baotou;
                hPeng[d]--;
                if (btA) {
                    int nc = inOwnCircle ? (v.ChainCount + 1) : 1;
                    int np = inOwnCircle ? (v.ChainPiao + 1) : 1;
                    val = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, hPeng, openMelds + 1, nc, np, liveWall, true);
                }
            }
        } else {
            hPeng[d]++;
            Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxPeng, hPeng, d, openMelds + 1);
            hPeng[d]--;
            if ((p.BaotouSkipPeng || p.EnableExactMeldBaotou) && en.Baotou) {
                // V6-C: Exact Baotou continuation after skipping oppDrawsBeforeMe opponent draws!
                val = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, hPeng, openMelds + 1, 0, 0, liveWall, false);
            } else if (useV1Meld) {
                if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                    val = evalTenpai13_full(suitTbl, honorTbl, v, b, p, hPeng, en, openMelds + 1, chiUsed, liveWall);
                } else if (!en.Baotou && ((p.EnableV1MeldAtSh2 && en.MinShanten == 2) ||
                           (deepMeld3 && en.MinShanten == 3))) {
                    val = evalV1(suitTbl, honorTbl, v, b, p, hPeng, openMelds + 1, chiUsed, liveWall);
                } else {
                    val = evalV1Core(suitTbl, honorTbl, v, b, p, hPeng, en, openMelds + 1, chiUsed, liveWall);
                }
            } else if (p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                val = evalTenpai13_full(suitTbl, honorTbl, v, b, p, hPeng, en, openMelds + 1, chiUsed, liveWall);
            } else {
                val = evalV0WithEval(suitTbl, honorTbl, v, b, p, hPeng, en, openMelds + 1, chiUsed, liveWall);
            }
            float dm = (p.EnableMeldEvalConsistency && p.DynamicDefenseFeed) ? postMeldDefMult(v, p, en) : 1.0f;
            val -= feedingPenaltyDynamic(b, v, p, d, dm);
            // Selective Joker Peng calibration (V6-C / LiveTopBot)
            if (v.Hand[TILE_BAI] >= 1 && p.JokerPengBonus != 0.0f) {
                if (en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten) {
                    val += p.JokerPengBonus;
                }
            }
        }
        hPeng[d]++;
        if (val > bestPengVal) bestPengVal = val;
    }

    if (p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang) {
        bestPengVal = fmaxf(bestPengVal, responsePostMeldGang(suitTbl, honorTbl, v, b, p, hPeng,
                                                             MELD_PENG, target, target, eCur.Baotou, 0.0f));
    }
    if (bestPengVal > bestVal + p.PengCallMargin && bestPengVal > chiFloor) {
        bestVal = bestPengVal;
        bestAct = {ACT_PENG, target, NO_TILE, NO_TILE};
    }

    // Ming-gang
    if (v.Hand[target] == 3 && liveWall > 0) {
        uint8_t hGang[34];
        for (int i = 0; i < 34; ++i) hGang[i] = v.Hand[i];
        hGang[target] -= 3;
        Hand13Eval eAfter = evalHand13(suitTbl, honorTbl, hGang, openMelds + 1);
        if (allowMingGang(eAfter, eCur, openMelds, v, p)) {
            int newChain = inOwnCircle ? (v.ChainCount + 1) : 1;
            int newPiao = inOwnCircle ? v.ChainPiao : 0;
            int remWall = liveWall - 1;
            HandSuitCtx ctxGang;
            buildHandSuitCtx(suitTbl, honorTbl, hGang, ctxGang);
            float mgVal = 0.0f, sumP = 0.0f;
            for (int t = 0; t < NUM_TILES; ++t) {
                float pt = b.WallProb[t];
                if (pt <= 0.0f || hGang[t] >= 4) continue;
                mgVal += pt * gangDrawValue(suitTbl, honorTbl, v, b, p, hGang, ctxGang, eAfter,
                    openMelds + 1, chiUsed, newChain, newPiao, remWall, t, p.EnableFreeMingGang);
                sumP += pt;
            }
            if (sumP > 0.0f) mgVal /= sumP;
            if (!eAfter.Baotou && eAfter.MinShanten > 0) mgVal -= 0.15f * (float)imax(v.Config.BaseScore, 1);
            if (mgVal > bestVal + 0.15f && mgVal > chiFloor) {
                bestAct = {ACT_MING_GANG, target, NO_TILE, NO_TILE};
            }
        }
    }
    return bestAct;
}

__device__ __noinline__ GpuAction decideResponseChi(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                       GpuView& v, TableBelief& b, const GpuSolverParams& p) {
    GpuAction passAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    if (viewRestricted(v) || v.LastDiscard == NO_TILE || v.LastDiscard == TILE_BAI || !tileIsSuited(v.LastDiscard)) return passAct;
    int openMelds = v.MeldCnt[v.Seat];
    int chiUsed = countChiMelds(v.Melds[v.Seat], openMelds);
    if (chiUsed >= MAX_CHI_MELDS) return passAct;
    int target = v.LastDiscard;
    if (!hasChiOption(v.Hand, target)) return passAct;

    int liveWall = viewLiveWall(v);
    bool inOwnCircle = (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
    int cCount = inOwnCircle ? v.ChainCount : 0;
    int cPiao = inOwnCircle ? v.ChainPiao : 0;
    bool useV1Meld = (p.EnableV1MeldDecision != 0);

    float passVal = evalImmediateDraw(suitTbl, honorTbl, v, b, p, v.Hand, openMelds, chiUsed, liveWall, cCount, cPiao, useV1Meld);
    ChiChoice choice = bestChiOption(suitTbl, honorTbl, v, b, p, openMelds, chiUsed, liveWall, passVal);
    return choice.first == NO_TILE ? passAct : GpuAction{ACT_CHI, target, choice.first, choice.second};
}

__device__ __noinline__ ChiChoice bestChiOption(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        GpuView& v, TableBelief& b, const GpuSolverParams& p, int openMelds, int chiUsed, int liveWall, float passVal) {
    const int target = v.LastDiscard;
    const bool inOwnCircle = v.CatchPlay && v.GodDiscarderSeat == v.Seat;
    const bool useV1Meld = p.EnableV1MeldDecision != 0;
    const bool exact = exactChiArgmax(v, p);
    ChiChoice best = {exact ? NEG_INF : passVal, NO_TILE, NO_TILE};

    Hand13Eval eCur = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    bool preMeldBT = p.EnableMeldToPiao && v.Hand[TILE_BAI] >= 2 && eCur.Baotou;
    float chiQuotaPenalty = (chiUsed == 1) ? (0.5f * (float)imax(v.Config.BaseScore, 1)) : 0.0f;

    const bool deepMeld3 = useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8;
    for (int oi = 0; oi < 3; ++oi) {
        int c0, c1;
        if (!chiOptionAt(v.Hand, target, oi, c0, c1)) continue;
        uint8_t hChi[34];
        for (int i = 0; i < 34; ++i) hChi[i] = v.Hand[i];
        hChi[c0]--; hChi[c1]--;
        HandSuitCtx ctxChi;
        buildHandSuitCtx(suitTbl, honorTbl, hChi, ctxChi);

        uint64_t skip = deepMeld3 ? w2MeldSkip(suitTbl, honorTbl, v, b, p, hChi, ctxChi, openMelds+1, chiUsed+1, liveWall) : 0;
        float bestOptVal = NEG_INF;
        for (int d = 0; d < NUM_TILES; ++d) {
            if (hChi[d] == 0 || (skip & (1ULL << d))) continue;
            hChi[d]--;
            float val = NEG_INF;
            if (d == TILE_BAI) {
                if ((inOwnCircle || preMeldBT) && liveWall >= 4) {
                    hChi[d]++;
                    bool btA = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxChi, hChi, TILE_BAI, openMelds + 1).Baotou;
                    hChi[d]--;
                    if (btA) {
                        int nc = inOwnCircle ? (v.ChainCount + 1) : 1;
                        int np = inOwnCircle ? (v.ChainPiao + 1) : 1;
                        val = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, hChi, openMelds + 1, nc, np, liveWall, true);
                    }
                }
            } else {
                hChi[d]++;
                Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, ctxChi, hChi, d, openMelds + 1);
                hChi[d]--;
                if (p.EnableExactMeldBaotou && en.Baotou) {
                    val = evalBaotou13_d2(suitTbl, honorTbl, v, b, p, hChi, openMelds + 1, 0, 0, liveWall, false);
                } else if (useV1Meld) {
                    if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                        val = evalTenpai13_full(suitTbl, honorTbl, v, b, p, hChi, en, openMelds + 1, chiUsed + 1, liveWall);
                    } else if (!en.Baotou && ((p.EnableV1MeldAtSh2 && en.MinShanten == 2) ||
                               (deepMeld3 && en.MinShanten == 3))) {
                        val = evalV1(suitTbl, honorTbl, v, b, p, hChi, openMelds + 1, chiUsed + 1, liveWall);
                    } else {
                        val = evalV1Core(suitTbl, honorTbl, v, b, p, hChi, en, openMelds + 1, chiUsed + 1, liveWall);
                    }
                } else if (p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                    val = evalTenpai13_full(suitTbl, honorTbl, v, b, p, hChi, en, openMelds + 1, chiUsed + 1, liveWall);
                } else {
                    val = evalV0WithEval(suitTbl, honorTbl, v, b, p, hChi, en, openMelds + 1, chiUsed + 1, liveWall);
                }
                if (en.MinShanten >= 2) val -= chiQuotaPenalty;
                float dm = (p.EnableMeldEvalConsistency && p.DynamicDefenseFeed) ? postMeldDefMult(v, p, en) : 1.0f;
                val -= feedingPenaltyDynamic(b, v, p, d, dm);
                if (v.Hand[TILE_BAI] >= 1 && p.JokerChiBonus != 0.0f) {
                    if (en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten) {
                        val += p.JokerChiBonus;
                    }
                }
            }
            hChi[d]++;
            if (val > bestOptVal) bestOptVal = val;
        }
        if (p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang) {
            bestOptVal = fmaxf(bestOptVal, responsePostMeldGang(suitTbl, honorTbl, v, b, p, hChi,
                                                               MELD_CHI, c0, c1, eCur.Baotou, chiQuotaPenalty));
        }
        considerChi(best, bestOptVal, c0, c1, p.ChiCallMargin, exact);
    }
    return finishChi(best, passVal, p.ChiCallMargin, exact);
}

__device__ __noinline__ GpuAction solverDecide(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                  GpuView& v, const GpuSolverParams& p) {
    TableBelief b;
    buildBelief(v, p, b);
    if (v.Phase == 0) return decideDraw(suitTbl, honorTbl, v, b, p);
    if (v.Phase == 1) return decideResponsePeng(suitTbl, honorTbl, v, b, p);
    if (v.Phase == 2) return decideResponseChi(suitTbl, honorTbl, v, b, p);
    return {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
}

// =========================================================================
// WARP-COOPERATIVE SOLVER (1 Warp = 32 Threads = 1 Match / 1 Decision)
// Zero match-to-match warp divergence + 32-lane parallel wall/meld backup!
// =========================================================================

__device__ __forceinline__ float warpSum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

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
                                                     WarpSolverShared& ws, const GpuSolverParams& p,
                                                     const Hand13Eval& e, int openMelds, int chiUsed, int liveWall) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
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
            float wVal = beliefWinUtility(b, v, p, hr.Fan);
            if (p.EnableExactFiniteWall) myTake += pt * wVal;
            if (canUpgradeBT && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal) && btVal > wVal) {
                    wVal = btVal;
                }
            }
            myPWin += pt;
            mySumWin += pt * wVal;
        } else if (canUpgradeBT && (t == TILE_BAI || isTileRelevant(hand13, t))) {
            float btVal;
            if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal)) {
                myPUp += pt;
                mySumUp += pt * btVal;
            }
        }
    }
    float pWin = warpSum(myPWin);
    float sumWinVal = warpSum(mySumWin);
    float sumTake = p.EnableExactFiniteWall ? warpSum(myTake) : 0.0f;
    float pUp = warpSum(myPUp);
    float sumUpVal = warpSum(mySumUp);
    float sumP = warpSum(mySumP);
    if (sumP > 0.0f && sumP < 0.999f) {
        float inv = 1.0f / sumP;
        pWin *= inv; sumWinVal *= inv; pUp *= inv; sumUpVal *= inv; sumTake *= inv;
    }

    const float pTake = pWin;
    // S2 / V6-A: Opponent discard peng/chi -> Baotou
    if (canUpgradeBT && p.EnableTenpaiMeldBT && hand13[TILE_BAI] > 0) {
        float mScale = (p.TenpaiMeldBTScale > 0.0f) ? p.TenpaiMeldBTScale : (p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f);
        float mp = 0.0f, mv = 0.0f;
        #pragma unroll 1
        for (int t = lane; t < TILE_BAI; t += 32) {
            if (b.Rem[t] == 0) continue;
            float pt = b.WallProb[t];
            if (pt <= 0.0f) continue;
            float mob = discardMobility(t);
            float leftPeng=0.0f, pengValue=0.0f;
            if (hand13[t] >= 2) {
                uint8_t hPeng[34];
                for (int i = 0; i < 34; ++i) hPeng[i] = hand13[i];
                hPeng[t] -= 2;
                float btVal;
                if (bestBaotouDiscardFrom14(suitTbl, honorTbl, v, b, p, hPeng, openMelds + 1, midWall, btVal)) {
                    float pM = fminf(0.24f, 3.0f * pt * mob * mScale);
                    leftPeng = pM / 3.0f; pengValue=btVal;
                    mp += pM;
                    mv += pM * btVal;
                }
            }
            if (chiUsed < MAX_CHI_MELDS && hasChiOption(hand13, t)) {
                float btVal;
                if (bestChiBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, btVal)) {
                    float pM = fminf(0.12f, pt * mob * mScale);
                    if (p.EnableTenpaiMeldExactUnion && leftPeng > 0.0f) {
                        float prob = fmaxf(leftPeng, pM);
                        mp += prob - leftPeng;
                        mv += prob*fmaxf(pengValue,btVal) - leftPeng*pengValue;
                    } else {
                        mp += pM;
                        mv += pM * btVal;
                    }
                }
            }
        }
        pUp += warpSum(mp);
        sumUpVal += warpSum(mv);
    }

    if (p.EnableTenpaiUpgrade && pWin < 0.085f && T >= 3) {
        float myImp = 0.0f;
        #pragma unroll 1
        for (int t = lane; t < TILE_BAI; t += 32) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4 || !isTileRelevant(hand13, t)) continue;
            if (ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, 0, 0, v.Config.YouCaiBiKao).CanHu) continue;
            if (tileIsSuited(t)) {
                int rk = t % 9;
                if ((rk >= 1 && rk <= 7 && hand13[t - 1] > 0 && (int)b.Rem[t - 1] + (int)b.Rem[t + 1] >= 4) ||
                    (rk >= 1 && rk <= 7 && hand13[t + 1] > 0 && (int)b.Rem[t - 1] + (int)b.Rem[t + 1] >= 4)) {
                    myImp += pt;
                }
            }
        }
        float impProb = warpSum(myImp);
        if (impProb > 0.01f) {
            float boost = fminf(0.035f, impProb * 0.28f);
            float avgWinU = (pWin > 1e-6f) ? (sumWinVal / pWin) : beliefWinUtility(b, v, p, 1);
            pWin += boost;
            sumWinVal += boost * avgWinU;
        }
    }

    if (p.EnableExactTenpaiUp && pWin < 0.095f && T >= 3) {
        if (lane == 0) {
            ws.earlyVal = evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, midWall);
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
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, midWall, dummy)) continue;
            }
            float bestSwitch = bestStaticWaitSwitch(suitTbl, honorTbl, v, b, p, ws.ctx13, hand13, t, openMelds, midWall, curStatic);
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
    int stepOff = p.EnableNonHomogeneousHazard ? hazardOffset(v, liveWall) : 0;
    for (int k = 1; k <= T; ++k) {
        float surv, oppLoss;
        turnRisk(b, p, stepOff + k - 1, liveWall-4*(k-1), false, surv, oppLoss);
        if (k < T) {
            val += reach * (surv * (sumWinVal + sumUpVal) - oppLoss);
            reach *= surv * (1.0f - pExit);
        } else if (p.EnableExactFiniteWall) {
            val += reach * (surv * sumTake - oppLoss);
            reach *= surv * (1.0f - pTake);
        } else {
            val += reach * (surv * sumWinVal - oppLoss);
            reach *= surv * (1.0f - fminf(0.98f, pWin));
        }
    }
    return val + reach * beliefEndgameLoss(b, v, p, liveWall - 4 * T, false);
}

__device__ __noinline__ float evalBaotou13_d2_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                   WarpSolverShared& ws, const GpuSolverParams& p,
                                                   int openMelds, int chainCount, int chainPiao, int liveWall, bool frozen) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;
    if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, frozen);
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, frozen, surv, oppLoss);
    int nextWall = liveWall - 4;
    if (lane == 0) {
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
    }
    __syncwarp();

    float myExp = 0.0f, myP = 0.0f;
    #pragma unroll 1
    for (int t = lane; t < NUM_TILES; t += 32) {
        float pt = stockDrawWeight(b, p, t, 0);
        if (pt <= 0.0f || hand13[t] >= 4) continue;
        HuResult hr = ctxEvalHuAfterDraw(suitTbl, honorTbl, ws.ctx13, hand13, t, openMelds, chainCount, chainPiao, v.Config.YouCaiBiKao);
        float val = beliefWinUtility(b, v, p, hr.Fan);
        if (nextWall > 0 && t != TILE_BAI && hand13[t] == 3) {
            uint8_t hG[34];
            for (int i = 0; i < 34; ++i) hG[i] = hand13[i];
            hG[t] -= 3;
            if (evalHand13(suitTbl, honorTbl, hG, openMelds + 1).StdBaotou) {
                int stdFan = (1 << (chainCount + 1)) * 2;
                if ((int)hG[TILE_BAI] + chainPiao == 4) stdFan *= 2;
                float gVal = beliefWinUtility(b, v, p, stdFan);
                if (gVal > val) val = gVal;
            }
        }
        if (nextWall >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
            uint8_t h14[34];
            for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
            h14[t]++;
            if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                h14[TILE_BAI]--;
                float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, p, h14, openMelds, chainCount + 1, chainPiao + 1, nextWall, true, t == TILE_BAI);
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
                                              WarpSolverShared& ws, const GpuSolverParams& p,
                                              int gTile, bool isAnGang, float chiQuotaPenalty = 0.0f, bool readyOnly = false) {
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
            if ((readyOnly || !p.AllowFreeGang) && eAfter.MinShanten > 0) {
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
        myExp += pt * gangDrawValue(suitTbl, honorTbl, v, b, p, hAfter, ws.ctx13, eAfter,
                                    newOpenMelds, chiUsed, newChain, newPiao, remWall, t, true);
        myP += pt;
    }
    float expVal = warpSum(myExp);
    float sumP = warpSum(myP);
    if (sumP > 0.0f) expVal /= sumP;
    if (p.AllowFreeGang && !eAfter.Baotou && eAfter.MinShanten > 0) {
        if (!p.EnableExactGangEval || isAnGang) expVal -= 0.15f * (float)imax(v.Config.BaseScore, 1);
    }
    if (!eAfter.Baotou && eAfter.MinShanten >= 2) expVal -= chiQuotaPenalty;
    return expVal;
}

__device__ __noinline__ float evalV1_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                          WarpSolverShared& ws, const GpuSolverParams& p,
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
            ws.earlyDone = 2; // dispatch to evalBaotou13_d2_warp
        } else if (e.MinShanten == 0) {
            ws.earlyDone = 3; // dispatch to evalTenpai13_full_warp
        } else {
            int T = liveWall / 4;
            int maxV1Sh = p.EnableV1Shanten3 ? 3 : 2;
            if (T <= 0) {
                ws.earlyVal = beliefEndgameLoss(b, v, p, liveWall, false);
                ws.earlyDone = 1;
            } else if (T == 1) {
                ws.earlyVal = homogeneousBackup(b,p,liveWall,beliefEndgameLoss(b,v,p,liveWall-4,false));
                ws.earlyDone = 1;
            } else if (e.MinShanten > maxV1Sh) {
                ws.earlyVal = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
                ws.earlyDone = 1;
            } else {
                ws.baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall - 4);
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
                bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                                      (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
                if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
                if (p.EnableV1MeldBackup && (e.MinShanten <= 2 || (p.EnableS1AtSh3 && e.MinShanten == 3)) && !qiduiProtected) {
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
    if (ws.earlyDone == 2) return evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds, 0, 0, liveWall, false);
    if (ws.earlyDone == 3) {
        float vTenpai = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, e, openMelds, chiUsed, liveWall);
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            if (lane == 0) {
                ws.earlyVal = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
            }
            __syncwarp();
            if (ws.earlyVal > vTenpai) return ws.earlyVal;
        }
        return vTenpai;
    }

    int nextWall = liveWall - 4;
    float baseStay = ws.baseStay;
    bool checkQidui = (openMelds == 0);
    bool qiduiNear = checkQidui && e.QiduiShanten <= 2;
    bool allowSame = p.SameShantenV1MaxSh > 0 && e.MinShanten <= p.SameShantenV1MaxSh && !qiduiNear;
    bool allowQQuad = p.SameShantenV1MaxSh > 0 && checkQidui;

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
            bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                       (en.MinShanten < e.MinShanten) ||
                       (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                       (checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)));
            bool sameImp = allowSame && en.MinShanten == e.MinShanten;
            if (!imp && !sameImp) continue;
            workH[d]--;
            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, nextWall);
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
        float mScale = p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f;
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
                    if (((p.EnableBranchWiseS1Imp || (p.EnableS1AtSh3 && e.MinShanten == 3)) && branchGain(e, en, false)) ||
                        en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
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
                        if (((p.EnableBranchWiseS1Imp || (p.EnableS1AtSh3 && e.MinShanten == 3)) && branchGain(e, en, false)) ||
                            en.MinShanten < e.MinShanten || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    return homogeneousBackup(b,p,liveWall,expNext);
}

__device__ __noinline__ float evalV1Core_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              WarpSolverShared& ws, const GpuSolverParams& p,
                                              const Hand13Eval& e, int openMelds, int chiUsed, int liveWall, float passScale = -1.0f,
                                              bool perTileDraw = false) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    if (e.Baotou) return evalBaotouFast(v, b, p, e, openMelds, liveWall);
    if (e.MinShanten == 0) {
        bool checkUp = (e.MinBTShanten == 1 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) ||
                       (p.EnableImmDrawTenpaiSwitch && p.EnableExactTenpaiUp);
        float vTenpai;
        if (checkUp) {
            vTenpai = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, e, openMelds, chiUsed, liveWall);
        } else {
            if (lane == 0) ws.earlyVal = evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, liveWall);
            __syncwarp();
            vTenpai = ws.earlyVal;
        }
        if (e.MinBTShanten >= 1 && e.MinBTShanten <= 3 && (e.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
            if (lane == 0) ws.earlyVal = evalBaotouBranchOnly(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
            __syncwarp();
            if (ws.earlyVal > vTenpai) return ws.earlyVal;
        }
        return vTenpai;
    }
    int T = liveWall / 4;
    if (T <= 0) return beliefEndgameLoss(b, v, p, liveWall, false);
    if (T == 1) return homogeneousBackup(b,p,liveWall,beliefEndgameLoss(b,v,p,liveWall-4,false));
    if (e.MinShanten > 1) {
        if (lane == 0) ws.earlyVal = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, liveWall);
        __syncwarp();
        return ws.earlyVal;
    }

    int nextWall = liveWall - 4;
    bool checkQidui = (openMelds == 0);
    if (lane == 0) {
        ws.baseStay = evalAnalyticalV0(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, nextWall);
        buildHandSuitCtx(suitTbl, honorTbl, hand13, ws.ctx13);
        int nR = 0, nM = 0;
        float nonP = 0.0f, totP = 0.0f;
        for (int t = 0; t < NUM_TILES; ++t) {
            float pt = b.WallProb[t];
            if (pt <= 0.0f || hand13[t] >= 4) continue;
            totP += pt;
            // Competing chi choices can have identical draw payoffs but different
            // relevant sets. Keep each tile on the same lane for that comparison.
            if (perTileDraw || isTileRelevant(hand13, t)) ws.relTiles[nR++] = (uint8_t)t;
            else nonP += pt;
        }
        bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                              (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
        if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
        if (passScale != 0.0f && p.EnableMeldEvalConsistency && p.EnableV1MeldBackup && !qiduiProtected) {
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
        if (perTileDraw && !isTileRelevant(hand13, t)) {
            myDraw += pt * valT;
            continue;
        }
        workH[t]++;
        ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
        #pragma unroll 1
        for (int d = 0; d < TILE_BAI; ++d) {
            if (workH[d] == 0 || d == t) continue;
            Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
            bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                       (en.MinShanten == 0) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                       (checkQidui && en.QiduiShanten < e.QiduiShanten);
            if (!imp && !(p.SameShantenV1Core && !(checkQidui && e.QiduiShanten <= 2) && en.MinShanten == 1)) continue;
            workH[d]--;
            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, nextWall);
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
        float mScale = passScale >= 0.0f ? passScale : (p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f);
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
                    if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                        en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (vn > bestM) bestM = vn;
                    }
                }
                workH[t] += 2;
                if (bestM > expDraw) {
                    float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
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
                        if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                            en.MinShanten == 0 || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float vn = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (vn > bestM) bestM = vn;
                        }
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    float surv, oppLoss;
    turnRisk(b, p, hazardOffset(v, liveWall), liveWall, false, surv, oppLoss);
    return surv * expNext - oppLoss;
}

__device__ __noinline__ float evalExactV2AtSh_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                   WarpSolverShared& ws, const GpuSolverParams& p,
                                                   const Hand13Eval& e, int openMelds, int chiUsed, int liveWall, int targetSh) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const uint8_t* hand13 = ws.hand13;

    int T = liveWall / 4;
    if (T <= 1 || e.MinShanten != targetSh) return evalV1_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall);
    int nextWall = liveWall - 4;
    float baseStay = evalV1_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, nextWall);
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
        bool qiduiProtected = p.S1ProtectQidui && checkQidui && e.QiduiShanten <= 2 &&
                              (!p.SmartQiduiProtect || e.QiduiShanten <= e.StdShanten);
        if (p.QiduiDisableAtJ1M0 && e.Jokers >= 1 && e.QiduiShanten >= 2) qiduiProtected = false;
        if (p.EnableV1MeldBackup && !qiduiProtected) {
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
        valT = v2DrawChild(suitTbl,honorTbl,v,b,p,e,workCtx,workH,t,openMelds,chiUsed,nextWall,targetSh,checkQidui,valT);
        workH[t]--;
        myDraw += pt * valT;
    }
    float expDraw = warpSum(myDraw) + ws.nonRelP * baseStay;
    if (ws.totalSumP > 0.0f) expDraw /= ws.totalSumP;

    float expNext = expDraw;
    if (ws.nMeld > 0) {
        float mScale = p.V1MeldScale > 0.0f ? p.V1MeldScale : 0.55f;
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
                    if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                        en.MinShanten < targetSh || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                        workH[d]--;
                        float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed, nextWall);
                        workH[d]++;
                        if (betterV0Child(p, v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                    }
                }
                if (bestMD >= 0) {
                    workH[bestMD]--;
                    float v1 = evalV1(suitTbl, honorTbl, v, b, p, workH, openMelds + 1, chiUsed, nextWall);
                    workH[bestMD]++;
                    if (v1 > expDraw) {
                        float pm = fminf(0.24f, 3.0f * pt * mob * b.TableSuitMob[tileSuit(t)] * mScale);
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
                        if ((p.EnableBranchWiseS1Imp && branchGain(e, en, false)) ||
                            en.MinShanten < targetSh || en.Baotou || en.MinBTShanten < e.MinBTShanten) {
                            workH[d]--;
                            float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds + 1, chiUsed + 1, nextWall);
                            workH[d]++;
                            if (betterV0Child(p, v0, bestMV0)) { bestMV0 = v0; bestMD = d; }
                        }
                    }
                    if (bestMD >= 0) {
                        workH[bestMD]--;
                        float v1 = evalV1(suitTbl, honorTbl, v, b, p, workH, openMelds + 1, chiUsed + 1, nextWall);
                        workH[bestMD]++;
                        if (v1 > bestM) bestM = v1;
                    }
                    workH[c0]++; workH[c1]++;
                }
                if (bestM > expDraw) {
                    float pm = fminf(0.10f, pt * mob * b.LeftSuitMob[tileSuit(t)] * mScale);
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
    return homogeneousBackup(b,p,liveWall,expNext);
}

__device__ __noinline__ float evalImmediateDraw_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws, const GpuSolverParams& p,
                                                     int openMelds, int chiUsed, int liveWall,
                                                     int chainCount, int chainPiao, bool useV1) {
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
            float val = beliefWinUtility(b, v, p, hr.Fan);
            if (remAfterDraw >= 4 && (t == TILE_BAI || hand13[TILE_BAI] >= 2)) {
                uint8_t h14[34];
                for (int i = 0; i < 34; ++i) h14[i] = hand13[i];
                h14[t]++;
                if (isPiaoDiscard(suitTbl, honorTbl, h14, true, openMelds)) {
                    h14[TILE_BAI]--;
                    float pVal = evalBaotou13_d1(suitTbl, honorTbl, v, b, p, h14, openMelds, chainCount + 1, chainPiao + 1, remAfterDraw, true, t == TILE_BAI);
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

    float passScale = p.UsePassSh1S1Scale && e.MinShanten == 1 ? fmaxf(0.0f, p.PassSh1S1Scale) : -1.0f;
    const bool deepPassSh2 = useV1 && p.EnablePassV1AtSh2 && p.EnableV1MeldAtSh2;
    const bool deepPassSh3 = useV1 && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3;
    float baseNoImp = ((deepPassSh2 && e.MinShanten == 2) || (deepPassSh3 && e.MinShanten == 3))
                      ? evalV1_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, remAfterDraw)
                      : useV1 ? evalV1Core_warp(suitTbl, honorTbl, ws, p, e, openMelds, chiUsed, remAfterDraw, passScale)
                            : (lane == 0 ? (ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, p, hand13, e, openMelds, chiUsed, remAfterDraw)) : 0.0f);
    if (!useV1) {
        __syncwarp();
        baseNoImp = ws.earlyVal;
    }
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

    bool canSwitch = false;
    float staticStay = 0.0f;
    if (p.EnableImmDrawTenpaiSwitch && p.EnableExactTenpaiUp && e.MinShanten == 0 && remAfterDraw >= 4) {
        if (lane == 0) {
            ws.earlyDone = narrowWinMass(suitTbl, honorTbl, v, b, ws.ctx13, hand13, openMelds, chainCount, chainPiao);
            if (ws.earlyDone)
                ws.earlyVal = evalTenpai13_static(suitTbl, honorTbl, v, b, p, hand13, openMelds, remAfterDraw);
        }
        __syncwarp();
        canSwitch = ws.earlyDone;
        if (canSwitch) staticStay = ws.earlyVal;
    }
    bool checkQidui = (openMelds == 0);
    bool qiduiNear = checkQidui && e.QiduiShanten <= 2;
    bool allowSame = p.SameShantenImmDraw && e.MinShanten == 1 && !qiduiNear;
    bool allowQQuad = p.SameShantenImmDraw && checkQidui;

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
                val = beliefWinUtility(b, v, p, hr.Fan);
                if (remAfterDraw >= 4 && (hand13[TILE_BAI] > 0 || t == TILE_BAI)) {
                    float btVal;
                    if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                        val = btVal;
                    }
                }
            } else if (e.MinBTShanten == 1 && (t == TILE_BAI || isTileRelevant(hand13, t))) {
                float btVal;
                if (bestBaotouUpgrade(suitTbl, honorTbl, v, b, p, hand13, t, openMelds, remAfterDraw, btVal) && btVal > val) {
                    val = btVal;
                }
            }
            if (canSwitch && !hr.CanHu && t != TILE_BAI && isTileRelevant(hand13,t)) {
                float sw = bestStaticWaitSwitch(suitTbl,honorTbl,v,b,p,ws.ctx13,hand13,t,openMelds,remAfterDraw,staticStay);
                if (sw > staticStay + 0.5f && sw > val) val = sw;
            }
        } else {
            workH[t]++;
            ctxWithTileAdded(suitTbl, honorTbl, ws.ctx13, hand13, t, workCtx);
            if (useV1 && (e.MinShanten == 2 || (deepPassSh2 && e.MinShanten == 3) || (deepPassSh3 && e.MinShanten == 4))) {
                int bestD = -1;
                float bestV0 = NEG_INF;
                Hand13Eval bestEv;
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                    bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && en.QiduiShanten < e.QiduiShanten);
                    if (!imp) continue;
                    workH[d]--;
                    float v0 = evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, remAfterDraw);
                    workH[d]++;
                    if (betterV0Child(p, v0, bestV0)) { bestV0 = v0; bestD = d; bestEv = en; }
                }
                if (bestD >= 0) {
                    workH[bestD]--;
                    float vNext = !bestEv.Baotou && ((deepPassSh2 && bestEv.MinShanten == 2) ||
                        (deepPassSh3 && e.MinShanten == 4 && bestEv.MinShanten == 3))
                        ? evalV1(suitTbl, honorTbl, v, b, p, workH, openMelds, chiUsed, remAfterDraw)
                        : evalV1Core(suitTbl, honorTbl, v, b, p, workH, bestEv, openMelds, chiUsed, remAfterDraw);
                    workH[bestD]++;
                    if (vNext > val) val = vNext;
                }
            } else {
                #pragma unroll 1
                for (int d = 0; d < TILE_BAI; ++d) {
                    if (workH[d] == 0 || d == t) continue;
                    Hand13Eval en = ctxEvalAfterDiscard(suitTbl, honorTbl, workCtx, workH, d, openMelds);
                    bool imp = (p.EnableBranchWiseDrawImp && branchGain(e, en, checkQidui)) ||
                               (en.MinShanten < e.MinShanten) || (en.Baotou || en.MinBTShanten < e.MinBTShanten) ||
                               (checkQidui && (en.QiduiShanten < e.QiduiShanten || (allowQQuad && en.QiduiShanten == e.QiduiShanten && en.Quads > e.Quads)));
                    bool sameImp = allowSame && en.MinShanten == e.MinShanten;
                    if (!imp && !sameImp) continue;
                    workH[d]--;
                    float vNext = useV1 ? evalV1Core(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, remAfterDraw)
                                        : evalV0WithEval(suitTbl, honorTbl, v, b, p, workH, en, openMelds, chiUsed, remAfterDraw);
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
                                                         WarpSolverShared& ws, const GpuSolverParams& p,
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
            if (liveWall < 4) return beliefEndgameLoss(b, v, p, liveWall, true);
            float piaoEV = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds, v.ChainCount + 1, v.ChainPiao + 1, liveWall, true);
            if (canHu) {
                float huVal = beliefWinUtility(b, v, p, huRes.Fan);
                float minMargin = p.PiaoBaseMargin;
                if (p.UseSmoothPiaoMargin) {
                    if (liveWall < 28) {
                        float tLate = (float)(28 - liveWall) / 24.0f;
                        minMargin += tLate * (p.PiaoLateMargin - p.PiaoBaseMargin);
                    }
                    if (huRes.Fan >= 8 && !p.DisablePiaoFan8Tax) minMargin += 0.14f;
                    if (b.RiskScale < 0.9f) minMargin = fmaxf(minMargin, p.PiaoLeadMargin);
                    else if (b.RiskScale > 1.1f) minMargin = fminf(minMargin, p.PiaoTrailMargin);
                } else {
                    if (liveWall < 28) minMargin = p.PiaoLateMargin;
                    if (b.RiskScale < 0.9f) minMargin = p.PiaoLeadMargin;
                    else if (b.RiskScale > 1.1f) minMargin = p.PiaoTrailMargin;
                }
                if (piaoEV < huVal * minMargin) return huVal - 1.0f;
            }
            return piaoEV;
        }
        if (lane == 0) {
            Hand13Eval e13 = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds);
            ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, p, ws.hand13, e13, openMelds, chiUsed, liveWall) - 25.0f;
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
        float btVal = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds, 0, 0, liveWall, false);
        float huVal = beliefWinUtility(b, v, p, huRes.Fan);
        float leadMargin = p.UpgradeBTLeadMargin > 0.0f ? p.UpgradeBTLeadMargin : 1.15f;
        if (b.RiskScale < 0.9f && btVal < huVal * leadMargin) return huVal - 1.0f;
        if (p.LateUpgradeBTScale > 0.0f && e13.Jokers == 1 && huRes.Fan == 1) {
            int hotOpps = 0;
            for (int o = 0; o < 4; ++o) {
                if (o != v.Seat && (v.MeldCnt[o] >= 2 || v.DiscLen[o] >= 8)) hotOpps++;
            }
            if (hotOpps > 0 && btVal < huVal * (1.0f + p.LateUpgradeBTScale * (float)hotOpps)) {
                return huVal - 1.0f;
            }
        }
        outFeed = feedingPenaltyDynamic(b, v, p, d, selfDefMult);
        return btVal - outFeed;
    }

    float val;
    if (skipV1) {
        if (lane == 0) {
            Hand13Eval e13 = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds);
            ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, p, ws.hand13, e13, openMelds, chiUsed, liveWall);
        }
        __syncwarp();
        val = ws.earlyVal;
    } else {
        val = evalV1_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall);
    }
    outFeed = feedingPenaltyDynamic(b, v, p, d, selfDefMult);
    return val - outFeed;
}

__device__ __noinline__ void decideDraw_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                             WarpSolverShared& ws, const GpuSolverParams& p) {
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
            float huVal = beliefWinUtility(b, v, p, huRes.Fan);
            if (huVal > bestVal) {
                bestVal = huVal;
                bestAct = {ACT_HU, NO_TILE, NO_TILE, NO_TILE};
            }
        }
    }

    if (liveWall > 0 && (v.DrawnTile != NO_TILE || (p.EnablePostMeldGang && isPostMeldDiscard(v, openMelds)))) {
        #pragma unroll 1
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 4) {
                float val = evalGangEV_warp(suitTbl, honorTbl, ws, p, t, true);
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
                        float val = evalGangEV_warp(suitTbl, honorTbl, ws, p, gt, false);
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
            float val = evalDiscardEVDetailed_warp(suitTbl, honorTbl, ws, p, v.DrawnTile, openMelds, chiUsed, liveWall, canHu, huRes, false, 1.0f, dummyFeed);
            if (val > bestVal) {
                bestVal = val;
                bestAct = {ACT_DISCARD, v.DrawnTile, NO_TILE, NO_TILE};
            }
        }
        if (lane == 0) ws.outAct = bestAct;
        return;
    }

    bool needPrescan = !canHu && (p.PruneDominatedV1 || p.DynamicDefenseFeed || p.EnableExactV2Sh2 || p.EnableExactV2Sh1 || p.ProtectTenpaiFeed || p.LiveTopAggroMeld);
    bool usePrune = p.PruneDominatedV1 && !canHu;
    int bestStdSh = 99, bestBTSh = 99, bestQSh = 99, bestQBTSh = 99, bestMinSh = 99;
    if (needPrescan) {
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
    if (p.DynamicDefenseFeed && !canHu) {
        if (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TILE_BAI] >= 2) {
            selfDefMult = p.ProtectTenpaiFeed ? 0.35f : 0.85f;
        } else if (bestMinSh >= 2 && v.Hand[TILE_BAI] == 0) {
            int oppDisc = 0;
            for (int o = 0; o < 4; ++o) if (o != v.Seat) oppDisc += v.DiscLen[o];
            float prog = clampf((float)oppDisc / 36.0f, 0.25f, 1.0f);
            float scale = p.DefenseFeedScale > 0.0f ? p.DefenseFeedScale : 1.8f;
            selfDefMult = 1.0f + scale * prog;
        } else if (p.ExpandDynamicDefenseToDealer && v.Seat != v.Dealer &&
                   (v.MeldCnt[v.Dealer] >= 2 || b.OppLateMidCuts[v.Dealer] >= 2) &&
                   ((v.Hand[TILE_BAI] == 0 && bestMinSh >= 1) || (v.Hand[TILE_BAI] == 1 && bestMinSh >= 3))) {
            selfDefMult = 1.35f;
        }
    }
    if (p.ProtectTenpaiFeed && !canHu && (bestMinSh == 0 || bestBTSh == 0 || v.Hand[TILE_BAI] >= 2)) {
        bool extremeThreat = false;
        for (int o = 0; o < 4; ++o) {
            if (o != v.Seat && (v.MeldCnt[o] >= 3 || (v.CatchPlay && v.GodDiscarderSeat == o))) extremeThreat = true;
        }
        if (!extremeThreat) selfDefMult = fminf(selfDefMult, 0.25f);
    }

    float bestDiscVal = NEG_INF;
    #pragma unroll 1
    for (int t = 0; t < NUM_TILES; ++t) {
        if (v.Hand[t] == 0) continue;
        bool skipV1 = false;
        if (usePrune && t < TILE_BAI && bestStdSh >= 1) {
            const Hand13Eval& ev = ws.candEval[t];
            bool worseStd = ev.StdShanten > bestStdSh && ev.StdBTShanten > bestBTSh;
            bool worseQ = (openMelds > 0) || (ev.QiduiShanten > bestQSh && ev.QiduiBTShan > bestQBTSh);
            if (worseStd && worseQ) skipV1 = true;
        }
        float feed = 0.0f;
        float val = evalDiscardEVDetailed_warp(suitTbl, honorTbl, ws, p, t, openMelds, chiUsed, liveWall, canHu, huRes, skipV1, selfDefMult, feed);
        if (p.ProtectTenpaiFeed && !canHu && t < TILE_BAI && bestMinSh == 0 && ws.candEval[t].MinShanten > 0 && v.Hand[TILE_BAI] >= 2) {
            val -= 4.0f * (float)imax(v.Config.BaseScore, 1);
        }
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
    bool runExactV2 = (p.EnableExactV2Sh2 && bestMinSh == 2) || (p.EnableExactV2Sh1 && bestMinSh == 1);
    if (runExactV2 && !canHu && !qiduiDom &&
        bestAct.Kind == ACT_DISCARD && bestAct.Tile < TILE_BAI && ws.candEval[bestAct.Tile].MinShanten == bestMinSh) {
        int targetSh = bestMinSh;
        float margin = 1.5f * (float)imax(v.Config.BaseScore, 1);
        int closeTiles[TILE_BAI];
        int nClose = 0;
        for (int t = 0; t < TILE_BAI; ++t) {
            if (v.Hand[t] == 0 || ws.candPruned[t] || ws.candEval[t].MinShanten != targetSh) continue;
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
                float v2 = evalExactV2AtSh_warp(suitTbl, honorTbl, ws, p, ws.candEval[t], openMelds, chiUsed, liveWall, targetSh) - ws.candFeed[t];
                if (v2 > bestV2) { bestV2 = v2; bestV2Tile = t; }
            }
            bestAct = {ACT_DISCARD, bestV2Tile, NO_TILE, NO_TILE};
        }
    }
    if (lane == 0) ws.outAct = bestAct;
}

__device__ __noinline__ ChiChoice bestChiOption_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        WarpSolverShared& ws, const GpuSolverParams& p, int openMelds, int chiUsed, int liveWall, float passVal);

__device__ __noinline__ float responsePostMeldGang_warp(const uint64_t* suitTbl, const uint64_t* honorTbl,
        WarpSolverShared& ws, const GpuSolverParams& p, const uint8_t* h,
        int kind, int c0, int c1, bool wasBT, float chiQuotaPenalty) {
    uint64_t mask = postGangMask(ws.gv, p, h, kind);
    if (!mask) return NEG_INF;
    int from = postClaimSource(ws.gv, kind);
    if (from < 0) return NEG_INF;
    const int lane = (int)threadIdx.x;
    ClaimUndo u;
    __syncwarp();
    if (lane == 0) {
        u = applyResponseClaim(ws.gv, kind, c0, c1, wasBT, from);
        if (!p.EnableBaotouPostMeldGang) buildBelief(ws.gv, p, ws.b);
    }
    __syncwarp();
    float best = NEG_INF;
    for (; mask; mask &= mask - 1) {
        int g = __ffsll(mask) - 1;
        best = fmaxf(best, evalGangEV_warp(suitTbl, honorTbl, ws, p, g, h[g] == 4, chiQuotaPenalty, p.EnableBaotouPostMeldGang));
        __syncwarp();
    }
    if (lane == 0) {
        undoResponseClaim(ws.gv, u, c0, c1);
        if (!p.EnableBaotouPostMeldGang) buildBelief(ws.gv, p, ws.b);
    }
    __syncwarp();
    return best;
}

__device__ __noinline__ uint64_t w2MeldSkip_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        WarpSolverShared& ws, const GpuSolverParams& p, const uint8_t* h, int open, int chi, int wall) {
    const int lane = (int)threadIdx.x;
    float low = NEG_INF, high = NEG_INF;
    for (int d = lane; d < TILE_BAI; d += 32) {
        if (!h[d]) continue;
        Hand13Eval e = ws.candEval[d];
        if (e.Baotou || e.MinShanten != 3) continue;
        uint8_t child[34];
        for (int i = 0; i < NUM_TILES; ++i) child[i] = h[i];
        --child[d];
        float v0 = evalV0WithEval(suitTbl, honorTbl, ws.gv, ws.b, p, child, e, open, chi, wall);
        if (d < 32) low = v0; else high = v0;
    }
    // All lanes visit the same candidates in tile order. Keep their V0s in
    // registers, so nested warp V1 calls can immediately reuse shared scratch.
    W2MeldPicks picks = {0, -1, -1, NEG_INF, NEG_INF};
    for (int d = 0; d < TILE_BAI; ++d) {
        if (!h[d] || ws.candEval[d].Baotou || ws.candEval[d].MinShanten != 3) continue;
        float v0 = __shfl_sync(0xffffffffu, d < 32 ? low : high, d & 31);
        w2Consider(p, picks, d, v0);
    }
    return w2Skipped(picks);
}

__device__ __noinline__ void decideResponsePeng_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                     WarpSolverShared& ws, const GpuSolverParams& p) {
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
    int oppDrawsBeforeMe = turnsToMe - 1;
    if (p.EnableExactFiniteWall) oppDrawsBeforeMe = imin(imax(0, oppDrawsBeforeMe), imax(0, liveWall));
    bool inOwnCircle = (v.CatchPlay != 0 && v.GodDiscarderSeat == v.Seat);
    int cCount = inOwnCircle ? v.ChainCount : 0;
    int cPiao = inOwnCircle ? v.ChainPiao : 0;

    float survBeforeMe = 1.0f, lossBeforeMe = 0.0f;
    for (int step = 1; step <= oppDrawsBeforeMe; ++step) {
        int o = (v.LastDiscardSeat + step) & 3;
        float lam, fan;
        opponentDrawRisk(b,(v.LastDiscardSeat+1)&3,o,liveWall,inOwnCircle,lam,fan);
        float lossCost = (p.EnableMeldEvalConsistency || p.EnableExactCompetingRisk) ? beliefOppLossCost(b, v, p, o, fan)
                                                                                   : (b.LossMult[o] * fan);
        lossBeforeMe += survBeforeMe * lam * lossCost;
        survBeforeMe *= (1.0f - lam);
    }

    if (lane == 0) {
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
    }
    __syncwarp();
    bool useV1Meld = (p.EnableV1MeldDecision != 0);
    float nextVal = b.DrawValue;
    if (!p.EnableExactFiniteWall || liveWall > oppDrawsBeforeMe) {
        nextVal = evalImmediateDraw_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall - oppDrawsBeforeMe, cCount, cPiao, useV1Meld);
    }
    float passVal = survBeforeMe * nextVal - lossBeforeMe;

    float chiFloor = NEG_INF;
    if (p.EnablePassPengChiOption && upstreamPair(v) && chiUsed < MAX_CHI_MELDS && hasChiOption(v.Hand, target)) {
        ChiChoice chi = bestChiOption_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall, passVal);
        if (chi.first != NO_TILE) chiFloor = chi.value;
        __syncwarp();
    }
    GpuAction bestAct = passAct;
    float bestVal = passVal;

    if (lane == 0) {
        ws.curEval = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    }
    __syncwarp();
    Hand13Eval eCur = ws.curEval;
    bool preMeldBT = p.EnableMeldToPiao && v.Hand[TILE_BAI] >= 2 && eCur.Baotou;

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

    const bool deepMeld3 = useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8;
    uint64_t skip = deepMeld3 ? w2MeldSkip_warp(suitTbl, honorTbl, ws, p, hPengBase, openMelds+1, chiUsed, liveWall) : 0;
    float bestPengVal = NEG_INF;
    #pragma unroll 1
    for (int d = 0; d < NUM_TILES; ++d) {
        if (hPengBase[d] == 0 || (skip & (1ULL << d))) continue;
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
                    val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds + 1, nc, np, liveWall, true);
                }
            }
        } else {
            Hand13Eval en = ws.candEval[d];
            if ((p.BaotouSkipPeng || p.EnableExactMeldBaotou) && en.Baotou) {
                val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds + 1, 0, 0, liveWall, false);
            } else if (useV1Meld) {
                if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                    val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed, liveWall);
                } else if (!en.Baotou && ((p.EnableV1MeldAtSh2 && en.MinShanten == 2) ||
                           (deepMeld3 && en.MinShanten == 3))) {
                    val = evalV1_warp(suitTbl, honorTbl, ws, p, openMelds + 1, chiUsed, liveWall);
                } else {
                    val = evalV1Core_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed, liveWall);
                }
            } else if (p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed, liveWall);
            } else {
                if (lane == 0) ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, p, ws.hand13, en, openMelds + 1, chiUsed, liveWall);
                __syncwarp();
                val = ws.earlyVal;
            }
            float dm = (p.EnableMeldEvalConsistency && p.DynamicDefenseFeed) ? postMeldDefMult(v, p, en) : 1.0f;
            val -= feedingPenaltyDynamic(b, v, p, d, dm);
            if (v.Hand[TILE_BAI] >= 1 && p.JokerPengBonus != 0.0f) {
                if (en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten) {
                    val += p.JokerPengBonus;
                }
            }
        }
        if (val > bestPengVal) bestPengVal = val;
    }

    if (p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang) {
        bestPengVal = fmaxf(bestPengVal, responsePostMeldGang_warp(suitTbl, honorTbl, ws, p, hPengBase,
                                                                  MELD_PENG, target, target, eCur.Baotou, 0.0f));
    }
    if (bestPengVal > bestVal + p.PengCallMargin && bestPengVal > chiFloor) {
        bestVal = bestPengVal;
        bestAct = {ACT_PENG, target, NO_TILE, NO_TILE};
    }

    if (v.Hand[target] == 3 && liveWall > 0) {
        if (lane == 0) {
            for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
            ws.hand13[target] -= 3;
            Hand13Eval eAfter = evalHand13(suitTbl, honorTbl, ws.hand13, openMelds + 1);
            ws.curEval = eAfter;
            bool allowMG = allowMingGang(eAfter, eCur, openMelds, v, p);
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
                myMG += pt * gangDrawValue(suitTbl, honorTbl, v, b, p, ws.hand13, ws.ctx13, eAfter,
                    openMelds + 1, chiUsed, newChain, newPiao, remWall, t, p.EnableFreeMingGang);
                myP += pt;
            }
            float mgVal = warpSum(myMG);
            float sumP = warpSum(myP);
            if (sumP > 0.0f) mgVal /= sumP;
            if (!eAfter.Baotou && eAfter.MinShanten > 0) mgVal -= 0.15f * (float)imax(v.Config.BaseScore, 1);
            if (mgVal > bestVal + 0.15f && mgVal > chiFloor) {
                bestAct = {ACT_MING_GANG, target, NO_TILE, NO_TILE};
            }
        }
    }
    if (lane == 0) ws.outAct = bestAct;
}

__device__ __noinline__ void decideResponseChi_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                                    WarpSolverShared& ws, const GpuSolverParams& p) {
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
    bool useV1Meld = (p.EnableV1MeldDecision != 0);

    if (lane == 0) {
        for (int i = 0; i < 34; ++i) ws.hand13[i] = v.Hand[i];
    }
    __syncwarp();
    float passVal = evalImmediateDraw_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall, cCount, cPiao, useV1Meld);

    ChiChoice choice = bestChiOption_warp(suitTbl, honorTbl, ws, p, openMelds, chiUsed, liveWall, passVal);
    if (lane == 0) ws.outAct = choice.first == NO_TILE ? passAct : GpuAction{ACT_CHI, target, choice.first, choice.second};
}

__device__ __noinline__ ChiChoice bestChiOption_warp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
        WarpSolverShared& ws, const GpuSolverParams& p, int openMelds, int chiUsed, int liveWall, float passVal) {
    const int lane = (int)threadIdx.x;
    const GpuView& v = ws.gv;
    const TableBelief& b = ws.b;
    const int target = v.LastDiscard;
    const bool inOwnCircle = v.CatchPlay && v.GodDiscarderSeat == v.Seat;
    const bool useV1Meld = p.EnableV1MeldDecision != 0;
    const bool exact = exactChiArgmax(v, p);
    int nOptions = 0;
    if (p.EnableExactChiArgmax) {
        int a, bTile;
        for (int i = 0; i < 3; ++i) nOptions += chiOptionAt(v.Hand, target, i, a, bTile);
    }
    ChiChoice best = {exact ? NEG_INF : passVal, NO_TILE, NO_TILE};

    if (lane == 0) {
        ws.curEval = evalHand13(suitTbl, honorTbl, v.Hand, openMelds);
    }
    __syncwarp();
    Hand13Eval eCur = ws.curEval;
    bool preMeldBT = p.EnableMeldToPiao && v.Hand[TILE_BAI] >= 2 && eCur.Baotou;
    float chiQuotaPenalty = (chiUsed == 1) ? (0.5f * (float)imax(v.Config.BaseScore, 1)) : 0.0f;

    const bool deepMeld3 = useV1Meld && p.EnableV1MeldAndPassAtSh3 && p.EnableV1Shanten3 && liveWall >= 8;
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

        uint64_t skip = deepMeld3 ? w2MeldSkip_warp(suitTbl, honorTbl, ws, p, hChiBase, openMelds+1, chiUsed+1, liveWall) : 0;
        float bestOptVal = NEG_INF;
        #pragma unroll 1
        for (int d = 0; d < NUM_TILES; ++d) {
            if (hChiBase[d] == 0 || (skip & (1ULL << d))) continue;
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
                        val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds + 1, nc, np, liveWall, true);
                    }
                }
            } else {
                Hand13Eval en = ws.candEval[d];
                if (p.EnableExactMeldBaotou && en.Baotou) {
                    val = evalBaotou13_d2_warp(suitTbl, honorTbl, ws, p, openMelds + 1, 0, 0, liveWall, false);
                } else if (useV1Meld) {
                    if (!en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                        val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed + 1, liveWall);
                    } else if (!en.Baotou && ((p.EnableV1MeldAtSh2 && en.MinShanten == 2) ||
                               (deepMeld3 && en.MinShanten == 3))) {
                        val = evalV1_warp(suitTbl, honorTbl, ws, p, openMelds + 1, chiUsed + 1, liveWall);
                    } else {
                        val = evalV1Core_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed + 1, liveWall, -1.0f, nOptions > 1);
                    }
                } else if (p.MeldEvalTenpaiUp && !en.Baotou && en.MinShanten == 0 && en.MinBTShanten == 1 && (en.Jokers > 0 || b.Rem[TILE_BAI] > 0)) {
                    val = evalTenpai13_full_warp(suitTbl, honorTbl, ws, p, en, openMelds + 1, chiUsed + 1, liveWall);
                } else {
                    if (lane == 0) ws.earlyVal = evalV0WithEval(suitTbl, honorTbl, v, b, p, ws.hand13, en, openMelds + 1, chiUsed + 1, liveWall);
                    __syncwarp();
                    val = ws.earlyVal;
                }
                if (en.MinShanten >= 2) val -= chiQuotaPenalty;
                float dm = (p.EnableMeldEvalConsistency && p.DynamicDefenseFeed) ? postMeldDefMult(v, p, en) : 1.0f;
                val -= feedingPenaltyDynamic(b, v, p, d, dm);
                if (v.Hand[TILE_BAI] >= 1 && p.JokerChiBonus != 0.0f) {
                    if (en.StdShanten < eCur.StdShanten || en.StdBTShanten < eCur.StdBTShanten) {
                        val += p.JokerChiBonus;
                    }
                }
            }
            if (val > bestOptVal) bestOptVal = val;
        }
        if (p.EnableResponsePostMeldGang || p.EnableBaotouPostMeldGang) {
            bestOptVal = fmaxf(bestOptVal, responsePostMeldGang_warp(suitTbl, honorTbl, ws, p, hChiBase,
                                                                    MELD_CHI, c0, c1, eCur.Baotou, chiQuotaPenalty));
        }
        considerChi(best, bestOptVal, c0, c1, p.ChiCallMargin, exact);
    }
    return finishChi(best, passVal, p.ChiCallMargin, exact);
}

__device__ __noinline__ void solverDecideWarp(const uint64_t* __restrict__ suitTbl, const uint64_t* __restrict__ honorTbl,
                                              WarpSolverShared& ws, const GpuSolverParams& p) {
    if (threadIdx.x == 0) {
        buildBelief(ws.gv, p, ws.b);
        ws.outAct = {ACT_PASS, NO_TILE, NO_TILE, NO_TILE};
    }
    __syncwarp();
    if (ws.gv.Phase == 0) decideDraw_warp(suitTbl, honorTbl, ws, p);
    else if (ws.gv.Phase == 1) decideResponsePeng_warp(suitTbl, honorTbl, ws, p);
    else if (ws.gv.Phase == 2) decideResponseChi_warp(suitTbl, honorTbl, ws, p);
    __syncwarp();
}

// -------------------- Exact Simulator (fixed P0: winner becomes next dealer!) --------------------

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

// -------------------- Kernel 0: ABI Struct Size Verification --------------------
extern "C" __global__ void abi_sizes_kernel(int32_t* outSizes) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        outSizes[0] = (int32_t)sizeof(GpuRuleConfig);
        outSizes[1] = (int32_t)sizeof(GpuSolverParams);
        outSizes[2] = (int32_t)sizeof(GpuMeld);
        outSizes[3] = (int32_t)sizeof(GpuView);
        outSizes[4] = (int32_t)sizeof(GpuAction);
        outSizes[5] = (int32_t)sizeof(GpuMatchOut);
    }
}

// -------------------- Kernel 1: PCG64 Deck Verification --------------------
extern "C" __global__ void verify_pcg_decks_kernel(uint64_t baseSeed, int32_t numSeeds, int32_t rounds, uint8_t* outDecks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numSeeds) return;
    uint64_t s = baseSeed + (uint64_t)tid;
    GoPCG rng;
    rng.seed(s, s ^ 0x9e3779b97f4a7c15ULL);
    for (int r = 0; r < rounds; ++r) {
        rng.shuffleDeck(outDecks + ((size_t)tid * (size_t)rounds + (size_t)r) * 136ULL);
    }
}

// -------------------- Kernel 2: Single-View Parity Evaluation (1 Warp = 1 View) --------------------
extern "C" __global__ void eval_views_kernel(const uint64_t* __restrict__ suitTbl,
                                             const uint64_t* __restrict__ honorTbl,
                                             const GpuView* __restrict__ views,
                                             const GpuSolverParams* __restrict__ params,
                                             int32_t count,
                                             GpuAction* __restrict__ outActs) {
    int vid = (int)blockIdx.x;
    if (vid >= count) return;
    __shared__ WarpSolverShared ws;
    if (threadIdx.x == 0) {
        ws.gv = views[vid];
    }
    __syncwarp();
    GpuSolverParams p = *params;
    solverDecideWarp(suitTbl, honorTbl, ws, p);
    if (threadIdx.x == 0) {
        outActs[vid] = ws.outAct;
    }
}

// -------------------- Kernel 3: Warp-Cooperative Match Simulator (1 Warp = 1 Match!) --------------------
// gridDim.x = numSeeds * lanesPerSeed, blockDim.x = 32.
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
    int32_t seatParamIdx[4];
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
    int32_t curParamIdx;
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

extern "C" __global__ void sim_matches_kernel(const uint64_t* __restrict__ suitTbl,
                                              const uint64_t* __restrict__ honorTbl,
                                              const GpuSolverParams* __restrict__ params4,
                                              GpuRuleConfig cfg,
                                              uint64_t baseSeed,
                                              uint64_t seedStride,
                                              int32_t numSeeds,
                                              int32_t mode,
                                              GpuMatchOut* __restrict__ outMatches) {
    int lanesPerSeed = (mode == 1) ? 4 : 2;
    int mid = (int)blockIdx.x;
    if (mid >= numSeeds * lanesPerSeed) return;
    const int lane = (int)threadIdx.x;

    __shared__ WarpMatchState m;

    if (lane == 0) {
        int seedIdx = mid / lanesPerSeed;
        int mLane = mid % lanesPerSeed;
        uint64_t mSeed = baseSeed + (uint64_t)seedIdx * seedStride;
        if (mode == 0) {
            if (mLane == 0) { m.seatParamIdx[0] = 0; m.seatParamIdx[1] = 1; m.seatParamIdx[2] = 0; m.seatParamIdx[3] = 1; }
            else            { m.seatParamIdx[0] = 1; m.seatParamIdx[1] = 0; m.seatParamIdx[2] = 1; m.seatParamIdx[3] = 0; }
        } else {
            for (int offset = 0; offset < 4; ++offset) m.seatParamIdx[(mLane + offset) & 3] = offset;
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
                m.curParamIdx = m.seatParamIdx[m.turn];
                m.roundOver = 0;
                m.turnContinue = 0;
                m.claimed = 0;
            }
            __syncwarp();

            GpuSolverParams tp = params4[m.curParamIdx];
            solverDecideWarp(suitTbl, honorTbl, m.s, tp);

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
                            m.curParamIdx = m.seatParamIdx[s];
                            m.respSeat = s;
                            m.needDecide = 1;
                        }
                    }
                    __syncwarp();
                    if (!m.needDecide) continue;

                    GpuSolverParams sp = params4[m.curParamIdx];
                    solverDecideWarp(suitTbl, honorTbl, m.s, sp);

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
                            m.curParamIdx = m.seatParamIdx[next];
                            m.respSeat = next;
                            m.needDecide = 1;
                        }
                    }
                    __syncwarp();
                    if (m.needDecide) {
                        GpuSolverParams np = params4[m.curParamIdx];
                        solverDecideWarp(suitTbl, honorTbl, m.s, np);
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
