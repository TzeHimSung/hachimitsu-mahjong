# 纯数学 V8 算法设计规格（`v0.1.0`）

`internal/mathai` 实现了零机器学习权重、完全基于组合动态规划、贝叶斯推断、吸收马尔可夫链与最优停时理论的杭州麻将 **V8** 求解器。CPU（FP64 Go）与 CUDA（FP32 Warp）共享完全一致的数学模型与校准常量。

## 1. 杭州麻将精确规则建模（`tiles.go` / `suit_dp.go` / `rules.go`）

- **牌面与财神**：共 136 张牌（34 种 × 4 张），编码 `0..8` 为万（`1w..9w`）、`9..17` 为饼（`1b..9b`）、`18..26` 为条（`1t..9t`）、`27..32` 为东南西北中发、`33` 为 **白板（`TileBai`）**，固定为全能财神（Joker）。
- **死墙与副露上限**：牌墙最后 `20` 张为死墙（`DeadWallTiles = 20`），剩余活墙 `LiveWall = max(0, WallRemaining - 20)`；每人至多 `2` 次吃牌（`MaxChiMelds = 2`），且仅自摸和牌（无点炮胡，无抢杠胡）。
- **和牌与番数体系**：
  - **平胡 / 爆头**：摸牌前若手牌含至少 1 张白板且其余牌可配成 `4 - openMelds` 组面子（剩余 1 张白板单吊将牌），称为 **爆头（Baotou）**，下巡摸任意牌必自摸且番数 `×2`。
  - **七对（Qidui）**：门清（`openMelds == 0`）下 7 对成和，基础番 `2`，每组暗四张（豪华）额外翻倍（`2^(1 + quads)`）；若摸牌前已构成七对爆头，再 `×2`。
  - **财飘（Piao）与抓打圈（CatchPlay）**：处于爆头态时打出白板且打出后仍维持爆头态即构成财飘，连庄/连杠飘计数 `ChainCount` 每次使番数 `×2`（`1 << ChainCount`），并触发 **抓打圈**——其他三家在下一轮被强制摸切且禁止吃碰明杠补杠（仅允许暗杠与自摸和牌）。
  - **四白板**：手牌白板数 + 本次连飘白板数 `== 4` 时番数再 `×2`。
  - **有财必考（`YouCaiBiKao`）**：开启该规则变体时，持有白板的普通非七对和牌必须满足爆头或杠开/飘链条件（`j == 0 || stdBaotou || chainCount > 0`）。
- **非对称零和结算**：
  - 庄家自摸：庄家得 `+24 × base × fan`，三家闲家各付 `-8 × base × fan`。
  - 闲家自摸：和牌闲家得 `+10 × base × fan`，庄家付 `-8 × base × fan`，其余两家闲家各付 `-1 × base × fan`。
  - 庄家连庄/下庄：谁胡谁坐庄（流局时原庄连庄）。

## 2. $O(1)$ 精确花色/字牌向听 DP（`suit_dp.go`）

- 预先通过离线状态机枚举全部 $5^9 = 1,953,125$ 种单花色牌型与 $5^6 = 15,625$ 种风箭字牌牌型（不含白板），计算每个键在凑齐 $k \in \{0..4\}$ 组面子时所需的最小缺牌数 `D0[k]`（无将）与 `D1[k]`（含 1 组将牌），紧缩编码至单个 `uint64`（10 个 5-bit 字段）。
- 对 4 个花色（万、饼、条、字）预计算两两卷积与补集卷积 `HandSuitCtx` 后，试探“摸入 1 张牌”或“打出 1 张牌”的完整 4 分支向听评估（`StdShanten`、`StdBTShanten`、`QiduiShanten`、`QiduiBTShan` 及爆头标记）均可在 $O(1)$ 时间内完成，无递归回溯。

## 3. 贝叶斯牌墙后验与竞争风险信念（`belief.go`）

`BuildBelief(v *GameView) TableBelief` 严格仅使用单席位公开与私有信息构建状态后验：

1. **白板牌墙存活后验**：假设对手绝不主动弃打非飘白板，设剩余牌墙总数为 $W$，对手暗牌与河牌总数为 $N_{\text{seen}} = N_{\text{hand}} + N_{\text{disc}}$，则每张未见白板仍在牌墙中的后验概率与期望对手持白板数为：
   $$q_{\text{bai}} = \frac{W}{W + N_{\text{seen}}}, \quad \mathbb{E}[J_{\text{opp}}] = \text{Rem}[\text{白}] \cdot (1 - q_{\text{bai}})$$
   普通牌结合巡目进度与对手河牌特征微调后归一化得到摸牌概率分布 `WallProb[34]`。
2. **有序竞争风险（Ordered Competing Risks）**：按出牌顺序 $o = (\text{Seat}+1)\bmod 4, (\text{Seat}+2)\bmod 4, (\text{Seat}+3)\bmod 4$ 累乘对手摸牌自摸风险率 $\lambda_o$ 与期望损失 $L_o$：
   $$\text{OppLossTurn} = \sum_{k=1}^{3} \left(\prod_{j<k}(1 - \lambda_{o_j})\right)\lambda_{o_k} L_{o_k}, \quad \text{SurvTurn} = \prod_{k=1}^{3}(1 - \lambda_{o_k})$$
   对手进度综合河牌数、副露数与期望持财数 $z_o = d_o + 2.75 m_o + 1.1 \bar{J}_{\text{opp}}$，经 Logistic 曲线（中心 `liveHazProgShift = 10.2`，温度 `2.7`）映射为听牌概率，并区分 3 副露下界、4 副露单吊与活跃财飘（$\lambda_o = 0.85$）。
3. **抓打圈动态冻结折扣与 D1 修正**：
   - 己方发起财飘后，对手进入抓打圈，其风险率按 $\lambda_o^{\text{frozen}} = \lambda_o \cdot \text{clamp}(0.68 + 0.32 \cdot 0.65 \cdot p_{\text{tenpai}}, 0.68, 0.94)$ 动态折减。
   - **D1 修正（`oppFrozenFanDelta`）**：在普通非抓打圈对局中移除历史杠牌附加番数税（不再对对手过往开杠叠加 `1 + 0.45 g` 惩罚），同时将差值保存在 `oppFrozenFanDelta[s]` 中并在预测己方抓打圈成本时还原，兼顾攻守平衡与财飘风控。
4. **公河花色活跃度与喂牌防守（`FeedingPenaltyDynamic`）**：对每张候选弃牌 $d$，采用精确超几何分布计算他家碰/明杠概率，以及下家两张搭子吃牌概率，结合对手河牌零均值花色权重 `OppSuitWeight`、对手副露热情度与己方攻守倍率 `selfDefMult`（听牌/多财降防 `0.85`，无财高向听随巡目升防 `1.0 + 1.8·prog`，非庄家面对庄家压迫升防 `1.35`）。
5. **末盘落后风险调节（`RiskScale`）**：仅保留末两圈大幅落后时的风险偏好提升（`1.25` / `1.12`），禁用单桌领先时的保守降险，使长期局均得分与 ELO 最优。

## 4. 贝尔曼动态规划与最优停时求解器（`solver.go`）

### 4.1 统一基础价值函数 `V0(H13, w)`
- **爆头态**：内层循环使用 $O(1)$ 闭式近似 `evalBaotouFast`（含四白板与财飘增量估计），顶层与精确路径使用深度 2 递归最优停时 `evalBaotou13`（逐张枚举 34 种摸牌、零风险暗杠爆头及带物理白板库存扣减 `rem - usedBai` 的连飘决策）。
- **0 向听（普通听牌）**：求解有限牌墙 $T = \lfloor \text{LiveWall}/4 \rfloor$ 巡精确吸收马尔可夫链 `evalTenpai13`：
  - 最后一巡严格限制为立即自摸收益（禁止用最后一巡换听）。
  - **S2（副露转爆头）**：有财且 1 步入爆头时，计入碰/吃他家弃牌直接转爆头的期望收益（缩放系数 `0.65`）。
  - **S6（窄听换听）**：纯和牌率 `< 9.5%` 且剩余巡数 $T \ge 3$ 时，精确展开 1 步摸牌换听，将显著优于当前静听的分支并入退出概率。
- **$s \ge 1$ 向听（`evalAnalyticalV0`）**：对 **普通平胡（Std）、普通爆头（Std-BT）、七对（Qidui）、七对爆头（Qidui-BT）** 4 条路径分别求解有限巡线性吸收马尔可夫链 `solveLinearChain`（首步转移率由 `measureBranchAcceptance` 精确统计有效进张与副露加成；有财时对七对后续速率施加 `0.65` 校准；若最优与次优分支差距 `< 10`，附加至多 `8%` 的双轨选择权奖励）。

### 4.2 Depth-1 贝尔曼算子 `V1 = T(V0)` 与 V8 核心升级
- **`evalV1`（支持至 3 向听）**：对所有未见有效进张展开 1 步摸牌—最优弃牌备份，并针对非七对主导的 1–2 向听手牌加入 **S1** 碰/吃转移期望（`v1MeldScale = 0.55`）。
- **A1 分支改进判定（`branchGain`）**：摸牌循环中不仅接受 `MinShanten` 下降，还接受任意目标分支（`StdShanten`、`StdBTShanten` 或门清 `QiduiBTShan`）的严格进步，避免在跨分支重构手牌时过早剪枝。S1 副露循环则维持更严格的向听/爆头改进门槛，防止过度副露。
- **无损剪枝（`PruneDominatedV1`）**：若某张候选弃牌在所有 4 条分支上的向听数均严格劣于其他合法弃牌，则跳过 `evalV1` 直接用 `evalV0` 估值。

### 4.3 Depth-2 贝尔曼收缩 `V2 = T(V1)`
在非七对主导的 2 向听局面下，对 `V1` 估值落入最优值 `1.5 × BaseScore` 范围内的前 `k ≤ 3` 张接近弃牌，运行精确 2 步贝尔曼收缩 `evalExactV2Sh2`：每个摸牌/副露子节点通过带相对容差 `2^-20` 的 `betterV0Child` 选出 `V0` 最优弃牌，再递归调用 `evalV1` 消除 1 步前瞻视野偏差。

### 4.4 响应窗口（碰 / 明杠 / 吃）与 W3 / E 特性
- **深度对齐的 Pass 续值（`evalImmediateDraw` + V8 E）**：Pass 需先承受期间对手摸牌风险，再进入己方即时摸牌算子 $T_{\text{draw}}$。V8 **E 特性** 对 2 向听 Pass 状态及 3→2 摸牌转移调用完整 `evalV1`（而非浅层 `evalV1Core`），使 Pass 与 2 向听副露后状态处于同一贝尔曼深度。
- **副露后杠前瞻（V8 W3）**：在碰/吃响应窗口中，若副露后可直接开暗杠或对既有碰牌补杠（排除刚形成的同牌碰）进入听牌或爆头，则在**同一母信念 `TableBelief`** 下调用 `responsePostMeldGang`（`readyOnly = true`）评估该收益，并与普通副露弃牌取最大值。在线对战中通过 `DecideWithPengEvidence` 校验牌河弃牌来源证据后才启用该路径。
- **调用门槛与明杠约束**：碰牌/明杠要求净超额收益 `> 0.15`；吃牌要求净超额收益 `> 0.20`（按合法吃牌组合顺序逐项比较，且第 2 次吃牌且副露后仍 `≥ 2` 向听时附加 `0.5 × BaseScore` 吃牌配额惩罚）；明杠仅允许杠后立听或爆头且不破坏门清低向听七对。
- **财飘平滑安全边际**：当可立即自摸和牌但同时存在合法财飘时，要求财飘 EV 超出立即和牌效用达到平滑边际：基础 `1.04`，活墙 `< 28` 线性增至 `1.16`，当前已达 `≥ 8` 番额外 `+0.14`，末盘大幅落后（`RiskScale > 1.1`）下调至 `0.99`。

## 5. V8 固定校准常量表

以下常量在 [belief.go](file:///C:/Users/jhseng/.gemini/antigravity/worktrees/hachimitsu-mahjong/refactor_version_zero_one/internal/mathai/belief.go)、[solver.go](file:///C:/Users/jhseng/.gemini/antigravity/worktrees/hachimitsu-mahjong/refactor_version_zero_one/internal/mathai/solver.go) 与 [kernel.cu](file:///C:/Users/jhseng/.gemini/antigravity/worktrees/hachimitsu-mahjong/refactor_version_zero_one/internal/mathai/gpubench/kernel.cu) 中保持逐位一致：

| 常量 | 数值 | 作用 |
|---|---:|---|
| `piaoBaseMargin` / `piaoLateMargin` / `piaoTrailMargin` | `1.04` / `1.16` / `0.99` | 财飘相对立即自摸的平滑边际（基础 / 晚巡 / 末盘落后） |
| `piaoFan8Tax` | `0.14` | 当前自摸已达 ≥8 番时的额外财飘保守边际 |
| `frozenHazardRatio` | `0.68` | 己方抓打圈内对手风险率的基础冻结系数 |
| `dealerKeepBonusBase` | `3.5` | 连庄 / 抢庄延续价值基数（乘以底分与残余圈数权重） |
| `oppFanBase` / `oppFanPerJoker` | `1.25` / `0.65` | 对手基础期望番数与单张期望持财增番 |
| `liveHazProgShift` | `10.2` | 对手听牌 Logistic 曲线中心偏移 |
| `riverSuitFeedWeight` | `0.35` | 河牌零均值花色活跃度在喂牌惩罚中的权重 |
| `feedPengScale` / `feedChiScale` | `0.014` / `0.009` | 喂牌超几何碰/吃风险缩放系数 |
| `pengCallMargin` / `chiCallMargin` | `0.15` / `0.20` | 碰/明杠与吃牌的最小净 EV 优势门槛 |
| `v1MeldScale` | `0.55` | `V1` / `V2` 内层 S1 副露转移概率缩放系数 |
| `defenseFeedScale` | `1.8` | 无财高向听手牌随巡目增长的防御倍率系数 |
| `tenpaiMeldBTScale` | `0.65` | 0 向听 S2 碰/吃直转爆头的转移概率缩放系数 |
| `qiduiRateScale` | `0.65` | 有财（`J ≥ 1`）时七对 / 七对爆头后续进张速率校准系数 |

## 6. CUDA Warp 映射与离线 RL 集成

- **Warp 协同并行**：`eval_views_kernel` 与 `sim_matches_kernel` 以 32 线程 Warp 承担单个决策/单场对局。线程 0 负责串行构建 `TableBelief`、`HandSuitCtx` 及有效牌列表，全 Warp 32 通道并行展开 `evalV1_warp`、`evalV1Core_warp`、`evalExactV2Sh2_warp`、`evalTenpai13_full_warp`、`evalBaotou13_d2_warp`、`evalImmediateDraw_warp` 与 `evalGangEV_warp`，通过 `__shfl_down_sync` 完成无共享内存归约。
- **精度与性能指标**（RTX 5080 `sm_120`，`--maxrregcount=96`）：
  - `sim_matches_kernel`：`96 regs`、`3064 B` shared memory、`0 B` local memory、`maxThr=640`。
  - `eval_views_kernel`：`96 regs`、`1840 B` shared memory、`0 B` local memory、`maxThr=640`。
  - CPU（FP64）与 GPU（FP32）在 1,559 帧验证集上动作一致率 **99.62%**（1,553/1,559），其余 6 帧均为完全对称平局（精确 FP64 $|\Delta\text{EV}| \le 8.9\times 10^{-16}$）。
- **离线 RL 接入建议**：
  - 行为克隆 / 模仿学习：通过 `mathai.Simulator` 或线上 `--replay-dir` 提取 `GameView`，批量转换为 `gpubench.GpuView` 后调用 `Engine.EvalViews` 获取高吞吐 V8 教师动作。
  - 策略评测：在 Go 中实现 `mathai.Player` 接口接入 `Simulator.PlayMatch`，即可使用与 `mathbench` 一致的同牌山 2v2 镜像复式与 10 桌赛室置信区间评估新策略。
