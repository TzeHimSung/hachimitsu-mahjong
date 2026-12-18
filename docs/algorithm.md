# 算法设计规格：纯数学 V8 与离线强化学习（`v0.2.0`）

本仓库包含两代互补的杭州麻将决策核心：
1. **纯数学 V8 求解器（`internal/mathai`）**：冻结的零权重贝尔曼动态规划与最优停时参考核心，同时担任离线 RL Stage-1 蒸馏教师与精确规则底座。
2. **离线强化学习策略（`internal/rlfeat` + `rl/` + `internal/rlinfer`）**：端到端神经网络策略（当前线上冠军 **`RL v5.1`**），在保持毫秒级推理延迟的同时突破强规则启发式的对手博弈上限。

---

## 第一部分：杭州麻将精确规则与纯数学 V8 求解器（`internal/mathai`）

CPU（FP64 Go）与 CUDA（FP32 Warp）共享完全一致的数学模型与校准常量。

### 1. 杭州麻将精确规则建模（`tiles.go` / `suit_dp.go` / `rules.go`）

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

### 2. $O(1)$ 精确花色/字牌向听 DP（`suit_dp.go`）

- 预先通过离线状态机枚举全部 $5^9 = 1,953,125$ 种单花色牌型与 $5^6 = 15,625$ 种风箭字牌牌型（不含白板），计算每个键在凑齐 $k \in \{0..4\}$ 组面子时所需的最小缺牌数 `D0[k]`（无将）与 `D1[k]`（含 1 组将牌），紧缩编码至单个 `uint64`（10 个 5-bit 字段）。
- 对 4 个花色（万、饼、条、字）预计算两两卷积与补集卷积 `HandSuitCtx` 后，试探“摸入 1 张牌”或“打出 1 张牌”的完整 4 分支向听评估（`StdShanten`、`StdBTShanten`、`QiduiShanten`、`QiduiBTShan` 及爆头标记）均可在 $O(1)$ 时间内完成，无递归回溯。

### 3. 贝叶斯牌墙后验与竞争风险信念（`belief.go`）

`BuildBelief(v *GameView) TableBelief` 严格仅使用单席位公开与私有信息构建状态后验：

1. **白板牌墙存活后验**：假设对手绝不主动弃打非飘白板，设剩余牌墙总数为 $W$，对手暗牌与河牌总数为 $N_{\text{seen}} = N_{\text{hand}} + N_{\text{disc}}$，则每张未见白板仍在牌墙中的后验概率与期望对手持白板数为：
   $$q_{\text{bai}} = \frac{W}{W + N_{\text{seen}}}, \quad \mathbb{E}[J_{\text{opp}}] = \text{Rem}[\text{白}] \cdot (1 - q_{\text{bai}})$$
   普通牌结合巡目进度与对手河牌特征微调后归一化得到摸牌概率分布 `WallProb[34]`。
2. **有序竞争风险（Ordered Competing Risks）**：按出牌顺序 $o = (\text{Seat}+1)\bmod 4, (\text{Seat}+2)\bmod 4, (\text{Seat}+3)\bmod 4$ 累乘对手摸牌自摸风险率 $\lambda_o$ 与期望损失 $L_o$：
   $$\text{OppLossTurn} = \sum_{k=1}^{3} \left(\prod_{j<k}(1 - \lambda_{o_j})\right)\lambda_{o_k} L_{o_k}, \quad \text{SurvTurn} = \prod_{k=1}^{3}(1 - \lambda_{o_k})$$
   对手进度综合河牌数、副露数与期望持财数 $z_o = d_o + 2.75 m_o + 1.1 \bar{J}_{\text{opp}}$，经 Logistic 曲线（中心 `liveHazProgShift = 10.2`，温度 `2.7`）映射为听牌概率，并区分 3 副露下界、4 副露单吊与活跃财飘（$\lambda_o = 0.85$）。
3. **抓打圈动态冻结折扣与 D1 修正**：
   - 己方发起财飘后，对手进入抓打圈，其风险率按 $\lambda_o^{\text{frozen}} = \lambda_o \cdot \text{clamp}(0.68 + 0.32 \cdot 0.65 \cdot p_{\text{tenpai}}, 0.68, 0.94)$ 动态折减。
   - **D1 修正（`oppFrozenFanDelta`）**：在普通非抓打圈对局中移除历史杠牌附加番数税，同时将差值保存在 `oppFrozenFanDelta[s]` 中并在预测己方抓打圈成本时还原。
4. **公河花色活跃度与喂牌防守（`FeedingPenaltyDynamic`）**：对每张候选弃牌 $d$，采用超几何分布计算他家碰/明杠概率与下家吃牌概率，结合对手河牌零均值花色权重与己方攻守倍率 `selfDefMult`。
5. **末盘落后风险调节（`RiskScale`）**：仅保留末两圈大幅落后时的风险偏好提升（`1.25` / `1.12`），禁用领先时的保守降险。

### 4. 贝尔曼动态规划与最优停时求解器（`solver.go`）

- **统一基础价值函数 `V0(H13, w)`**：爆头态用 $O(1)$ 闭式近似 `evalBaotouFast` 与深度 2 递归最优停时 `evalBaotou13`；0 向听用有限巡吸收马尔可夫链 `evalTenpai13`（含 S2 副露转爆头与 S6 窄听换听）；$s \ge 1$ 向听对 Std / Std-BT / Qidui / Qidui-BT 四分支分别求解线性吸收马尔可夫链。
- **Depth-1 `V1 = T(V0)` 与 Depth-2 `V2 = T(V1)`**：支持至 3 向听的 1 步摸牌/副露备份（含 A1 分支改进判定与无损剪枝 `PruneDominatedV1`）；对非七对主导的 2 向听接近弃牌运行精确 2 步收缩 `evalExactV2Sh2`。
- **响应窗口与 W3 / E 特性**：深度对齐 Pass 续值（V8 E），支持同信念副露后杠前瞻（V8 W3），碰/明杠门槛 `0.15`、吃牌门槛 `0.20`，财飘采用平滑安全边际（基础 `1.04`、晚巡 `1.16`、8 番税 `+0.14`、末盘落后 `0.99`）。

### 5. V8 固定校准常量表

以下常量在 [belief.go](../internal/mathai/belief.go)、[solver.go](../internal/mathai/solver.go) 与 [kernel.cu](../internal/mathai/gpubench/kernel.cu) 中保持逐位一致：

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

### 6. CUDA Warp 映射指标

- `sim_matches_kernel`：`96 regs`、`3064 B` shared memory、`0 B` local memory、`maxThr=640`（RTX 5080 `sm_120`）。
- `eval_views_kernel`：`96 regs`、`1840 B` shared memory、`0 B` local memory、`maxThr=640`。
- CPU（FP64）与 GPU（FP32）在 1,559 帧验证集上动作一致率 **99.62%**（1,553/1,559），其余 6 帧均为精确平局（$|\Delta\text{EV}| \le 8.9\times 10^{-16}$）。

---

## 第二部分：离线强化学习算法（`RL v1 → v5.1`）

### 7. 特征与动作空间演进（`internal/rlfeat`）

| Schema | `tile` 维度 | `seq` 维度 | `glob` 维度 | 动作数 | 关键增量特征 |
|---|---:|---:|---:|---:|---|
| `v1` | `72 × 34` | `4 × 24` | `96` | `74` | 手牌、副露、河牌、可见余张、4 分支向听与基础进张、场况全局 |
| `v2` | `80 × 34` | `4 × 24` | `96` | `74` | 追加 8 通道精细进张与暗杠/补杠保护信号 |
| **`v3`（生产）** | **`96 × 34`** | **`4 × 24`** | **`152`** | **`74`** | 追加 16 通道未截断相对进张/自摸杠特征 + 56 维摸牌对比与响应动作条件化全局特征 |

- **74 维离散动作空间**：`0..33`（弃牌）、`34`（自摸胡）、`35`（过）、`36`（碰）、`37..39`（吃低/中/高）、`40`（明杠）、`41..73`（暗杠/补杠 `0..32`，白板不可杠）。
- **隐藏信息严格隔离**：所有特征编码均基于 `PublicView()`（对手暗杠 `MeldAnGang` 牌面置为不可见），训练与线上推理信息集完全一致。

### 8. 网络结构（`rl/model.py`）

- **`HangzhouActor`（约 4.5M 参数，部署至 ONNX）**：
  - **Per-Seat River Encoder**：对四家最近 24 张时序弃牌独立编码并拼接上下文。
  - **Suit-Aware Conv1d Stem + 6 层 FiLM 残差块**：对万/饼/条（3×9）使用花色隔离 1D 卷积避免跨花色串扰，字牌（7）独立通道投影，全局上下文通过 FiLM（Scale/Shift）调制每层残差。
  - **2 层 4-Head Tile Self-Attention**：在 34 种牌维度上进行全局注意力交互（捕捉跨花色七对、复合搭子与牌河关联）。
  - **双头策略输出 + Schema v3 零初始化残差适配**：
    - `tile_head` + `tile_shortcut`：牌面等变输出弃牌 `34` 与自摸杠 `33` logits；
    - `resp_head` + `resp_shortcut`：融合全局池化、焦点牌嵌入（当前摸牌或待响应弃牌）与上下文，输出 `7` 个响应动作 logits；
    - `stem_v3` / `ctx_v3` 偏置无关适配器在 ONNX 导出时经 `fold_adapters_()` 代数折叠回主干权重，线上推理零额外 FLOPs；
    - 训练期附加对手听牌/爆头/持财/暗牌辅助预测头（`aux_opp_state` / `aux_opp_tiles`），导出 ONNX 时自动剥离。
- **`OracleCritic`（约 2.0M 参数，仅训练期使用）**：
  - 采用**非对称特权信息**（输入拼接 `o_tile[16, 34]` 与 `o_glob[24]`，直视三家暗牌与真实牌墙），大幅降低 PPO 优势估计方差。
  - 输出 **HL-Gauss SymLog 101-bin 分布价值头**（`round_head` 与 `match_head`，支持按庄/闲分头 `role_conditioned`），在线性空间解码无偏期望价值，适配杭州麻将厚尾番数分布。

### 9. 两阶段离线训练与迭代演进

1. **Stage-1：V8 软 EV 蒸馏与 Critic 预训练（`rl/train_distill.py`）**
   - 由 `cmd/rldata -mode generate` 采集 V8 在多风格混桌与轻微 Boltzmann 探索下的对局状态与全合法动作软 EV 差值（`EVDiffCenti`），训练 `HangzhouActor` 快速逼近并平滑 V8 策略，同时完成 `OracleCritic` 与辅助信念头预热。
2. **实盘对手行为克隆（`rl/train_live_bc.py` & `rl/train_live_v6_bc.py`）**
   - 基于 `cmd/rldata -mode export-replays` 从归档实盘牌谱按 SHA256 时代分层与 UID 隔离导出真实高段对手数据。
   - **LiveV5**：独立训练 5 类风格专家（`ajin`、`fan`、`control`、`youmiya`、`field`）。
   - **LiveV6（`rl/live_v6_model.py`）**：单个 Schema `v3` 主干 + `(spec_id, era_id)` 可折叠低秩偏置适配器，支持一次 GPU 前向同时推理全部实盘风格对手，并可无损折叠为任意单个标准 `.onnx`。
3. **Stage-2：完整 8 圈联盟非对称 PPO（`rl/train_ppo.py`）**
   - `-complete-match` 完整 8 圈无截断采样 + 精确 8 圈联结回报（Exact 8-Round Linked Return），保留连庄/下庄跨小局延续价值。
   - 联盟混合对局（`League v1 → v5 → v6`）：将候选策略与冻结历代冠军、V8 蒸馏学生、实盘风格 BC 对手及确定性偏置对手混合配桌，防止自博弈过拟合。
   - **RL v5.1 双教师前向 KL 路由（`rl/v5_routing.py` + `rl/v51_dual_init.py`）**：按局面类型（早巡高向听效率弃牌、胡/飘、非听补杠、暗杠、庄家防守等）路由选择性 KL 锚定，在保留高段攻防纪律的同时修正早巡效率与副露失衡，最终成为当前线上部署冠军 **`RL v5.1`**。
4. **RL v6 后续探索与收官结论**
   - 在 `RL v5.1` 基础上进一步开展了受控消融研究，保留了通用高复用基建（`cmd/gpueval` 10 桌 GPU 复式评测、分桶 CUDA Graph、`LiveV6` 共享对手库、8 圈联结回报与 `mathbench` 暗杠遮蔽/席位洗牌）。
   - 同时对 Schema `v4-lite`（112ch/192g）、1-step CRN 响应残差、显式对手信念模块（M3）与在线 Belief-PIMC 搜索进行了严格配对验证——上述实验均未稳定超越 `RL v5.1`（或在大样本复式门禁下证伪），相关一次性实验代码已从仓库清理，线上策略锁定为 **`RL v5.1`（Schema `v3`）**。
