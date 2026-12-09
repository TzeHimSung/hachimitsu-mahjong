# 系统架构（`v0.1.0`）

## 1. 模块与包依赖图

整个仓库严格遵循零第三方 Go 依赖设计，核心由 **在线对战运行时** 与 **离线仿真 / RL 引擎** 两条主链路共享纯数学 `internal/mathai` 核心构成：

```mermaid
flowchart TD
    HCLI["cmd/hachimitsu (在线对战与报告 CLI)"]
    MCLI["cmd/mathbench (离线 CPU/CUDA 仿真 CLI)"]
    VER["internal/version (0.1.0)"]
    BOT["internal/bot (房间调度 / 读闸 / V8 适配器)"]
    PLAT["internal/platform (HTTP/2 客户端 / SSE 流)"]
    RC["internal/routecheck (env/direct 路由对比)"]
    TIM["internal/timing (JSONL 轨迹记录器)"]
    TR["internal/timingreport (时延与窗口预算报告)"]
    MATH["internal/mathai (V8 规则 / DP / 信念 / 求解器 / CPU 模拟器)"]
    GPU["internal/mathai/gpubench (CUDA Warp 引擎 / 10 桌统计)"]

    HCLI --> VER
    HCLI --> BOT
    HCLI --> PLAT
    HCLI --> RC
    HCLI --> TIM
    HCLI --> TR

    MCLI --> VER
    MCLI --> MATH
    MCLI --> GPU

    BOT --> PLAT
    BOT --> MATH
    BOT --> TIM

    PLAT --> VER
    PLAT --> TIM
    RC --> PLAT
    TR --> TIM
    GPU --> MATH
```

## 2. 在线对战运行时架构（`internal/bot` + `internal/platform`）

### 2.1 连接管理与传输层（`internal/platform`）
- **单玩家连接池**：`platform.NewRoutedClient(baseURL, token, route)` 绑定固定路由策略（`env` 遵循系统代理环境变量，`direct` 直连），启用 HTTP/2 多路复用（最大 64 并发连接）、显式 `gzip` 解码与 `User-Agent` / `X-Majiang-Client: hachimitsu-go/0.1.0`。
- **安全与幂等边界**：所有 `POST` 动作禁用 `req.GetBody`，防止 `net/http` 在 HTTP/2 传输层静默重放非幂等出牌请求；`APIError` 严格过滤上游错误码，绝不泄漏 Token、URL 或响应体。
- **条件状态读取（ETag）**：`StateConditional` 为每张牌桌维护独立 `snapshotCache`，通过 `If-None-Match` 换取 `HTTP 304 Not Modified`，减少状态拉取带宽并校验响应单调性。

### 2.2 并发牌桌调度与四级优先级读闸（`readGate` + `pollPlan`）
单房间（如 10 桌并发比赛）内所有牌桌共享一个由 `Runner` 持有的限速读闸（`readGate`），以固定间隔 `readPace = 70ms`（约 14.29 req/s）发放 `/state` 读许可，安全低于平台 15–16 req/s 滑动限流阈值，并在单次 RTT ≥ 135ms 时施加自适应慢包退避（`holdReadPace`），收到 `429` 时全局共享冷却（`coolReads`）。

读请求按四级优先级队列与防饿死老化（Aging）规则仲裁：

| 优先级 | 名称 | 适用触发源 | 老化晋升规则 |
|---:|---|---|---|
| `0` | `readResponse` | 1s 响应窗口（`phase_probe`、`phase_retry`、`chi_recheck`、摸牌态后的新弃牌 `sse`） | 最高实时优先级 |
| `1` | `readUrgent` | `startup`、`resync`、`reconnect`、普通 `sse`、增量 `state.delta` | 等待 ≥ 450ms 晋升至 `0` |
| `2` | `readBackground` | 常规看门狗 `timer` 轮询 | 等待 ≥ 450ms 晋升至 `1`，≥ 850ms 晋升至 `0` |
| `3` | `readFinal` | 终局结算分数抓取（`final_snapshot`） | 永不抢占活跃牌桌 |

每张牌桌独立运行两个协程：
1. **SSE 通知读取器（`notices`）**：监听 `/notify` 流，记录服务端水位 `seq`，自动过滤已覆盖或过期的冗余水位（`sse.stale`），仅将新水位或断线重连帧（`reconnect`）投递至无锁/轻量互斥 `inbox`。
2. **单桌状态机（`play`）**：结合 SSE 水位与本地单调时钟 `pollPlan` 调度读状态：
   - **自适应看门狗**：SSE 健康且处于非己方动作态（`settled`、他家摸牌、已响应过的碰/吃窗）时自动放宽看门狗至 `1.05s–2.5s`；SSE 异常时退回 `220ms`。
   - **窗口边界探测（`phase_probe` / `chi_recheck`）**：观测到精确 `+1` 河牌增长进入 `response_peng` 时，按房间 `PengTimeoutSec` 预约 `phase_probe`；若己方在碰窗提交 `pass` 且手牌满足上家可吃条件，则由 `chiWindow` 预约一次精准 `chi_recheck`，在不浪费配额的前提下捕获紧随其后的 `response_chi` 窗口。
   - **状态一致性防线**：校验 `round`、`seq`、`seat` 单调性，拦截回退/错位/不完整的 `response_chi` 快照；遇到 `409 INVALID_ACTION` 时记录同窗拒绝历史并降级至 `safeFallback`（保底合法动作），绝不陷入死循环。

### 2.3 房间生命周期、两阶段排空与复盘归档
- **两阶段 `Ctrl+C` 排空（`RequestDrain`）**：首次中断仅取消后续新房间准入（`admissionContext`），允许已入局的房间完成全部牌桌、ELO 结算校验与复盘归档；第二次中断取消主 `ctx` 立即退出（返回码 `130`）。
- **目标 ELO 控制（`internal/bot/elo.go`）**：启用 `--target-elo` 时，开局前预检 `/api/me` 的 `rating` 与 `games_played`；每完成一房后轮询直至 `games_played` 递增确认结算，若达到目标分值或结算超时未确认则安全停止匹配。
- **自动复盘归档（`internal/bot/replay_archive.go`）**：房间结束后在宽限窗口内以约 2 req/s 节奏下载所有已完局牌桌的完整事件日志至 `--replay-dir`，文件名与格式直接兼容 `hachimitsu timing-report --replay-dir`。

## 3. 离线仿真与强化学习支撑架构（`internal/mathai` + `gpubench`）

为支撑后续离线强化学习（行为克隆、价值函数蒸馏、离线策略评估与自博弈数据生成），重构保留并固化了以下分层接口：

1. **确定性规则与环境核（`internal/mathai`）**：
   - `tiles.go` / `suit_dp.go` / `rules.go`：34 种牌编码（`0..33`，`33 = 白板`）、精确 1,953,125 项花色表 + 15,625 项字牌表（支持 `ExportPackedSuitTable` / `ExportPackedHonorTable` 导出 64-bit 紧缩表供 GPU 或外部特征管道复用）、完整和牌 / 爆头 / 财飘 / 合法副露规则判定。
   - `belief.go` / `solver.go` / `adapter.go`：无状态的 `GameView` 输入（仅含单席位合法可见信息，零偷看对手暗牌）与纯 V8 `MathSolver` 决策接口（`Decide` 与线上证据校验版 `DecideWithPengEvidence`）。
   - `sim.go` / `baselines.go`：精确 4 人 8 圈（可配置 `RuleConfig`）确定性模拟器 `Simulator`（PCG64 DXSM 洗牌，与 GPU 端完全同构），以及 `MathPlayer`、`GreedyShantenBot`、`TsumogiriBot` 与 `PairwiseEloDiff` 评估工具。
2. **CUDA Warp 批量推理与自博弈引擎（`internal/mathai/gpubench`）**：
   - **L2 常驻 DP 表**：初始化时一次性将 15.75 MB 紧缩花色/字牌查找表上传至 GPU 显存，常驻 RTX L2 缓存，单次向听评估仅需 4 次只读 `__ldg` 查表。
   - **1 Warp = 1 决策 / 1 局**：`eval_views_kernel` 与 `sim_matches_kernel` 以 32 线程 Warp 为单位协同并行展开 34 种摸牌与副露备份，彻底消除不同牌局之间的 Warp 分化（`local=0B`，`regs=96`）。
   - **离线 RL 关键 API**：
     - `Engine.EvalViews(views []GpuView) ([]GpuAction, error)`：对任意批量离线状态 `GameView`（经 `ViewToGPU` 序列化）在 GPU 上并行计算 V8 教师动作标签。
     - `Engine.RunSelfPlay(...)`：4×V8 高吞吐自博弈（`mode=0`），用于行为指纹基线与大样本分布采样。
     - `Engine.Run2v2Duplicate(...)`：同牌山镜像 2v2 复式对局（`mode=1`，支持 `PolicyV8` / `PolicyTsumogiri`），内置 10 桌独立赛室聚合器 `RoomAccumulator`（输出 `RoomDiff`、`RoomPairW`、`RoomRankPairW` 及 95% Student-$t$ 置信区间）。
   - **跨 ABI 安全**：Go `types.go` 与 CUDA `kernel.cu` 均内置编译期结构体字节大小断言（`GpuRuleConfig=16B`、`GpuMeld=8B`、`GpuView=412B`、`GpuAction=16B`、`GpuMatchOut=488B`）。
