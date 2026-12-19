# 系统架构（`v0.2.0`）

## 1. 模块与包依赖图

整个 Go 代码库保持**零第三方外部依赖**，由三条核心链路构成并共享冻结的 `internal/mathai` 规则与求解核心：

1. **在线对战运行时**（`cmd/hachimitsu` → `internal/bot` + `internal/platform` + `internal/rlinfer` / `internal/mathai`）
2. **离线仿真与基准评测**（`cmd/mathbench` / `cmd/gpueval` → `internal/mathai` + `internal/rlinfer` + `internal/rlenv` + `internal/benchpreset`）
3. **离线强化学习数据与训练桥**（`cmd/rldata` / `cmd/rlenv` ↔ `internal/rlshm` ↔ `rl/*.py`）

```mermaid
flowchart TD
    HCLI["cmd/hachimitsu (在线对战 / timing-report)"]
    MCLI["cmd/mathbench (CPU/CUDA/SYCL 仿真与 ONNX 评测)"]
    DCLI["cmd/rldata (数据生成 / 牌谱导出 / SHM 分片)"]
    ECLI["cmd/rlenv (PPO 向量化环境服务端)"]
    GCLI["cmd/gpueval (GPU 10 桌复式评测服务端)"]
    PY["rl/*.py (PyTorch CUDA/XPU 训练 / ONNX 导出)"]

    VER["internal/version (0.2.0)"]
    BOT["internal/bot (调度 / 读闸 / math & rl 策略)"]
    PLAT["internal/platform (HTTP/2 / SSE)"]
    RC["internal/routecheck"]
    TIM["internal/timing"]
    TR["internal/timingreport"]

    MATH["internal/mathai (冻结 V8 核心与模拟器)"]
    GPU["internal/mathai/gpubench (CUDA / Intel SYCL 引擎)"]
    FEAT["internal/rlfeat (Schema v3 特征编码)"]
    INF["internal/rlinfer (跨平台动态 ORT: CPU / OpenVINO GPU / CUDA)"]
    RDAT["internal/rldata (RawFrame / 牌谱分析与导出)"]
    RENV["internal/rlenv (MatchEnv / VecEnv League)"]
    SHM["internal/rlshm (跨平台共享内存: Win32 / POSIX /dev/shm)"]
    BP["internal/benchpreset (V8 偏置风格对手)"]

    HCLI --> VER
    HCLI --> BOT
    HCLI --> PLAT
    HCLI --> RC
    HCLI --> TIM
    HCLI --> TR

    MCLI --> VER
    MCLI --> MATH
    MCLI --> GPU
    MCLI --> INF
    MCLI --> BP

    DCLI --> RDAT
    DCLI --> RENV
    DCLI --> FEAT
    DCLI --> INF
    DCLI --> SHM

    ECLI --> RENV
    ECLI --> FEAT
    ECLI --> SHM

    GCLI --> RENV
    GCLI --> FEAT
    GCLI --> SHM

    PY -. "跨平台 SHM + TCP" .-> DCLI
    PY -. "跨平台 SHM + TCP" .-> ECLI
    PY -. "跨平台 SHM + TCP" .-> GCLI
    PY -. "导出 .onnx" .-> INF

    BOT --> PLAT
    BOT --> MATH
    BOT --> INF
    BOT --> TIM

    INF --> FEAT
    RDAT --> FEAT
    RDAT --> MATH
    RENV --> FEAT
    RENV --> BP
    RENV --> MATH
    BP --> MATH
    GPU --> MATH
    PLAT --> VER
    PLAT --> TIM
    RC --> PLAT
    TR --> TIM
```

## 2. 在线对战运行时架构（`internal/bot` + `internal/platform`）

### 2.1 连接管理与传输层（`internal/platform`）
- **单玩家连接池**：`platform.NewRoutedClient(baseURL, token, route)` 绑定固定路由策略（`env` 遵循系统代理环境变量，`direct` 直连），启用 HTTP/2 多路复用（最大 64 并发连接）、显式 `gzip` 解码与 `User-Agent` / `X-Majiang-Client: hachimitsu-go/0.2.0`。
- **安全与幂等边界**：所有 `POST` 动作禁用 `req.GetBody`，防止 `net/http` 在 HTTP/2 传输层静默重放非幂等出牌请求；`APIError` 严格过滤上游错误码，绝不泄漏 Token、URL 或响应体。
- **条件状态读取（ETag）**：`StateConditional` 为每张牌桌维护独立 `snapshotCache`，通过 `If-None-Match` 换取 `HTTP 304 Not Modified`，减少状态拉取带宽并校验响应单调性。

### 2.2 策略路由（`math` / `rl` / `tsumogiri`）
`Runner` 通过 `--strategy` 选择决策策略，所有策略均共享完全一致的单桌状态机与 `409 INVALID_ACTION` 保底降级路径：
- **`math`（默认）**：调用冻结纯数学 V8 求解器 `mathai.MathSolver`（在线启用 `DecideWithPengEvidence` 校验牌河弃牌来源证据）。
- **`rl`（线上主力）**：在发起任何网络请求前强制校验 `--model` 并预加载单个线程安全的 `rlinfer.Engine` 实例，供同一房间内全部 10 桌并发共享；收到 `409` 时自动回退至同窗合法安全动作，避免卡死。
- **`tsumogiri`**：全摸切基线，用于低负载连通性测试。

### 2.3 并发牌桌调度与四级优先级读闸（`readGate` + `pollPlan`）
单房间（如 10 桌并发比赛）内所有牌桌共享一个由 `Runner` 持有的限速读闸（`readGate`），以固定间隔 `readPace = 70ms`（约 14.29 req/s）发放 `/state` 读许可，安全低于平台 15–16 req/s 滑动限流阈值，并在单次 RTT ≥ 135ms 时施加自适应慢包退避（`holdReadPace`），收到 `429` 时全局共享冷却（`coolReads`）。

读请求按四级优先级队列与防饿死老化（Aging）规则仲裁：

| 优先级 | 名称 | 适用触发源 | 老化晋升规则 |
|---:|---|---|---|
| `0` | `readResponse` | 1s 响应窗口（`phase_probe`、`phase_retry`、`chi_recheck`、摸牌态后的新弃牌 `sse`） | 最高实时优先级 |
| `1` | `readUrgent` | `startup`、`resync`、`reconnect`、普通 `sse`、增量 `state.delta` | 等待 ≥ 450ms 晋升至 `0` |
| `2` | `readBackground` | 常规看门狗 `timer` 轮询 | 等待 ≥ 450ms 晋升至 `1`，≥ 850ms 晋升至 `0` |
| `3` | `readFinal` | 终局结算分数抓取（`final_snapshot`） | 永不抢占活跃牌桌 |

每张牌桌独立运行两个协程：
1. **SSE 通知读取器（`notices`）**：监听 `/notify` 流，记录服务端水位 `seq`，自动过滤已覆盖或过期的冗余水位（`sse.stale`），仅将新水位或断线重连帧（`reconnect`）投递至轻量互斥 `inbox`。
2. **单桌状态机（`play`）**：结合 SSE 水位与本地单调时钟 `pollPlan` 调度读状态：
   - **自适应看门狗**：SSE 健康且处于非己方动作态时自动放宽看门狗至 `1.05s–2.5s`；SSE 异常时退回 `220ms`。
   - **窗口边界探测（`phase_probe` / `chi_recheck`）**：观测到精确 `+1` 河牌增长进入 `response_peng` 时按 `PengTimeoutSec` 预约 `phase_probe`；若己方碰窗提交 `pass` 且手牌满足上家可吃条件，则预约精准 `chi_recheck` 捕获紧随其后的 `response_chi` 窗口。
   - **状态一致性防线**：校验 `round`、`seq`、`seat` 单调性，拦截回退/错位/不完整快照。

### 2.4 房间生命周期、两阶段排空与复盘归档
- **两阶段 `Ctrl+C` 排空（`RequestDrain`）**：首次中断仅取消后续新房间准入（`admissionContext`），允许已入局房间完成全部牌桌、ELO 结算校验与复盘归档；第二次中断取消主 `ctx` 立即退出（退出码 `130`）。
- **目标 ELO 控制与无限续打（`internal/bot/elo.go`、`internal/bot/room.go`）**：启用 `--target-elo` 时，开局前预检 `/api/me` 的 `rating` 与 `games_played`；每完成一房后轮询直至 `games_played` 递增确认结算，达标或结算超时即安全停机。省略 `--rooms` 仅传 `--target-elo`（或显式传 `--rooms 0`）时进入不限房数模式（`rooms=unlimited`），持续匹配直至达标、收到两阶段排空信号或触发连续 3 房错误熔断。
- **自动复盘归档（`internal/bot/replay_archive.go`）**：房间结束后以约 2 req/s 节奏下载所有完局牌桌的官方完整事件日志至 `--replay-dir`，直接兼容 `hachimitsu timing-report` 与 `rldata` 牌谱分析/导出工具。

## 3. 离线强化学习与推理架构

### 3.1 统一特征与动作编码（`internal/rlfeat`）
线上推理、Stage-1 数据生成、实盘牌谱导出、PPO 环境和 GPU 评测器全部复用同一份 Go 编码实现，从架构上杜绝训练—推理特征漂移：
- **输入张量（Schema `v3`）**：
  - `tile`: `[B, 96, 34]`（float32）— 手牌/财神/摸牌/副露/牌河/剩余可见数、精确 4 分支向听与有效进张差、未截断相对进张、暗杠/补杠条件特征。
  - `seq`: `[B, 4, 24]`（int32）— 四家按相对席位排列的最近 24 张时序弃牌（Padding = `34`）。
  - `glob`: `[B, 152]`（float32）— 阶段、庄闲、圈数/分差/活墙、手牌 4 分支向听与爆头态、摸牌对比与响应动作条件化摘要特征。
  - `mask`: `[B, 74]`（uint8 / float32）— 74 维离散动作合法性掩码（`0..33` 弃牌、`34` 自摸胡、`35` 过、`36` 碰、`37..39` 吃低/中/高、`40` 明杠、`41..73` 自摸暗杠/补杠）。
- **特权 Oracle 张量（仅训练期 `OracleCritic` 使用）**：
  - `o_tile`: `[B, 16, 34]`（三家对手精确手牌计数与剩余真实牌墙分布）。
  - `o_glob`: `[B, 24]`（三家对手向听、爆头、持财与听牌状态摘要）。

### 3.2 跨平台动态 ONNX Runtime 推理引擎（`internal/rlinfer`）
- Windows 下通过 `syscall.NewLazyDLL("onnxruntime.dll")`（零 CGO），Linux 下通过 `dlopen("libonnxruntime.so*")`（零编译期三方链接依赖、零外部 Go 模块）调用官方追加式 `OrtApi` 函数表，支持 `CPU`、Intel `OpenVINO`（`GPU` FP32 精确模式 + 编译缓存 / `CPU`）、NVIDIA `CUDA` 与 `auto` 执行提供程序。
- **元数据强校验与多 Schema 共存**：加载模型时自动读取 ONNX Custom Metadata 中的 `schema_version`、`tile_channels`、`global_dim`、`num_actions`、`seq_seats`、`seq_len`，通过多 Schema 注册表同时支持 `v1`（`72ch/96g`）、`v2`（`80ch/96g`）与 `v3`（`96ch/152g`）模型在 `mathbench` 和牌谱审计中同场对照。
- **零分配热路径并发**：内部使用 `sync.Pool` 复用每协程的 `inferScratch` 缓冲区（Linux 下单次 CGO 跨越完成 4 张量构建 + `Run` + 拷贝 + 释放），支持 10 桌并发共享单 Session 稳定低延迟推理。

### 3.3 跨平台零拷贝共享内存桥（`internal/rlshm` + `rl/shm_bridge.py`）
Go 侧在 Windows 下使用 Win32 `CreateFileMappingW` / `MapViewOfFile`、在 Linux 下使用 `/dev/shm` `mmap` 创建 64 字节对齐的共享内存，并通过本地回环 TCP 发送简短同步指令（`START` / `STEP` / `NEXT` / `RESET` / `QUIT`），PyTorch 侧通过 `rl/device_utils.py` 自动适配 NVIDIA CUDA（含分桶 CUDA Graph）与 Intel XPU（原生 BF16），直接以 `mmap` + `np.frombuffer` 零拷贝映射为 NumPy/Tensor 视图：
- **`cmd/rldata -mode serve-shards` ↔ `ShardServerClient`**：双缓冲后台多线程并发解码 `RawFrame` 并预取下一批，供 `train_distill.py`、`train_live_bc.py`、`train_live_v6_bc.py`、`v51_dual_init.py` 消费。
- **`cmd/rlenv` ↔ `VecEnvClient`**：Go 多核 LPT 动态窃取调度 `N` 场并行 8 圈对局（支持 `League v1..v6`、`-complete-match` 零截断完整局与逐小局事件缓冲），PyTorch 侧配合 `CUDAGraphPolicyRunner` 实现单次 H2D/D2H 与延迟大批量 Critic 评估。
- **`cmd/gpueval` ↔ `rl/eval_v6_gpu.py`**：基于共享内存的 10 桌 × 4 席位复式 GPU 评测引擎，支持相同外生洗牌/对手阵容下的成对差分统计（`compare` / `ab` / `factorial`）。

## 4. 冻结纯数学核心与双后端 GPU 引擎（`internal/mathai` + `gpubench`）

1. **确定性规则与环境核（`internal/mathai`）**：
   - `tiles.go` / `suit_dp.go` / `rules.go`：34 种牌编码（`0..33`，`33 = 白板`）、精确 1,953,125 项花色表 + 15,625 项字牌表（支持 `ExportPackedSuitTable` / `ExportPackedHonorTable` 导出 64-bit 紧缩表供 GPU 与训练环境复用）。
   - `belief.go` / `solver.go` / `adapter.go`：无状态 `GameView` 输入与纯 V8 `MathSolver`（含 `DecideWithEV` 供 Stage-1 软 EV 蒸馏与 `benchpreset` 风格偏置对手复用）。
   - `sim.go` / `baselines.go`：PCG64 DXSM 确定性 4 人 8 圈模拟器（与 GPU 端同构）及 `GreedyShantenBot` / `TsumogiriBot`。
2. **CUDA / Intel SYCL 批量推理与自博弈引擎（`internal/mathai/gpubench`）**：
   - 15.75 MB 紧缩 DP 查找表常驻 GPU 显存/缓存；`eval_views_kernel` 与 `sim_matches_kernel` 以 32 线程 Warp / Sub-group 为单位实现 1 组 = 1 决策 / 1 局（Windows NVIDIA CUDA/NVRTC `local=0B`, `regs=96`；Linux Intel Arc 通过 `sycl_bridge.sycl` 复用同一 `kernel.cu` 源码编译至 Level-Zero 后端）。
   - Go `types.go` 与 GPU `kernel.cu` 内置编译期 ABI 字节对齐断言（`GpuRuleConfig=16B`、`GpuMeld=8B`、`GpuView=412B`、`GpuAction=16B`、`GpuMatchOut=488B`）。
