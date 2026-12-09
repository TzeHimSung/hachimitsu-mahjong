# Hachimitsu Mahjong (`v0.1.0`)

`hachimitsu-mahjong` 是面向杭州麻将对战平台（`https://www.aihangma.com`）的零第三方依赖 Go 对战机器人与离线仿真 / 强化学习基线引擎。

核心决策引擎采用纯数学 **V8** 贝尔曼动态规划（Bellman DP）与最优停时（Optimal Stopping）求解器，并在 Windows + NVIDIA CUDA 环境下提供逐局零分化（1 Warp = 1 桌）的 GPU 批量仿真与离线策略评估接口（`internal/mathai/gpubench`）。

## 核心特性

- **零外部 Go 依赖**：仅使用 Go 标准库（Go `1.24+`），内置精确花色 / 字牌向听 DP 查找表与 PCG64 DXSM 确定性洗牌引擎。
- **纯数学 V8 决策引擎**：O(1) 增量向听评估 + 贝叶斯牌墙后验 + 有序竞争风险（Ordered Competing Risks）对手听牌风险模型 + 4 分支吸收马尔可夫链（`V0`）+ Depth-1/Depth-2 贝尔曼回溯（`V1`/`V2`）+ 财飘物理白板库存最优停时。
- **高并发在线对局运行时**：基于 SSE 水位通知、HTTP/2 连接池、ETag 条件快照（`If-None-Match` / `304`）、四级优先级 14.3 req/s 共享限速读闸（`readGate`）、自适应窗口探测（`phase_probe` / `chi_recheck`）、两阶段 `Ctrl+C` 优雅排空与自动复盘归档。
- **离线仿真与 RL 数据引擎**：保留 CPU 多核模拟器（`internal/mathai/sim.go`）、基线对手（`GreedyShantenBot`、`TsumogiriBot`）、CUDA Warp 批量推理 `EvalViews` 与高速自博弈 / 2v2 复式对局评估（`cmd/mathbench` + 10 桌赛室统计）。

## 快速开始

### 编译

```powershell
go build -trimpath -o bin/hachimitsu.exe ./cmd/hachimitsu
go build -trimpath -o bin/mathbench.exe ./cmd/mathbench
```

查看版本与帮助：

```powershell
.\bin\hachimitsu.exe --version
.\bin\hachimitsu.exe --help
.\bin\mathbench.exe -version
.\bin\mathbench.exe -h
```

### 在线对局（`hachimitsu`）

在线命令通过环境变量 `MAJIANG_TOKEN` 读取平台认证令牌（切勿将令牌写入命令行参数、仓库文件或日志）：

```powershell
$env:MAJIANG_TOKEN = "<your-token>"

# 1. 验证身份与路由延迟
.\bin\hachimitsu.exe check
.\bin\hachimitsu.exe check --compare-routes

# 2. 加入私人测试房（需使用房间限定席位 Token）
.\bin\hachimitsu.exe test-room --strategy math --trace-dir logs\trace --replay-dir logs\replays

# 3. 公开自动匹配（需使用全局 Token；支持连续局数与目标 ELO 自动停止）
.\bin\hachimitsu.exe match-once --rooms 3 --target-elo 1800 --trace-dir logs\trace --replay-dir logs\replays

# 4. 离线生成通信时延与窗口预算报告（无需 Token）
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace --replay-dir logs\replays
```

> 仅 `match-once` 会进入公开匹配队列。对 `test-room` 与 `match-once`，按一次 `Ctrl+C` 进入优雅排空（完成已入局房间与复盘归档后退出），连续按两次 `Ctrl+C` 立即取消。

### 离线仿真与 GPU 评测（`mathbench`）

```powershell
# CPU 4×V8 自博弈
.\bin\mathbench.exe -mode selfplay -rounds 1600 -seed 2026120501

# CPU 2v2 复式对战（V8 vs GreedyShanten）
.\bin\mathbench.exe -mode 2v2 -opponent greedy -rounds 1600 -seed 2026120501

# CUDA GPU 4×V8 大规模自博弈（Windows + NVIDIA GPU + NVRTC）
.\bin\mathbench.exe -gpu -mode selfplay -rounds 16000 -seed 2026120501

# CUDA GPU 2v2 复式对战（V8 vs Tsumogiri，支持 -youcaibikao）
.\bin\mathbench.exe -gpu -mode 2v2 -opponent tsumogiri -rounds 16000 -seed 2026120501
```

Windows GPU 后端通过 `nvcuda.dll` 与 `nvrtc64_*.dll` 在运行时动态编译并缓存 `kernel.cu`（可通过环境变量 `HACHIMITSU_NVRTC_DIR` 或 `CUDA_PATH` 指定 NVRTC 目录）。

## 仓库结构

```text
cmd/
  hachimitsu/            在线对战 CLI 与离线 timing-report 入口
  mathbench/             离线 CPU/CUDA 仿真与基准评测 CLI
internal/
  version/               统一版本号（0.1.0）与客户端标识（hachimitsu-go/0.1.0）
  mathai/                纯数学 V8 规则、向听 DP、贝叶斯信念、求解器、CPU 模拟器与基线
    gpubench/            Windows CUDA/NVRTC Warp 引擎、EvalViews 批量推理与 10 桌统计
  bot/                   房间调度、游戏循环、V8 策略适配器、四级读闸、复盘归档与 ELO 结算
  platform/              HTTP/2 平台客户端、SSE 通知流与 wire 协议类型
  routecheck/            只读 env/direct 双路由延迟对比探针
  timing/                低开销结构化 JSONL 耗时记录器与分位数统计
  timingreport/          离线时延报告、跨席位响应分析与窗口预算 CSV 生成器
docs/
  architecture.md        系统架构与离线 RL/CUDA 接口设计
  algorithm.md           纯数学 V8 算法原理、常量表与 CUDA Warp 映射
  operations.md          生产运维、观测排查与离线仿真手册
```

## 文档索引

- [CHANGELOG.md](CHANGELOG.md) — `0.1.0` 里程碑版本变更说明
- [docs/architecture.md](docs/architecture.md) — 系统与包依赖架构、在线运行时及离线 RL 仿真引擎设计
- [docs/algorithm.md](docs/algorithm.md) — 杭州麻将纯数学 V8 求解器规格、公式与常量表
- [docs/operations.md](docs/operations.md) — 部署运行、路由检测、复盘归档、时延诊断与 `mathbench` 操作指南
