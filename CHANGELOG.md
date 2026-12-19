# Changelog

All notable changes to this project are documented in this file.

## [0.2.0] - Offline RL Platform, Cross-Platform GPU (NVIDIA & Intel) & Repository Cleanup

建立完整的端到端离线强化学习训练、跨平台 ONNX 推理与高吞吐复式评测体系，将线上主力策略升级至 **`RL v5.1`（Schema `v3`）**；全面适配 **Windows + NVIDIA GPU（CUDA / NVRTC / CUDA Graph）** 与 **Linux + Intel GPU（PyTorch XPU / OpenVINO EP / oneAPI SYCL）** 双架构，并在完成 RL v6 专题消融收官后清理退役实验代码、修复代码缺陷并同步项目文档。

### Added
- **离线 RL Go 工具链与跨平台运行时**：
  - `internal/rlfeat`：统一 Schema `v1 → v2 → v3`（`96×34` 牌面张量 + `4×24` 四家牌河序列 + `152` 全局标量 → `74` 离散动作）及特权 `OracleCritic` 编码。
  - `internal/rlinfer`：跨平台动态加载 ONNX Runtime 引擎——Windows 零 CGO（`syscall.NewLazyDLL`）与 Linux `dlopen`（`ort_linux.go`，单次 CGO 调用完成批推理），支持 Schema `v1..v3` 多版本模型共存、元数据强校验、10 桌并发 `sync.Pool` 推理与 `BenchmarkRLDecisionLatencyMatrix` 并发压测；支持 `--ort-provider` / `HACHIMITSU_ORT_PROVIDER` 切换 `cpu`、Intel `openvino` / `openvino-gpu`（FP32 精确模式 + 编译缓存）/ `openvino-cpu`、`cuda` 与 `auto` 执行提供程序。
  - `internal/rlshm`、`cmd/rldata`、`internal/rldata`：跨平台命名共享内存零拷贝通道（Windows `CreateFileMappingW` + Linux `/dev/shm` POSIX `mmap`）、Stage-1 V8 软 EV 数据生成、实盘牌谱分析（`analyze-replays`）、切片审计（`slice-audit`）与确定性分片导出（`export-replays`，含 `v5-strict` / `v6` 切分）。
  - `cmd/rlenv`、`internal/rlenv`、`internal/benchpreset`：多核 8 圈向量化对局环境（`League v1..v6`、`-complete-match` 零截断完整局与逐小局事件缓冲）与 V8 偏置风格基线对手。
  - `cmd/gpueval` 与 `rl/eval_v6_gpu.py`：高吞吐 GPU 10 桌 × 4 席位复式评测引擎（支持 `compare` / `ab` / `factorial` 成对差分统计，兼容 NVIDIA CUDA 与 Intel XPU）。
  - `cmd/hachimitsu` 新增 `--strategy rl --model <onnx>` 与 `--ort-provider` 线上推理支持；`cmd/mathbench` 新增 CPU `1v3` 模式、`-candidate-onnx`、`-baseline-onnx`、`-ort-provider`、`-opps` 与 `-shuffle-seats` 10 桌席位洗牌。
- **单源码双 GPU V8 仿真后端（`internal/mathai/gpubench`）**：
  - 在保留 Windows NVIDIA CUDA/NVRTC 后端的同时，新增 Linux Intel Arc oneAPI SYCL / Level-Zero 后端（`sycl_bridge.sycl`、`gpu_linux.go`、`tables.go`），与 `kernel.cu` 共享单源码 32 线程 Warp/Sub-group V8 内核，支持自动编译缓存、精准浮点模式与 IGC 编译保护选项。
- **PyTorch 离线 RL 双架构训练栈（`rl/`、`scripts/train-rl.ps1` 与 `scripts/train-rl.sh`）**：
  - `rl/device_utils.py`：统一设备抽象，全训练与评测脚本支持 `--device auto|cuda|xpu|cpu` 自动探测、原生 BF16 混合精度及 Windows/Linux 跨平台二进制与共享内存桥接。
  - `HangzhouActor`（Suit-Aware ResNet-1D + River Encoder + 4-Head Tile Self-Attention + 可折叠 Schema v3 适配器）与非对称 `OracleCritic`（HL-Gauss SymLog 分布价值头，支持庄/闲分头）。
  - Stage-1 蒸馏（`train_distill.py`）、LiveV5/LiveV6 实盘对手行为克隆（`train_live_bc.py`、`live_v6_model.py`、`train_live_v6_bc.py`）、RL v5.1 双教师前向 KL 路由（`v5_routing.py`、`v51_dual_init.py`）、分桶推理执行器（`v6_rollout.py`，NVIDIA CUDA Graph / Intel XPU BF16）、完整 8 圈联结回报 League PPO（`train_ppo.py`）及 ONNX 导出与一致性夹具生成（`export_onnx.py`）。
  - 新增 Linux / Intel GPU 端到端构建与训练脚本 `scripts/train-rl.sh`（支持 `build-go`、`sycl`、`build-all` 与全阶段流水线）。
- **测试覆盖**：为 `cmd/mathbench`、`internal/bot`（RL 策略与 409 降级）、`internal/rldata`、`internal/rlenv`、`internal/rlfeat`、`internal/rlinfer`（Go-vs-PyTorch ORT 逐位一致性与 10 桌竞态测试，覆盖 Windows CPU 与 Linux CPU / OpenVINO GPU EP）、`internal/rlshm` 建立完整单元测试。

### Changed
- `internal/version` 升级至 `0.2.0`（客户端标识 `hachimitsu-go/0.2.0`）。
- 保留冻结纯数学核心 `internal/mathai`（零改动）作为蒸馏教师与基准对照，线上生产冠军策略确立为 `RL v5.1`（Schema `v3`）。
- 清理 `scripts/train-rl.ps1` 中的本机写死 Python 路径与过时 Stage-2 参数，更新为环境变量自动解析与完整 `build` / `generate` / `stage1` / `stage2` / `eval` 流水线。
- 全面重写 `README.md`、`docs/architecture.md`、`docs/algorithm.md` 与 `docs/operations.md` 以匹配当前双引擎与离线 RL 架构。

### Fixed
- 修复 `cmd/mathbench` 离线评测及 `cmd/rldata -mode generate` 采样时未对对手暗杠（`MeldAnGang`）做公开视图遮蔽的隐藏信息泄露问题（统一使用 `PublicView()` / `publicViewPlayer`）。
- 修复 `rl/export_onnx.py`、`rl/v51_dual_init.py`、`rl/train_live_bc.py`、`rl/train_distill.py` 未从 checkpoint `model_cfg` 显式读取 `schema_version` 的多 Schema 兼容缺陷。
- 修复 `docs/algorithm.md` 中失效的本地绝对 worktree `file:///` 链接，改为仓库相对路径；修正 `cmd/rldata` CLI 帮助信息与 `internal/rlinfer/ort_windows.go`、`rl/train_live_bc.py` 中的过时注释。

### Removed
- 清理 RL v6 探索阶段中经受控实验证伪或退役的一次性实验代码：Schema `v4-lite`（112ch/192g）、CRN 反事实数据生成与审计（`cmd/crngen`、`cmd/crnaudit`、`rl/gen_v61_crn.py`、`rl/gen_v62_crn.py`、`rl/train_v61_crn.py`）、Belief-PIMC 搜索（`cmd/pimceval`、`internal/rlenv/pimc*.go`、`rl/eval_pimc_gpu.py`）、`SeatTileBeliefModule` 显式信念模块、`c9_recomb` 筛选模式及无引用脚本 `rl/v6_safety_panel.py`。

---

## [0.1.0] - Milestone Refactor Release

首个纯数学架构重构里程碑版本，确立纯数学 **V8** 作为参考决策核心，精简在线运行时与离线仿真栈，并面向后续离线强化学习保留高性能 CPU/CUDA 仿真与策略评估接口。

### Added
- 新增统一版本包 `internal/version`（`Version = "0.1.0"`），为 `hachimitsu` 与 `mathbench` 提供 `--version` / `-version` 输出，并将平台 HTTP 请求头 `User-Agent` 与 `X-Majiang-Client` 统一为 `hachimitsu-go/0.1.0`。
- 在 `internal/mathai/gpubench` 中新增 `RunSelfPlay` 与 `SummarySelfPlay`（4×V8 GPU 自博弈模式 `mode=0`），并保留 `EvalViews` 批量推理接口及 2v2 复式对局（`mode=1`、`PolicyV8` / `PolicyTsumogiri`）与 10 桌赛室统计（`RoomStats`）。
- 为 Go `types.go` 与 CUDA `kernel.cu` 增加了编译期结构体字节对齐断言（`unsafe.Sizeof` / `static_assert`），防止跨 ABI 布局漂移。
- 重写 `0.1.0` 文档体系：`README.md`、`CHANGELOG.md`、`docs/architecture.md`、`docs/algorithm.md`、`docs/operations.md`。

### Changed
- **算法引擎（`internal/mathai`）**：全面收敛至最终纯数学 **V8**（V7 Clean-Core + A1 分支改进判定 + E 2-向听 Pass 深化 V1 + W3 同信念副露后杠 + D1 普通摸牌移除历史杠番税并保留抓打圈还原），移除 `SolverParams` 及 V2–V7 全部历史实验参数，统一构造函数为 `mathai.NewMathSolver()`。
- **CUDA Warp 引擎（`internal/mathai/gpubench/kernel.cu`）**：折叠全部 V8 常量至编译期 `constexpr`，移除历史实验内核，共享内存占用下降 368B（`sim: 3432B -> 3064B`，`eval: 2208B -> 1840B`），保持零局部内存溢出（`local=0B`）。
- **在线运行时（`internal/bot`、`cmd/hachimitsu`）**：移除历史对比参数 `--poll-mode legacy` 与 `--state-cache off`，固定采用自适应调度与 ETag 条件快照。

### Fixed
- 修复 `bot.NewRunner` 与 `newTablePolicy` 默认策略漂移问题，统一默认为 `bot.DefaultStrategy`（`math`）。
- 修复 `internal/platform/types.go` 中 `Config` 结构体缺少显式 JSON 字段标签的问题。
- 修复 `internal/bot/game.go` 与 `internal/timingreport/report.go` 中的调度事件计数与操作白名单遗漏问题。

### Removed
- 移除早期 V2–V7 历史对比预设、旧 `cmd/mathbench/{v6_gpu.go,v7_gpu.go,rooms.md}`、旧研究脚本及过时文档（`code-review.md`、`docs/measurements/`、`docs/superpowers/`）。（注：面向离线 RL 的 `internal/benchpreset/`、`scripts/` 与新单元测试已在 `0.2.0` 重建。）
