# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - Milestone Refactor Release

首个架构重构里程碑版本，确立纯数学 **V8** 作为唯一生产决策算法，精简在线运行时与离线仿真栈，并面向后续离线强化学习保留高性能 CPU/CUDA 仿真与策略评估接口。

### Added
- 新增统一版本包 `internal/version`（`Version = "0.1.0"`），为 `hachimitsu` 与 `mathbench` 提供 `--version` / `-version` 输出，并将平台 HTTP 请求头 `User-Agent` 与 `X-Majiang-Client` 统一为 `hachimitsu-go/0.1.0`。
- 在 `internal/mathai/gpubench` 中新增 `RunSelfPlay` 与 `SummarySelfPlay`（4×V8 GPU 自博弈模式 `mode=0`），并保留 `EvalViews` 批量推理接口及 2v2 复式对局（`mode=1`、`PolicyV8` / `PolicyTsumogiri`）与 10 桌赛室统计（`RoomStats`）。
- 为 Go `types.go` 与 CUDA `kernel.cu` 增加了编译期结构体字节对齐断言（`unsafe.Sizeof` / `static_assert`），防止跨 ABI 布局漂移。
- 重写完整 `0.1.0` 文档体系：`README.md`、`CHANGELOG.md`、`docs/architecture.md`、`docs/algorithm.md`、`docs/operations.md`。

### Changed
- **算法引擎（`internal/mathai`）**：全面收敛至最终生产版 **V8**（V7 Clean-Core + A1 分支改进判定 + E 2-向听 Pass 深化 V1 + W3 同信念副露后杠 + D1 普通摸牌移除历史杠番税并保留抓打圈还原），移除 `SolverParams` 及 V2–V7 全部历史实验参数、`belief_meld4.go` 与 `v7_cache.go`，统一构造函数为 `mathai.NewMathSolver()`。
- **CUDA Warp 引擎（`internal/mathai/gpubench/kernel.cu`）**：折叠全部 V8 常量至编译期 `constexpr`，移除 `GpuSolverParams`、未使用的标量顶层求解栈与实验内核，共享内存占用下降 368B（`sim: 3432B -> 3064B`，`eval: 2208B -> 1840B`），保持零局部内存溢出（`local=0B`）。
- **离线基准工具（`cmd/mathbench`）**：精简为纯 V8 的 CPU/GPU 自博弈与 2v2 复式评测工具，支持 `-mode selfplay|2v2`、`-opponent greedy|tsumogiri|v8`、`-youcaibikao` 与 `-gpu`。
- **在线运行时（`internal/bot`、`cmd/hachimitsu`）**：移除历史对比参数 `--poll-mode legacy` 与 `--state-cache off`，固定采用自适应调度与 ETag 条件快照，保留 `--strategy math|tsumogiri`、`check --compare-routes`、`--replay-dir`、`--trace-dir` 与 `timing-report`。

### Fixed
- 修复 `bot.NewRunner` 与 `newTablePolicy` 默认策略漂移问题，统一默认为 `bot.DefaultStrategy`（`math`）。
- 修复 `internal/platform/types.go` 中 `Config` 结构体缺少显式 JSON 字段标签的问题。
- 修复 `internal/bot/game.go` 中 `chi_recheck.armed` 调度事件缺少 `Count: 1` 的问题。
- 修复 `internal/timingreport/report.go` 遗漏 `test.events`、`chi_recheck`、`final_snapshot` 操作白名单及 `chi_recheck.armed`、`chi_recheck.merged`、`state.seat_mismatch` 调度事件统计的问题。

### Removed
- 移除 `internal/benchpreset/`、`cmd/mathbench/{v6_gpu.go,v7_gpu.go,rooms.md}` 以及 `StandardEVBot` / `StandardEVWithBaotouNoStop` 等历史对比预设。
- 移除 `internal/platform`、`internal/timing`、`internal/timingreport` 与 `internal/bot` 中仅服务于测试或历史对比的冗余包装函数。
- 移除全部历史 `*_test.go` 文件、`internal/mathai/testdata/`、一次性研究脚本目录 `scripts/` 及旧文档（`code-review.md`、`docs/measurements/`、`docs/superpowers/`）。
