# 运维、观测与离线仿真手册（`v0.1.0`）

## 1. 环境与凭证规范

- **Go 工具链**：Go `1.24+`（无第三方依赖，支持完全离线编译）。
- **平台令牌（`MAJIANG_TOKEN`）**：
  - 仅在运行在线命令（`check`、`test-room`、`match-once`）时通过进程环境变量提供。
  - `timing-report`、`--version`、`--help` 与 `mathbench` 为纯本地命令，不需要也不读取令牌。
  - **令牌类型隔离**：`test-room` 仅接受私人测试房席位 Token（`me.tournament_id != ""`）；`match-once` 仅接受全局 Token（`me.tournament_id == ""`）。二者混用时客户端会在任何写操作前直接拒绝并退出。

## 2. 在线命令详解（`hachimitsu`）

### 2.1 身份与路由检查（`check`）

```powershell
# 验证默认路由（遵循 HTTP_PROXY/HTTPS_PROXY 环境变量）
.\bin\hachimitsu.exe check

# 验证直连路由
.\bin\hachimitsu.exe check --route direct

# 只读双路由延迟对比（20 组交替预热 GET /api/me，输出结构化 JSON 到 stdout）
.\bin\hachimitsu.exe check --compare-routes --trace-dir logs\route
```

`--compare-routes` 与 `--route` 互斥；若存在代理配置异常、身份校验失败或服务端限流退避，命令返回非零状态码以便自动化脚本安全中止。

### 2.2 私人测试房（`test-room`）

```powershell
.\bin\hachimitsu.exe test-room `
  --strategy math `
  --route env `
  --trace-dir logs\trace `
  --replay-dir logs\replays
```

- 自动校验房间类型为私人测试房，读取房间规则（桌数 `M`、圈数 `Rounds`、底分 `BaseScore`、超时秒数、有财必考标记），必要时预热连接池并自动提交准备（`READY`）。
- 支持 `--strategy tsumogiri`（全摸切基线）用于低负载连通性验证，默认为 `--strategy math`（纯数学 V8）。

### 2.3 公开自动匹配（`match-once`）

```powershell
.\bin\hachimitsu.exe match-once `
  --strategy math `
  --rooms 5 `
  --target-elo 1850 `
  --route env `
  --trace-dir logs\trace `
  --replay-dir logs\replays
```

- **`--rooms N`**：顺序参加 `N` 个公开匹配房间（默认 `1`），房与房之间暂停 `7s` 避开结算抖动；若连续 3 房出现不可恢复错误则自动中止批次。
- **`--target-elo N`**：启用目标分数停机（`0` 为关闭）：
  - 启动前检查 `/api/me` 中的 `elo.rating` 与 `elo.games_played`，若已达标直接退出不入局。
  - 每房结束后轮询 `/api/me`（最多 8 次 / 25 秒），仅在确认 `games_played` 递增且仍低于目标分值时才准入下一房；若结算未确认则拒绝开启新房并安全退出。
- **两阶段优雅中断（`Ctrl+C`）**：
  - **第 1 次 `Ctrl+C`**：触发排空（`draining`），立即停止后续新房间准入，但等待当前已入局房间的所有牌桌正常打完、完成 ELO 结算检查并归档 `--replay-dir` 复盘日志。
  - **第 2 次 `Ctrl+C`**：立即取消所有在途请求并退出（退出码 `130`）。

## 3. 复盘归档与时延诊断（`timing-report`）

### 3.1 采集数据
在运行 `test-room` 或 `match-once` 时同时传入：
- `--trace-dir logs\trace`：异步写入每个进程的客户端结构化轨迹 `trace-<run>.jsonl`（权限 `0600`，含每个 HTTP 请求阶段 `dns`/`tcp`/`tls`/`ttfb`/`body`/`json`、读闸排队 `queue`/`pace`/`cooldown`、决策耗时 `decide` 与调度器事件）。
- `--replay-dir logs\replays`：每房结束后自动以约 2 req/s 节奏下载该房已完局牌桌的官方完整事件复盘 JSON。

### 3.2 生成离线分析报告

```powershell
# 仅分析客户端本地轨迹
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace

# 联合单局或整批复盘事件，计算跨席位响应耗时
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace --replay-dir logs\replays

# 结合房间规则配置导出每个决策窗口的观测预算明细 CSV
.\bin\hachimitsu.exe timing-report `
  --trace-dir logs\trace `
  --replay-dir logs\replays `
  --budget-config budget_config.json `
  --budget-csv logs\window_budgets.csv
```

报告核心关注项：
- **轨迹完整性**：确认 `complete and lossless` 等于文件数且 `reported dropped records: 0`。
- **调度健康度**：查看 `Suppressed watermarks`（`sse.stale` / `sse.covered`）、窗口探测（`phase_probe` / `chi_recheck`）及 `State anomalies`（`regressed`、`unknown round`、`seat mismatch`）。
- **HTTP 304 命中率与连接复用**：查看 `Full-state requests`、`HTTP 304` 与 `Cold vs reused` 分组。
- **最慢 5 次 Pass 明细**：定位瓶颈属于网络 RTT（`state_full`/`action`）、读闸排队（`queue`/`pace`/`cooldown`）还是本地决策（`decide`）。

## 4. 离线仿真与性能基准（`mathbench`）

### 4.1 参数一览

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-version` | `false` | 打印 `mathbench 0.1.0` 并退出 |
| `-mode` | `selfplay` | `selfplay`（4×V8 自博弈）或 `2v2`（同牌山镜像 2v2 复式对局） |
| `-opponent` | CPU:`greedy` / GPU:`tsumogiri` | `2v2` 模式对手：`greedy`（仅 CPU）、`tsumogiri`、`v8` |
| `-rounds` | `16000` | 目标总小局数（自动换算为整数局种子数，每场 8 小局） |
| `-seed` | `2026120501` | 确定性起始种子（CPU 与 GPU 共用相同种子序列） |
| `-workers` | `GOMAXPROCS` | CPU 模式并发工作协程数 |
| `-youcaibikao` | `false` | 启用“有财必考”规则变体 |
| `-gpu` | `false` | 启用 Windows CUDA/NVRTC GPU 加速后端 |
| `-gpu-device` | `0` | CUDA 设备序号 |
| `-gpu-batch` | `0` | 单次 GPU Kernel 批次种子数（`0` 为自动 WDDM 安全分块） |

### 4.2 10 桌赛室统计说明（`RoomStats`）
在 `2v2` 模式下，每 10 个连续独立种子聚合成一个 **10 桌赛室块**（包含 2 个镜像物理赛室，模拟平台 10 桌总分排位机制）：
- `RoomDiff` / `RoomSE` / 95% CI：每 10 桌赛室总分的候选方净胜分与 Student-$t$ 置信区间。
- `RoomPairW`：候选方在赛室总分上对对手席位的成对胜率。
- `RoomRankPairW`：候选方在赛室总分上对全部其余 3 个席位（含镜像队友）的综合排位胜率。
- `Room1st` / `Room4th`：赛室总分第一名与第四名占比（平分按 1/12 精确折算）。

### 4.3 CUDA GPU 运行排障（Windows）
- 编译产物与 DP 查表缓存位于 `%LOCALAPPDATA%\hachimitsu-gpu-cache\`（包含 `suit_table_v1.bin`、`honor_table_v1.bin` 及带源码哈希与架构后缀的 `kernel_<hash>_sm_XX.bin`）。
- 若提示 `nvrtc64_*.dll not found`，请设置环境变量 `HACHIMITSU_NVRTC_DIR` 指向包含 `nvrtc64_120_0.dll`（或对应版本）与 `nvrtc-builtins64_*.dll` 的目录（例如 CUDA Toolkit `bin` 或 PyTorch `torch/lib` 目录）。
- 首次编译 `kernel.cu` 约需 15–30 秒，后续运行直接命中本地 CUBIN 缓存毫秒级加载。
