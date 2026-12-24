# 运维、观测与离线训练/评测手册（`v0.2.0`）

## 1. 环境与凭证规范

- **Go 工具链**：Go `1.24+`（零外部 Go 依赖，支持离线编译）。
- **ONNX Runtime（仅 `--strategy rl` 与 ONNX 离线评测需要）**：
  - `internal/rlinfer` 自动查找 Windows `onnxruntime.dll` 或 Linux `libonnxruntime.so*`（按 `HACHIMITSU_ORT_LIB`/`HACHIMITSU_ORT_DLL` → 可执行文件同目录/`bin/` → `$CONDA_PREFIX` / 项目 `.conda/` / `miniconda3` → 系统库路径顺序）。
  - 可通过 `--ort-provider`（或 `HACHIMITSU_ORT_PROVIDER`）切换执行提供程序：`cpu`（默认）、`openvino` / `openvino-gpu`（Intel GPU FP32 精确模式 + 编译缓存）、`openvino-cpu`、`cuda` 或 `auto`。
- **Python / PyTorch（仅离线 RL 训练与导出需要）**：
  - 支持 **Windows + NVIDIA CUDA** 与 **Linux + Intel XPU（如 Intel Arc Pro B50）** 双架构；全部 `rl/*.py` 均提供 `--device auto|cuda|xpu|cpu`（默认 `auto` 自动探测 `cuda → xpu → cpu` 并开启原生 BF16）。
  - Linux Intel GPU 环境推荐在项目根目录下创建独立 Conda 虚拟环境 `.conda`（`PyTorch +xpu`、`onnxruntime-openvino`、`openvino`、`dpcpp_linux-64`）。
- **平台令牌（`MAJIANG_TOKEN`）**：
  - 仅在运行在线命令（`check`、`test-room`、`match-once`）时通过进程环境变量提供；切勿写入命令行、仓库文件或日志。
  - `timing-report`、`--version`、`--help` 及全部离线工具（`mathbench`、`rldata`、`rlenv`、`gpueval`）不读取令牌。
  - **令牌类型隔离**：`test-room` 仅接受私人测试房席位 Token（`me.tournament_id != ""`）；`match-once` 仅接受全局 Token（`me.tournament_id == ""`）。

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

`--compare-routes` 与 `--route` 互斥；若存在代理配置异常、身份校验失败或限流退避，返回非零退出码。

### 2.2 私人测试房（`test-room`）

```powershell
# 使用线上 RL 冠军模型（推荐）
.\bin\hachimitsu.exe test-room `
  --strategy rl `
  --model models\rl_champion.onnx `
  --route env `
  --trace-dir logs\trace `
  --replay-dir logs\replays

# 使用冻结纯数学 V8 或全摸切基线
.\bin\hachimitsu.exe test-room --strategy math --trace-dir logs\trace --replay-dir logs\replays
.\bin\hachimitsu.exe test-room --strategy tsumogiri
```

- `--strategy rl` 强制要求传入 `--model`，在连接网络前即完成 ONNX 模型加载与 Schema 校验；缺省策略为 `--strategy math`。

### 2.3 公开自动匹配（`match-once`）

```powershell
# 仅指定 --target-elo：不限房数，达不到 1750 就一直打（直到达标或 Ctrl+C 优雅排空）
.\bin\hachimitsu.exe match-once `
  --strategy rl `
  --model models\rl_champion.onnx `
  --target-elo 1750 `
  --route env `
  --trace-dir logs\trace `
  --replay-dir logs\replays

# 同时指定 --rooms N：最多打 N 房，期间达标同样提前停机（--rooms 0 显式表示不限房数）
.\bin\hachimitsu.exe match-once `
  --strategy rl `
  --model models\rl_champion.onnx `
  --rooms 50 `
  --target-elo 1750 `
  --route env `
  --trace-dir logs\trace `
  --replay-dir logs\replays
```

- **`--rooms N`**：顺序参加的公开匹配房间数上限，房与房之间暂停 `7s` 避开结算抖动；连续 3 房不可恢复错误自动中止批次：
  - 未传 `--target-elo` 时默认为 `1`；
  - 传入 `--rooms 0` 表示不限房数（持续匹配直至达标或 `Ctrl+C` 优雅排空）；
  - 传入 `--target-elo > 0` 且**省略 `--rooms`** 时自动视为不限房数（等同 `--rooms 0`）；若同时显式指定 `--rooms N`（`N >= 1`），则同时受最大房数 `N` 与目标分数双重门限约束。
- **`--target-elo N`**：启用目标分数停机（`0` 为关闭）：
  - 启动前检查 `/api/me` 的 `elo.rating` 与 `elo.games_played`，若已达标直接退出不入局。
  - 每房结束后轮询 `/api/me`（最多 8 次 / 25 秒），仅在确认 `games_played` 递增且仍低于目标分值时才准入下一房。
- **两阶段优雅中断（`Ctrl+C` / `SIGTERM` / `--drain-file`）**：
  - **第 1 次 `Ctrl+C` / `SIGTERM`，或创建 `--drain-file` 指定文件**：触发排空（`draining`），停止后续新房准入，等待当前房间全部牌桌打完、ELO 结算校验及 `--replay-dir` 归档完毕后退出。`--drain-file` 触发完全幂等，不会误触发强退，适用于 Windows 与 Linux 后台无人值守进程。
  - **第 2 次 `Ctrl+C` / `SIGTERM`**：立即取消所有在途请求并退出（退出码 `130`）。

### 2.4 后台自动匹配启动与优雅暂停脚本（Windows / Linux）

项目在 `scripts/` 下提供双平台后台对局管理脚本，默认使用 `--strategy rl --model models/rl_champion.onnx`、自动开启 `logs/trace` 与 `logs/replays`，并将合并日志写入 `logs/match/match-YYYYMMDD-HHMMSS.log`、运行时状态写入 `logs/match/state/current.state`（均已加入 `.gitignore`）。`MAJIANG_TOKEN` 优先读取当前环境变量，未设置时自动兜底读取仓库根目录 `.env` 中的 `MAJIANG_TOKEN` 并仅通过子进程环境变量传递。

**Windows PowerShell：**

```powershell
# 仅设目标分数（不限房数，打到达标或手动暂停为止）
.\scripts\start-match.ps1 -TargetElo 1750

# 同时指定最大房数与目标分数（先满足者停机）
.\scripts\start-match.ps1 -Rooms 20 -TargetElo 1800

# 显式不限房数持续打，或切换纯数学 V8 策略
.\scripts\start-match.ps1 -Rooms 0
.\scripts\start-match.ps1 -Strategy math -Rooms 5

# 优雅暂停：通知后台停止新匹配，默认前台阻塞等待当前房间打完、结算与复盘归档完成后退出
.\scripts\pause-match.ps1

# 发送排空指令后立即返回（不等待），或设置超时（超时返回 124，不强杀后台）
.\scripts\pause-match.ps1 -NoWait
.\scripts\pause-match.ps1 -TimeoutSec 600
```

**Linux Bash：**

```bash
# 仅设目标分数（不限房数）或同时设房数上限
./scripts/start-match.sh --target-elo 1750
./scripts/start-match.sh --rooms 20 --target-elo 1800

# 显式不限房数持续打，或切换纯数学 V8 策略
./scripts/start-match.sh --rooms 0
./scripts/start-match.sh --strategy math --rooms 5

# 优雅暂停（默认阻塞等待当前房间打完并退出；--no-wait 立即返回；--timeout 600 限时等待）
./scripts/pause-match.sh
./scripts/pause-match.sh --no-wait
```

> 暂停脚本等待期间按 `Ctrl+C` 仅退出前台等待视图，不会中断正在排空的后台对局进程；后续可随时再次执行暂停脚本继续等待。仅在进程异常卡死时使用 `-Force` / `--force` 强制终止。

## 3. 复盘归档与时延诊断（`timing-report`）

### 3.1 采集与离线分析

```powershell
# 仅分析客户端本地轨迹
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace

# 联合归档复盘计算跨席位响应耗时
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace --replay-dir logs\replays

# 结合房间规则配置导出每决策窗口预算明细 CSV
.\bin\hachimitsu.exe timing-report `
  --trace-dir logs\trace `
  --replay-dir logs\replays `
  --budget-config budget_config.json `
  --budget-csv logs\window_budgets.csv
```

报告核心关注项：
- **轨迹完整性**：`complete and lossless` 等于文件数且 `reported dropped records: 0`。
- **调度健康度**：`Suppressed watermarks`、`phase_probe` / `chi_recheck` 及 `State anomalies`（`regressed`、`unknown round`、`seat mismatch`）。
- **HTTP 304 命中率与最慢 5 次 Pass**：区分瓶颈来自网络 RTT、读闸排队还是本地决策。

### 3.2 RL 推理 10 桌并发延迟压测

验证模型在模拟线上 10 桌并发下的实时决策延迟（P50 / P95 / P99 / Max）：

```powershell
$env:HACHIMITSU_TEST_ONNX = (Resolve-Path models\rl_champion.onnx).Path
go test -v -run=^$ -bench=BenchmarkRLDecisionLatencyMatrix -benchtime=1x ./internal/rlinfer
Remove-Item Env:HACHIMITSU_TEST_ONNX
```

## 4. 离线仿真与基准评测（`mathbench`）

### 4.1 参数一览

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-version` | `false` | 打印 `mathbench 0.2.0` 并退出 |
| `-mode` | `selfplay` | `selfplay`（4×V8 自博弈）、`2v2`（同牌山镜像 2v2 复式）或 `1v3`（4 席位轮换 1v3 复式，仅 CPU） |
| `-opponent` / `-baseline` | CPU:`greedy` / GPU:`tsumogiri` | `2v2` 对手：`greedy`（仅 CPU）、`tsumogiri`、`v8`、`opp_shiye`、`opp_youmiya`、`opp_aaa` |
| `-candidate-onnx` | `""` | 候选 RL ONNX 模型路径（CPU `2v2` / `1v3`） |
| `-baseline-onnx` | `""` | 对照基线 RL ONNX 模型路径（CPU `2v2` ONNX-vs-ONNX） |
| `-ort-provider` | `cpu` | ONNX Runtime 执行提供程序（`cpu` / `openvino` / `openvino-gpu` / `openvino-cpu` / `cuda` / `auto`，默认读取 `HACHIMITSU_ORT_PROVIDER`） |
| `-opps` | `opp_shiye,opp_youmiya,opp_aaa` | CPU `1v3` 模式的 3 个对手（逗号分隔，支持内置预设名或 `.onnx` 路径混排） |
| `-shuffle-seats` | `true` | 在 `1v3` 的 10 桌赛室内部按桌确定性打乱对手相对顺序与候选席位 |
| `-rounds` | `16000` | 目标总小局数（自动换算为 8 圈整数场） |
| `-seed` | `2026120501` | 确定性起始种子（CPU 与 GPU 同源） |
| `-workers` | `GOMAXPROCS` | CPU 并发协程数 |
| `-youcaibikao` | `false` | 启用“有财必考”规则变体 |
| `-gpu` | `false` | 启用 GPU 加速后端（Windows CUDA/NVRTC 或 Linux Intel SYCL，纯数学 V8，与 `-candidate-onnx` 互斥） |
| `-gpu-device` / `-gpu-batch` | `0` / `0` | GPU 设备序号与单批种子数（`0` 为自动安全分块） |

### 4.2 常用评测命令

```powershell
# 1. RL 冠军 vs 冻结 V8（CPU 2v2 同牌山复式）
.\bin\mathbench.exe -mode 2v2 -candidate-onnx models\rl_champion.onnx -baseline v8 -rounds 16000 -seed 20261299

# 2. RL 候选模型 vs 旧冠军（CPU 2v2 ONNX-vs-ONNX）
.\bin\mathbench.exe -mode 2v2 -candidate-onnx models\cand.onnx -baseline-onnx models\rl_champion.onnx -rounds 16000 -seed 20261299

# 3. RL 冠军 1v3 混桌复式（预设对手与自定义 ONNX 可自由混排）
.\bin\mathbench.exe -mode 1v3 -shuffle-seats `
  -candidate-onnx models\rl_champion.onnx `
  -opps opp_shiye,opp_youmiya,opp_aaa -rounds 16000 -seed 20261301

# 4. 纯数学 V8 CUDA GPU 自博弈
.\bin\mathbench.exe -gpu -mode selfplay -rounds 16000 -seed 2026120501
```

### 4.3 10 桌赛室统计与 CUDA 排障
- **10 桌赛室统计（`RoomStats`）**：每 10 个连续独立种子聚合成一个赛室块，输出 `RoomDiff`、`RoomSE`、95% Student-$t$ 置信区间、`RoomPairW`、`RoomRankPairW`、`Room1st`、`Room4th`。
- **Windows CUDA 缓存**：位于 `%LOCALAPPDATA%\hachimitsu-gpu-cache\`；若提示 `nvrtc64_*.dll not found`，设置 `HACHIMITSU_NVRTC_DIR` 指向包含 `nvrtc64_*.dll` 与 `nvrtc-builtins64_*.dll` 的目录（如 CUDA Toolkit `bin` 或 PyTorch `torch\lib`）。
- **Linux Intel GPU SYCL 缓存**：位于 `~/.cache/hachimitsu-gpu-cache/`；首次运行 `./bin/mathbench -gpu` 时若未找到预编译的 `bin/libhachimitsu_sycl.so`，会自动调用项目 `.conda` 或 `PATH` 中的 `icpx -fsycl` 编译并缓存，亦可提前执行 `./scripts/train-rl.sh sycl` 预构建。

## 5. 离线 RL 数据、训练与导出工具链

### 5.1 数据集与实盘牌谱工具（`cmd/rldata`）

```powershell
# 生成 Stage-1 V8 软 EV + Oracle 训练分片（自动 95/5 划分 train_/val_）
.\bin\rldata.exe -mode generate -out data\v8_distill -matches 15000 -seed 1000001 -val-ratio 0.05

# 统计实盘牌谱胜率/番型/对手排行
.\bin\rldata.exe -mode analyze-replays -replay-dir logs\rl_v51_100rooms\replays

# 切片行为审计（可选加载 ONNX 模型做反事实动作对比）
.\bin\rldata.exe -mode slice-audit -replay-dir logs\rl_v51_100rooms\replays -model models\rl_champion.onnx

# 导出实盘高段对手行为克隆分片（支持 v5-strict 与 v6 确定性切分）
.\bin\rldata.exe -mode export-replays -replay-dir logs\rl_v51_100rooms\replays -split-profile v6 -out data\live_v6
```

### 5.2 训练与端到端脚本（`scripts/train-rl.ps1` / `rl/`）

```powershell
# 一键编译全部二进制
.\scripts\train-rl.ps1 -Phase build

# 分阶段运行 Stage-1 蒸馏 / Stage-2 完整局 PPO / 盲测门禁
$env:PYTHON_EXE = "python"
.\scripts\train-rl.ps1 -Phase generate -Stage1Matches 15000
.\scripts\train-rl.ps1 -Phase stage1 -Stage1Epochs 12
.\scripts\train-rl.ps1 -Phase stage2 -League v5 -PPOIterations 400
.\scripts\train-rl.ps1 -Phase eval -ModelPath models\rl_champion.onnx -EvalRounds 32000
```

### 5.3 ONNX 导出与 PyTorch-vs-Go 数值一致性门禁

任何待上线模型必须通过 ONNX 适配器折叠导出与 Go 零 CGO ORT 逐样本一致性校验（`max_diff < 1e-4` 且 `argmax` 100% 一致）：

```powershell
# 1. 导出 ONNX 并生成二进制对齐夹具（自动读取 checkpoint 中的 schema_version）
python rl\export_onnx.py `
  --ckpt checkpoints\champion\rl_champion_v51.pt `
  --use-ema `
  --out models\rl_candidate.onnx `
  --parity-out models\rl_candidate_parity.bin `
  --model-id rl_v51

# 2. 运行 Go 零 CGO ORT 逐位一致性测试
$env:HACHIMITSU_TEST_ONNX   = (Resolve-Path models\rl_candidate.onnx).Path
$env:HACHIMITSU_TEST_PARITY = (Resolve-Path models\rl_candidate_parity.bin).Path
go test -v ./internal/rlinfer -run TestGoORTParityWithPyTorch
Remove-Item Env:HACHIMITSU_TEST_ONNX, Env:HACHIMITSU_TEST_PARITY
```

### 5.4 高吞吐 GPU 10 桌复式评测（`cmd/gpueval` + `rl/eval_v6_gpu.py`）

当本地已构建 `bin\gpueval.exe` 与 `checkpoints\live_v6\live_v6_shared.pt` 时，可在 RTX GPU 上以数万小局/秒的吞吐对两个策略进行严格同牌山、同对手阵容的配对比较（支持 `compare`、`ab`、`factorial` 模式）：

```powershell
python rl\eval_v6_gpu.py `
  --mode compare `
  --base-ckpt checkpoints\champion\rl_champion_v51.pt `
  --cand-ckpt checkpoints\ppo\latest.pt --cand-ema `
  --room-blocks 400 --seed 20278001 --out-dir logs\gpueval_compare
```
