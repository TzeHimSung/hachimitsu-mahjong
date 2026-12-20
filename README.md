# Hachimitsu Mahjong (`v0.2.0`)

`hachimitsu-mahjong` 是面向杭州麻将对战平台（`https://www.aihangma.com`）的零第三方 Go 依赖对战机器人、离线强化学习训练栈与高精度仿真评测平台。

项目采用**双引擎架构**，同时适配 **Windows + NVIDIA GPU（CUDA / NVRTC / CUDA Graph）** 与 **Linux + Intel GPU（PyTorch XPU / OpenVINO EP / oneAPI SYCL）**：
- **线上主力策略 — 离线强化学习模型（`--strategy rl`）**：基于 **Schema v3** 特征编码（`96×34` 牌面张量 + `4×24` 四家牌河序列 + `152` 全局标量 → `74` 离散动作）、V8 蒸馏热启动、实盘对手行为克隆（Live BC）与多风格联盟非对称 Oracle PPO 迭代训练；通过**跨平台动态加载 ONNX Runtime（`internal/rlinfer`）**直连 Windows `onnxruntime.dll`（零 CGO）或 Linux `libonnxruntime.so`（支持 CPU / Intel OpenVINO GPU / CUDA 执行提供程序），当前线上冠军模型为 **`RL v5.1`**（`models/rl_champion.onnx`，预训练权重已发布至 [Hugging Face: `tzehims/hachimitsu-mahjong-rl-v5.1`](https://huggingface.co/tzehims/hachimitsu-mahjong-rl-v5.1)）。
- **冻结参考核心 — 纯数学 V8 求解器（`--strategy math`）**：位于 `internal/mathai/` 的零权重贝尔曼动态规划（Bellman DP）与最优停时求解器，作为离线 RL Stage-1 软 EV 蒸馏教师、行为基准与 CPU/CUDA/SYCL 高吞吐仿真底座。
- **完整技术研究论文**：系统记录从零到 `v0.2.0+` 的架构演进、数学推导、离线 RL 训练、1,470 桌取证审计与 RL `v6` 证伪实验 — 见 [paper/main.pdf](paper/main.pdf)（LaTeX 源码：[paper/main.tex](paper/main.tex)）。

## 核心特性

- **零第三方 Go 依赖**：全部 Go 代码仅依赖标准库（Go `1.24+`）；Windows 下通过 `syscall.NewLazyDLL` 动态加载 `onnxruntime.dll` 与 `nvcuda.dll` / `nvrtc64_*.dll`（零 CGO），Linux 下通过 `dlopen` 动态加载 `libonnxruntime.so`（支持 OpenVINO / CUDA / CPU EP）与 oneAPI SYCL 内核库 `libhachimitsu_sycl.so`（零编译期三方链接依赖）。
- **端到端离线 RL 训练与评测栈（NVIDIA CUDA & Intel XPU 双架构）**：
  - **特征与环境一致**：线上推理（`internal/rlinfer`）、离线数据集服务（`cmd/rldata`）、向量化 PPO 环境（`cmd/rlenv`）与 GPU 复式评测器（`cmd/gpueval`）共用同一份 Go 特征编码器 `internal/rlfeat`（Schema `v3`，并向后兼容 `v1`/`v2` ONNX 模型）。
  - **跨平台零拷贝高速训练**：Go 与 PyTorch 之间通过跨平台命名共享内存（`internal/rlshm`：Windows `CreateFileMappingW` / Linux `/dev/shm` `mmap` + `rl/shm_bridge.py`）、统一设备抽象（`rl/device_utils.py`，自动选择 `cuda` / `xpu` / `cpu` 与 BF16 混合精度）与高速批推理执行器（`rl/v6_rollout.py`，NVIDIA CUDA Graph / Intel XPU BF16）实现高吞吐采样与 8 圈完整局联结回报训练。
  - **严格统计门禁**：提供 CPU/ORT 2v2 / 1v3 复式评测（`cmd/mathbench`，内置对手暗杠遮蔽与 10 桌随机席位轮换 `-shuffle-seats`）及 GPU 10 桌复式评测（`cmd/gpueval` + `rl/eval_v6_gpu.py`）。
- **高并发在线对局运行时**：基于 SSE 水位通知、HTTP/2 连接池、ETag 条件快照（`If-None-Match` / `304`）、四级优先级 14.3 req/s 共享限速读闸（`readGate`）、窗口边界探测（`phase_probe` / `chi_recheck`）、两阶段 `Ctrl+C` 优雅排空、目标 ELO 停机与自动复盘归档。
- **纯数学 V8 引擎与单源码双 GPU 后端**：精确 $O(1)$ 查表向听 DP + 贝叶斯牌墙后验 + 有序竞争风险 + 深度 2 贝尔曼回溯，以及 1 Warp/Sub-group (32 线程) = 1 桌的同源 GPU 内核（`internal/mathai/gpubench`：NVIDIA CUDA/NVRTC + Intel SYCL/Level-Zero）。

## 快速开始

### 1. 编译 Go 二进制

```powershell
go build -trimpath -o bin/hachimitsu.exe ./cmd/hachimitsu
go build -trimpath -o bin/mathbench.exe  ./cmd/mathbench
go build -trimpath -o bin/rldata.exe     ./cmd/rldata
go build -trimpath -o bin/rlenv.exe      ./cmd/rlenv
go build -trimpath -o bin/gpueval.exe    ./cmd/gpueval
```

或直接运行辅助脚本一键编译全部二进制：

```powershell
# Windows + NVIDIA GPU
.\scripts\train-rl.ps1 -Phase build
```

```bash
# Linux + Intel GPU (编译全部 Go 二进制及 SYCL GPU 内核库)
./scripts/train-rl.sh build-all
```

查看版本与帮助：

```powershell
.\bin\hachimitsu.exe --version
.\bin\hachimitsu.exe --help
.\bin\mathbench.exe -version
.\bin\mathbench.exe -h
```

### 2. 准备 ONNX Runtime（仅 `--strategy rl` / ONNX 评测需要）

`internal/rlinfer` 按以下优先级自动定位动态库（Windows 为 `onnxruntime.dll`，Linux 为 `libonnxruntime.so*`）：
1. 环境变量 `HACHIMITSU_ORT_LIB` / `HACHIMITSU_ORT_DLL` 指定的绝对路径；
2. 当前可执行文件同目录或 `bin/`；
3. 当前激活 Conda 环境（`$CONDA_PREFIX`）、项目内虚拟环境（`.conda/`）或本机 `miniconda3` / `anaconda3` 中的 `onnxruntime/capi/`；
4. 系统库搜索路径（`PATH` / `LD_LIBRARY_PATH`）。

可通过 `--ort-provider` 或环境变量 `HACHIMITSU_ORT_PROVIDER` 选择执行提供程序：`cpu`（默认，10 桌高并发低延迟稳态）、`openvino` / `openvino-gpu`（Intel Arc GPU FP32 加速）、`openvino-cpu`、`cuda`（NVIDIA GPU）或 `auto`。

### 3. 在线对局（`hachimitsu`）

在线命令统一从环境变量 `MAJIANG_TOKEN` 读取平台认证令牌（切勿将令牌写入命令行参数、仓库文件或日志）：

```powershell
$env:MAJIANG_TOKEN = "<your-token>"

# 1. 验证身份与路由延迟
.\bin\hachimitsu.exe check
.\bin\hachimitsu.exe check --compare-routes

# 2. 使用 RL 冠军模型加入私人测试房（需房间限定席位 Token）
.\bin\hachimitsu.exe test-room `
  --strategy rl --model models\rl_champion.onnx `
  --trace-dir logs\trace --replay-dir logs\replays

# 3. 使用 RL 冠军模型进行公开自动匹配（需全局 Token）
# 仅指定 --target-elo 时不限房数，打到达标分数或 Ctrl+C 优雅排空为止；也可配合 --rooms N 设上限（--rooms 0 同样为不限房数）
.\bin\hachimitsu.exe match-once `
  --strategy rl --model models\rl_champion.onnx `
  --target-elo 1750 `
  --trace-dir logs\trace --replay-dir logs\replays

# 4. 使用冻结纯数学 V8 策略进行在线对局
.\bin\hachimitsu.exe match-once --strategy math --rooms 1 --replay-dir logs\replays

# 5. 后台自动匹配与优雅暂停脚本（不占用前台终端，默认使用 RL 冠军模型）
# Windows PowerShell:
.\scripts\start-match.ps1 -Rooms 10 -TargetElo 1750
.\scripts\pause-match.ps1

# Linux Bash:
# ./scripts/start-match.sh --rooms 10 --target-elo 1750
# ./scripts/pause-match.sh

# 6. 离线生成通信时延与窗口预算报告（无需 Token）
.\bin\hachimitsu.exe timing-report --trace-dir logs\trace --replay-dir logs\replays
```

> 仅 `match-once` 会进入公开匹配队列。对 `test-room` 与 `match-once`，按一次 `Ctrl+C`（或发送 `SIGTERM` / 创建 `--drain-file`）进入优雅排空（完成已入局房间与复盘归档后退出），连续中断两次立即取消。

### 4. 离线评测与 RL 训练

```powershell
# RL ONNX 模型 2v2 复式对阵冻结 V8（CPU ORT）
.\bin\mathbench.exe -mode 2v2 -candidate-onnx models\rl_champion.onnx -baseline v8 -rounds 16000 -seed 20261299

# RL ONNX 模型 1v3 混桌复式评测（启用 10 桌席位洗牌）
.\bin\mathbench.exe -mode 1v3 -shuffle-seats `
  -candidate-onnx models\rl_champion.onnx `
  -opps opp_shiye,opp_youmiya,opp_aaa -rounds 16000 -seed 20261301

# 纯数学 V8 CUDA GPU 4×V8 大规模自博弈（Windows + NVIDIA GPU + NVRTC）
.\bin\mathbench.exe -gpu -mode selfplay -rounds 16000 -seed 2026120501

# 验证 Go 零 CGO ORT 与 PyTorch 逐位数值一致性（max_diff < 1e-4）
go test -v ./internal/rlinfer -run TestGoORTParityWithPyTorch
```

完整离线 RL 训练流水线（Stage-1 蒸馏、Live BC 对手建模、League PPO、ONNX 导出与 GPU 复式评测）详见 [docs/operations.md](docs/operations.md) 与 [scripts/train-rl.ps1](scripts/train-rl.ps1)。

## 仓库结构

```text
cmd/
  hachimitsu/            在线对战 CLI（math / rl / tsumogiri，支持 --ort-provider）与离线 timing-report 入口
  mathbench/             离线 CPU/CUDA/SYCL 仿真与 RL ONNX 2v2 / 1v3 复式评测 CLI
  rldata/                Stage-1 数据生成、实盘牌谱分析/切片审计/导出与 SHM 分片服务端
  rlenv/                 面向 PPO 的多核 Go 向量化对局环境（跨平台 SHM + TCP 控制面）
  gpueval/               面向 CUDA/XPU GPU 批推理的 10 桌复式评测环境服务端
internal/
  version/               统一版本号（0.2.0）与客户端标识（hachimitsu-go/0.2.0）
  mathai/                冻结纯数学 V8 规则、向听 DP、贝叶斯信念、求解器与 CPU 模拟器
    gpubench/            Windows CUDA/NVRTC 与 Linux Intel SYCL 双后端 Warp/Sub-group 引擎、EvalViews 与 10 桌统计
  rlfeat/                Schema v3（96×34 / 4×24 / 152 → 74）特征编码与特权 Oracle 编码
  rlinfer/               跨平台动态加载 ONNX Runtime 推理引擎（Windows 零 CGO / Linux dlopen，支持 CPU / OpenVINO / CUDA EP 与 Schema v1..v3 共存）
  rldata/                紧凑二进制帧格式（RawFrame）、实盘牌谱解析/切片审计/分片导出
  rlenv/                 高性能 8 圈对局状态机与多联盟向量化环境（League v1..v6）
  rlshm/                 跨平台命名共享内存（Windows CreateFileMappingW / Linux /dev/shm mmap）零拷贝通道
  benchpreset/           基于 V8 EV 偏置的多风格确定性基线对手（shiye / youmiya / aaa 等）
  bot/                   房间调度、游戏循环、math/rl/tsumogiri 策略适配器、四级读闸与复盘归档
  platform/              HTTP/2 平台客户端、SSE 通知流与 wire 协议类型
  routecheck/            只读 env/direct 双路由延迟对比探针
  timing/                低开销结构化 JSONL 耗时记录器与分位数统计
  timingreport/          离线时延报告、跨席位响应分析与窗口预算 CSV 生成器
rl/
  device_utils.py        统一设备抽象（自动选择 NVIDIA CUDA / Intel XPU / CPU、BF16 与跨平台路径）
  model.py               HangzhouActor（Schema v3）与非对称 OracleCritic（HL-Gauss）
  shm_bridge.py          PyTorch ↔ Go 零拷贝跨平台共享内存客户端（Windows / Linux `/dev/shm`）
  train_distill.py       Stage-1 V8 软 EV 蒸馏与 OracleCritic 预训练
  train_live_bc.py       LiveV5 实盘对手行为克隆训练脚本
  live_v6_model.py       单次批推理 UID/时代条件化 LiveV6 对手网络（可折叠至标准 ONNX）
  train_live_v6_bc.py    LiveV6 共享对手库训练与校准脚本
  v5_routing.py          RL v5/v5.1 选择性/双教师前向 KL 分类路由
  v51_dual_init.py       RL v5.1 双教师前向 KL 初始化与验证健康门禁
  v6_routing.py          RL v6 选择性/自适应 KL 路由
  v6_rollout.py          分桶 CUDA Graph 推理执行器（CUDAGraphPolicyRunner）与对手调度
  train_ppo.py           Stage-2 完整 8 圈联结回报 League PPO 训练主程序
  export_onnx.py         Actor 适配器折叠、ONNX 导出及 PyTorch-vs-ORT 夹具生成
  eval_v6_gpu.py         基于 cmd/gpueval 的高吞吐 10 桌 GPU 复式评测（compare / ab / factorial）
scripts/
  start-match.ps1        Windows 后台自动匹配启动脚本（支持局数、target-elo、脱离终端运行）
  start-match.sh         Linux 后台自动匹配启动脚本（nohup/setsid 脱离终端运行）
  pause-match.ps1        Windows 优雅排空暂停脚本（等待当前房间打完并归档后退出）
  pause-match.sh         Linux 优雅排空暂停脚本（等待当前房间打完并归档后退出）
  train-rl.ps1           Windows + NVIDIA GPU 端到端编译、数据生成、训练与评测流水线脚本
  train-rl.sh            Linux + Intel GPU（XPU / OpenVINO / SYCL）端到端编译与训练脚本
docs/
  architecture.md        系统与离线 RL 架构、包依赖图、在线运行时与 SHM 协议设计
  algorithm.md           纯数学 V8 求解器规格与离线 RL（v1 → v5.1）算法设计
  operations.md          生产部署、RL 推理运维、时延诊断与离线训练/评测手册
```

## 文档索引

- [paper/main.pdf](paper/main.pdf) — 全英文技术研究论文 PDF（LaTeX 源码：[paper/main.tex](paper/main.tex)）
- [Hugging Face (`tzehims/hachimitsu-mahjong-rl-v5.1`)](https://huggingface.co/tzehims/hachimitsu-mahjong-rl-v5.1) — `RL v5.1` 冠军模型预训练权重（ONNX + PyTorch SWA Checkpoint + 校验夹具）
- [CHANGELOG.md](CHANGELOG.md) — `0.1.0` 至 `0.2.0` 版本演进与变更记录
- [docs/architecture.md](docs/architecture.md) — 系统总览、包依赖图、在线运行时与离线 RL/CUDA 架构
- [docs/algorithm.md](docs/algorithm.md) — 纯数学 V8 规格与离线 RL 特征、网络、训练及演进说明
- [docs/operations.md](docs/operations.md) — 在线运行、ORT 配置、时延排障、`mathbench` 与全套 RL 工具链指南
