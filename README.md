# Hachimitsu 杭州麻将 Bot

一个进程代表一个席位。默认 `--strategy math` 使用纯数学 V8，不依赖机器学习或 Python。V8 在冻结 V7 上启用四项改动：按分支识别有效进张、对齐二向听过牌估值、按同一信念评估鸣后听牌杠，以及移除普通自摸对历史杠的额外番数估计。`--strategy tsumogiri` 用于通信对照：摸牌只打服务端给的 `drawn_tile`，响应窗口只提交 `pass`。

## 运行

需要 Go 1.24 或更新版本。以下命令适用于 Windows PowerShell：

```powershell
go build -trimpath -o bin/hachimitsu.exe ./cmd/hachimitsu
$env:MAJIANG_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host '席位令牌' -AsSecureString)).Password
.\bin\hachimitsu.exe check
```

| 命令 | 令牌 | 行为 |
| --- | --- | --- |
| `check` | 全局或私房席位令牌 | 只读身份和作用域；不报名、不就绪、不匹配。 |
| `test-room` | 一枚私房席位令牌 | 核实私房，读配置并就绪，跟随该房的全部在打场次。重连不会重开；站上已结束的房间直接退出。 |
| `match-once` | 全局令牌 | **计入公开榜单。** 默认只打一房；`--rooms N` 指定房数上限，`--target-elo N` 可在达标时提前停止。当前平台默认十桌并行、每桌八局。 |

目标积分默认关闭。启用后，开房前若已达标则不开房；每房完成后，只要确认同一账号积分已达标就停止，不必等已结算场次增加。积分低于目标时，只有确认场次增加才会开下一房。结算查询最多 8 次，通常间隔 2 秒，含重试共用 25 秒时限；积分未知或结算超时不会放行下一房。打房期间第一次 Ctrl+C 让已接下的房间完赛并完成配置的回放归档，不再开新房；第二次才强制取消。

[离线合房评测](cmd/mathbench/rooms.md)中的 `v8` 对应生产策略，参数与 `v8_cand` 相同。`v7`、`v7_final` 和 `v7_clean_core` 仍指向冻结 V7；历史实验预设不随生产默认变化。

私房首测：在官网「测试房间」设 **1 场 × 1 局**。打开四个终端，每个终端用上面的隐藏输入命令设置一枚不同的房间令牌，再执行 `.\bin\hachimitsu.exe test-room --strategy tsumogiri`。四席就绪后开赛，四家都严格摸切时应流局。不要用同一枚全局令牌冒充四席。需要公开匹配时才执行 `.\bin\hachimitsu.exe match-once`。

令牌只从当前进程的 `MAJIANG_TOKEN` 读取，不接受命令行令牌，不读取或生成凭据文件。使用后在对应终端执行 `Remove-Item Env:MAJIANG_TOKEN`。日志包含私房/场次标识，请勿公开原始日志；不要把真实令牌放进代码、聊天或版本库。

## 线路与换窗调度

默认采用 **adaptive 调度、env 线路**；不带新参数的命令即可使用。见[响应提速验收](docs/measurements/2026-11-28/README.md)。

```powershell
# 只读 /api/me，结果是 JSON；不会就绪或匹配
.\bin\hachimitsu.exe check --compare-routes
# 显式选择一条线路和一种调度，整个进程不切线
.\bin\hachimitsu.exe test-room --route env --poll-mode adaptive --trace-dir .\logs\speed-test
```

- `--route env` 是默认值，沿用 Go 的环境代理与 NO_PROXY。`--route direct` 仅让该进程不使用显式 HTTP 代理，官网可能看到本机出口 IP；它不修改 Windows、Clash、DNS 或 TLS 校验，也不保证绕开系统的透明网络层。
- `check --compare-routes` 为两条路线各建一个长连接池，冷请求单列，再交错做 20 对暖请求。只有直连样本全部有效、至少赢 15 对、中位数同时快至少 5 ms 和 15%、P95 不劣，才推荐 direct。若环境本已对官网直连，只做一次只读身份校验，不重复造样本。暖连接未复用、结果接近或样本不足均不推荐切换；身份或限流错误会停止测量。推荐只对当前网络有参考意义，普通开局不会自动探测或更改线路。
- `--poll-mode adaptive` 不为每个水位通知再读一次：已被本席全量快照覆盖的通知可合并；独立的 220 ms 兜底、重连和动作恢复仍保留。只有连续、完整的快照证明出现了新弃牌，才按本房的碰窗时长预安排一次读取；仍在同一窗口且有预算时，最多再核对一次。**预测只触发 GET，是否摸切或过牌仍完全以新快照为准**。全部桌继续共用每秒 15 次状态读取上限。
- `--poll-mode legacy` 保留原来的 SSE 与定时补读节奏。两种模式均兼容原日志；新日志另列线路、调度、跳过的旧水位和换窗检查次数。比较体感优先看同一阶段的「弃牌 → 对手首次确认窗口」；不要把发送侧时钟、旧水位或固定等待误当成单向网络耗时。
- 游戏命令可显式使用 `--state-cache etag`；默认 `off`。条件读取只复用同一席位、同一桌已验证的快照，`304` 仍推进原有调度和决策。重连或动作未确认、被拒绝或限流时，恢复读取不带旧标签。缓存不是提高请求频率的开关。

## 动作和回执

- 庄家首打没有独立的摸牌事件，照样认发牌快照。本人摸牌字段缺失会立即重读，仍缺就报异常，不猜手牌首尾。非本人回合、未进响应名单或处于局间结算时不发动作。
- 每场独立监听 SSE；通知仅用于唤醒读取，决策以全量快照为准。定时补读覆盖无事件的发牌/换窗和断线；同一账号进程内所有场次共享每秒最多 15 次状态读取，动作不在此队列中等待。
- 同一弃牌的碰窗和吃窗是两次不同的机会；别人提交动作导致序号变化，并不代表需要再过一次。动作超时或结果未确认时不重放原请求，先同步新局面。
- 日志中的 `action sent` 和 `action acknowledged` 分别记录提交尝试和成功回执。`sent_at` 是调用 HTTP 的时间；日志在请求返回后写出，不挡在发牌操作前面。`rtt_ms` 是提交到回执的时间，不是开窗到回执的时间。平台会让吃碰窗口固定走满，**不能用窗口是否提前关闭判断 Bot 有没有过牌**。断网时服务器仍可能超时代打或自动胡。

## 开发与验证

### 通信耗时与复盘

[首局实测报告](docs/measurements/2026-11-27/README.md)包含实服与本地分表、最慢五次过牌及同机四席时间线。

默认不创建诊断文件。每桌结束时显示动作耗时，进程退出时按接口、阶段和结果汇总。时间以毫秒显示，分位数是有界直方图的近似值；只有该阶段满 100 个样本才显示 P99。成功、拒绝、限流、取消和未确认不混算。

```powershell
# 四个终端仍然各用自己的私房令牌，但指定同一个新的诊断目录
.\bin\hachimitsu.exe test-room --trace-dir .\logs\private-01
# 此命令完全离线，不使用令牌；不提供复盘文件时仍有端内耗时和最慢 pass
.\bin\hachimitsu.exe timing-report --trace-dir .\logs\private-01 --replay .\logs\private-01\replay.json
```

`check` 和 `match-once` 也接受 `--trace-dir`，但开启诊断不会改变命令原有的入局行为。每进程独立 JSONL，带运行、决策周期及 HTTP 请求标识；经过确认的同一机会的重试由 `root_cycle`、`previous_cycle` 串联。阶段值在 `us` 中，以整数微秒计；系统时钟分辨率可能更低，测得 0 不表示没有执行。文件名不含账号或令牌。明细异步写入；结束摘要的 `detail_dropped` 不为零或文件缺少结束记录时，不要把该进程当成完整的跨席样本。

| 问题 | 看哪些数据 |
| --- | --- |
| 为什么看到机会后出牌慢？ | `action` 的 `observed_to_submit`；按 `cycle` 对照 `wake`、`gate`、`http`。区分 SSE、定时补读、开局和重新同步。 |
| 是在排队还是网络慢？ | `queue` 是取状态读取名额前的竞争，`pace` 是主动限速，`cooldown` 是服务端限流导致的实际等待，`backoff` 是重试退避。只有实际等待计入；不把同时生效的等待相加。 |
| HTTP 时间去了哪里？ | 分开看取得连接、写请求、等待首字节、读响应及流式解压、JSON 处理。DNS/TCP/TLS 属于取得连接的子项；复用或没有观测到的阶段留空，不填 0。等待首字节不是纯服务端处理时间。 |
| 整次过牌多长？ | 成功动作用 `wake_to_ack`；失败或未知结果用 `wake_to_result`。对于 SSE，起点是本次触发批次的首个通知，不是服务器开窗时间；旧通知可能早于使本次动作合法的状态。结合首末水位、快照序号和工作协程实际处理时间解读。SSE 首帧、水位合并、重连和连接存活分别统计，心跳不是操作提示。 |

同机四席对照使用**本次场次**的官方复盘事件 JSON（跨轮不要仅凭 batch 取上一局）；也可使用保留场次别名、局号、序号、动作类型、座位及超时类型的脱敏副本。只有能唯一对应到同一弃牌、同一响应阶段的记录才用于跨席计时。使用 A 的提交时刻而非其回执时刻作为起点：B 可能先于 A 的回执就看到窗口。不同主机、时钟跳变、缺失或歧义不会用“时间最近”强配。新诊断记录不复制鉴权头、原始 URL、原始私房标识、牌面或 HTTP 正文；门户导出的原始复盘和原有运维日志仍应保密。

### 窗口余量

同一轮十桌可一次性分析：把四个进程的 trace 放在同一目录，本轮每桌各放一份脱敏复盘到另一个目录。保留原有 `--replay FILE` 用法；多桌改用 `--replay-dir DIR`。可选的 `--budget-config FILE` 仅接受实测房的配置，例如 `{"tables":10,"fresh_private":true,"peng_timeout_sec":1,"chi_timeout_sec":1,"discard_timeout_sec":3}`。只有确知是四席从零就绪的新私房时才设为 `true`。`--budget-csv FILE` 要求一个尚不存在的输出文件。

```powershell
.\bin\hachimitsu.exe timing-report --trace-dir .\logs\study\traces --replay-dir .\logs\study\replays --budget-config .\logs\study\budget-config.json --budget-csv .\logs\study\opportunities.csv
```

先看分母、未出招、代打、回执不确定和丢失样本，再读 P5。私房的计算余量是“从可行动快照到最早可能截止，还扣掉本次完整动作 RTT”的保守下界；不是服务器公布的倒计时，也不是下一手的保证。无法确定主机标识（包括没有 `/etc/machine-id` 的非 Windows 系统）或开窗锚点时，不强配。单桌及十桌对照见[稳定性与窗口余量验收](docs/measurements/2026-12-04-stability/README.md)。

### 本地检查

```powershell
go test ./...
go vet ./...
go test -race -count=1 ./...
go test -v ./internal/bot -run TestTenLiveWindowsWithinDeadlineAndStateBudget -count=1
```

测试只连接本地模拟服务，不读真实令牌、不创建房间。策略入口是 `internal/bot/strategy.go` 中的 `Decide`；房间调度与每桌循环在同包，HTTP/gzip/SSE 和协议类型在 `internal/platform`。对照[官方接入指南](https://www.aihangma.com/portal/guide#guide-api)和[网络要求](https://www.aihangma.com/portal/guide#guide-network)。
