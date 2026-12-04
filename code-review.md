# Hachimitsu 杭州麻将 Bot Code Review 报告

> 本文保留原审查意见，不是最终实施清单。复核后的修复取舍、ETag 验收和各窗口实测余量见[稳定性验收](docs/measurements/2026-12-04-stability/README.md)。特别地，P2-4 所提同序号放行补丁会重放不确定动作，未采用；P3-9a 的正式赛事与牌技扩展不属于此次修复。

- **审查日期**：2026-12-04
- **代码基线**：`1edc965` (`Merge pull request #1 from TzeHimSung/codex/go-tsumogiri-bot`)
- **对照规范**：AI杭州麻将官方规则（`https://www.aihangma.com/rules`）、接入指南（`https://www.aihangma.com/portal/guide`）与赛事流程（`https://www.aihangma.com/portal/flow`）
- **静态与测试基线**：
  - `go vet ./...`：通过
  - `go test -race -count=1 ./...`：全部通过（无数据竞争告警）
  - 各包语句覆盖率：

| 包 | 语句覆盖率 |
| --- | ---: |
| `internal/platform` | 91.0% |
| `internal/timingreport` | 90.6% |
| `internal/bot` | 89.0% |
| `internal/routecheck` | 86.5% |
| `internal/timing` | 74.1% |
| `cmd/hachimitsu` | 53.0% |

---

## 总体评价与值得保留的设计

项目整体工程质量较高，纯 Go 1.24 标准库零第三方依赖，包职责划分清晰。以下关键不变量在后续修复与扩展中应严格保留：

1. **安全与隐私边界严格**：不落盘凭据文件、不接受命令行 Token、上游响应体/URL 不进入错误消息、错误码经白名单过滤（`safeCode` / `timing.SafeCode`）、诊断文件对 `game_id` 与机器 ID 做 SHA-256 哈希。
2. **防止 HTTP/2 静默重放 `POST`**：`internal/platform/client.go:306-315` 对空体 `POST` 传入 `io.NopCloser(strings.NewReader(""))` 并设置 `req.GetBody = nil`，确保动作与匹配请求不会在传输层被静默重发。
3. **严谨的测量与对齐设计**：全链路单调时钟分段统计、异步非阻塞 JSONL 落盘、严格的墙钟/单调钟一致性校验与保守跨席复盘对齐。

---

## 问题清单与修复方案

### P1 — 并发与实盘稳定性问题

#### [P1-1] 多桌并发下 `slog` 与 `timing.Recorder` 共享未同步的 `io.Writer`

- **位置**：
  - [cmd/hachimitsu/main.go](cmd/hachimitsu/main.go#L83-L88)
  - [internal/timing/recorder.go](internal/timing/recorder.go#L285-L290)
  - [internal/timing/recorder.go](internal/timing/recorder.go#L305-L309)
- **问题与影响**：
  `runIO` 将同一个 `out` 同时交给 `slog.NewTextHandler(out, nil)` 和 `timing.Open(*dir, summary)`。`slog` 与 `timing.Recorder` 各自维护不同的互斥锁（`slog` 内部锁 vs `rec.printMu`）。在 10 桌并行的 `match-once` 场景中，一桌结束调用 `timing.GameDone` 逐行输出耗时汇总表时，其他桌的 `action sent` / `action acknowledged` 日志会并发穿插进多行表格导致输出错乱；若传入非线程安全的 `io.Writer`（如测试辅助函数 `run()` 中的 `*bytes.Buffer`），则会触发真实的数据竞争。
- **可行修复方案**：
  1. 在 `cmd/hachimitsu/main.go` 中引入轻量级线程安全包装器 `lockedWriter`，统一序列化对 `out` 的写入：
     ```go
     type lockedWriter struct {
         mu sync.Mutex
         w  io.Writer
     }

     func (l *lockedWriter) Write(p []byte) (int, error) {
         l.mu.Lock()
         defer l.mu.Unlock()
         return l.w.Write(p)
     }
     ```
     在 `runIO` 入口用 `out = &lockedWriter{w: out}` 包装后再传给 `slog.NewTextHandler` 与 `timing.Open`。
  2. 同时在 `internal/timing/recorder.go` 的 `GameDone` 和 `Close` 中，先将整张汇总表写入局部 `bytes.Buffer`，再通过单次 `r.output.Write(buf.Bytes())` 原子写出，彻底避免多行表格被其他日志截断。
- **验证方法**：
  在 `cmd/hachimitsu/main_test.go` 中新增并发测试，传入共享 `*bytes.Buffer`，并发执行 `slog` 日志与多桌 `timing.GameDone`，在 `go test -race` 下验证零竞争且每张汇总表行完整不交错。

---

#### [P1-2] `adaptive` 模式下多桌房间轮询退化为高频轮询，且复用测试房持续触发多余 `GET /api/me`

- **位置**：
  - [internal/bot/room.go](internal/bot/room.go#L126-L146)
  - [internal/bot/room.go](internal/bot/room.go#L222-L235)
- **问题与影响**：
  1. `roomInterval` 在 `adaptive` 分支仅在 `tableM > 0 && active == tableM` 时才降至 `2s`，否则回到 `150ms`（约 `6.7 req/s`）。在 10 场 × 8 局的 `match-once` 中，一旦最早打完的第 1 桌退出（`active` 由 10 降为 9，但 `seen` 已是 10），房间轮询会在剩余数分钟内持续以 `150ms` 高频请求 `GET /api/tournaments/{id}`（比 `legacy` 模式的 `450ms` 还快 3 倍），可能触碰平台每房间 `5/s` 限流。
  2. 实服 `my_games` 返回裸游戏 ID 字符串；当复用测试房内存在历史已结束场次 ID 时，它们永远不会加入 `seen`，导致第 223 行 `slices.ContainsFunc(d.MyGames, ...)` 在每次轮询中恒为 `true`，即使所有 `M` 桌都已接入，仍每次额外发送一次 `GET /api/me`。
- **可行修复方案**：
  1. 调整 `roomInterval` 的 `adaptive` 判断条件：利用 `seen` 只记录本轮实际拉起过的在打场次（不记录历史已结束场次）的特性，当 `tableM > 0 && seen >= tableM && active > 0` 时保持 `2 * time.Second`；仅在尚未发现全部场次（`seen < tableM`）或所有桌已结束等待房间终态（`active == 0`）时使用短间隔（且建议在 `active == 0 && seen >= tableM` 时采用 `r.roomPoll` 如 `450ms`，避免超过 `5/s`）：
     ```go
     if status == "running" {
         if r.pollMode == "adaptive" {
             if tableM <= 0 {
                 tableM = rulesM
             }
             if tableM > 0 && seen >= tableM {
                 if active > 0 {
                     return 2 * time.Second
                 }
                 return r.roomPoll
             }
             return fast
         }
         ...
     }
     ```
  2. 在 `followWithRules` 第 223 行调用 `/api/me` 前增加已全量接入判断：仅当 `tableM <= 0 || len(seen) < tableM` 时才针对未见过的裸 ID 调用 `GET /api/me` 核对 `active_games`（这样既兼容开赛瞬间 `/api/me` 延迟出现新桌的 `TestPrivateReadyImmediatelyDiscoversTenOpeningWindows`，又能完全消除复用测试房中的多余 `/api/me` 请求）。
- **验证方法**：
  更新 `internal/bot/poll_test.go` 中的 `TestAdaptiveRoomPollTracksAttachedNotHistoricalTables` 断言，并新增回归测试验证：
  - 10 桌中先结束 1 桌时，`roomInterval` 保持 `2s`；
  - `my_games` 包含历史裸 ID 且已接入 `M` 桌后，不再继续请求 `GET /api/me`。

---

#### [P1-3] SSE 重连退避 `delay` 永不重置，且异常退出缺少告警日志

- **位置**：[internal/bot/game.go](internal/bot/game.go#L61-L97)
- **问题与影响**：
  `notices()` 中的重连退避 `delay` 从 `250ms` 每次翻倍到上限 `8s`，但在 SSE 成功建立并收到有效通知帧后从未重置。8 局比赛周期较长，经历数次偶发代理断开或空闲重连后，后续每一次断线都会固定等待 8 秒，导致该桌长时间丧失 SSE 推送。同时，遇到 `403`/`404` 等非临时错误直接静默 `return`，无任何日志提示；遇到 `errProtocol`（`apiError(err) == nil`）则会静默无限重试。
- **可行修复方案**：
  1. 在 `notices()` 每次 `Notify` 返回后，若本次连接收到过有效帧（即 `!firstFrame`），将 `delay` 重置为 `250 * time.Millisecond`：
     ```go
     if !firstFrame {
         delay = 250 * time.Millisecond
     }
     ```
  2. 在遇到非临时错误退出时打 `r.log.Warn("notify stream stopped", "game", id, "err", err)`，便于排查 SSE 退化。
  3. 对非传输层的 `errProtocol` 单独计数并打告警日志（可退避重试，但应明确记录异常原因；若连续多次协议错误则停止重试并降级到轮询兜底）。
- **验证方法**：
  在 `internal/bot/recovery_test.go` 新增测试：模拟 SSE 连接正常推送 1 帧后断开连续发生 6 次，断言每次重连退避保持在 `250ms` 量级而不会膨胀至 `8s`。

---

### P2 — 边界状态机与时钟鲁棒性

#### [P2-4] 动作结果未确认（`last.uncertain`）时，同 `seq` 静默换窗会被错误跳过

- **位置**：
  - [internal/bot/game.go](internal/bot/game.go#L231-L234)
  - [internal/bot/game.go](internal/bot/game.go#L243-L246)
- **问题与影响**：
  当某次动作提交返回 `504 ACTION_UNCONFIRMED` 或发生网络超时，代码置 `last.uncertain = true`。下一轮同步全量快照后，第 244 行先执行 `if last.uncertain && st.Seq <= last.submitted { continue }`，**未检查 `key.different(last.key)`**。若服务端在碰窗结束后以**相同 `seq`** 静默切换至 `response_chi`（仓库单测 `game_test.go:58` 和 `poll_test.go:205` 均明确覆盖了同 `seq` 静默换窗场景），Bot 会直接跳过吃窗，导致超时代过。第 232 行在非本人行动态清理 `last` 时也有类似条件限制。
- **可行修复方案**：
  1. 区分「序号倒退（旧副本）」与「同序号阶段前推」：
     ```go
     func forwardPhase(prev, next string) bool {
         return prev == "response_peng" && next == "response_chi"
     }
     ```
     将第 244 行改为：
     ```go
     if last.uncertain && (st.Seq < last.submitted || st.Seq == last.submitted && !forwardPhase(last.key.phase, key.phase)) {
         continue
     }
     ```
     这样既能严格防止同窗口或回退快照下的动作重放（保留 `TestActionRecoveryNeverReplays` 与 `TestUncertainSubmissionKeepsOriginalWatermark` 的全部安全保障），又不会在同 `seq` 静默 `response_peng -> response_chi` 时漏掉吃窗。
  2. 同步在第 232 行允许 `forwardPhase(last.key.phase, s.Phase)` 或 `s.Phase == "settled"` 时清理 `last`。
- **验证方法**：
  在 `internal/bot/recovery_test.go` 新增用例：在 `seq=20, phase="response_peng"` 下动作返回 `504 ACTION_UNCONFIRMED`，随后快照先返回 `(20, response_peng)`（断言不重放），再返回 `(20, response_chi)`（断言正常提交 1 次 `pass`）。

---

#### [P2-5] `r.cooldown` 使用墙钟 Unix 纳秒而非单调时钟，且已取消的等待仍消耗读取配额

- **位置**：
  - [internal/bot/runner.go](internal/bot/runner.go#L55-L85)
  - [internal/bot/runner.go](internal/bot/runner.go#L108-L116)
- **问题与影响**：
  1. `coolReads` 将截止时间存为 `time.Now().Add(d).UnixNano()`，`waitForRead` 用 `time.Unix(0, ...)` 还原。`time.Unix` 不含单调时钟读数：一旦 429 冷却期间发生 NTP/系统时间回拨（如回拨 10 秒），`cool.Sub(now)` 会瞬间拉长，将全部 10 桌的状态读取冻结 10 秒；墙钟前跳则会提前失效。
  2. 第 83 行在检查 `ctx.Err()` 之前就执行 `r.nextRead = time.Now().Add(67 * time.Millisecond)`，若协程唤醒时上下文已取消，会白白浪费全局 15/s 预算中的一个 67ms 时间槽。
- **可行修复方案**：
  1. 在 `internal/bot/runner.go` 定义包级单调基准 `var runnerEpoch = time.Now()`（兼顾单测中零值 `&Runner{}` 直接构造的兼容性），将 `r.cooldown` 改为存储相对 `runnerEpoch` 的单调纳秒数：
     ```go
     func (r *Runner) coolReads(d time.Duration) {
         if d <= 0 {
             return
         }
         until := int64(time.Since(runnerEpoch) + d)
         for {
             old := r.cooldown.Load()
             if old >= until || r.cooldown.CompareAndSwap(old, until) {
                 return
             }
         }
     }
     ```
     在 `waitForRead` 中改为通过 `coolRemain := time.Duration(r.cooldown.Load()) - time.Since(runnerEpoch)` 计算冷却剩余时长，全程严格单调。
  2. 在 `waitForRead` 跳出循环后先检查取消状态，再推进 `r.nextRead`：
     ```go
     if err := ctx.Err(); err != nil {
         return g, err
     }
     r.nextRead = time.Now().Add(67 * time.Millisecond)
     return g, nil
     ```
- **验证方法**：
  新增单测验证：
  - `coolReads` 设置冷却后 `waitForRead` 按单调间隔等待并正确归因 `g.cooldown`；
  - 传入已取消的 `ctx` 调用 `waitForRead` 不会推进 `r.nextRead`，紧随其后的正常调用无需多等 67ms。

---

#### [P2-6] `legacy` 模式未防护「`pending: true` 附带旧快照」的场景

- **位置**：
  - [internal/bot/game.go](internal/bot/game.go#L172-L176)
  - [internal/bot/game.go](internal/bot/game.go#L198-L201)
- **问题与影响**：
  `st.Pending == true` 且非终态时可能携带旧快照，不应据此授权新动作。当前第 172 行的守卫仅包裹在 `if adaptive` 中；当使用 `--poll-mode legacy` 时，只要响应同时带 `pending: true` 和非空 `snapshot`，就会绕过第 198 行（只判断 `st.Snapshot == nil`）直接进入 `Decide(*s)` 并在旧牌面上发起动作。
- **可行修复方案**：
  将第 172 行提升为 `adaptive` 与 `legacy` 共用逻辑，并移除冗余的第 198–201 行分支：
  ```go
  if st.Pending && !st.Finished && st.Status != "finished" && st.Status != "closed" {
      if adaptive {
          plan.observe(st, dispatched, observed, clockSource)
      }
      carry = clock.through(prior)
      continue
  }
  ```
- **验证方法**：
  将 `internal/bot/poll_test.go` 的 `TestAdaptiveNeverActsOnPendingSnapshot` 改为参数化遍历 `[]string{"adaptive", "legacy"}`，确认两种模式在收到 `pending: true` + `snapshot` 时均零动作提交。

---

#### [P2-7] HTTP/2 已建连后 `Warmup(ctx, 22)` 触发无意义突发并发，重试时整批重放

- **位置**：
  - [internal/bot/room.go](internal/bot/room.go#L69-L75)
  - [internal/bot/room.go](internal/bot/room.go#L84-L91)
  - [internal/platform/client.go](internal/platform/client.go#L155-L179)
- **问题与影响**：
  `Runner.Run` 在第 20 行已经先调用了 `r.client.Me(ctx)`。在支持 HTTP/2 的官网（实测 100% 为 HTTP/2）上，这 1 次请求已经建立了复用的 TCP+TLS+H2 连接。随后 `match-once` 再调用 `Warmup(ctx, 22)` 只会在同一条 H2 连接上并发打出 22 个 `GET /api/me`，并不增加物理连接数；一旦其中 1 个请求偶发失败，`retryRead` 会把全部 22 个并发请求整批重来。而在 HTTP/1.1 代理场景下，短时间连续重跑 3 次 `match-once` 就会消耗 66 条新连接，超过平台每账号 **64 条**的新连接突发预算（`429 NEW_CONNECTION_LIMIT`）。
- **可行修复方案**：
  1. 在 `platform.Client` 上增加 `h2 atomic.Bool`，在 `request()` 收到 `res.ProtoMajor == 2` 时置为 `true`，并暴露只读方法 `func (c *Client) IsHTTP2() bool`。
  2. 在 `Runner.warm` 中：
     - 若 `r.client.IsHTTP2()` 为 `true`，直接跳过多并发预热（首个 `Me` 已完成冷启动与 H2 建连）；
     - 仅在 HTTP/1.1 下执行并发预热，且对单次 `Warmup` 内的单条失败不整批重试（只补足未成功数量，或将预热失败按轻量重试且控制上限 ≤ 16）。
- **验证方法**：
  在 `internal/platform/client_test.go` 与 `internal/bot/room_test.go` 中增加用例：对启用 HTTP/2 的本地 TLS 服务运行 `match-once`，断言不触发 22 路并发 `/api/me` 突发；对 HTTP/1.1 服务保持多连接池预热生效。

---

### P3 — 诊断报告、解析细节与平台演进缺口

#### [P3-8a] `timingreport` 静默丢弃 `state.regressed` 与 `state.unknown_round` 调度事件

- **位置**：
  - [internal/bot/poll.go](internal/bot/poll.go#L71-L79)
  - [internal/bot/game.go](internal/bot/game.go#L180-L185)
  - [internal/timingreport/report.go](internal/timingreport/report.go#L98-L106)
  - [internal/timingreport/report.go](internal/timingreport/report.go#L367)
- **问题与影响**：
  `pollPlan.observe` 会在快照序号回退或局号未知时发出 `scheduler` 类型的 `state.regressed` 和 `state.unknown_round` 事件，但 `timingreport/report.go` 的 `switch` 仅计入 `sse.stale` / `sse.covered` / `probe.armed` / `probe.merged`，把前两类异常事件彻底忽略，排障时无法从报告中看到快照回退或局号缺失。
- **可行修复方案**：
  在 `report.go:100` 的 `switch e.Op` 中补充 `"state.regressed", "state.unknown_round"`，并在 `localReport` 第 367 行调度摘要中展示（例如 `anomalies: regressed %d, unknown round %d`）。
- **验证方法**：
  在 `internal/timingreport/report_test.go` 的 `TestSchedulerDiagnosticsRemainCompatibleAndRedacted` 中加入这两类事件，验证报告正确计数且不泄露未白名单字段。

---

#### [P3-8b] 复盘解析器对 `timeout{kind:"discard"}` 的窗口锚定在自动胡场景下会污染前一手弃牌

- **位置**：[internal/timingreport/replay.go](internal/timingreport/replay.go#L172-L186)
- **问题与影响**：
  解析 `timeout` 且 `data.kind == "discard"` 时，代码直接取 `r.windows[len(r.windows)-1]` 而非 `r.current`。根据杭州麻将规则，出牌思考超时若可胡会**自动胡**；若超时事件发生在 `tile_drawn` / `hu` 之后（此时 `r.current == nil`）或早于 `tile_discarded`，`r.windows[len(r.windows)-1]` 会误抓**上一手的有效弃牌窗口**，并因座位号不匹配将其错误标为 `w.unsafe = true`，导致本可正常对齐的上一手跨席过牌被排除。
- **可行修复方案**：
  改为锚定当前活跃窗口 `r.current`：
  ```go
  case "discard":
      rp.auto++
      if w := r.current; w != nil && (seat == -1 || w.seat == seat) && !w.auto {
          w.auto = true
      } else {
          if r.current != nil {
              r.current.unsafe = true
          }
          rp.unanchoredAuto++
      }
  ```
  当 `r.current == nil`（例如抽牌后自动胡超时）时，仅递增 `rp.unanchoredAuto`，绝不回溯污染上一手的已完成弃牌窗口。
- **验证方法**：
  在 `internal/timingreport/report_test.go` 新增复盘用例：Seat 0 正常弃牌并被 Seat 1 过牌，随后 Seat 1 `tile_drawn` → `hu` → `timeout{kind:"discard"}`，断言 Seat 0 的弃牌仍能正常跨席配对。

---

#### [P3-8c] SSE 流在 `io.EOF` 时派发未以空行结束的残帧，误将 TCP 截断归类为协议错误

- **位置**：[internal/platform/notify.go](internal/platform/notify.go#L136-L144)
- **问题与影响**：
  遇到 `io.EOF` 时，代码对未遇到空行分隔符的 `data` 仍调用 `dispatch(false)`。按照 WHATWG SSE 规范，未以空行结束的缓冲帧视为未完整传输应丢弃；当前实现若在 JSON 中间发生网络断流，会因 `json.Unmarshal` 失败返回 `errProtocol` 而非 `ErrTransport`（`errNotifyEOF`），导致诊断和调用方误判为服务端协议错误而非传输中断。
- **可行修复方案**：
  移除 `io.EOF` 分支中的 `dispatch(false)` 调用，直接返回 `errNotifyEOF`（`ErrTransport`）：
  ```go
  if err != nil {
      if !errors.Is(err, io.EOF) {
          return ioErr(readError(ctx, err, span))
      }
      return errNotifyEOF
  }
  ```
  （若需保留对极端非规范服务在无尾部空行时直接关闭 `closed:true` 的兼容，也应仅在 JSON 合法且 `n.Closed == true` 时返回 `nil`，而 JSON 解析失败一律归为 `errNotifyEOF` 而非 `errProtocol`。）
- **验证方法**：
  在 `internal/platform/notify_test.go` 新增 `truncated-json-eof` 用例（如 `data: {"seq":3` 后直接 EOF），断言返回错误满足 `errors.Is(err, ErrTransport)`。

---

#### [P3-8d] `timing.SafeCode` 白名单缺少 9 个平台正式 §2.3 错误码

- **位置**：[internal/timing/recorder.go](internal/timing/recorder.go#L212-L218)
- **问题与影响**：
  对照 AI杭州麻将接入指南 §2.3，当前白名单缺少：`PORTAL_BINDING_REQUIRED`、`GAME_NOT_FINISHED`、`METHOD_NOT_ALLOWED`、`TOURNAMENT_CLOSED`、`TOURNAMENT_REGISTRATION_CLOSED`、`NOT_QUALIFIED`、`AUTO_MATCH_ONLY`、`OPERATION_UNCONFIRMED`、`SESSION_REVOKED`。触发时诊断日志中 `code` 字段会被清空为空串。
- **可行修复方案**：
  在 `timing.SafeCode` 的 `case` 列表中补齐上述 9 个官方标准错误码，并保持对未知/自定义错误码的拒绝策略不变。
- **验证方法**：
  在 `internal/timing/recorder_test.go` 中补充表驱动测试，校验全部官方 §2.3 错误码放行且任意非白名单大写串（如 `PRIVATE_ROOM_123`）仍返回 `""`。

---

#### [P3-8e] 其余防御性与可测性小问题

- **位置与问题**：
  1. [internal/timing/recorder.go](internal/timing/recorder.go#L189-L192)：`startRecorder` 在启动 `go r.write(detail)` 前向 `r.queue` 发送 `start` 事件；虽然外部 `Open` 传入 `capacity=2048`，但内部函数若传入 `capacity <= 0` 会立即死锁。
  2. [internal/timing/host_other.go](internal/timing/host_other.go#L10-L16)：非 Windows 仅读取 `/etc/machine-id`，在 macOS 下返回空串，导致跨席报告判定 `"different or unknown host"`。
  3. [cmd/hachimitsu/main.go](cmd/hachimitsu/main.go#L23-L28)：硬编码 `const origin = "https://www.aihangma.com"` 使 `cmd/hachimitsu` 无法用本地 `httptest.Server` 端到端测试 `check`、`--compare-routes` 与 `test-room` 的退出码和输出格式（当前覆盖率 53.0%）。
- **可行修复方案**：
  1. `startRecorder` 中先执行 `capacity = max(capacity, 1)`，或先启动 `go r.write(detail)` 再发送 `start` 事件。
  2. 拆分 `host_darwin.go`（读取 `kern.uuid` 或 `IOPlatformUUID`）与 `host_linux.go`（保留 `/etc/machine-id` + `/var/lib/dbus/machine-id` 兜底），或明确文档说明跨席聚合仅支持 Windows/Linux。
  3. 在 `cmd/hachimitsu/main.go` 抽取 `runWithOrigin(ctx, origin, args, token, stdout, stderr)`，生产 `main()` 传入常量 `origin`，单测传入 `httptest.Server.URL` 覆盖全部 CLI 分支。
- **验证方法**：
  在 `cmd/hachimitsu/main_test.go` 补充 `check`、`check --compare-routes`（成功/401/429）、`test-room` 本地闭环测试，将 `cmd/hachimitsu` 覆盖率提升至 ≥ 85%。

---

#### [P3-9a] 平台协议数据结构与多阶段锦标赛演进缺口

- **位置**：
  - [internal/platform/types.go](internal/platform/types.go#L34-L89)
  - [internal/bot/room.go](internal/bot/room.go#L257-L259)
- **问题与影响**：
  当前仓库定位为摸切 + 全过基线 Bot，但对照刚刚验证的 AI杭州麻将官方协议，若要接入正式打牌策略或参加正式锦标赛，存在以下协议字段缺失：
  1. `Config` 缺少显式 `json` tag，且未解析 `BaseScore`、`YouCaiBiKao`、`StartAt`、`RegisterDeadlineAt`；
  2. `Snapshot` 未解析 `god`（`baotou`、`chain_count`、`catch_play`、`god_discarder_seat`）及 `waited_seat` / 庄家与得分信息，无法判定**抓打圈限制**、**爆头/财飘状态**与**有财必拷响**；
  3. `Action` 未定义 `Tiles []string`（`json:"tiles,omitempty"`），无法指定吃牌组合；
  4. `room.go` 仅识别 `registering`/`running`/`finished`/`closed`/`void`，若扩展到正式锦标赛的多阶段状态 `stage_done`/`stage_open` 会直接报 `unexpected room status` 退出。
- **可行修复方案**：
  1. 补全 `internal/platform/types.go` 的显式结构体定义（向后兼容，全用 `omitempty` / 指针或零值安全字段）：
     ```go
     type Config struct {
         Kind               string `json:"Kind"`
         M                  int    `json:"M"`
         Rounds             int    `json:"Rounds"`
         BaseScore          int    `json:"BaseScore"`
         YouCaiBiKao        bool   `json:"YouCaiBiKao"`
         PengTimeoutSec     int    `json:"PengTimeoutSec"`
         ChiTimeoutSec      int    `json:"ChiTimeoutSec"`
         DiscardTimeoutSec  int    `json:"DiscardTimeoutSec"`
         StartAt            int64  `json:"StartAt"`
         RegisterDeadlineAt int64  `json:"RegisterDeadlineAt"`
     }

     type GodState struct {
         Baotou           bool `json:"baotou"`
         ChainCount       int  `json:"chain_count"`
         CatchPlay        bool `json:"catch_play"`
         GodDiscarderSeat int  `json:"god_discarder_seat"`
     }
     ```
     注：`GodState` 反序列化时应仿照 `Snapshot.UnmarshalJSON` 将 `GodDiscarderSeat` 默认设为 `-1`，防止缺省 0 值误判为 0 号位打财神。
  2. 在 `Action` 中增加 `Tiles []string`（`json:"tiles,omitempty"`）。
  3. 若后续增加正式锦标赛命令（如 `tournament`），在 `room.go` 中处理 `stage_done` / `stage_open` 的阶段切换与重新 `ready` 流程（保持 `test-room` 严格拒收非私房的现有安全隔离不变）。
- **验证方法**：
  在 `internal/platform/client_test.go` 增加完整实服 JSON 夹具，验证 `Config`（含 `YouCaiBiKao`、`BaseScore`）、`Snapshot.God`（含缺失字段默认 `-1`）与 `chi` 的 `tiles` 编码。

---

#### [P3-9b] 未利用服务端 `GET /api/games/{id}/state?seq=0` 的 `ETag` / `304 Not Modified`

- **位置**：
  - [internal/platform/client.go](internal/platform/client.go#L245-L254)
  - [internal/platform/client.go](internal/platform/client.go#L334-L337)
  - [internal/bot/game.go](internal/bot/game.go#L162-L197)
- **问题与影响**：
  官方接入指南明确说明 `GET /api/games/{id}/state?seq=0` 会下发弱 `ETag: W/"s-..."`，携带 `If-None-Match` 且牌面未变时返回 `304 Not Modified`。当前客户端每次 220ms 兜底轮询（尤其是每局结束后长达 5 秒的 `settled` 停顿期与等待他家出牌期）都重新下载、解压并解析整份快照 JSON。
- **可行修复方案**：
  1. 在 `platform.Client` 新增带条件的快照读取方法（如 `StateConditional(ctx, id, etag) (State, newETag string, notModified bool, err error)`）：请求携带 `If-None-Match: <etag>`，在响应状态码为 `304 Not Modified` 时直接返回 `notModified = true` 而不进入 `apiError`。
  2. 在 `game.go` 的单桌循环内按桌缓存上一次有效全量快照与 `etag`；收到 `304` 时仅刷新 `pollPlan` 看门狗（避免重跑决策逻辑与重复反序列化）；在断线重连（`reconnect`）、动作 `409`/不确定恢复或 `gap` 时清空 `etag` 强制拉取无条件全量快照。
  3. **上线前必验项**：先在 1 场 × 1 局私房中实测确认服务端在静默 `response_peng -> response_chi` 换窗时 `ETag` 会发生变化；若实测 `ETag` 未覆盖无事件换窗，则在 `phase_probe` / `phase_retry` 时跳过 `If-None-Match` 强制拉全量。
- **验证方法**：
  在 `internal/platform/client_test.go` 与 `internal/bot/game_test.go` 中补充 `ETag` / `304` 与换窗变更测试，并在私房做一次脱敏对比验证带宽与 CPU 收益。

---

## 推荐修复顺序

| 阶段 | 涉及项 | 目标 |
| --- | --- | --- |
| **第一批（立即修复）** | P1-1、P1-2、P1-3 | 消除多桌并发输出竞争、10 桌中后段高频轮询风暴与长局 SSE 8s 断线卡顿 |
| **第二批（稳健性加固）** | P2-4、P2-5、P2-6、P2-7 | 加固同 `seq` 静默换窗恢复、单调时钟冷却、`legacy` 模式一致性和 H2 预热策略 |
| **第三批（诊断与协议演进）** | P3-8a–e、P3-9a–b | 补全诊断/复盘细节、CLI 测试覆盖率，并为接入完整杭州麻将 AI 策略准备好协议结构与 `ETag` 优化 |
