# Hachimitsu Go Bot Implementation Plan

> For agentic workers: implement the approved integration plan using test-driven development and independent review. Do not start public matchmaking as a test.

**Goal:** One executable controls one seat, always discards the actual drawn tile, and immediately passes every eligible response window.

**Architecture:** A standard-library player API client feeds a per-game decision loop. Room admission, state-read scheduling and a pure policy are separate from the HTTP wire format.

**Tech stack:** Go, net/http, encoding/json, httptest. No Python runtime or third-party dependencies.

---

- [x] In `internal/platform`, test and implement bearer/gzip requests, scopes, room discovery, snapshots, notifications, and single-attempt actions. Verify with `go test ./internal/platform`.
- [x] In `internal/bot`, table-test the draw/pass policy, same-window deduplication, ambiguous receipts, missing dealer draws, gap recovery, and independent games. Verify with `go test ./internal/bot`.
- [x] In `cmd/hachimitsu` and `internal/bot`, test routing for `check`, `test-room`, and `match-once`. Only the last command may create a public match; only a private scoped seat may ready a test room.
- [x] Exercise ten concurrent one-second windows behind a shared 15/s state-read budget and four separate private seats. Document credential injection, replay verification, failure modes and explicit match startup in `README.md`.
- [x] Format, run `go test ./...`, `go vet ./...`, build the CLI, and independently review the working tree.

## Live acceptance

One four-process, one-round private room was exercised on 2026-11-27. The live tournament returned `my_games` as a list of IDs and the room kind in `config.Kind`, unlike the SDK example. The parser now supports both representations, with a regression fixture.

The first round is **partial live evidence**, not an uninterrupted pass: before the fix the server auto-discarded 43 times. After reconnecting, the four clients received 21 discard and 85 pass acknowledgements and exited normally with a drawn round. The replay recorded the same 85 passes and no claims. No public match was started.
