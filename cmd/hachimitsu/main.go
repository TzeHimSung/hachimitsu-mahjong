package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"sync"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/bot"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/platform"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/routecheck"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timingreport"
)

const usage = "Usage: hachimitsu check [--route env|direct | --compare-routes] [--trace-dir DIR]\n       hachimitsu test-room [--strategy math|rl|tsumogiri] [--model FILE] [--poll-mode legacy|adaptive] [--state-cache off|etag] [--route env|direct] [--trace-dir DIR] [--replay-dir DIR]\n       hachimitsu match-once [--strategy math|rl|tsumogiri] [--model FILE] [--rooms N] [--target-elo N] [--poll-mode legacy|adaptive] [--state-cache off|etag] [--route env|direct] [--trace-dir DIR] [--replay-dir DIR]\n       hachimitsu timing-report --trace-dir DIR [--replay FILE | --replay-dir DIR] [--budget-config FILE] [--budget-csv FILE]\nDefaults: strategy=" + bot.DefaultStrategy + ", rooms=1, target-elo=0 (off), route=env, poll-mode=" + bot.DefaultPollMode + ", state-cache=" + bot.DefaultStateCache + ". Set MAJIANG_TOKEN for player commands only. Only match-once enters public matchmaking. For either room command, Ctrl+C finishes the admitted room and archives configured replays; press twice to cancel."

const origin = "https://www.aihangma.com"

type lockedWriter struct {
	mu sync.Mutex
	w  io.Writer
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}

func run(ctx context.Context, args []string, token string, out io.Writer) int {
	return runIO(ctx, args, token, out, out)
}
func runIO(ctx context.Context, args []string, token string, stdout, out io.Writer) int {
	return runWithOrigin(ctx, origin, args, token, stdout, out)
}

func runWithOrigin(ctx context.Context, endpoint string, args []string, token string, stdout, out io.Writer) int {
	return runWithSignals(ctx, endpoint, args, token, stdout, out, nil)
}

func runWithSignals(ctx context.Context, endpoint string, args []string, token string, stdout, out io.Writer, interrupts <-chan os.Signal) int {
	if len(args) == 1 && (args[0] == "--help" || args[0] == "-h" || args[0] == "help") {
		fmt.Fprintln(stdout, usage)
		return 0
	}
	if len(args) == 0 || args[0] != "check" && args[0] != "test-room" && args[0] != "match-once" && args[0] != "timing-report" {
		fmt.Fprintln(out, usage)
		return 2
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dir := fs.String("trace-dir", "", "local timing directory")
	var report timingreport.Options
	route, poll := "env", bot.DefaultPollMode
	cache := bot.DefaultStateCache
	strategy := bot.DefaultStrategy
	modelPath := ""
	replayDir := ""
	rooms := 1
	targetELO := 0
	compare := false
	if args[0] == "timing-report" {
		fs.StringVar(&report.ReplayPath, "replay", "", "local replay JSON")
		fs.StringVar(&report.ReplayDir, "replay-dir", "", "directory of replay JSON files")
		fs.StringVar(&report.BudgetCSV, "budget-csv", "", "write per-opportunity budget CSV")
		fs.StringVar(&report.BudgetConfig, "budget-config", "", "local timing rules and provenance JSON")
	} else {
		fs.StringVar(&route, "route", "env", "fixed transport route")
		if args[0] == "check" {
			fs.BoolVar(&compare, "compare-routes", false, "read-only route comparison")
		} else {
			fs.StringVar(&strategy, "strategy", bot.DefaultStrategy, "decision strategy (math, rl, or tsumogiri)")
			fs.StringVar(&modelPath, "model", "", "path to Actor ONNX model (required when --strategy rl)")
			fs.StringVar(&poll, "poll-mode", bot.DefaultPollMode, "state scheduling mode")
			fs.StringVar(&cache, "state-cache", bot.DefaultStateCache, "full-state validation mode")
			fs.StringVar(&replayDir, "replay-dir", "", "save post-room replay event logs into directory")
			if args[0] == "match-once" {
				fs.IntVar(&rooms, "rooms", 1, "number of sequential public match rooms to play")
				fs.IntVar(&targetELO, "target-elo", 0, "stop matchmaking at this settled rating (0 disables)")
			}
		}
	}
	if err := fs.Parse(args[1:]); err != nil || fs.NArg() != 0 {
		fmt.Fprintln(out, usage)
		return 2
	}
	routeSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "route" {
			routeSet = true
		}
	})
	if route != "env" && route != "direct" || poll != "adaptive" && poll != "legacy" || cache != "off" && cache != "etag" ||
		(strategy != bot.StrategyMath && strategy != bot.StrategyRL && strategy != bot.StrategyTsumogiri) ||
		(roomCommand(args[0]) && strategy == bot.StrategyRL && strings.TrimSpace(modelPath) == "") ||
		(roomCommand(args[0]) && strategy != bot.StrategyRL && strings.TrimSpace(modelPath) != "") ||
		rooms < 1 || targetELO < 0 || compare && routeSet {
		fmt.Fprintln(out, usage)
		return 2
	}
	if args[0] == "timing-report" {
		if *dir == "" || report.ReplayPath != "" && report.ReplayDir != "" {
			fmt.Fprintln(out, usage)
			return 2
		}
		if err := timingreport.WriteWithOptions(stdout, *dir, report); err != nil {
			fmt.Fprintln(out, "timing report:", err)
			return 1
		}
		return 0
	}
	token = strings.TrimSpace(token)
	if token == "" {
		fmt.Fprintln(out, "MAJIANG_TOKEN is not set; no request was made.")
		return 2
	}
	out = &lockedWriter{w: out}
	log := slog.New(slog.NewTextHandler(out, nil))
	summary := out
	if compare {
		summary = io.Discard
	}
	rec, err := timing.Open(*dir, summary)
	if err != nil {
		fmt.Fprintln(out, err)
		return 1
	}
	ctx = timing.WithRecorder(ctx, rec)
	if compare {
		result, probeErr := routecheck.Compare(ctx, endpoint, token)
		writeErr := json.NewEncoder(stdout).Encode(result)
		traceErr := rec.Close()
		if probeErr != nil || writeErr != nil || traceErr != nil {
			fmt.Fprintln(out, "Route comparison did not complete cleanly.")
			return 1
		}
		return 0
	}
	client, err := platform.NewRoutedClient(endpoint, token, route)
	if err != nil {
		_ = rec.Close()
		fmt.Fprintln(out, "Invalid route.")
		return 2
	}
	runner := bot.NewRunner(client, log)
	defer runner.Close()
	if err = runner.SetPollMode(poll); err == nil {
		err = runner.SetStateCache(cache)
	}
	if err == nil && (args[0] == "test-room" || args[0] == "match-once") {
		err = runner.SetStrategy(strategy)
		if err == nil && strategy == bot.StrategyRL {
			err = runner.SetRLModel(strings.TrimSpace(modelPath))
		}
		runner.SetReplayDir(replayDir)
	}
	if err == nil && args[0] == "match-once" {
		err = runner.SetTargetELO(targetELO)
	}
	if err == nil && roomCommand(args[0]) && interrupts != nil {
		var cancel context.CancelFunc
		ctx, cancel = context.WithCancel(ctx)
		done := make(chan struct{})
		go func() {
			defer close(done)
			for n := 1; ; n++ {
				select {
				case <-ctx.Done():
					return
				case _, ok := <-interrupts:
					if !ok {
						return
					}
				}
				if n == 1 {
					runner.RequestDrain()
					log.Warn("draining: finishing the admitted room and its replay archive; interrupt again to cancel")
				} else {
					cancel()
					return
				}
			}
		}()
		defer func() { cancel(); <-done }()
	}
	if err == nil {
		runCtx := timing.WithRoute(ctx, route)
		if args[0] == "match-once" {
			err = runner.RunMatches(runCtx, rooms)
		} else {
			err = runner.Run(runCtx, args[0])
		}
	}
	client.Close()
	traceErr := rec.Close()
	if traceErr != nil {
		fmt.Fprintln(out, traceErr)
	}
	if err != nil {
		if ctx.Err() != nil {
			fmt.Fprintln(out, "Stopped.")
			return 130
		}
		log.Error("bot stopped", "err", err)
		return 1
	}
	if traceErr != nil {
		return 1
	}
	return 0
}

func roomCommand(name string) bool { return name == "match-once" || name == "test-room" }

func main() {
	if len(os.Args) > 1 && roomCommand(os.Args[1]) {
		interrupts := make(chan os.Signal, 2)
		signal.Notify(interrupts, os.Interrupt)
		code := runWithSignals(context.Background(), origin, os.Args[1:], os.Getenv("MAJIANG_TOKEN"), os.Stdout, os.Stderr, interrupts)
		signal.Stop(interrupts)
		os.Exit(code)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	code := runIO(ctx, os.Args[1:], os.Getenv("MAJIANG_TOKEN"), os.Stdout, os.Stderr)
	stop()
	os.Exit(code)
}
