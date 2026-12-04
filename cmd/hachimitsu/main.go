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

const usage = "Usage: hachimitsu check [--route env|direct | --compare-routes] [--trace-dir DIR]\n       hachimitsu <test-room|match-once> [--poll-mode legacy|adaptive] [--state-cache off|etag] [--route env|direct] [--trace-dir DIR]\n       hachimitsu timing-report --trace-dir DIR [--replay FILE | --replay-dir DIR] [--budget-config FILE] [--budget-csv FILE]\nDefaults: route=env, poll-mode=" + bot.DefaultPollMode + ", state-cache=" + bot.DefaultStateCache + ". Set MAJIANG_TOKEN for player commands only. Only match-once enters public matchmaking."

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
			fs.StringVar(&poll, "poll-mode", bot.DefaultPollMode, "state scheduling mode")
			fs.StringVar(&cache, "state-cache", bot.DefaultStateCache, "full-state validation mode")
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
	if route != "env" && route != "direct" || poll != "adaptive" && poll != "legacy" || cache != "off" && cache != "etag" || compare && routeSet {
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
	if err = runner.SetPollMode(poll); err == nil {
		err = runner.SetStateCache(cache)
	}
	if err == nil {
		err = runner.Run(timing.WithRoute(ctx, route), args[0])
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

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	code := runIO(ctx, os.Args[1:], os.Getenv("MAJIANG_TOKEN"), os.Stdout, os.Stderr)
	stop()
	os.Exit(code)
}
