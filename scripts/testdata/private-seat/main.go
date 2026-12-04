// A local subprocess fixture for measure-private.tests.ps1. No network access.
package main

import (
	"flag"
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 || os.Args[1] != "test-room" || os.Getenv("MAJIANG_TOKEN") != "synthetic-test-seat" {
		os.Exit(2)
	}
	f := flag.NewFlagSet("fixture", flag.ExitOnError)
	mode, route := f.String("poll-mode", "", ""), f.String("route", "", "")
	traces, cache := f.String("trace-dir", "", ""), f.String("state-cache", "legacy-unset", "")
	_ = f.Parse(os.Args[2:])
	info, err := os.Stat(*traces)
	if *mode != "adaptive" || *route != "env" || err != nil || !info.IsDir() || (*cache != "etag" && *cache != "legacy-unset") {
		os.Exit(3)
	}
	for range 12000 {
		fmt.Fprintln(os.Stdout, "synthetic private stdout must be drained")
		fmt.Fprintln(os.Stderr, "synthetic private stderr must be drained")
	}
}
