package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/timing"
)

func TestUsageAndTokenAreLocal(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		token string
		code  int
	}{
		{nil, "", 2}, {[]string{"--help"}, "", 0}, {[]string{"play"}, "", 2}, {[]string{"check"}, "", 2},
		{[]string{"check", "secret-argument"}, "secret-env", 2},
	} {
		var out bytes.Buffer
		code := run(context.Background(), tc.args, tc.token, &out)
		if code != tc.code || out.Len() == 0 || strings.Contains(out.String(), "secret-") {
			t.Fatalf("run %v: code %d, output %q", tc.args, code, out.String())
		}
	}
}

func TestReportOfflineWithoutToken(t *testing.T) {
	dir := t.TempDir()
	r, err := timing.Open(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	timing.Emit(timing.WithRecorder(context.Background(), r), timing.Event{Kind: "http", Op: "me", Outcome: "ok", US: map[string]int64{"total": 14000}})
	if err = r.Close(); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if n := run(context.Background(), []string{"timing-report", "--trace-dir", dir}, "", &out); n != 0 || !strings.Contains(out.String(), "me") {
		t.Fatalf("code=%d output=%s", n, out.String())
	}
}

func TestTracePathFailureBeforeMatch(t *testing.T) {
	file := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(file, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	code := run(context.Background(), []string{"match-once", "--trace-dir", file}, "test-sentinel", &out)
	if code != 1 || strings.Contains(out.String(), "test-sentinel") || !strings.Contains(out.String(), "timing") {
		t.Fatalf("code=%d output=%s", code, out.String())
	}
}

func TestSpeedFlagsDoNotAdmitByAccident(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		valid bool
	}{
		{[]string{"check", "--compare-routes"}, true}, {[]string{"check", "--route", "direct"}, true},
		{[]string{"test-room", "--poll-mode", "adaptive", "--route", "env"}, true},
		{[]string{"match-once", "--poll-mode", "legacy"}, true},
		{[]string{"match-once", "--compare-routes"}, false}, {[]string{"test-room", "--route", "secret-address"}, false},
		{[]string{"check", "--compare-routes", "--route", "direct"}, false}, {[]string{"check", "--poll-mode", "adaptive"}, false},
		{[]string{"match-once", "--poll-mode", "secret-mode"}, false},
	} {
		var out bytes.Buffer
		if code := run(context.Background(), tc.args, "", &out); code != 2 || strings.Contains(out.String(), "secret-") || strings.Contains(out.String(), "not set") != tc.valid {
			t.Fatalf("%v code=%d: %s", tc.args, code, out.String())
		}
	}
}
