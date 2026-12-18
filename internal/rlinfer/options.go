package rlinfer

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

// Options configures an ONNX Runtime inference Engine.
type Options struct {
	IntraOpThreads  int    // default 1 (ideal for 10 concurrent tables on multi-core CPU)
	InterOpThreads  int    // default 1
	SkipSchemaCheck bool
	Provider        string // "" | "cpu" | "auto" | "openvino" | "openvino-gpu" | "openvino-cpu" | "cuda" (env: HACHIMITSU_ORT_PROVIDER)
	DeviceID        int    // GPU ordinal for CUDA or OpenVINO GPU.<id> (default 0)
	CacheDir        string // optional compiled-model cache dir (used by OpenVINO EP)
}

func resolveProvider(opts Options) string {
	p := strings.TrimSpace(opts.Provider)
	if p == "" {
		p = strings.TrimSpace(os.Getenv("HACHIMITSU_ORT_PROVIDER"))
	}
	p = strings.ToLower(p)
	if p == "" {
		return "cpu"
	}
	return p
}

// ValidateProvider checks whether a CLI/env provider name is recognized.
func ValidateProvider(p string) error {
	switch strings.ToLower(strings.TrimSpace(p)) {
	case "", "cpu", "auto", "openvino", "openvino-gpu", "openvino-cpu", "cuda":
		return nil
	default:
		return fmt.Errorf("rlinfer: unknown ORT provider %q (expected cpu, auto, openvino, openvino-gpu, openvino-cpu, or cuda)", p)
	}
}

func defaultOpenVINOCacheDir(explicit string) string {
	if d := strings.TrimSpace(explicit); d != "" {
		_ = os.MkdirAll(d, 0o755)
		return d
	}
	if env := strings.TrimSpace(os.Getenv("HACHIMITSU_OV_CACHE_DIR")); env != "" {
		_ = os.MkdirAll(env, 0o755)
		return env
	}
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		base = os.TempDir()
	}
	dir := filepath.Join(base, "hachimitsu-ort-ov")
	_ = os.MkdirAll(dir, 0o755)
	return dir
}

func schemaDims(ver int) (tc int, gd int, ok bool) {
	switch ver {
	case rlfeat.FeatureSchemaV1:
		return rlfeat.TileChannelsV1, rlfeat.GlobalDimV1, true
	case rlfeat.FeatureSchemaV2:
		return rlfeat.TileChannelsV2, rlfeat.GlobalDimV2, true
	case rlfeat.FeatureSchemaVersion:
		return rlfeat.TileChannels, rlfeat.GlobalDim, true
	default:
		return 0, 0, false
	}
}
