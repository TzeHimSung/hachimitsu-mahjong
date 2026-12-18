package gpubench

import (
	"encoding/binary"
	"os"
	"path/filepath"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

func gpuCacheDir() string {
	if base := os.Getenv("LOCALAPPDATA"); base != "" {
		dir := filepath.Join(base, "hachimitsu-gpu-cache")
		_ = os.MkdirAll(dir, 0o755)
		return dir
	}
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		base = os.TempDir()
	}
	dir := filepath.Join(base, "hachimitsu-gpu-cache")
	_ = os.MkdirAll(dir, 0o755)
	return dir
}

func loadOrBuildTables() (suit []uint64, honor []uint64) {
	dir := gpuCacheDir()
	suitPath := filepath.Join(dir, "suit_table_v1.bin")
	honorPath := filepath.Join(dir, "honor_table_v1.bin")

	readU64 := func(path string, wantLen int) ([]uint64, bool) {
		raw, err := os.ReadFile(path)
		if err != nil || len(raw) != wantLen*8 {
			return nil, false
		}
		out := make([]uint64, wantLen)
		for i := range wantLen {
			out[i] = binary.LittleEndian.Uint64(raw[i*8:])
		}
		return out, true
	}
	writeU64 := func(path string, data []uint64) {
		raw := make([]byte, len(data)*8)
		for i, v := range data {
			binary.LittleEndian.PutUint64(raw[i*8:], v)
		}
		_ = os.WriteFile(path, raw, 0o644)
	}

	var ok bool
	honor, ok = readU64(honorPath, 15625)
	if !ok {
		honor = mathai.ExportPackedHonorTable()
		writeU64(honorPath, honor)
	}
	suit, ok = readU64(suitPath, 1953125)
	if !ok {
		suit = mathai.ExportPackedSuitTable()
		writeU64(suitPath, suit)
	}
	return suit, honor
}
