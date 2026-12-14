package rldata

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// LiveReplaySummary aggregates behavioral fingerprint metrics from archived
// aihangma.com replay JSON files so RL policies can be checked against real
// live opponent tendencies without leaking live logs into training.
type LiveReplaySummary struct {
	Files       int     `json:"files"`
	Rounds      int     `json:"rounds"`
	Wins        int     `json:"wins"`
	Draws       int     `json:"draws"`
	TotalDraws  int     `json:"total_tile_draws"`
	TotalPeng   int     `json:"total_peng"`
	TotalChi    int     `json:"total_chi"`
	TotalGang   int     `json:"total_gang"`
	TotalBaiCut int     `json:"total_bai_discards"`
	Timeouts    int     `json:"timeouts"`
	PengPerSeat float64 `json:"peng_per_seat_round"`
	ChiPerSeat  float64 `json:"chi_per_seat_round"`
	GangPerSeat float64 `json:"gang_per_seat_round"`
	BaiPerSeat  float64 `json:"bai_discard_per_seat_round"`
	AvgDrawsRd  float64 `json:"avg_draws_per_round"`
	DrawRatePct float64 `json:"ryukyoku_rate_pct"`
}

type liveReplayDoc struct {
	Blocks []struct {
		Round  *int `json:"round_no"`
		Events []struct {
			Type string `json:"type"`
			Seat *int   `json:"seat"`
			Data struct {
				Tile string `json:"tile"`
				Draw *bool  `json:"draw"`
				Kind string `json:"kind"`
			} `json:"data"`
		} `json:"events"`
	} `json:"blocks"`
}

// AnalyzeReplayDir scans all .json replay files in dir and aggregates
// behavioral style statistics (never printing raw tokens, IDs, or private hands).
func AnalyzeReplayDir(dir string) (LiveReplaySummary, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return LiveReplaySummary{}, fmt.Errorf("read replay dir %s: %w", dir, err)
	}
	var sum LiveReplaySummary
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(strings.ToLower(ent.Name()), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, ent.Name()))
		if err != nil {
			continue
		}
		var doc liveReplayDoc
		if err := json.Unmarshal(raw, &doc); err != nil || len(doc.Blocks) == 0 {
			continue
		}
		sum.Files++
		for _, blk := range doc.Blocks {
			if len(blk.Events) == 0 {
				continue
			}
			sum.Rounds++
			for _, ev := range blk.Events {
				switch ev.Type {
				case "tile_drawn":
					sum.TotalDraws++
				case "tile_discarded":
					if ev.Data.Tile == "白" {
						sum.TotalBaiCut++
					}
				case "peng":
					sum.TotalPeng++
				case "chi":
					sum.TotalChi++
				case "gang":
					sum.TotalGang++
				case "timeout":
					sum.Timeouts++
				case "round_ended":
					if ev.Data.Draw != nil && *ev.Data.Draw {
						sum.Draws++
					} else {
						sum.Wins++
					}
				}
			}
		}
	}
	if sum.Rounds > 0 {
		sr := float64(sum.Rounds * 4)
		sum.PengPerSeat = float64(sum.TotalPeng) / sr
		sum.ChiPerSeat = float64(sum.TotalChi) / sr
		sum.GangPerSeat = float64(sum.TotalGang) / sr
		sum.BaiPerSeat = float64(sum.TotalBaiCut) / sr
		sum.AvgDrawsRd = float64(sum.TotalDraws) / float64(sum.Rounds)
		sum.DrawRatePct = 100.0 * float64(sum.Draws) / float64(sum.Rounds)
	}
	return sum, nil
}
