package platform

import (
	"encoding/json"
	"testing"
)

func TestOptionalELOIdentity(t *testing.T) {
	complete := map[string]any{"rating": 0, "games_played": 0, "dan_rank": 3, "dan_label": "rank", "dan_short": "3D", "provisional": true, "is_tianyuan": false}
	check := func(t *testing.T, value any, want bool) {
		t.Helper()
		b, err := json.Marshal(map[string]any{"user_id": "local", "elo": value})
		if err != nil {
			t.Fatal(err)
		}
		var me Me
		if err := json.Unmarshal(b, &me); err != nil || me.UserID != "local" || (me.ELO != nil) != want {
			t.Fatalf("optional elo: %+v, %v", me, err)
		}
		if want && *me.ELO != (ELOInfo{DanRank: 3, DanLabel: "rank", DanShort: "3D", Provisional: true}) {
			t.Fatalf("incorrect ELO fields: %+v", me.ELO)
		}
	}
	check(t, complete, true)
	check(t, nil, false)
	check(t, map[string]any{}, false)
	for _, field := range []string{"rating", "games_played"} {
		v := complete[field]
		delete(complete, field)
		check(t, complete, false)
		complete[field] = nil
		check(t, complete, false)
		complete[field] = v
	}
}
