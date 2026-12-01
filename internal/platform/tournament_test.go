package platform

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestLiveTournamentUsesBareGameIDsAndConfigKind(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"config":{"M":1,"Rounds":1,"Kind":"test"},"my_games":["g0"],"status":"running"}`)
	}))
	defer s.Close()
	c := NewClient(s.URL, "local-token")
	defer c.Close()
	room, err := c.Tournament(context.Background(), "local")
	if err != nil || room.Kind != "test" || len(room.MyGames) != 1 || room.MyGames[0].GameID != "g0" || room.MyGames[0].Status != "" {
		t.Fatalf("room=%+v err=%v", room, err)
	}
}
