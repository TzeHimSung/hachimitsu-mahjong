package mathai

import (
	"encoding/json"
	"os"
	"testing"
)

func v8Fixture(t testing.TB, id string) GameView {
	t.Helper()
	return archivedV8Fixture(t, "testdata/v8_cases.json", id)
}

func v8WaveFixture(t testing.TB, id string) GameView {
	t.Helper()
	return archivedV8Fixture(t, "testdata/v8_sprint2_cases.json", id)
}

func archivedV8Fixture(t testing.TB, path, id string) GameView {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases map[string]GameView
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	v, ok := cases[id]
	if !ok {
		t.Fatalf("missing archived public view %q", id)
	}
	return v
}
