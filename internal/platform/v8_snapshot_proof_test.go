package platform

import (
	"encoding/json"
	"testing"
)

func TestResponseMembershipDistinguishesMissingEmptyAndMalformed(t *testing.T) {
	for _, tc := range []struct {
		body  string
		known bool
		n     int
	}{
		{`{}`, false, 0}, {`{"responding_seats":null}`, false, 0}, {`{"responding_seats":[]}`, true, 0},
		{`{"responding_seats":[0,2]}`, true, 2}, {`{"responding_seats":[null]}`, false, 0},
		{`{"responding_seats":[0,0]}`, false, 0}, {`{"responding_seats":[4]}`, false, 0},
	} {
		var s Snapshot
		if err := json.Unmarshal([]byte(tc.body), &s); err != nil {
			t.Fatal(err)
		}
		if (s.RespondingSeats != nil) != tc.known || len(s.RespondingSeats) != tc.n {
			t.Fatalf("%s => %#v", tc.body, s.RespondingSeats)
		}
	}
}
