package mathai

// DecideWithPengEvidence is the snapshot adapter for a view whose discard
// source may be a timing estimate. Only trust stated/unique river evidence when
// evaluating a post-claim gang; exact-source simulator views can use Decide.
func (s *MathSolver) DecideWithPengEvidence(v *GameView, stated *int, rivers [][]string) Action {
	if v.Phase == "response_chi" || v.Phase == "response_peng" {
		local := *s
		local.postGangSource = -1
		if len(rivers) == 4 {
			source := stated
			if source != nil && *source == -1 {
				source = nil
			}
			if source == nil && v.Phase == "response_chi" {
				// A real chi window proves the upstream source. Its tile must
				// still be present; a different matching tail does not refute it.
				upper := (v.Seat + 3) % 4
				source = &upper
			}
			if from := knownPengDiscarder(v.Seat, v.LastDiscard.String(), source, rivers); from >= 0 {
				local.postGangSource = int8(from + 1)
			}
		}
		s = &local
	}
	return s.Decide(v)
}

// knownPengDiscarder verifies that the discard source is unambiguous in public rivers.
func knownPengDiscarder(seat int, target string, stated *int, rivers [][]string) int {
	if target == "" {
		return -1
	}
	ends := func(i int) bool { r := rivers[i]; return len(r) > 0 && r[len(r)-1] == target }
	if stated != nil {
		i := *stated
		if i >= 0 && i < 4 && i != seat && (len(rivers) != 4 || ends(i)) {
			return i
		}
		return -1
	}
	if len(rivers) != 4 {
		return -1
	}
	from := -1
	for i := range rivers {
		if i != seat && ends(i) {
			if from >= 0 {
				return -1
			}
			from = i
		}
	}
	return from
}
