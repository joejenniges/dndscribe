package dj

import (
	"context"
	"math/rand/v2"
	"regexp"
	"strings"

	"github.com/joe/dndscribe-go/internal/db"
)

// Variation groups on the soundboard: several takes of one sound ("hiccup
// 001" ... "hiccup 020") behind a single pad that plays one of them per tap.
// Sound designers call these variation groups; the point is one fast target
// per sound during a session instead of a wall of near-identical pads.
// Storage is in db.SfxPad (VariantOf / VariantMode).

// reTrailingNum matches a take number at the end of a label: "01", " 2",
// "_003", "-4", "(5)".
var reTrailingNum = regexp.MustCompile(`[\s_\-.]*\(?\d+\)?$`)

// variantName is a label without its take numbers, whitespace collapsed:
// "hiccup   01" and "hiccup 017" -> "hiccup", "shit 01 2" -> "shit". A label
// that is only a number keeps it.
func variantName(label string) string {
	s := strings.Join(strings.Fields(label), " ")
	for {
		t := strings.TrimSpace(reTrailingNum.ReplaceAllString(s, ""))
		if t == "" || t == s {
			return s
		}
		s = t
	}
}

func variantKey(label string) string { return strings.ToLower(variantName(label)) }

// GroupPlan is one group auto-grouping would make (or made).
type GroupPlan struct {
	Name  string `json:"name"`
	Count int    `json:"count"` // sounds in the group, leader included
}

type AutoGroupResult struct {
	Groups      []GroupPlan `json:"groups"`
	TilesBefore int         `json:"tilesBefore"`
	TilesAfter  int         `json:"tilesAfter"`
}

// AutoGroup groups a tab's pads whose labels differ only by a take number.
// With apply false it only reports what it would do, so the UI can show
// "89 pads -> 17" before anything changes. Existing groups are kept and
// extended; the leader (an existing one, else the first pad in tab order)
// is renamed to the shared name.
func (s *Soundboard) AutoGroup(ctx context.Context, tabID int64, apply bool) (*AutoGroupResult, error) {
	all, err := db.ListSfxPads(ctx)
	if err != nil {
		return nil, err
	}
	size := map[int64]int{} // tile id -> sounds behind it
	var tiles []db.SfxPad   // in tab order (ListSfxPads orders by position)
	for _, p := range all {
		if p.TabID != tabID {
			continue
		}
		if p.VariantOf == nil {
			tiles = append(tiles, p)
			size[p.ID]++
		} else {
			size[*p.VariantOf]++
		}
	}
	var order []string
	buckets := map[string][]db.SfxPad{}
	for _, t := range tiles {
		k := variantKey(t.Label)
		if _, ok := buckets[k]; !ok {
			order = append(order, k)
		}
		buckets[k] = append(buckets[k], t)
	}
	res := &AutoGroupResult{Groups: []GroupPlan{}, TilesBefore: len(tiles), TilesAfter: len(order)}
	for _, k := range order {
		b := buckets[k]
		if len(b) < 2 {
			continue
		}
		leader := b[0]
		for _, t := range b {
			if size[t.ID] > 1 {
				leader = t
				break
			}
		}
		n := 0
		var ids []int64
		for _, t := range b {
			n += size[t.ID]
			if t.ID != leader.ID {
				ids = append(ids, t.ID)
			}
		}
		name := variantName(leader.Label)
		res.Groups = append(res.Groups, GroupPlan{Name: name, Count: n})
		if !apply {
			continue
		}
		if err := db.GroupSfxPads(ctx, leader.ID, ids); err != nil {
			return nil, err
		}
		if leader.Label != name {
			leader.Label = name
			if _, err := db.UpdateSfxPad(ctx, leader); err != nil {
				return nil, err
			}
		}
	}
	return res, nil
}

// joinExistingGroup puts a newly uploaded pad into the group in its tab
// whose name it shares ("hiccup 021" joins "hiccup"). Only existing groups:
// two loose pads that happen to share a stem stay separate until the user
// groups them.
func (s *Soundboard) joinExistingGroup(ctx context.Context, pad *db.SfxPad) {
	all, err := db.ListSfxPads(ctx)
	if err != nil {
		return
	}
	leads := map[int64]bool{}
	for _, p := range all {
		if p.VariantOf != nil {
			leads[*p.VariantOf] = true
		}
	}
	k := variantKey(pad.Label)
	for _, p := range all {
		if p.TabID == pad.TabID && p.ID != pad.ID && leads[p.ID] && variantKey(p.Label) == k {
			if err := db.GroupSfxPads(ctx, p.ID, []int64{pad.ID}); err == nil {
				id := p.ID
				pad.VariantOf = &id
			}
			return
		}
	}
}

// pickVariant chooses which of a group's sounds a tap plays. members[0] is
// the leader. Random never repeats the previous pick (with two or more);
// cycle goes through them in order. The last pick is per leader and
// in-memory: shared by every device, forgotten on restart, which is fine.
func (s *Soundboard) pickVariant(leader db.SfxPad, members []db.SfxPad) db.SfxPad {
	if len(members) == 1 {
		return members[0]
	}
	s.pickMu.Lock()
	defer s.pickMu.Unlock()
	if s.lastPick == nil {
		s.lastPick = map[int64]int64{}
	}
	last := -1
	for i, m := range members {
		if m.ID == s.lastPick[leader.ID] {
			last = i
		}
	}
	var i int
	if leader.VariantMode == db.VariantCycle {
		i = (last + 1) % len(members)
	} else {
		i = rand.IntN(len(members))
		if i == last {
			i = (i + 1 + rand.IntN(len(members)-1)) % len(members)
		}
	}
	s.lastPick[leader.ID] = members[i].ID
	return members[i]
}
