package dj

import (
	"testing"

	"github.com/joe/dndscribe-go/internal/db"
)

func TestVariantName(t *testing.T) {
	cases := map[string]string{
		"hiccup   01":      "hiccup",
		"hiccup 017":       "hiccup",
		"shit 01 2":        "shit",
		"fuck quiet 02":    "fuck quiet",
		"fuck":             "fuck",
		"swords_03":        "swords",
		"door-creak (2)":   "door-creak",
		"age six":          "age six",
		"01":               "01",
		"stop right there": "stop right there",
	}
	for in, want := range cases {
		if got := variantName(in); got != want {
			t.Errorf("variantName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestPickVariant(t *testing.T) {
	ms := []db.SfxPad{{ID: 1}, {ID: 2}, {ID: 3}}
	s := &Soundboard{}
	lead := db.SfxPad{ID: 1, VariantMode: db.VariantRandom}
	prev := int64(0)
	seen := map[int64]bool{}
	for i := 0; i < 300; i++ {
		p := s.pickVariant(lead, ms)
		if p.ID == prev {
			t.Fatalf("random repeated %d", p.ID)
		}
		prev = p.ID
		seen[p.ID] = true
	}
	if len(seen) != 3 {
		t.Fatalf("random never picked some: %v", seen)
	}
	cyc := db.SfxPad{ID: 9, VariantMode: db.VariantCycle}
	for i, want := range []int64{1, 2, 3, 1} {
		if got := s.pickVariant(cyc, ms).ID; got != want {
			t.Fatalf("cycle step %d = %d, want %d", i, got, want)
		}
	}
	if got := s.pickVariant(lead, ms[:1]).ID; got != 1 {
		t.Fatalf("single = %d", got)
	}
}
