package dj

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Native effects (v5): per-target EQ, high/low-pass and reverb, processed in
// Go inside the mixer (fxdsp.go), configured from presets.
//
// Targets: each deck (before the crossfader, so a deck's effect fades with
// it), the music bus (after the crossfader) and the soundboard bus. Master
// has no FX; master gain stays a separate control.
//
// Each target has:
//   - params: the live processing definition (FxParams). Starts as a copy of
//     the chosen preset's; tweaking it makes the target "modified" until it
//     is saved or reset.
//   - enabled: bypass switch. Off morphs everything back to transparent and
//     closes the reverb send, so a ringing tail decays naturally.
//   - wet: how much of the effect, 0..1. NOT a dry/wet signal crossfade: it
//     scales the parameters (EQ gains, how far each filter's cutoff moves in
//     from the edge of the audio band, the reverb's mix). WHY: crossfading a
//     filtered copy with the dry signal comb-filters (the filters shift
//     phase), so 50% of a low-pass would sound hollow, not "half muffled".
//     0 is exactly the clean signal.
//
// The reverb has its own mix (Reverb.Wet) inside the preset: how much reverb
// the preset has at full strength. The target's wet scales it.

const FxBands = 5

// Target names, also the order of State.Fx.
var fxTargetNames = [...]string{"deckA", "deckB", "music", "sfx"}

const (
	fxDeckA = iota
	fxDeckB
	fxMusic
	fxSfx
	fxTargetCount
)

func fxTargetIndex(name string) (int, error) {
	for i, n := range fxTargetNames {
		if n == name {
			return i, nil
		}
	}
	return 0, fmt.Errorf("unknown effects target %q (use deckA, deckB, music or sfx)", name)
}

type FxBand struct {
	Type   string  `json:"type"` // lowshelf, peaking, highshelf
	Hz     float64 `json:"hz"`
	GainDb float64 `json:"gainDb"`
	Q      float64 `json:"q"`
}

type FxEQ struct {
	Enabled bool            `json:"enabled"`
	Bands   [FxBands]FxBand `json:"bands"`
}

type FxFilter struct {
	Enabled bool    `json:"enabled"`
	Hz      float64 `json:"hz"`
	Slope   int     `json:"slope"` // dB/octave: 12 or 24
}

type FxReverb struct {
	Enabled    bool    `json:"enabled"`
	RoomSize   float64 `json:"roomSize"`   // 0..1: spacing of the reflections
	DecayMs    float64 `json:"decayMs"`    // RT60: time for the tail to fall 60 dB
	PreDelayMs float64 `json:"preDelayMs"` // gap before the reverb starts
	Damping    float64 `json:"damping"`    // 0..1: how fast highs die in the tail
	Wet        float64 `json:"wet"`        // 0..1 reverb mix at full strength
}

// FxParams is a preset's processing definition. Comparable with ==, which
// is how a target knows it differs from its preset.
type FxParams struct {
	SchemaVersion int      `json:"schemaVersion"`
	EQ            FxEQ     `json:"eq"`
	HighPass      FxFilter `json:"highPass"`
	LowPass       FxFilter `json:"lowPass"`
	Reverb        FxReverb `json:"reverb"`
	// OutputDb: make-up gain, for presets that remove a lot of energy (a
	// strong low-pass sounds quieter than it is useful to be).
	OutputDb float64 `json:"outputDb"`
}

const fxSchemaVersion = 1

// Parameter limits. Cutoffs stay well under Nyquist (24 kHz).
const (
	fxMinHz, fxMaxHz   = 20.0, 20000.0
	fxMaxGainDb        = 18.0
	fxMinQ, fxMaxQ     = 0.1, 10.0
	fxHPMin, fxHPMax   = 20.0, 2000.0
	fxLPMin, fxLPMax   = 200.0, 20000.0
	fxDecayMin         = 200.0
	fxDecayMax         = 10000.0
	fxPreDelayMax      = 200.0
	fxOutMin, fxOutMax = -24.0, 12.0
)

// DefaultFxParams is the transparent ("Clean") definition: everything off,
// with sensible values ready for when a stage is switched on.
func DefaultFxParams() FxParams {
	return FxParams{
		SchemaVersion: fxSchemaVersion,
		EQ: FxEQ{Bands: [FxBands]FxBand{
			{Type: "lowshelf", Hz: 90, Q: 0.7},
			{Type: "peaking", Hz: 250, Q: 1},
			{Type: "peaking", Hz: 1000, Q: 1},
			{Type: "peaking", Hz: 4000, Q: 1},
			{Type: "highshelf", Hz: 11000, Q: 0.7},
		}},
		HighPass: FxFilter{Hz: 80, Slope: 12},
		LowPass:  FxFilter{Hz: 16000, Slope: 12},
		Reverb:   FxReverb{RoomSize: 0.55, DecayMs: 2200, PreDelayMs: 30, Damping: 0.5, Wet: 0.25},
	}
}

// ParseFxParams decodes a stored or submitted definition on top of the
// defaults (so a missing field gets its default, not zero) and validates it.
func ParseFxParams(raw []byte) (FxParams, error) {
	p := DefaultFxParams()
	if len(raw) == 0 {
		return p, nil
	}
	if err := json.Unmarshal(raw, &p); err != nil {
		return DefaultFxParams(), fmt.Errorf("bad effect parameters: %v", err)
	}
	if err := p.Normalize(); err != nil {
		return DefaultFxParams(), err
	}
	return p, nil
}

var errNonFinite = errors.New("effect parameters must be finite numbers")

func clampF(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }

// Normalize rejects non-finite numbers and unknown types, and clamps
// everything else into range.
func (p *FxParams) Normalize() error {
	for _, v := range p.floats() {
		if math.IsNaN(*v) || math.IsInf(*v, 0) {
			return errNonFinite
		}
	}
	p.SchemaVersion = fxSchemaVersion
	for i := range p.EQ.Bands {
		b := &p.EQ.Bands[i]
		switch b.Type {
		case "lowshelf", "peaking", "highshelf":
		default:
			return fmt.Errorf("EQ band %d: type must be lowshelf, peaking or highshelf", i+1)
		}
		b.Hz = clampF(b.Hz, fxMinHz, fxMaxHz)
		b.GainDb = clampF(b.GainDb, -fxMaxGainDb, fxMaxGainDb)
		b.Q = clampF(b.Q, fxMinQ, fxMaxQ)
	}
	p.HighPass.Hz = clampF(p.HighPass.Hz, fxHPMin, fxHPMax)
	p.LowPass.Hz = clampF(p.LowPass.Hz, fxLPMin, fxLPMax)
	for _, f := range []*FxFilter{&p.HighPass, &p.LowPass} {
		if f.Slope != 24 {
			f.Slope = 12
		}
	}
	r := &p.Reverb
	r.RoomSize = clampF(r.RoomSize, 0, 1)
	r.DecayMs = clampF(r.DecayMs, fxDecayMin, fxDecayMax)
	r.PreDelayMs = clampF(r.PreDelayMs, 0, fxPreDelayMax)
	r.Damping = clampF(r.Damping, 0, 1)
	r.Wet = clampF(r.Wet, 0, 1)
	p.OutputDb = clampF(p.OutputDb, fxOutMin, fxOutMax)
	return nil
}

func (p *FxParams) floats() []*float64 {
	out := []*float64{&p.HighPass.Hz, &p.LowPass.Hz, &p.Reverb.RoomSize, &p.Reverb.DecayMs,
		&p.Reverb.PreDelayMs, &p.Reverb.Damping, &p.Reverb.Wet, &p.OutputDb}
	for i := range p.EQ.Bands {
		b := &p.EQ.Bands[i]
		out = append(out, &b.Hz, &b.GainDb, &b.Q)
	}
	return out
}

// field resolves an allowlisted parameter path ("lowPass.hz",
// "eq.bands.2.gainDb") to a pointer into p.
func (p *FxParams) field(path string) (any, error) {
	bad := fmt.Errorf("unknown effect parameter %q", path)
	parts := strings.Split(path, ".")
	filter := func(f *FxFilter, name string) (any, error) {
		switch name {
		case "enabled":
			return &f.Enabled, nil
		case "hz":
			return &f.Hz, nil
		case "slope":
			return &f.Slope, nil
		}
		return nil, bad
	}
	switch {
	case len(parts) == 1 && parts[0] == "outputDb":
		return &p.OutputDb, nil
	case len(parts) == 2 && parts[0] == "eq" && parts[1] == "enabled":
		return &p.EQ.Enabled, nil
	case len(parts) == 4 && parts[0] == "eq" && parts[1] == "bands":
		i, err := strconv.Atoi(parts[2])
		if err != nil || i < 0 || i >= FxBands {
			return nil, bad
		}
		b := &p.EQ.Bands[i]
		switch parts[3] {
		case "type":
			return &b.Type, nil
		case "hz":
			return &b.Hz, nil
		case "gainDb":
			return &b.GainDb, nil
		case "q":
			return &b.Q, nil
		}
	case len(parts) == 2 && parts[0] == "highPass":
		return filter(&p.HighPass, parts[1])
	case len(parts) == 2 && parts[0] == "lowPass":
		return filter(&p.LowPass, parts[1])
	case len(parts) == 2 && parts[0] == "reverb":
		r := &p.Reverb
		switch parts[1] {
		case "enabled":
			return &r.Enabled, nil
		case "roomSize":
			return &r.RoomSize, nil
		case "decayMs":
			return &r.DecayMs, nil
		case "preDelayMs":
			return &r.PreDelayMs, nil
		case "damping":
			return &r.Damping, nil
		case "wet":
			return &r.Wet, nil
		}
	}
	return nil, bad
}

// applyFxSet sets several parameters at once (an EQ point drag moves hz and
// gain together) and validates the result. p is unchanged on error.
func applyFxSet(p FxParams, set map[string]json.RawMessage) (FxParams, error) {
	if len(set) == 0 {
		return p, errors.New("fx.param needs set: {path: value}")
	}
	for path, raw := range set {
		f, err := p.field(path)
		if err != nil {
			return p, err
		}
		switch ptr := f.(type) {
		case *float64:
			var v float64
			if err := json.Unmarshal(raw, &v); err != nil {
				return p, fmt.Errorf("%s needs a number", path)
			}
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return p, errNonFinite
			}
			*ptr = v
		case *int:
			var v float64
			if err := json.Unmarshal(raw, &v); err != nil || (v != 12 && v != 24) {
				return p, fmt.Errorf("%s must be 12 or 24", path)
			}
			*ptr = int(v)
		case *bool:
			var v bool
			if err := json.Unmarshal(raw, &v); err != nil {
				return p, fmt.Errorf("%s needs true or false", path)
			}
			*ptr = v
		case *string:
			var v string
			if err := json.Unmarshal(raw, &v); err != nil {
				return p, fmt.Errorf("%s needs a string", path)
			}
			*ptr = v
		}
	}
	if err := p.Normalize(); err != nil {
		return p, err
	}
	return p, nil
}

// FxPresetSeed is one shipped preset. Values are tuning starting points
// for a tabletop game, not acoustic measurements.
type FxPresetSeed struct {
	Slug   string
	Name   string
	Params FxParams
}

func BuiltinFxPresets() []FxPresetSeed {
	clean := DefaultFxParams()

	wall := DefaultFxParams()
	wall.LowPass = FxFilter{Enabled: true, Hz: 900, Slope: 24}
	wall.HighPass = FxFilter{Enabled: true, Hz: 90, Slope: 12}
	wall.EQ.Enabled = true
	wall.EQ.Bands[1].GainDb = 2 // a little low-mid body: masonry passes thumps
	wall.OutputDb = 2

	water := DefaultFxParams()
	water.LowPass = FxFilter{Enabled: true, Hz: 600, Slope: 24}
	water.EQ.Enabled = true
	water.EQ.Bands[1] = FxBand{Type: "peaking", Hz: 400, GainDb: -3, Q: 1}
	water.Reverb = FxReverb{Enabled: true, RoomSize: 0.3, DecayMs: 900, PreDelayMs: 10, Damping: 0.85, Wet: 0.2}
	water.OutputDb = 3

	cave := DefaultFxParams()
	cave.HighPass = FxFilter{Enabled: true, Hz: 50, Slope: 12}
	cave.EQ.Enabled = true
	cave.EQ.Bands[4].GainDb = -3
	cave.Reverb = FxReverb{Enabled: true, RoomSize: 0.9, DecayMs: 3800, PreDelayMs: 45, Damping: 0.6, Wet: 0.42}

	tavern := DefaultFxParams()
	tavern.EQ.Enabled = true
	tavern.EQ.Bands[0].GainDb = 1
	tavern.EQ.Bands[4] = FxBand{Type: "highshelf", Hz: 8000, GainDb: -2.5, Q: 0.7}
	tavern.Reverb = FxReverb{Enabled: true, RoomSize: 0.4, DecayMs: 1000, PreDelayMs: 12, Damping: 0.55, Wet: 0.2}

	radio := DefaultFxParams()
	radio.HighPass = FxFilter{Enabled: true, Hz: 320, Slope: 24}
	radio.LowPass = FxFilter{Enabled: true, Hz: 4200, Slope: 24}
	radio.EQ.Enabled = true
	radio.EQ.Bands[2] = FxBand{Type: "peaking", Hz: 1500, GainDb: 5, Q: 0.9}
	radio.OutputDb = 1

	return []FxPresetSeed{
		{"clean", "Clean", clean},
		{"through-wall", "Through Wall", wall},
		{"underwater", "Underwater", water},
		{"large-cave", "Large Cave", cave},
		{"tavern", "Tavern", tavern},
		{"radio", "Radio", radio},
	}
}
