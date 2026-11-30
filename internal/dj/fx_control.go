package dj

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
)

// Effects control: what commands change, and what state shows. All under
// e.mu, like every other engine control; the mixer reads the same fields.

// FxTargetState is one target in the dj_state snapshot. Params are sent so
// every client can draw the EQ curve locally; nothing per-sample is sent.
type FxTargetState struct {
	Target     string   `json:"target"`
	PresetID   *int64   `json:"presetId"`
	PresetName string   `json:"presetName"`
	Enabled    bool     `json:"enabled"`
	Wet        float64  `json:"wet"`
	Params     FxParams `json:"params"`
	// Modified: params differ from the preset's saved ones (unsaved tweak).
	Modified bool `json:"modified"`
	// Error: the last processing fault, or a preset that couldn't be
	// restored. Cleared by the next change to the target.
	Error string `json:"error,omitempty"`
}

func (e *Engine) fxStateLocked() []FxTargetState {
	out := make([]FxTargetState, 0, fxTargetCount)
	for i, c := range e.fx {
		out = append(out, FxTargetState{
			Target: fxTargetNames[i], PresetID: c.presetID, PresetName: c.presetName,
			Enabled: c.on, Wet: c.amount, Params: c.p, Modified: c.modified(), Error: c.err,
		})
	}
	return out
}

// runFxLocked processes one frame of target i in place.
func (e *Engine) runFxLocked(i int, buf []float64) {
	c := e.fx[i]
	if !c.process(buf) {
		c.on = false
		c.err = "Effects were switched off after an invalid value; the dry sound continued"
		log.Printf("DJ: FX %s: non-finite output, bypassed", fxTargetNames[i])
		e.notify()
	}
}

// fxGlobalStepLocked moves the "All FX" level one frame toward its target,
// at the crossfade speed (a scene change's fade time), so switching every
// effect on or off is a gradual dry/wet move rather than a jump. snap: no
// audio is being made, so jump straight there.
func (e *Engine) fxGlobalStepLocked(snap bool) {
	t := 0.0
	if e.fxOn {
		t = 1
	}
	if snap {
		e.fxMix = t
	} else if e.fxMix != t {
		step := 1 / float64(max(1, secondsToFrames(e.fadeSeconds)))
		if t > e.fxMix {
			e.fxMix = math.Min(t, e.fxMix+step)
		} else {
			e.fxMix = math.Max(t, e.fxMix-step)
		}
	}
	for _, c := range e.fx {
		c.global = e.fxMix
	}
}

// SetFxGlobal is the "All FX" switch: every target (both decks, the music
// bus and the soundboard) fades to dry or back over the crossfade time.
// Each target keeps its own on/off and settings.
func (e *Engine) SetFxGlobal(on bool) {
	e.mu.Lock()
	e.fxOn = on
	e.mu.Unlock()
	e.notify()
}

func (e *Engine) FxGlobal() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.fxOn
}

func (e *Engine) fxTailingLocked() bool {
	for _, c := range e.fx {
		if c.tailing() {
			return true
		}
	}
	return false
}

func (e *Engine) resetFxLocked() {
	for _, c := range e.fx {
		c.reset()
	}
}

func (e *Engine) fxChange(target string, f func(c *fxChain) error) error {
	i, err := fxTargetIndex(target)
	if err != nil {
		return err
	}
	e.mu.Lock()
	c := e.fx[i]
	if err := f(c); err != nil {
		e.mu.Unlock()
		return err
	}
	c.err = ""
	e.mu.Unlock()
	e.notify()
	return nil
}

// SetFxPreset loads a preset onto a target and turns the target on.
// Playback continues; the chain glides to the new values.
func (e *Engine) SetFxPreset(target string, id int64, name string, p FxParams) error {
	return e.fxChange(target, func(c *fxChain) error {
		c.presetID = &id
		c.presetName = name
		c.preset = p
		c.p = p
		c.on = true
		return nil
	})
}

// AdoptFxPreset attaches a target to a preset just saved from its live
// params (Save As / Save changes): same sound, no longer "modified".
func (e *Engine) AdoptFxPreset(target string, id int64, name string, p FxParams) error {
	return e.fxChange(target, func(c *fxChain) error {
		c.presetID, c.presetName, c.preset, c.p = &id, name, p, p
		return nil
	})
}

func (e *Engine) SetFxEnabled(target string, on bool) error {
	return e.fxChange(target, func(c *fxChain) error { c.on = on; return nil })
}

func (e *Engine) SetFxWet(target string, wet float64) error {
	if wet != wet { // NaN
		return errNonFinite
	}
	return e.fxChange(target, func(c *fxChain) error { c.amount = clamp01(wet); return nil })
}

// SetFxParams applies {path: value} edits to a target's live params.
func (e *Engine) SetFxParams(target string, set map[string]json.RawMessage) error {
	return e.fxChange(target, func(c *fxChain) error {
		p, err := applyFxSet(c.p, set)
		if err != nil {
			return err
		}
		c.p = p
		return nil
	})
}

// ResetFx discards unsaved tweaks: back to the preset's saved params.
func (e *Engine) ResetFx(target string) error {
	return e.fxChange(target, func(c *fxChain) error {
		if c.presetID == nil {
			return fmt.Errorf("no preset to reset to")
		}
		c.p = c.preset
		return nil
	})
}

// FxTargetParams returns a target's live params (for Save As / Save).
func (e *Engine) FxTargetParams(target string) (FxParams, *int64, error) {
	i, err := fxTargetIndex(target)
	if err != nil {
		return FxParams{}, nil, err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.fx[i].p, e.fx[i].presetID, nil
}

// FxPresetSaved: a preset's definition or name changed. Targets using it
// that had no unsaved tweaks follow the new definition; tweaked ones keep
// their live values (and now compare against the new saved ones).
func (e *Engine) FxPresetSaved(id int64, name string, p FxParams) {
	e.mu.Lock()
	for _, c := range e.fx {
		if c.presetID == nil || *c.presetID != id {
			continue
		}
		if !c.modified() {
			c.p = p
		}
		c.preset = p
		c.presetName = name
	}
	e.mu.Unlock()
	e.notify()
}

// FxPresetDeleted detaches targets from a deleted preset. WHY keep the
// sound instead of falling back to Clean: deleting a preset in the editor
// shouldn't change what the table is hearing. The target shows as custom.
func (e *Engine) FxPresetDeleted(id int64) {
	e.mu.Lock()
	for _, c := range e.fx {
		if c.presetID != nil && *c.presetID == id {
			c.presetID = nil
			c.presetName = ""
			c.preset = c.p
		}
	}
	e.mu.Unlock()
	e.notify()
}

// FxAssignment is a target's persisted setup.
type FxAssignment struct {
	Target     string
	PresetID   *int64
	PresetName string
	Preset     FxParams // the preset's saved params (to know "modified")
	Enabled    bool
	Wet        float64
	Params     FxParams
	Err        string
}

func (e *Engine) FxAssignments() []FxAssignment {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]FxAssignment, 0, fxTargetCount)
	for i, c := range e.fx {
		out = append(out, FxAssignment{Target: fxTargetNames[i], PresetID: c.presetID, PresetName: c.presetName,
			Preset: c.preset, Enabled: c.on, Wet: c.amount, Params: c.p})
	}
	return out
}

// RestoreFx applies saved assignments at startup (the mixer is silent then,
// so no smoothing is needed, but the chains glide anyway).
func (e *Engine) RestoreFx(as []FxAssignment) {
	e.mu.Lock()
	for _, a := range as {
		i, err := fxTargetIndex(a.Target)
		if err != nil {
			continue
		}
		c := e.fx[i]
		c.presetID, c.presetName, c.preset = a.PresetID, a.PresetName, a.Preset
		c.on, c.amount, c.p, c.err = a.Enabled, clamp01(a.Wet), a.Params, a.Err
	}
	e.mu.Unlock()
	e.notify()
}
