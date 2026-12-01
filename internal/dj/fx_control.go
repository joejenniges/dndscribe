package dj

import (
	"encoding/json"
	"fmt"
	"log"
	"time"
)

// Effects control: what commands change, and what state shows. All under
// e.mu, like every other engine control; the mixer reads the same fields.
//
// Switching a target on or off fades: its strength (the chain's amount)
// moves from where it is to the user's wet (on) or to 0 (off) over the
// crossfade time (fadeSeconds, the scene / Auto DJ fade), and only then
// does an "off" target stop processing. The move is stepped per mixed
// frame, so it tracks the audio; the snapshot carries the move's start and
// length (FxFade) so every client animates the Wet slider itself, the same
// way the crossfader's automated moves are shown, without per-frame
// broadcasts.

// FxFade is a target's strength moving between values, for the UI.
type FxFade struct {
	From       float64 `json:"from"`
	To         float64 `json:"to"`
	StartedAt  int64   `json:"startedAt"` // unix ms
	DurationMs int64   `json:"durationMs"`
}

// FxTargetState is one target in the dj_state snapshot. Params are sent so
// every client can draw the EQ curve locally; nothing per-sample is sent.
type FxTargetState struct {
	Target     string `json:"target"`
	PresetID   *int64 `json:"presetId"`
	PresetName string `json:"presetName"`
	// Enabled: the switch (where a fade is heading).
	Enabled bool `json:"enabled"`
	// Wet: the user's strength setting, what "on" fades up to.
	Wet float64 `json:"wet"`
	// Mix: the strength applied right now (0 when off).
	Mix float64 `json:"mix"`
	// Fade: an on/off move in progress, nil = none.
	Fade   *FxFade  `json:"fade"`
	Params FxParams `json:"params"`
	// Modified: params differ from the preset's saved ones (unsaved tweak).
	Modified bool `json:"modified"`
	// Error: the last processing fault, or a preset that couldn't be
	// restored. Cleared by the next change to the target.
	Error string `json:"error,omitempty"`
}

// fxFade is the engine side of FxFade.
type fxFade struct {
	from, to    float64
	pos, frames int
	startedAt   time.Time
}

func (e *Engine) fxStateLocked() []FxTargetState {
	out := make([]FxTargetState, 0, fxTargetCount)
	for i, c := range e.fx {
		mix := 0.0
		if c.on {
			mix = c.amount
		}
		s := FxTargetState{
			Target: fxTargetNames[i], PresetID: c.presetID, PresetName: c.presetName,
			Enabled: c.want, Wet: c.userWet, Mix: mix, Params: c.p, Modified: c.modified(), Error: c.err,
		}
		if f := c.fade; f != nil {
			s.Fade = &FxFade{From: f.from, To: f.to, StartedAt: f.startedAt.UnixMilli(), DurationMs: int64(f.frames) * FrameMs}
		}
		out = append(out, s)
	}
	return out
}

// runFxLocked processes one frame of target i in place.
func (e *Engine) runFxLocked(i int, buf []float64) {
	c := e.fx[i]
	if !c.process(buf) {
		c.on, c.want, c.fade = false, false, nil
		c.err = "Effects were switched off after an invalid value; the dry sound continued"
		log.Printf("DJ: FX %s: non-finite output, bypassed", fxTargetNames[i])
		e.notify()
	}
}

// fxFadesStepLocked advances every on/off fade by one frame. Called once
// per mixed frame, and once per 20 ms tick while nothing is mixed, so a
// fade keeps real time (and the slider on screen stays truthful) either way.
func (e *Engine) fxFadesStepLocked() {
	for _, c := range e.fx {
		f := c.fade
		if f == nil {
			continue
		}
		f.pos++
		p := float64(f.pos) / float64(max(1, f.frames))
		if p >= 1 {
			c.amount = f.to
			c.fade = nil
			if !c.want {
				c.on = false
			}
			e.notify()
			continue
		}
		c.amount = f.from + (f.to-f.from)*p
	}
}

// fadeToLocked starts moving c's strength to `to` over the crossfade time.
func (e *Engine) fadeToLocked(c *fxChain, to float64) {
	frames := secondsToFrames(e.fadeSeconds)
	if frames <= 0 || c.amount == to {
		c.amount, c.fade = to, nil
		if !c.want {
			c.on = false
		}
		return
	}
	c.fade = &fxFade{from: c.amount, to: to, frames: frames, startedAt: time.Now()}
}

// setEnabledLocked switches a target on (fade 0 -> its wet) or off (fade
// to 0, then stop processing). Switching mid-fade reverses from where it is.
func (e *Engine) setEnabledLocked(c *fxChain, on bool) {
	if on == c.want {
		return // already there or on its way
	}
	c.want = on
	if on {
		if !c.on {
			c.on, c.amount = true, 0
		}
		e.fadeToLocked(c, c.userWet)
	} else {
		e.fadeToLocked(c, 0)
	}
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

// fxChange applies f to a target. With deck sync on, a change to either
// deck is applied to both, the same way, so they stay identical.
func (e *Engine) fxChange(target string, f func(c *fxChain) error) error {
	i, err := fxTargetIndex(target)
	if err != nil {
		return err
	}
	e.mu.Lock()
	idx := []int{i}
	if e.fxLink && (i == fxDeckA || i == fxDeckB) {
		idx = []int{fxDeckA, fxDeckB}
	}
	for _, j := range idx {
		if err := f(e.fx[j]); err != nil {
			e.mu.Unlock()
			return err
		}
		e.fx[j].err = ""
	}
	e.mu.Unlock()
	e.notify()
	return nil
}

// SetFxLink turns deck sync on or off. Turning it on makes Deck B match
// Deck A: B's params glide to A's, and its on/off and Wet fade to A's
// over the crossfade time, like a switch, rather than jumping.
func (e *Engine) SetFxLink(on bool) {
	e.mu.Lock()
	was := e.fxLink
	e.fxLink = on
	if on && !was {
		e.matchFxLocked(e.fx[fxDeckB], e.fx[fxDeckA])
	}
	e.mu.Unlock()
	e.notify()
}

// FxLinked reports whether deck sync is on.
func (e *Engine) FxLinked() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.fxLink
}

// matchFxLocked makes dst take src's preset, params, switch and Wet.
func (e *Engine) matchFxLocked(dst, src *fxChain) {
	if src.presetID != nil {
		id := *src.presetID
		dst.presetID = &id
	} else {
		dst.presetID = nil
	}
	dst.presetName, dst.preset, dst.p = src.presetName, src.preset, src.p
	dst.userWet = src.userWet
	dst.want = src.want
	to := 0.0
	if src.want {
		to = src.userWet
		if !dst.on {
			dst.on, dst.amount = true, 0
		}
	}
	e.fadeToLocked(dst, to)
	dst.err = ""
}

// SetFxPreset loads a preset onto a target. A target that was off is
// switched on (fading in). Playback continues; the chain glides to the new
// values.
func (e *Engine) SetFxPreset(target string, id int64, name string, p FxParams) error {
	return e.fxChange(target, func(c *fxChain) error {
		c.presetID = &id
		c.presetName = name
		c.preset = p
		c.p = p
		e.setEnabledLocked(c, true)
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

// SetFxEnabled is a target's on/off switch; it fades (see top of file).
func (e *Engine) SetFxEnabled(target string, on bool) error {
	return e.fxChange(target, func(c *fxChain) error {
		e.setEnabledLocked(c, on)
		return nil
	})
}

// fxAllTargets: what "All on / All off" switches. The music bus is left
// alone: it's set up per scene, not something to flip with the decks.
var fxAllTargets = []int{fxDeckA, fxDeckB, fxSfx}

// SetFxAll switches both decks and the soundboard on or off together, each
// fading like its own switch.
func (e *Engine) SetFxAll(on bool) {
	e.mu.Lock()
	for _, i := range fxAllTargets {
		c := e.fx[i]
		e.setEnabledLocked(c, on)
		c.err = ""
	}
	e.mu.Unlock()
	e.notify()
}

// SetFxWet sets a target's strength directly (the Wet fader): it cancels
// any on/off fade, and moving it on a target that's off switches it on at
// that strength, since the slider showed 0 for "off".
func (e *Engine) SetFxWet(target string, wet float64) error {
	if wet != wet { // NaN
		return errNonFinite
	}
	return e.fxChange(target, func(c *fxChain) error {
		w := clamp01(wet)
		c.userWet, c.amount, c.fade = w, w, nil
		c.want, c.on = true, true
		return nil
	})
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
	Enabled    bool     // the switch (a fade's destination)
	Wet        float64  // the user's strength setting
	Params     FxParams
	Err        string
}

func (e *Engine) FxAssignments() []FxAssignment {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make([]FxAssignment, 0, fxTargetCount)
	for i, c := range e.fx {
		out = append(out, FxAssignment{Target: fxTargetNames[i], PresetID: c.presetID, PresetName: c.presetName,
			Preset: c.preset, Enabled: c.want, Wet: c.userWet, Params: c.p})
	}
	return out
}

// RestoreFx applies saved assignments at startup (the mixer is silent then,
// so targets start where their switch says, without a fade).
func (e *Engine) RestoreFx(as []FxAssignment) {
	e.mu.Lock()
	for _, a := range as {
		i, err := fxTargetIndex(a.Target)
		if err != nil {
			continue
		}
		c := e.fx[i]
		c.presetID, c.presetName, c.preset = a.PresetID, a.PresetName, a.Preset
		c.p, c.err = a.Params, a.Err
		c.want, c.on, c.userWet, c.fade = a.Enabled, a.Enabled, clamp01(a.Wet), nil
		c.amount = 0
		if a.Enabled {
			c.amount = c.userWet
		}
	}
	e.mu.Unlock()
	e.notify()
}
