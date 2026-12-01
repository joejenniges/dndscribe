package dj

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/joe/dndscribe-go/internal/db"
)

// Effects API. Preset definitions are edited over HTTP (like scenes and
// pads) and announced with the library-changed notice; live target changes
// (preset choice, bypass, wet, parameter tweaks) are WebSocket commands
// with the usual id/ack and full-state broadcast.
//
//	GET    /api/dj/fx/presets
//	POST   /api/dj/fx/presets        {name, params?, target?}  Save As
//	PUT    /api/dj/fx/presets/{id}   {name?, params?, target?} rename / Save changes
//	DELETE /api/dj/fx/presets/{id}
//
// With target, the params come from that target's live values and the
// target is attached to the saved preset (so it no longer shows modified).
//
// WS: fx.preset {target, presetId}, fx.enable {target, on},
// fx.wet {target, value}, fx.param {target, set: {path: value}},
// fx.reset {target}, fx.all {on} (both decks and the soundboard at once,
// no target), fx.link {on} (deck sync, no target).

func (h *Handler) registerFx() {
	m := h.mux
	m.HandleFunc("GET /api/dj/fx/presets", func(w http.ResponseWriter, r *http.Request) {
		ps, err := db.ListFxPresets(r.Context())
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, ps)
	})

	m.HandleFunc("POST /api/dj/fx/presets", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Name   string          `json:"name"`
			Params json.RawMessage `json:"params"`
			Target string          `json:"target"`
		}
		if err := readBody(r, &body); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid body")
			return
		}
		name, err := presetName(body.Name)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		p, err := h.presetParams(body.Params, body.Target)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		raw, _ := json.Marshal(p)
		created, err := db.CreateFxPreset(r.Context(), name, raw)
		if err != nil {
			writeErr(w, presetStatus(err), err.Error())
			return
		}
		if body.Target != "" {
			_ = h.engine.AdoptFxPreset(body.Target, created.ID, created.Name, p)
			h.saveFxSoon()
		}
		h.changed()
		writeJSON(w, http.StatusOK, created)
	})

	m.HandleFunc("PUT /api/dj/fx/presets/{id}", func(w http.ResponseWriter, r *http.Request) {
		id, ok := pathID(w, r)
		if !ok {
			return
		}
		var body struct {
			Name   *string         `json:"name"`
			Params json.RawMessage `json:"params"`
			Target string          `json:"target"`
		}
		if err := readBody(r, &body); err != nil {
			writeErr(w, http.StatusBadRequest, "invalid body")
			return
		}
		if body.Name != nil {
			n, err := presetName(*body.Name)
			if err != nil {
				writeErr(w, http.StatusBadRequest, err.Error())
				return
			}
			body.Name = &n
		}
		var raw json.RawMessage
		var p FxParams
		if body.Params != nil || body.Target != "" {
			var err error
			if p, err = h.presetParams(body.Params, body.Target); err != nil {
				writeErr(w, http.StatusBadRequest, err.Error())
				return
			}
			raw, _ = json.Marshal(p)
		}
		saved, err := db.UpdateFxPreset(r.Context(), id, body.Name, raw)
		if err != nil {
			writeErr(w, presetStatus(err), err.Error())
			return
		}
		if saved == nil {
			writeErr(w, http.StatusNotFound, "no such preset")
			return
		}
		sp, err := ParseFxParams(saved.Params)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		if body.Target != "" {
			_ = h.engine.AdoptFxPreset(body.Target, saved.ID, saved.Name, sp)
		}
		h.engine.FxPresetSaved(saved.ID, saved.Name, sp)
		h.saveFxSoon()
		h.changed()
		writeJSON(w, http.StatusOK, saved)
	})

	m.HandleFunc("DELETE /api/dj/fx/presets/{id}", func(w http.ResponseWriter, r *http.Request) {
		id, ok := pathID(w, r)
		if !ok {
			return
		}
		found, err := db.DeleteFxPreset(r.Context(), id)
		if err != nil {
			writeErr(w, presetStatus(err), err.Error())
			return
		}
		if !found {
			writeErr(w, http.StatusNotFound, "no such preset")
			return
		}
		h.engine.FxPresetDeleted(id)
		h.saveFxSoon()
		h.changed()
		writeJSON(w, http.StatusOK, map[string]bool{"success": true})
	})
}

func presetName(s string) (string, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", errors.New("a preset needs a name")
	}
	if len([]rune(s)) > 60 {
		return "", errors.New("preset names are at most 60 characters")
	}
	return s, nil
}

func presetStatus(err error) int {
	switch {
	case errors.Is(err, db.ErrBuiltinPreset):
		return http.StatusForbidden
	case errors.Is(err, db.ErrPresetName):
		return http.StatusConflict
	}
	return http.StatusInternalServerError
}

// presetParams: explicit params, or a target's live ones.
func (h *Handler) presetParams(raw json.RawMessage, target string) (FxParams, error) {
	if target != "" {
		p, _, err := h.engine.FxTargetParams(target)
		return p, err
	}
	if raw == nil {
		return FxParams{}, errors.New("params or target is required")
	}
	return ParseFxParams(raw)
}

// runFx runs an fx.* WebSocket command. Parsed separately from the other
// commands because fx.param values may be numbers, booleans or strings.
func (h *Handler) runFx(ctx context.Context, c wsCommand) error {
	var a struct {
		Target   string                     `json:"target"`
		PresetID *int64                     `json:"presetId"`
		On       *bool                      `json:"on"`
		Value    *float64                   `json:"value"`
		Set      map[string]json.RawMessage `json:"set"`
	}
	if len(c.Args) > 0 {
		if err := json.Unmarshal(c.Args, &a); err != nil {
			return fmt.Errorf("bad args for %s: %v", c.Cmd, err)
		}
	}
	e := h.engine
	if c.Cmd == "fx.all" {
		if a.On == nil {
			return errors.New("fx.all needs on")
		}
		e.SetFxAll(*a.On)
		h.saveFxSoon()
		return nil
	}
	if c.Cmd == "fx.link" {
		if a.On == nil {
			return errors.New("fx.link needs on")
		}
		e.SetFxLink(*a.On)
		h.saveFxSoon()
		go func(on bool) {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if err := db.SetSetting(ctx, db.SettingDJFxLink, on); err != nil {
				log.Printf("DJ: save FX sync: %v", err)
			}
		}(*a.On)
		return nil
	}
	if a.Target == "" {
		return fmt.Errorf("%s needs a target", c.Cmd)
	}
	var err error
	switch c.Cmd {
	case "fx.preset":
		if a.PresetID == nil {
			return errors.New("fx.preset needs presetId")
		}
		p, gerr := db.GetFxPreset(ctx, *a.PresetID)
		if gerr != nil {
			return gerr
		}
		if p == nil {
			return errors.New("that preset no longer exists")
		}
		params, perr := ParseFxParams(p.Params)
		if perr != nil {
			return fmt.Errorf("preset %q is invalid: %v", p.Name, perr)
		}
		err = e.SetFxPreset(a.Target, p.ID, p.Name, params)
	case "fx.enable":
		if a.On == nil {
			return errors.New("fx.enable needs on")
		}
		err = e.SetFxEnabled(a.Target, *a.On)
	case "fx.wet":
		if a.Value == nil {
			return errors.New("fx.wet needs value")
		}
		err = e.SetFxWet(a.Target, *a.Value)
	case "fx.param":
		err = e.SetFxParams(a.Target, a.Set)
	case "fx.reset":
		err = e.ResetFx(a.Target)
	default:
		return errors.New("unknown command " + c.Cmd)
	}
	if err == nil {
		h.saveFxSoon()
	}
	return err
}

// saveFxSoon persists the targets shortly after the last change. A wet
// drag sends ~30 commands a second; one write after it settles is enough.
// Never called from the mixer.
func (h *Handler) saveFxSoon() {
	h.fxSaveMu.Lock()
	defer h.fxSaveMu.Unlock()
	if h.fxSaveTimer != nil {
		h.fxSaveTimer.Stop()
	}
	h.fxSaveTimer = time.AfterFunc(400*time.Millisecond, h.saveFx)
}

func (h *Handler) saveFx() {
	var rows []db.FxTargetRow
	for _, a := range h.engine.FxAssignments() {
		raw, _ := json.Marshal(a.Params)
		rows = append(rows, db.FxTargetRow{Target: a.Target, PresetID: a.PresetID, Enabled: a.Enabled, Wet: a.Wet, Params: raw})
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := db.SaveFxTargets(ctx, rows); err != nil {
		log.Printf("DJ: save effects: %v", err)
	}
}

// LoadFx seeds the built-in presets and restores each target's saved
// setup. Called once at startup, before playback. A target that was never
// saved starts on Clean, bypassed. Saved params that no longer validate
// fall back to Clean with a warning in state.
func (h *Handler) LoadFx(ctx context.Context) error {
	var seeds []db.FxPreset
	for _, s := range BuiltinFxPresets() {
		raw, _ := json.Marshal(s.Params)
		seeds = append(seeds, db.FxPreset{Slug: s.Slug, Name: s.Name, Params: raw})
	}
	if err := db.SeedFxPresets(ctx, seeds); err != nil {
		return err
	}
	presets, err := db.ListFxPresets(ctx)
	if err != nil {
		return err
	}
	byID := map[int64]db.FxPreset{}
	var clean *db.FxPreset
	for i, p := range presets {
		byID[p.ID] = p
		if p.Slug == "clean" {
			clean = &presets[i]
		}
	}
	rows, err := db.ListFxTargets(ctx)
	if err != nil {
		return err
	}
	saved := map[string]db.FxTargetRow{}
	for _, r := range rows {
		saved[r.Target] = r
	}
	var as []FxAssignment
	for _, name := range fxTargetNames {
		a := FxAssignment{Target: name, Wet: 1, Params: DefaultFxParams(), Preset: DefaultFxParams()}
		if clean != nil {
			id := clean.ID
			a.PresetID, a.PresetName = &id, clean.Name
		}
		r, ok := saved[name]
		if ok {
			params, perr := ParseFxParams(r.Params)
			if perr != nil {
				a.Err = fmt.Sprintf("Saved effects were invalid (%v); reset to Clean", perr)
				log.Printf("DJ: FX %s: %s", name, a.Err)
			} else {
				a.Enabled, a.Wet, a.Params = r.Enabled, r.Wet, params
				a.PresetID, a.PresetName, a.Preset = nil, "", params
				if r.PresetID != nil {
					if p, ok := byID[*r.PresetID]; ok {
						if pp, err := ParseFxParams(p.Params); err == nil {
							id := p.ID
							a.PresetID, a.PresetName, a.Preset = &id, p.Name, pp
						}
					}
				}
			}
		}
		as = append(as, a)
	}
	h.engine.RestoreFx(as)
	// The decks were saved identical while synced, so restoring the flag
	// after the targets changes nothing audible.
	link := false
	if _, err := db.GetSetting(ctx, db.SettingDJFxLink, &link); err != nil {
		log.Printf("DJ: read FX sync: %v", err)
	}
	if link {
		h.engine.SetFxLink(true)
	}
	return nil
}
