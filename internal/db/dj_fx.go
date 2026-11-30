package db

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/jackc/pgx/v5"
)

// Effects presets and per-target assignments (DJ v5). Params are stored as
// JSON with a schemaVersion; the dj package parses and validates them, so
// this layer stays a plain store.
//
// Built-in presets are seeded by slug on every start and their params
// overwritten from code: they are read-only in the app (edit = Save As), so
// tuning them in code reaches existing installs.

type FxPreset struct {
	ID       int64           `json:"id"`
	Name     string          `json:"name"`
	Builtin  bool            `json:"builtin"`
	Slug     string          `json:"slug,omitempty"`
	Params   json.RawMessage `json:"params"`
	Position int             `json:"position"`
}

// FxTargetRow is one target's saved assignment.
type FxTargetRow struct {
	Target   string
	PresetID *int64
	Enabled  bool
	Wet      float64
	Params   json.RawMessage
}

var ErrBuiltinPreset = errors.New("built-in presets can't be changed; save a copy with Save As")
var ErrPresetName = errors.New("a preset with that name already exists")

func migrateFx(ctx context.Context) error {
	stmts := []string{
		`CREATE TABLE IF NOT EXISTS dj_fx_presets (
			id BIGSERIAL PRIMARY KEY,
			name TEXT NOT NULL,
			builtin BOOLEAN NOT NULL DEFAULT FALSE,
			slug TEXT UNIQUE,
			params JSONB NOT NULL,
			position INT NOT NULL DEFAULT 0,
			created_at TIMESTAMPTZ DEFAULT NOW(),
			updated_at TIMESTAMPTZ DEFAULT NOW()
		)`,
		`CREATE UNIQUE INDEX IF NOT EXISTS dj_fx_presets_name ON dj_fx_presets (lower(name))`,
		`CREATE TABLE IF NOT EXISTS dj_fx_targets (
			target TEXT PRIMARY KEY,
			preset_id BIGINT REFERENCES dj_fx_presets(id) ON DELETE SET NULL,
			enabled BOOLEAN NOT NULL DEFAULT FALSE,
			wet REAL NOT NULL DEFAULT 1,
			params JSONB NOT NULL,
			updated_at TIMESTAMPTZ DEFAULT NOW()
		)`,
	}
	for _, s := range stmts {
		if _, err := pool.Exec(ctx, s); err != nil {
			return err
		}
	}
	return nil
}

// SeedFxPresets inserts or refreshes the built-ins, in the given order.
func SeedFxPresets(ctx context.Context, seeds []FxPreset) error {
	for i, s := range seeds {
		_, err := pool.Exec(ctx, `
			INSERT INTO dj_fx_presets (name, builtin, slug, params, position)
			VALUES ($1, TRUE, $2, $3, $4)
			ON CONFLICT (slug) DO UPDATE SET name = EXCLUDED.name, params = EXCLUDED.params,
				position = EXCLUDED.position, builtin = TRUE, updated_at = NOW()`,
			s.Name, s.Slug, []byte(s.Params), i)
		if err != nil {
			return fmt.Errorf("seed preset %s: %w", s.Slug, err)
		}
	}
	return nil
}

const fxPresetCols = `id, name, builtin, COALESCE(slug, ''), params, position`

func scanFxPreset(row pgx.Row) (FxPreset, error) {
	var p FxPreset
	var raw []byte
	err := row.Scan(&p.ID, &p.Name, &p.Builtin, &p.Slug, &raw, &p.Position)
	p.Params = raw
	return p, err
}

// ListFxPresets: built-ins in their order, then the user's by name.
func ListFxPresets(ctx context.Context) ([]FxPreset, error) {
	rows, err := pool.Query(ctx, `SELECT `+fxPresetCols+` FROM dj_fx_presets
		ORDER BY builtin DESC, position, lower(name)`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []FxPreset{}
	for rows.Next() {
		p, err := scanFxPreset(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

func GetFxPreset(ctx context.Context, id int64) (*FxPreset, error) {
	p, err := scanFxPreset(pool.QueryRow(ctx, `SELECT `+fxPresetCols+` FROM dj_fx_presets WHERE id = $1`, id))
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &p, nil
}

func isUniqueViolation(err error) bool {
	return err != nil && strings.Contains(err.Error(), "SQLSTATE 23505")
}

func CreateFxPreset(ctx context.Context, name string, params json.RawMessage) (*FxPreset, error) {
	p, err := scanFxPreset(pool.QueryRow(ctx, `
		INSERT INTO dj_fx_presets (name, params) VALUES ($1, $2) RETURNING `+fxPresetCols,
		name, []byte(params)))
	if isUniqueViolation(err) {
		return nil, ErrPresetName
	}
	if err != nil {
		return nil, err
	}
	return &p, nil
}

// UpdateFxPreset changes a user preset's name and/or params (nil = keep).
// Returns nil, nil when there's no such preset.
func UpdateFxPreset(ctx context.Context, id int64, name *string, params json.RawMessage) (*FxPreset, error) {
	cur, err := GetFxPreset(ctx, id)
	if err != nil || cur == nil {
		return nil, err
	}
	if cur.Builtin {
		return nil, ErrBuiltinPreset
	}
	if name != nil {
		cur.Name = *name
	}
	if params != nil {
		cur.Params = params
	}
	_, err = pool.Exec(ctx, `UPDATE dj_fx_presets SET name = $2, params = $3, updated_at = NOW() WHERE id = $1`,
		id, cur.Name, []byte(cur.Params))
	if isUniqueViolation(err) {
		return nil, ErrPresetName
	}
	if err != nil {
		return nil, err
	}
	return cur, nil
}

// DeleteFxPreset removes a user preset. found=false when there's none.
func DeleteFxPreset(ctx context.Context, id int64) (found bool, err error) {
	cur, err := GetFxPreset(ctx, id)
	if err != nil || cur == nil {
		return false, err
	}
	if cur.Builtin {
		return true, ErrBuiltinPreset
	}
	_, err = pool.Exec(ctx, `DELETE FROM dj_fx_presets WHERE id = $1`, id)
	return true, err
}

func ListFxTargets(ctx context.Context) ([]FxTargetRow, error) {
	rows, err := pool.Query(ctx, `SELECT target, preset_id, enabled, wet, params FROM dj_fx_targets`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []FxTargetRow
	for rows.Next() {
		var r FxTargetRow
		var wet float32
		var raw []byte
		if err := rows.Scan(&r.Target, &r.PresetID, &r.Enabled, &wet, &raw); err != nil {
			return nil, err
		}
		// REAL is float32: round so 0.7 reads back as 0.7, not 0.69999999.
		r.Wet, r.Params = math.Round(float64(wet)*1e4)/1e4, raw
		out = append(out, r)
	}
	return out, rows.Err()
}

// SaveFxTargets upserts every target in one transaction.
func SaveFxTargets(ctx context.Context, rows []FxTargetRow) error {
	tx, err := pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(ctx)
	for _, r := range rows {
		_, err := tx.Exec(ctx, `
			INSERT INTO dj_fx_targets (target, preset_id, enabled, wet, params) VALUES ($1, $2, $3, $4, $5)
			ON CONFLICT (target) DO UPDATE SET preset_id = EXCLUDED.preset_id, enabled = EXCLUDED.enabled,
				wet = EXCLUDED.wet, params = EXCLUDED.params, updated_at = NOW()`,
			r.Target, r.PresetID, r.Enabled, r.Wet, []byte(r.Params))
		if err != nil {
			return err
		}
	}
	return tx.Commit(ctx)
}
