// Effects helpers for the FX strip and rack (server side: internal/dj/fx.go,
// fxdsp.go). The EQ curve is computed here from the parameters in dj_state;
// the server never sends curves or coefficients.
import type { FxParams, FxTarget } from '$lib/types';
import { djCmd, djSend } from './control';

export const FX_TARGETS: { id: FxTarget; label: string; short: string; color: string }[] = [
  { id: 'deckA', label: 'Deck A', short: 'A', color: 'var(--deck-a)' },
  { id: 'deckB', label: 'Deck B', short: 'B', color: 'var(--deck-b)' },
  { id: 'music', label: 'Music bus', short: 'Music', color: 'var(--text-2)' },
  { id: 'sfx', label: 'SFX bus', short: 'SFX', color: 'var(--text-2)' },
];

export const FX_TIPS = {
  wet: 'How strongly the preset applies: 0% is the clean sound, 100% the full preset. Filters ease in from the edge of the audio band, EQ and reverb scale with it.',
  bypass: 'On / off fades the effect in or out over the crossfade time (watch the Wet slider). Settings are kept while off.',
};

// Must match the server's limits (fx.go).
export const LIM = {
  hz: [20, 20000] as const,
  gain: 18,
  q: [0.1, 10] as const,
  hp: [20, 2000] as const,
  lp: [200, 20000] as const,
  decay: [200, 10000] as const,
  preDelay: 200,
};

const FS = 48000;

// ---- Log-scale mapping for knobs and the graph's x axis ----
export const toLog = (v: number, lo: number, hi: number) => Math.log(v / lo) / Math.log(hi / lo);
export const fromLog = (t: number, lo: number, hi: number) => lo * Math.pow(hi / lo, Math.max(0, Math.min(1, t)));

export function fmtHz(hz: number): string {
  if (hz >= 1000) return `${(hz / 1000).toFixed(hz >= 10000 ? 1 : 2).replace(/\.?0+$/, '')} kHz`;
  return `${Math.round(hz)} Hz`;
}
export const fmtDb = (db: number) => `${db > 0 ? '+' : db < 0 ? '−' : ''}${Math.abs(db).toFixed(1)} dB`;
export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
export const pct = (v: number) => `${Math.round(v * 100)}%`;

// ---- Response (dB) of the chain at one frequency ----
// The server's filters are trapezoidal SVFs, i.e. the bilinear transform of
// these analog prototypes, so evaluating them at the prewarped frequency
// gives the exact digital magnitude.

type C = [number, number];
const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cdiv = (a: C, b: C): C => {
  const d = b[0] * b[0] + b[1] * b[1];
  return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
};
const cabs = (a: C) => Math.hypot(a[0], a[1]);

/** |H| of one SVF stage at f. */
function stageMag(kind: 'lp' | 'hp' | 'peaking' | 'lowshelf' | 'highshelf', f: number, fc: number, q: number, gainDb = 0): number {
  const A = Math.pow(10, gainDb / 40);
  let w = Math.tan((Math.PI * Math.min(f, FS * 0.4999)) / FS) / Math.tan((Math.PI * Math.min(fc, FS * 0.46)) / FS);
  let k = 1 / q;
  if (kind === 'lowshelf') w *= Math.sqrt(A);
  if (kind === 'highshelf') w /= Math.sqrt(A);
  if (kind === 'peaking') k = 1 / (q * A);
  const s: C = [0, w];
  const den: C = [1 - w * w, k * w]; // s^2 + k s + 1
  const lp = cdiv([1, 0], den);
  const bp = cdiv(s, den);
  const hp = cdiv(cmul(s, s), den);
  switch (kind) {
    case 'lp':
      return cabs(lp);
    case 'hp':
      return cabs(hp);
    case 'peaking':
      return cabs([1 + k * (A * A - 1) * bp[0], k * (A * A - 1) * bp[1]]);
    case 'lowshelf': {
      const m1 = k * (A - 1), m2 = A * A - 1;
      return cabs([1 + m1 * bp[0] + m2 * lp[0], m1 * bp[1] + m2 * lp[1]]);
    }
    case 'highshelf': {
      const m1 = k * (1 - A) * A, m2 = 1 - A * A;
      return cabs([A * A + m1 * bp[0] + m2 * lp[0], m1 * bp[1] + m2 * lp[1]]);
    }
  }
}

const BUTTER: Record<number, number[]> = { 12: [0.70710678], 24: [0.5411961, 1.30656296] };

/**
 * Chain magnitude in dB at f. strength 0..1 morphs the way the server does
 * (wet): filter cutoffs ease in from the band edge, EQ and output gain scale.
 * Reverb is left out: it adds a tail, not a steady response.
 */
export function responseDb(p: FxParams, f: number, strength = 1): number {
  const d = Math.max(0, Math.min(1, strength));
  if (d === 0) return 0;
  let db = p.outputDb * d;
  const filt = (cfg: FxParams['lowPass'], kind: 'lp' | 'hp', open: number) => {
    if (!cfg.enabled) return;
    const hz = Math.exp(Math.log(open) + d * (Math.log(cfg.hz) - Math.log(open)));
    for (const q of BUTTER[cfg.slope] ?? BUTTER[12]) db += 20 * Math.log10(stageMag(kind, f, hz, q));
  };
  filt(p.highPass, 'hp', 10);
  filt(p.lowPass, 'lp', 22000);
  if (p.eq.enabled) {
    for (const b of p.eq.bands) {
      if (b.gainDb !== 0) db += 20 * Math.log10(stageMag(b.type, f, b.hz, b.q, b.gainDb * d));
    }
  }
  return db;
}

// ---- Sending parameter edits ----

/**
 * Coalescing sender for one target's parameter edits: while dragging, at
 * most one fx.param per 33 ms carrying every path changed since the last
 * send; on release the final values, acknowledged.
 */
export function paramSender(target: () => FxTarget) {
  let pending: Record<string, unknown> = {};
  let all: Record<string, unknown> = {};
  let last = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const flush = () => {
    timer = undefined;
    if (!Object.keys(pending).length) return;
    last = Date.now();
    djSend('fx.param', { target: target(), set: pending });
    pending = {};
  };
  return {
    input(set: Record<string, unknown>) {
      Object.assign(pending, set);
      Object.assign(all, set);
      const wait = 33 - (Date.now() - last);
      if (wait <= 0) flush();
      else if (!timer) timer = setTimeout(flush, wait);
    },
    /** Final values of this gesture (everything it touched), acknowledged. */
    commit(set: Record<string, unknown> = {}): Promise<void> {
      clearTimeout(timer);
      timer = undefined;
      const final = { ...all, ...set };
      pending = {};
      all = {};
      last = Date.now();
      if (!Object.keys(final).length) return Promise.resolve();
      return djCmd('fx.param', { target: target(), set: final });
    },
  };
}
