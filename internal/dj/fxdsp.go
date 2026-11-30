package dj

import "math"

// Effects DSP. Runs inside the mixer (engine.tick, under e.mu) on 20 ms
// frames of interleaved stereo float64 in int16 scale. No allocation, no
// I/O, no locks here: control changes only write a chain's target fields
// (also under e.mu) and the chain glides toward them.
//
// Chain order: high-pass -> low-pass -> 5 EQ bands -> reverb (dry/wet) ->
// output gain.

// fxSub: parameters are smoothed and filter coefficients recomputed every
// 32 samples (0.67 ms), so a preset change or a fader drag sweeps instead
// of stepping.
const fxSub = 32

// Smoothing time constants (seconds).
const (
	fxTau     = 0.04 // EQ, filters, gains: a preset change settles in ~0.2 s
	fxTauRoom = 0.25 // reverb delay lengths: slow, so a drag warbles, never clicks
)

// fxIdleLevel: below half an LSB of 16-bit output counts as silence.
const fxIdleLevel = 0.5

func smoothCoef(tau float64) float64 { return 1 - math.Exp(-fxSub/(SampleRate*tau)) }

var (
	fxA     = smoothCoef(fxTau)
	fxARoom = smoothCoef(fxTauRoom)
)

// glide moves *s toward t by coefficient a, snapping when close.
func glide(s *float64, t, a, eps float64) {
	d := t - *s
	if math.Abs(d) <= eps {
		*s = t
		return
	}
	*s += d * a
}

// ---- State-variable filter (Andrew Simper / Cytomic, trapezoidal) ----
//
// WHY an SVF and not a direct-form biquad: coefficients change every 32
// samples while parameters glide; the SVF's state is the integrators'
// "voltage", which stays meaningful when coefficients change, so modulation
// doesn't produce the bursts a direct-form biquad can.

const (
	svfPeak = iota
	svfLowShelf
	svfHighShelf
	svfLP
	svfHP
)

// m0..m2 (the output mix) glide sample by sample from their previous
// values to the new ones across a sub-block: a gain change otherwise steps
// every 32 samples, which is audible as zipper noise on a fast sweep.
type svfCoef struct {
	a1, a2, a3 float64
	m0, m1, m2 float64 // in use, advanced by run
	d0, d1, d2 float64 // per-sample step toward the latest set()
	left       int     // samples of stepping left
	primed     bool
}

type svf struct{ ic1, ic2 float64 }

func (c *svfCoef) set(kind int, hz, q, gainDb float64) {
	var m0, m1, m2 float64
	hz = math.Min(hz, 0.46*SampleRate)
	A := math.Pow(10, gainDb/40)
	g := math.Tan(math.Pi * hz / SampleRate)
	k := 1 / q
	switch kind {
	case svfPeak:
		k = 1 / (q * A)
		m0, m1, m2 = 1, k*(A*A-1), 0
	case svfLowShelf:
		g /= math.Sqrt(A)
		m0, m1, m2 = 1, k*(A-1), A*A-1
	case svfHighShelf:
		g *= math.Sqrt(A)
		m0, m1, m2 = A*A, k*(1-A)*A, 1-A*A
	case svfLP:
		m0, m1, m2 = 0, 0, 1
	case svfHP:
		m0, m1, m2 = 1, -k, -1
	}
	c.a1 = 1 / (1 + g*(g+k))
	c.a2 = g * c.a1
	c.a3 = g * c.a2
	if !c.primed {
		c.m0, c.m1, c.m2, c.primed = m0, m1, m2, true
		c.left = 0
		return
	}
	c.d0, c.d1, c.d2 = (m0-c.m0)/fxSub, (m1-c.m1)/fxSub, (m2-c.m2)/fxSub
	c.left = fxSub
}

// advance moves the output mix one sample along its glide. Called once per
// sample (not per channel) by the chain.
func (c *svfCoef) advance() {
	if c.left > 0 {
		c.m0 += c.d0
		c.m1 += c.d1
		c.m2 += c.d2
		c.left--
	}
}

func (s *svf) run(c *svfCoef, v0 float64) float64 {
	v3 := v0 - s.ic2
	v1 := c.a1*s.ic1 + c.a2*v3
	v2 := s.ic2 + c.a2*s.ic1 + c.a3*v3
	s.ic1 = 2*v1 - s.ic1
	s.ic2 = 2*v2 - s.ic2
	return c.m0*v0 + c.m1*v1 + c.m2*v2
}

func bandKind(t string) int {
	switch t {
	case "lowshelf":
		return svfLowShelf
	case "highshelf":
		return svfHighShelf
	}
	return svfPeak
}

type fxBandState struct {
	kind        int     // type in use; changes only while depth is ~0
	depth       float64 // 0..1, dips to 0 to switch type without a click
	hz, q, gain float64 // smoothed (hz and q in log)
	coef        svfCoef
	st          [Channels]svf
}

// Butterworth Qs: one 2-pole stage for 12 dB/oct, two for 24.
var butterQ = map[int][2]float64{12: {0.70710678, 0}, 24: {0.54119610, 1.30656296}}

type fxFilterState struct {
	kind  int // svfHP or svfLP
	slope int // in use; changes only at depth 0
	depth float64
	// mix blends the stage's output with its input over the last 5% of
	// depth. WHY: even at its open cutoff a filter phase-shifts the band a
	// little (10 Hz high-pass: ~6 degrees at 220 Hz), so dropping the stage
	// outright, or resetting it, steps the waveform: a click. Fading it in
	// and out (per sample) doesn't.
	mix, mixPrev float64
	hz           float64 // smoothed effective cutoff, log
	coef         [2]svfCoef
	st           [2][Channels]svf
}

// open: the cutoff where the filter is (nearly) transparent. Depth 0 sits
// here and the stage is skipped entirely.
func (f *fxFilterState) open() float64 {
	if f.kind == svfHP {
		return 10
	}
	return 22000
}

// ---- Reverb ----
//
// Freeverb topology (Jezar, public domain): 8 parallel low-pass-feedback
// combs into 4 series allpasses per channel, the right channel's delays 23
// samples longer for width. Changed from stock Freeverb:
//   - each comb's feedback comes from the decay time (RT60) and its own
//     length, so decayMs means seconds-to-silence, not an abstract "room";
//   - each comb's input is scaled by sqrt(1-g^2), so every decay time puts
//     out the same total energy (a long tail is spread out, not louder);
//   - room size scales the comb lengths, read with linear interpolation
//     from a buffer sized for the largest room, gliding slowly.

var combBase = [8]float64{1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617}
var apBase = [4]float64{556, 441, 341, 225}

const (
	revSpread   = 23
	revRate     = SampleRate / 44100.0
	revScaleMin = 0.5
	revScaleMax = 1.5
	revDampMax  = 0.5
	revAPGain   = 0.5
)

type delayLine struct {
	buf []float64
	w   int
}

func newDelay(n int) delayLine { return delayLine{buf: make([]float64, n)} }

// read returns the sample d samples ago (fractional, d >= 1).
func (l *delayLine) read(d float64) float64 {
	n := len(l.buf)
	i := int(d)
	f := d - float64(i)
	a := l.w - i
	if a < 0 {
		a += n
	}
	b := a - 1
	if b < 0 {
		b += n
	}
	return l.buf[a]*(1-f) + l.buf[b]*f
}

func (l *delayLine) write(v float64) {
	l.buf[l.w] = v
	l.w++
	if l.w == len(l.buf) {
		l.w = 0
	}
}

func (l *delayLine) clear() {
	for i := range l.buf {
		l.buf[i] = 0
	}
}

type comb struct {
	line  delayLine
	base  float64 // length at scale 1, samples
	store float64 // damping low-pass state
	fb    float64
	norm  float64
}

type allpass struct {
	line delayLine
	n    float64
}

type reverb struct {
	combs [Channels][8]comb
	aps   [Channels][4]allpass
	pre   delayLine

	scale, preDelay, damp, decay float64 // smoothed
	quiet                        int     // consecutive silent frames
	idle                         bool
}

func newReverb() *reverb {
	r := &reverb{idle: true, scale: 1, decay: 2200}
	for c := 0; c < Channels; c++ {
		for i := range r.combs[c] {
			base := (combBase[i] + float64(c*revSpread)) * revRate
			r.combs[c][i] = comb{line: newDelay(int(base*revScaleMax) + 4), base: base}
		}
		for i := range r.aps[c] {
			n := math.Round((apBase[i] + float64(c*revSpread)) * revRate)
			r.aps[c][i] = allpass{line: newDelay(int(n) + 2), n: n}
		}
	}
	r.pre = newDelay(int(fxPreDelayMax*SampleRate/1000) + 4)
	return r
}

func (r *reverb) clear() {
	for c := range r.combs {
		for i := range r.combs[c] {
			r.combs[c][i].line.clear()
			r.combs[c][i].store = 0
		}
		for i := range r.aps[c] {
			r.aps[c][i].line.clear()
		}
	}
	r.pre.clear()
	r.quiet = 0
	r.idle = true
}

// configure glides toward p and recomputes the combs' feedback.
func (r *reverb) configure(p FxReverb, snap bool) {
	scale := revScaleMin + p.RoomSize*(revScaleMax-revScaleMin)
	pre := p.PreDelayMs * SampleRate / 1000
	damp := p.Damping * revDampMax
	if snap {
		r.scale, r.preDelay, r.damp, r.decay = scale, pre, damp, p.DecayMs
	} else {
		glide(&r.scale, scale, fxARoom, 1e-5)
		glide(&r.preDelay, pre, fxARoom, 0.01)
		glide(&r.damp, damp, fxA, 1e-5)
		glide(&r.decay, p.DecayMs, fxA, 0.1)
	}
	t60 := r.decay / 1000 * SampleRate // in samples
	for c := range r.combs {
		for i := range r.combs[c] {
			cb := &r.combs[c][i]
			d := cb.base * r.scale
			cb.fb = math.Pow(10, -3*d/t60)
			cb.norm = math.Sqrt(1 - cb.fb*cb.fb)
		}
	}
}

// revInGain: 8 uncorrelated combs sum to 8x the energy of one; the extra
// -7.5 dB is measured (TestFxReverbLevelAcrossDecays): Freeverb's
// "allpasses" are not unity gain (about +1 dB each on noise), so steady
// noise through the full reverb lands near its dry level.
var revInGain = 1 / math.Sqrt(8) * math.Pow(10, -7.5/20)

// tick processes one input sample (mono send) into a stereo pair.
func (r *reverb) tick(in float64) (float64, float64) {
	r.pre.write(in)
	x := in
	if r.preDelay >= 1 {
		x = r.pre.read(r.preDelay)
	}
	x *= revInGain
	var out [Channels]float64
	d1 := r.damp
	d2 := 1 - d1
	for c := 0; c < Channels; c++ {
		s := 0.0
		for i := range r.combs[c] {
			cb := &r.combs[c][i]
			o := cb.line.read(cb.base * r.scale)
			cb.store = o*d2 + cb.store*d1
			if math.Abs(cb.store) < 1e-20 {
				cb.store = 0 // no denormals in a decaying loop
			}
			cb.line.write(x*cb.norm + cb.store*cb.fb)
			s += o
		}
		for i := range r.aps[c] {
			ap := &r.aps[c][i]
			b := ap.line.read(ap.n)
			ap.line.write(s + b*revAPGain)
			s = b - s
		}
		out[c] = s
	}
	return out[0], out[1]
}

// ---- Chain ----

type fxChain struct {
	// Control (set by commands; fx_control.go).
	p FxParams
	// on: processing. want: the switch. An off switch fades amount to 0
	// before on goes false (fx_control.go).
	on, want bool
	// amount: strength applied now, 0..1. userWet: the Wet setting, what
	// switching on fades up to. fade: an on/off move in progress.
	amount     float64
	userWet    float64
	fade       *fxFade
	presetID   *int64
	presetName string
	preset     FxParams // the preset's saved params, for "modified"
	err        string   // last fault, shown in state

	// DSP state.
	hp, lp      fxFilterState
	bands       [FxBands]fxBandState
	eqDepth     float64
	rev         *reverb
	send        float64 // reverb input, 0..1
	dry, wet    float64 // reverb mix gains
	outDb       float64
	transparent bool // nothing to do: output = input, stage states reset
	flushLeft   int  // Stop all: frames left in the reverb-output fade
	flushLen    int
	// sendHold: frames the reverb send stays shut after Stop all. WHY: when
	// the input stops, the high/low-pass filters ring on for a few frames
	// at a few LSB; with the send open that residue re-arms a just-cleared
	// reverb, which then rings at about -70 dBFS for its whole decay and
	// keeps the bot "speaking" in Discord for seconds after Stop all.
	sendHold int
	scratch  [FrameLen]float64
}

func newFxChain() *fxChain {
	c := &fxChain{p: DefaultFxParams(), amount: 1, userWet: 1, rev: newReverb(), dry: 1, transparent: true}
	c.preset = c.p
	c.hp.kind, c.lp.kind = svfHP, svfLP
	c.hp.slope, c.lp.slope = 12, 12
	c.hp.hz, c.lp.hz = math.Log(c.hp.open()), math.Log(c.lp.open())
	for i, b := range c.p.EQ.Bands {
		c.bands[i] = fxBandState{kind: bandKind(b.Type), depth: 1, hz: math.Log(b.Hz), q: math.Log(b.Q)}
	}
	return c
}

func (c *fxChain) modified() bool { return c.presetID != nil && c.p != c.preset }

// tailing: the reverb still has sound in it, so the mixer must keep running
// after every source has stopped.
func (c *fxChain) tailing() bool { return !c.rev.idle }

// reset drops all ringing state at once (voice disconnect, shutdown).
func (c *fxChain) reset() {
	c.rev.clear()
	c.resetFilters()
	c.flushLeft = 0
	c.sendHold = 0
	c.wet = 0
}

func (c *fxChain) resetFilters() {
	for i := range c.bands {
		c.bands[i].st = [Channels]svf{}
	}
	c.hp.st = [2][Channels]svf{}
	c.lp.st = [2][Channels]svf{}
}

// flush fades the reverb's output to silence over frames and clears it
// (Stop all must also stop the tails).
func (c *fxChain) flush(frames int) {
	c.sendHold = max(frames, 1) + fxSendHoldFrames
	if c.rev.idle {
		return
	}
	c.flushLeft, c.flushLen = max(frames, 1), max(frames, 1)
}

// fxSendHoldFrames: how long past the flush the send stays shut (0.5 s).
// A scene started straight after Stop all gets its reverb back after this,
// fading in.
const fxSendHoldFrames = 25

// level is the chain's overall strength target: on and wet.
func (c *fxChain) level() float64 {
	if !c.on {
		return 0
	}
	return c.amount
}

// step glides every smoothed value one sub-block toward its target and
// recomputes coefficients. Reports whether any stage is still doing work.
func (c *fxChain) step() bool {
	lvl := c.level()
	busy := false

	stage := func(enabled bool) float64 {
		if enabled {
			return lvl
		}
		return 0
	}
	filt := func(f *fxFilterState, cfg FxFilter) {
		t := stage(cfg.Enabled)
		if cfg.Slope != f.slope {
			t = 0 // dip out, switch slope, come back
			if f.depth == 0 && f.mixPrev == 0 {
				f.slope = cfg.Slope
				f.st = [2][Channels]svf{}
			}
		}
		glide(&f.depth, t, fxA, 1e-5)
		f.mixPrev = f.mix
		f.mix = math.Min(1, f.depth*20)
		open := math.Log(f.open())
		target := open + f.depth*(math.Log(cfg.Hz)-open)
		glide(&f.hz, target, fxA, 1e-4)
		if f.mix > 0 || f.mixPrev > 0 {
			busy = true
			qs := butterQ[f.slope]
			hz := math.Exp(f.hz)
			f.coef[0].set(f.kind, hz, qs[0], 0)
			if f.slope == 24 {
				f.coef[1].set(f.kind, hz, qs[1], 0)
			}
		} else {
			f.st = [2][Channels]svf{}
		}
	}
	filt(&c.hp, c.p.HighPass)
	filt(&c.lp, c.p.LowPass)

	glide(&c.eqDepth, stage(c.p.EQ.Enabled), fxA, 1e-5)
	for i := range c.bands {
		b := &c.bands[i]
		cfg := c.p.EQ.Bands[i]
		k := bandKind(cfg.Type)
		bt := 1.0
		if k != b.kind {
			bt = 0
			if b.depth < 1e-4 {
				b.kind = k
				b.st = [Channels]svf{}
			}
		}
		glide(&b.depth, bt, fxA, 1e-5)
		glide(&b.hz, math.Log(cfg.Hz), fxA, 1e-4)
		glide(&b.q, math.Log(cfg.Q), fxA, 1e-4)
		glide(&b.gain, cfg.GainDb, fxA, 1e-4)
		g := b.gain * b.depth * c.eqDepth
		if g != 0 {
			busy = true
			b.coef.set(b.kind, math.Exp(b.hz), math.Exp(b.q), g)
		}
	}

	// Reverb: bypass closes the send and lets the tail ring out at its
	// current level; the dry path returns to unity.
	// An on/off fade moves amount, so the reverb's mix (and its tail) fades
	// with everything else; once the target is off the send closes.
	rOn := c.on && c.p.Reverb.Enabled
	sendT, dryT := 0.0, 1.0
	if rOn {
		rw := c.p.Reverb.Wet * c.amount
		sendT = 1
		dryT = math.Cos(rw * math.Pi / 2)
		glide(&c.wet, math.Sin(rw*math.Pi/2), fxA, 1e-5)
	} else if c.rev.idle {
		c.wet = 0
	}
	if c.sendHold > 0 {
		sendT = 0
		c.send = 0 // the output is being faded and cleared anyway
	}
	glide(&c.send, sendT, fxA, 1e-5)
	glide(&c.dry, dryT, fxA, 1e-5)
	if c.send > 0 || !c.rev.idle {
		busy = true
		c.rev.configure(c.p.Reverb, c.rev.idle)
	}

	glide(&c.outDb, c.p.OutputDb*lvl, fxA, 1e-4)
	if c.outDb != 0 || c.dry != 1 {
		busy = true
	}
	return busy
}

// process runs one frame in place. Returns false (and leaves buf as the dry
// input) if processing produced a non-finite value; the caller bypasses the
// target and reports it.
func (c *fxChain) process(buf []float64) bool {
	if c.transparent && c.level() == 0 && c.rev.idle {
		if c.sendHold > 0 {
			c.sendHold-- // keeps real time while bypassed
		}
		return true
	}
	copy(c.scratch[:], buf)
	inPeak := 0.0
	revPeak := 0.0
	anyBusy := false
	for s := 0; s < FrameSamples; s += fxSub {
		busy := c.step()
		anyBusy = anyBusy || busy
		hpN := 0
		if c.hp.mix > 0 || c.hp.mixPrev > 0 {
			hpN = 1 + c.hp.slope/24
		}
		lpN := 0
		if c.lp.mix > 0 || c.lp.mixPrev > 0 {
			lpN = 1 + c.lp.slope/24
		}
		outG := math.Pow(10, c.outDb/20)
		revOn := c.send > 0 || !c.rev.idle
		for i := s; i < s+fxSub; i++ {
			var x [Channels]float64
			tt := float64(i-s+1) / fxSub
			hm := c.hp.mixPrev + (c.hp.mix-c.hp.mixPrev)*tt
			lm := c.lp.mixPrev + (c.lp.mix-c.lp.mixPrev)*tt
			for ch := 0; ch < Channels; ch++ {
				v := buf[i*Channels+ch]
				inPeak = math.Max(inPeak, math.Abs(v))
				if hpN > 0 {
					y := v
					for k := 0; k < hpN; k++ {
						y = c.hp.st[k][ch].run(&c.hp.coef[k], y)
					}
					v += (y - v) * hm
				}
				if lpN > 0 {
					y := v
					for k := 0; k < lpN; k++ {
						y = c.lp.st[k][ch].run(&c.lp.coef[k], y)
					}
					v += (y - v) * lm
				}
				for b := range c.bands {
					bs := &c.bands[b]
					if bs.gain*bs.depth*c.eqDepth != 0 {
						v = bs.st[ch].run(&bs.coef, v)
					}
				}
				x[ch] = v
			}
			for k := 0; k < hpN; k++ {
				c.hp.coef[k].advance()
			}
			for k := 0; k < lpN; k++ {
				c.lp.coef[k].advance()
			}
			for b := range c.bands {
				c.bands[b].coef.advance()
			}
			if revOn {
				fl := 1.0
				if c.flushLen > 0 && c.flushLeft > 0 {
					fl = (float64(c.flushLeft) - float64(i)/FrameSamples) / float64(c.flushLen)
				}
				rl, rr := c.rev.tick((x[0] + x[1]) / 2 * c.send)
				rl *= c.wet * fl
				rr *= c.wet * fl
				revPeak = math.Max(revPeak, math.Max(math.Abs(rl), math.Abs(rr)))
				x[0] = x[0]*c.dry + rl
				x[1] = x[1]*c.dry + rr
			}
			buf[i*Channels] = x[0] * outG
			buf[i*Channels+1] = x[1] * outG
		}
	}

	// Fault guard: one non-finite sample would poison the filter state
	// forever and blast the mix. Restore the dry frame, reset.
	sum := 0.0
	for _, v := range buf {
		sum += v
	}
	if math.IsNaN(sum) || math.IsInf(sum, 0) {
		copy(buf, c.scratch[:])
		c.reset()
		return false
	}

	if c.sendHold > 0 {
		c.sendHold--
	}
	if c.flushLeft > 0 {
		c.flushLeft--
		if c.flushLeft == 0 {
			c.flushLen = 0
			c.rev.clear()
			c.wet = 0
		}
	}
	// Reverb idle: nothing going in, nothing audible coming out.
	if !c.rev.idle {
		if c.send < 1e-4 || inPeak < fxIdleLevel {
			if revPeak < fxIdleLevel {
				c.rev.quiet++
			} else {
				c.rev.quiet = 0
			}
			if c.rev.quiet >= 3 {
				c.rev.clear()
			}
		} else {
			c.rev.quiet = 0
		}
	}
	if c.send > 0 && inPeak >= fxIdleLevel {
		c.rev.idle = false
		c.rev.quiet = 0
	}
	// Silent input and silent output: drop the filters' residue so the
	// next sound starts from rest.
	if inPeak == 0 && c.rev.idle {
		c.resetFilters()
	}
	c.transparent = !anyBusy && c.rev.idle
	return true
}
