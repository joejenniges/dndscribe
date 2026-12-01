package dj

import (
	"encoding/json"
	"math"
	"math/rand"
	"testing"
)

// ---- helpers ----

// sineFrames fills n frames of a stereo sine (amplitude a, int16 scale),
// continuing phase from *ph.
func sineFrame(buf []float64, hz, a float64, ph *float64) {
	for i := 0; i < FrameSamples; i++ {
		v := a * math.Sin(*ph)
		buf[i*Channels], buf[i*Channels+1] = v, v
		*ph += 2 * math.Pi * hz / SampleRate
	}
}

// gainAt measures a chain's steady-state gain (dB) at hz.
func gainAt(t *testing.T, c *fxChain, hz float64) float64 {
	t.Helper()
	var ph float64
	var buf [FrameLen]float64
	var in, out float64
	for f := 0; f < 60; f++ { // 1.2 s: settle 0.8 s, measure 0.4 s
		sineFrame(buf[:], hz, 8000, &ph)
		pre := buf
		if !c.process(buf[:]) {
			t.Fatal("fault")
		}
		if f >= 40 {
			for i := range buf {
				in += pre[i] * pre[i]
				out += buf[i] * buf[i]
			}
		}
	}
	return 10 * math.Log10(out/in)
}

func chainWith(p FxParams) *fxChain {
	c := newFxChain()
	c.p, c.on, c.amount = p, true, 1
	return c
}

func near(t *testing.T, what string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %.2f, want %.2f +- %.2f", what, got, want, tol)
	}
}

func noiseFrame(r *rand.Rand, buf []float64, a float64) {
	for i := range buf {
		buf[i] = (r.Float64()*2 - 1) * a
	}
}

// ---- transparency ----

func TestFxCleanIsBitExact(t *testing.T) {
	for _, on := range []bool{false, true} {
		c := newFxChain()
		c.on = on // Clean preset: every stage disabled
		r := rand.New(rand.NewSource(1))
		var buf [FrameLen]float64
		for f := 0; f < 20; f++ {
			noiseFrame(r, buf[:], 20000)
			want := buf
			c.process(buf[:])
			if buf != want {
				t.Fatalf("on=%v frame %d: clean chain changed the signal", on, f)
			}
		}
	}
}

// Wet 0 morphs every stage to transparent; once settled it's bit exact.
func TestFxWetZeroIsClean(t *testing.T) {
	for _, s := range BuiltinFxPresets() {
		c := chainWith(s.Params)
		c.amount = 0
		r := rand.New(rand.NewSource(2))
		var buf [FrameLen]float64
		for f := 0; f < 100; f++ { // 2 s: glides done, reverb never started
			noiseFrame(r, buf[:], 20000)
			want := buf
			c.process(buf[:])
			if f > 50 && buf != want {
				t.Fatalf("%s: wet 0 is not the clean signal", s.Name)
			}
		}
	}
}

// ---- frequency response ----

func TestFxFilterResponse(t *testing.T) {
	lp := func(hz float64, slope int) *fxChain {
		p := DefaultFxParams()
		p.LowPass = FxFilter{Enabled: true, Hz: hz, Slope: slope}
		return chainWith(p)
	}
	near(t, "LP12 1k @1k", gainAt(t, lp(1000, 12), 1000), -3, 0.5)
	near(t, "LP12 1k @4k", gainAt(t, lp(1000, 12), 4000), -24, 2)
	near(t, "LP24 1k @1k", gainAt(t, lp(1000, 24), 1000), -3, 0.5)
	near(t, "LP24 1k @4k", gainAt(t, lp(1000, 24), 4000), -48, 3)
	near(t, "LP24 1k @100", gainAt(t, lp(1000, 24), 100), 0, 0.2)

	p := DefaultFxParams()
	p.HighPass = FxFilter{Enabled: true, Hz: 200, Slope: 12}
	near(t, "HP12 200 @200", gainAt(t, chainWith(p), 200), -3, 0.5)
	near(t, "HP12 200 @2k", gainAt(t, chainWith(p), 2000), 0, 0.2)
	near(t, "HP12 200 @50", gainAt(t, chainWith(p), 50), -24, 2)
}

func TestFxEQResponse(t *testing.T) {
	p := DefaultFxParams()
	p.EQ.Enabled = true
	p.EQ.Bands[2].GainDb = 6 // peaking 1 kHz, Q 1
	near(t, "bell +6 @1k", gainAt(t, chainWith(p), 1000), 6, 0.3)
	near(t, "bell +6 @60", gainAt(t, chainWith(p), 60), 0, 0.5)

	p = DefaultFxParams()
	p.EQ.Enabled = true
	p.EQ.Bands[0].GainDb = 6 // low shelf 90 Hz
	near(t, "lowshelf +6 @25", gainAt(t, chainWith(p), 25), 6, 1)
	near(t, "lowshelf +6 @3k", gainAt(t, chainWith(p), 3000), 0, 0.3)

	p = DefaultFxParams()
	p.EQ.Enabled = true
	p.EQ.Bands[4] = FxBand{Type: "highshelf", Hz: 6000, GainDb: -9, Q: 0.7}
	near(t, "highshelf -9 @18k", gainAt(t, chainWith(p), 18000), -9, 1.5)
	near(t, "highshelf -9 @300", gainAt(t, chainWith(p), 300), 0, 0.3)

	// Extremes stay finite and stable: max Q, max gain, band at 20 kHz.
	p = DefaultFxParams()
	p.EQ.Enabled = true
	p.EQ.Bands[3] = FxBand{Type: "peaking", Hz: 20000, GainDb: 18, Q: 10}
	p.EQ.Bands[1] = FxBand{Type: "peaking", Hz: 20, GainDb: -18, Q: 10}
	g := gainAt(t, chainWith(p), 20000)
	near(t, "bell +18 Q10 @20k", g, 18, 1)
}

// Wet 50% on a low-pass puts the cutoff halfway (in octaves) between the top
// of the band and the preset's cutoff, so 50% sounds half as muffled.
func TestFxWetMorphsCutoff(t *testing.T) {
	p := DefaultFxParams()
	p.LowPass = FxFilter{Enabled: true, Hz: 900, Slope: 24}
	c := chainWith(p)
	c.amount = 0.5
	mid := math.Sqrt(900 * 22000)
	near(t, "LP 50% @geo-mid", gainAt(t, c, mid), -3, 0.7)
}

// ---- clicks ----

// maxStep is the largest sample-to-sample change in the left channel.
func maxStep(prev *float64, buf []float64) float64 {
	m := 0.0
	for i := 0; i < FrameSamples; i++ {
		v := buf[i*Channels]
		m = math.Max(m, math.Abs(v-*prev))
		*prev = v
	}
	return m
}

// Toggle bypass 20 times and hop presets every 100 ms while a 220 Hz tone
// plays. A click is a step far bigger than the tone's own slope.
func TestFxNoClicksOnBypassAndPresetChanges(t *testing.T) {
	const a = 16000.0
	toneStep := a * 2 * math.Pi * 220 / SampleRate
	seeds := BuiltinFxPresets()
	c := chainWith(seeds[1].Params) // Through Wall
	var buf [FrameLen]float64
	var ph, prev float64
	worst := 0.0
	for f := 0; f < 400; f++ {
		if f < 250 && f%12 == 0 {
			c.on = !c.on // 20 toggles
		}
		if f >= 250 && f%5 == 0 {
			c.on = true
			c.p = seeds[(f/5)%len(seeds)].Params
		}
		sineFrame(buf[:], 220, a, &ph)
		if !c.process(buf[:]) {
			t.Fatal("fault")
		}
		worst = math.Max(worst, maxStep(&prev, buf[:]))
		for _, v := range buf {
			if math.Abs(v) > a*2.5 {
				t.Fatalf("frame %d: output %.0f spikes past 2.5x the input", f, v)
			}
		}
	}
	if worst > toneStep*3 {
		t.Fatalf("largest sample step %.0f; the tone's own is %.0f: a click", worst, toneStep)
	}
	t.Logf("largest step %.0f vs tone slope %.0f", worst, toneStep)
}

// Changing an EQ band's type swaps filter shape; it dips the band out and
// back instead of switching mid-signal.
func TestFxBandTypeChangeNoClick(t *testing.T) {
	p := DefaultFxParams()
	p.EQ.Enabled = true
	p.EQ.Bands[0].GainDb = 12
	c := chainWith(p)
	var buf [FrameLen]float64
	var ph, prev float64
	worst := 0.0
	for f := 0; f < 100; f++ {
		if f == 40 {
			c.p.EQ.Bands[0].Type = "peaking"
		}
		sineFrame(buf[:], 80, 8000, &ph)
		c.process(buf[:])
		if f > 5 {
			worst = math.Max(worst, maxStep(&prev, buf[:]))
		} else {
			maxStep(&prev, buf[:])
		}
	}
	if worst > 8000*4*2*math.Pi*80/SampleRate*1.5 {
		t.Fatalf("type change stepped %.0f", worst)
	}
}

// ---- reverb ----

func caveChain() *fxChain {
	p := DefaultFxParams()
	p.Reverb = FxReverb{Enabled: true, RoomSize: 0.6, DecayMs: 1000, PreDelayMs: 20, Damping: 0.3, Wet: 0.4}
	return chainWith(p)
}

// Equal-energy normalisation: steady noise through 100% reverb comes out
// near the input's level whatever the decay time.
func TestFxReverbLevelAcrossDecays(t *testing.T) {
	for _, decay := range []float64{300, 1000, 3000, 9000} {
		p := DefaultFxParams()
		p.Reverb = FxReverb{Enabled: true, RoomSize: 0.5, DecayMs: decay, PreDelayMs: 0, Damping: 0.3, Wet: 1}
		c := chainWith(p)
		r := rand.New(rand.NewSource(3))
		var buf [FrameLen]float64
		var in, out float64
		for f := 0; f < 600; f++ {
			noiseFrame(r, buf[:], 6000)
			pre := buf
			c.process(buf[:])
			if f >= 450 {
				for i := range buf {
					in += pre[i] * pre[i]
					out += buf[i] * buf[i]
				}
			}
		}
		db := 10 * math.Log10(out/in)
		t.Logf("decay %5.0f ms: reverb level %+.1f dB", decay, db)
		if db < -6 || db > 3 {
			t.Errorf("decay %.0f: reverb level %+.1f dB, want within -6..+3", decay, db)
		}
	}
}

// After the input stops the tail rings, keeps the mixer running, then ends
// in true silence and the chain goes idle.
func TestFxReverbTailEnds(t *testing.T) {
	c := caveChain()
	r := rand.New(rand.NewSource(4))
	var buf [FrameLen]float64
	for f := 0; f < 25; f++ {
		noiseFrame(r, buf[:], 10000)
		c.process(buf[:])
	}
	if !c.tailing() {
		t.Fatal("reverb should be ringing")
	}
	buf = [FrameLen]float64{}
	c.process(buf[:])
	if buf == [FrameLen]float64{} {
		t.Fatal("no tail after the input stopped")
	}
	f := 0
	for ; f < 250 && c.tailing(); f++ { // 5 s max for a 1 s decay
		buf = [FrameLen]float64{}
		c.process(buf[:])
	}
	if c.tailing() {
		t.Fatal("tail never ended")
	}
	t.Logf("1 s decay: tail ended %d ms after the input", (f+1)*FrameMs)
	for i := 0; i < 5; i++ {
		buf = [FrameLen]float64{}
		c.process(buf[:])
		if buf != [FrameLen]float64{} {
			t.Fatal("sound after the tail ended")
		}
	}
}

// Bypass closes the send: the tail decays naturally rather than cutting.
func TestFxBypassLetsTailRing(t *testing.T) {
	c := caveChain()
	r := rand.New(rand.NewSource(5))
	var buf [FrameLen]float64
	for f := 0; f < 25; f++ {
		noiseFrame(r, buf[:], 10000)
		c.process(buf[:])
	}
	c.on = false
	energy := func() float64 {
		buf = [FrameLen]float64{}
		c.process(buf[:])
		s := 0.0
		for _, v := range buf {
			s += v * v
		}
		return s
	}
	e1 := energy()
	for i := 0; i < 10; i++ {
		energy()
	}
	e2 := energy()
	if e1 == 0 || e2 == 0 || e2 >= e1 {
		t.Fatalf("tail after bypass: %.0f then %.0f; want ringing and decaying", e1, e2)
	}
}

// Stop all: flush fades the tail out over the given frames and clears it.
func TestFxFlushSilencesTail(t *testing.T) {
	c := caveChain()
	c.p.Reverb.DecayMs = 8000
	r := rand.New(rand.NewSource(6))
	var buf [FrameLen]float64
	for f := 0; f < 25; f++ {
		noiseFrame(r, buf[:], 10000)
		c.process(buf[:])
	}
	c.flush(12)
	for f := 0; f < 12; f++ {
		buf = [FrameLen]float64{}
		c.process(buf[:])
	}
	if c.tailing() {
		t.Fatal("still tailing after the flush")
	}
	buf = [FrameLen]float64{}
	c.process(buf[:])
	if buf != [FrameLen]float64{} {
		t.Fatal("sound after the flush")
	}
}

// ---- safety ----

func TestFxFaultRestoresDry(t *testing.T) {
	c := chainWith(DefaultFxParams())
	c.p.EQ.Enabled = true
	c.p.EQ.Bands[2].GainDb = 6
	c.p.EQ.Bands[2].Q = 0 // bypasses validation: 1/q = Inf
	var buf [FrameLen]float64
	var ph float64
	ok := true
	for f := 0; f < 10 && ok; f++ {
		sineFrame(buf[:], 440, 8000, &ph)
		want := buf
		ok = c.process(buf[:])
		if !ok && buf != want {
			t.Fatal("fault did not restore the dry frame")
		}
	}
	if ok {
		t.Fatal("non-finite processing was not detected")
	}
}

func TestFxValidation(t *testing.T) {
	for _, s := range BuiltinFxPresets() {
		p := s.Params
		if err := p.Normalize(); err != nil || p != s.Params {
			t.Errorf("%s: builtin not already valid (%v)", s.Name, err)
		}
	}
	p := DefaultFxParams()
	set := func(k, v string) error {
		_, err := applyFxSet(p, map[string]json.RawMessage{k: json.RawMessage(v)})
		return err
	}
	for _, bad := range [][2]string{
		{"lowPass.hz", `"x"`}, {"lowPass.hz", `1e999`}, {"eq.bands.5.hz", `100`},
		{"eq.bands.0.type", `"notch"`}, {"reverb.size", `1`}, {"highPass.slope", `18`},
		{"eq.enabled", `1`}, {"../etc", `1`},
	} {
		if set(bad[0], bad[1]) == nil {
			t.Errorf("%s=%s accepted", bad[0], bad[1])
		}
	}
	q, err := applyFxSet(p, map[string]json.RawMessage{
		"lowPass.hz": json.RawMessage(`99999`), "eq.bands.1.q": json.RawMessage(`0`),
		"reverb.wet": json.RawMessage(`-3`), "eq.bands.1.gainDb": json.RawMessage(`40`),
	})
	if err != nil {
		t.Fatal(err)
	}
	if q.LowPass.Hz != fxLPMax || q.EQ.Bands[1].Q != fxMinQ || q.Reverb.Wet != 0 || q.EQ.Bands[1].GainDb != fxMaxGainDb {
		t.Fatalf("out-of-range values not clamped: %+v", q)
	}
	if _, err := ParseFxParams([]byte(`{"eq":{"bands":[{"type":"bogus"}]}}`)); err == nil {
		t.Fatal("bad stored params accepted")
	}
	got, err := ParseFxParams([]byte(`{"lowPass":{"enabled":true,"hz":500}}`))
	if err != nil || got.LowPass.Hz != 500 || got.EQ.Bands[2].Hz != 1000 {
		t.Fatalf("partial params didn't fill defaults: %+v %v", got, err)
	}
}

// ---- engine integration ----

// A deck's reverb tail keeps sounding after the deck stops, and Stop all
// silences it within the stop fade.
func TestEngineFxTailAndStopAll(t *testing.T) {
	e, out, enc := newTestEngine()
	a, _ := constItem("a", 0, 30, 0)
	// constItem plays DC; feed a tone instead so the reverb has energy.
	a.open = func() (Source, error) { return newTone(330, 0.6), nil }
	if err := e.openOnDeck(0, &a); err != nil {
		t.Fatal(err)
	}
	cave := BuiltinFxPresets()[3].Params
	if err := e.SetFxPreset("deckA", 1, "Large Cave", cave); err != nil {
		t.Fatal(err)
	}
	_ = e.PlayDeck(0)
	frames(e, out, 40) // the tone lasts 0.6 s = 30 frames
	n := len(enc.frames)
	frames(e, out, 10)
	if len(enc.frames) != n+10 {
		t.Fatal("mixer stopped while the reverb tail was ringing")
	}
	last := enc.frames[len(enc.frames)-1]
	loud := 0
	for _, s := range last {
		loud = max(loud, int(math.Abs(float64(s))))
	}
	if loud < 20 {
		t.Fatalf("tail too quiet to be a tail: %d", loud)
	}
	e.Stop(nil) // 0.25 s
	frames(e, out, 13)
	n = len(enc.frames)
	frames(e, out, 5)
	if len(enc.frames) != n {
		t.Fatalf("still sending %d frames after Stop all finished", len(enc.frames)-n)
	}
}

// Stop all while a deck is still playing into a long reverb: the deck's
// own fade-out must not re-arm the reverb after the flush, so the mixer
// goes quiet when the stop fade ends.
func TestEngineStopAllWhilePlayingLeavesNoTail(t *testing.T) {
	e, out, enc := newTestEngine()
	a, _ := constItem("a", 0, 0, 0)
	// Low tones near the high-pass corner: the deck chains' filters ring
	// on for a few frames after the input stops.
	a.open = func() (Source, error) { return newTone(55, 30), nil }
	b, _ := constItem("b", 0, 0, 0)
	b.open = func() (Source, error) { return newTone(62, 30), nil }
	if err := e.openOnDeck(0, &a); err != nil {
		t.Fatal(err)
	}
	if err := e.openOnDeck(1, &b); err != nil {
		t.Fatal(err)
	}
	cave := BuiltinFxPresets()[3].Params
	cave.Reverb.DecayMs = 8000
	cave.LowPass = FxFilter{Enabled: true, Hz: 5000, Slope: 24}
	cave.HighPass = FxFilter{Enabled: true, Hz: 50, Slope: 24}
	for i, tg := range fxTargetNames {
		_ = e.SetFxPreset(tg, int64(i+1), "Cave", cave)
	}
	e.SetCrossfader(0.5)
	_ = e.PlayDeck(0)
	_ = e.PlayDeck(1)
	tone := newTone(500, 2)
	var pcm []int16
	for {
		f, _, done := tone.Next()
		if done {
			break
		}
		pcm = append(pcm, f...)
	}
	for k := 0; k < 100; k++ {
		if k%7 == 0 {
			_ = e.TriggerPad(int64(10+k%3), "p", pcm, 1, "")
		}
		frames(e, out, 1)
	}
	e.Stop(nil)
	frames(e, out, 16) // 0.25 s fade + margin
	n := len(enc.frames)
	frames(e, out, 10)
	if extra := len(enc.frames) - n; extra != 0 {
		last := enc.frames[len(enc.frames)-1]
		peak := 0
		for _, s := range last {
			peak = max(peak, int(math.Abs(float64(s))))
		}
		t.Fatalf("still sending %d frames after Stop all (peak %d): a re-armed tail", extra, peak)
	}
}

// Switching a target off fades its strength to 0 over the crossfade time
// (and the target stops processing at the end); on fades back up to its
// Wet. The state shows the move so clients can animate the slider.
func TestEngineFxToggleFadesOverCrossfadeTime(t *testing.T) {
	e, out, enc := newTestEngine() // fadeSeconds 1 = 50 frames
	b, _ := constItem("b", 0, 0, 0)
	b.open = func() (Source, error) { return newTone(2000, 60), nil }
	if err := e.openOnDeck(1, &b); err != nil {
		t.Fatal(err)
	}
	e.SetCrossfader(1)
	_ = e.PlayDeck(1)
	rms := func() float64 {
		f := enc.frames[len(enc.frames)-1]
		s := 0.0
		for _, v := range f {
			s += float64(v) * float64(v)
		}
		return math.Sqrt(s / float64(len(f)))
	}
	frames(e, out, 30)
	dry := rms()
	muffled := DefaultFxParams()
	muffled.LowPass = FxFilter{Enabled: true, Hz: 400, Slope: 24}
	_ = e.SetFxPreset("deckB", 1, "Muffled", muffled) // off -> on: fades in
	if st := e.State().Fx[fxDeckB]; st.Fade == nil || st.Fade.To != 1 || st.Fade.DurationMs != 1000 {
		t.Fatalf("choosing a preset on an off target should fade it in: %+v", st.Fade)
	}
	frames(e, out, 70)
	wet := rms()
	if wet > dry/20 {
		t.Fatalf("low-pass 400 on a 2 kHz tone: %.0f vs dry %.0f", wet, dry)
	}
	sweep := func(name string) {
		t.Helper()
		prev := rms()
		between, maxJump := 0, 0.0
		for k := 0; k < 70; k++ {
			frames(e, out, 1)
			v := rms()
			maxJump = math.Max(maxJump, math.Abs(v-prev))
			if v > wet*3 && v < dry*0.97 {
				between++
			}
			prev = v
		}
		t.Logf("%s: %d frames between wet and dry, largest per-frame change %.0f of %.0f", name, between, maxJump, dry)
		if between < 8 || maxJump > dry*0.3 {
			t.Fatalf("%s is not gradual", name)
		}
	}
	_ = e.SetFxEnabled("deckB", false)
	st := e.State().Fx[fxDeckB]
	if st.Enabled || st.Fade == nil || st.Fade.From != 1 || st.Fade.To != 0 {
		t.Fatalf("switching off should report the switch off and a fade 1 -> 0: %+v", st)
	}
	sweep("switch off")
	st = e.State().Fx[fxDeckB]
	if st.Fade != nil || st.Mix != 0 || st.Wet != 1 || e.fx[fxDeckB].on {
		t.Fatalf("after the fade: off, mix 0, wet kept: %+v", st)
	}
	if v := rms(); math.Abs(v-dry) > dry*0.01 {
		t.Fatalf("off: want the dry level %.0f, got %.0f", dry, v)
	}
	_ = e.SetFxWet("deckB", 0.8) // on at 0.8 straight away (a fader move)
	_ = e.SetFxEnabled("deckB", false)
	frames(e, out, 60)
	_ = e.SetFxEnabled("deckB", true)
	if st := e.State().Fx[fxDeckB]; st.Fade == nil || st.Fade.From != 0 || math.Abs(st.Fade.To-0.8) > 1e-9 {
		t.Fatalf("switching on should fade 0 -> the saved wet 0.8: %+v", st.Fade)
	}
	sweep("switch on")
	if st := e.State().Fx[fxDeckB]; st.Mix != 0.8 || st.Fade != nil {
		t.Fatalf("after fading on: mix %.2f, fade %+v", st.Mix, st.Fade)
	}

	// All off / All on: both decks and the soundboard, not the music bus.
	_ = e.SetFxPreset("music", 2, "Muffled", muffled)
	_ = e.SetFxPreset("sfx", 2, "Muffled", muffled)
	frames(e, out, 60)
	e.SetFxAll(false)
	st2 := e.State()
	if st2.Fx[fxDeckA].Enabled || st2.Fx[fxDeckB].Enabled || st2.Fx[fxSfx].Enabled || !st2.Fx[fxMusic].Enabled {
		t.Fatalf("All off: decks and soundboard off, music bus untouched: %+v", st2.Fx)
	}
	if st2.Fx[fxDeckB].Fade == nil || st2.Fx[fxSfx].Fade == nil {
		t.Fatal("All off should fade each target")
	}
	frames(e, out, 10) // part way down
	e.SetFxAll(true)
	st2 = e.State()
	if !st2.Fx[fxDeckA].Enabled || !st2.Fx[fxDeckB].Enabled || !st2.Fx[fxSfx].Enabled {
		t.Fatalf("All on: %+v", st2.Fx)
	}
	// Reversing mid-fade continues from where it was, not from 0 or 1.
	if f := st2.Fx[fxDeckB].Fade; f == nil || f.From <= 0 || f.From >= 0.8 {
		t.Fatalf("reversal should start mid-way: %+v", f)
	}
}

// Deck sync: linking makes Deck B take Deck A's setup (fading, not
// jumping); after that a change on either deck applies to both.
func TestEngineFxLink(t *testing.T) {
	e, out, _ := newTestEngine() // fadeSeconds 1 = 50 frames
	muffled := DefaultFxParams()
	muffled.LowPass = FxFilter{Enabled: true, Hz: 400, Slope: 24}
	bright := DefaultFxParams()
	bright.HighPass = FxFilter{Enabled: true, Hz: 300, Slope: 12}
	_ = e.SetFxPreset("deckA", 1, "Muffled", muffled)
	_ = e.SetFxWet("deckA", 0.6)
	_ = e.SetFxPreset("deckB", 2, "Bright", bright)
	_ = e.SetFxWet("deckB", 0.9)
	_ = e.SetFxPreset("sfx", 2, "Bright", bright)
	frames(e, out, 5)

	e.SetFxLink(true)
	st := e.State()
	a, b := st.Fx[fxDeckA], st.Fx[fxDeckB]
	if !st.FxLink || b.PresetID == nil || *b.PresetID != 1 || b.Params != a.Params || b.Wet != 0.6 || !b.Enabled {
		t.Fatalf("link: B should take A's setup: A %+v B %+v", a, b)
	}
	if b.Fade == nil || b.Fade.From != 0.9 || b.Fade.To != 0.6 {
		t.Fatalf("link: B's strength should fade 0.9 -> 0.6: %+v", b.Fade)
	}
	frames(e, out, 60)

	// Changes on either deck now apply to both.
	_ = e.SetFxWet("deckB", 0.3)
	_ = e.SetFxParams("deckA", map[string]json.RawMessage{"lowPass.hz": json.RawMessage("800")})
	_ = e.SetFxEnabled("deckB", false)
	st = e.State()
	a, b = st.Fx[fxDeckA], st.Fx[fxDeckB]
	if a.Wet != 0.3 || b.Wet != 0.3 || a.Params != b.Params || a.Params.LowPass.Hz != 800 || a.Enabled || b.Enabled {
		t.Fatalf("linked changes should mirror: A %+v B %+v", a, b)
	}
	if a.Fade == nil || b.Fade == nil {
		t.Fatal("linked off should fade both")
	}
	if st.Fx[fxSfx].PresetID == nil || *st.Fx[fxSfx].PresetID != 2 {
		t.Fatal("sync must not touch the soundboard")
	}

	// Unlinked: independent again.
	e.SetFxLink(false)
	_ = e.SetFxWet("deckA", 0.5)
	if st := e.State(); st.FxLink || st.Fx[fxDeckB].Wet != 0.3 {
		t.Fatalf("unlinked: B should keep 0.3, got %v", st.Fx[fxDeckB].Wet)
	}
}

// Deck A's effect doesn't touch Deck B or the soundboard.
func TestEngineFxTargetsAreIndependent(t *testing.T) {
	e, out, enc := newTestEngine()
	b, _ := constItem("b", 6000, 1000, 0)
	if err := e.openOnDeck(1, &b); err != nil {
		t.Fatal(err)
	}
	e.SetCrossfader(1)
	_ = e.PlayDeck(1)
	radio := BuiltinFxPresets()[5].Params // high-pass 320: kills DC entirely
	_ = e.SetFxPreset("deckA", 1, "Radio", radio)
	frames(e, out, 20)
	if got := mid(enc.frames[len(enc.frames)-1]); got != 6000 {
		t.Fatalf("deck B sample %d with FX on deck A, want 6000", got)
	}
	_ = e.SetFxPreset("music", 1, "Radio", radio)
	frames(e, out, 40)
	if got := mid(enc.frames[len(enc.frames)-1]); math.Abs(float64(got)) > 50 {
		t.Fatalf("music bus high-pass left DC at %d", got)
	}
	// The soundboard isn't on the music bus.
	if err := e.TriggerPad(7, "p", constPCM(3000, 50), 1, ""); err != nil {
		t.Fatal(err)
	}
	frames(e, out, 5)
	if got := mid(enc.frames[len(enc.frames)-1]); math.Abs(float64(got)-3000) > 60 {
		t.Fatalf("pad through music-bus FX: %d, want ~3000", got)
	}
}

// ---- CPU ----

// Worst case per chain: every stage on, 24 dB filters, long reverb.
func BenchmarkFxChainAllStages(b *testing.B) {
	p := BuiltinFxPresets()[3].Params
	p.LowPass = FxFilter{Enabled: true, Hz: 5000, Slope: 24}
	p.HighPass = FxFilter{Enabled: true, Hz: 80, Slope: 24}
	for i := range p.EQ.Bands {
		p.EQ.Bands[i].GainDb = 3
	}
	c := chainWith(p)
	r := rand.New(rand.NewSource(7))
	var src [FrameLen]float64
	noiseFrame(r, src[:], 8000)
	var buf [FrameLen]float64
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		buf = src
		c.process(buf[:])
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(FrameMs*1e6)*100, "%frame")
}
