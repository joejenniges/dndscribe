<script lang="ts">
  // The FX rack: full editor for one effects target (Deck A, Deck B, the
  // music bus after the crossfader, or the soundboard bus). Opens in the
  // centre pane between the FX strip and the queue (Studio), or in a dialog
  // (Performance). Which target is shown and whether the rack is open are
  // this device's choice; every value shown is the server's.
  //
  // Live edits are fx.* WebSocket commands. Preset definitions (Save,
  // Save As, Delete) are HTTP; other devices refetch on the library notice.
  // Built-in presets are read-only: changes to one are saved with Save As.
  import type { DjState, FxPreset, FxTarget } from '$lib/types';
  import { dj } from '$lib/api';
  import { djCmd } from '$lib/dj/control';
  import { FX_TARGETS, FX_TIPS, LIM, fmtDb, fmtHz, fmtMs, fromLog, pct, toLog } from '$lib/dj/fx';
  import { addToast } from '$lib/stores/toast';
  import Fader from './Fader.svelte';
  import EqGraph from './EqGraph.svelte';
  import NumField from './NumField.svelte';
  import Modal from '$lib/components/ui/Modal.svelte';

  let {
    st,
    live,
    presets,
    target = $bindable<FxTarget>('deckA'),
    onclose,
    onchanged,
  }: {
    st: DjState | null;
    live: boolean;
    presets: FxPreset[];
    target?: FxTarget;
    onclose?: () => void;
    /** Preset list changed (refetch). */
    onchanged?: () => void;
  } = $props();

  const f = $derived(st?.fx?.find((x) => x.target === target));
  const p = $derived(f?.params);
  const meta = $derived(FX_TARGETS.find((t) => t.id === target)!);
  const preset = $derived(presets.find((x) => x.id === f?.presetId));
  const off = $derived(!live || !f);

  async function run(cmd: string, args: Record<string, unknown>) {
    try {
      await djCmd(cmd, { target, ...args });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
  const set = (path: string, value: unknown) => run('fx.param', { set: { [path]: value } });

  // ---- Presets ----
  let saveAsOpen = $state(false);
  let saveName = $state('');
  let saving = $state(false);
  let confirmDelete = $state<number | null>(null);

  function openSaveAs() {
    saveName = preset ? `${preset.name} copy` : 'My preset';
    saveAsOpen = true;
  }
  async function saveAs() {
    const name = saveName.trim();
    if (!name) return;
    saving = true;
    try {
      const made = await dj.fx.create(name, { target });
      addToast(`Saved preset "${made.name}"`, 'success');
      saveAsOpen = false;
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't save: ${(e as Error).message}`, 'error');
    } finally {
      saving = false;
    }
  }
  async function saveChanges() {
    if (!preset || preset.builtin) return;
    saving = true;
    try {
      await dj.fx.update(preset.id, { target });
      addToast(`Saved "${preset.name}"`, 'success');
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't save: ${(e as Error).message}`, 'error');
    } finally {
      saving = false;
    }
  }
  async function remove(id: number) {
    if (confirmDelete !== id) {
      confirmDelete = id;
      return;
    }
    confirmDelete = null;
    try {
      await dj.fx.delete(id);
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't delete: ${(e as Error).message}`, 'error');
    }
  }

  let band = $state(0);
  const BAND_TYPES = [
    { v: 'lowshelf', l: 'Low shelf' },
    { v: 'peaking', l: 'Bell' },
    { v: 'highshelf', l: 'High shelf' },
  ];
</script>

<section class="rack" aria-label="FX rack" style:--c={meta.color}>
  <header class="rh">
    <h2>FX Rack</h2>
    <div class="targets" role="tablist" aria-label="Effects target">
      {#each FX_TARGETS as t (t.id)}
        {@const tf = st?.fx?.find((x) => x.target === t.id)}
        <button role="tab" aria-selected={target === t.id} class:sel={target === t.id} style:--tc={t.color}
          onclick={() => (target = t.id)}
          title={t.id === 'music' ? 'After the crossfader: both decks, not the soundboard' : t.id === 'sfx' ? 'Soundboard only' : `${t.label}, before the crossfader`}>
          {t.label}{#if tf?.enabled}<span class="on-dot" aria-label="on"></span>{/if}
        </button>
      {/each}
    </div>
    <span class="grow"></span>
    {#if f}
      <select class="select psel" disabled={off} aria-label="{meta.label} preset" value={f.presetId ?? ''}
        onchange={(e) => {
          const v = (e.currentTarget as HTMLSelectElement).value;
          if (v) run('fx.preset', { presetId: Number(v) });
        }}>
        {#if f.presetId === null}<option value="">Custom</option>{/if}
        {#each presets as x (x.id)}<option value={x.id}>{x.name}</option>{/each}
      </select>
      {#if f.modified}
        <span class="mod" title="Changed from the saved preset"><span class="dot"></span>Edited</span>
        {#if preset && !preset.builtin}
          <button class="btn btn-sm" onclick={saveChanges} disabled={off || saving}>Save</button>
        {/if}
        <button class="btn btn-sm" onclick={() => run('fx.reset', {})} disabled={off}
          title="Back to the preset's saved values">Revert</button>
      {/if}
      <button class="btn btn-sm" onclick={openSaveAs} disabled={off}>Save as…</button>
      <button class="sw" role="switch" aria-checked={f.enabled} disabled={off} onclick={() => run('fx.enable', { on: !f.enabled })}
        title={FX_TIPS.bypass}><span class="track"><span></span></span>{f.enabled ? 'On' : 'Bypassed'}</button>
    {/if}
    {#if onclose}
      <button class="icon-btn" onclick={onclose} aria-label="Close the FX rack" title="Close">&#x2715;</button>
    {/if}
  </header>

  {#if st && !st.connected}
    <p class="note tiny">The bot isn't in a voice channel: changes are kept and apply when music plays.</p>
  {/if}
  {#if f?.error}<p class="note warn tiny" role="alert">{f.error}</p>{/if}

  {#if f && p}
    <div class="body">
      <div class="col presets">
        <h3>Presets</h3>
        <ul>
          {#each presets as x (x.id)}
            <li class:sel={f.presetId === x.id}>
              <button class="pbtn" disabled={off} onclick={() => run('fx.preset', { presetId: x.id })} aria-current={f.presetId === x.id}>
                {x.name}{#if f.presetId === x.id && f.modified}<span class="dot"></span>{/if}
              </button>
              {#if !x.builtin}
                <button class="icon-btn del" class:confirm={confirmDelete === x.id} disabled={!live}
                  onclick={() => remove(x.id)} onblur={() => confirmDelete === x.id && (confirmDelete = null)}
                  aria-label={confirmDelete === x.id ? `Really delete ${x.name}` : `Delete ${x.name}`}
                  title={confirmDelete === x.id ? 'Click again to delete' : 'Delete preset'}>{confirmDelete === x.id ? 'Delete?' : '✕'}</button>
              {/if}
            </li>
          {/each}
        </ul>
      </div>

      <div class="col eq">
        <div class="ch">
          <h3>Parametric EQ</h3>
          <button class="sw small" role="switch" aria-checked={p.eq.enabled} disabled={off}
            onclick={() => set('eq.enabled', !p.eq.enabled)} aria-label="EQ"><span class="track"><span></span></span></button>
        </div>
        <div class="graph">
          <EqGraph params={p} {target} strength={f.enabled ? f.wet : 0} color={meta.color} disabled={off} bind:selected={band} />
        </div>
        <!-- The band picked on the graph, as numbers (type, frequency, gain, Q). -->
        {#if p.eq.bands[band]}
          {@const b = p.eq.bands[band]}
          <div class="band" role="group" aria-label="Band {band + 1}">
            <div class="bnums" role="radiogroup" aria-label="Band">
              {#each p.eq.bands as _, i (i)}
                <button role="radio" aria-checked={band === i} class:on={band === i} onclick={() => (band = i)}>{i + 1}</button>
              {/each}
            </div>
            <select class="select bt" disabled={off} value={b.type} aria-label="Band {band + 1} type"
              onchange={(e) => set(`eq.bands.${band}.type`, (e.currentTarget as HTMLSelectElement).value)}>
              {#each BAND_TYPES as t (t.v)}<option value={t.v}>{t.l}</option>{/each}
            </select>
            <NumField value={b.hz} label="Band {band + 1} frequency" min={LIM.hz[0]} max={LIM.hz[1]} unit="Hz" disabled={off}
              onset={(v) => set(`eq.bands.${band}.hz`, v)} />
            <NumField value={b.gainDb} label="Band {band + 1} gain" min={-LIM.gain} max={LIM.gain} step={0.5} digits={1} unit="dB" disabled={off}
              onset={(v) => set(`eq.bands.${band}.gainDb`, v)} />
            <NumField value={b.q} label="Band {band + 1} Q" min={LIM.q[0]} max={LIM.q[1]} step={0.1} digits={2} unit="Q" disabled={off}
              onset={(v) => set(`eq.bands.${band}.q`, v)} />
          </div>
        {/if}
      </div>

      <div class="col filters">
        <h3>Filters</h3>
        {#each [{ key: 'highPass', name: 'High-pass', lo: LIM.hp[0], hi: LIM.hp[1], tip: 'Removes lows below the cutoff (thin, distant, radio)' }, { key: 'lowPass', name: 'Low-pass', lo: LIM.lp[0], hi: LIM.lp[1], tip: 'Removes highs above the cutoff (muffled, through a wall, underwater)' }] as fl (fl.key)}
          {@const cfg = fl.key === 'highPass' ? p.highPass : p.lowPass}
          <div class="filt" class:dim={!cfg.enabled}>
            <div class="ch">
              <span class="fname" title={fl.tip}>{fl.name}</span>
              <div class="seg" role="radiogroup" aria-label="{fl.name} slope">
                {#each [12, 24] as s (s)}
                  <button role="radio" aria-checked={cfg.slope === s} class:on={cfg.slope === s} disabled={off}
                    onclick={() => set(`${fl.key}.slope`, s)} title="{s} dB per octave">{s}</button>
                {/each}
              </div>
              <button class="sw small" role="switch" aria-checked={cfg.enabled} disabled={off}
                onclick={() => set(`${fl.key}.enabled`, !cfg.enabled)} aria-label={fl.name}><span class="track"><span></span></span></button>
            </div>
            <Fader value={toLog(cfg.hz, fl.lo, fl.hi)} cmd="fx.param" label="{fl.name} cutoff"
              args={(v) => ({ target, set: { [`${fl.key}.hz`]: Math.round(fromLog(v, fl.lo, fl.hi)) } })}
              format={(v) => fmtHz(fromLog(v, fl.lo, fl.hi))} disabled={off} color={meta.color} ticks={5} />
          </div>
        {/each}
        <div class="filt">
          <div class="ch"><span class="fname" title="Make-up gain for presets that take a lot away">Output</span></div>
          <Fader value={(p.outputDb + 24) / 36} cmd="fx.param" label="Output gain"
            args={(v) => ({ target, set: { outputDb: Math.round((v * 36 - 24) * 2) / 2 } })}
            format={(v) => fmtDb(Math.round((v * 36 - 24) * 2) / 2)} disabled={off} color={meta.color} ticks={4} />
        </div>
      </div>

      <div class="col reverb" class:dim={!p.reverb.enabled}>
        <div class="ch">
          <h3>Reverb</h3>
          <button class="sw small" role="switch" aria-checked={p.reverb.enabled} disabled={off}
            onclick={() => set('reverb.enabled', !p.reverb.enabled)} aria-label="Reverb"><span class="track"><span></span></span></button>
        </div>
        <div class="knobs">
          <span class="k" title="How much reverb at full strength (the strip's Wet scales it)">Mix</span>
          <Fader value={p.reverb.wet} cmd="fx.param" label="Reverb mix" args={(v) => ({ target, set: { 'reverb.wet': v } })}
            format={pct} disabled={off} color={meta.color} ticks={5} />
          <span class="k" title="Time for the tail to fade away (60 dB)">Decay</span>
          <Fader value={toLog(p.reverb.decayMs, LIM.decay[0], LIM.decay[1])} cmd="fx.param" label="Reverb decay"
            args={(v) => ({ target, set: { 'reverb.decayMs': Math.round(fromLog(v, LIM.decay[0], LIM.decay[1]) / 10) * 10 } })}
            format={(v) => fmtMs(fromLog(v, LIM.decay[0], LIM.decay[1]))} disabled={off} color={meta.color} ticks={5} />
          <span class="k" title="Spacing of the reflections: small room to cavern">Room</span>
          <Fader value={p.reverb.roomSize} cmd="fx.param" label="Room size" args={(v) => ({ target, set: { 'reverb.roomSize': v } })}
            format={pct} disabled={off} color={meta.color} ticks={5} />
          <span class="k" title="Gap before the reverb starts: bigger spaces have more">Pre-delay</span>
          <Fader value={p.reverb.preDelayMs / LIM.preDelay} cmd="fx.param" label="Pre-delay"
            args={(v) => ({ target, set: { 'reverb.preDelayMs': Math.round(v * LIM.preDelay) } })}
            format={(v) => `${Math.round(v * LIM.preDelay)} ms`} disabled={off} color={meta.color} ticks={5} />
          <span class="k" title="How fast the highs die away in the tail: stone is bright, wood and cloth are dark">Damping</span>
          <Fader value={p.reverb.damping} cmd="fx.param" label="Damping" args={(v) => ({ target, set: { 'reverb.damping': v } })}
            format={pct} disabled={off} color={meta.color} ticks={5} />
        </div>
      </div>
    </div>
  {:else}
    <p class="note">Waiting for the server…</p>
  {/if}
</section>

<Modal bind:open={saveAsOpen} title="Save preset" width="400px">
  <label class="field">
    <span>Name</span>
    <!-- svelte-ignore a11y_autofocus -->
    <input class="input" bind:value={saveName} maxlength="60" autofocus
      onkeydown={(e) => e.key === 'Enter' && saveAs()} />
  </label>
  <p class="tiny subtle">Saves {meta.label}'s current settings as a new preset and switches {meta.label} to it.</p>
  {#snippet footer()}
    <span style="flex: 1"></span>
    <button class="btn" onclick={() => (saveAsOpen = false)}>Cancel</button>
    <button class="btn-primary" onclick={saveAs} disabled={saving || !saveName.trim()}>{saving ? 'Saving…' : 'Save'}</button>
  {/snippet}
</Modal>

<style>
  .rack {
    container-type: inline-size;
    display: flex; flex-direction: column; min-height: 0; min-width: 0; height: 100%;
    background: var(--surface); border: 1px solid color-mix(in srgb, var(--c) 45%, var(--border-color)); border-radius: var(--radius);
  }
  .rh { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 8px; padding: 5px 8px; border-bottom: 1px solid var(--border-color); }
  .rh :global(.btn-sm) { min-height: 30px; }
  .rh .icon-btn { width: 30px; height: 30px; min-height: 30px; }
  .rh .sw { min-height: 30px; }
  h2 { font-size: 14px; font-weight: 800; margin: 0 4px 0 0; }
  h3 { font-size: 12.5px; font-weight: 700; margin: 0; color: var(--text-2); }
  .grow { flex: 1; }
  .targets { display: flex; gap: 3px; padding: 3px; background: var(--surface-sunken); border: 1px solid var(--border-color); border-radius: var(--radius); }
  .targets button {
    min-height: 26px; padding: 0 10px; border: 0; border-radius: var(--radius-sm); background: none;
    color: var(--text-2); font-size: 12.5px; font-weight: 600; display: inline-flex; align-items: center; gap: 6px;
  }
  .targets button.sel { background: color-mix(in srgb, var(--tc) 22%, var(--surface-raised)); color: var(--text); box-shadow: inset 0 -2px 0 var(--tc); }
  .on-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--tc); }
  .psel { min-height: 30px; height: 30px; font-size: 13px; width: auto; min-width: 140px; }
  .mod { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--text-2); }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--warning, #f5b041); margin-left: 6px; }
  .mod .dot { margin: 0; }

  .sw { display: inline-flex; align-items: center; gap: 8px; border: 0; background: none; padding: 0 4px; color: var(--text-2); font-size: 12.5px; font-weight: 600; min-height: 32px; }
  .sw .track { position: relative; width: 38px; height: 22px; border-radius: 99px; background: var(--border-strong); flex-shrink: 0; }
  .sw .track span { position: absolute; top: 3px; left: 3px; width: 16px; height: 16px; border-radius: 50%; background: #fff; transition: transform 0.15s; }
  .sw[aria-checked='true'] .track { background: var(--c); }
  .sw[aria-checked='true'] .track span { transform: translateX(16px); }
  .sw.small { min-height: 22px; padding: 0 2px; }
  .sw.small .track { width: 32px; height: 18px; }
  .sw.small .track span { width: 12px; height: 12px; }
  .sw.small[aria-checked='true'] .track span { transform: translateX(14px); }
  .sw:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; border-radius: var(--radius-sm); }
  .sw:disabled { opacity: 0.5; }

  .note { margin: 6px 12px 0; color: var(--text-2); }
  .note.warn { color: var(--danger, #e5484d); }

  .body {
    flex: 1; min-height: 0; overflow: auto; display: grid; gap: 6px; padding: 6px;
    grid-template-columns: minmax(128px, 0.6fr) minmax(300px, 2.2fr) minmax(190px, 1fr) minmax(200px, 1.1fr);
  }
  .col { min-width: 0; min-height: 0; display: flex; flex-direction: column; gap: 4px; padding: 6px 8px; background: var(--surface-sunken); border: 1px solid var(--border-color); border-radius: var(--radius-sm); }
  .ch { display: flex; align-items: center; gap: 8px; justify-content: space-between; }
  .dim :global(.fader) { opacity: 0.55; }

  .presets ul { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 2px; overflow-y: auto; min-height: 0; }
  .presets li { display: flex; align-items: center; gap: 2px; border-radius: var(--radius-sm); }
  .pbtn {
    flex: 1; min-width: 0; text-align: left; min-height: 26px; padding: 0 6px; border: 1px solid transparent; border-radius: var(--radius-sm);
    background: none; color: var(--text-2); font-size: 13px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .pbtn:hover { background: var(--surface-raised); color: var(--text); }
  .presets li.sel .pbtn { background: color-mix(in srgb, var(--c) 20%, var(--surface-raised)); border-color: color-mix(in srgb, var(--c) 55%, transparent); color: var(--text); }
  .del { width: 30px; height: 30px; font-size: 11px; flex-shrink: 0; }
  .del.confirm { width: auto; padding: 0 6px; color: var(--danger, #e5484d); font-weight: 700; }

  .graph { flex: 1 1 100px; min-height: 96px; }
  .graph :global(.eqg) { min-height: 96px; }
  .band { display: grid; grid-template-columns: auto minmax(84px, 1fr) minmax(70px, 1fr) minmax(64px, 1fr) minmax(56px, 0.8fr); gap: 4px; align-items: center; }
  .bnums { display: flex; gap: 2px; }
  .bnums button { width: 22px; height: 26px; padding: 0; font-size: 11px; font-weight: 700; border: 1px solid var(--border-color); border-radius: var(--radius-sm); background: none; color: var(--text-3); }
  .bnums button.on { color: #111; background: var(--c); border-color: var(--c); }
  .bt { min-height: 26px; height: 26px; font-size: 12px; padding: 0 22px 0 6px; width: 100%; background-position: right 6px center; }
  /* Compact faders inside the rack. */
  .body :global(.fader) { --hit: 26px; --thumb-h: 18px; --thumb-w: 12px; gap: 6px; }
  .body :global(.fader .val) { font-size: 12px; min-width: 4.2em; }

  .filt { display: flex; flex-direction: column; gap: 0; }
  .filt.dim :global(.fader) { opacity: 0.55; }
  .fname { font-size: 12.5px; font-weight: 600; flex: 1; }
  .seg { display: flex; gap: 2px; }
  .seg button { min-height: 22px; padding: 0 7px; font-size: 11px; font-weight: 700; border: 1px solid var(--border-color); background: none; color: var(--text-3); border-radius: var(--radius-sm); }
  .seg button.on { color: var(--text); border-color: var(--primary-line); background: var(--primary-soft); }

  .knobs { display: grid; grid-template-columns: auto minmax(0, 1fr); align-items: center; gap: 0 8px; }
  .k { font-size: 12px; color: var(--text-2); }

  .field { display: flex; flex-direction: column; gap: 6px; }

  /* Narrower centre: presets become a row above, EQ takes the width. */
  @container (max-width: 960px) {
    /* Stacked: columns keep their content height and the body scrolls. */
    .body { grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); align-content: start; }
    .col { min-height: auto; }
    .graph { flex-basis: 150px; }
    .presets { grid-column: 1 / -1; }
    .presets ul { flex-direction: row; flex-wrap: wrap; }
    .presets li { flex: 0 0 auto; }
    .presets p { display: none; }
    .eq { grid-row: span 2; }
  }
  @container (max-width: 520px) {
    .body { grid-template-columns: 1fr; }
    .eq { grid-row: auto; }
  }
</style>
