<script lang="ts">
  // Quick effects controls under the decks: the "All FX" switch, the button
  // that opens the FX rack, and one FxSlot per deck (bypass, preset, wet).
  // The soundboard's slot lives in the soundboard panel.
  //
  // All FX fades every target (both decks, the music bus and the
  // soundboard) to dry or back over the crossfade time; each target keeps
  // its own settings.
  //
  // chips: Performance mode (tablet). Presets are big tap targets and "Edit"
  // opens the rack in a dialog.
  import type { DjState, FxPreset, FxTarget } from '$lib/types';
  import { djCmd } from '$lib/dj/control';
  import { addToast } from '$lib/stores/toast';
  import FxSlot from './FxSlot.svelte';

  let {
    st,
    live,
    presets,
    rackOpen = $bindable(false),
    rackTarget = $bindable<FxTarget>('deckA'),
    chips = false,
    onopenrack,
  }: {
    st: DjState | null;
    live: boolean;
    presets: FxPreset[];
    rackOpen?: boolean;
    rackTarget?: FxTarget;
    chips?: boolean;
    /** Performance mode opens the rack elsewhere (a dialog). */
    onopenrack?: (t: FxTarget) => void;
  } = $props();

  const busOn = $derived(!!st?.fx?.some((f) => f.enabled && f.target === 'music'));
  const allOn = $derived(st?.fxOn !== false);
  const fade = $derived(st ? `${Math.round(st.fadeSeconds * 10) / 10} s` : 'the crossfade time');

  function openRack(t?: FxTarget) {
    if (t) rackTarget = t;
    if (onopenrack) onopenrack(t ?? rackTarget);
    else rackOpen = t ? true : !rackOpen;
  }
  async function setAll(on: boolean) {
    try {
      await djCmd('fx.global', { on });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
</script>

<div class="fxs" class:chips role="group" aria-label="Effects">
  <div class="lead">
    <button class="all" role="switch" aria-checked={allOn} disabled={!live || !st} onclick={() => setAll(!allOn)}
      title="All FX: fades every effect (both decks, the music bus and the soundboard) {allOn ? 'out to dry' : 'back in'} over the crossfade time ({fade}). Each one keeps its settings.">
      <span class="track"><span></span></span><span class="txt">All FX</span>
    </button>
    {#if !chips}
      <button class="btn btn-sm rack-btn" class:active={rackOpen} aria-expanded={rackOpen} onclick={() => openRack()}
        title="Open the FX rack: EQ, filters, reverb, presets, and the music and SFX buses">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
        Rack
        {#if busOn}<span class="bus-on" title="The music bus effect is on"></span>{/if}
      </button>
    {/if}
  </div>
  {#each ['deckA', 'deckB'] as const as t (t)}
    <FxSlot {st} {live} {presets} target={t} {chips} onedit={openRack} />
  {/each}
</div>

<style>
  .fxs {
    display: flex; align-items: center; gap: 10px; min-width: 0; flex-shrink: 0;
    padding: 6px 10px; min-height: 48px;
    background: var(--surface); border: 1px solid var(--border-color); border-radius: var(--radius);
  }
  .fxs > :global(.slot) { padding-left: 10px; border-left: 1px solid var(--border-color); }
  .lead { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  .all {
    display: inline-flex; align-items: center; gap: 7px; min-height: 34px; padding: 0 8px 0 4px;
    border: 1px solid var(--border-color); border-radius: var(--radius-sm); background: var(--surface-raised);
    color: var(--text-2); font-size: 12.5px; font-weight: 700; white-space: nowrap;
  }
  .all .track { position: relative; width: 32px; height: 18px; border-radius: 99px; background: var(--border-strong); flex-shrink: 0; }
  .all .track span { position: absolute; top: 3px; left: 3px; width: 12px; height: 12px; border-radius: 50%; background: #fff; transition: transform 0.15s; }
  .all[aria-checked='true'] { color: var(--text); }
  .all[aria-checked='true'] .track { background: var(--primary); }
  .all[aria-checked='true'] .track span { transform: translateX(14px); background: var(--on-primary); }
  .all[aria-checked='false'] { border-color: var(--warning, #f5b041); }
  .all:focus-visible { outline: 2px solid var(--primary); outline-offset: 2px; }
  .all:disabled { opacity: 0.5; }
  .rack-btn { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; position: relative; }
  .rack-btn svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; }
  .bus-on { width: 6px; height: 6px; border-radius: 50%; background: var(--success, #3ecf8e); }

  /* Narrow centre: the two slots stack beside the lead buttons. */
  @container (max-width: 760px) {
    .fxs:not(.chips) { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 10px; }
    .fxs:not(.chips) .lead { grid-row: span 2; flex-direction: column; align-items: stretch; }
    .fxs:not(.chips) > :global(.slot) { border-left: 0; padding-left: 0; }
  }

  /* Performance mode: All FX on top, one row per deck. */
  .chips { flex-direction: column; align-items: stretch; gap: 8px; padding: 8px 10px; }
  .chips .lead { justify-content: flex-start; }
  .chips .all { min-height: 44px; padding: 0 12px 0 8px; font-size: 14px; }
  .chips > :global(.slot) { border-left: 0; padding-left: 0; }
</style>
