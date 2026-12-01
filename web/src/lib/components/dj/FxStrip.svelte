<script lang="ts">
  // Quick effects controls under the decks: All on / All off, the button
  // that opens the FX rack, and one FxSlot per deck (switch, preset, wet).
  // The soundboard's slot lives in the soundboard panel.
  //
  // All on / All off flip the switches of both decks and the soundboard
  // (not the music bus); each fades like its own switch.
  //
  // Sync links the two decks' effects: turning it on makes Deck B match
  // Deck A, then any change on either deck (preset, settings, Wet, on/off)
  // applies to both. The mirroring is done by the server.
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
  const three = $derived(st?.fx?.filter((f) => f.target !== 'music') ?? []);
  const allOn = $derived(three.length > 0 && three.every((f) => f.enabled));
  const allOff = $derived(three.length > 0 && three.every((f) => !f.enabled));
  const fade = $derived(st ? `${Math.round(st.fadeSeconds * 10) / 10} s` : 'the crossfade time');

  function openRack(t?: FxTarget) {
    if (t) rackTarget = t;
    if (onopenrack) onopenrack(t ?? rackTarget);
    else rackOpen = t ? true : !rackOpen;
  }
  const linked = $derived(!!st?.fxLink);
  async function setAll(on: boolean) {
    try {
      await djCmd('fx.all', { on });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
  async function setLink(on: boolean) {
    try {
      await djCmd('fx.link', { on });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
</script>

<div class="fxs" class:chips role="group" aria-label="Effects">
  <div class="lead">
    <div class="all" role="group" aria-label="All effects: both decks and the soundboard">
      <span class="txt">All FX</span>
      <button class:on={allOn} disabled={!live || !st} onclick={() => setAll(true)} aria-pressed={allOn}
        title="Switch on the effects on both decks and the soundboard, each fading in over the crossfade time ({fade})">On</button>
      <button class:on={allOff} disabled={!live || !st} onclick={() => setAll(false)} aria-pressed={allOff}
        title="Switch off the effects on both decks and the soundboard, each fading out over the crossfade time ({fade})">Off</button>
    </div>
    {#if chips}{@render syncBtn(true)}{/if}
    {#if !chips}
      <button class="btn btn-sm rack-btn" class:active={rackOpen} aria-expanded={rackOpen} onclick={() => openRack()}
        title="Open the FX rack: EQ, filters, reverb, presets, and the music and SFX buses">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
        Rack
        {#if busOn}<span class="bus-on" title="The music bus effect is on"></span>{/if}
      </button>
    {/if}
  </div>
  <FxSlot {st} {live} {presets} target="deckA" {chips} onedit={openRack} />
  <!-- Studio: the sync toggle sits between the decks it links (icon only,
       to keep the Wet faders usable at 1920). -->
  {#if !chips}{@render syncBtn(false)}{/if}
  <FxSlot {st} {live} {presets} target="deckB" {chips} onedit={openRack} />
</div>

{#snippet syncBtn(text: boolean)}
  <button class="sync" class:on={linked} class:icon={!text} aria-pressed={linked} disabled={!live || !st} onclick={() => setLink(!linked)}
    aria-label="Sync deck A and B effects"
    title={linked
      ? 'Deck FX synced: any change on either deck applies to both. Click to unsync.'
      : 'Sync deck FX: Deck B takes Deck A\'s effect, then any change on either deck (preset, settings, Wet, on/off) applies to both.'}>
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10 14a4 4 0 0 0 5.66 0l3-3a4 4 0 0 0-5.66-5.66l-1 1" /><path d="M14 10a4 4 0 0 0-5.66 0l-3 3a4 4 0 0 0 5.66 5.66l1-1" /></svg>
    {#if text}Sync{/if}
  </button>
{/snippet}

<style>
  .fxs {
    display: flex; align-items: center; gap: 10px; min-width: 0; flex-shrink: 0;
    padding: 6px 10px; min-height: 48px;
    background: var(--surface); border: 1px solid var(--border-color); border-radius: var(--radius);
  }
  .fxs > :global(.slot) { padding-left: 10px; border-left: 1px solid var(--border-color); }
  /* Room for the Wet faders at 1920: the label is in the tooltip. */
  .fxs:not(.chips) > :global(.slot .lbl) { display: none; }
  .fxs:not(.chips) > :global(.slot .pick) { flex-basis: 136px; }
  .fxs:not(.chips) > :global(.slot .wet) { min-width: 120px; }
  .lead { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  .all {
    display: inline-flex; align-items: center; gap: 3px; padding: 3px 3px 3px 8px;
    border: 1px solid var(--border-color); border-radius: var(--radius-sm); background: var(--surface-sunken);
    white-space: nowrap;
  }
  .all .txt { font-size: 11.5px; font-weight: 700; color: var(--text-3); margin-right: 2px; }
  .all button {
    min-height: 28px; padding: 0 8px; border: 0; border-radius: var(--radius-sm); background: none;
    color: var(--text-2); font-size: 12.5px; font-weight: 700;
  }
  .all button:hover:not(:disabled) { background: var(--surface-raised); color: var(--text); }
  .all button.on { background: var(--primary-soft); color: var(--text); box-shadow: inset 0 0 0 1px var(--primary-line); }
  .all button:focus-visible { outline: 2px solid var(--primary); outline-offset: 1px; }
  .all button:disabled { opacity: 0.5; }
  .sync {
    display: inline-flex; align-items: center; gap: 5px; min-height: 34px; padding: 0 9px; flex-shrink: 0;
    border: 1px solid var(--border-color); border-radius: var(--radius-sm); background: var(--surface-sunken);
    color: var(--text-2); font-size: 12.5px; font-weight: 700; white-space: nowrap;
  }
  .sync svg { width: 15px; height: 15px; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; }
  .sync:hover:not(:disabled) { background: var(--surface-raised); color: var(--text); }
  /* Synced: solid green so the state reads at a glance. */
  .sync.on, .sync.on:hover:not(:disabled) {
    background: var(--success, #3ecf8e); border-color: var(--success, #3ecf8e); color: #0b1a12;
  }
  .sync:focus-visible { outline: 2px solid var(--primary); outline-offset: 1px; }
  .sync:disabled { opacity: 0.5; }
  .sync.icon { width: 30px; padding: 0; justify-content: center; margin-right: -2px; }
  /* Between the slots: the next slot's divider is replaced by this button. */
  .fxs:not(.chips) > .sync + :global(.slot) { border-left: 0; padding-left: 0; }  .rack-btn { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; position: relative; }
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
  .chips .all button { min-height: 40px; padding: 0 16px; font-size: 14px; }
  .chips .sync { min-height: 46px; padding: 0 16px; font-size: 14px; }
  .chips > :global(.slot) { border-left: 0; padding-left: 0; }
</style>
