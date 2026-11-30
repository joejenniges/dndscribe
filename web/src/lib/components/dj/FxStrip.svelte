<script lang="ts">
  // Quick effects controls under the decks: per deck, bypass, preset and
  // strength (wet), plus the button that opens the FX rack. Everything here
  // is a live WebSocket command; the server's snapshot is the truth.
  //
  // chips: Performance mode (tablet). Presets are big tap targets instead of
  // a menu, and "Edit" opens the full rack.
  import type { DjState, FxPreset, FxTarget, FxTargetState } from '$lib/types';
  import { djCmd } from '$lib/dj/control';
  import { FX_TARGETS, FX_TIPS, pct } from '$lib/dj/fx';
  import { addToast } from '$lib/stores/toast';
  import Fader from './Fader.svelte';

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

  const slots = FX_TARGETS.slice(0, 2);
  const fxOf = (t: FxTarget): FxTargetState | undefined => st?.fx?.find((f) => f.target === t);
  const anyOn = $derived(!!st?.fx?.some((f) => f.enabled && (f.target === 'music' || f.target === 'sfx')));

  async function run(cmd: string, args: Record<string, unknown>) {
    try {
      await djCmd(cmd, args);
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
  const choose = (t: FxTarget, id: number) => run('fx.preset', { target: t, presetId: id });
  const toggle = (f: FxTargetState) => run('fx.enable', { target: f.target, on: !f.enabled });

  function openRack(t?: FxTarget) {
    if (t) rackTarget = t;
    if (onopenrack) onopenrack(t ?? rackTarget);
    else rackOpen = t ? true : !rackOpen;
  }
</script>

<div class="fxs" class:chips role="group" aria-label="Deck effects">
  {#if !chips}
    <button class="btn btn-sm rack-btn" class:active={rackOpen} aria-expanded={rackOpen} onclick={() => openRack()}
      title="Open the FX rack: EQ, filters, reverb, presets, and the music and SFX buses">
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
      FX
      {#if anyOn}<span class="bus-on" title="A bus effect is on"></span>{/if}
    </button>
  {/if}
  {#each slots as s (s.id)}
    {@const f = fxOf(s.id)}
    <div class="slot" class:on={f?.enabled} style:--c={s.color}>
      <span class="badge" aria-hidden="true">{s.short}</span>
      {#if f}
        <button class="sw" role="switch" aria-checked={f.enabled} disabled={!live} onclick={() => toggle(f)}
          aria-label="{s.label} effects" title={FX_TIPS.bypass}><span></span></button>
        {#if chips}
          <div class="chiprow" role="radiogroup" aria-label="{s.label} preset">
            {#each presets as p (p.id)}
              <button class="chip" role="radio" aria-checked={f.presetId === p.id} class:sel={f.presetId === p.id}
                disabled={!live} onclick={() => choose(s.id, p.id)}>{p.name}{#if f.presetId === p.id && f.modified}<span class="dot" title="Changed from the saved preset"></span>{/if}</button>
            {/each}
            {#if f.presetId === null}<span class="chip sel custom">Custom</span>{/if}
          </div>
        {:else}
          <div class="pick">
            <select class="select" disabled={!live} aria-label="{s.label} preset" value={f.presetId ?? ''}
              onchange={(e) => {
                const v = (e.currentTarget as HTMLSelectElement).value;
                if (v) choose(s.id, Number(v));
              }}>
              {#if f.presetId === null}<option value="">Custom</option>{/if}
              {#each presets as p (p.id)}<option value={p.id}>{p.name}</option>{/each}
            </select>
            {#if f.modified}<span class="dot" title="Changed from the saved preset (open the rack to save)"></span>{/if}
          </div>
        {/if}
        <div class="wet" title={FX_TIPS.wet}>
          <span class="tiny subtle lbl">Wet</span>
          <Fader value={f.wet} cmd="fx.wet" args={(v) => ({ target: s.id, value: v })} label="{s.label} effect strength"
            disabled={!live} color={s.color} format={pct} ticks={5} big={chips} />
        </div>
        {#if chips}
          <button class="btn btn-sm" onclick={() => openRack(s.id)} disabled={!live}>Edit</button>
        {:else}
          <button class="icon-btn edit" onclick={() => openRack(s.id)} aria-label="Edit {s.label} effects in the rack"
            title="Edit in the rack">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4" /></svg>
          </button>
        {/if}
        {#if f.error}<span class="warn" role="img" aria-label={f.error} title={f.error}>!</span>{/if}
      {/if}
    </div>
  {/each}
</div>

<style>
  .fxs {
    display: flex; align-items: center; gap: 10px; min-width: 0; flex-shrink: 0;
    padding: 6px 10px; min-height: 48px;
    background: var(--surface); border: 1px solid var(--border-color); border-radius: var(--radius);
  }
  .rack-btn { display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0; position: relative; }
  .rack-btn svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; }
  .bus-on { width: 6px; height: 6px; border-radius: 50%; background: var(--success, #3ecf8e); }
  .slot {
    flex: 1 1 0; min-width: 0; display: flex; align-items: center; gap: 8px;
    padding-left: 10px; border-left: 1px solid var(--border-color);
  }
  .badge {
    width: 24px; height: 24px; border-radius: 6px; flex-shrink: 0; display: grid; place-items: center;
    font: 800 12px/1 inherit; color: #111; background: var(--c); opacity: 0.55;
  }
  .slot.on .badge { opacity: 1; }
  .sw {
    flex-shrink: 0; width: 38px; height: 22px; padding: 0; border: 0; border-radius: 99px;
    background: var(--border-strong); position: relative; cursor: pointer;
  }
  .sw span {
    position: absolute; top: 3px; left: 3px; width: 16px; height: 16px; border-radius: 50%; background: #fff;
    transition: transform 0.15s;
  }
  .sw[aria-checked='true'] { background: var(--c); }
  .sw[aria-checked='true'] span { transform: translateX(16px); }
  .sw:disabled { opacity: 0.5; cursor: default; }
  .pick { position: relative; flex: 0 1 148px; min-width: 96px; }
  .pick .select { width: 100%; min-height: 34px; font-size: 13px; }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--warning, #f5b041); }
  .pick .dot { position: absolute; right: 26px; top: 50%; transform: translateY(-50%); pointer-events: none; }
  .wet { flex: 2 1 150px; min-width: 120px; display: flex; align-items: center; gap: 6px; }
  .wet :global(.fader) { flex: 1; }
  .lbl { flex-shrink: 0; }
  .edit svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linejoin: round; }
  .warn {
    width: 20px; height: 20px; border-radius: 50%; flex-shrink: 0; display: grid; place-items: center;
    background: var(--danger, #e5484d); color: #fff; font-weight: 800; font-size: 12px;
  }
  .sw:focus-visible, .chip:focus-visible { outline: 2px solid var(--focus, var(--primary)); outline-offset: 2px; }

  /* Narrow centre: the two slots stack. */
  @container (max-width: 760px) {
    .fxs:not(.chips) { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 6px 10px; }
    .fxs:not(.chips) .rack-btn { grid-row: span 2; align-self: stretch; flex-direction: column; justify-content: center; }
    .fxs:not(.chips) .slot { border-left: 0; padding-left: 0; }
  }

  /* Performance mode: one row per deck, presets as chips. */
  .chips { flex-direction: column; align-items: stretch; gap: 8px; padding: 8px 10px; }
  .chips .slot { border-left: 0; padding-left: 0; flex-wrap: wrap; }
  .chips .badge { width: 32px; height: 32px; font-size: 14px; }
  .chips .sw { width: 52px; height: 30px; }
  .chips .sw span { width: 24px; height: 24px; }
  .chips .sw[aria-checked='true'] span { transform: translateX(22px); }
  /* Wrap (every built-in visible), two rows at most, then scroll. */
  .chiprow { display: flex; flex-wrap: wrap; gap: 6px; flex: 1 1 260px; min-width: 0; max-height: 86px; overflow-y: auto; scrollbar-width: thin; }
  .chip {
    flex-shrink: 0; min-height: 40px; padding: 0 12px; border-radius: 99px; font-size: 13px; font-weight: 600;
    border: 1px solid var(--border-color); background: var(--surface-raised); color: var(--text-2);
    display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
  }
  .chip.sel { border-color: var(--c); color: var(--text); background: color-mix(in srgb, var(--c) 18%, var(--surface-raised)); }
  .chip.custom { font-style: italic; }
  .chips .wet { flex: 1 1 200px; }
</style>
