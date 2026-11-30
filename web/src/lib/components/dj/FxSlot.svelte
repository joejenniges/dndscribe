<script lang="ts">
  // Quick effects controls for one target: bypass, preset, strength (wet)
  // and a button to edit it in the FX rack. Used for each deck in the FX
  // strip and for the soundboard (SFX bus) in the soundboard panel.
  // Everything here is a live WebSocket command; the server's snapshot is
  // the truth.
  //
  // chips: Performance mode (tablet). Presets are big tap targets instead
  // of a menu.
  //
  // Switching on or off fades the strength over the crossfade time; the
  // Wet slider shows that move (0 = off), animated here from the fade's
  // start and length in the snapshot, like the crossfader's automated
  // moves. Moving the slider cancels a fade and switches the target on.
  import type { DjState, FxPreset, FxTarget, FxTargetState } from '$lib/types';
  import { djCmd } from '$lib/dj/control';
  import { FX_TARGETS, FX_TIPS, pct } from '$lib/dj/fx';
  import { addToast } from '$lib/stores/toast';
  import Fader from './Fader.svelte';

  let {
    st,
    live,
    presets,
    target,
    chips = false,
    onedit,
  }: {
    st: DjState | null;
    live: boolean;
    presets: FxPreset[];
    target: FxTarget;
    chips?: boolean;
    onedit?: (t: FxTarget) => void;
  } = $props();

  const meta = $derived(FX_TARGETS.find((t) => t.id === target)!);
  const f = $derived<FxTargetState | undefined>(st?.fx?.find((x) => x.target === target));

  // Animate the slider through an on/off fade. Elapsed time = (server
  // time of the snapshot - fade start) + (local time since it arrived), so
  // clock differences between devices don't matter.
  let now = $state(Date.now());
  $effect(() => {
    if (!f?.fade) return;
    let raf = 0;
    const tick = () => {
      now = Date.now();
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  });
  const shownWet = $derived.by(() => {
    if (!f) return 0;
    const fd = f.fade;
    if (fd && st) {
      const elapsed = st.at - fd.startedAt + (now - (st.receivedAt ?? now));
      const p = Math.max(0, Math.min(1, elapsed / Math.max(1, fd.durationMs)));
      return fd.from + (fd.to - fd.from) * p;
    }
    return f.enabled ? f.wet : 0;
  });

  async function run(cmd: string, args: Record<string, unknown>) {
    try {
      await djCmd(cmd, { target, ...args });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }
</script>

<div class="slot" class:on={f?.enabled} class:chips class:fading={!!f?.fade} style:--c={meta.color}>
  <span class="badge" aria-hidden="true">{meta.short}</span>
  {#if f}
    <button class="sw" role="switch" aria-checked={f.enabled} disabled={!live} onclick={() => run('fx.enable', { on: !f.enabled })}
      aria-label="{meta.label} effects" title={FX_TIPS.bypass}><span></span></button>
    {#if chips}
      <div class="chiprow" role="radiogroup" aria-label="{meta.label} preset">
        {#each presets as p (p.id)}
          <button class="chip" role="radio" aria-checked={f.presetId === p.id} class:sel={f.presetId === p.id}
            disabled={!live} onclick={() => run('fx.preset', { presetId: p.id })}>{p.name}{#if f.presetId === p.id && f.modified}<span class="dot" title="Changed from the saved preset"></span>{/if}</button>
        {/each}
        {#if f.presetId === null}<span class="chip sel custom">Custom</span>{/if}
      </div>
    {:else}
      <div class="pick">
        <select class="select" disabled={!live} aria-label="{meta.label} preset" value={f.presetId ?? ''}
          onchange={(e) => {
            const v = (e.currentTarget as HTMLSelectElement).value;
            if (v) run('fx.preset', { presetId: Number(v) });
          }}>
          {#if f.presetId === null}<option value="">Custom</option>{/if}
          {#each presets as p (p.id)}<option value={p.id}>{p.name}</option>{/each}
        </select>
        {#if f.modified}<span class="dot" title="Changed from the saved preset (open the rack to save)"></span>{/if}
      </div>
    {/if}
    <div class="wet" title={FX_TIPS.wet}>
      <span class="tiny subtle lbl">Wet</span>
      <Fader value={shownWet} cmd="fx.wet" args={(v) => ({ target, value: v })} label="{meta.label} effect strength"
        disabled={!live} color={meta.color} format={pct} ticks={5} big={chips} />
    </div>
    {#if onedit}
      {#if chips}
        <button class="btn btn-sm" onclick={() => onedit(target)} disabled={!live}>Edit</button>
      {:else}
        <button class="icon-btn edit" onclick={() => onedit(target)} aria-label="Edit {meta.label} effects in the rack"
          title="Edit in the rack">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4" /></svg>
        </button>
      {/if}
    {/if}
    {#if f.error}<span class="warn" role="img" aria-label={f.error} title={f.error}>!</span>{/if}
  {/if}
</div>

<style>
  .slot { flex: 1 1 0; min-width: 0; display: flex; align-items: center; gap: 8px; }
  .badge {
    min-width: 24px; height: 24px; padding: 0 5px; border-radius: 6px; flex-shrink: 0; display: grid; place-items: center;
    font: 800 12px/1 inherit; color: #111; background: var(--c); opacity: 0.55;
  }
  .slot.on .badge { opacity: 1; }
  .fading .badge { opacity: 0.8; }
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
  .wet { flex: 2 1 150px; min-width: 110px; display: flex; align-items: center; gap: 6px; }
  .wet :global(.fader) { flex: 1; }
  .lbl { flex-shrink: 0; }
  .edit svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linejoin: round; }
  .warn {
    width: 20px; height: 20px; border-radius: 50%; flex-shrink: 0; display: grid; place-items: center;
    background: var(--danger, #e5484d); color: #fff; font-weight: 800; font-size: 12px;
  }
  .sw:focus-visible, .chip:focus-visible { outline: 2px solid var(--focus, var(--primary)); outline-offset: 2px; }

  /* Performance mode: presets as chips, larger switch. */
  .chips { flex-wrap: wrap; }
  .chips .badge { min-width: 32px; height: 32px; font-size: 14px; }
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
