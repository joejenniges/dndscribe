<script lang="ts">
  // Interactive frequency-response view of one target's chain. The curve is
  // computed here from the parameters (lib/dj/fx.ts responseDb); the server
  // only sends the parameters.
  //
  // Points are the 5 EQ bands: drag to move frequency and gain (dragging
  // also switches the EQ on), wheel or [ ] for Q, double-click or 0 to
  // flatten. Arrow keys: up/down gain, left/right frequency; Shift for big
  // steps. While dragging, this client shows its own values and ignores
  // incoming snapshots for that band; the release sends the final values.
  import type { FxBand, FxParams, FxTarget } from '$lib/types';
  import { LIM, fmtDb, fmtHz, fromLog, paramSender, responseDb, toLog } from '$lib/dj/fx';
  import { addToast } from '$lib/stores/toast';

  let {
    params,
    target,
    strength,
    color = 'var(--primary)',
    disabled = false,
    selected = $bindable(0),
  }: {
    params: FxParams;
    target: FxTarget;
    /** Applied strength (wet, 0 when bypassed): drawn as the filled curve. */
    strength: number;
    color?: string;
    disabled?: boolean;
    /** Band last pressed or focused (the rack edits it numerically). */
    selected?: number;
  } = $props();

  const DB = 18; // vertical range: +-18 dB, the band gain limit
  let w = $state(600);
  let h = $state(200);
  const padL = 34, padR = 8, padT = 8, padB = 18;
  const iw = $derived(Math.max(10, w - padL - padR));
  const ih = $derived(Math.max(10, h - padT - padB));
  const xOf = (hz: number) => padL + toLog(hz, 20, 20000) * iw;
  const hzOf = (x: number) => fromLog((x - padL) / iw, 20, 20000);
  const yOf = (db: number) => padT + ((DB - Math.max(-DB, Math.min(DB, db))) / (2 * DB)) * ih;
  const dbOf = (y: number) => DB - ((y - padT) / ih) * 2 * DB;

  // Local override while a band is being edited here.
  let over = $state<{ i: number; band: FxBand } | null>(null);
  const shown = $derived.by(() => {
    if (!over) return params;
    const bands = params.eq.bands.map((b, i) => (i === over!.i ? over!.band : b));
    return { ...params, eq: { enabled: true, bands } };
  });

  const N = 180;
  const path = (s: number) => {
    let d = '';
    for (let k = 0; k <= N; k++) {
      const f = fromLog(k / N, 20, 20000);
      d += `${k ? 'L' : 'M'}${xOf(f).toFixed(1)},${yOf(responseDb(shown, f, s)).toFixed(1)}`;
    }
    return d;
  };
  const full = $derived(path(1));
  const applied = $derived(path(strength));
  const appliedFill = $derived(`${applied}L${padL + iw},${yOf(0)}L${padL},${yOf(0)}Z`);

  const FREQS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
  // Fewer dB lines when the graph is short, so labels don't collide.
  const DBS = $derived(ih < 120 ? [12, 0, -12] : [12, 6, 0, -6, -12]);

  // svelte-ignore state_referenced_locally
  const sender = paramSender(() => target);
  let svg: SVGSVGElement | undefined = $state();
  let drag: { i: number; id: number } | null = null;
  let hover = $state<number | null>(null);

  const bandSet = (i: number, b: FxBand) => ({
    'eq.enabled': true,
    [`eq.bands.${i}.hz`]: Math.round(b.hz * 10) / 10,
    [`eq.bands.${i}.gainDb`]: Math.round(b.gainDb * 10) / 10,
    [`eq.bands.${i}.q`]: Math.round(b.q * 100) / 100,
  });

  function update(i: number, b: FxBand) {
    b = {
      ...b,
      hz: Math.max(LIM.hz[0], Math.min(LIM.hz[1], b.hz)),
      gainDb: Math.max(-LIM.gain, Math.min(LIM.gain, b.gainDb)),
      q: Math.max(LIM.q[0], Math.min(LIM.q[1], b.q)),
    };
    over = { i, band: b };
    sender.input(bandSet(i, b));
  }
  let commitTimer: ReturnType<typeof setTimeout> | undefined;
  async function commit() {
    clearTimeout(commitTimer);
    try {
      await sender.commit();
    } catch (e) {
      addToast((e as Error).message, 'error');
    } finally {
      if (!drag) over = null;
    }
  }
  const commitSoon = () => {
    clearTimeout(commitTimer);
    commitTimer = setTimeout(commit, 300);
  };

  function point(e: PointerEvent) {
    const r = svg!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }
  function down(e: PointerEvent, i: number) {
    if (disabled || e.button !== 0) return;
    e.preventDefault();
    try {
      (e.currentTarget as Element).setPointerCapture(e.pointerId);
    } catch {
      /* capture is a nicety: the svg also handles move/up */
    }
    (e.currentTarget as SVGElement).focus();
    drag = { i, id: e.pointerId };
    selected = i;
  }
  function move(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    const p = point(e);
    const b = (over?.i === drag.i ? over.band : params.eq.bands[drag.i]);
    update(drag.i, { ...b, hz: hzOf(p.x), gainDb: Math.round(dbOf(p.y) * 2) / 2 });
  }
  function up(e: PointerEvent) {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    commit();
  }
  const cur = (i: number) => (over?.i === i ? over.band : params.eq.bands[i]);
  function key(e: KeyboardEvent, i: number) {
    if (disabled) return;
    const b = cur(i);
    const big = e.shiftKey;
    let n: FxBand | null = null;
    if (e.key === 'ArrowUp') n = { ...b, gainDb: b.gainDb + (big ? 3 : 0.5) };
    else if (e.key === 'ArrowDown') n = { ...b, gainDb: b.gainDb - (big ? 3 : 0.5) };
    else if (e.key === 'ArrowRight') n = { ...b, hz: b.hz * Math.pow(2, big ? 1 / 3 : 1 / 12) };
    else if (e.key === 'ArrowLeft') n = { ...b, hz: b.hz / Math.pow(2, big ? 1 / 3 : 1 / 12) };
    else if (e.key === ']') n = { ...b, q: b.q * 1.15 };
    else if (e.key === '[') n = { ...b, q: b.q / 1.15 };
    else if (e.key === '0' || e.key === 'Delete') n = { ...b, gainDb: 0 };
    if (!n) return;
    e.preventDefault();
    e.stopPropagation();
    update(i, n);
    commitSoon();
  }
  function wheel(e: WheelEvent, i: number) {
    if (disabled) return;
    e.preventDefault();
    const b = cur(i);
    update(i, { ...b, q: b.q * (e.deltaY < 0 ? 1.1 : 1 / 1.1) });
    commitSoon();
  }
  function reset(i: number) {
    if (disabled) return;
    update(i, { ...cur(i), gainDb: 0 });
    commit();
  }
  const typeName = { lowshelf: 'Low shelf', peaking: 'Bell', highshelf: 'High shelf' };
</script>

<div class="eqg" bind:clientWidth={w} bind:clientHeight={h} class:off={!params.eq.enabled}>
  <svg bind:this={svg} width={w} height={h} role="group" aria-label="EQ curve: 5 bands"
    onpointermove={move} onpointerup={up} onpointercancel={up} data-owns-arrows>
    {#each FREQS as f (f)}
      <line class="grid" x1={xOf(f)} x2={xOf(f)} y1={padT} y2={padT + ih} />
      <text class="lab" x={xOf(f)} y={h - 4} text-anchor={f === 20 ? 'start' : f === 20000 ? 'end' : 'middle'}>{f >= 1000 ? `${f / 1000}k` : f}</text>
    {/each}
    {#each DBS as d (d)}
      <line class="grid" class:zero={d === 0} x1={padL} x2={padL + iw} y1={yOf(d)} y2={yOf(d)} />
      <text class="lab" x={padL - 5} y={yOf(d) + 3.5} text-anchor="end">{d > 0 ? `+${d}` : d}</text>
    {/each}
    <path class="fill" d={appliedFill} style:fill={color} />
    <path class="full" d={full} style:stroke={color} />
    {#if strength > 0 && strength < 0.999}<path class="applied" d={applied} style:stroke={color} />{/if}
    {#each shown.eq.bands as b, i (i)}
      {@const x = xOf(b.hz)}
      {@const y = yOf(b.gainDb)}
      <g class="pt" class:flat={b.gainDb === 0} class:active={over?.i === i || hover === i} tabindex={disabled ? -1 : 0}
        role="slider" aria-label="Band {i + 1}, {typeName[b.type]}" aria-valuemin={-LIM.gain} aria-valuemax={LIM.gain}
        aria-valuenow={b.gainDb} aria-valuetext="{fmtHz(b.hz)}, {fmtDb(b.gainDb)}, Q {b.q.toFixed(2)}"
        onpointerdown={(e) => down(e, i)} onkeydown={(e) => key(e, i)} onwheel={(e) => wheel(e, i)}
        ondblclick={() => reset(i)} onpointerenter={() => (hover = i)} onpointerleave={() => (hover = null)}
        onfocus={() => { hover = i; selected = i; }} onblur={() => (hover = null)}>
        <circle class="hit" cx={x} cy={y} r="16" />
        <circle class="dot" class:sel={selected === i} cx={x} cy={y} r="8" style:--c={color} />
        <text class="num" x={x} y={y + 3.5} text-anchor="middle">{i + 1}</text>
      </g>
    {/each}
    {#if hover !== null}
      {@const b = shown.eq.bands[hover]}
      {@const x = Math.min(Math.max(xOf(b.hz), padL + 70), padL + iw - 70)}
      {@const y = yOf(b.gainDb) > padT + 40 ? yOf(b.gainDb) - 26 : yOf(b.gainDb) + 28}
      <g class="tip" aria-hidden="true">
        <rect x={x - 68} y={y - 12} width="136" height="20" rx="4" />
        <text x={x} y={y + 2} text-anchor="middle">{fmtHz(b.hz)} · {fmtDb(b.gainDb)} · Q {b.q.toFixed(2)}</text>
      </g>
    {/if}
  </svg>
</div>

<style>
  .eqg { position: relative; width: 100%; height: 100%; min-height: 150px; }
  svg { position: absolute; inset: 0; display: block; touch-action: none; user-select: none; }
  .grid { stroke: var(--border-color); stroke-width: 1; }
  .grid.zero { stroke: var(--border-strong); }
  .lab { fill: var(--text-3); font-size: 10px; }
  .fill { opacity: 0.14; }
  .full { fill: none; stroke-width: 2; }
  .applied { fill: none; stroke-width: 1.5; stroke-dasharray: 4 3; opacity: 0.8; }
  .off .full { opacity: 0.45; }
  .pt { cursor: grab; outline: none; }
  .hit { fill: transparent; }
  .dot { fill: var(--surface-raised); stroke: var(--c); stroke-width: 2; }
  .pt.flat .dot { stroke-dasharray: 3 2; }
  .pt.active .dot, .pt:focus-visible .dot { fill: var(--c); }
  .dot.sel { stroke-width: 3; }
  .pt:focus-visible .hit { stroke: var(--primary); stroke-width: 2; }
  .num { fill: var(--text); font-size: 9px; font-weight: 700; pointer-events: none; }
  .pt.active .num, .pt:focus-visible .num { fill: #111; }
  .tip rect { fill: var(--surface-sunken); stroke: var(--border-strong); }
  .tip text { fill: var(--text); font-size: 11px; font-weight: 600; }
</style>
