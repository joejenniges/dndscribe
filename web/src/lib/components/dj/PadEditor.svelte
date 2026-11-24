<script lang="ts">
  // Edit one soundboard pad: label, colour, image, volume, tab, delete.
  // The sound file stays linked whatever changes here.
  //
  // A pad can be a variation group (several takes behind one tile): the
  // editor then also sets how a tap picks a take, lists the takes (preview,
  // take one out), and deletes the whole group. A single pad can join
  // another pad's group.
  import Modal from '$lib/components/ui/Modal.svelte';
  import { dj } from '$lib/api';
  import { djCmd } from '$lib/dj/control';
  import { addToast } from '$lib/stores/toast';
  import type { SfxPad, SfxTab } from '$lib/types';
  import { fmtMs } from './format';
  import ColorPicker from './ColorPicker.svelte';

  let {
    open = $bindable(false),
    pad,
    tabs,
    variants = [],
    others = [],
    onchanged,
  }: {
    open?: boolean;
    pad: SfxPad | null;
    tabs: SfxTab[];
    /** The pad's variations (not the pad itself), in order. */
    variants?: SfxPad[];
    /** Other pads (tiles) in the same tab: groups this one could join. */
    others?: SfxPad[];
    onchanged?: () => void;
  } = $props();

  const isGroup = $derived(variants.length > 0);
  const takes = $derived(pad ? [pad, ...variants] : []);
  let mode = $state<'random' | 'cycle'>('random');
  let joinId = $state(0);

  let label = $state('');
  let color = $state('');
  let gain = $state(100);
  let tabId = $state(0);
  let saving = $state(false);
  let confirmDelete = $state(false);
  let imageBusy = $state(false);
  let imageInput: HTMLInputElement | undefined = $state();

  let seededFor: SfxPad | null | undefined;
  $effect(() => {
    if (!open || !pad) {
      seededFor = undefined;
      return;
    }
    if (seededFor?.id === pad.id) return;
    seededFor = pad;
    label = pad.label;
    color = pad.color;
    gain = Math.round(pad.gain * 100);
    tabId = pad.tabId;
    mode = pad.variantMode === 'cycle' ? 'cycle' : 'random';
    joinId = 0;
    confirmDelete = false;
  });

  async function preview(t: SfxPad) {
    try {
      await djCmd('sfx.trigger', { padId: t.id, exact: true });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }

  async function takeOut(t: SfxPad) {
    try {
      await dj.sfx.pads.ungroup(t.id);
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't ungroup: ${(e as Error).message}`, 'error');
    }
  }

  async function ungroupAll() {
    if (!pad) return;
    try {
      await dj.sfx.pads.ungroup(pad.id);
      open = false;
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't ungroup: ${(e as Error).message}`, 'error');
    }
  }

  async function join() {
    if (!pad || !joinId) return;
    try {
      await dj.sfx.pads.group(joinId, [pad.id]);
      open = false;
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't group: ${(e as Error).message}`, 'error');
    }
  }

  async function save() {
    if (!pad || !label.trim()) return;
    saving = true;
    try {
      await dj.sfx.pads.update(pad.id, { label: label.trim(), color, gain: gain / 100, tabId, variantMode: mode });
      open = false;
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't save: ${(e as Error).message}`, 'error');
    } finally {
      saving = false;
    }
  }

  async function remove() {
    if (!pad) return;
    try {
      await dj.sfx.pads.delete(pad.id, isGroup);
      open = false;
      onchanged?.();
    } catch (e) {
      addToast(`Couldn't delete: ${(e as Error).message}`, 'error');
    }
  }

  // Images save immediately (they're their own upload), unlike the form
  // fields, which wait for Save.
  async function pickImage(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!pad || !file) return;
    imageBusy = true;
    try {
      const { image } = await dj.sfx.pads.setImage(pad.id, file);
      pad = { ...pad, image };
      onchanged?.();
    } catch (err) {
      addToast(`Couldn't use that image: ${(err as Error).message}`, 'error');
    } finally {
      imageBusy = false;
    }
  }

  async function clearImage() {
    if (!pad) return;
    imageBusy = true;
    try {
      await dj.sfx.pads.clearImage(pad.id);
      pad = { ...pad, image: null };
      onchanged?.();
    } catch (err) {
      addToast(`Couldn't remove the image: ${(err as Error).message}`, 'error');
    } finally {
      imageBusy = false;
    }
  }
</script>

<Modal bind:open title={isGroup ? 'Edit sound group' : 'Edit sound'} width="500px">
  {#if pad}
    <form class="form" onsubmit={(e) => { e.preventDefault(); save(); }}>
      <label class="field"><span>Name</span><input class="input" bind:value={label} required /></label>
      {#if isGroup}
        <div class="field">
          <span>Each tap plays</span>
          <div class="seg" role="radiogroup" aria-label="How a tap picks a sound">
            <label><input type="radio" bind:group={mode} value="random" /> A random one <small class="subtle">(never the same twice in a row)</small></label>
            <label><input type="radio" bind:group={mode} value="cycle" /> The next one in turn</label>
          </div>
        </div>
        <div class="field">
          <span>Sounds ({takes.length})</span>
          <ul class="takes">
            {#each takes as t (t.id)}
              <li>
                <button type="button" class="icon-btn" onclick={() => preview(t)} aria-label="Preview {t.originalName}" title="Preview this one">&#9654;</button>
                <span class="tname" title={t.originalName}>{t.originalName}</span>
                <span class="tiny subtle">{t.durationMs < 1000 ? `${(t.durationMs / 1000).toFixed(1)} s` : fmtMs(t.durationMs)}</span>
                {#if t.id !== pad.id}
                  <button type="button" class="btn-ghost btn-sm" onclick={() => takeOut(t)} title="Make this its own pad again">Ungroup</button>
                {/if}
              </li>
            {/each}
          </ul>
          <button type="button" class="btn btn-sm ungroup-all" onclick={ungroupAll}>Ungroup all</button>
        </div>
      {:else}
        <p class="tiny subtle file">{pad.originalName} · {fmtMs(pad.durationMs)}</p>
        {#if others.length}
          <div class="field">
            <span>Group with</span>
            <div class="join">
              <select class="select" bind:value={joinId} aria-label="Pad to group this one with">
                <option value={0}>Choose a pad…</option>
                {#each others as o (o.id)}<option value={o.id}>{o.label}</option>{/each}
              </select>
              <button type="button" class="btn btn-sm" onclick={join} disabled={!joinId}>Group</button>
            </div>
            <span class="tiny subtle">One pad then plays either sound, picked per tap. Takes this pad's sound into that pad.</span>
          </div>
        {/if}
      {/if}

      <div class="field">
        <span>Colour</span>
        <ColorPicker bind:value={color} label="Pad colour" allowNone />
      </div>

      <div class="field">
        <span>Image</span>
        <div class="image-row">
          {#if pad.image}
            <img src={dj.sfx.imageUrl(pad.image)} alt="" />
          {:else}
            <div class="noimg tiny subtle">None</div>
          {/if}
          <div class="image-btns">
            <button type="button" class="btn btn-sm" onclick={() => imageInput?.click()} disabled={imageBusy}>
              {pad.image ? 'Replace' : 'Upload image'}
            </button>
            {#if pad.image}
              <button type="button" class="btn-ghost btn-sm" onclick={clearImage} disabled={imageBusy}>Remove</button>
            {/if}
          </div>
          <input bind:this={imageInput} type="file" accept="image/png,image/jpeg,image/gif,image/webp" onchange={pickImage} hidden />
        </div>
        <span class="tiny subtle">PNG, JPEG, GIF or WebP, up to 5 MB.</span>
      </div>

      <label class="field">
        <span>Volume: {gain}%</span>
        <input type="range" min="0" max="100" bind:value={gain} />
      </label>

      {#if tabs.length > 1}
        <label class="field">
          <span>Tab</span>
          <select class="select" bind:value={tabId}>
            {#each tabs as t (t.id)}<option value={t.id}>{t.title}</option>{/each}
          </select>
        </label>
      {/if}
    </form>
  {/if}

  {#snippet footer()}
    {#if confirmDelete}
      <button class="btn-danger" onclick={remove}>{isGroup ? `Delete all ${takes.length} sounds` : 'Delete sound'}</button>
    {:else}
      <button class="btn-ghost" onclick={() => (confirmDelete = true)}>Delete</button>
    {/if}
    <span class="spacer"></span>
    <button class="btn" onclick={() => (open = false)}>Cancel</button>
    <button class="btn-primary" onclick={save} disabled={saving || !label.trim()}>{saving ? 'Saving…' : 'Save'}</button>
  {/snippet}
</Modal>

<style>
  .form { display: flex; flex-direction: column; gap: 14px; }
  .file { margin: -8px 0 0; word-break: break-all; }
  .image-row { display: flex; align-items: center; gap: 14px; }
  .image-row img, .noimg { width: 72px; height: 72px; border-radius: var(--radius); object-fit: cover; border: 1px solid var(--border-strong); }
  .noimg { display: grid; place-items: center; background: var(--surface-raised); }
  .image-btns { display: flex; gap: 8px; flex-wrap: wrap; }
  input[type='range'] { accent-color: var(--primary); height: 28px; }
  .spacer { flex: 1; }
  .seg { display: flex; flex-direction: column; gap: 6px; font-weight: 500; }
  .seg label { display: flex; align-items: center; gap: 8px; }
  .seg input { accent-color: var(--primary); width: 18px; height: 18px; }
  .takes { list-style: none; margin: 0; padding: 0; max-height: 220px; overflow-y: auto; border: 1px solid var(--border-color); border-radius: var(--radius); }
  .takes li { display: flex; align-items: center; gap: 8px; padding: 2px 6px; min-height: 40px; border-bottom: 1px solid var(--border-color); font-weight: 500; }
  .takes li:last-child { border-bottom: 0; }
  .takes .icon-btn { width: 32px; height: 32px; font-size: 11px; }
  .tname { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }
  .ungroup-all { align-self: flex-start; }
  .join { display: flex; gap: 8px; }
  .join .select { flex: 1; min-width: 0; }
</style>
