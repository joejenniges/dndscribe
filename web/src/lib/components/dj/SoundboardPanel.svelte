<script lang="ts">
  // Soundboard: pads organised in tabs. Tapping a pad plays it into the
  // Discord channel through the server mixer, on top of the music; tapping a
  // playing pad restarts it from the beginning (the server does that, and
  // never stacks copies). Different pads overlap.
  //
  // Edit layout mode: drag pads to reorder them or onto a tab to move them
  // there. Every pad also gets arrow buttons, because HTML5 drag and drop
  // doesn't work on touch screens or from the keyboard.
  //
  // Variation groups: a pad with variantOf set is a take of another pad and
  // has no tile; the leader's tile plays one of the group per tap (the
  // server picks). "Group variations" in edit mode groups pads whose names
  // differ only by a number, after showing what it would do.
  import { dj } from '$lib/api';
  import { djCmd } from '$lib/dj/control';
  import { addToast } from '$lib/stores/toast';
  import { djLibraryVersion } from '$lib/stores/dj';
  import type { DjState, SfxGroupPlan, SfxPad, SfxTab, FxPreset, FxTarget } from '$lib/types';
  import PadEditor from './PadEditor.svelte';
  import Modal from '$lib/components/ui/Modal.svelte';
  import ConflictPrompt from './ConflictPrompt.svelte';
  import Fader from './Fader.svelte';
  import FxSlot from './FxSlot.svelte';
  import { fmtMs } from './format';
  import { isAudioName, AUDIO_EXTS, fromFileList, type PickedFile } from './library';
  import { fuzzyFilter } from '$lib/dj/fuzzy';

  let {
    st,
    live,
    big = false,
    fxPresets = [],
    onfxedit,
  }: {
    st: DjState | null;
    /** WebSocket up: commands can be sent. */
    live: boolean;
    /** Performance mode: larger pads. */
    big?: boolean;
    /** Effects presets, for the soundboard's (SFX bus) effect controls. */
    fxPresets?: FxPreset[];
    /** Open the FX rack on the SFX bus. */
    onfxedit?: (t: FxTarget) => void;
  } = $props();

  let tabs = $state<SfxTab[]>([]);
  let pads = $state<SfxPad[]>([]);
  let loaded = $state(false);
  let activeTabId = $state<number | null>(null);
  let editMode = $state(false);

  const TAB_KEY = 'dj.sfx.tab';

  async function load() {
    try {
      const r = await dj.sfx.list();
      tabs = r.tabs;
      pads = r.pads;
      if (activeTabId === null || !tabs.some((t) => t.id === activeTabId)) {
        let saved: number | null = null;
        try {
          saved = Number(localStorage.getItem(TAB_KEY)) || null;
        } catch {
          /* storage unavailable */
        }
        activeTabId = tabs.find((t) => t.id === saved)?.id ?? tabs[0]?.id ?? null;
      }
    } catch (e) {
      addToast(`Couldn't load the soundboard: ${(e as Error).message}`, 'error');
    } finally {
      loaded = true;
    }
  }

  $effect(() => {
    $djLibraryVersion;
    load();
  });

  function selectTab(id: number) {
    activeTabId = id;
    try {
      localStorage.setItem(TAB_KEY, String(id));
    } catch {
      /* storage unavailable */
    }
  }

  const connected = $derived(!!st?.connected);
  const activeTab = $derived(tabs.find((t) => t.id === activeTabId) ?? null);
  // Tiles: pads that aren't a variation of another pad.
  const tiles = $derived(pads.filter((p) => p.variantOf == null));
  const variantsOf = $derived.by(() => {
    const m = new Map<number, SfxPad[]>();
    for (const p of pads) {
      if (p.variantOf == null) continue;
      const list = m.get(p.variantOf) ?? [];
      list.push(p);
      m.set(p.variantOf, list);
    }
    for (const list of m.values()) list.sort((a, b) => a.position - b.position || a.id - b.id);
    return m;
  });
  const takeCount = (p: SfxPad) => 1 + (variantsOf.get(p.id)?.length ?? 0);
  const tabPads = $derived(
    tiles.filter((p) => p.tabId === activeTabId).sort((a, b) => a.position - b.position || a.id - b.id),
  );
  // Search covers every tab, best match first. While searching, the grid
  // (and the 1-0 hotkeys) show the results instead of the open tab, and
  // reordering is off since the order is the ranking, not the tab's.
  let query = $state('');
  let searchEl: HTMLInputElement | undefined = $state();
  const searching = $derived(query.trim() !== '');
  const tabTitle = (id: number) => tabs.find((t) => t.id === id)?.title ?? '';
  const results = $derived(
    searching ? fuzzyFilter(tiles, query, (p) => [{ text: p.label }, { text: tabTitle(p.tabId), weight: 0.6 }]) : [],
  );
  const shown = $derived(searching ? results : tabPads);
  export function focusSearch() {
    searchEl?.focus();
    searchEl?.select();
  }
  function searchKey(e: KeyboardEvent) {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      if (query) query = '';
      else searchEl?.blur();
    } else if (e.key === 'Enter' && results[0]) {
      e.preventDefault();
      tap(results[0]);
    }
  }
  const padCount = (tabId: number) => tiles.filter((p) => p.tabId === tabId).length;
  const playing = $derived(new Map((st?.sfx ?? []).map((s) => [s.padId, s])));

  // Progress bars: interpolate between server pushes while anything plays.
  let now = $state(Date.now());
  $effect(() => {
    if (!st?.sfx?.length) return;
    const t = setInterval(() => (now = Date.now()), 100);
    return () => clearInterval(t);
  });
  function progress(padId: number): number {
    const s = playing.get(padId);
    if (!s || !s.durationMs) return 0;
    const elapsed = s.positionMs + (st?.receivedAt ? now - st.receivedAt : 0);
    return Math.min(1, Math.max(0, elapsed / s.durationMs));
  }
  function elapsedMs(padId: number): number {
    const s = playing.get(padId);
    return s ? Math.min(s.durationMs, s.positionMs + (st?.receivedAt ? now - st.receivedAt : 0)) : 0;
  }

  // One neutral colour unless the user picked one. WHY: the old default
  // cycled the scene palette by pad id, so colours carried no meaning and
  // competed with the deck and state colours.
  const padColor = (p: SfxPad) => p.color || 'var(--pad-neutral)';
  // Durations only where they help: under 3 s the progress bar says enough.
  const LONG_MS = 3000;

  // ---- Playback ----
  // Each tap is a new command with a new id, so the server restarts the pad;
  // a network retry of the same tap (same id) is ignored.
  async function tap(p: SfxPad) {
    if (editMode) {
      openEditor(p);
      return;
    }
    try {
      await djCmd('sfx.trigger', { padId: p.id });
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }

  /** Keyboard shortcut: trigger the i-th pad of the open tab. */
  export function triggerAt(i: number): boolean {
    const p = shown[i];
    if (!p || editMode) return false;
    tap(p);
    return true;
  }

  async function stopAll() {
    try {
      await djCmd('sfx.stop');
    } catch (e) {
      addToast((e as Error).message, 'error');
    }
  }

  // ---- Pad editor ----
  let editorOpen = $state(false);
  let editingPad = $state<SfxPad | null>(null);
  function openEditor(p: SfxPad) {
    editingPad = p;
    editorOpen = true;
  }

  // ---- Tabs ----
  let addingTab = $state(false);
  let newTabTitle = $state('');
  let tabTitleEdit = $state('');
  let confirmTabDelete = $state(false);

  $effect(() => {
    tabTitleEdit = activeTab?.title ?? '';
    confirmTabDelete = false;
  });

  async function addTab() {
    const title = newTabTitle.trim();
    if (!title) return;
    try {
      const t = await dj.sfx.tabs.create(title);
      newTabTitle = '';
      addingTab = false;
      await load();
      selectTab(t.id);
    } catch (e) {
      addToast(`Couldn't add tab: ${(e as Error).message}`, 'error');
    }
  }

  async function renameTab() {
    const title = tabTitleEdit.trim();
    if (!activeTab || !title || title === activeTab.title) return;
    try {
      await dj.sfx.tabs.rename(activeTab.id, title);
    } catch (e) {
      addToast(`Couldn't rename: ${(e as Error).message}`, 'error');
    }
  }

  async function moveTab(d: number) {
    const i = tabs.findIndex((t) => t.id === activeTabId);
    const j = i + d;
    if (i < 0 || j < 0 || j >= tabs.length) return;
    const next = [...tabs];
    [next[i], next[j]] = [next[j], next[i]];
    tabs = next;
    try {
      await dj.sfx.tabs.order(next.map((t) => t.id));
    } catch (e) {
      addToast(`Couldn't save order: ${(e as Error).message}`, 'error');
      load();
    }
  }

  // ---- Variation groups ----
  let groupPlan = $state<SfxGroupPlan | null>(null);
  let groupOpen = $state(false);
  let grouping = $state(false);
  async function previewGroups() {
    if (!activeTab) return;
    try {
      groupPlan = await dj.sfx.tabs.autogroup(activeTab.id, false);
      groupOpen = true;
    } catch (e) {
      addToast(`Couldn't check for variations: ${(e as Error).message}`, 'error');
    }
  }
  async function applyGroups() {
    if (!activeTab) return;
    grouping = true;
    try {
      const r = await dj.sfx.tabs.autogroup(activeTab.id, true);
      addToast(`${r.tilesBefore} pads are now ${r.tilesAfter}`, 'success');
      groupOpen = false;
      await load();
    } catch (e) {
      addToast(`Couldn't group: ${(e as Error).message}`, 'error');
    } finally {
      grouping = false;
    }
  }

  async function deleteTab() {
    if (!activeTab) return;
    if (!confirmTabDelete && padCount(activeTab.id) > 0) {
      confirmTabDelete = true;
      return;
    }
    try {
      await dj.sfx.tabs.delete(activeTab.id);
      activeTabId = null;
    } catch (e) {
      addToast(`Couldn't delete tab: ${(e as Error).message}`, 'error');
    }
  }

  // ---- Pad layout ----

  async function arrange(tabId: number, ids: number[]) {
    // Optimistic: reflect the new layout now, then persist.
    const pos = new Map(ids.map((id, i) => [id, i]));
    pads = pads.map((p) => (pos.has(p.id) ? { ...p, tabId, position: pos.get(p.id)! } : p));
    try {
      await dj.sfx.tabs.arrange(tabId, ids);
    } catch (e) {
      addToast(`Couldn't save layout: ${(e as Error).message}`, 'error');
      load();
    }
  }

  function movePad(i: number, d: number) {
    const j = i + d;
    if (!activeTabId || j < 0 || j >= tabPads.length) return;
    const ids = tabPads.map((p) => p.id);
    [ids[i], ids[j]] = [ids[j], ids[i]];
    arrange(activeTabId, ids);
  }

  let dragId = $state<number | null>(null);
  let dropBefore = $state<number | null>(null); // pad id, or -1 for the end
  let dropTab = $state<number | null>(null);

  function onPadDragStart(e: DragEvent, p: SfxPad) {
    dragId = p.id;
    e.dataTransfer?.setData('text/x-dndscribe-pad', String(p.id));
    if (e.dataTransfer) e.dataTransfer.effectAllowed = 'move';
  }
  function onPadDragOver(e: DragEvent, target: number) {
    if (dragId === null) return;
    e.preventDefault();
    dropBefore = target;
  }
  function onPadDrop(e: DragEvent, target: number) {
    if (dragId === null || !activeTabId) return;
    e.preventDefault();
    const ids = tabPads.map((p) => p.id).filter((id) => id !== dragId);
    const at = target === -1 ? ids.length : ids.indexOf(target);
    ids.splice(at < 0 ? ids.length : at, 0, dragId);
    arrange(activeTabId, ids);
    endDrag();
  }
  function onTabDrop(e: DragEvent, tabId: number) {
    if (dragId === null) return;
    e.preventDefault();
    if (tabId !== activeTabId) {
      const ids = tiles.filter((p) => p.tabId === tabId).sort((a, b) => a.position - b.position).map((p) => p.id);
      arrange(tabId, [...ids, dragId]);
    }
    endDrag();
  }
  function endDrag() {
    dragId = dropBefore = dropTab = null;
  }

  // ---- Upload ----
  // Files go into the open tab. Folders (picked with "Add folder" or
  // dropped) become tabs: each file goes into a tab named after the folder
  // it sits in, reusing a tab of that name if there is one, so uploading
  // "SFX/Combat" and "SFX/Tavern" makes Combat and Tavern tabs. Only the
  // file's own folder counts; the soundboard has no nested tabs.
  let fileInput: HTMLInputElement | undefined = $state();
  let folderInput: HTMLInputElement | undefined = $state();
  let uploadTotal = $state(0);
  let uploadDone = $state(0);

  /** The tab a picked file belongs in: its folder's name, or null for the
   *  open tab (a loose file). */
  function folderOf(f: PickedFile): string | null {
    const parts = f.rel.split('/');
    return parts.length > 1 ? parts[parts.length - 2].trim() : null;
  }
  const keyOf = (f: PickedFile) => folderOf(f)?.toLowerCase() ?? null;
  let prompt: ReturnType<typeof ConflictPrompt> | undefined = $state();
  let checking = false;

  /** Upload effects (also called by the page on a drop). */
  export async function addFiles(files: PickedFile[]) {
    const audio = files.filter((f) => isAudioName(f.file.name));
    const skipped = files.length - audio.length;
    if (audio.length === 0) {
      addToast('No audio files to add', 'error');
      return;
    }
    if (uploadTotal > uploadDone || checking) {
      addToast('Wait for the current upload to finish', 'error');
      return;
    }
    // Already uploaded: a file whose name matches a pad in the tab it would
    // go into (same file name, case-insensitive). Asked before any tab is
    // created so Cancel leaves nothing behind. Overwrite swaps the pad's
    // sound and keeps its label, colour, image and place.
    const existingTab = (f: PickedFile) =>
      keyOf(f) === null ? activeTabId : (tabs.find((t) => t.title.trim().toLowerCase() === keyOf(f))?.id ?? null);
    const dupOf = new Map<PickedFile, SfxPad>();
    for (const f of audio) {
      const tid = existingTab(f);
      if (tid === null) continue;
      const name = f.file.name.toLowerCase();
      const pad = pads.find((p) => p.tabId === tid && p.originalName.toLowerCase() === name);
      if (pad) dupOf.set(f, pad);
    }
    let todo = audio;
    let replace = false;
    if (dupOf.size) {
      checking = true;
      const tabTitle = (id: number) => tabs.find((t) => t.id === id)?.title ?? '';
      const choice = await prompt!.ask([...dupOf].map(([f, p]) => `${tabTitle(p.tabId)}/${f.file.name}`), audio.length);
      checking = false;
      if (choice === 'cancel') return;
      if (choice === 'skip') todo = audio.filter((f) => !dupOf.has(f));
      else replace = true;
    }
    const dupSkipped = audio.length - todo.length;
    if (todo.length === 0) {
      addToast(`Nothing new to add (${dupSkipped} already on the board)`, 'success');
      return;
    }
    // Resolve every destination tab before uploading anything.
    const tabFor = new Map<string | null, number>();
    const created: string[] = [];
    try {
      // First spelling wins when folders differ only by case.
      const names = new Map<string | null, string | null>();
      for (const f of todo) if (!names.has(keyOf(f))) names.set(keyOf(f), folderOf(f));
      for (const [key, name] of names) {
        if (name === null) {
          let id = activeTabId;
          if (id === null) {
            id = (await dj.sfx.tabs.create('Effects')).id;
            created.push('Effects');
          }
          tabFor.set(null, id);
          continue;
        }
        const have = tabs.find((t) => t.title.trim().toLowerCase() === key);
        if (have) tabFor.set(key, have.id);
        else {
          tabFor.set(key, (await dj.sfx.tabs.create(name)).id);
          created.push(name);
        }
      }
    } catch (e) {
      addToast(`Couldn't create a tab: ${(e as Error).message}`, 'error');
      load();
      return;
    }
    uploadTotal = todo.length;
    uploadDone = 0;
    const failures: string[] = [];
    let next = 0;
    const worker = async () => {
      while (next < todo.length) {
        const f = todo[next++];
        try {
          await dj.sfx.upload(tabFor.get(keyOf(f))!, f.file, { replace: replace ? dupOf.get(f)?.id : undefined });
        } catch (e) {
          failures.push((e as Error).message);
        }
        uploadDone++;
      }
    };
    await Promise.all([worker(), worker()]);
    const ok = todo.length - failures.length;
    let extra = skipped ? `, ${skipped} not audio` : '';
    if (dupSkipped) extra += `, ${dupSkipped} skipped (already on the board)`;
    if (replace) extra += `, ${dupOf.size} replaced`;
    const tabsNote = created.length ? ` (new tab${created.length === 1 ? '' : 's'}: ${created.join(', ')})` : '';
    if (failures.length) addToast(`Added ${ok}, ${failures.length} failed: ${failures[0]}${extra}`, 'error');
    else addToast(`Added ${ok} sound${ok === 1 ? '' : 's'}${tabsNote}${extra}`, 'success');
    uploadTotal = uploadDone = 0;
    // Show where they went: the first folder's tab, or the open one.
    const first = tabFor.get(keyOf(todo[0]));
    await load();
    if (first !== undefined && first !== activeTabId) selectTab(first);
  }

  function onPick(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    // webkitRelativePath is set for a folder pick ("SFX/Combat/hit.wav").
    const files = fromFileList(input.files);
    input.value = '';
    addFiles(files);
  }
</script>

<section class="sb" class:big aria-label="Soundboard">
  <header>
    <h2 class="section-title">Soundboard</h2>
    <div class="gain">
      <span class="tiny subtle">Volume</span>
      <Fader value={st?.sfxGain ?? 1} cmd="mix.sfxGain" args={(v) => ({ value: v })} label="Effects volume" disabled={!live} />
    </div>
    <div class="tools">
      <button class="btn btn-sm" onclick={stopAll} disabled={!live || !st?.sfx?.length}
        title="Stop every effect">&#9632; Stop{st?.sfx?.length ? ` (${st.sfx.length})` : ''}</button>
      <button class="btn btn-sm" class:btn-primary={editMode} onclick={() => (editMode = !editMode)} aria-pressed={editMode}>
        {editMode ? 'Done' : 'Edit'}
      </button>
      <button class="btn btn-sm" onclick={() => fileInput?.click()} disabled={uploadTotal > 0} title="Upload sound effects into this tab">
        {uploadTotal > 0 ? `${uploadDone}/${uploadTotal}` : '+ Add'}
      </button>
      <button class="btn btn-sm" onclick={() => folderInput?.click()} disabled={uploadTotal > 0}
        title="Upload a folder of sound effects: each folder becomes a tab">+ Folder</button>
      <input bind:this={fileInput} type="file" multiple accept={AUDIO_EXTS.map((e) => '.' + e).join(',')} onchange={onPick} hidden />
      <input bind:this={folderInput} type="file" webkitdirectory onchange={onPick} hidden />
    </div>
  </header>

  <!-- Effects on every pad (the SFX bus): same controls as a deck's. -->
  {#if st?.fx}
    <div class="sbfx"><FxSlot {st} {live} presets={fxPresets} target="sfx" onedit={onfxedit} /></div>
  {/if}

  <!-- Search and tabs share a row when there's room (wraps when narrow), so
       the pads start higher on short screens such as landscape tablets. -->
  <div class="nav">
  {#if pads.length > 0}
    <div class="search">
      <input class="input" type="search" bind:this={searchEl} bind:value={query} onkeydown={searchKey}
        placeholder="Search sounds  ( / )" aria-label="Search sound effects in every tab" />
    </div>
  {/if}

  <div class="tabstrip" role="tablist" aria-label="Soundboard tabs" class:dim={searching}>
    {#each tabs as t (t.id)}
      <button
        role="tab"
        class="tab"
        class:active={t.id === activeTabId && !searching}
        class:droptarget={dropTab === t.id}
        aria-selected={t.id === activeTabId}
        onclick={() => { query = ''; selectTab(t.id); }}
        ondragover={(e) => { if (dragId !== null) { e.preventDefault(); dropTab = t.id; } }}
        ondragleave={() => (dropTab = null)}
        ondrop={(e) => onTabDrop(e, t.id)}
      >
        {t.title} <span class="count">{padCount(t.id)}</span>
      </button>
    {/each}
    {#if editMode}
      {#if addingTab}
        <form class="addtab" onsubmit={(e) => { e.preventDefault(); addTab(); }}>
          <input class="input" bind:value={newTabTitle} placeholder="Tab name" aria-label="New tab name" />
          <button class="btn btn-sm" type="submit" disabled={!newTabTitle.trim()}>Add</button>
          <button class="btn-ghost btn-sm" type="button" onclick={() => (addingTab = false)}>Cancel</button>
        </form>
      {:else}
        <button class="tab add" onclick={() => (addingTab = true)}>+ Tab</button>
      {/if}
    {/if}
  </div>
  </div>

  {#if editMode && activeTab && !searching}
    <div class="tab-edit">
      <input class="input" bind:value={tabTitleEdit} onchange={renameTab} aria-label="Tab name" />
      <button class="icon-btn" onclick={() => moveTab(-1)} disabled={tabs[0]?.id === activeTabId} aria-label="Move tab left">&#9664;</button>
      <button class="icon-btn" onclick={() => moveTab(1)} disabled={tabs[tabs.length - 1]?.id === activeTabId} aria-label="Move tab right">&#9654;</button>
      <button class="btn btn-sm" onclick={previewGroups}
        title="Make one pad per sound from pads whose names differ only by a number (hiccup 01, hiccup 02...)">Group variations</button>
      <button class="btn btn-sm" class:btn-danger={confirmTabDelete} onclick={deleteTab}>
        {confirmTabDelete ? `Delete tab and its ${padCount(activeTab.id)} sounds?` : 'Delete tab'}
      </button>
    </div>
  {/if}

  <div class="board">
    {#if loaded && tabs.length === 0}
      <div class="empty">
        <p>No sound effects yet.</p>
        <p class="subtle small">Press + Add or + Folder, or drop files or folders here. Each folder becomes a tab.</p>
      </div>
    {:else}
      {#if searching}
        <p class="tiny subtle results">
          {results.length ? `${results.length} match${results.length === 1 ? '' : 'es'} in all tabs · Enter plays the first · Esc clears` : 'No sounds match'}
        </p>
      {/if}
      <div class="grid" class:editing={editMode}>
        {#each shown as p, i (p.id)}
          {@const play = playing.get(p.id)}
          <div
            class="pad-wrap"
            class:dragging={dragId === p.id}
            class:dropbefore={dropBefore === p.id && dragId !== p.id}
            draggable={editMode && !searching}
            ondragstart={(e) => onPadDragStart(e, p)}
            ondragover={(e) => onPadDragOver(e, p.id)}
            ondrop={(e) => onPadDrop(e, p.id)}
            ondragend={endDrag}
            role="listitem"
          >
            <button
              class="pad"
              class:playing={!!play}
              class:hasimg={!!p.image}
              style:--pad-color={padColor(p)}
              style:background-image={p.image ? `url(${dj.sfx.imageUrl(p.image)})` : undefined}
              onclick={() => tap(p)}
              oncontextmenu={(e) => { e.preventDefault(); openEditor(p); }}
              disabled={!editMode && (!connected || !live)}
              aria-label={editMode ? `Edit ${p.label}` : `${play ? 'Restart' : 'Play'} ${p.label}${takeCount(p) > 1 ? `, one of ${takeCount(p)} variations` : ''}`}
              title={editMode ? 'Edit' : !connected ? 'The bot is not in a voice channel' : 'Right-click to customise'}
            >
              <span class="pad-label">{p.label}</span>
              <span class="pad-meta">
                {#if searching && p.tabId !== activeTabId}<span class="pad-tab">{tabTitle(p.tabId)} · </span>{/if}
                {#if takeCount(p) > 1}
                  <span class="takes" title="{takeCount(p)} variations, {p.variantMode === 'cycle' ? 'played in turn' : 'one picked at random'} per tap">
                    {#if p.variantMode === 'cycle'}
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M17 1l4 4-4 4M3 11V9a4 4 0 0 1 4-4h14M7 23l-4-4 4-4M21 13v2a4 4 0 0 1-4 4H3" /></svg>
                    {:else}
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 3h5v5M4 20 21 3M21 16v5h-5M15 15l6 6M4 4l5 5" /></svg>
                    {/if}{takeCount(p)}
                  </span>
                {/if}
                {#if play && play.durationMs >= LONG_MS}{fmtMs(elapsedMs(p.id))} / {fmtMs(play.durationMs)}
                {:else if !play && takeCount(p) === 1 && p.durationMs >= LONG_MS}{fmtMs(p.durationMs)}{/if}
              </span>
              {#if play}
                {#key play.instance}<span class="bar" style:width="{progress(p.id) * 100}%"></span>{/key}
              {/if}
            </button>
            {#if editMode && !searching}
              <div class="pad-move">
                <button class="icon-btn" onclick={() => movePad(i, -1)} disabled={i === 0} aria-label="Move {p.label} earlier">&#9664;</button>
                <button class="icon-btn" onclick={() => movePad(i, 1)} disabled={i === tabPads.length - 1} aria-label="Move {p.label} later">&#9654;</button>
              </div>
            {/if}
          </div>
        {/each}
        {#if editMode && !searching}
          <button
            class="pad add-pad"
            class:dropbefore={dropBefore === -1}
            onclick={() => fileInput?.click()}
            ondragover={(e) => onPadDragOver(e, -1)}
            ondrop={(e) => onPadDrop(e, -1)}
          >
            <span class="plus">+</span>
            <span>Add sound</span>
          </button>
        {/if}
      </div>
      {#if editMode}
        <p class="tiny subtle hint">Editing: taps open a pad's settings and don't play. Drag pads to reorder, or onto a tab to move them. Group variations turns numbered takes into one pad.</p>
      {/if}
    {/if}
  </div>
</section>

<PadEditor bind:open={editorOpen} pad={editingPad} {tabs} onchanged={load}
  variants={editingPad ? (variantsOf.get(editingPad.id) ?? []) : []}
  others={editingPad ? tiles.filter((t) => t.tabId === editingPad!.tabId && t.id !== editingPad!.id) : []} />

<Modal bind:open={groupOpen} title="Group variations" width="460px">
  {#if groupPlan}
    {#if groupPlan.groups.length === 0}
      <p>No pads in {activeTab?.title ?? 'this tab'} differ only by a number, so there's nothing to group.</p>
    {:else}
      <p>{groupPlan.tilesBefore} pads become {groupPlan.tilesAfter}. Each group plays one of its sounds per tap, picked at random (changeable per pad).</p>
      <ul class="plan">
        {#each groupPlan.groups as g (g.name)}<li><strong>{g.name}</strong> <span class="subtle">{g.count} sounds</span></li>{/each}
      </ul>
      <p class="tiny subtle">Each group takes the shared name. Ungroup from a pad's settings to split one again.</p>
    {/if}
  {/if}
  {#snippet footer()}
    <span class="spacer"></span>
    <button class="btn" onclick={() => (groupOpen = false)}>Cancel</button>
    {#if groupPlan?.groups.length}
      <button class="btn-primary" onclick={applyGroups} disabled={grouping}>{grouping ? 'Grouping…' : 'Group'}</button>
    {/if}
  {/snippet}
</Modal>
<ConflictPrompt bind:this={prompt} />

<style>
  .sb { --pad-neutral: #6b7484; display: flex; flex-direction: column; gap: 10px; min-height: 0; height: 100%; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .tools { display: flex; gap: 6px; flex-wrap: wrap; }
  .gain { display: flex; align-items: center; gap: 8px; flex: 1 1 160px; min-width: 140px; max-width: 320px; }
  .gain .tiny { white-space: nowrap; }
  .gain :global(.fader) { flex: 1; }
  .tabstrip { display: flex; gap: 6px; overflow-x: auto; align-items: center; padding-bottom: 2px; scrollbar-width: thin; flex-shrink: 0; }
  .tab {
    min-height: 40px; padding: 0 14px; border-radius: var(--radius); font-weight: 600; font-size: 13px; white-space: nowrap;
    background: var(--surface-raised); border: 1px solid var(--border-strong); color: var(--text-2);
  }
  .tab.active { color: var(--text); border-color: var(--primary-line); background: var(--primary-soft); }
  .tab.droptarget { outline: 2px dashed var(--accent); outline-offset: 2px; }
  .tab .count { color: var(--text-3); font-weight: 500; margin-left: 4px; }
  .tab.add { background: none; border-style: dashed; color: var(--text-2); }
  .addtab { display: flex; gap: 6px; align-items: center; }
  .addtab .input { width: 140px; }
  .tab-edit { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .tab-edit .input { width: 160px; }
  .tab-edit .icon-btn { width: 40px; height: 40px; border: 1px solid var(--border-strong); border-radius: var(--radius); }
  .board { flex: 1; min-height: 0; overflow-y: auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 10px; }
  .big .grid { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
  .pad-wrap { position: relative; }
  .pad-wrap.dragging { opacity: 0.4; }
  .pad-wrap.dropbefore::before, .add-pad.dropbefore::before {
    content: ''; position: absolute; left: -5px; top: 6px; bottom: 6px; width: 3px; border-radius: 2px; background: var(--accent);
  }
  .pad {
    --pad-color: var(--accent);
    position: relative; overflow: hidden; width: 100%; min-height: 96px; padding: 10px; text-align: left;
    display: flex; flex-direction: column; justify-content: flex-end; gap: 2px;
    border-radius: var(--radius-lg); border: 1px solid color-mix(in srgb, var(--pad-color) 45%, var(--border-strong));
    background-color: var(--surface);
    /* Overridden by the inline image on pads that have one. */
    background-image: linear-gradient(160deg, color-mix(in srgb, var(--pad-color) 42%, transparent), color-mix(in srgb, var(--pad-color) 12%, transparent));
    background-size: cover; background-position: center;
    color: var(--text); transition: transform 0.06s, box-shadow 0.15s;
  }
  .big .pad { min-height: 92px; padding: 12px; }
  /* Darken the bottom of image pads so the label stays readable. */
  .pad.hasimg::after { content: ''; position: absolute; inset: 0; background: linear-gradient(to top, rgba(0, 0, 0, 0.75), rgba(0, 0, 0, 0.05) 60%); }
  .pad > * { position: relative; z-index: 1; }
  .pad:active:not(:disabled) { transform: scale(0.97); }
  .pad:disabled { opacity: 0.5; cursor: not-allowed; }
  .pad.playing { border-color: var(--pad-color); box-shadow: 0 0 0 2px var(--pad-color), 0 4px 18px color-mix(in srgb, var(--pad-color) 30%, transparent); animation: pulse 1.2s ease-in-out infinite; }
  @keyframes pulse { 50% { box-shadow: 0 0 0 2px var(--pad-color), 0 4px 26px color-mix(in srgb, var(--pad-color) 50%, transparent); } }
  @media (prefers-reduced-motion: reduce) { .pad.playing { animation: none; } }
  .grid.editing .pad { border-style: dashed; }
  .pad-label { font-size: 14px; font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .big .pad-label { font-size: 16px; }
  .pad-meta { font-size: 11px; color: var(--text-2); font-variant-numeric: tabular-nums; }
  .pad.hasimg .pad-meta { color: rgba(255, 255, 255, 0.8); }
  .pad.hasimg { color: #fff; }
  .pad.hasimg .pad-label { text-shadow: 0 1px 3px rgba(0, 0, 0, 0.8); }
  .sbfx { padding: 4px 0 2px; border-bottom: 1px solid var(--border-color); }
  .sbfx :global(.pick) { flex-basis: 118px; min-width: 90px; }
  .sbfx :global(.lbl) { display: none; } /* narrow pane: the fader's tooltip says Wet */
  .sbfx :global(.wet) { min-width: 90px; }
  .bar { position: absolute !important; left: 0; bottom: 0; height: 4px; background: var(--pad-color); transition: width 0.1s linear; }
  .pad-move { position: absolute; top: 6px; right: 6px; display: flex; gap: 4px; z-index: 2; }
  .pad-move .icon-btn { width: 36px; height: 36px; background: var(--surface-raised); border: 1px solid var(--border-strong); border-radius: var(--radius); }
  .add-pad {
    background: none; border: 1px dashed var(--border-strong); color: var(--text-2);
    align-items: center; justify-content: center; text-align: center;
  }
  .add-pad .plus { font-size: 22px; color: var(--text-2); }
  .hint { margin: 10px 0 0; }
  .nav { display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center; flex-shrink: 0; }
  .search { flex: 1 1 180px; max-width: 320px; min-width: 0; }
  .search .input { width: 100%; min-height: 40px; }
  /* min-width 0 lets the tabs scroll sideways instead of forcing a wrap;
     the basis decides when they drop under the search box. */
  .nav .tabstrip { flex: 999 1 180px; min-width: 0; }
  .tabstrip.dim { opacity: 0.55; }
  .results { margin: 0 0 8px; }
  .pad-tab { font-weight: 700; }
  .takes { display: inline-flex; align-items: center; gap: 3px; margin-right: 6px; font-weight: 700; }
  .takes svg { width: 12px; height: 12px; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
  .plan { list-style: none; margin: 8px 0; padding: 0; max-height: 260px; overflow-y: auto; columns: 2; column-gap: 16px; }
  .plan li { padding: 3px 0; break-inside: avoid; }
  .spacer { flex: 1; }
  .empty { padding: 24px 10px; text-align: center; }
  .empty p { margin: 4px 0; }
</style>
