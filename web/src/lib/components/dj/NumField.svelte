<script lang="ts">
  // Number input for a server-owned value: shows the server's value except
  // while focused (an incoming snapshot must not overwrite what's being
  // typed), sends on Enter or blur, Escape restores the server value
  // without sending anything.
  let {
    value,
    label,
    min,
    max,
    step = 1,
    digits = 0,
    unit = '',
    disabled = false,
    onset,
  }: {
    value: number;
    label: string;
    min: number;
    max: number;
    step?: number;
    digits?: number;
    unit?: string;
    disabled?: boolean;
    onset: (v: number) => void;
  } = $props();

  let editing = $state<string | null>(null);
  const shown = $derived(editing ?? value.toFixed(digits));

  function send() {
    if (editing === null) return;
    const v = Number(editing);
    editing = null;
    if (!Number.isFinite(v)) return;
    const c = Math.max(min, Math.min(max, v));
    if (c.toFixed(digits) !== value.toFixed(digits)) onset(c);
  }
</script>

<label class="nf" class:off={disabled}>
  <input type="number" inputmode="decimal" {min} {max} {step} {disabled} aria-label={label} value={shown}
    onfocus={(e) => (editing = (e.currentTarget as HTMLInputElement).value)}
    oninput={(e) => (editing = (e.currentTarget as HTMLInputElement).value)}
    onblur={send}
    onkeydown={(e) => {
      if (e.key === 'Enter') (e.currentTarget as HTMLInputElement).blur();
      else if (e.key === 'Escape') {
        editing = null;
        (e.currentTarget as HTMLInputElement).value = value.toFixed(digits);
        (e.currentTarget as HTMLInputElement).blur();
        e.stopPropagation();
      }
    }} />
  {#if unit}<span class="u">{unit}</span>{/if}
</label>

<style>
  .nf { display: inline-flex; align-items: center; gap: 3px; min-width: 0; }
  input {
    width: 100%; min-width: 0; height: 26px; padding: 0 6px; font-size: 12.5px; font-variant-numeric: tabular-nums;
    background: var(--surface-sunken); border: 1px solid var(--border-color); border-radius: var(--radius-sm); color: var(--text);
    -moz-appearance: textfield; appearance: textfield;
  }
  input::-webkit-outer-spin-button, input::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
  input:focus-visible { outline: 2px solid var(--primary); outline-offset: 1px; }
  .u { font-size: 11px; color: var(--text-3); flex-shrink: 0; }
  .off { opacity: 0.55; }
</style>
