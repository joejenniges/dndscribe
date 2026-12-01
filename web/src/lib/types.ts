export interface Campaign {
  id: number;
  name: string;
  description: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface Session {
  id: number;
  startedAt: string;
  endedAt: string | null;
  channelName: string | null;
  campaignId: number;
}

export interface TranscriptionLine {
  id: number;
  timestamp: string;
  discordUsername: string;
  nickname: string | null;
  text: string;
  audioFilenames: string[];
  rms?: number | null;
  confidence?: number | null;
  durationMs?: number | null;
  // Diarization (shared-mic): auto label ("S1") and assigned display name.
  speakerId?: number | null;
  speakerLabel?: string | null;
  speakerName?: string | null;
}

// Partial is a provisional live hypothesis from the streaming engine. It is
// ephemeral (never persisted) and is superseded by a committed TranscriptionLine
// when the utterance finalizes.
export interface Partial {
  userId: string;
  discordUsername: string;
  nickname: string | null;
  text: string;
  // Diarization label (display name once assigned); "" until identified.
  speakerLabel?: string;
}

export interface VoiceChannel {
  id: string;
  name: string;
  members: string[];
}

export interface VoiceMember {
  id: string;
  username: string;
  characterName: string | null;
}

export interface BotStatus {
  recording: boolean;
  /** Recording, but transcription is paused. */
  paused?: boolean;
  /** In a voice channel for the DJ only, not recording. */
  musicOnly?: boolean;
  channelName: string | null;
  channelId?: string | null;
  campaignId: number | null;
}

export interface IgnoredUser {
  discordUserId: string;
  discordUsername: string;
  ignoredAt: string;
}

export interface NicknamePreset {
  id: number;
  discordUserId: string;
  label: string;
  position: number;
  categoryId: number | null;
  campaignId: number;
}

export interface NicknameCategory {
  id: number;
  discordUserId: string;
  name: string;
  position: number;
  campaignId: number;
}

export interface SessionPreview {
  first: TranscriptionLine[];
  last: TranscriptionLine[];
}

export interface SearchResult extends TranscriptionLine {
  sessionId: number;
}

// ---- DJ ----

export interface DjTrack {
  id: number;
  path: string;
  title: string;
  artist: string;
  durationMs: number;
  missing: boolean;
}

export interface DjScene {
  id: number;
  name: string;
  /** Music-folder-relative folder paths; each includes its sub-folders. */
  folders: string[];
  color: string;
  volume: number;
  shuffle: boolean;
  loop: boolean;
  fadeSeconds: number | null;
  position: number;
  /** Background image key, served at /api/dj/sfx/images/{key}; null = none. */
  image: string | null;
}

export interface SfxTab {
  id: number;
  title: string;
  position: number;
}

export interface SfxPad {
  id: number;
  tabId: number;
  label: string;
  originalName: string;
  durationMs: number;
  color: string;
  /** Image key, served at /api/dj/sfx/images/{key}; null = no image. */
  image: string | null;
  /** 0..1 */
  gain: number;
  position: number;
  /** Set on a variation: the pad (group leader) whose tile plays it. */
  variantOf: number | null;
  /** On a leader: how a tap picks one of the group's sounds. */
  variantMode: 'random' | 'cycle';
}

export interface SfxGroupPlan {
  groups: { name: string; count: number }[];
  tilesBefore: number;
  tilesAfter: number;
}

export interface DjSfxPlaying {
  padId: number;
  /** Changes on every retrigger of the pad. */
  instance: number;
  label: string;
  positionMs: number;
  durationMs: number;
}

export interface DjTrackInfo {
  id: number;
  title: string;
  artist: string;
  durationMs: number;
  /** Music-dir-relative path (absent for non-library items). */
  path?: string;
}

export interface DjDeck {
  track: DjTrackInfo | null;
  playing: boolean;
  /** The track played to its end (Play starts it again). */
  ended: boolean;
  positionMs: number;
  gain: number;
  loading: boolean;
  /** Loaded by Auto DJ or a scene rather than by hand. */
  auto: boolean;
  error?: string;
  /** The loaded track's hotcues and goto triggers (v4). */
  hotcues: DjHotcue[];
  gotos: DjGoto[];
  lastJump?: DjCueJump;
}

/** One of a track's eight hotcue slots. */
export interface DjHotcue {
  slot: number;
  positionMs: number;
  label: string;
  color: string;
}

/** A goto trigger: crossing positionMs while armed jumps to targetSlot. */
export interface DjGoto {
  id: number;
  positionMs: number;
  targetSlot: number;
  enabled: boolean;
  label: string;
  /** Why it can't fire, e.g. "target missing" (state only). */
  problem?: string;
}

export interface DjCueJump {
  kind: 'hotcue' | 'goto';
  slot: number;
  gotoId?: number;
  fromMs: number;
  toMs: number;
  at: number;
  seamless: boolean;
}

export interface DjTrackCues {
  trackId: number;
  hotcues: DjHotcue[];
  gotos: DjGoto[];
}

export type DjAnalysisStatus = 'none' | 'pending' | 'running' | 'ready' | 'unavailable' | 'failed';

/** Beat analysis for one track. */
export interface DjAnalysis {
  trackId: number;
  status: DjAnalysisStatus;
  source: 'auto' | 'manual' | 'none';
  bpm: number | null;
  confidence: number | null;
  /** Absolute beat positions, ms. */
  beats: number[];
  error: string;
  current: boolean;
  /** Confident (or hand-made) enough to draw and snap to. */
  usable: boolean;
  confidenceThreshold: number;
}

export interface DjGridEdit {
  op: 'half' | 'double' | 'shift' | 'grid' | 'off';
  phase?: number;
  shiftMs?: number;
  bpm?: number;
  firstBeatMs?: number;
}

/** An automated crossfader move; clients animate it locally. */
export interface DjTransition {
  kind: 'scene' | 'auto' | 'next' | 'track' | 'manual';
  toDeck: 0 | 1;
  from: number;
  to: number;
  startedAt: number;
  durationMs: number;
}

export interface DjQueueItem extends DjTrackInfo {
  qid: number;
}

export interface DjHistoryItem extends DjTrackInfo {
  playedAt: number;
}

/** Full DJ snapshot from the server (dj_state). See docs/dj.md. */
export interface DjState {
  rev: number;
  /** Server clock (unix ms) when positions were sampled. */
  at: number;
  connected: boolean;
  decks: [DjDeck, DjDeck];
  /** Deck the audience mainly hears, -1 = none. */
  onAir: number;
  crossfader: number;
  transition: DjTransition | null;
  autoDJ: boolean;
  /** Master volume, 0..1. */
  volume: number;
  fadeSeconds: number;
  sceneId: number | null;
  folder: string | null;
  /** What filled the queue (scene or folder name). */
  sourceName: string;
  queue: DjQueueItem[];
  queueTotal: number;
  loop: boolean;
  shuffle: boolean;
  history: DjHistoryItem[];
  error?: string;
  /** Sound effects playing now (soundboard). */
  sfx: DjSfxPlaying[];
  /** Soundboard bus gain, 0..1. */
  sfxGain: number;
  /** Effects per target: deckA, deckB, music, sfx (in that order). */
  fx: FxTargetState[];
  /** Deck FX sync: a change to either deck's effects applies to both. */
  fxLink: boolean;

  // Single-transport view for older UI.
  playing: boolean;
  paused: boolean;
  programName: string;
  track: DjTrackInfo | null;
  positionMs: number;
  upNext: DjTrackInfo[];

  /** Client clock when this state arrived; used to extrapolate positions. */
  receivedAt?: number;
}

// ---- Effects (v5, internal/dj/fx.go) ----

export type FxTarget = 'deckA' | 'deckB' | 'music' | 'sfx';
export type FxBandType = 'lowshelf' | 'peaking' | 'highshelf';

export interface FxBand {
  type: FxBandType;
  hz: number;
  gainDb: number;
  q: number;
}

export interface FxFilter {
  enabled: boolean;
  hz: number;
  /** dB per octave. */
  slope: 12 | 24;
}

export interface FxParams {
  schemaVersion: number;
  eq: { enabled: boolean; bands: FxBand[] };
  highPass: FxFilter;
  lowPass: FxFilter;
  reverb: {
    enabled: boolean;
    roomSize: number;
    /** RT60: time for the tail to fall 60 dB. */
    decayMs: number;
    preDelayMs: number;
    damping: number;
    /** Reverb mix at full strength, 0..1. */
    wet: number;
  };
  /** Make-up gain. */
  outputDb: number;
}

/** A target's strength moving on/off over the crossfade time. */
export interface FxFade {
  from: number;
  to: number;
  /** Server unix ms. */
  startedAt: number;
  durationMs: number;
}

export interface FxTargetState {
  target: FxTarget;
  presetId: number | null;
  presetName: string;
  /** The switch (where a fade is heading). */
  enabled: boolean;
  /** Strength setting 0..1 (scales the whole preset; 0 = clean): what
   *  switching on fades up to. */
  wet: number;
  /** Strength applied now (0 when off). */
  mix: number;
  /** On/off fade in progress. */
  fade: FxFade | null;
  params: FxParams;
  /** Params differ from the preset's saved ones. */
  modified: boolean;
  error?: string;
}

export interface FxPreset {
  id: number;
  name: string;
  builtin: boolean;
  slug?: string;
  params: FxParams;
  position: number;
}

export interface DjMeters {
  decks: [number, number];
  master: number;
}

export interface PresenceClient {
  device: string;
  page: string;
}

export interface DjSettings {
  fadeSeconds: number;
  /** Show the pretend voice channel for testing without Discord. */
  testChannel: boolean;
}

export interface DjWaveform {
  binsPerSecond: number;
  /** Two bytes per bin: peak, then RMS, each 0..255 of the track's loudest peak. */
  data: Uint8Array;
}

export interface ConnectUrl {
  label: string;
  url: string;
}
