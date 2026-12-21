// Audio in and out: speech segmentation on my mic (energy-based, no model download) and a
// playback queue for translated speech that ducks the other person's original voice.
import { VAD } from './config.js';

const FRAME_MS = 20; // capture-worklet.js posts 320-sample frames at 16 kHz

export class SpeechCapture extends EventTarget {
  constructor(track) {
    super();
    this.track = track.clone(); // own clone: gating never mutes the call itself
    this.gated = false;
    this.ctx = null;
    this._reset();
    this.floor = -55; // running noise floor, dBFS
  }

  _reset() {
    this.inSpeech = false;
    this.frames = [];
    this.voiced = 0;
    this.silent = 0;
    this.run = 0;
    this.pre = [];
  }

  async start() {
    this.ctx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' });
    await this.ctx.audioWorklet.addModule(new URL('./capture-worklet.js', import.meta.url));
    const src = this.ctx.createMediaStreamSource(new MediaStream([this.track]));
    const node = new AudioWorkletNode(this.ctx, 'frame-capture', { numberOfInputs: 1, numberOfOutputs: 0 });
    node.port.onmessage = (e) => this._frame(e.data);
    src.connect(node);
    if (this.ctx.state !== 'running') await this.ctx.resume();
  }

  _frame(f) {
    if (this.gated) return;
    let sum = 0;
    for (let i = 0; i < f.length; i++) sum += f[i] * f[i];
    const db = 10 * Math.log10(sum / f.length + 1e-10);
    // Noise floor follows quiet frames quickly and loud ones very slowly.
    if (!this.inSpeech) this.floor = db < this.floor ? 0.8 * this.floor + 0.2 * db : 0.998 * this.floor + 0.002 * db;
    const loud = db > Math.max(this.floor + VAD.marginDb, VAD.minDb);

    if (!this.inSpeech) {
      this.pre.push(f);
      if (this.pre.length > VAD.preRollMs / FRAME_MS) this.pre.shift();
      this.run = loud ? this.run + 1 : 0;
      if (this.run >= VAD.startMs / FRAME_MS) {
        this.inSpeech = true;
        this.frames = this.pre.slice();
        this.pre = [];
        this.voiced = this.run;
        this.silent = 0;
        this._t0 = performance.now();
        this.dispatchEvent(new Event('speechstart'));
      }
      return;
    }
    this.frames.push(f);
    if (loud) {
      this.voiced++;
      this.silent = 0;
    } else {
      this.silent++;
    }
    const tooLong = this.frames.length * FRAME_MS >= VAD.maxSegmentMs;
    if (this.silent * FRAME_MS >= VAD.endSilenceMs || tooLong) this._emit(tooLong);
  }

  _emit(continuing) {
    const keep = this.frames.length - Math.max(0, this.silent - VAD.tailMs / FRAME_MS);
    const frames = this.frames.slice(0, keep);
    const voicedMs = this.voiced * FRAME_MS;
    if (continuing) {
      this.frames = [];
      this.voiced = 0;
      this.silent = 0;
    } else this._reset();
    if (voicedMs < VAD.minSpeechMs) {
      if (!continuing) this.dispatchEvent(new Event('misfire'));
      return;
    }
    const audio = new Float32Array(frames.length * 320);
    frames.forEach((fr, i) => audio.set(fr, i * 320));
    this.dispatchEvent(new CustomEvent('segment', { detail: { audio, endedAt: performance.now() } }));
  }

  // While translated speech plays through speakers, ignore the mic so the app never
  // translates its own output (not needed with headphones).
  setGated(on) {
    if (this.gated === on) return;
    this.gated = on;
    this._reset(); // drop any half-captured segment
  }

  setMuted(muted) {
    this.track.enabled = !muted;
  }

  destroy() {
    this.ctx?.close();
    this.track.stop();
  }
}

export class Playback extends EventTarget {
  constructor() {
    super();
    this.ctx = new AudioContext({ latencyHint: 'interactive' });
    this.out = this.ctx.createGain();
    this.out.connect(this.ctx.destination);
    this.remoteEl = null;
    this.originalLevel = 0.25; // how loud the untranslated voice is under the translation
    this.duckLevel = 0.06;
    this.queue = [];
    this.playing = false;
    this.cursor = 0;
  }

  async resume() {
    if (this.ctx.state !== 'running') await this.ctx.resume();
  }

  // The original voice plays through the <video> element (not Web Audio) so the
  // browser's echo canceller can see it and keep it out of my microphone.
  attachRemote(mediaEl) {
    this.remoteEl = mediaEl;
    this._applyGain();
  }

  setOriginalLevel(v) {
    this.originalLevel = v;
    this._applyGain();
  }

  _applyGain() {
    if (!this.remoteEl) return;
    const target = this.playing ? Math.min(this.duckLevel, this.originalLevel) : this.originalLevel;
    cancelAnimationFrame(this._fade);
    const step = () => {
      const v = this.remoteEl.volume;
      const next = Math.abs(target - v) < 0.02 ? target : v + (target - v) * 0.35;
      this.remoteEl.volume = next;
      if (next !== target) this._fade = requestAnimationFrame(step);
    };
    step();
  }

  _setPlaying(on) {
    if (this.playing === on) return;
    this.playing = on;
    this._applyGain();
    this.dispatchEvent(new CustomEvent('playing', { detail: on }));
  }

  // PCM chunks are scheduled back-to-back on the audio clock: gapless, no timers.
  enqueuePCM(audio, sampleRate, meta = {}) {
    if (!audio.length) return;
    const buf = this.ctx.createBuffer(1, audio.length, sampleRate);
    buf.copyToChannel(audio, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    // If we've fallen behind (backlog > 1.5 s), speed up slightly to catch up.
    const backlog = Math.max(0, this.cursor - this.ctx.currentTime);
    src.playbackRate.value = backlog > 1.5 ? 1.15 : 1.0;
    src.connect(this.out);
    const startAt = Math.max(this.ctx.currentTime + 0.02, this.cursor);
    src.start(startAt);
    this.cursor = startAt + buf.duration / src.playbackRate.value;
    this._setPlaying(true);
    if (meta.onStart) setTimeout(meta.onStart, Math.max(0, (startAt - this.ctx.currentTime) * 1000));
    src.onended = () => {
      if (this.ctx.currentTime >= this.cursor - 0.03) this._release();
    };
  }

  _release() {
    clearTimeout(this._tail);
    // Short tail so the room echo of the last word doesn't re-trigger the mic.
    this._tail = setTimeout(() => {
      if (this.ctx.currentTime >= this.cursor - 0.03) this._setPlaying(false);
    }, 250);
  }

  stopAll() {
    this.cursor = 0;
    this._setPlaying(false);
  }
}
