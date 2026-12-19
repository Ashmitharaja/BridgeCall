// Audio in and out: speech segmentation on my mic (Silero VAD) and a playback queue for
// translated speech that ducks the other person's original voice while it plays.
import { VAD_URL, ORT_URL, VAD_OPTIONS, MAX_SEGMENT_MS } from './config.js';

function loadScript(src) {
  return new Promise((resolve, reject) => {
    if (document.querySelector(`script[src="${src}"]`)) return resolve();
    const s = document.createElement('script');
    s.src = src;
    s.crossOrigin = 'anonymous';
    s.onload = resolve;
    s.onerror = () => reject(new Error(`failed to load ${src}`));
    document.head.appendChild(s);
  });
}

export class SpeechCapture extends EventTarget {
  constructor(track) {
    super();
    this.track = track.clone(); // own clone: pausing VAD never mutes the call itself
    this.vad = null;
    this.gated = false;
    this._speechStart = 0;
    this._flushTimer = null;
  }

  async start() {
    await loadScript(`${ORT_URL}ort.wasm.min.js`);
    await loadScript(`${VAD_URL}bundle.min.js`);
    const stream = new MediaStream([this.track]);
    this.vad = await window.vad.MicVAD.new({
      ...VAD_OPTIONS,
      baseAssetPath: VAD_URL,
      onnxWASMBasePath: ORT_URL,
      ortConfig: (ort) => {
        ort.env.wasm.numThreads = 1; // 2 MB model; threads only add startup cost
        ort.env.logLevel = 'error';
      },
      submitUserSpeechOnPause: true,
      getStream: async () => stream,
      pauseStream: async () => {},
      resumeStream: async () => stream,
      onSpeechStart: () => {
        this._speechStart = performance.now();
        this.dispatchEvent(new Event('speechstart'));
      },
      onSpeechRealStart: () => {
        clearTimeout(this._flushTimer);
        // A long monologue would delay everything until the speaker pauses; cut it so
        // translation keeps flowing (pause+start makes the VAD emit what it has).
        this._flushTimer = setTimeout(() => this._forceFlush(), MAX_SEGMENT_MS);
      },
      onVADMisfire: () => this.dispatchEvent(new Event('misfire')),
      onSpeechEnd: (audio) => {
        clearTimeout(this._flushTimer);
        const endedAt = performance.now();
        if (this._dropNext) {
          this._dropNext = false;
          return;
        }
        this.dispatchEvent(new CustomEvent('segment', { detail: { audio, endedAt } }));
      },
    });
    await this.vad.start();
  }

  async _forceFlush() {
    if (!this.vad || this.gated) return;
    await this.vad.pause();
    await this.vad.start();
  }

  // While translated speech plays through speakers, ignore the mic so the app never
  // translates its own output (not needed with headphones).
  async setGated(on) {
    if (!this.vad || this.gated === on) return;
    this.gated = on;
    if (on) {
      this._dropNext = true; // pause() would submit the partial segment; discard it
      await this.vad.pause();
      this._dropNext = false;
    } else {
      await this.vad.start();
    }
  }

  setMuted(muted) {
    this.track.enabled = !muted;
  }

  destroy() {
    clearTimeout(this._flushTimer);
    this.vad?.destroy();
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
      if (this.ctx.currentTime >= this.cursor - 0.03 && !this.speaking) this._release();
    };
  }

  // Platform voice (Chinese). Runs serially after any PCM already scheduled.
  static voiceFor(bcp47) {
    if (typeof speechSynthesis === 'undefined') return null;
    const match = (v) => v.lang.replace('_', '-').toLowerCase().startsWith(bcp47.slice(0, 2).toLowerCase());
    const voices = speechSynthesis.getVoices();
    return voices.find((v) => match(v) && /natural|neural|online|google/i.test(v.name)) || voices.find(match) || null;
  }

  // Returns false when the system has no voice for the language (captions still show).
  speak(text, bcp47, meta = {}) {
    if (!Playback.voiceFor(bcp47)) return false;
    const run = () => {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = bcp47;
      u.voice = Playback.voiceFor(bcp47);
      u.rate = 1.05;
      u.onstart = () => meta.onStart?.();
      const done = () => {
        clearTimeout(watchdog);
        if (!speechSynthesis.pending && !speechSynthesis.speaking) {
          this.speaking = false;
          this._release();
        }
      };
      u.onend = u.onerror = done;
      // Some engines never fire onend; never leave the mic gated because of it.
      const watchdog = setTimeout(() => { this.speaking = false; this._release(); }, 1500 + text.length * 250);
      this.speaking = true;
      this._setPlaying(true);
      speechSynthesis.speak(u);
    };
    const wait = Math.max(0, (this.cursor - this.ctx.currentTime) * 1000);
    wait > 0 ? setTimeout(run, wait) : run();
    return true;
  }

  _release() {
    clearTimeout(this._tail);
    // Short tail so the room echo of the last word doesn't re-trigger the mic.
    this._tail = setTimeout(() => {
      if (this.ctx.currentTime >= this.cursor - 0.03 && !this.speaking) this._setPlaying(false);
    }, 250);
  }

  stopAll() {
    speechSynthesis.cancel();
    this.cursor = 0;
    this.speaking = false;
    this._setPlaying(false);
  }
}
