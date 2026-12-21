// Client for the BridgeCall model server (/ws/infer): speech -> text -> translation, and
// translated text -> voice, streamed back sentence by sentence.
export class ServerInference extends EventTarget {
  constructor() {
    super();
    this.key = '';
    this.pending = new Map();
    this.seq = 0;
    this.ws = null;
    this._ready = null;
  }

  setKey(key) {
    if (key === this.key) return;
    this.key = key;
    this.ws?.close();
    this._ready = null;
  }

  connect() {
    if (this._ready && this.ws?.readyState <= 1) return this._ready;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = (this.ws = new WebSocket(`${proto}://${location.host}/ws/infer`));
    ws.binaryType = 'arraybuffer';
    this._ready = new Promise((resolve, reject) => {
      ws.onopen = () => ws.send(JSON.stringify({ type: 'auth', key: this.key }));
      ws.onmessage = (e) => {
        if (typeof e.data === 'string' && JSON.parse(e.data).type === 'ready') {
          ws.onmessage = (ev) => this._onMessage(ev);
          resolve();
        }
      };
      ws.onerror = () => reject(new Error('Translation server unreachable'));
      ws.onclose = (e) => {
        const err = new Error(e.code === 4401 ? 'Invalid API key' : e.code === 4429 ? 'API key rate limit reached'
          : e.code === 4503 ? 'This server has no models loaded' : 'Translation server disconnected');
        err.code = e.code;
        reject(err);
        for (const p of this.pending.values()) p.reject(err);
        this.pending.clear();
        this._ready = null;
        if (e.code !== 1000) this.dispatchEvent(new CustomEvent('closed', { detail: err }));
      };
    });
    return this._ready;
  }

  _onMessage(e) {
    if (typeof e.data === 'string') {
      const msg = JSON.parse(e.data);
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      msg.error ? p.reject(new Error(msg.error)) : p.resolve(msg);
      return;
    }
    // Voice chunk: uint32 header length | JSON {id, sample_rate, last} | PCM16
    const view = new DataView(e.data);
    const hlen = view.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(e.data, 4, hlen)));
    const pcm = new Int16Array(e.data.slice(4 + hlen));
    const audio = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) audio[i] = pcm[i] / 32768;
    const p = this.pending.get(head.id);
    if (!p) return;
    p.onChunk?.(audio, head.sample_rate);
    if (head.last) {
      this.pending.delete(head.id);
      p.resolve();
    }
  }

  async _request(header, payload, onChunk, timeoutMs = 20000) {
    await this.connect();
    const id = `${++this.seq}`;
    const head = new TextEncoder().encode(JSON.stringify({ ...header, id }));
    const body = new Uint8Array(4 + head.length + (payload ? payload.byteLength : 0));
    new DataView(body.buffer).setUint32(0, head.length, true);
    body.set(head, 4);
    if (payload) body.set(new Uint8Array(payload.buffer), 4 + head.length);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onChunk });
      this.ws.send(body);
      setTimeout(() => this.pending.has(id) && (this.pending.delete(id), reject(new Error('Translation server timeout'))), timeoutMs);
    });
  }

  speechToTranslation(audio, src, tgt) {
    const pcm = new Int16Array(audio.length);
    for (let i = 0; i < audio.length; i++) pcm[i] = Math.max(-32768, Math.min(32767, audio[i] * 32768));
    return this._request({ op: 'asr_mt', src, tgt }, pcm);
  }

  translate(text, src, tgt) {
    return this._request({ op: 'mt', text, src, tgt });
  }

  // Calls onChunk(float32Audio, sampleRate) per sentence as soon as it is synthesized.
  speak(text, lang, onChunk) {
    return this._request({ op: 'tts', text, lang }, null, onChunk);
  }
}
