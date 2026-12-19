// Client for the batched GPU fallback (/ws/infer). Used when this device has no WebGPU,
// or for text translation while a large local model is still downloading.
export class ServerInference {
  constructor() {
    this.pending = new Map();
    this.seq = 0;
    this.ws = null;
    this._ready = null;
  }

  _connect() {
    if (this._ready && this.ws?.readyState <= 1) return this._ready;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = (this.ws = new WebSocket(`${proto}://${location.host}/ws/infer`));
    ws.binaryType = 'arraybuffer';
    this._ready = new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = () => reject(new Error('server inference unavailable'));
    });
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      msg.error ? p.reject(new Error(msg.error)) : p.resolve(msg);
    };
    ws.onclose = () => {
      for (const p of this.pending.values()) p.reject(new Error('server inference disconnected'));
      this.pending.clear();
      this._ready = null;
    };
    return this._ready;
  }

  async _request(header, pcm) {
    await this._connect();
    const id = `${++this.seq}`;
    const head = new TextEncoder().encode(JSON.stringify({ ...header, id }));
    const body = new Uint8Array(4 + head.length + (pcm ? pcm.byteLength : 0));
    new DataView(body.buffer).setUint32(0, head.length, true);
    body.set(head, 4);
    if (pcm) body.set(new Uint8Array(pcm.buffer), 4 + head.length);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(body);
      setTimeout(() => this.pending.has(id) && (this.pending.delete(id), reject(new Error('server inference timeout'))), 15000);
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
}
