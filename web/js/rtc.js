// Peer-to-peer call: WebSocket signaling + RTCPeerConnection using the "perfect
// negotiation" pattern (no offer glare), automatic ICE restart, and a low-latency
// unordered data channel for transcripts/translations.

export class Call extends EventTarget {
  constructor({ room, role, lang, name, iceServers }) {
    super();
    Object.assign(this, { room, role, lang, name, iceServers });
    this.polite = false;
    this.peer = null; // {id, role, lang, name}
    this.pc = null;
    this.dc = null;
    this.ws = null;
    this.localStream = null;
    this.closed = false;
    this._makingOffer = false;
    this._ignoreOffer = false;
    this._retry = 0;
    this._pendingCandidates = [];
  }

  emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  async start(localStream) {
    this.localStream = localStream;
    this._connectSignaling();
  }

  _connectSignaling() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = (this.ws = new WebSocket(`${proto}://${location.host}/ws/room/${encodeURIComponent(this.room)}`));
    ws.onopen = () => {
      this._retry = 0;
      ws.send(JSON.stringify({ type: 'join', role: this.role, lang: this.lang, name: this.name }));
      this._pingTimer = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: 'ping', t: performance.now() })), 5000);
    };
    ws.onmessage = (e) => this._onSignal(JSON.parse(e.data));
    ws.onclose = (e) => {
      clearInterval(this._pingTimer);
      if (this.closed) return;
      if (e.code === 4409 || e.code === 4400) {
        this.emit('fatal', { message: e.reason || 'Could not join room' });
        return;
      }
      const delay = Math.min(8000, 500 * 2 ** this._retry++);
      this.emit('status', { text: 'Reconnecting…' });
      setTimeout(() => !this.closed && this._connectSignaling(), delay);
    };
  }

  _send(data) {
    if (this.ws?.readyState === 1) this.ws.send(JSON.stringify({ type: 'signal', data }));
  }

  async _onSignal(msg) {
    switch (msg.type) {
      case 'welcome':
        this.polite = msg.polite;
        if (msg.peers.length) {
          this.peer = msg.peers[0];
          this.emit('peer', this.peer);
          this._createPC(); // newcomer creates the PC; onnegotiationneeded makes the offer
        } else {
          this.emit('status', { text: 'Waiting for the other person to join…' });
        }
        break;
      case 'peer-joined':
        this.peer = msg.peer;
        this.emit('peer', this.peer);
        this._resetPC();
        this._createPC();
        break;
      case 'peer-updated':
        this.peer = msg.peer;
        this.emit('peer', this.peer);
        break;
      case 'peer-left':
        this.peer = null;
        this.emit('peer-left');
        this._resetPC();
        this.emit('status', { text: 'The other person left. Waiting…' });
        break;
      case 'pong':
        this.emit('rtt', { signalingMs: Math.round(performance.now() - msg.t) });
        break;
      case 'signal':
        await this._onRemoteDescriptionOrCandidate(msg.data);
        break;
    }
  }

  _createPC() {
    const pc = (this.pc = new RTCPeerConnection({ iceServers: this.iceServers, bundlePolicy: 'max-bundle' }));
    for (const track of this.localStream.getTracks()) pc.addTrack(track, this.localStream);
    // Voice-only side (camera busy/missing) still receives the other person's video.
    if (!this.localStream.getVideoTracks().length) pc.addTransceiver('video', { direction: 'recvonly' });

    // Pre-negotiated channel (same id on both sides): exists immediately, no extra round trip.
    // Unordered + no retransmits after 2 attempts: a late caption is worse than a lost one.
    this.dc = pc.createDataChannel('captions', { negotiated: true, id: 0, ordered: false, maxRetransmits: 2 });
    this.dc.onopen = () => this.emit('channel-open');
    this.dc.onmessage = (e) => {
      try {
        this.emit('data', JSON.parse(e.data));
      } catch { /* ignore */ }
    };

    pc.ontrack = ({ streams }) => this.emit('remote-stream', streams[0]);
    pc.onicecandidate = ({ candidate }) => candidate && this._send({ candidate });
    pc.onnegotiationneeded = async () => {
      try {
        this._makingOffer = true;
        await pc.setLocalDescription();
        this._send({ description: pc.localDescription });
      } catch (err) {
        console.warn('negotiation failed', err);
      } finally {
        this._makingOffer = false;
      }
    };
    pc.onconnectionstatechange = () => {
      this.emit('state', pc.connectionState);
      if (pc.connectionState === 'connected') this.emit('status', { text: '' });
      if (pc.connectionState === 'failed') pc.restartIce();
    };
    pc.oniceconnectionstatechange = () => {
      if (pc.iceConnectionState === 'disconnected') {
        clearTimeout(this._iceTimer);
        this._iceTimer = setTimeout(() => pc.iceConnectionState === 'disconnected' && pc.restartIce(), 2500);
      }
    };
    this._tuneSenders(pc);
  }

  _tuneSenders(pc) {
    for (const sender of pc.getSenders()) {
      if (sender.track?.kind === 'video') {
        sender.track.contentHint = 'motion';
        const p = sender.getParameters();
        p.degradationPreference = 'maintain-framerate';
        sender.setParameters(p).catch(() => {});
      } else if (sender.track?.kind === 'audio') {
        sender.track.contentHint = 'speech';
      }
    }
  }

  async _onRemoteDescriptionOrCandidate({ description, candidate }) {
    if (!this.pc) this._createPC();
    const pc = this.pc;
    try {
      if (description) {
        const collision = description.type === 'offer' && (this._makingOffer || pc.signalingState !== 'stable');
        this._ignoreOffer = !this.polite && collision;
        if (this._ignoreOffer) return;
        await pc.setRemoteDescription(description);
        for (const c of this._pendingCandidates.splice(0)) await pc.addIceCandidate(c).catch(() => {});
        if (description.type === 'offer') {
          await pc.setLocalDescription();
          this._send({ description: pc.localDescription });
        }
      } else if (candidate) {
        if (!pc.remoteDescription) this._pendingCandidates.push(candidate);
        else await pc.addIceCandidate(candidate).catch((err) => !this._ignoreOffer && console.warn(err));
      }
    } catch (err) {
      console.warn('signal handling failed', err);
    }
  }

  _resetPC() {
    clearTimeout(this._iceTimer);
    this.dc?.close();
    this.pc?.close();
    this.pc = null;
    this.dc = null;
    this._pendingCandidates = [];
  }

  sendData(obj) {
    if (this.dc?.readyState === 'open') {
      this.dc.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  setLang(lang) {
    this.lang = lang;
    this.ws?.readyState === 1 && this.ws.send(JSON.stringify({ type: 'lang', lang }));
  }

  async stats() {
    if (!this.pc) return null;
    const report = await this.pc.getStats();
    let rtt = null;
    report.forEach((s) => {
      if (s.type === 'candidate-pair' && s.nominated && s.currentRoundTripTime != null) rtt = Math.round(s.currentRoundTripTime * 1000);
    });
    return { rttMs: rtt };
  }

  hangup() {
    this.closed = true;
    this._resetPC();
    this.ws?.close();
  }
}
