// Runs on the audio thread: groups the mic's 128-sample blocks into 20 ms frames
// (320 samples at 16 kHz) and hands them to the main thread for speech detection.
class FrameCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(320);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) {
        this.frame[this.n++] = ch[i];
        if (this.n === this.frame.length) {
          this.port.postMessage(this.frame, [this.frame.buffer]);
          this.frame = new Float32Array(320);
          this.n = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('frame-capture', FrameCapture);
