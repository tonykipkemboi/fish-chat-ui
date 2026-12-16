// Integrate variable-width sample windows from Safari's hardware sample rate.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.left = this.ratio;
    this.sum = 0;
    this.index = 0;
    this.buf = new Int16Array(1280);
    this.muted = false;
    this.port.onmessage = ({ data }) => {
      this.muted = data.muted;
      // Clear the partial 80 ms frame at the mute boundary.
      this.buf.fill(0);
      this.sum = 0;
    };
  }
  process(inputs, outputs) {
    // Output buffers start silent even if the disabled track supplies no input.
    const data = this.muted ? outputs[0][0] : inputs[0]?.[0];
    if (!data) return true;
    for (let i = 0; i < data.length; i++) {
      let rem = 1;
      while (rem > 1e-7) {
        const part = Math.min(this.left, rem);
        this.sum += data[i] * part;
        rem -= part;
        this.left -= part;
        if (this.left < 1e-7) {
          this.buf[this.index++] = Math.round(Math.max(-1, Math.min(1, this.sum / this.ratio)) * 32767);
          this.sum = 0;
          this.left = this.ratio;
          if (this.index === this.buf.length) {
            this.port.postMessage(this.buf, [this.buf.buffer]);
            this.buf = new Int16Array(1280);
            this.index = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor('capture', Capture);
