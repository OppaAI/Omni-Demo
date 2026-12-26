// Capture one turn at a time and convert the actual AudioContext rate to 24 kHz.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.samples = [];
    this.sum = 0;
    this.weight = 0;
    this.port.onmessage = ({data}) => {
      if (data === 'start') {
        this.samples = [];
        this.sum = this.weight = 0;
        this.recording = true;
      } else if (data === 'stop' && this.recording) {
        this.recording = false;
        if (this.weight) this.samples.push(this.sum / this.weight);
        this.flush();
        this.port.postMessage({type: 'stopped'});
      }
    };
  }
  flush() {
    if (!this.samples.length) return;
    const pcm = new Int16Array(this.samples.length);
    for (let i = 0; i < pcm.length; i++) {
      const s = Math.max(-1, Math.min(1, this.samples[i]));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    this.samples = [];
    this.port.postMessage({type: 'audio', data: pcm.buffer}, [pcm.buffer]);
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!this.recording || !channel) return true;
    // Integrate each input sample over output sample intervals. This also
    // works when the browser does not honour the requested 24 kHz rate.
    const width = 24000 / sampleRate;
    for (const sample of channel) {
      let remaining = width;
      while (remaining > 1e-9) {
        const part = Math.min(remaining, 1 - this.weight);
        this.sum += sample * part;
        this.weight += part;
        remaining -= part;
        if (this.weight >= 1 - 1e-9) {
          this.samples.push(this.sum / this.weight);
          this.sum = this.weight = 0;
          if (this.samples.length >= 960) this.flush();
        }
      }
    }
    return true;
  }
}
registerProcessor('mic-processor', MicProcessor);
