// Capture one turn at a time and convert the actual AudioContext rate to 24 kHz.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.auto = false;
    this.pre = [];
    this.voiceSamples = 0;
    this.quietSamples = 0;
    this.samples = [];
    this.sum = 0;
    this.weight = 0;
    this.port.onmessage = ({data}) => {
      if (data === 'auto-on') { this.auto = true; this.pre = []; this.voiceSamples = this.quietSamples = 0; }
      else if (data === 'auto-off') { this.auto = false; this.recording = false; this.samples = []; this.pre = []; }
      else if (data === 'start') {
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
    if (!channel || (!this.recording && !this.auto)) return true;
    if (this.auto) {
      let energy = 0;
      for (const x of channel) energy += x * x;
      const loud = Math.sqrt(energy / channel.length) > 0.025;
      if (!this.recording) {
        this.pre.push(...channel);
        if (this.pre.length > sampleRate * 0.3) this.pre.splice(0, this.pre.length - Math.floor(sampleRate * 0.3));
        this.voiceSamples = loud ? this.voiceSamples + channel.length : 0;
        if (this.voiceSamples < sampleRate * 0.12) return true;
        this.recording = true;
        this.samples = []; this.sum = this.weight = 0; this.quietSamples = 0;
        this.port.postMessage({type: 'speech-start'});
        this.convert(this.pre);
        this.pre = [];
        return true;
      }
      this.quietSamples = loud ? 0 : this.quietSamples + channel.length;
      this.convert(channel);
      if (this.quietSamples >= sampleRate * 0.8) {
        this.recording = false;
        if (this.weight) this.samples.push(this.sum / this.weight);
        this.flush();
        this.sum = this.weight = this.voiceSamples = this.quietSamples = 0;
        this.port.postMessage({type: 'stopped'});
      }
      return true;
    }
    this.convert(channel);
    return true;
  }
  convert(channel) {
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
  }
}
registerProcessor('mic-processor', MicProcessor);
