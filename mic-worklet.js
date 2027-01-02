// Capture one turn at a time and convert the actual AudioContext rate to 24 kHz.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.auto = false;
    this.playback = false;
    this.echoTailSamples = 0;
    this.reference = new Float32Array(Math.ceil(sampleRate * 0.35) + 512);
    this.referencePos = 0;
    this.referenceCount = 0;
    this.echoPhase = 0;
    this.echoHoldSamples = 0;
    this.diagnostics = false;
    this.echoFilter = false;
    this.diagSamples = this.diagPeak = this.diagLoud = this.diagSuppressed = 0;
    this.pre = [];
    this.voiceSamples = 0;
    this.quietSamples = 0;
    this.pauseSeconds = 2.5;
    this.samples = [];
    this.sum = 0;
    this.weight = 0;
    this.port.onmessage = ({data}) => {
      if (data && data.type === 'pause-seconds' && Number.isFinite(data.value) && data.value >= 0.5 && data.value <= 10) { this.pauseSeconds = data.value; }
      else if (data === 'diagnostics-on') { this.diagnostics = true; }
      else if (data === 'echo-filter-on') { this.echoFilter = true; }
      else if (data === 'playback-on') {
        this.playback = true;
        this.echoTailSamples = 0;
      } else if (data === 'playback-off') {
        this.playback = false;
        this.echoTailSamples = Math.ceil(sampleRate * 0.5);
      } else if (data === 'auto-on') { this.auto = true; this.pre = []; this.voiceSamples = this.quietSamples = 0; }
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
    const reference = inputs[1] && inputs[1][0];
    for (let i = 0; i < channel.length; i++) {
      this.reference[this.referencePos] = reference ? reference[i] || 0 : 0;
      this.referencePos = (this.referencePos + 1) % this.reference.length;
      this.referenceCount = Math.min(this.reference.length, this.referenceCount + 1);
    }
    if (this.echoTailSamples > 0) this.echoTailSamples = Math.max(0, this.echoTailSamples - channel.length);
    if (this.auto) {
      let energy = 0;
      for (const x of channel) energy += x * x;
      const rms = Math.sqrt(energy / channel.length);
      let loud = rms > 0.025;
      const initiallyLoud = loud;
      // The browser performs AEC. Suppress detector starts that still resemble
      // delayed speaker playback, while retaining independent microphone speech.
      if (this.echoFilter && loud && !this.recording && (this.playback || this.echoTailSamples > 0)) {
        let micEnergy = 0, micPeak = 0;
        for (let i = 0; i < channel.length; i += 4) {
          const power = channel[i] * channel[i];
          micEnergy += power; micPeak = Math.max(micPeak, power);
        }
        let best = 0;
        const maxDelay = Math.min(this.referenceCount - channel.length, Math.floor(sampleRate * 0.3));
        // Spread the full sample-resolution search over four audio blocks to
        // keep the audio thread responsive at native device sample rates.
        for (let delay = this.echoPhase; delay <= maxDelay; delay += 4) {
          let dot = 0, refEnergy = 0, refPeak = 0;
          let base = (this.referencePos - channel.length - delay + this.reference.length) % this.reference.length;
          for (let i = 0; i < channel.length; i += 4) {
            const x = this.reference[(base + i) % this.reference.length];
            const power = x * x;
            dot += channel[i] * x; refEnergy += power; refPeak = Math.max(refPeak, power);
          }
          // A sparse window can produce a perfect correlation from a single
          // sample, even when the microphone contains unrelated speech.
          if (refEnergy > 1e-7 && micEnergy > 1e-7 &&
              refPeak < refEnergy * 0.3 && micPeak < micEnergy * 0.3)
            best = Math.max(best, Math.abs(dot) / Math.sqrt(refEnergy * micEnergy));
          if (best > 0.85) break;
        }
        this.echoPhase = (this.echoPhase + 1) % 4;
        if (best > 0.85) this.echoHoldSamples = Math.ceil(sampleRate * 0.03);
        else this.echoHoldSamples = Math.max(0, this.echoHoldSamples - channel.length);
        if (this.echoHoldSamples > 0) loud = false;
      }
      if (this.diagnostics) {
        this.diagSamples += channel.length;
        this.diagPeak = Math.max(this.diagPeak, rms);
        if (initiallyLoud) this.diagLoud++;
        if (initiallyLoud && !loud) this.diagSuppressed++;
        if (this.diagSamples >= sampleRate) {
          this.port.postMessage({type: 'mic-diagnostics', peakRms: this.diagPeak,
            loudBlocks: this.diagLoud, suppressedBlocks: this.diagSuppressed,
            playback: this.playback, recording: this.recording});
          this.diagSamples = this.diagPeak = this.diagLoud = this.diagSuppressed = 0;
        }
      }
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
      if (this.quietSamples >= sampleRate * this.pauseSeconds) {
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
