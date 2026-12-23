// Microphone -> 16-bit mono PCM at the AudioContext rate (24 kHz),
// posted as 40 ms (960-sample) chunks. No resampling: the context runs
// at 24 kHz, same as the API.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = [];
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      for (let i = 0; i < ch.length; i++) this.buf.push(ch[i]);
      while (this.buf.length >= 960) {
        const chunk = this.buf.splice(0, 960);
        const pcm = new Int16Array(960);
        for (let i = 0; i < 960; i++) {
          const s = Math.max(-1, Math.min(1, chunk[i]));
          pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
      }
    }
    return true;
  }
}
registerProcessor("mic-processor", MicProcessor);
