# Aiko-fish — local Aiko (no cloud APIs)

Same shape as `~/Aiko`, but the whole stack is on this PC:

```
Browser mic  --(WS /ws)-->  relay.py  --(HTTP input_audio)-->  Fish thinker :8091 (llama.cpp, Q4_K_M)
                              relay.py  <--(text reply)------  /var/tmp/Realtime1-Mini-Thinker-GGUF/
                              relay.py  --(HTTP /mio/tts)-->  mio-tts-server :18089 (MioTTS-0.4B, clone of Aiko.wav)
                              <--(WS: transcript + WAV)-----  browser
```

## Layout

- `relay.py` — serves the page on :8092, relays mic PCM to the thinker,
  speaks the reply with MioTTS (voice cloned from Aiko-chan's `Aiko.wav`).
  Persona from `~/Aiko-chan/persona/SOUL.md`.
- `index.html` — hold-to-talk page (press & hold the mic button).
- `mic-worklet.js` — 24 kHz 16-bit mono PCM chunks.
- `voices/` — leftover Piper voice (unused; MioTTS is now the TTS).
- `ref/aiko.emb.gguf` — her cloned-voice embedding (preload with `--reference-file-json` if the server restarts).

## Start

```bash
# 1. thinker (already running in the dev session)
~/llama.cpp-upstream/build/bin/llama-server \
  -m /var/tmp/Realtime1-Mini-Thinker-GGUF/Realtime1-Mini-Thinker-Q4_K_M.gguf \
  --mmproj /var/tmp/Realtime1-Mini-Thinker-GGUF/mmproj-Realtime1-Mini-Thinker-Q8_0.gguf \
  --tensor-split 1,1 --port 8091

# 2. relay
cd ~/Aiko-fish && ./run.sh   # or: .venv/bin/python relay.py --port 8092
```

Open http://localhost:8092, hold the mic button, talk, release.
