#!/usr/bin/env bash
# Build an isolated OmniRice variant that can skip its bundled ASR instance.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
source_dir="${OMNIRICE_SOURCE:-$HOME/OmniRice.cpp}"
llama_source="${LLAMA_SOURCE:-$HOME/llama.cpp-gemma4}"
sensevoice_source="${SENSEVOICE_SOURCE:-$HOME/sensevoice-cpp}"
build_source="$root/build/omnirice-no-asr-src"
mkdir -p "$build_source"
cp "$source_dir/CMakeLists.txt" "$build_source/"
cp -R "$source_dir/src" "$build_source/"
python3 - "$build_source/src/omnirice.cpp" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); s = p.read_text()
changes = [
('''        sensevoice = std::make_unique<SenseVoiceRuntime>(path, threads);
        status["sensevoice"] = "ok";
        status["sensevoice_device"] = "CUDA0";
        status["sensevoice_vad"] = "ok";''', '''        if (!config.value("no_sensevoice", false)) {
            sensevoice = std::make_unique<SenseVoiceRuntime>(path, threads);
            status["sensevoice"] = "ok";
            status["sensevoice_device"] = "CUDA0";
            status["sensevoice_vad"] = "ok";
        } else { status["sensevoice"] = "external"; }'''),
('bool worker = false, inspect = false;', 'bool worker = false, inspect = false, no_sensevoice = false;'),
('if (arg == "--worker") { worker = true; continue; }', 'if (arg == "--worker") { worker = true; continue; }\n            if (arg == "--no-sensevoice") { no_sensevoice = true; continue; }'),
('{"device", device}, {"voice_ref", voice_ref}}));', '{"device", device}, {"voice_ref", voice_ref}, {"no_sensevoice", no_sensevoice}}));'),
('const auto wav = base64::decode(request.at("audio").get<std::string>());', 'require(engine.sensevoice != nullptr, "SenseVoice is external");\n                            const auto wav = base64::decode(request.at("audio").get<std::string>());'),
]
for old, new in changes:
    if s.count(old) != 1:
        raise SystemExit('OmniRice source changed; cannot safely apply no-ASR patch')
    s = s.replace(old, new, 1)
p.write_text(s)
PY
cmake -S "$build_source" -B "$root/build/omnirice-no-asr" \
  -DLLAMA_CPP_DIR="$llama_source" -DLLAMA_LIBRARY_DIR="${LLAMA_LIB:-$llama_source/build/bin}" \
  -DSENSEVOICE_CPP_DIR="$sensevoice_source" -DSPEECH_CPP_DIR="$root/bin" \
  -DSPEECH_CPP_LIBRARY="$root/bin/libspeech.so.4"
cmake --build "$root/build/omnirice-no-asr" --parallel 2
