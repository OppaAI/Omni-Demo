#!/usr/bin/env bash
# Build the experimental bridge against the same ggml used by OmniRice.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
omnirice_source="${OMNIRICE_SOURCE:-$HOME/OmniRice.cpp}"
llama_source="${LLAMA_SOURCE:-$HOME/llama.cpp-gemma4}"
llama_lib="${LLAMA_LIB:-$llama_source/build/bin}"
mkdir -p "$root/build"
"${CXX:-c++}" -std=c++17 -fPIC -shared \
  -I"$omnirice_source/src" -I"$llama_source/ggml/include" -I"$llama_source/vendor" \
  "$root/asr_bundle_bridge.cpp" "$omnirice_source/src/sensevoice_bundle.cpp" \
  -L"$llama_lib" -Wl,-rpath,"$llama_lib" -lggml -lggml-base \
  -o "$root/build/libaiko-asr-bundle.so"
