#!/usr/bin/env bash
# Fetches what nusatts-talk needs and git does not hold, because it is too large: the language model (3.3 GB, cut to 1.3) and the speech
# recognition (50 MB).
#   scripts/get-ai.sh [folder]      [models/ai]
# Run it after cargo build --release. What is there already is not fetched again; a broken download goes on where it stopped.
# Needs curl, sha256sum and 5 GB of free disk, of which 1.4 GB stay used.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-models/ai}
bin=target/release/nusatts-talk
say() { echo "get-ai: $*" >&2; }
[ -x "$bin" ] || { say "run this first: cargo build --release --locked"; exit 1; }
mkdir -p "$out/ear"

# get URL FILE SHA256
get() {
  [ -f "$2" ] && return
  say "fetching ${2##*/}"
  if ! echo "$3  $2.part" | sha256sum -c --status 2>/dev/null; then
    curl -fL --retry 5 --retry-all-errors --connect-timeout 20 -C - -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c --status || { rm -f "$2.part"; say "${2##*/} is not the expected file; it was deleted, run this again"; exit 1; }
  fi
  mv "$2.part" "$2"
}

hf=https://huggingface.co
at=$hf/Scicom-intl/Tiny-Malaysian-STT-Transducer/resolve/a6d179f82f3f0e923c2d412ec59f91d0e365f5c1
get "$at/encoder.int8.onnx" "$out/ear/encoder.int8.onnx" 495f97463267a8164428abec31d3a1586309224af189cf524a6c7fcfd981900f
get "$at/decoder.int8.onnx" "$out/ear/decoder.int8.onnx" 12fbd8698eb67826e445d6af595736a8d3c280a2db2941895a6d8302bfb1ec69
get "$at/joiner.int8.onnx" "$out/ear/joiner.int8.onnx" 66c5fd7b7be781e3d9bcff50723de50b871afca3781d3a0de9776ad44d1a8ecd
get "$at/tokens.txt" "$out/ear/tokens.txt" 7c10c5a4cb291dd6ebd65160973bcafd78daa69abc23ab0736c4fdaac20f4ee0
get https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx "$out/ear/silero_vad.onnx" 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6

if [ ! -f "$out/small.gguf" ]; then
  get $hf/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf "$out/whole.gguf" \
    fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634
  say "cutting it down to Malay and English"
  "$bin" trim "$out/whole.gguf" models/gemma-ms-en.keep "$out/small.gguf.part"
  mv "$out/small.gguf.part" "$out/small.gguf"
  rm "$out/whole.gguf"
fi
say "done. Start it with:"
echo "LLM=$out/small.gguf EAR=$out/ear LLM_NAME='Gemma 4 E2B kecil' TALK_KEY=<a password> $bin"
