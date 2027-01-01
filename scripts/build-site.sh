#!/usr/bin/env bash
# Puts the web page, the engine as WebAssembly and the model into one folder that any web server can serve, GitHub Pages included.
#   scripts/build-site.sh [folder]      [target/site]
# Needs: rustup target add wasm32-unknown-unknown. MODEL=<file> takes another model.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-target/site}
MODEL=${MODEL:-models/nusatts.ntts}
cargo build --release --locked -p nusatts-web --target wasm32-unknown-unknown
mkdir -p "$out"
rm -f "$out"/model-*.bin "$out"/engine-*
name() { sha256sum "$1" | cut -c1-12; }
wasm=target/wasm32-unknown-unknown/release/nusatts_web.wasm
# packed, and named by what is in them; the page unpacks them
w=engine-$(name "$wasm").bin m=model-$(name "$MODEL").bin
cp site/* "$out"/
gzip -9nc "$wasm" >"$out/$w" &
gzip -9nc "$MODEL" >"$out/$m"
wait $!
printf '{"wasm":{"file":"%s","size":%d},"model":{"file":"%s","size":%d}}\n' "$w" "$(stat -c %s "$out/$w")" "$m" "$(stat -c %s "$out/$m")" >"$out/site.json"
echo "$out: $(du -sh "$out" | cut -f1)"
