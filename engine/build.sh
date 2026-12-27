#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
export RUSTFLAGS="--cfg=web_sys_unstable_apis --remap-path-prefix=${HOME}=/home/builder --remap-path-prefix=${ROOT_DIR}=/src"
if command -v wasm-pack >/dev/null 2>&1; then
  wasm-pack build --target web --release
else
  cargo build --target wasm32-unknown-unknown --release
  wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/release/skellift_webgpu.wasm
fi
