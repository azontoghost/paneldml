#!/usr/bin/env bash
set -euo pipefail

# Build pure-Rust paneldml-core + paneldml-wasm to ES module package consumed by web/src/utils/wasmBridge.ts.
RUSTFLAGS="${RUSTFLAGS:-"-C target-feature=+simd128"}" \
  wasm-pack build crates/paneldml-wasm \
    --target web \
    --release \
    --out-dir ../../web/src/wasm-pkg
