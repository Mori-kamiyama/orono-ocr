#!/usr/bin/env bash
# Build the native helpers of Orono turbo (needs a C++17 compiler; Rust is optional).
#   lib/fast_pse.so, lib/kaede_pse.so   detector post-processing (required)
#   lib/fast_order_native.so            Koruri feature corridor counts (optional; numpy fallback, same values)
#   native/order_decode (Rust 1.91)     Koruri max-regret decoder (optional; pure-Python fallback, same order)
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-c++}"
"$CXX" -O3 -shared -fPIC native/kaede_pse.cpp -o lib/kaede_pse.so
"$CXX" -O3 -shared -fPIC native/fast_pse.cpp -o lib/fast_pse.so
# -ffp-contract=off: the corridor counts must round like numpy (no FMA contraction).
"$CXX" -O3 -ffp-contract=off -shared -fPIC native/fast_order_native.cpp -o lib/fast_order_native.so
if command -v cargo >/dev/null; then
  cargo build --release --locked --manifest-path native/order_decode/Cargo.toml
else
  echo "cargo not found: Koruri uses the pure-Python decoder (same output, slower on long pages)" >&2
fi
