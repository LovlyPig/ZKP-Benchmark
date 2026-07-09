#!/usr/bin/env bash
set -euo pipefail
FFI_DIR="$1"
OUT_FFI="$2"
OUT_BLST="$3"
# Copy the actual staticlib output (not the hashed dep file, to avoid glob ambiguity)
cp "${FFI_DIR}"/target/release/libbellperson_ffi.a "${OUT_FFI}"
blst_a="$(ls -t "${FFI_DIR}"/target/release/build/blst-*/out/libblst.a 2>/dev/null | head -1)"
cp "${blst_a}" "${OUT_BLST}"
