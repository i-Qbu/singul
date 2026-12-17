#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMPDIR_BUILD=$(mktemp -d)
trap 'rm -rf "$TMPDIR_BUILD"' EXIT

if [[ -n "${NVCC:-}" ]]; then
    NVCC_BIN="${NVCC}"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
else
    echo "[FAIL] nvcc not found in PATH or /usr/local/cuda/bin/nvcc" >&2
    exit 1
fi

ARCH="${CUDA_ARCH:-sm_61}"

echo "[BUILD] 084/train_r8k2_084.cu"
"${NVCC_BIN}" -std=c++20 -O3 -arch="${ARCH}" -Wno-deprecated-gpu-targets \
    "${ROOT_DIR}/experiments/084/train_r8k2_084.cu" -lcublas -o "${TMPDIR_BUILD}/train_r8k2_084"

echo "[BUILD] 084/train_tstd_084.cu"
"${NVCC_BIN}" -std=c++20 -O3 -arch="${ARCH}" -Wno-deprecated-gpu-targets \
    "${ROOT_DIR}/experiments/084/train_tstd_084.cu" -lcublas -o "${TMPDIR_BUILD}/train_tstd_084"

echo "[BUILD] 085/engine_gate3_085.cu"
"${NVCC_BIN}" -std=c++20 -O3 -arch="${ARCH}" -Wno-deprecated-gpu-targets \
    -I"${ROOT_DIR}/experiments/085" \
    "${ROOT_DIR}/experiments/085/engine_gate3_085.cu" -lcublas -o "${TMPDIR_BUILD}/engine_gate3_085"

echo "[BUILD] 086/grams_n.cpp"
g++ -std=c++17 -O3 -shared -fPIC \
    "${ROOT_DIR}/experiments/086/grams_n.cpp" -o "${TMPDIR_BUILD}/grams_n.so"

echo "[PASS] test_cuda_compile: all 4 targets compiled cleanly."
