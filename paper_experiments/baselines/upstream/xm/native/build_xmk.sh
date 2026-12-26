#!/bin/bash
# Build native/bin/libxmk.so (custom CUDA kernels for the fast learner, xmimic/ffi_kernels.py) and
# native/bin/libxmdev.so (XLA device-description preload hook, XMIMIC_XLA_DESC) with g++ and the CUDA
# wheels of the Python environment. No nvcc needed: kernels are compiled by NVRTC on first call.
# Usage: bash native/build_xmk.sh [VENV]    (VENV default: sys.prefix of python in PATH)
set -u
VENV=${1:-$(python3 -c "import sys; print(sys.prefix)")}
V=$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia | head -1)
J=$(ls -d "$VENV"/lib/python3.*/site-packages/jaxlib | head -1)
cd "$(dirname "$0")" || exit 9
mkdir -p bin

# Support both CUDA 12 wheels (nvidia/cuda_*) and CUDA 13 wheels (nvidia/cu13).
if [ -d "$V/cu13/include" ]; then
  CUDA_INCS="-I$V/cu13/include"
  NVRTC_LIB=$(ls "$V"/cu13/lib/libnvrtc.so.* 2>/dev/null | head -1)
  NVRTC_RPATH="$V/cu13/lib"
else
  CUDA_INCS="-I$V/cuda_runtime/include -I$V/cuda_nvrtc/include -I$V/cuda_nvcc/include -I$V/cuda_cccl/include"
  NVRTC_LIB=$(ls "$V"/cuda_nvrtc/lib/libnvrtc.so.* 2>/dev/null | head -1)
  NVRTC_RPATH="$V/cuda_nvrtc/lib"
fi

# On headless login nodes without an NVIDIA driver, fall back to libcuda stubs for link time only (no RPATH).
CUDA_LINK="-lcuda"
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so' && ! g++ -x c++ - -shared -o /dev/null -lcuda </dev/null 2>/dev/null; then
  ARCH=$(uname -m)
  for d in \
    "${CUDA_STUB_DIR:-}" \
    "$V/cu13/lib/stubs" \
    "$(dirname "$VENV")/cuda/targets/${ARCH}-linux/lib/stubs" \
    "$(dirname "$VENV")/cuda/targets/sbsa-linux/lib/stubs" \
    "$(dirname "$(command -v nvcc 2>/dev/null || echo /nonexistent)")/../targets/${ARCH}-linux/lib/stubs" \
    "$(dirname "$(command -v nvcc 2>/dev/null || echo /nonexistent)")/../targets/sbsa-linux/lib/stubs" \
    "${CUDA_HOME:-/nonexistent}/lib64/stubs" \
    /usr/local/cuda/lib64/stubs; do
    if [ -n "$d" ] && [ -f "$d/libcuda.so" ]; then
      CUDA_LINK="-L$d -lcuda"
      break
    fi
  done
fi

"$VENV/bin/python" ../tools/gen_step_kernel.py || exit 3
g++ -O2 -std=c++17 -shared -fPIC xmk.cpp -o "bin/libxmk.so.tmp.$$" \
  -I"$J/include" $CUDA_INCS \
  "$NVRTC_LIB" -Wl,-rpath,"$NVRTC_RPATH" $CUDA_LINK && mv -f "bin/libxmk.so.tmp.$$" bin/libxmk.so && echo BUILD_OK libxmk || { rm -f "bin/libxmk.so.tmp.$$"; exit 3; }
g++ -O2 -std=c++17 -shared -fPIC xmdev.cpp -o "bin/libxmdev.so.tmp.$$" -ldl && mv -f "bin/libxmdev.so.tmp.$$" bin/libxmdev.so && echo BUILD_OK libxmdev || { rm -f "bin/libxmdev.so.tmp.$$"; exit 3; }
