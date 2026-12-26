#!/bin/sh
# Prepare link/runtime library paths for the Blood `cuda` package.
#
# Blood's FFI links `-lcuda -lnvrtc`. `libcuda.so.1` comes from the NVIDIA
# driver; `libnvrtc.so` may only exist inside a Python nvidia-cuda-nvrtc package
# (as libnvrtc.so.12 without a `libnvrtc.so` dev symlink). This script creates
# `.deps/cuda/lib` with symlinks and prints the env to export.
#
# Usage:   sh scripts/setup_cuda_deps.sh
#          eval "$(sh scripts/setup_cuda_deps.sh --eval)"
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
deps="$root/.deps/cuda/lib"
mkdir -p "$deps"
nvrtc_dir="${NVRTC_LIB_DIR:-}"
if [ -z "$nvrtc_dir" ]; then
    for d in "$HOME/.local/lib/python3.15/site-packages/nvidia/cuda_nvrtc/lib" \
             "$HOME/.local/lib/python3.14/site-packages/nvidia/cuda_nvrtc/lib" \
             "$HOME/.local/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib" \
             "$HOME/.local/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib"; do
        if [ -f "$d/libnvrtc.so.12" ]; then nvrtc_dir="$d"; break; fi
    done
fi
if [ -z "$nvrtc_dir" ] || [ ! -f "$nvrtc_dir/libnvrtc.so.12" ]; then
    echo "libnvrtc.so.12 not found; set NVRTC_LIB_DIR to the directory holding it" >&2
    exit 1
fi
for f in "$nvrtc_dir"/libnvrtc*; do
    [ -e "$f" ] || continue
    base=$(basename "$f")
    ln -sf "$f" "$deps/$base"
done
ln -sf "$nvrtc_dir/libnvrtc.so.12" "$deps/libnvrtc.so"
cublas_dir="${CUBLAS_LIB_DIR:-}"
if [ -z "$cublas_dir" ]; then
    for d in "$HOME/.local/lib/python3.15/site-packages/nvidia/cublas/lib" \
             "$HOME/.local/lib/python3.14/site-packages/nvidia/cublas/lib" \
             "$HOME/.local/lib/python3.13/site-packages/nvidia/cublas/lib" \
             "$HOME/.local/lib/python3.12/site-packages/nvidia/cublas/lib"; do
        if [ -f "$d/libcublas.so.12" ]; then cublas_dir="$d"; break; fi
    done
fi
if [ -n "$cublas_dir" ] && [ -f "$cublas_dir/libcublas.so.12" ]; then
    for f in "$cublas_dir"/libcublas*; do
        [ -e "$f" ] || continue
        base=$(basename "$f")
        ln -sf "$f" "$deps/$base"
    done
    ln -sf "$cublas_dir/libcublas.so.12" "$deps/libcublas.so"
fi
if [ "${1:-}" = "--eval" ]; then
    echo "export LIBRARY_PATH=\"$deps:\${LIBRARY_PATH:-}\""
    echo "export LD_LIBRARY_PATH=\"$deps:\${LD_LIBRARY_PATH:-}\""
else
    echo "deps dir: $deps"
    echo "export LIBRARY_PATH=\"$deps:\${LIBRARY_PATH:-}\""
    echo "export LD_LIBRARY_PATH=\"$deps:\${LD_LIBRARY_PATH:-}\""
fi
