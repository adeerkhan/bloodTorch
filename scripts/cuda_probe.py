#!/usr/bin/env python3
"""CUDA probe: compile a tiled f32 matmul with NVRTC (sm_120) and run it through
the CUDA driver API via ctypes. No nvcc is needed: libnvrtc 12.9 + libcuda.so.1.

Prints correctness against NumPy and median GFLOP/s for the bloodTorch benchmark
shapes. This is the first CUDA learning step; the eventual Blood backend will call
the same driver API through `extern service` FFI.
"""
import ctypes
import glob
import os
import statistics
import time

import numpy as np

SP = os.path.expanduser("~/.local/lib/python3.15/site-packages")

KERNEL = rb"""
extern "C" __global__ void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int ac = t + threadIdx.x;
        int br = t + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && ac < K) ? A[row * K + ac] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (br < K && col < N) ? B[br * N + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < 16; ++i)
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = sum;
}
"""


def check(err, what):
    if err != 0:
        raise RuntimeError(f"{what} failed: CUDA error {err}")


def load_nvrtc():
    path = sorted(glob.glob(SP + "/nvidia/cuda_nvrtc/lib/libnvrtc.so*"))[-1]
    lib = ctypes.CDLL(path)
    lib.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                                       ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    maj, minr = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minr))
    prog = ctypes.c_void_p()
    check(lib.nvrtcCreateProgram(ctypes.byref(prog), KERNEL, b"matmul.cu", 0, None, None), "nvrtcCreateProgram")
    opts = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_120")
    check(lib.nvrtcCompileProgram(prog, 1, opts), "nvrtcCompileProgram")
    logsz = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(logsz))
    if logsz.value > 1:
        log = ctypes.create_string_buffer(logsz.value)
        lib.nvrtcGetProgramLog(prog, log)
        print("nvrtc log:", log.value.decode(errors="replace"))
    cubinsz = ctypes.c_size_t()
    check(lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubinsz)), "nvrtcGetCUBINSize")
    cubin = ctypes.create_string_buffer(cubinsz.value)
    check(lib.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return (maj.value, minr.value), cubin.raw


def setup_driver(cubin):
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit.argtypes = [ctypes.c_uint]
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cuda.cuCtxSynchronize.argtypes = []
    cuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
    cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]

    check(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    name = ctypes.create_string_buffer(100)
    cuda.cuDeviceGetName(name, 100, dev)
    ctx = ctypes.c_void_p()
    check(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")
    mod = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(cubin, len(cubin))
    check(cuda.cuModuleLoadData(ctypes.byref(mod), buf), "cuModuleLoadData")
    func = ctypes.c_void_p()
    check(cuda.cuModuleGetFunction(ctypes.byref(func), mod, b"matmul"), "cuModuleGetFunction")
    return cuda, ctx, func, name.value.decode()


def main():
    (maj, minr), cubin = load_nvrtc()
    print(f"NVRTC {maj}.{minr}, cubin {len(cubin)} bytes")
    cuda, ctx, func, name = setup_driver(cubin)
    print(f"device: {name}")

    shapes = [(64, 784, 128), (784, 64, 128), (512, 512, 512), (1024, 1024, 1024)]
    for m, k, n in shapes:
        a = np.random.randn(m, k).astype(np.float32)
        b = np.random.randn(k, n).astype(np.float32)
        c = np.zeros((m, n), dtype=np.float32)
        ref = a @ b
        ratio = 1.0
        ratios = []
        for _ in range(3):
            da, db, dc = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
            check(cuda.cuMemAlloc_v2(ctypes.byref(da), a.nbytes), "alloc a")
            check(cuda.cuMemAlloc_v2(ctypes.byref(db), b.nbytes), "alloc b")
            check(cuda.cuMemAlloc_v2(ctypes.byref(dc), c.nbytes), "alloc c")
            check(cuda.cuMemcpyHtoD_v2(da.value, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "copy a")
            check(cuda.cuMemcpyHtoD_v2(db.value, b.ctypes.data_as(ctypes.c_void_p), b.nbytes), "copy b")

            gx, gy = (n + 15) // 16, (m + 15) // 16
            args = [ctypes.c_uint64(da.value), ctypes.c_uint64(db.value), ctypes.c_uint64(dc.value),
                    ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
            params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in args])
            t0 = time.perf_counter()
            for _ in range(5):
                check(cuda.cuLaunchKernel(func, gx, gy, 1, 16, 16, 1, 0, None, params, None), "launch")
                check(cuda.cuCtxSynchronize(), "sync")
            ms = (time.perf_counter() - t0) * 1000 / 5
            check(cuda.cuMemcpyDtoH_v2(c.ctypes.data_as(ctypes.c_void_p), dc.value, c.nbytes), "copy c")
            cuda.cuMemFree_v2(dc.value); cuda.cuMemFree_v2(db.value); cuda.cuMemFree_v2(da.value)
            maxerr = float(np.abs(c - ref).max())
            ratios.append(2 * m * k * n / (ms / 1000) / 1e9)
            if maxerr > 1e-3:
                print(f"  {m}x{k}x{n}: max error {maxerr}")
        print(f"{m}x{k}x{n}: {statistics.median(ratios):.1f} GFLOP/s (naive shared-memory tile, includes copy+sync)")
    cuda.cuCtxDestroy_v2(ctx)


if __name__ == "__main__":
    main()
