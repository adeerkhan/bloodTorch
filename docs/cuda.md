# CUDA in Blood: the path we took

This documents how to run CUDA kernels from pure Blood on this machine and what
we measured. Everything here is reproducible with the commands shown.

## 1. What the machine has

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GiB, compute capability 12.0 (`sm_120`) |
| Driver | 620.85.02, `libcuda.so.1` in `/usr/lib64` |
| CUDA runtime libs | from Python wheels: `libnvrtc.so.12` (12.9), `libcudart.so.12` (12.6), `libcublas.so.12` |
| `nvcc` | not installed (`nvidia_cuda_nvcc_cu12` ships only `ptxas`) |
| PyTorch | 2.14.1+cu126 — `torch.cuda.is_available()` is true but the wheel has no `sm_120` kernels, so any GPU op fails `cudaErrorNoKernelImageForDevice`. A cu130+ wheel is needed for the PyTorch GPU baseline. |

Because `nvcc` is absent but NVRTC and the driver are present, the Blood package
compiles CUDA C at run time with NVRTC and launches it with the CUDA driver API.

## 2. The Blood package

`cuda/` (pure Blood, `caps: []`, links `cuda` and `nvrtc` on Linux):

| File | What it does |
|---|---|
| `cuda/package.blood` | FFI symbol list and `linux: Link { libs: ["cuda", "nvrtc"] }` |
| `cuda/driver.blood` | `extern service Driver` (cuInit, cuDeviceGet/Name/Attribute, cuCtxCreate/Destroy, cuModuleLoadData/GetFunction, cuMemAlloc/Free, cuMemcpyHtoD/DtoH, cuLaunchKernel, cuCtxSynchronize, malloc/free) and `extern service Nvrtc` (nvrtcCreateProgram, nvrtcCompileProgram, nvrtcGetProgramLog*, nvrtcGetCUBIN*, nvrtcDestroyProgram), plus safe wrappers: `context_create`, `device_name`, `device_compute_capability`, `arch_option`, `compile_cubin`, `module_load`, `function_get`, `mem_alloc`, `mem_free`, `copy_htod_f32`, `copy_dtoh_f32`, `launch` |
| `cuda/matmul.blood` | CUDA C source for two tiled f32 matmul kernels (`matmul64`: 64×64 block tile, 16×16 threads, 4×4 per thread; `matmul32`: 32×32 tile, 2×2 per thread), `Matmul.new()` (NVRTC → CUBIN → module → function), `Matmul.run` (copies + launch + sync) and `Matmul.run_device_only` (repeated launches without copies) |
| `cuda/cuda_tests.blood` | 4 tests: device info/arch; NVRTC compile + simple `scale` kernel; `matmul32` vs scalar reference; `matmul64` vs scalar reference |
| `cuda_demo/main.blood` | Standalone demo: builds both kernels, verifies against CPU, prints CPU vs parallel-CPU vs GPU timings |

`launch` takes a `[u64]` of kernel arguments (device pointers, integers, or `f32`
bit patterns) and builds the `void** kernelParams` array the driver expects in
host memory with `std.ffi.MutPtr`; it frees the host staging buffers after
`cuLaunchKernel`. `std.Unsafe` is held only by the demo's root `main` and passed
into `launch` through `needs`; the `torch` package itself remains unsafe-free.

## 3. Build and run

```sh
export PATH="$HOME/.blood/bin:$PATH"
eval "$(sh scripts/setup_cuda_deps.sh --eval)"   # LIBRARY_PATH / LD_LIBRARY_PATH for libnvrtc

blood test cuda/                                  # 4 CUDA tests (needs the env above)
blood build --release cuda_demo.main -o /tmp/cuda_demo
LD_LIBRARY_PATH="$PWD/.deps/cuda/lib:${LD_LIBRARY_PATH:-}" /tmp/cuda_demo
```

`blood check` works without the native library; linking (`test`, `run`, `build`)
needs the `LIBRARY_PATH`/`LD_LIBRARY_PATH` exports. This is a workflow/FFI
requirement, recorded as a finding because a workspace test run links everything.

## 4. Results on this machine

`cuda_demo` (`results/cuda_matmul.txt`), RTX 5060 Laptop, `sm_120`,
inputs from sin/cos, `max_err` against CPU `torch.matmul_f32`:

| Shape | max err | CPU 1t | CPU par | GPU end-to-end (copies + launch + sync) | GPU device-only |
|---|---|---:|---:|---:|---:|
| 64x784x128 | 0.0 | 0.151 ms / 85 GF/s | 0.146 ms / 88 GF/s | 0.182 ms / 71 GF/s | 0.039 ms / 328 GF/s |
| 784x64x128 | 0.0 | 0.135 ms / 95 GF/s | 0.126 ms / 102 GF/s | 0.307 ms / 42 GF/s | 0.0048 ms / 2663 GF/s |
| 512³ | 0.0 | 2.86 ms / 94 GF/s | 0.636 ms / 422 GF/s | 0.585 ms / 459 GF/s | 0.065 ms / 4141 GF/s |
| 1024³ | 0.0 | 24.87 ms / 86 GF/s | 4.28 ms / 502 GF/s | 2.60 ms / 827 GF/s | 0.421 ms / 5103 GF/s |

Reading:

- The GPU kernel is correct on all shapes (max error 0.0 because both CPU and GPU
  accumulate in the same `p` order with FMA, so the results agree bit for bit;
  tests also check `1e-5`/`1e-4` tolerances against scalar references).
- Device-only 1024³ runs at ~5.1 TFLOP/s (0.42 ms) and 512³ at ~4.1 TFLOP/s
  (0.065 ms); end-to-end with host copies and sync is 2.6 ms / 0.58 ms, still
  10-17× faster than single-thread Blood CPU and 1.6-7× faster than 28-thread
  `PoolTasks` CPU matmul.
- For tiny shapes (64x784x128, 784x64x128) copies dominate; a real GPU backend
  must keep data on device across layers (the next step).
- These are first-try kernels: no `float4` vectorized loads, no double buffering,
  no register tiling beyond 4×4, no `cuBLAS` comparison. Theoretical FP32 peak
  for this GPU is well above 5 TFLOP/s, so there is headroom.

## 5. What this proves for Blood

1. Blood's `extern service` FFI can bind both the CUDA driver API and NVRTC
   directly: a C function with `void**` out-params (`cuModuleLoadData`,
   `cuLaunchKernel`), pointer-to-scalar out-params (`cuDeviceGet`), and
   raw-pointer argument arrays all work through `@ptr` / `mut` / `u64` ABI
   parameters, with `std.ffi.CStr` for NUL-terminated strings.
2. Blood can compile its own CUDA kernels at run time with NVRTC and launch them
   on an `sm_120` GPU without `nvcc`, from a native binary that has no Python.
3. The remaining GPU gap is software, not language: a device-resident tensor and
   kernel library (memory management, streams, kernels for all Tape ops,
   cuBLAS/cuDNN bindings, a PyTorch GPU baseline with a cu13x wheel).

## 6. Next CUDA steps

1. Device-resident `Tensor`/`DeviceTensor` type in `cuda` (allocation, copy once,
   reuse), streams and asynchronous copies.
2. Vectorized loads (`float4`), double-buffered shared memory, register tiling;
   compare against `cuBLAS` `cublasSgemm` (bind through FFI) on the same shapes.
3. Kernel set for the Tape ops needed by MNIST/char-LM (linear, ReLU/SiLU,
   softmax, cross-entropy, layer norm, AdamW) and a GPU training demo.
4. Install a cu130 PyTorch wheel for a PyTorch GPU baseline.
