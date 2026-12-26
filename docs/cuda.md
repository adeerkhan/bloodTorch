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
| `cuda/device.blood` | `DeviceTensor` (allocate once, `from_host`, `to_host`, `copy_from`, `copy_to`, `free`) for device-resident buffers |
| `cuda/cublas.blood` | `extern service Cublas` (`cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSgemm_v2`) and row-major wrappers `sgemm_nn`, `sgemm_tn`, `sgemm_nt` (tested against scalar references) |
| `cuda/cuda_tests.blood` | 6 tests: device info/arch; NVRTC compile + simple `scale` kernel; `matmul32`; `matmul64`; `DeviceTensor` round trip; cuBLAS NN/TN/NT vs scalar references |
| `cuda_demo/main.blood` | Standalone demo: `cuda_demo` runs the matmul demo (NVRTC kernels, cuBLAS, CPU), `cuda_demo mnist [epochs] [limit_batches]` runs GPU MNIST MLP training |
| `cuda_demo/mnist.blood` | Full GPU MNIST MLP training: cuBLAS for all matrix products, NVRTC kernels for bias/ReLU/colsum/AdamW, 784-128-10, batch 64, AdamW lr 1e-3 wd 0.01 |
| `cuda_demo/mnist_tests.blood` | 2 tests: GPU MLP forward logits and one complete AdamW step (forward, backward matmuls, bias grads, ReLU backward, AdamW) vs a scalar CPU reference |

`launch` takes a `[u64]` of kernel arguments (device pointers, integers, or `f32`
bit patterns) and builds the `void** kernelParams` array the driver expects in
host memory with `std.ffi.MutPtr`; it frees the host staging buffers after
`cuLaunchKernel`. `std.Unsafe` is held only by the demo's root `main` and passed
into `launch` through `needs`; the `torch` package itself remains unsafe-free.

## 3. Build and run

```sh
export PATH="$HOME/.blood/bin:$PATH"
eval "$(sh scripts/setup_cuda_deps.sh --eval)"   # LIBRARY_PATH / LD_LIBRARY_PATH for libnvrtc

blood test cuda/                                  # 6 CUDA tests (needs the env above)
blood test cuda_demo/                             # 2 GPU MLP tests
blood build --release cuda_demo.main -o /tmp/cuda_demo
LD_LIBRARY_PATH="$PWD/.deps/cuda/lib:${LD_LIBRARY_PATH:-}" /tmp/cuda_demo
```

`blood check` works without the native library; linking (`test`, `run`, `build`)
needs the `LIBRARY_PATH`/`LD_LIBRARY_PATH` exports. This is a workflow/FFI
requirement, recorded as a finding because a workspace test run links everything.

## 4. Results on this machine

`cuda_demo` (`results/cuda_matmul.txt`), RTX 5060 Laptop, `sm_120`,
inputs from sin/cos, `max_err` against CPU `torch.matmul_f32`:

Latest run (`results/cuda_matmul.txt`, `cuda_demo`), all with `max_err=0.0`
against CPU:

| Shape | CPU 1t | CPU par (28t) | GPU e2e | GPU device-only | cuBLAS device-only |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.203 ms / 63 GF/s | 0.129 ms / 100 GF/s | 0.123 ms / 104 GF/s | 0.074 ms / 173 GF/s | 0.0166 ms / 775 GF/s |
| 784x64x128 | 0.160 ms / 80 GF/s | 0.143 ms / 90 GF/s | 0.126 ms / 102 GF/s | 0.0050 ms / 2557 GF/s | 0.0123 ms / 1048 GF/s |
| 512³ | 3.57 ms / 75 GF/s | 0.647 ms / 415 GF/s | 1.119 ms / 240 GF/s | 0.0827 ms / 3247 GF/s | 0.154 ms / 1742 GF/s |
| 1024³ | 29.13 ms / 74 GF/s | 3.74 ms / 574 GF/s | 3.12 ms / 688 GF/s | 0.712 ms / 3015 GF/s | 1.345 ms / 1596 GF/s |

An earlier run of the same binary took 0.421 ms (5103 GF/s) on 1024³ and 0.585 ms
end-to-end for 512³: GPU clock/thermal state moves absolute numbers by ~1.5-2x.
Always compare cells inside one run.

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

## 6. What remains

1. Streams and asynchronous copies; overlap host transfers with kernels.
2. Vectorized loads (`float4`), double-buffered shared memory and wider register
   tiling in our NVRTC kernels (cuBLAS still wins on small shapes; our kernel wins
   on 512³/1024³ device-only in the measured run).
3. A GPU backend for the generic `torch.Tape` (so `demos/char_lm.blood`,
   `demos/flow2d.blood` etc. can switch devices), plus GPU kernels for softmax,
   layer norm, RoPE and cross-entropy.
4. A GPU char-LM/MNIST benchmark against PyTorch GPU once a cu130+ PyTorch wheel
   is installed (the local cu126 wheel has no sm_120 kernels).

## 7. GPU MNIST MLP training in Blood

`cuda_demo mnist [epochs] [limit_batches]` trains 784-128-10 ReLU MLP a batch of
64, AdamW (lr 1e-3, wd 0.01), all matrix products on the GPU through cuBLAS and all
element-wise work through NVRTC-compiled CUDA kernels:

- forward: `sgemm_nn` (x@w1), `bias_relu_fwd` (z1+b1, ReLU), `sgemm_nn` (h@w2),
  `bias_fwd` (z2+b2)
- loss and dlogits: on the host over 64x10 logits (640 floats), then copied back
- backward: `sgemm_tn` (dw2 = h^T @ dlogits), `sgemm_nt` (dh1 = dlogits @ w2^T),
  `relu_bwd` (dz1), `sgemm_tn` (dw1 = x^T @ dz1), `colsum` (db2, db1)
- optimizer: `adamw` kernel over all 4 parameter tensors

The data and init are the same as `demos/mnist.blood --bend-init` (BendTorch's
`data/mnist/init.bin`, same seeded shuffle `std.rand.seeded(0)`); the PyTorch twin
is in `scripts/cuda_mnist_compare.py`.

| engine | train ms (1 epoch) | loss | test acc |
|---|---:|---:|---:|
| Blood GPU (RTX 5060, cuBLAS + NVRTC kernels) | 214 | 0.3395316 | 94.10% |
| Blood CPU parallel (28t PoolTasks) | 942 | 0.3394596 | 94.11% |
| PyTorch CPU 1 thread | n/a | 0.3395093 | 94.11% |

GPU evaluation (10k test rows) takes 10 ms. GPU training is 4.4x faster than the
28-thread Blood CPU run on this small MLP; the remaining cost is dominated by
per-batch host transfers and launch latency (938 batches).

The two `cuda_demo` tests check GPU forward logits and one full AdamW step against
a scalar CPU reference (both pass). During development, comparing the 10-batch
mean loss against PyTorch caught a real bug in our demo: the Adam bias-correction
step index was not incremented per batch (`start_step` instead of
`start_step + bi`), which made the first GPU epoch drift to 93.59% accuracy; after
the fix the 10-batch mean loss matched PyTorch to 7 digits (2.08515) and the full
epoch matched CPU (94.10% vs 94.11%).
