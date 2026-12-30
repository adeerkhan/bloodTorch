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
| PyTorch | System wheel `2.14.1+cu126` has no `sm_120` kernels (`cudaErrorNoKernelImageForDevice`). An isolated venv at `/home/adeerkhan/github/blood/.venv-cu130` has `torch==2.14.1+cu130` with `sm_120` support and runs the GPU baseline. |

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
| `cuda/stream.blood` | `stream_create`/`destroy`/`synchronize`, async H2D/D2H copies (`copy_htod_async_f32`, `copy_dtoh_async_f32`), `event_create`/`record`/`synchronize`/`elapsed_ms`/`destroy`, `device_from_host_async` |
| `cuda/cuda_tests.blood` | 9 tests: device info/arch; NVRTC compile + simple `scale` kernel; `matmul32`; `matmul64`; `matmul64v`; `DeviceTensor` round trip; cuBLAS NN/TN/NT vs scalar references; stream async copy + kernel + events; cuBLAS on a non-default stream |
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

blood test cuda/                                  # 9 CUDA tests (needs the env above)
blood test cuda_demo/                             # 2 GPU MLP tests
blood run --release cuda_demo.main                # matmul: scalar 64, float4 double-buffered 64v, cuBLAS, CPU
blood run --release cuda_demo.main -- streams     # H2D/D2H sync vs async on 1 and 2 streams
blood run --release cuda_demo.main -- mnist 1     # full GPU MNIST MLP training
blood build --release cuda_demo.main -o /tmp/cuda_demo
LD_LIBRARY_PATH="$PWD/.deps/cuda/lib:${LD_LIBRARY_PATH:-}" /tmp/cuda_demo
```

`blood check` works without the native library; linking (`test`, `run`, `build`)
needs the `LIBRARY_PATH`/`LD_LIBRARY_PATH` exports. This is a workflow/FFI
requirement, recorded as a finding because a workspace test run links everything.

## 4. Results on this machine

`cuda_demo` (`results/cuda_matmul.txt`), RTX 5060 Laptop, `sm_120`,
inputs from sin/cos, `max_err` against CPU `torch.matmul_f32`. Latest run, all
with `max_err=0.0` against CPU:

| Shape | CPU 1t | CPU par (28t) | GPU e2e | GPU 64v device-only | cuBLAS device-only |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.175 ms / 74 GF/s | 0.133 ms / 97 GF/s | 0.131 ms / 98 GF/s | 0.054 ms / 236 GF/s | 0.0165 ms / 777 GF/s |
| 784x64x128 | 0.151 ms / 85 GF/s | 0.241 ms / 53 GF/s | 0.118 ms / 109 GF/s | 0.0051 ms / 2523 GF/s | 0.0108 ms / 1192 GF/s |
| 512³ | 3.30 ms / 81 GF/s | 0.605 ms / 444 GF/s | 0.557 ms / 482 GF/s | 0.119 ms / 2261 GF/s | 0.0908 ms / 2957 GF/s |
| 1024³ | 29.87 ms / 72 GF/s | 3.20 ms / 672 GF/s | 2.50 ms / 859 GF/s | 0.616 ms / 3485 GF/s | 1.235 ms / 1739 GF/s |

Repeated runs moved device-only 1024³ between 2.2 and 5.1 TFLOP/s and 512³
between 2.1 and 4.1 TFLOP/s (GPU clock/thermal state and run-to-run noise); the
64v kernel and the scalar 64 tile were within noise of each other across runs.
Always compare cells inside one run.

### Streams and async copies

`cuda_demo streams` (`results/cuda_streams.txt`), RTX 5060 Laptop:

| operation (32 MiB H2D or D2H) | ms | GB/s |
|---|---:|---:|
| sync HtoD + cuCtxSynchronize | 4.20 | 8.00 |
| async HtoD on stream + cuStreamSynchronize | 4.65 | 7.22 |
| sync DtoH | 4.37 | 7.68 |
| async DtoH on stream | 4.60 | 7.29 |
| two 16 MiB copies: sync sequential | 4.26 | 7.88 |
| two 16 MiB copies: one stream, async | 4.62 | 7.26 |
| two 16 MiB copies: two streams, async | 4.36 | 7.69 |

At this size the copies are PCIe bandwidth bound: async copies and two streams
do not beat one stream or synchronous copies within noise. The API and event
timing are exercised by tests; overlapping compute with copies (double-buffered
batches) is where streams would pay off next.

Reading:

- The GPU kernel is correct on all shapes (max error 0.0 because both CPU and GPU
  accumulate in the same `p` order with FMA, so the results agree bit for bit;
  tests also check `1e-5`/`1e-4` tolerances against scalar references).
- Device-only 1024³ runs at ~3.5 TFLOP/s (0.616 ms) in the latest run (up to
  ~5.1 TFLOP/s in an earlier, cooler run) and 512³ at ~2.3 TFLOP/s (0.119 ms);
  end-to-end with host copies and sync is 2.50 ms / 0.557 ms, ~5-12x faster than
  single-thread Blood CPU and ~1.1-1.3x faster than 28-thread `PoolTasks` CPU
  matmul in the latest run.
- cuBLAS is much faster on the smallest shapes (64x784x128: 777 vs 236 GF/s) and
  comparable on 512³/1024³ (2957 / 1739 GF/s) in this single-run measurement.
- For tiny shapes copies dominate; keeping data device-resident across layers using
  `DeviceTensor` (done for GPU MNIST below) is the direction.
- The 64v kernel uses float4 B loads and double-buffered shared memory; further
  headroom is in wider register tiles and bank-conflict-free shared memory.

### PyTorch GPU baseline (cu130 venv)

`/home/adeerkhan/github/blood/.venv-cu130/bin/python scripts/torch_gpu_matmul.py`
(`results/torch_gpu_matmul.txt`), RTX 5060 Laptop, `torch 2.14.1+cu130`:

| shape | single launch + sync ms | GFLOP/s | batched ms | batched GFLOP/s |
|---|---:|---:|---:|---:|
| 64x784x128 | 1.6600 | 7.7 | 0.0252 | 509.3 |
| 784x64x128 | 1.1926 | 10.8 | 0.0075 | 1714.7 |
| 512³ | 0.0605 | 4435.8 | 0.0681 | 3941.4 |
| 1024³ | 0.3777 | 5685.8 | 1.0215 | 2102.3 |

The single-launch column includes Python/launch/synchronize overhead (large for
small shapes). Batched numbers are comparable to our `matmul64v` / cuBLAS device-only
numbers above: PyTorch GPU is ahead on 512³/1024³ and 64x784x128, behind our 64v
kernel on 784x64x128.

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
   cuBLAS/cuDNN bindings).

## 6. What remains

1. Overlapping host transfers with kernels using streams (events and async copies
   exist; the bandwidth-bound copies at 32 MiB saw no gain yet).
2. Further kernel tuning: wider register tiles, bank-conflict-free shared-memory
   padding, and more shapes (cuBLAS still wins on the smallest shapes; our 64v
   kernel is competitive on 512³/1024³ device-only in the measured run).
3. A GPU backend for the generic `torch.Tape` (so `demos/char_lm.blood`,
   `demos/flow2d.blood` etc. can switch devices), plus GPU kernels for softmax,
   layer norm, RoPE and cross-entropy.
4. A GPU char-LM benchmark against PyTorch GPU, and a GPU backend for the generic
   Tape.
5. Notes on the PyTorch cu130 baseline: `torch==2.14.1+cu130` cp315 wheels exist;
   installing into an isolated venv works (first attempt timed out on
   `nvidia-cufft`, second hit uv index/ABI ordering, and a venv under
   `/tmp/opencode` hit `Disk quota exceeded` because `/tmp` is a 7.7 GiB tmpfs).
   The working venv is `/home/adeerkhan/github/blood/.venv-cu130`; the system
   `2.14.1+cu126` install was left untouched.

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
| Blood GPU (RTX 5060, cuBLAS + NVRTC kernels) | 194 | 0.3395316 | 94.10% |
| PyTorch GPU (torch 2.14.1+cu130, eager) | 1360 | 0.3395091 | 94.11% |
| Blood CPU parallel (28t PoolTasks) | 776 | 0.3394596 | 94.11% |
| PyTorch CPU 1 thread | n/a | 0.3395093 | 94.11% |

GPU evaluation (10k test rows) takes 7 ms. GPU training is 4.0x faster than the
28-thread Blood CPU run on this small MLP (4.8x in an earlier run) and ~7x faster
than PyTorch eager GPU: PyTorch pays per-op launch and autograd overhead across 938
tiny batches, while Blood launches 4 cuBLAS calls plus 7 NVRTC kernels per batch.
That CPU run is older than the CPU speedups since: an epoch now takes about 270 ms
(`results/mnist_compare.md`), so today the GPU would be about 1.4x faster. The two have not been timed
side by side again.
On large matmuls PyTorch GPU is competitive (see above). The isolated cu130 install
lived on the home filesystem (`/home/adeerkhan/github/blood/.venv-cu130`) because
`/tmp/opencode` is a small tmpfs and hit `Disk quota exceeded`.

The two `cuda_demo` tests check GPU forward logits and one full AdamW step against
a scalar CPU reference (both pass). During development, comparing the 10-batch
mean loss against PyTorch caught a real bug in our demo: the Adam bias-correction
step index was not incremented per batch (`start_step` instead of
`start_step + bi`), which made the first GPU epoch drift to 93.59% accuracy; after
the fix the 10-batch mean loss matched PyTorch to 7 digits (2.08515) and the full
epoch matched CPU (94.10% vs 94.11%).
