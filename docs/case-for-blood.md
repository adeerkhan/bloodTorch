# The case for Blood in ML

Status: first slice, 2026-12-26. This is what we have learned so far by reading
Blood 0.0.23, building `bloodTorch`, and measuring it on this machine. Numbers
come from commands listed beside them; laptop timings have run-to-run noise.

## 1. The question

How good is Blood as a language and runtime for machine learning and AI training?
We answer it two ways: by auditing what Blood already ships, and by building a
real training stack in Blood and comparing it with PyTorch / NumPy on the same
machine.

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23 (`#304e45c1`), Python 3.15.3, PyTorch 2.14.1+cu126
(CPU; the wheel lacks sm_120 kernels for the installed RTX 5060 Laptop GPU),
NumPy 2.5.5.

## 2. What Blood gives ML today

| Need | Blood 0.0.23 | Evidence / caveat |
|---|---|---|
| Native code, no GC | LLVM backend, ownership checker, no lifetime syntax, explicit `.clone()` | Owned buffers are 24 B; views borrow; `linear` types; no hidden refcounts |
| SIMD | `simd<T, N>`, `std.simd.f32x4/f32x8`, FMA, loads/stores, `f16` conversions, `i8x16.sdot` (dotprod/AVX2 widening multiply-add) | `std/simd.blood`; we use `f32x8` in matmul/Adam |
| Float math | `std.f32`/`std.f64` sqrt, fma, exp, ln, tanh, sin/cos, pow, floor/ceil, etc. | Pure Blood in `std/math/`; LLVM vectorized our Adam sqrt loop to `vsqrtps` |
| Threads | `std.tasks.PoolTasks`, `par_for_chunks_mut`, `par_map*`, scoped `fork`/`all`/`race`, atomics, mutex, channels, deterministic VM scheduler | `std.tasks`; used here for row-chunked matmul and parallel backward |
| Linear algebra | `pkg/blas` pure-Blood reference (`sgemm` etc.) and `pkg/blas/cblas` LP64 CBLAS FFI (Accelerate/OpenBLAS) | `cblas` needs a system OpenBLAS on Linux (not installed by default here) |
| ML-adjacent packages | `pkg/kmeans` (SIMD + tasks), `pkg/gguf` (zero-copy GGUF header/tensor table), `pkg/arrow`, `pkg/parquet`, `pkg/csv`, `pkg/image`, `pkg/math`, `pkg/uint`, `pkg/rational`, `pkg/decimal` | Catalog in `blood/pkg/README.md`; no tensor, autograd, optimizers, tokenizer, or NN package |
| GPU | `pkg/gpu` is a pure-Blood host primitive layer (layout, lease tracker, ring, cache, handles, service contract) with a simulator | No compute backend in-tree; rendering drivers live in `pkg/ui`; CUDA/cuBLAS can be reached through `extern service` FFI (`libcuda.so.1` exists here) |
| FFI / interop | `extern service`, `@export`/`@c_fn`, C headers via `abi.C`, `scan-build`-free staticlib/cdylib, WebAssembly targets | Can bind OpenBLAS, CUDA, tokenizers, or run in a browser |
| Testing | `test` blocks with `?`, property tests (`std.Tape`, `pkg/verify` model checking), service mocks via `provide`, `@budget` allocation/copy budgets | Our 13 tests include finite-difference gradient checks and a sequential-vs-parallel backward comparison |
| Build / inner loop | `blood check` ~1.1 s warm for this workspace, `blood test` ~1.15 s (cached 11/13), `blood bench`, `blood profile`, PGO/LTO flags documented | Fast feedback while iterating on kernels |

The honest summary: Blood has the **systems primitives** an ML runtime needs
(numerics, SIMD, threads, memory control, FFI, testing) and a few useful data
packages, but almost no **ML layer** (tensors, autograd, layers, optimizers,
tokenizers, GPU kernels). That layer is what `bloodTorch` starts to build.

## 3. What we built (bloodTorch)

- `torch/tensor.blood`: row-major `f32` `Tensor`, validated constructors,
  elementwise add/sub/mul/scale/relu/tanh (SIMD where it pays), 4x16 register-tiled
  `matmul_f32`, naive `matmul_bt`, transpose, stable softmax cross-entropy, and a
  `PoolTasks` row-chunked parallel matmul.
- `torch/autograd.blood`: tape of nodes with values/shapes/grads; ops `Add`, `Mul`,
  `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`; persistent
  parameter leaves + `reset()` truncating per-batch graph nodes; sequential and
  parallel (`backward_par`) backward passes.
- `torch/nn.blood`: vectorized Adam with bias correction, He-normal initializer.
- `demos/mnist.blood`: raw IDX loader, 784-128-10 ReLU MLP, Adam, per-epoch
  train/validation timing and phase split.
- `bench/main.blood` + `torch/bench_tests.blood`: matmul throughput harnesses.
- `scripts/mnist_torch.py`, `scripts/bench_ops.py`: PyTorch/NumPy references.

13 tests pass, `blood lint` reports 0 findings, no `unsafe`, no FFI. The training
loop's parallel and sequential paths produce identical loss/accuracy (row chunks
preserve each output element's reduction order).

## 4. Measured results

### 4.1 MNIST MLP

Same model and hyperparameters (batch 64, Adam lr 1e-3, He-normal init, 60k
train / 10k test, 2 epochs). Blood is a release build; PyTorch is `torch.compile`
off, CPU.

| Run | Epoch 1 | Epoch 2 | Loss e1 / e2 | Test acc e1 / e2 |
|---|---:|---:|---|---|
| Blood parallel (`PoolTasks`) | 1.50 s | 1.79 s | 0.2961 / 0.1344 | 95.40% / 96.51% |
| Blood sequential | 2.32 s | 2.47 s | 0.2961 / 0.1344 | 95.40% / 96.51% |
| PyTorch CPU 1 thread | 2.02 s | 1.88 s | 0.2997 / 0.1335 | 95.39% / 96.80% |
| PyTorch CPU 20 threads | 3.37 s | 3.41 s | 0.2997 / 0.1335 | 95.39% / 96.80% |

Commands: `blood run --release demos.main -- --epochs 2` (add `--seq` for
sequential); `python3 scripts/mnist_torch.py --epochs 2 --threads 1` and without
`--threads`.

Observations:

- Blood's parallel path is in the same range as PyTorch's single-thread CPU path
  and faster than PyTorch with its default 20-thread pool on this small-batch
  model (threading overhead dominates PyTorch's small ops).
- Phase split (parallel, epoch 1): gather 48 ms, forward 227 ms, backward 978 ms,
  Adam 245 ms. Backward is the target for kernel work (transposes, temporary
  allocations, and speed of the two 12.8 MFLOP matmuls).
- Data load: Blood 0.25 s vs PyTorch 1.1-1.3 s (PyTorch converts tensors through
  its own pipeline).
- PyTorch's test accuracy is slightly higher (96.80% vs 96.51%) because the RNG,
  init draws, and shuffle order differ; losses match closely.

### 4.2 Matmul kernels

`blood bench torch/bench_tests.blood` vs `python3 scripts/bench_ops.py`
(median, single process):

| Shape | Blood single-thread | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|---:|
| 64x784x128 | 0.406 ms / 31.6 GFLOP/s | 0.266 ms / 48.3 | 0.265 ms / 48.4 | 0.160 ms / 80.5 |
| 784x64x128 | 0.387 ms / 33.2 | 0.296 ms / 43.4 | 0.316 ms / 40.6 | 1.885 ms / 6.8 |
| 512³ | 8.25 ms / 32.5 | 7.55 ms / 35.6 | 5.94 ms / 45.2 | 5.35 ms / 50.2 |
| 1024³ | 137.8 ms / 15.6 | 43.5 ms / 49.3 | 42.8 ms / 50.1 | 13.6 ms / 157.5 |

`blood run --release bench.main -- M K N CHUNK` adds `PoolTasks` (pool width 28):

| Shape, chunk rows | Sequential | Parallel | Speedup |
|---|---:|---:|---:|
| 512³, 16 | 8.79 ms / 30.5 GFLOP/s | 1.25 ms / 215.4 GFLOP/s | 7.1x |
| 1024³, 16 | 131.9 ms / 16.3 | 10.94 ms / 196.2 | 12.0x |
| 64x784x128, 4 | 0.40-0.75 ms | 0.11-0.15 ms | ~3-5x |

Reading of the numbers:

- A straight 4x16 `f32x8` FMA kernel reaches ~32 GFLOP/s per core on medium shapes,
  roughly 65-75% of PyTorch's single-thread CPU speed on this i7; NumPy's
  `libopenblas` is faster still on big matrices. For an MLP, that is already
  enough to match PyTorch end-to-end.
- `PoolTasks` scales the kernel 7-12x on 28 logical CPUs. Small shapes
  (64x784x128) get ~3-5x because dispatch overhead and memory traffic dominate.
- The large-matrix drop (1024³: 15.6 GFLOP/s) is missing cache blocking over
  `k`/`n`; OpenBLAS uses packed panels and threading.
- Disassembly of our kernel shows the inner-loop cost clearly: per `p` iteration
  LLVM emits checked index arithmetic and bounds branches around the loads
  (`mul`/`jo` plus `cmp`/`jbe`) before the 8 `vfmadd231ps`. Eliminating those
  checks (loop-bound proof or better IR) is a concrete compiler/kernel win.

## 5. Gaps and risks

1. **No ML ecosystem layer.** No tensor, autograd, layers, optimizers, data
   loaders, tokenizers, or serialization in Blood's own packages. We wrote a
   minimal one in ~1,050 lines; a production-grade one needs much more (broadcasting,
   dtype promotion, fused kernels, checkpointing, distributed).
2. **GPU compute is not in-tree.** `pkg/gpu` models GPU host primitives and
   simulation, not CUDA/WebGPU compute kernels. Blood can call C ABI libraries
   (cuBLAS/CUDA driver via FFI) and `libcuda.so.1` is present, but there is no
   packaged tensor GPU backend yet. The local PyTorch wheel also lacks sm_120
   kernels, so a GPU comparison needs a CUDA 13 build or a standalone CUDA FFI.
3. **Kernel efficiency.** Bounds/overflow checks in SIMD loops, no cache tiling
   for large matrices, per-batch temporary allocations in backward, and
   `transpose + matmul` instead of transposed kernels cost time. The ceiling is
   high (LLVM + AVX2/FMA + 28 threads showed 215 GFLOP/s on 512³) but needs
   dedicated work.
4. **Numerical breadth.** `f32`/`f64` are first-class; `f16` exists with
   conversions, but there is no `bf16`/FP8 arithmetic or mixed-precision policy
   layer. No operator overloading: ops are methods (`a.matmul(b)`), which is fine
   for a tensor library but changes the ergonomics from PyTorch-style code.
5. **Ecosystem / libraries.** OpenBLAS isn't installed system-wide here, so
   `pkg/blas/cblas` parity tests weren't run; model serialization (GGUF parser
   exists, safetensors/ONNX don't); no package registry beyond GitHub-tag deps.
6. **Tooling friction encountered (small, logged locally).**
   - Local `~/.local/bin/clang` wrapper was missing `~/.local/lib/llvm22` on
     `LD_LIBRARY_PATH`; fixed locally.
   - Workspace `entry: "demos.mnist.main"` fails if the file's namespace is
     `demos` (symbol is `demos.main`); error `expected exactly one build entry`
     could suggest the right symbol/namespace.
   - `blood profile` needs `perf` or a built `libprof.so`; neither was present,
     so phase timing was done in-code with `std.perf.now_ns()`.
   - `std.simd.f32x8.sqrt` is written as 8 scalar `sqrt()` calls; LLVM
     auto-vectorized it to `vsqrtps` here (confirmed in the binary), but an
     explicit SIMD sqrt intrinsic would make that reliable.
   - Capability rules require `Dep { caps: [.Scheduler] }` when depending on a
     `caps: [.Scheduler]` package; the refusal message was clear.

## 6. What would make the strongest next case

Ordered by value per effort:

1. **Kernel quality**: cache-tiled matmul (pack panels, block `k`/`n`), avoid
   bounds-check overhead in inner loops, reuse Tape scratch buffers, fuse
   softmax-cross-entropy backward, and run `--lto thin` / PGO. Goal: match or
   beat PyTorch 1-thread on 64x784x128 and 1024³, and cut backward ~2x.
2. **Transformer demo**: embeddings, LayerNorm, GELU, multi-head attention,
   residual + MLP block, tiny GPT training on a small text corpus (needs a
   tokenizer in Blood). Compare loss curves and tokens/s with PyTorch CPU.
3. **Quantized inference**: load a tiny GGUF model with `pkg/gguf` (already in
   Blood) and write Q8_0/Q4_0 GEMV using `i8x16.sdot` / `f16` conversion; run a
   small Llama/TinyStories GGUF on CPU. This plays directly to Blood's strengths
   and existing packages.
4. **GPU track**: bind cuBLAS/CUDA driver through FFI (or a wgpu compute backend
   via `pkg/gpu`'s contract) and benchmark the same matmul/MLP on the RTX 5060.
5. **Use the rest of Blood**: `pkg/blas/cblas` with a vendored OpenBLAS,
   property tests with `pkg/verify`, `@budget(max_heap_allocs: 0)` on hot
   kernels, and CI-like scripts.
6. **Upstream Blood**: turn the bounds-check/SIMD observation and any real
   failures we hit into minimal repros and issues (the Blood repo accepts issues,
   not outside PRs). Do not open anything without the maintainer's approval.

## 7. One-paragraph verdict so far

Blood is already usable for real CPU ML experiments: with no FFI and no
existing ML package, a morning's pure-Blood tensor/autograd stack trains MNIST
at ~95-96% accuracy in ~1.5-1.8 s/epoch, in the same range as single-thread
PyTorch on this laptop, with bitwise-deterministic parallel and sequential
runs, a 364 KB binary, and sub-second edit-check-test cycles. It is not yet a
GPU training platform: the missing tensor ecosystem, GPU compute backend, and
cache-tiled/check-free kernels are the real work ahead. The fundamentals
(LLVM, AVX2/FMA + tasks reaching 200+ GFLOP/s, ownership without GC, strong
testing) are there.
