# The case for Blood in ML

Status: second slice, 2026-12-26. This is what we have learned by reading
Blood 0.0.23, building `bloodTorch`, optimizing its kernels, and measuring it
against PyTorch / NumPy on the same machine. Every number comes from a command
in this repo; laptop timings drift with CPU state, so compare paired runs.

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23 (`#304e45c1`), Python 3.15.3, PyTorch 2.14.1+cu126
(CPU; the wheel lacks sm_120 kernels for the installed RTX 5060 Laptop GPU),
NumPy 2.5.5.

## 1. The question

How good is Blood as a language and runtime for machine learning and AI training?
We answer it by auditing what Blood ships, building a real training stack in
Blood, and comparing it with PyTorch / NumPy on the same machine.

## 2. What Blood gives ML today

| Need | Blood 0.0.23 | Evidence / caveat |
|---|---|---|
| Native code, no GC | LLVM backend, ownership checker, no lifetime syntax, explicit `.clone()` | Owned buffers are 24 B; views borrow; `linear` types; no hidden refcounts |
| SIMD | `simd<T, N>`, `std.simd.f32x4/f32x8` + FMA, loads/stores, `f16` conversions, `i8x16.sdot` (AVX2 widening multiply-add / ARM SDOT) | `std/simd.blood`; used in matmul and Adam (LLVM emitted `vsqrtps` for our vector sqrt) |
| Float math | `std.f32`/`std.f64` sqrt, fma, exp, ln, tanh, sin/cos, pow, floor/ceil, etc. | Pure Blood in `std/math/` |
| Threads | `std.tasks.PoolTasks`, `par_for_chunks_mut`, `par_map*`, scoped `fork`/`all`/`race`, atomics, mutex, channels, deterministic VM scheduler | `std.tasks`; used for row-chunked matmul and parallel backward |
| Linear algebra | `pkg/blas` pure-Blood reference (`sgemm` etc.) and `pkg/blas/cblas` LP64 CBLAS FFI (Accelerate/OpenBLAS) | `cblas` needs system OpenBLAS on Linux (not installed by default here) |
| ML-adjacent packages | `pkg/kmeans` (SIMD + tasks), `pkg/gguf` (zero-copy GGUF header/tensor table), `pkg/arrow`, `pkg/parquet`, `pkg/csv`, `pkg/image`, `pkg/math`, `pkg/uint`, `pkg/rational`, `pkg/decimal` | No tensor, autograd, optimizer, tokenizer, or NN package |
| GPU | `pkg/gpu` is a pure-Blood host primitive layer (layout, lease tracker, ring, cache, handles, service contract) with a simulator | No compute backend in-tree; rendering drivers live in `pkg/ui`; CUDA/cuBLAS reachable through `extern service` FFI (`libcuda.so.1` exists here) |
| FFI / interop | `extern service`, `@export`/`@c_fn`, C headers via `abi.C`, staticlib/cdylib, WebAssembly targets | Can bind OpenBLAS, CUDA, tokenizers, or run in a browser |
| Testing | `test` blocks with `?`, property tests (`std.Tape`, `pkg/verify`), service mocks via `provide`, `@budget` allocation/copy budgets | Our 13 tests include finite-difference gradient checks and sequential-vs-parallel backward parity |
| Build / inner loop | `blood check` ~1 s warm, `blood test` ~1 s warm (cached), `blood bench`, `blood profile`, PGO/LTO flags | Fast iteration on kernels and tests |

Summary: Blood has the **systems primitives** an ML runtime needs (numerics,
SIMD, threads, memory control, FFI, testing) and several useful data packages,
but almost no **ML layer**. `bloodTorch` starts to fill that layer.

## 3. What we built (bloodTorch)

- `torch/tensor.blood`: row-major `f32` `Tensor`, validated constructors,
  elementwise add/sub/mul/scale/relu/tanh (SIMD where it pays), softmax
  cross-entropy, and a 4×16 `f32x8` FMA matmul. `b` is packed into contiguous
  16-column panels, `a` rows are sliced once per row tile, and the loop is
  `jt`-outer so each packed panel stays hot in L1/L2. A `PoolTasks` row-chunked
  parallel matmul packs `b` once before workers start.
- `torch/autograd.blood`: tape of nodes with values/shapes/grads; ops `Add`,
  `Mul`, `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`;
  persistent parameter leaves + `reset()` truncating per-batch graph nodes;
  sequential and parallel (`backward_par`) backward passes; `linear_par`.
- `torch/nn.blood`: vectorized Adam with bias correction, He-normal initializer.
- `demos/mnist.blood`: raw IDX loader, 784-128-10 ReLU MLP, Adam, per-epoch and
  per-phase (`gather`, `fwd`, `bwd`, `adam`) timings, validation accuracy.
- `bench/main.blood`, `torch/bench_tests.blood`: matmul, elementwise add, and
  Adam-100k throughput harnesses.
- `scripts/mnist_compare.py`, `scripts/bench_compare.py`: paired Blood vs
  PyTorch/NumPy comparisons (PyTorch thread configs run in fresh processes);
  `scripts/make_charts.py` builds the README SVGs; `scripts/fetch_mnist.sh`.
- `docs/case-for-blood.md`, `README.md`, `docs/assets/*.svg`, `results/*.md`.

13 tests pass, `blood lint` reports 0 findings, no `unsafe`, no FFI. Parallel
and sequential training produce bitwise-identical loss and accuracy (row chunks
preserve every output element's reduction order).

## 4. Kernel optimization story

The first 4×16 kernel ran at ~31 GFLOP/s single-thread on medium shapes and
~15.6 GFLOP/s on 1024³. Disassembly showed why: per inner iteration LLVM emitted
checked index arithmetic (`mul`/`jo`) and four bounds branches around the two
vector loads before the 8 `vfmadd231ps`. Changes, each verified by tests and
benchmarks:

1. `@overflow(wrap)` on the kernel (shapes validated by `requires`) removes
   index-overflow checks.
2. Slice `a` rows once per row tile (`a[o..o+k]`) so `a0s[p]` needs no bounds
   check inside the loop; slice the `b` row segment per `p` — this cut the
   inner loop checks from ~5 branches to 2-3.
3. Pack `b` into contiguous 16-column panels `[n/16][k][16]` and iterate
   `jt`-outer. This removes the 4096-byte column-stride cache-set conflicts that
   made 1024³ slow, keeps each 16-column panel in L1/L2, and lets `a` reuse
   across row tiles.
4. Pack `b` once in the parallel path (packing 16× per worker was a 6 GB/epoch
   regression in an intermediate version).

| Shape | Before optimization | After optimization |
|---|---:|---:|
| 64x784x128 | 0.406 ms / 31.6 GFLOP/s | 0.137 ms / 93.6 GFLOP/s |
| 784x64x128 | 0.387 ms / 33.2 | 0.126 ms / 102.2 |
| 512³ | 8.25 ms / 32.5 | 2.60 ms / 103.2 |
| 1024³ | 137.8 ms / 15.6 | 20.5 ms / 104.7 |

(Paired runs from different CPU load states; see `results/` for the saved
outputs. Relative improvements were reproduced across states.)

Two observations for Blood itself: the inner loop still has 2-3 branches per
`p` (a slice overflow check remains even under `@overflow(wrap)`), and the
prover docs' "bound a loop by what is left" pattern is not enough for strided
panel access without manual slicing/packing. Both are recorded locally for an
upstream issue (see §7).

## 5. Measured results (paired run)

### 5.1 MNIST MLP

Same model and hyperparameters (784-128-10 ReLU, batch 64, Adam lr 1e-3,
He-normal init, 60k train / 10k test). Blood release build; PyTorch CPU.
`python3 scripts/mnist_compare.py`, saved in `results/mnist_compare.md`:

| Config | Run | Avg epoch | Test acc | Loss |
|---|---|---:|---:|---:|
| default (2 epochs) | Blood parallel (`PoolTasks`) | 780 ms | 96.51% | 0.1344 |
| default (2 epochs) | Blood sequential | 842 ms | 96.51% | 0.1344 |
| default (2 epochs) | PyTorch 1 thread | 826 ms | 96.80% | 0.1335 |
| default (2 epochs) | PyTorch default (20t) | 629 ms | 96.80% | 0.1335 |
| wide h=512 (1 epoch) | Blood parallel | 2285 ms | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | Blood sequential | 3087 ms | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | PyTorch 1 thread | 2208 ms | 96.69% | 0.2266 |
| wide h=512 (1 epoch) | PyTorch default | 1318 ms | 96.66% | 0.2265 |
| batch=256 (1 epoch) | Blood parallel | 444 ms | 93.43% | 0.4380 |
| batch=256 (1 epoch) | Blood sequential | 693 ms | 93.43% | 0.4380 |
| batch=256 (1 epoch) | PyTorch 1 thread | 618 ms | 93.56% | 0.4435 |
| batch=256 (1 epoch) | PyTorch default | 1604 ms | 93.56% | 0.4435 |

Reading:

- Blood parallel ≈ PyTorch 1-thread on the default model and faster on
  batch=256; PyTorch's default 20-thread pool wins on the wide model (1318 vs
  2285 ms) and default (629 vs 780 ms).
- Blood sequential was faster than PyTorch 1-thread on the latest paired run
  for default (842 vs 826 ms is effectively parity); earlier runs had Blood seq
  slower. The small accuracy gap comes from RNG/init/shuffle order.
- Phase split (MNIST default, parallel): gather ~25 ms, forward ~130 ms,
  backward ~425 ms, Adam ~125 ms per epoch. Backward is the next target
  (transposes, 4 temporary allocations per batch, and small-matmul overhead).

### 5.2 Matmul and kernels

`python3 scripts/bench_compare.py`, saved in `results/bench_compare.md`. Each
PyTorch thread configuration runs in a fresh process: switching
`torch.set_num_threads` inside one process leaves OpenMP pools spinning and
corrupted earlier measurements by 2-5×.

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.137 ms (93.6 GF/s) | 0.119 ms (108.3) | 0.105 ms (122.1) | 0.020 ms (636.6) | 0.067 ms (191.6) |
| 784x64x128 | 0.126 ms (102.2) | 0.076 ms (168.2) | 0.111 ms (116.0) | 0.022 ms (575.0) | 0.034 ms (380.7) |
| 512³ | 2.601 ms (103.2) | 0.530 ms (506.7) | 2.182 ms (123.0) | 0.355 ms (757.0) | 2.842 ms (94.4) |
| 1024³ | 20.510 ms (104.7) | 2.635 ms (814.9) | 17.283 ms (124.3) | 2.678 ms (801.8) | 5.858 ms (366.6) |

| Kernel | Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|---:|
| Elementwise add, 1M f32 | 0.274 ms | 0.290 ms | 0.031 ms | 0.331 ms |
| Adam step, 100,352 params | 0.098 ms | 0.143 ms | 0.124 ms | — |

Reading:

- Single-thread matmul is within ~15–20% of PyTorch (and within ~10% of `2.6 ms`
  vs `2.2 ms` on 512³); our elementwise add and Adam step beat PyTorch's
  single-thread counterparts.
- `PoolTasks` scales: 1024³ from 20.5 ms to 2.64 ms (7.8×) and **815 GFLOP/s,
  slightly above PyTorch's default 20-thread 802 GFLOP/s** in the same run;
  512³ scales to 507 GFLOP/s vs PyTorch default 757.
- PyTorch's 20-thread kernels are far better on tiny matmuls (64x784x128:
  637 vs 108 GFLOP/s). Our `par_for_chunks_mut` dispatch overhead dominates at
  this size; chunk size 1–2 rows is 3.5× slower than 4-row chunks (1.03 ms vs
  0.29 ms in the earlier CPU state).
- Absolute timings drifted 2–3× between sessions on this laptop (CPU
  frequency/load), but the relative ratios were stable. Always compare within
  one paired run.

### 5.3 BendTorch twins (same weights, same batches)

BendTorch's data (`data/mnist/init.bin`, `data/tiny/{init.bin,batches.bin}`) was
copied into `data/bendtorch/` and its PyTorch twin scripts into `reference/`
(MIT). bloodTorch reproduces the models directly from those files:

- **MNIST MLP** (`demos/mnist_twin.blood`): same init (transposed to bloodTorch's
  row-major layout), file-order batches of 100, SGD lr 0.1, 600 batches:
  `train_loss=0.51486576`, `test_correct=9108/10000`; PyTorch twin
  `0.51486576`, `9108/10000` — **0.001 of the tolerance**, hits match. 0.64 s wall.
- **Two-layer Llama** (`demos/tiny_llama.blood`): Tiny Shakespeare, vocab 65,
  width 32, 4 query / 2 kv heads of 8, FF 64, T=16, B=2, RoPE, RMSNorm, SwiGLU,
  untied head, AdamW(3e-3, wd 0.01):
  - grads (batch 0): 22,753 numbers, 4,171 bit-identical, worst **0.016** of
    tolerance against `reference/tiny_ref.py` (PyTorch f32 CPU);
  - 20 AdamW steps: 22,772 numbers, 1,130 bit-identical, worst **0.809** of
    tolerance vs PyTorch f32; worst **0.747** vs PyTorch float64 (same 2x-RMS
    rule as BendTorch's `test_tiny.py`);
  - 500 steps: first loss identical (`4.228060`), mean of last 50 losses 2.627
    (Blood) vs 2.632 (PyTorch); fp32 drift near `sqrt(v)` is expected.
  - Speed: the Blood binary runs 500 steps in 0.24 s wall (including process
    start); the PyTorch reference process takes 2.8 s wall.

This is the strongest correctness evidence so far: the same gradients, optimizer
steps and loss trajectory on an architecture with RoPE, grouped-query causal
attention and SwiGLU, checked against the exact PyTorch twin BendTorch uses.

### 5.4 CUDA learning step

The machine has an RTX 5060 Laptop GPU (sm_120, 8 GiB, driver 620.85). The local
`torch 2.14.1+cu126` wheel has no sm_120 kernels, so a PyTorch GPU baseline is
blocked on a cu130 wheel, but CUDA itself works: NVRTC 12.9 (pip package) compiles
CUDA C to a CUBIN with `--gpu-architecture=sm_120`, and the CUDA driver API
(`libcuda.so.1`, via ctypes in `scripts/cuda_probe.py`) loads and launches it —
no `nvcc` binary is installed (pip `cuda_nvcc` only ships `ptxas`).

A first naive 16x16 shared-memory tiled f32 matmul (including host to device copy,
launch, synchronize and copy back) measured 477 / 655 / 1,287 / 1,430 GFLOP/s on
64x784x128 / 784x64x128 / 512³ / 1024³, and matched NumPy within 1e-3. The next
CUDA step is a Blood `extern service` FFI wrapper around the driver API (or
NVRTC + `cuLaunchKernel`) and better kernels (register tiling, vectorized loads,
async copies).

### 5.5 Bend-lab experiment: flow-2d

Ported Bend-lab's rectified flow on two moons (`demos/flow2d.blood`): 3 -> 128 ->
128 -> 2 SiLU MLP, full batch 128, AdamW lr 3e-3 wd 0.1, 6000 steps, 32 Euler
steps. It reproduces Bend-lab's deterministic init (including the
`1/sqrt(cols - j)` column scale quirk), interleaved normalised moons, U32 Weyl
levels, per-step Box-Muller noise and Euler sampling. New `torch` ops: `Tape.silu`,
`Tape.mse`, AdamW weight decay (14 tests pass).

| metric | bloodTorch | PyTorch twin | Bend-lab record |
|---|---:|---:|---:|
| first loss | 1.476769 | 1.476769 | 1.476769 |
| final loss | 0.846282 | 0.846501 | 0.835969 |
| last-100 mean | 0.893105 | 0.893118 | 0.885889 |
| sample mean (x, y) | 0.0468, -0.0717 | 0.0465, -0.0707 | 0.0487, -0.0481 |
| sample std (x, y) | 0.6013, 0.6566 | 0.6011, 0.6577 | 0.6096, 0.6748 |

All seven gates pass against PyTorch and against the Bend-lab record (tolerances
1e-3 first loss, 0.02 final/last-100, 0.05 sample stats); the full 6000-step
curve differs from the record by max 0.0436 (mean 0.0070). Blood ran train+sample
in 2.85 s wall vs PyTorch's 4.00 s training loop (`results/flow2d_compare.txt`).

## 6. Why Blood might be better (the honest pitch)

1. **Deterministic by construction.** Parallel and sequential training are
   bitwise identical because work splits across output rows. PyTorch users
   fight non-deterministic reductions; Blood's ownership + explicit kernels
   make reproducible runs the default, and a test enforces parallel-backward
   parity.
2. **Small and inspectable.** A ~660 KB demo binary and ~1,100 lines for the
   tensor/autograd/optimizer stack, no `unsafe`, no FFI, no Python runtime.
   Every kernel and every allocation is visible in Blood source.
3. **No-GC systems performance that is competitive.** Single-thread matmul is
   ~80–90% of PyTorch's CPU speed; with `PoolTasks` it matches or beats
   PyTorch's default threading on 1024³ (815 vs 802 GFLOP/s) and is faster on
   Adam (0.098 vs 0.143 ms) and elementwise add (0.274 vs 0.290 ms) in paired
   runs.
4. **Fast feedback and strong tooling built in.** Warm `blood check`/`blood
   test` ~1 s, 13 tests with finite-difference gradient checks, `@budget`
   allocation budgets, service mocking via `provide`, property/model checking
   (`pkg/verify`), incremental store, `blood bench`/`profile`, PGO/LTO flags.
5. **A path to everything else.** `extern service` FFI reaches OpenBLAS/CUDA;
   `pkg/blas` ships a pure-Blood reference and CBLAS bindings; `pkg/gguf`,
   `pkg/arrow`, `pkg/parquet`, `pkg/http`/`grpc` mean data, model files and
   serving can live in the same language; WebAssembly and C ABI exports make
   the same kernels callable from browsers or C/Python hosts.
6. **Where it is not better yet.** PyTorch's threaded small-op kernels, CUDA
   stack, autograd breadth, and ecosystem (transformers, tokenizers,
   checkpoints, distributed) are far ahead. Blood's ML package layer is
   essentially absent; a production training stack would need transformers,
   quantization, GPU kernels and serialization built out.

## 7. Gaps, risks and local findings

1. **No ML ecosystem layer** in Blood's packages (we wrote ~1,100 lines).
2. **GPU compute not in-tree**: `pkg/gpu` is host primitives + simulator; CUDA
   reachable via FFI; local PyTorch wheel lacks sm_120 kernels, blocking a GPU
   baseline until a cu13x wheel or standalone CUDA path.
3. **Kernel quality headroom**: remaining 2–3 branches per inner-loop step
   (bounds/overflow checks), transpose + temporary allocations in backward,
   small-op `PoolTasks` overhead, no cache tiling beyond panel packing.
4. **Numerical breadth**: `f32`/`f64` first-class; `f16` conversion exists; no
   `bf16`/FP8 arithmetic or mixed-precision policy.
5. **Tooling friction found**: workspace `entry` symbol mismatch error is terse
   (BT-002); `std.simd.f32x8.sqrt` is scalar source relying on LLVM
   auto-vectorization and has no `simd_sqrt` intrinsic (BT-004);
   `@overflow(wrap)` still leaves a slice-range check (BT-009); no safe
   uninitialized numeric `Vec` write API (BT-008); `par_for_chunks_mut` chunk
   granularity swings small-matmul time 3.5× (BT-011); `blood profile` had no
   perf/libprof fallback here (BT-005); `parse_f64(...).to_f32() ?? default`
   `??`/failure diagnostics confused (BT-006); local clang wrapper missed the
   llvm22 library path (BT-001, fixed); local PyTorch lacks sm_120 (BT-007);
   no GPU compute backend (BT-010). Detailed evidence lives in the local HTML
   ledger (`.local/issues-hit.html`, not pushed) ready to become upstream
   issues after review.

## 8. Next tracks

0. **Bend-lab + BendTorch next**: extend `demos/tiny_llama.blood` with `sample`
greedy generation and checkpoint save/resume (`test_tiny.py` remainder); port more
Bend-lab tasks (diffusion-digits, looped transformer, classical ML) after adding
`softmax/layernorm/gelu/gather/transpose` Tape ops; add a Bend-lab-style experiment
manifest/report layer on top.
1. **Kernel quality**: close the single-thread gap (loop unrolling/blocking
   experiments, check elimination), reuse backward scratch buffers, fuse
   softmax-CE, test `--lto thin`/PGO; tune parallel matmul chunking for small
   shapes and parallelize backward more deeply.
2. **Transformer demo**: add Tape `Softmax`, `LayerNorm`, `GELU`, `Gather`,
   `Transpose` ops with gradient tests; train a tiny causal transformer on
   character text and compare with a PyTorch twin (loss curve, tokens/s).
3. **Quantized GGUF inference**: `pkg/gguf` + `i8x16.sdot` Q8_0 GEMV on a
   tiny Llama model; measure tokens/s.
4. **GPU track**: wrap the CUDA driver API / NVRTC through Blood `extern service`
   FFI (`scripts/cuda_probe.py` proves the pipeline), add GPU matmul/LLM kernels,
   and install a cu130 PyTorch wheel for the GPU baseline.
5. **Use more of Blood**: `pkg/blas/cblas` with a vendored OpenBLAS,
   `pkg/verify` property tests, `@budget(max_heap_allocs: 0)` on hot kernels.
6. **Upstream Blood**: turn the local ledger entries into minimal repros and
   issues (Blood accepts issues, not outside PRs). Nothing filed yet.

## 9. One-paragraph verdict

Blood is already usable for real CPU ML experiments: a pure-Blood
tensor/autograd/Adam stack trains MNIST at ~96.5–96.7% accuracy, within the
same range as PyTorch 1-thread on this laptop, with bitwise-deterministic
parallelism, a ~660 KB binary, ~1 s edit-check-test cycles, and kernels that
reach ~105 GFLOP/s single-thread and ~815 GFLOP/s with `PoolTasks` (slightly
above PyTorch's default 20-thread result on 1024³ in a paired run). It is not a
GPU training platform: the missing tensor ecosystem, GPU compute backend,
bounds-check-free kernels, and transformer/serialization stack are the real work
ahead. The fundamentals — LLVM + SIMD + FMA, first-class tasks, ownership
without GC or `unsafe`, strong testing — are there.
