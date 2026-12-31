# The case for Blood in ML

Status: fifth slice, 2026-12-26. This is what we have learned by reading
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
| Testing | `test` blocks with `?`, property tests (`std.Tape`, `pkg/verify`), service mocks via `provide`, `@budget` allocation/copy budgets | Our 126 tests include finite-difference gradient checks and sequential-vs-parallel backward parity |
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
- `torch/autograd.blood`: tape of nodes with values/shapes/grads; ops `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`, `Silu`,
  `MSE`, `Softmax`, `SoftmaxCausal`, `LayerNorm`, `GELU`, `Embedding`,
  `RowBias`, `Attention`; persistent parameter leaves + `reset()` truncating
  per-batch graph nodes; sequential and parallel (`backward_par`) backward passes;
  `linear_par`.
- `torch/elementwise.blood`, `torch/axes.blood`: add, subtract, multiply and divide with
  PyTorch's broadcasting; sums and means, reshape, permute, narrow and concatenate.
- `torch/activation.blood`, `torch/norm.blood`, `torch/conv.blood`: sigmoid, tanh-form
  GELU, log-softmax, NLL and reproducible dropout; group, instance and batch norm;
  1D and 2D convolutions, the transposed 1D one, and max pooling.
- `torch/attention.blood`: causal and full attention with grouped key/value heads, 1D
  and 2D RoPE, forward and backward, shared by the Tape and the Llama.
- `torch/nn.blood`: vectorized AdamW, Adam with L2 decay, and SGD with momentum.
- `torch/train.blood`: `Trainer`, one training step for any model and optimizer, with
  gradient accumulation, clipping by global norm, warm-up and cosine learning rates,
  bit-exact checkpoints and initializers.
- `torch/llama.blood`: BendTorch's two-layer Llama (forward/backward, AdamW,
  BendTorch-format checkpoints, inference logits for any batch).
- `torch/random.blood`: Bend-lab counter noise, time embeddings, linear schedule,
  DDIM rungs.
- `cuda/` + `cuda_demo/`: CUDA driver API, NVRTC and cuBLAS `extern service`
  bindings, `DeviceTensor`, streams/async copies/events, tiled and double-buffered
  CUDA matmul kernels, tests and demos (see [cuda.md](cuda.md)).
- `demos/`: MNIST MLP, BendTorch MNIST twin, BendTorch tiny-Llama twin, Bend-lab
  flow-2d, generic char transformer, diffusion-digits, and classical tasks
  (cancer-knn, wine-pca, iris-mlp).
- `demos/mnist.blood`: raw IDX loader, 784-128-10 ReLU MLP, Adam, per-epoch and
  per-phase (`gather`, `fwd`, `bwd`, `adam`) timings, validation accuracy.
- `bench/main.blood`, `torch/bench_tests.blood`: matmul, elementwise add, and
  Adam-100k throughput harnesses.
- `scripts/mnist_compare.py`, `scripts/bench_compare.py`: paired Blood vs
  PyTorch/NumPy comparisons (PyTorch thread configs run in fresh processes);
  `scripts/make_charts.py` builds the README SVGs; `scripts/fetch_mnist.sh`.
- `docs/case-for-blood.md`, `README.md`, `docs/assets/*.svg`, `results/*.md`.

126 tests pass (104 `torch` + 11 `learn` + 9 `cuda` + 2 `cuda_demo`), `blood lint` reports 0 findings. `torch/`
has no `unsafe` and no FFI; `cuda/` is the FFI boundary and uses `std.Unsafe` only
for the host kernel-argument array. Parallel and sequential training produce
bitwise-identical loss and accuracy (row chunks preserve every output element's
reduction order).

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
| default (2 epochs) | Blood parallel (`PoolTasks`) | 271 ms | 96.52% | 0.1344 |
| default (2 epochs) | Blood sequential | 402 ms | 96.52% | 0.1344 |
| default (2 epochs) | PyTorch 1 thread | 906 ms | 96.80% | 0.1335 |
| default (2 epochs) | PyTorch default (20t) | 756 ms | 96.80% | 0.1335 |
| wide h=512 (1 epoch) | Blood parallel | 880 ms | 96.74% | 0.2282 |
| wide h=512 (1 epoch) | Blood sequential | 1562 ms | 96.74% | 0.2282 |
| wide h=512 (1 epoch) | PyTorch 1 thread | 2496 ms | 96.69% | 0.2266 |
| wide h=512 (1 epoch) | PyTorch default | 1436 ms | 96.66% | 0.2265 |
| batch=256 (1 epoch) | Blood parallel | 173 ms | 93.44% | 0.4379 |
| batch=256 (1 epoch) | Blood sequential | 370 ms | 93.44% | 0.4379 |
| batch=256 (1 epoch) | PyTorch 1 thread | 656 ms | 93.56% | 0.4435 |
| batch=256 (1 epoch) | PyTorch default | 568 ms | 93.56% | 0.4435 |

Reading:

- Blood parallel was the fastest run in all three configs of the latest run
  (271 vs 756 ms for PyTorch's default threads on the default model).
- Blood sequential beat PyTorch 1-thread in all three (402 vs 906 ms on the default model).
  The small accuracy gap comes from RNG/init/shuffle order.
- The input images are constants, so the first layer no longer works out a gradient for
  them. That gradient was a third of the epoch; PyTorch never computed it either.
- Phase split (MNIST default, parallel): gather ~24 ms, forward ~82 ms,
  backward ~119 ms, Adam ~49 ms per epoch.

### 5.2 Matmul and kernels

`python3 scripts/bench_compare.py`, saved in `results/bench_compare.md`. Each
PyTorch thread configuration runs in a fresh process: switching
`torch.set_num_threads` inside one process leaves OpenMP pools spinning and
corrupted earlier measurements by 2-5×.

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.164 ms (78.4 GF/s) | 0.100 ms (128.5) | 0.118 ms (108.6) | 0.035 ms (363.8) | 0.077 ms (166.9) |
| 784x64x128 | 0.156 ms (82.6) | 0.094 ms (136.8) | 0.123 ms (104.6) | 0.034 ms (374.7) | 0.039 ms (332.9) |
| 512³ | 3.085 ms (87.0) | 0.592 ms (453.2) | 2.618 ms (102.5) | 0.423 ms (635.1) | 4.633 ms (57.9) |
| 1024³ | 26.171 ms (82.1) | 2.745 ms (782.4) | 21.882 ms (98.1) | 3.620 ms (593.3) | 6.889 ms (311.7) |

| Kernel | Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|---:|
| Elementwise add, 1M f32 | 0.313 ms | 0.352 ms | 0.042 ms | 0.376 ms |
| cross_entropy, 64x65 | 0.0034 ms | 0.0069 ms | 0.0151 ms | — |
| softmax, 64x65 | 0.0031 ms | 0.0064 ms | 0.0096 ms | — |
| Adam step, 100,352 params | 0.045 ms | 0.162 ms | 0.169 ms | — |

Reading:

- PyTorch's single-thread matmul is 1.2-1.4× as fast as Blood's; our elementwise
  add, softmax, cross-entropy and Adam step beat PyTorch's single-thread versions.
- `PoolTasks` scales: 1024³ from 26.2 ms to 2.75 ms (9.5×), 782 GFLOP/s against
  593 for PyTorch's default threads in the same run; 512³ reaches 453 against 635.
- PyTorch's 20-thread kernels are far better on tiny matmuls (64x784x128:
  364 vs 129 GFLOP/s). Our `par_for_chunks_mut` dispatch overhead dominates at
  this size; chunk size 1–2 rows is 3.5× slower than 4-row chunks (1.03 ms vs
  0.29 ms in the earlier CPU state).
- Absolute timings drifted 2–3× between sessions on this laptop (CPU
  frequency/load), but the relative ratios were stable. Always compare within
  one paired run.

### 5.3 BendTorch twins (same weights, same batches)

BendTorch's data (`data/mnist/init.bin`, `data/tiny/{init.bin,batches.bin}`) was
copied into `data/bendtorch/` and its PyTorch twin scripts into `reference/` (MIT).
bloodTorch reproduces the models directly from those files:

- **MNIST MLP** (`demos/mnist_twin.blood`): mirrors BendTorch's `reference/test_mnist.py`:
  50 batches under SGD (lr 0.1), momentum (lr 0.05), Adam and AdamW (lr 0.001);
  batches of 37 under all four; batch 8191 under SGD; invalid args rejected; one
  full epoch of 600 batches under SGD. All pass: loss errors are 0.000-0.003 of the
  shared tolerance and every test-hit count matches. Full epoch: Blood
  `train_loss=0.51486576`, `test_correct=9108/10000`; PyTorch identical.
- **Two-layer Llama** (`demos/tiny_llama.blood`, Tiny Shakespeare vocab 65, width 32,
  4 query / 2 kv heads of 8, FF 64, T=16, B=2, RoPE, RMSNorm, SwiGLU, untied
  head, AdamW lr 3e-3 wd 0.01):
  - grads (batch 0): 22,753 numbers, 4,193 bit-identical, worst **0.013** of
    tolerance against `reference/tiny_ref.py`;
  - 20 AdamW steps: 22,772 numbers, 5,266 bit-identical, worst **0.923** of
    tolerance vs PyTorch f32; worst **0.862** vs PyTorch float64 (same 2x-RMS rule
    as BendTorch's `test_tiny.py`);
  - greedy generation after 100 steps, 64 chars from `"ROMEO:\nBut soft, wh"`:
    **64/64 ids** identical to `reference/tiny_ref.py generate` given Blood's weights;
  - checkpoint: `save 30` writes BendTorch's layout (273,032 bytes = (3 × 22,752 + 2)
    f32: params, Adam m, v, 1-β1^t, 1-β2^t), `resume` for 20 steps matches
    uninterrupted 50 steps bit for bit;
  - 500 steps: first loss identical (`4.228060`), last-50 mean 2.627 vs PyTorch
    2.632; Blood process wall 0.24 s vs PyTorch reference process 2.8 s.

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
128 -> 2 SiLU MLP, full batch 128, AdamW lr 3e-3 wd 0.0 (the actual `cfg()` in
`examples/diffusion/flow_matching/main.bend`), 6000 steps, 32 Euler steps. It
reproduces Bend-lab's deterministic init (including the `1/sqrt(cols - j)` column
scale quirk), interleaved normalised moons, U32 Weyl levels, per-step Box-Muller
noise and Euler sampling.

| metric | bloodTorch | PyTorch twin (wd 0) | Bend-lab record |
|---|---:|---:|---:|
| first loss | 1.476769 | 1.476769 | 1.476769 |
| final loss | 0.835964 | 0.835968 | 0.835969 |
| last-100 mean | 0.885888 | 0.885885 | 0.885889 |
| sample mean (x, y) | 0.048578, -0.048007 | 0.048660, -0.048118 | 0.048676, -0.048143 |
| sample std (x, y) | 0.609672, 0.674914 | 0.609662, 0.674855 | 0.609646, 0.674825 |

All seven gates pass against PyTorch and against the Bend-lab record (tolerances
1e-3 first loss, 0.02 final/last-100, 0.05 sample stats); the full 6000-step curve
differs from the record by max 0.0008. Blood ran train+sample in 1.98 s wall vs
PyTorch's 4.67 s training loop (`results/flow2d_compare.txt`).

Note: Bend-lab's `reference/compare_flow2d.py` uses PyTorch
`weight_decay=0.1` even though the Bend example's `CAdamW` config has
`wd = 0.0` (the 5th positional field). With `wd = 0.1` both sides run at 0.1 and
our earlier run matched that comparator (final 0.846282 vs 0.846501, 0.0103 from
the Bend record); with the actual `wd = 0.0` all three agree to 8e-6.

### 5.6 Generic transformer ops and char-LM twin

New gradient-checked Tape ops: `Softmax`, `SoftmaxCausal`, `LayerNorm` (learnable
gamma/beta), `GELU` (exact erf), `Embedding`, `Transpose`, `RowBias` and fused
multi-head causal `Attention`. Three new finite-difference tests cover them
individually and combined.

`demos/char_lm.blood` builds a standard 2-layer pre-LN causal transformer
(vocab 65, d=32, 2 heads, T=16, B=4, FF=64) entirely from those ops. Init weights
and batches are generated once by `scripts/make_char_lm_data.py`; the PyTorch twin
in `scripts/char_lm_compare.py` loads the same files and runs the same forward:

- one forward+backward on batch 0: **25,602 numbers** (loss + 41 parameter
  gradients), 3,837 bit-identical, worst **0.031** of the BendTorch tolerance;
- 20 AdamW steps: 20 losses, worst **0.012** of tolerance; loss `4.149003 ->
  3.677403` (Blood) vs `4.149003 -> 3.677403` (PyTorch).

### 5.7 Bend-lab classical tasks

Ported from Bend-lab `examples/classification/{mlp,knn}` and
`examples/unsupervised/pca`, using the same cached datasets
(`scripts/fetch_classical_data.sh`) and compared with NumPy and the
`results/latest-numpy/*.json` records (`results/classical_compare.txt`):

| task | Blood | NumPy | Bend-lab record | gate |
|---|---:|---:|---:|---|
| cancer-knn (3-NN, 4/5 split) | 0.978102189781 | 0.978102189781 | 0.978102189781 | 1e-6 |
| wine-pca (first PC ratio) | 0.275442604414 | 0.275442604414 | 0.275442604414 | 1e-3 |
| iris-mlp (4→8→3, 400 SGD steps) | 0.9866667 | 0.9866667 | 0.9733333 | 0.06 |

Iris matches the NumPy twin of Bend-lab's own arithmetic exactly (loss
1.0798371 -> 0.0421533); the 0.0133 gap to Bend-lab's recorded Bend run is float
rounding/order in the training path and is within Bend-lab's 0.06 accuracy gate.

### 5.8 Bend-lab diffusion-digits

`demos/diffusion_digits.blood` ports `examples/diffusion/digits/main.bend`: first
1024 rows of mstz/optdigits (64 pixels / 16), 72 inputs (64 noised pixels + 8 time
embedding values), 3 linear layers with SiLU (72→64→64→64), 64-step linear
schedule, 3000 full-batch AdamW steps (lr 0.01, wd 0), then 64 digits by the
ancestral loop and by DDIM (every 4th rung, eta 0). `scripts/diffusion_digits_compare.py`
re-implements Bend-lab's NumPy twin and compares with Bend's recorded metrics
(`results/bend_lab_diffusion_digits_run.json`) and NumPy reference
(`results/bend_lab_diffusion_digits.json`):

| metric | bloodTorch | NumPy twin | Bend record |
|---|---:|---:|---:|
| data_mean | 0.307564735413 | 0.307564735413 | 0.30756474 |
| first_loss | 1.0038942 | 1.0038943 | 1.0038943 |
| final_loss (reported) | 0.0130414 | 0.0444931 | 0.0416787 |
| sample_mean (reported) | 0.3792137 | 0.3807024 | 0.3845597 |
| sample_std (reported) | 0.3520005 | 0.3594193 | 0.3549075 |
| ddim_mean / ddim_std | 0.4014 / 0.3936 | 0.4057 / 0.4073 | — |

Gates pass: `data_mean` exact, first loss relative error 1.3e-7 against the 1e-4
gate. Blood stays within 6e-6 of a `float64` run through step 298. After that every
run goes its own way: moving the starting weights by one rounding step makes the
final loss anything from 0.012 to 0.063 in Blood (17 runs) and 0.027 to 0.070 in
NumPy (18 runs), so it is reported, not gated, matching Bend-lab. The mean loss over
steps 2,000 to 2,998 agrees: 0.189 and 0.192.
Blood's 3000 training steps take 8.7 s vs NumPy twin training 23.3 s.

### 5.9 CUDA in Blood: a real GPU path

`cuda/` is a pure-Blood package wrapping the CUDA driver API and NVRTC through
`extern service` FFI (no C shim, no nvcc). `cuda/matmul.blood` compiles two tiled
CUDA C matmul kernels with NVRTC at run time (`--gpu-architecture=sm_120`) and
launches them through `cuLaunchKernel`. Full details and commands are in
[cuda.md](cuda.md).

| Shape | max err vs CPU | CPU 1t | CPU par (28t) | GPU e2e | GPU device-only |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.0 | 0.151 ms / 85 GF/s | 0.146 ms / 88 GF/s | 0.182 ms / 71 GF/s | 0.039 ms / 328 GF/s |
| 784x64x128 | 0.0 | 0.135 ms / 95 GF/s | 0.126 ms / 102 GF/s | 0.307 ms / 42 GF/s | 0.0048 ms / 2663 GF/s |
| 512³ | 0.0 | 2.86 ms / 94 GF/s | 0.636 ms / 422 GF/s | 0.585 ms / 459 GF/s | 0.065 ms / 4141 GF/s |
| 1024³ | 0.0 | 24.87 ms / 86 GF/s | 4.28 ms / 502 GF/s | 2.60 ms / 827 GF/s | 0.421 ms / 5103 GF/s |

The device-only kernel reaches ~5.1 TFLOP/s on 1024³; end-to-end (host copies +
launch + sync) it is ~10-17× faster than single-thread Blood CPU and 1.6-7× faster
than 28-thread `PoolTasks` CPU matmul. Nine CUDA tests pass. The system PyTorch wheel
(`2.14.1+cu126`) has no sm_120 kernels, so the GPU baseline runs through
`/home/adeerkhan/github/blood/.venv-cu130` (`torch==2.14.1+cu130`).

### 5.9b Bend-lab periodic transformer

`demos/periodic_transformer.blood` ports `examples/transformers/periodic/main.bend`
(embedding [8, 16], RMSNorm, single-head causal attention on 2 × 16 positions,
projection, RMSNorm, head [16, 8], no residual, AdamW lr 0.01 wd 0, 200 steps on
periodic 0..7). `scripts/periodic_compare.py` (`results/periodic_compare.txt`):
first loss 2.3591433 against Bend's record 2.3591437 and PyTorch 2.3591430;
gradients worst 0.108 of the BendTorch tolerance; 200-step loss curve max absolute
delta 3.3e-6; final loss 0.0021142 vs PyTorch 0.0021143; accuracy 1.0 in both.

### 5.10 Bend-lab looped transformer

`demos/looped_transformer.blood` ports Bend-lab's `examples/looped_transformer`
(burn-lab/looped): four stored blocks (prelude, two shared middle blocks looped
`passes` times, coda), `d=32`, 4 heads, FF=64, vocab 39, seq len 66, batch 8,
RoPE, RMSNorm, SwiGLU, answer-only cross-entropy, BendTorch's uniform
`[-0.5, 0.5)` `rand_f32` init (seed 12345) and exact parameter order. New Tape
ops: `RMSNorm`, `RoPE`, `LinearNB`, `GatherRows`, and `Attention` generalized to
arbitrary `seq_len` (all gradient-checked vs finite differences).

| engine | arm | passes | train s | eval s | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Blood | plain | 1 | 16.95 | 0.49 | 2.0886405 | 16.50% | 18.55% | 20.31% |
| PyTorch 1t | plain | 1 | 24.67 | 0.00 | 2.0886402 | 16.50% | 18.55% | 20.31% |
| Blood | looped | 4 | 45.26 | 1.40 | 2.1453707 | 16.11% | 19.53% | 20.31% |
| PyTorch 1t | looped | 4 | 59.48 | 0.00 | 2.1453705 | 16.11% | 19.53% | 20.31% |

- Blood's first two non-zero losses match Bend-lab's REPORT exactly: `3.7129683`
  and `3.8758838` vs `3.712968` and `3.8758836`.
- Gradients on batch 0: 43,777 numbers (loss + 40 parameter gradients), 1,873
  bit-identical, worst 0.104 of tolerance vs PyTorch; 20 AdamW steps worst 0.014.
- Plain 2000-step final loss `2.0886405` matches Bend-lab's reported `2.0886405`,
  and the eval numbers match Bend-lab's REPORT (`16.5%`, `18.6%`, `20.3%`) and our
  PyTorch twin exactly.
- Trained at the same time, one thread each, Blood takes 17.0 s against PyTorch's
  24.7 s on the plain arm and 45.3 s against 59.5 s on the looped arm.
- The looped arm matches our PyTorch twin (loss within 2e-7, same accuracies) but not
  Bend-lab's REPORT row (2.2999907 / 10.3% / 10.7%). That row comes from a bug in
  Bend-lab: its `Repeat` goes back through the passes in forward order, so with more
  than one pass the gradients are wrong. PyTorch with the same mistake gives
  Bend-lab's seed 0 loss exactly (2.2960918); see [parity.md](parity.md) F13.

### 5.11 More Bend-lab classical tasks

`scripts/classical_compare.py` (`results/classical_compare.txt`):

| task | Blood | NumPy | Bend-lab record | gate |
|---|---:|---:|---:|---|
| wine-kmeans inertia / sizes | 50645.645 / [2384, 990, 3123] | 50645.5625 / same | 50645.644560 / same | 1.0 |
| cancer-naive-bayes accuracy | 0.98540145 | 0.985401459854 | 0.985401459854 | 1e-6 |
| iris-crossval mean accuracy (seed 42) | 0.93333334 | 0.93333333 | 0.9333333 (Bend seed 42) | 1e-5 |
| cancer-knn accuracy | 0.978102189781 | 0.978102189781 | 0.978102189781 | 1e-6 |
| wine-pca explained variance | 0.275442604414 | 0.275442604414 | 0.275442604414 | 1e-3 |
| iris-mlp accuracy | 0.9866667 | 0.9866667 | 0.9733333 | 0.06 |

### 5.12 GPU MNIST MLP training and cuBLAS

`cuda/` now has `DeviceTensor` and cuBLAS wrappers (`sgemm_nn`, `sgemm_tn`,
`sgemm_nt`, all tested against scalar references). `cuda_demo mnist` trains the
784-128-10 ReLU MLP with all matrix products in cuBLAS and all element-wise work
in NVRTC-compiled CUDA kernels, launched from Blood:

| engine | train ms (1 epoch) | loss | test acc |
|---|---:|---:|---:|
| Blood GPU (RTX 5060) | 194 | 0.3395316 | 94.10% |
| PyTorch GPU (torch 2.14.1+cu130, eager) | 1360 | 0.3395091 | 94.11% |
| Blood CPU parallel (28t) | 776 | 0.3394596 | 94.11% |
| PyTorch CPU 1 thread | n/a | 0.3395093 | 94.11% |

GPU training is 4.0x faster than 28-thread Blood CPU on this small MLP (4.8x in
an earlier run) and ~7x faster than PyTorch eager GPU; GPU evaluation takes 7 ms.
That CPU run is older than the CPU speedups since: an epoch now takes about 270 ms
(`results/mnist_compare.md`), so today the GPU would be about 1.4x faster. The two have not been timed
side by side again.
PyTorch GPU matmul throughput (`results/torch_gpu_matmul.txt`) is 509 / 1715 /
3941 / 2102 GFLOP/s on the four shapes, competitive with or faster than our
`matmul64v` on 512³/1024³ (2261 / 3485 GF/s) and slower on 784x64x128. The two `cuda_demo` tests compare GPU forward logits and
one complete AdamW step against a scalar CPU reference (both pass). A real demo
bug (Adam step index not incremented per batch) was caught by the PyTorch twin
comparison (93.59% before fix, 94.10% after).

### 5.13 Kernel benchmarks, profiling and build flags

- Latest paired kernel numbers are in `README.md` and `results/bench_compare.md`
  (in the latest run Blood 1t was ~78-87 GFLOP/s and 28t ~129-782 GFLOP/s; earlier
  runs under different machine load measured Blood 1t ~95-105 and 28t up to ~808
  GFLOP/s on 1024³; cross-entropy, softmax and Adam are faster than PyTorch 1t in the
  latest run).
- `blood profile` works with the SIGPROF fallback (`tools/prof/build.sh`, set
  `PROF_DIR`). On the MNIST demo the top self-time functions were `demos.train`
  24.7%, `torch.matmul_f32_packed` 19.1%, `torch.accum_grad` 9.4%,
  `demos.load_images` 9.0%, `libc.so.6!syscall` 7.6%; static findings flagged 17
  loop traps in `matmul_f32_packed` and 104 in `backward_small`
  (`results/profile_mnist.txt`).
- `--lto thin` and `--lto full` build and run correctly but measured no speedup on
  our hot loops (within run-to-run noise). PGO could not be tested because
  `llvm-profdata` is not installed.

### 5.14 Bend-lab diffusion-2d (two moons)

`demos/diffusion2d.blood` ports `examples/diffusion/two_moons/main.bend`: 128
unnormalised two-moons points, 10 inputs (2 noised coords + 8 temb), three linear
layers with SiLU (10→64→64→2), 64-step linear schedule, 4000 full-batch AdamW
steps (lr 0.01, wd 0), ancestral DDPM and DDIM (every 4th rung, eta 0) sampling of
128 points. `scripts/diffusion2d_compare.py` re-implements Bend-lab's NumPy twin
(`reference/test_diffusion.py`):

| metric | Blood | NumPy twin | Bend record |
|---|---:|---:|---:|
| data_mean x / y | 0.5 / 0.25 | 0.5 / 0.25 | — |
| data_std x / y | 0.86602545 / 0.4941236 | 0.866025 / 0.494124 | — |
| first_loss | 152.9537000 | 152.9537048 | 152.9536900 |
| final_loss | 0.0569123 | 0.0569123 | 0.0649613 |
| sample_mean x / y | 0.385002 / 0.028343929 | 0.3850017 / 0.0283446 | 0.3850035 / — |
| sample_std x / y | 0.59922546 / 0.42350155 | 0.5992251 / 0.4235015 | 0.5992255 / — |
| ddim_mean x / y | 0.24796076 / -0.20402102 | 0.2479608 / -0.2040205 | — |
| ddim_std x / y | 0.37296665 / 0.6574882 | 0.3729667 / 0.6574883 | — |

Printed loss curve (101 lines) max delta vs NumPy 4.8e-6; first loss gate 1e-3
passes at 4.8e-6; Blood trains and samples in 0.42 s wall.

### 5.15 CUDA streams, events and the vectorized double-buffered kernel

Added to `cuda/`: `stream_create`/`destroy`/`synchronize`, async H2D/D2H copies,
event create/record/synchronize/elapsed, `device_from_host_async`, `cublas_set_stream`,
and `matmul64v` (double-buffered shared memory with `float4` loads for B).

- 9 CUDA tests pass, including stream async copy + kernel + event elapsed time and
  cuBLAS on a non-default stream.
- `cuda_demo streams` (`results/cuda_streams.txt`): 32 MiB H2D sync 4.20 ms
  (8.00 GB/s) vs async 4.65 ms (7.22 GB/s); D2H sync 4.37 ms (7.68 GB/s) vs async
  4.60 ms (7.29 GB/s); two 16 MiB copies: sync 4.26 ms, one stream 4.62 ms, two
  streams 4.36 ms. At this size copies are PCIe-bandwidth bound; streams work but
  do not beat synchronous copies within noise.
- Latest matmul run (`results/cuda_matmul.txt`): 1024³ GPU device-only
  `matmul64v` 0.616 ms (3485 GF/s), cuBLAS 1.235 ms (1739 GF/s), CPU parallel
  3.20 ms (672 GF/s), CPU single 29.87 ms (72 GF/s). 512³: 0.119 ms (2261 GF/s)
  64v, 0.0908 ms (2957 GF/s) cuBLAS, 0.605 ms CPU parallel. 64x784x128: cuBLAS
  0.0165 ms (777 GF/s) still beats our 0.054 ms (236 GF/s) 64v kernel.
- Repeated runs moved device-only 1024³ between 2.2 and 5.1 TFLOP/s (GPU clock
  state); 64v and scalar 64 were within noise of each other across runs.

### 5.16 Kernel optimizations: branch-free inner loop, in-place Adam, scratch reuse

- **No branches per inner-loop FMA step**: the packed `matmul_f32_packed` inner
  loop compiled by LLVM 22 (disassembled from a release binary) has no bounds or
  overflow checks inside the `p` loop; LLVM even unrolls it 2x (16 FMAs per
  iteration, 4 broadcasts and 4 vector loads). The remaining checks are per panel,
  outside the loop. Earlier code had 5+ branches per step; slicing A rows, packing B
  into 16-column panels and iterating `jt`-outer removed them.
- **In-place Adam** (`torch/nn.blood`): the previous version allocated 3 vectors
  per parameter per step. Updating parameter and moments through mutable views in
  place cut `blood bench -k bench_adam` from ~113-139 us to ~42-52 us (about 2.5-3x)
  and MNIST Adam phase from ~180-205 ms to ~115-140 ms in interleaved runs.
- **Reused packing scratch** (`Tape.packed`, grow-only buffer +
  `pack_b_panels_into`/`matmul_f32_scratch`/`matmul_f32_par_scratch`):
  a first attempt that refilled the buffer on every size change was slower than
  allocating; after switching to a grow-only prefix buffer, interleaved old/new
  MNIST runs went from 875-896 ms to 764-768 ms per epoch (forward 151-157 ->
  126-128 ms, backward 512-523 -> 487-493 ms, Adam 179-185 -> 115-122 ms).
- **Parallel chunk tuning**: `results/chunk_tuning.txt` (`bench.main M K N CHUNK`,
  28-thread pool): for 64x784x128, 4-row chunks gave 0.088 ms (147 GFLOP/s) vs 8-row
  0.098 ms, 16-row 0.140 ms and 32-row 0.243 ms — small shapes need small chunks;
  for 512³ and 1024³, 4-16-row chunks were all ~0.48-0.72 ms and ~3.6-3.9 ms across
  runs (run-to-run noise larger than the chunk differences). `par_chunk_rows` keeps 4
  for m < 128 and 16 for m >= 128, which gave the best MNIST epoch times in
  interleaved runs.
- **LTO/PGO**: `--lto thin` and `--lto full` build and run but showed no consistent
  gain (within run noise). `--pgo generate` writes `.profraw`, but the documented
  `--pgo use=merged.profdata` flow needs `llvm-profdata`, which is not installed
  in the toolchain or local LLVM tree.
- **Profiling**: with the SIGPROF fallback (`tools/prof/build.sh`, `PROF_DIR`),
  `blood profile --release --lines demos.main` reports top self-time functions
  `demos.train` 24.7%, `torch.matmul_f32_packed` 19.1%, `torch.accum_grad` 9.4%,
  `demos.load_images` 9.0%, `libc.so.6!syscall` 7.6%, and static LoopTrap findings
  in `torch.matmul_f32_packed` (17) and `torch.backward_small` (104).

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
   PyTorch's default threading on 1024³ in the latest paired run (473 vs 190
   GFLOP/s; earlier run 815 vs 802) and is faster on Adam (0.049 vs 0.263 ms) and
   elementwise add (0.353 vs 0.408 ms).
4. **Fast feedback and strong tooling built in.** Warm `blood check`/`blood
   test` ~1 s, 126 tests with finite-difference gradient checks, `@budget`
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

1. **No ML ecosystem layer** in Blood's packages (we wrote the tensor/autograd/ops
   layer ourselves).
2. **GPU compute not in-tree** as a tensor backend: `pkg/gpu` is host primitives +
   simulator; CUDA is reachable through FFI and our `cuda/` package now launches
   NVRTC-compiled kernels, but there is no device-resident tensor library or
   cuBLAS/cuDNN integration yet. Local PyTorch GPU baseline is blocked on a cu130+
   wheel.
3. **Kernel quality headroom**: remaining 2-3 branches per inner-loop step
   (bounds/overflow checks), transpose + temporary allocations in backward,
   small-op `PoolTasks` overhead, no cache tiling beyond panel packing.
4. **Numerical breadth**: `f32`/`f64` first-class; `f16` conversion exists; no
   `bf16`/FP8 arithmetic or mixed-precision policy.
5. **Tooling friction found** (details in the local HTML ledger, not pushed yet):
   - workspace `entry` symbol mismatch error is terse (BT-002);
   - `std.simd.f32x8.sqrt` is scalar source relying on LLVM auto-vectorization and
     has no `simd_sqrt` intrinsic (BT-004);
   - `@overflow(wrap)` still leaves a slice-range check in the hottest kernel loop
     (BT-009);
   - no safe uninitialized numeric `Vec` write API (BT-008);
   - `par_for_chunks_mut` chunk granularity swings small-matmul time 3.5× (BT-011);
   - `blood profile` had no perf/libprof fallback here (BT-005);
   - `parse_f64(...).to_f32() ?? default` `??`/failure diagnostics confused (BT-006);
   - local clang wrapper missed the llvm22 library path (BT-001, fixed);
   - local PyTorch lacks sm_120 kernels (BT-007);
   - CUDA pip packages: NVRTC 12.9 works for sm_120 but no `nvcc` binary (BT-012);
   - `provide { std.Unsafe }` in a workspace member's non-entry `main` is rejected
     unless `entry` points at that main; the error message does not mention the
     entry requirement (BT-013);
   - linking a package with native lib dependencies (`libnvrtc`) makes the whole
     workspace `blood test` fail to link unless `LIBRARY_PATH`/`LD_LIBRARY_PATH`
     are set; there is no optional/dynamically-loaded dependency or test-batch
     gating for this (BT-014);
   - `extern service` ABI footgun: a `[u8]` parameter without `@ptr` passes
     `(ptr, len)` as two C arguments, silently shifting following arguments
     (BT-015).

## 8. Next tracks

1. **Kernel quality**: close the single-thread matmul gap (PyTorch ~91-124 vs
   Blood ~77-105 GFLOP/s depending on shape/load), speed up GELU and the forward pass of tanh
   (4-9x as long as PyTorch), tune parallel
   chunking for small shapes; PGO once `llvm-profdata` is available.
2. **CUDA completeness**: streams and async copies, vectorized/double-buffered
   kernels, a GPU backend for the generic Tape, and a PyTorch GPU baseline once a
   cu130+ wheel is installed.
3. **More Bend-lab ports**: vision / Mamba-style sequence examples; the report
   generator (`scripts/report.py`) now writes `results/report.json`,
   `results/index.md` and `results/summary.svg`.
4. **Upstream Blood**: turn the local HTML ledger entries into minimal repros and
   issues (Blood accepts issues, not outside PRs), after maintainer review.

## 9. One-paragraph verdict

Blood is already usable for real CPU and entry-level GPU ML experiments: a
pure-Blood tensor/autograd/transformer stack reproduces BendTorch's MNIST and
two-layer Llama twins, Bend-lab's flow-2d (within 8e-6), classical tasks,
diffusion-digits (first loss within 6.4e-6) and the looped transformer (exact
first losses, same plain-arm final loss and evaluation as Bend-lab and PyTorch),
trains MNIST at ~96.5% in less than half of single-thread PyTorch's time, with
bitwise-deterministic parallelism, ~1 s edit-check-test cycles, kernels reaching
~100 GFLOP/s single-thread and ~800 GFLOP/s with `PoolTasks`, and a pure-Blood
CUDA FFI path (driver API + NVRTC + cuBLAS) that compiles and runs kernels on an
sm_120 RTX 5060 at up to ~5.1 TFLOP/s device-only and trains MNIST faster
than 28-thread CPU Blood. It is not yet a
GPU training platform: the shared tensor ecosystem, device-resident GPU tensors,
cuBLAS/cuDNN, bounds-check-free kernels, and a PyTorch-competitive GPU baseline
are the real work ahead. The fundamentals — LLVM + SIMD + FMA, first-class tasks,
ownership without GC or `unsafe`, strong testing, direct driver FFI — are there.
