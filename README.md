<div align="center">

<img src="docs/assets/bloodtorch.svg" alt="bloodTorch" width="430">

**Tensors, autograd and SIMD kernels in pure Blood.**

[Case for Blood](docs/case-for-blood.md) · [Benchmarks](#benchmarks) · [Why Blood](#why-blood-and-why-it-might-be-better) · [Quickstart](#quickstart) · [GitHub](https://github.com/adeerkhan/bloodTorch)

</div>

`bloodTorch` is a testbed and presentation case for **Blood** as a language for
machine learning and AI training: a small `f32` tensor library, reverse-mode
autodiff over a tape, Adam, a real MNIST training loop, and kernels benchmarked
against PyTorch and NumPy on the same machine.

This lives beside the `blood/` compiler checkout in
`/home/adeerkhan/github/blood`, the way `bendtorch/` and `bend-lab/` sit beside
`bend/`. Nothing in `blood/` is modified.

<p align="center">
  <img src="docs/assets/mnist.svg" alt="MNIST MLP average epoch time: Blood vs PyTorch" width="49%">
  <img src="docs/assets/matmul.svg" alt="Single-thread matmul throughput: Blood vs PyTorch" width="49%">
</p>
<p align="center">
  <img src="docs/assets/threaded.svg" alt="All-thread matmul throughput: Blood PoolTasks vs PyTorch" width="76%">
</p>

## Why Blood (and why it might be better)

Blood is a self-hosting systems language that compiles through LLVM. For ML it
brings a different set of trade-offs from the Python + C++/CUDA stack:

- **One language, native code, no runtime tax.** Tensors, kernels, autograd,
  the training loop and the demo all live in Blood, compile to native code, and
  ship as one ~660 KB binary. No Python interpreter, no framework install, no
  hidden allocations.
- **Ownership without a GC and without `unsafe`.** `torch/` uses zero `unsafe`,
  zero FFI, and explicit `.clone()`/borrows. Memory behaviour is visible in the
  source and verifiable at compile time.
- **Deterministic parallelism is real.** `PoolTasks` row-chunked matmul splits
  output rows only, so the parallel training run produces the **same loss and
  accuracy** as sequential, element for element (a test asserts the grads match
  to 1e-5; the MNIST runs match exactly). Parallel `PoolTasks` matmul reached
  **815 GFLOP/s** on 1024³ vs PyTorch's default 20-thread **802 GFLOP/s** in the
  same paired run.
- **Transparent kernels and a fast inner loop.** The whole tensor + autograd +
  Adam layer is ~1,100 lines. `blood check` and `blood test` run in about a
  second warm; 13 tests include finite-difference gradient checks and a
  sequential-vs-parallel backward comparison.
- **The primitives are already broad.** `simd<f32, 8>` + FMA, `f16` and
  `i8x16.sdot` intrinsics, pure-Blood `std.f32`/`std.f64` math, scoped tasks,
  channels/mutex/atomics, services and mocks, property/model-checking in
  `pkg/verify`, `pkg/blas` + `blas.cblas` FFI, `pkg/gguf`, `pkg/kmeans`,
  Arrow/Parquet/CSV readers, and `extern service` C ABI bindings for CUDA or
  OpenBLAS when needed.
- **Where PyTorch still wins:** single-thread matmul is ~15–20% faster
  (124 vs 105 GFLOP/s on 1024³), PyTorch's 20-thread kernels dominate tiny
  matmuls (637 vs 108 GFLOP/s on 64x784x128), GPU training is available to it,
  and its ecosystem (layers, tokenizers, checkpoints, distributed) is enormous.
  Blood has no ML package ecosystem yet — this repo is part of the argument
  that it could.

## Benchmarks

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23, PyTorch 2.14.1 (CPU), NumPy 2.5.5. Release builds.
Laptop CPU frequency/load changes across sessions (we observed 2–3× absolute
drift), so compare numbers inside one paired run; the raw paired outputs are in
[`results/`](results/).

### MNIST MLP — Blood vs PyTorch

784-128-10 ReLU, batch 64, Adam lr 1e-3, He normal init, 60k train / 10k test.
`python3 scripts/mnist_compare.py`:

| Config | Run | Avg epoch | Test acc | Loss |
|---|---|---:|---:|---:|
| default (2 epochs) | Blood parallel (`PoolTasks`) | 780 ms | 96.51% | 0.1344 |
| default (2 epochs) | Blood sequential | 842 ms | 96.51% | 0.1344 |
| default (2 epochs) | PyTorch CPU, 1 thread | 826 ms | 96.80% | 0.1335 |
| default (2 epochs) | PyTorch CPU, default threads (20) | 629 ms | 96.80% | 0.1335 |
| wide h=512 (1 epoch) | Blood parallel | 2285 ms | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | Blood sequential | 3087 ms | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | PyTorch CPU, 1 thread | 2208 ms | 96.69% | 0.2266 |
| wide h=512 (1 epoch) | PyTorch CPU, default threads | 1318 ms | 96.66% | 0.2265 |
| batch=256 (1 epoch) | Blood parallel | 444 ms | 93.43% | 0.4380 |
| batch=256 (1 epoch) | Blood sequential | 693 ms | 93.43% | 0.4380 |
| batch=256 (1 epoch) | PyTorch CPU, 1 thread | 618 ms | 93.56% | 0.4435 |
| batch=256 (1 epoch) | PyTorch CPU, default threads | 1604 ms | 93.56% | 0.4435 |

Blood parallel matches PyTorch 1-thread on the default model and beats it on the
large-batch config; PyTorch's threaded path wins on the wide model. The small
accuracy gap comes from a different RNG/init/shuffle order (same loss scale).

### Matmul and kernels — paired run

`python3 scripts/bench_compare.py` (each PyTorch thread config runs in its own
fresh process; switching `torch.set_num_threads` in one process leaves OpenMP
pools spinning on this machine):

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

What the kernels do: `f32x8` FMA matmul with a 4×16 register tile, `a` row
slices, B packed into contiguous 16-column panels, and a `jt`-outer loop order;
the matmul is split across `PoolTasks` row chunks for the parallel path.

## Quickstart

Requires Blood `0.0.23` and Clang 22.

```sh
export PATH="$HOME/.blood/bin:$PATH"

sh scripts/fetch_mnist.sh                        # data/mnist/* (gitignored)
blood test                                       # 13 tests
blood run --release demos.main -- --epochs 2     # MNIST MLP, parallel path
blood run --release demos.main -- --epochs 1 --seq
blood bench torch/bench_tests.blood              # kernel micro-benchmarks
blood run --release bench.main -- 512 512 512 16 # seq vs PoolTasks matmul
python3 scripts/bench_compare.py                 # isolated PyTorch/NumPy comparison
python3 scripts/mnist_compare.py                 # MNIST config sweep
python3 scripts/make_charts.py                   # regenerate docs/assets/*.svg
```

Demo flags: `--data DIR --epochs N --batch N --hidden N --lr X --seed N
--train-limit N --seq`.

## What is here

| Path | What it is |
|---|---|
| `torch/tensor.blood` | row-major `f32` `Tensor`, elementwise ops, packed/tiled `f32x8` matmul, softmax cross-entropy, parallel matmul |
| `torch/autograd.blood` | reverse-mode tape: `Add`, `Mul`, `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`; sequential + parallel backward; `linear_par` |
| `torch/nn.blood` | vectorized Adam with bias correction, He-normal init |
| `demos/mnist.blood` | raw IDX loader, 784-128-10 MLP, Adam, per-epoch/phase timings, accuracy |
| `bench/main.blood` | seq vs `PoolTasks` matmul throughput CLI |
| `torch/*_tests.blood` | 13 tests: constructors, matmul vs scalar reference, transpose, CE, finite-difference gradients, parallel backward parity, Adam, tiny training |
| `torch/bench_tests.blood` | matmul shapes, elementwise add, Adam 100k benchmarks |
| `scripts/` | PyTorch/NumPy references, isolated benchmark harnesses, chart generator, MNIST fetch |
| `docs/case-for-blood.md` | the case so far: capabilities, results, gaps, roadmap |
| `docs/assets/` | SVG logo and charts used in this README |
| `results/` | saved outputs of the paired comparison runs |

## Status and next

Working: tensors, SIMD matmul, linear/ReLU/tanh/cross-entropy autograd, Adam,
MNIST MLP training, parallel forward/backward, benchmarks, 13 tests, clean lint.

Next tracks:
1. **Kernel quality**: close the remaining ~15–20% single-thread matmul gap,
   reuse backward scratch buffers, fuse softmax-CE, test `--lto thin`/PGO.
2. **Transformer demo**: softmax/layernorm/GELU/gather ops + tiny causal
   transformer on character text, with a PyTorch twin.
3. **GGUF inference**: `pkg/gguf` + `i8x16.sdot` Q8_0 GEMV on a tiny Llama.
4. **GPU**: CUDA/cuBLAS FFI backend (or wgpu compute via `pkg/gpu`), compared
   against PyTorch once its CUDA wheel supports this machine's sm_120 GPU.

Not yet: transformers, GPU compute, BLAS/CBLAS provider wiring, quantized/GGUF
inference, bf16, data loaders beyond IDX, model serialization. Findings gathered
while building are tracked locally before being filed upstream on Blood.
