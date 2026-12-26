<div align="center">

<img src="docs/assets/bloodtorch.svg" alt="bloodTorch" width="430">

**Tensors, autograd and SIMD kernels in pure Blood.**

[Case for Blood](docs/case-for-blood.md) · [CUDA](docs/cuda.md) · [Benchmarks](#benchmarks) · [Twins](#bendtorch-and-bend-lab-twins) · [Quickstart](#quickstart) · [GitHub](https://github.com/adeerkhan/bloodTorch)

</div>

`bloodTorch` is a testbed and presentation case for **Blood** as a language for
machine learning and AI training: a small `f32` tensor library, reverse-mode
autograd over a tape, Adam/AdamW/SGD, a generic causal transformer, a DDPM
denoiser, native CUDA kernels compiled at run time from Blood, and kernels and
models benchmarked against PyTorch and NumPy on the same machine.

It lives beside the `blood/` compiler checkout in `/home/adeerkhan/github/blood`,
the way `bendtorch/` and `bend-lab/` sit beside `bend/`. Nothing in `blood/` is
modified.

<p align="center">
  <img src="docs/assets/mnist.svg" alt="MNIST MLP average epoch time: Blood vs PyTorch" width="49%">
  <img src="docs/assets/matmul.svg" alt="Single-thread matmul throughput: Blood vs PyTorch" width="49%">
</p>
<p align="center">
  <img src="docs/assets/threaded.svg" alt="All-thread matmul throughput: Blood PoolTasks vs PyTorch" width="76%">
</p>

## Why Blood (and why it might be better)

Blood is a self-hosting systems language compiled through LLVM. For ML it brings a
different set of trade-offs from the Python + C++/CUDA stack:

- **One language, native code, no runtime tax.** Tensors, kernels, autograd, the
  training loop, the CUDA FFI and the demos all live in Blood and compile to native
  code. A full MNIST trainer is one ~660 KB binary; no Python interpreter, no
  framework install, no hidden allocations.
- **Ownership without a GC and without `unsafe` in the math.** `torch/` uses zero
  `unsafe` and zero FFI; memory behaviour is explicit in the source. `std.Unsafe` is
  confined to the CUDA launch glue in `cuda/`, which is an FFI boundary.
- **Deterministic parallelism is real.** `PoolTasks` row-chunked matmul splits output
  rows only, so the parallel training run produces the **same loss and accuracy** as
  sequential element for element (tests assert gradients match to 1e-5; MNIST runs
  match exactly). Parallel Blood matmul reached ~800 GFLOP/s on 1024³, matching or
  beating PyTorch's default threaded CPU matmul in paired runs.
- **Transparent kernels, fast inner loop.** The Tape/tensor core is ~2.3k lines of
  Blood including the Llama twin and random/schedule helpers; `blood check` and
  `blood test` run in about a second warm; 22 tests include finite-difference
  gradient checks for every op, parallel-backward parity, and CUDA kernel checks.
- **It reaches the metal directly.** Blood's `extern service` FFI binds the CUDA
  driver API and NVRTC without a C shim: `cuda/` compiles its own CUDA C kernels at
  run time on an `sm_120` RTX 5060 Laptop GPU and launches them (up to ~5.1 TFLOP/s
  device-only on 1024³).
- **A broad set of built-in primitives already exists.** `simd<f32, 8>` + FMA,
  `f16` and `i8x16.sdot` intrinsics, pure-Blood `std.f32`/`std.f64` math, scoped
  tasks, channels/mutex/atomics, services and mocks, property/model checking in
  `pkg/verify`, `pkg/blas` + `blas.cblas` FFI, `pkg/gguf`, `pkg/kmeans`,
  Arrow/Parquet/CSV readers, and C ABI / WebAssembly exports.
- **Where PyTorch still wins:** single-thread matmul is ~15–25% faster (PyTorch
  ~120 GFLOP/s vs Blood ~95–105 on 1024³), PyTorch's threaded kernels dominate tiny
  matmuls, its GPU stack (CUDA kernels, cuBLAS/cuDNN) is mature, and its ecosystem
  (layers, tokenizers, checkpoints, distributed) is enormous. Blood's ML package
  ecosystem is essentially absent yet — this repo is part of the argument that it
  could be built.

## Quickstart

Requires Blood `0.0.23` and Clang 22.

```sh
export PATH="$HOME/.blood/bin:$PATH"

sh scripts/fetch_mnist.sh                         # data/mnist/* (gitignored)
sh scripts/fetch_bendtorch_data.sh                # BendTorch init/batches (gitignored)
sh scripts/fetch_classical_data.sh                # iris, wine, cancer, optdigits (gitignored)
eval "$(sh scripts/setup_cuda_deps.sh --eval)"    # LIBRARY_PATH / LD_LIBRARY_PATH for libnvrtc

blood test                                         # 22 tests (18 torch + 4 cuda)
blood lint torch/ demos/ bench/ cuda/ cuda_demo/

blood run --release demos.main -- --epochs 2      # MNIST MLP (parallel PoolTasks)
blood run --release demos.main -- --epochs 1 --seq
blood run --release bench.main -- 512 512 512 16 # seq vs PoolTasks matmul
blood run --release cuda_demo.main               # CUDA matmul vs CPU
blood bench torch/bench_tests.blood               # kernel micro-benchmarks

python3 scripts/bench_compare.py                  # isolated PyTorch/NumPy kernel comparison
python3 scripts/mnist_compare.py                  # MNIST config sweep
python3 scripts/mnist_twin_compare.py             # BendTorch MNIST twin suite
python3 scripts/tiny_twin_compare.py              # BendTorch tiny-Llama twin suite
python3 scripts/flow2d_compare.py 6000            # Bend-lab flow-2d twin
python3 scripts/classical_compare.py              # Bend-lab classical tasks
python3 scripts/char_lm_compare.py                # generic transformer twin
python3 scripts/diffusion_digits_compare.py       # Bend-lab diffusion-digits twin
python3 scripts/make_charts.py                    # regenerate docs/assets/*.svg
```

Without the CUDA env vars, `blood check` still succeeds; linking `blood test` fails
because `cuda/` links `libnvrtc` (see [docs/cuda.md](docs/cuda.md)).

## What is here

| Path | What it is |
|---|---|
| `torch/tensor.blood` | row-major `f32` `Tensor`, elementwise ops, packed/tiled `f32x8` matmul, softmax cross-entropy, parallel matmul |
| `torch/autograd.blood` | reverse-mode tape: `Add`, `Mul`, `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`, `Silu`, `MSE`, `Softmax`, `SoftmaxCausal`, `LayerNorm`, `GELU`, `Embedding`, `Transpose`, `RowBias`, `Attention`; sequential + parallel backward; `linear_par` |
| `torch/nn.blood` | vectorized Adam/AdamW with bias correction, SGD with momentum, He-normal init |
| `torch/llama.blood` | BendTorch's two-layer Llama: forward/backward, AdamW, checkpoint bytes (BendTorch format), inference logits |
| `torch/random.blood` | Bend-lab counter noise (Box-Muller), time embeddings, linear beta/alpha schedule, DDIM rungs |
| `cuda/` | CUDA driver API + NVRTC `extern service` bindings, safe wrappers, tiled CUDA matmul kernels, 4 tests |
| `cuda_demo/` | Standalone CUDA matmul demo (NVRTC compile, correctness vs CPU, timings) |
| `demos/mnist.blood` | IDX loader, 784-128-10 MLP, Adam, per-epoch/phase timings and accuracy |
| `demos/mnist_twin.blood` | Exact BendTorch MNIST twin (init.bin, 4 optimizers, batch sizes, invalid-arg checks) |
| `demos/tiny_llama.blood` | Exact BendTorch two-layer Llama twin: `grads`, `train`, `sample`, `save`, `resume` |
| `demos/flow2d.blood` | Bend-lab flow-2d twin: SiLU MLP, moons, Weyl levels, Box-Muller, AdamW, Euler sample |
| `demos/diffusion_digits.blood` | Bend-lab diffusion-digits twin: 72→64→64→64 SiLU denoiser, DDPM + DDIM sampling |
| `demos/char_lm.blood` | Generic 2-layer causal char transformer built from the Tape ops |
| `demos/cancer_knn.blood`, `demos/wine_pca.blood`, `demos/iris_mlp.blood` | Bend-lab classical tasks |
| `bench/main.blood`, `torch/bench_tests.blood` | matmul, add, cross-entropy, softmax and Adam benchmarks |
| `reference/` | BendTorch's PyTorch twin scripts (MIT, data path patched) |
| `scripts/` | PyTorch/NumPy references, comparison harnesses, chart generator, data fetchers, CUDA setup |
| `docs/case-for-blood.md` | the case so far: capabilities, results, gaps, roadmap |
| `docs/cuda.md` | CUDA learning path, package API, commands and results |
| `docs/assets/` | SVG logo and charts used in this README |
| `results/` | saved outputs of every comparison and benchmark run |

## BendTorch and Bend-lab twins

Using BendTorch's and Bend-lab's own reference data (initial weights, batches,
datasets) and their PyTorch/NumPy twin scripts, bloodTorch reproduces the models
and checks them with BendTorch's tolerance
(`|x - torch| <= 1e-6 + 1e-5*|torch|`):

| Twin | What was checked | Result |
|---|---|---|
| BendTorch MNIST MLP (`demos/mnist_twin.blood`) | 4 optimizers (SGD, momentum, Adam, AdamW) × 50 batches; batch 37 × 4 opts; batch 8191; invalid args; full epoch SGD lr 0.1 | **PASS** — all losses within 0.07 of tolerance, hits identical; full epoch `0.51486576`, `9108/10000` matches PyTorch (`results/bendtorch_mnist_twin.txt`) |
| BendTorch tiny Llama (`demos/tiny_llama.blood`) | grads on batch 0; 20 AdamW steps vs f32/f64; greedy generation; save 30 + resume 20 vs train 50 | **PASS** — grads 22,753 numbers, 4,171 bit-identical, worst 0.016 of tolerance; train-20 worst 0.802 (f32) / 0.741 (f64); generation 64/64 same ids; checkpoint 273,032 bytes resumed equals 50 steps bit-for-bit (`results/bendtorch_tiny_twin.txt`) |
| Bend-lab flow-2d (`demos/flow2d.blood`) | 6000 AdamW steps train+Euler sample vs PyTorch twin and Bend-lab record (`results/bend_lab_flow2d_run.json`) | **PASS** — first loss delta 3.9e-7 (both), final 0.835961 vs torch 0.835968 vs record 0.835969, all 7 gates vs both; 6000-step curve max delta 0.0001; Blood train+sample 2.63 s vs PyTorch train 3.83 s (`results/flow2d_compare.txt`) |
| Bend-lab classical (`demos/{cancer_knn,wine_pca,iris_mlp}.blood`) | cancer 3-NN accuracy; wine PCA explained variance; iris 4→8→3 MLP | **PASS** — cancer `0.978102189781` = NumPy = Bend-lab; wine PCA `0.275442604414` = both; iris accuracy `0.986667` = NumPy, `0.973333` Bend-lab (within 0.06 gate), loss `1.0798371 → 0.0421533` (`results/classical_compare.txt`) |
| Generic char transformer (`demos/char_lm.blood`) | 2-layer transformer (65 vocab, d=32, 2 heads, T=16, B=4, FF=64) built from Tape ops; grads and 20 AdamW steps vs PyTorch twin with same init/batches | **PASS** — grads 25,602 numbers, 3,905 bit-identical, worst 0.032 of tolerance; 20 losses worst 0.031; loss `4.149004 → 3.677404` vs torch `4.149003 → 3.677403` (`results/char_lm_compare.txt`) |
| Bend-lab diffusion-digits (`demos/diffusion_digits.blood`) | optdigits first 1024 rows, 72→64→64→64 SiLU, 3000 AdamW steps, ancestral + DDIM sampling vs Bend-lab NumPy twin and Bend record | **PASS** — `data_mean` exact; first loss 1.0038879 vs 1.0038943 (rel 6.4e-6, gate 1e-4); final 0.0278064 vs NumPy 0.0444931 / Bend 0.0416787 (reported, not gated); sample mean/std 0.3571/0.3463 vs NumPy 0.3807/0.3594 / Bend 0.3846/0.3549; Blood 9.0 s train vs NumPy 13-14 s (`results/diffusion_digits_compare.txt`) |

Note on flow-2d: Bend-lab's `examples/diffusion/flow_matching/main.bend` `CAdamW`
config has `wd = 0.0`, while its `reference/compare_flow2d.py` used PyTorch
`weight_decay=0.1`. Our port uses `wd = 0.0` (the actual Bend config) and matches the
Bend-lab record to `7.7e-6`; with `wd = 0.1` it matched the comparator's PyTorch run.
Both findings are recorded in `docs/case-for-blood.md`.

## CUDA

See [docs/cuda.md](docs/cuda.md) for the full path. In short:

```sh
eval "$(sh scripts/setup_cuda_deps.sh --eval)"
blood test cuda/                                # 4 CUDA tests
blood build --release cuda_demo.main -o /tmp/cuda_demo
LD_LIBRARY_PATH="$PWD/.deps/cuda/lib:${LD_LIBRARY_PATH:-}" /tmp/cuda_demo
```

`cuda_demo` on the RTX 5060 Laptop (sm_120), `results/cuda_matmul.txt`:

| Shape | max err | CPU 1t | CPU par (28t) | GPU end-to-end | GPU device-only |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.0 | 0.151 ms / 85 GF/s | 0.146 ms / 88 GF/s | 0.182 ms / 71 GF/s | 0.039 ms / 328 GF/s |
| 784x64x128 | 0.0 | 0.135 ms / 95 GF/s | 0.126 ms / 102 GF/s | 0.307 ms / 42 GF/s | 0.0048 ms / 2663 GF/s |
| 512³ | 0.0 | 2.86 ms / 94 GF/s | 0.636 ms / 422 GF/s | 0.585 ms / 459 GF/s | 0.065 ms / 4141 GF/s |
| 1024³ | 0.0 | 24.87 ms / 86 GF/s | 4.28 ms / 502 GF/s | 2.60 ms / 827 GF/s | 0.421 ms / 5103 GF/s |

PyTorch's local wheel (`2.14.1+cu126`) has no sm_120 kernels, so the PyTorch GPU
baseline is pending a cu130+ wheel.

## Benchmarks

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23, PyTorch 2.14.1 (CPU), NumPy 2.5.5. Release builds.
Laptop CPU frequency/load drifts across sessions (we observed 2–3× absolute drift),
so compare numbers inside one paired run; raw outputs are in [`results/`](results/).

### MNIST MLP — Blood vs PyTorch

784-128-10 ReLU, batch 64, Adam lr 1e-3, He normal init, 60k train / 10k test.
`python3 scripts/mnist_compare.py` (`results/mnist_compare.md`):

| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default (2 epochs) | Blood parallel (`PoolTasks`) | 780 | 96.51% | 0.1344 |
| default (2 epochs) | Blood sequential | 842 | 96.51% | 0.1344 |
| default (2 epochs) | PyTorch 1 thread | 826 | 96.80% | 0.1335 |
| default (2 epochs) | PyTorch default (20t) | 629 | 96.80% | 0.1335 |
| wide h=512 (1 epoch) | Blood parallel | 2285 | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | Blood sequential | 3087 | 96.74% | 0.2280 |
| wide h=512 (1 epoch) | PyTorch 1 thread | 2208 | 96.69% | 0.2266 |
| wide h=512 (1 epoch) | PyTorch default | 1318 | 96.66% | 0.2265 |
| batch=256 (1 epoch) | Blood parallel | 444 | 93.43% | 0.4380 |
| batch=256 (1 epoch) | Blood sequential | 693 | 93.43% | 0.4380 |
| batch=256 (1 epoch) | PyTorch 1 thread | 618 | 93.56% | 0.4435 |
| batch=256 (1 epoch) | PyTorch default | 1604 | 93.56% | 0.4435 |

Blood parallel is on par with PyTorch 1-thread on the default model and faster on
the large-batch config; PyTorch's threaded path wins on the wide model.

### Kernels — paired run

`python3 scripts/bench_compare.py` (`results/bench_compare.md`; each PyTorch thread
config runs in its own fresh process because switching `torch.set_num_threads` in
one process leaves OpenMP pools spinning on this machine):

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.140 ms (91.6 GF/s) | 0.104 ms (123.2) | 0.105 ms (122.2) | 0.040 ms (321.1) | 0.070 ms (182.7) |
| 784x64x128 | 0.127 ms (101.2) | 0.058 ms (220.5) | 0.111 ms (116.1) | 0.032 ms (405.0) | 3.013 ms (4.3) |
| 512³ | 2.630 ms (102.1) | 0.454 ms (591.8) | 2.206 ms (121.7) | 0.373 ms (720.3) | 5.417 ms (49.6) |
| 1024³ | 22.984 ms (93.4) | 2.656 ms (808.5) | 17.777 ms (120.8) | 8.606 ms (249.5) | 15.737 ms (136.5) |

| Kernel | Blood | PyTorch 1t | PyTorch default |
|---|---:|---:|---:|
| Elementwise add, 1M f32 | 0.299 ms | 0.288 ms | 3.256 ms |
| cross_entropy, 64x65 | 0.0264 ms | 0.0057 ms | 0.0143 ms |
| softmax, 64x65 | 0.0263 ms | 0.0051 ms | 0.1996 ms |
| Adam step, 100,352 params | 0.099 ms | 0.143 ms | 1.702 ms |

What the kernels do: `f32x8` FMA matmul with a 4×16 register tile, `a` row slices,
B packed into contiguous 16-column panels, and `jt`-outer loop order; matmul is
split across `PoolTasks` row chunks for the parallel path.

## Status and next

Working: tensors, SIMD matmul, full transformer op set in the Tape, Adam/AdamW/SGD,
MNIST/MLP/tiny-Llama/flow-2d/char-LM/diffusion-digits/classical demos, BendTorch
and Bend-lab twins passing, CUDA driver API + NVRTC from Blood, benchmarks, 22
tests, clean lint.

Next tracks:
1. **Kernel quality**: close the remaining single-thread matmul gap (PyTorch ~120
   vs Blood ~95-105 GFLOP/s), remove the last inner-loop bounds branches, reuse
   backward scratch buffers, tune small-matmul parallelism, test `--lto thin`/PGO.
2. **CUDA completeness**: device-resident tensors, cuBLAS binding and comparison,
   vectorized/double-buffered kernels, GPU Tape ops, and a PyTorch GPU baseline once
   a cu130+ wheel is installed.
3. **Looped transformer** from Bend-lab (needs our generic attention + loop pass
   wiring) and more Bend-lab tasks (vision, Mamba-style sequences).
4. **Upstream Blood**: turn the local findings ledger into minimal repros and
   issues (Blood accepts issues, not outside PRs) after maintainer review.
