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
  sequential element for element (tests assert that every gradient has the same bits). Parallel Blood matmul reached 473–808 GFLOP/s on 1024³ across runs,
  matching or beating PyTorch's default threaded CPU matmul in paired runs.
- **Transparent kernels, fast inner loop.** The Tape/tensor core is ~4.1k lines of
  Blood including the Llama twin and random/schedule helpers; `blood check` and
  `blood test` run in about a second warm; 126 tests include finite-difference
  gradient checks for every op, parallel-backward parity, CUDA kernel checks and a
  GPU-vs-CPU MLP step check.
- **It reaches the metal directly.** Blood's `extern service` FFI binds the CUDA
  driver API, NVRTC and cuBLAS without a C shim: `cuda/` compiles its own CUDA C
  kernels at run time on an `sm_120` RTX 5060 Laptop GPU and launches them (up to
  ~5.1 TFLOP/s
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

blood test                                         # 129 tests (107 torch + 11 learn + 9 cuda + 2 cuda_demo)
blood lint torch/ demos/ bench/ cuda/ cuda_demo/

blood run --release demos.main -- --epochs 2      # MNIST MLP (parallel PoolTasks)
blood run --release demos.main -- --epochs 1 --seq
blood run --release bench.main -- 512 512 512 16 # seq vs PoolTasks matmul
blood run --release cuda_demo.main               # CUDA matmul vs CPU
blood run --release cuda_demo.main -- streams     # CUDA stream / async copy benchmark
blood bench torch/bench_tests.blood               # kernel micro-benchmarks

python3 scripts/bench_compare.py                  # isolated PyTorch/NumPy kernel comparison
python3 scripts/mnist_compare.py                  # MNIST config sweep
python3 scripts/mnist_twin_compare.py             # BendTorch MNIST twin suite
python3 scripts/tiny_twin_compare.py              # BendTorch tiny-Llama twin suite
python3 scripts/flow2d_compare.py 6000            # Bend-lab flow-2d twin
python3 scripts/classical_compare.py              # Bend-lab classical tasks
python3 scripts/char_lm_compare.py                # generic transformer twin
python3 scripts/mlp_compare.py                    # optimizers, accumulation, clipping, schedules, checkpoints
python3 scripts/periodic_compare.py               # Bend-lab periodic transformer twin
python3 scripts/diffusion2d_compare.py           # Bend-lab two-moons DDPM + DDIM twin
python3 scripts/diffusion_digits_compare.py       # Bend-lab diffusion-digits twin
python3 scripts/report.py                         # results/report.json, index.md, summary.svg
python3 scripts/make_charts.py                    # regenerate docs/assets/*.svg
```

Without the CUDA env vars, `blood check` still succeeds; linking `blood test` fails
because `cuda/` links `libnvrtc` (see [docs/cuda.md](docs/cuda.md)).

## Training a model

A model is a function that builds its loss on a `Tape`. `Trainer` does the rest, for any model and
either optimizer:

```blood
let rng = std.rand.seeded(1)
let tape = torch.Tape.new()
let (w1, b1) = tape.linear_params(mut rng, 784, 128)?
let (w2, b2) = tape.linear_params(mut rng, 128, 10)?
let tr = torch.Trainer.new(torch.Adam { lr: 0.001f32, wd: 0.01f32 }, tape)?
tr.max_norm = .Some(1.0f32)                    // clip by global norm
for step in 0..1000u64 {
    tr.opt.lr = torch.warmup_cosine(step, 50, 1000, 0.001f32, 0.0001f32)
    let x = tape.leaf(images(step), [64, 784])?
    let h = tape.linear(x, w1, b1)?
    let a = tape.relu(h)?
    let logits = tape.linear(a, w2, b2)?
    let loss = tape.cross_entropy(logits, labels(step))?
    let value = tr.step(mut tape, loss)?       // backward, clip, update, reset
}
std.sys.Fs.write("model.ck", tr.to_bytes(tape)?)?
```

To spread a step over `k` small batches, call `tr.accumulate(mut tape, loss, k)?` for each and then
`tr.flush(mut tape)?`.

## Lightning-style fit

`torch/lightning.blood` adds the opinionated loop most training scripts actually want: supervised
datasets, deterministic mini-batches, a model trait, train/validation metrics, early stopping and a
best checkpoint. The bundled `Mlp` is the first `LightningModule`; custom models implement the same
two methods.

```blood
let train = torch.Supervised.new(x_train, y_train, 4, 3)?
let valid = torch.Supervised.new(x_valid, y_valid, 4, 3)?
let tape = torch.Tape.new()
let rng = std.rand.seeded(123)
let model = torch.Mlp.build(mut tape, mut rng, 4, 8, 3)?
let trainer = torch.Trainer.new(torch.SGD.new(0.5f32), tape)?
let report = torch.fit(
    mut trainer, mut tape, model, train, Option.Some(valid),
    torch.FitConfig {
        epochs: 80, batch_size: 16, shuffle: true, seed: 7,
        early_stopping_patience: 25, min_delta: 0.0005f32,
        keep_best_checkpoint: true,
    },
)?
```

`FitReport` contains per-epoch mean loss and accuracy for train and validation, the best epoch,
early-stop state, and checkpoint bytes from the best validation epoch. Run the Iris example with:

```sh
blood run --release demos.lightning_iris.main
```

It stops early on the 150-row Iris split (in a recent run: epoch 37, 96.7% train / 100% validation,
360 checkpoint bytes). The low-level `Trainer` remains available for custom loops, gradient
accumulation and exact checkpoint control.

## What is here

| Path | What it is |
|---|---|
| `torch/tensor.blood` | row-major `f32` `Tensor`, elementwise ops, packed/tiled `f32x8` matmul, softmax cross-entropy, parallel matmul |
| `torch/autograd.blood` | reverse-mode tape: `Scale`, `Matmul`, `Linear`, `ReLU`, `Tanh`, `CrossEntropy`, `Silu`, `MSE`, `Softmax`, `SoftmaxCausal`, `LayerNorm`, `GELU`, `Embedding`, `RowBias`, `Attention`; `Matmul` also takes equal stacks of matrices; constant inputs, which take no gradient; sequential + parallel backward; `linear_par` |
| `torch/elementwise.blood` | `add`, `sub`, `mul`, `div` with PyTorch's broadcasting, for tensors of any rank, 0 included |
| `torch/axes.blood` | `sum`, `mean`, `sum_axis`, `mean_axis`, `reshape`, `flatten`, `permute`, `swap_axes`, `transpose`, `narrow`, `cat` |
| `torch/activation.blood` | `Sigmoid`, tanh-form `GELU`, `LogSoftmax`, `NLL`, and `Dropout` with a mask that depends only on seed and step |
| `torch/norm.blood` | `GroupNorm`, `InstanceNorm` (a group per channel) and `BatchNorm` with running statistics |
| `torch/half.blood` | BF16 and F16 conversion, `Tape.bf16` (rounds the values forward and the gradient backward) |
| `torch/int8.blood` | `Int8Matrix`: weights in 8 bits with one scale per row, and the product with them |
| `torch/lm.blood` | `LlamaNet`, a Llama of any size on the tape, and `LlamaRun`, generation from kept keys and values |
| `torch/safetensors.blood` | safetensors files: read `f32`, F16 and BF16, and write them |
| `learn/` | a package after scikit-learn, in `f64`: `metrics` and `report`, `preprocess` (scalers fitted on training rows only), `split` and `select` (folds, grid search), `datasets` (Bend-lab's files held to their SHA-256) |
| `torch/conv.blood` | `Conv1d`, `Conv2d`, transposed `Conv1d` with stride, padding, dilation and groups; `MaxPool2d` |
| `torch/attention.blood` | causal and full attention with grouped key/value heads, 1D and 2D RoPE, forward and backward, shared by the Tape and the Llama |
| `torch/nn.blood` | vectorized AdamW, Adam with L2 decay, and SGD with momentum (vanishing moments and velocities are stored as zero, so they never turn into slow subnormals); settings that cannot work are refused before a weight changes |
| `torch/train.blood` | `Trainer`: one training step for any model and optimizer, gradient accumulation, clipping by global norm, warm-up and cosine learning rates, checkpoints that resume with the same bits, fan-in and norm initializers |
| `torch/lightning.blood` | Lightning-style `Supervised`/`Batch` data, deterministic batch order, `LightningModule`, `Mlp`, epoch metrics, validation, early stopping, best-checkpoint capture and `fit` |
| `torch/llama.blood` | BendTorch's two-layer Llama: forward/backward, AdamW, checkpoint bytes (BendTorch format), inference logits |
| `torch/random.blood` | Bend-lab counter noise (Box-Muller), time embeddings, linear beta/alpha schedule, DDIM rungs |
| `demos/looped_transformer.blood` | Bend-lab looped transformer (4 stored blocks, runtime passes, 16-note chain puzzle, RoPE/RMSNorm/GQA/SwiGLU) |
| `cuda/` | CUDA driver API + NVRTC + cuBLAS `extern service` bindings, `DeviceTensor`, streams/async copies/events, safe wrappers, tiled + double-buffered CUDA matmul kernels, 9 tests |
| `cuda_demo/` | Standalone CUDA demos: matmul (scalar 64, vectorized 64v, cuBLAS, CPU), `streams` (async copy benchmark) and `mnist` (full GPU MLP training via cuBLAS + NVRTC kernels), 2 GPU MLP tests |
| `demos/mnist.blood` | IDX loader, 784-128-10 MLP, Adam, per-epoch/phase timings and accuracy |
| `demos/mnist_twin.blood` | Exact BendTorch MNIST twin (init.bin, 4 optimizers, batch sizes, invalid-arg checks) |
| `demos/tiny_llama.blood` | Exact BendTorch two-layer Llama twin: `grads`, `train`, `sample`, `save`, `resume` |
| `demos/flow2d.blood` | Bend-lab flow-2d twin: SiLU MLP, moons, Weyl levels, Box-Muller, AdamW, Euler sample |
| `demos/diffusion_digits.blood` | Bend-lab diffusion-digits twin: 72→64→64→64 SiLU denoiser, DDPM + DDIM sampling |
| `demos/diffusion2d.blood` | Bend-lab two-moons DDPM twin: 10→64→64→2 SiLU denoiser, ancestral + DDIM sampling |
| `demos/char_lm.blood` | Generic 2-layer causal char transformer built from the Tape ops; saves and resumes |
| `demos/mlp_twin.blood` | BendTorch's two small test models, run with every training feature |
| `demos/layers_twin.blood` | runs one layer on numbers from a file; `scripts/layers_compare.py` compares it with PyTorch |
| `demos/formats_twin.blood` | number formats, long sums, 8-bit weights and safetensors files; `scripts/formats_compare.py` compares them with PyTorch |
| `demos/learn_twin.blood` | `learn` and the DDIM step on numbers from a file; `scripts/learn_compare.py` compares them with scikit-learn (needs a Python that has it, for example Bend-lab's) |
| `demos/attention.blood`, `demos/logistic_iris.blood`, `demos/heart_naive_bayes.blood` | ports of three Bend-lab examples; `scripts/lab_compare.py` compares them with NumPy and scikit-learn |
| `demos/periodic_transformer.blood` | Bend-lab one-block periodic transformer with grads mode |
| `demos/cancer_knn.blood`, `demos/wine_pca.blood`, `demos/iris_mlp.blood`, `demos/wine_kmeans.blood`, `demos/cancer_naive_bayes.blood`, `demos/iris_crossval.blood` | Bend-lab classical tasks |
| `demos/lightning_iris.blood` | the Iris MLP trained through `torch.fit` with batches, validation, early stopping and a best checkpoint |
| `bench/main.blood`, `torch/bench_tests.blood` | matmul, add, cross-entropy, softmax and Adam benchmarks |
| `reference/` | BendTorch's PyTorch twin scripts (MIT, data path patched) |
| `scripts/` | PyTorch/NumPy references, comparison harnesses, report generator (`report.py`), chart generator, data fetchers, CUDA setup |
| `docs/case-for-blood.md` | the case so far: capabilities, results, gaps, roadmap |
| `docs/parity.md` | what is ported from BendTorch and Bend-lab, what is missing, and how each item is checked |
| `docs/bendtorch-lessons.md` | what makes BendTorch effective and the next BloodTorch framework/verification work |
| `docs/cuda.md` | CUDA learning path, package API, commands and results |
| `docs/assets/` | SVG logo and charts used in this README |
| `results/` | saved outputs of every comparison and benchmark run, plus `report.json`, `index.md` and `summary.svg` from `scripts/report.py` |

## BendTorch and Bend-lab twins

Using BendTorch's and Bend-lab's own reference data (initial weights, batches,
datasets) and their PyTorch/NumPy twin scripts, bloodTorch reproduces the models
and checks them with BendTorch's tolerance
(`|x - torch| <= 1e-6 + 1e-5*|torch|`):

| Twin | What was checked | Result |
|---|---|---|
| BendTorch MNIST MLP (`demos/mnist_twin.blood`) | 4 optimizers (SGD, momentum, Adam, AdamW) × 50 batches; batch 37 × 4 opts; batch 8191; invalid args; full epoch SGD lr 0.1 | **PASS** — all losses within 0.003 of tolerance, hits identical; full epoch `0.51486576`, `9108/10000` matches PyTorch (`results/bendtorch_mnist_twin.txt`) |
| BendTorch tiny Llama (`demos/tiny_llama.blood`) | grads on batch 0; 20 AdamW steps vs f32/f64; greedy generation; save 30 + resume 20 vs train 50 | **PASS** — grads 22,753 numbers, 4,193 bit-identical, worst 0.013 of tolerance; train-20 worst 0.923 (f32) / 0.862 (f64); generation 64/64 same ids; checkpoint 273,032 bytes resumed equals 50 steps bit-for-bit (`results/bendtorch_tiny_twin.txt`) |
| Bend-lab flow-2d (`demos/flow2d.blood`) | 6000 AdamW steps train+Euler sample vs PyTorch twin and Bend-lab record (`results/bend_lab_flow2d_run.json`) | **PASS** — first loss delta 1.0e-8 vs torch, final 0.835964 vs torch 0.835968 vs record 0.835969, all 7 gates vs both; 6000-step curve max delta 0.0008; Blood train+sample 1.98 s vs PyTorch train 4.67 s (`results/flow2d_compare.txt`) |
| Bend-lab classical (`demos/{cancer_knn,wine_pca,iris_mlp}.blood`) | cancer 3-NN accuracy; wine PCA explained variance; iris 4→8→3 MLP | **PASS** — cancer `0.978102189781` = NumPy = Bend-lab; wine PCA `0.275442604414` = both; iris accuracy `0.986667` = NumPy, `0.973333` Bend-lab (within 0.06 gate), loss `1.0798371 → 0.0421533` (`results/classical_compare.txt`) |
| Every other layer (`demos/layers_twin.blood`) | 4,188 cases over 10 seeds: arithmetic with broadcasting, sums and moves along axes, stacked matmul, activations, losses, dropout, norms, convolutions, pooling, attention, RoPE, adaLN, AdaIN; forward and every gradient, sequential and parallel | **PASS** — 4,881,776 numbers, worst 0.939 of tolerance (`results/layers_compare.txt`) |
| Number formats and files (`demos/formats_twin.blood`) | every BF16 and F16 pattern, long sums, 8-bit weights, safetensors files | **PASS** — all 65,536 patterns of each format up and back and 1.3 million numbers down with PyTorch's bits; 24 files read and written again with PyTorch's bits, 18 damaged files refused (`results/formats_compare.txt`) |
| Metrics, preprocessing, folds, search, data (`demos/learn_twin.blood`) | 15 metric cases with the printed report, 9 matrices, 18 label sets, 2 grid searches, 5 data files, 4 schedules | **PASS** — 387,163 numbers against scikit-learn 1.9 and NumPy (`results/learn_compare.txt`) |
| Attention forward, iris logistic regression, heart naive Bayes | 32 outputs, 8 losses, 1 accuracy | **PASS** against NumPy and scikit-learn (`results/lab_compare.txt`). Bend-lab's logistic README (ends 1.0672: unscaled, lr 0.01) and its source (scaled, lr 0.5: ends 0.5404) differ; the demo runs both |
| Generic char transformer (`demos/char_lm.blood`) | 2-layer transformer (65 vocab, d=32, 2 heads, T=16, B=4, FF=64) built from Tape ops; grads and 20 AdamW steps vs PyTorch twin with same init/batches | **PASS** — grads 25,602 numbers, 3,837 bit-identical, worst 0.031 of tolerance; 20 losses worst 0.012; loss `4.149003 → 3.677403` vs torch `4.149003 → 3.677403`; 30 steps, a checkpoint and 20 more in a new process equal 50 steps bit-for-bit (`results/char_lm_compare.txt`) |
| BendTorch small models (`demos/mlp_twin.blood`) | 7-6-3 MLP and Linear(4→2): SGD, momentum, Adam, Adam with L2 decay and AdamW over 12 seeds; accumulation; clipping; learning-rate plans; resume | **PASS** — 27,651 numbers, worst 0.089 of tolerance; four batches of 5 rows match one of 20 within 1.2e-7; one batch gives a whole step's bits (`results/mlp_compare.txt`) |
| Bend-lab diffusion-digits (`demos/diffusion_digits.blood`) | optdigits first 1024 rows, 72→64→64→64 SiLU, 3000 AdamW steps, ancestral + DDIM sampling vs Bend-lab NumPy twin and Bend record | **PASS** — `data_mean` exact; first loss 1.0038942 vs 1.0038943 (rel 1.3e-7, gate 1e-4); final 0.0130414 vs NumPy 0.0444931 / Bend 0.0416787 (not gated: one rounding step in the starting weights moves it between 0.01 and 0.07, see `docs/parity.md` F12); sample mean/std 0.3792/0.3520 vs NumPy 0.3807/0.3594 / Bend 0.3846/0.3549; Blood 8.7 s train vs NumPy 23.3 s (`results/diffusion_digits_compare.txt`) |
| Bend-lab diffusion-2d (`demos/diffusion2d.blood`) | two moons, 10→64→64→2 SiLU, 4000 AdamW steps, ancestral + DDIM sampling vs Bend-lab NumPy twin and Bend record | **PASS** — data stats match; first loss 152.9537 vs NumPy 152.9537048 (delta 4.8e-6, gate 1e-3); printed loss curve max delta 4.8e-6; final 0.0569123 vs NumPy 0.0569123 / Bend 0.0649613 (reported); sample mean/std match NumPy (0.385002/0.599225 x); Blood trains in 0.42 s (`results/diffusion2d_compare.txt`) |

Note on flow-2d: Bend-lab's `examples/diffusion/flow_matching/main.bend` `CAdamW`
config has `wd = 0.0`, while its `reference/compare_flow2d.py` used PyTorch
`weight_decay=0.1`. Our port uses `wd = 0.0` (the actual Bend config) and matches the
Bend-lab record to `4.9e-6`; with `wd = 0.1` it matched the comparator's PyTorch run.
Both findings are recorded in `docs/case-for-blood.md`.

## CUDA

See [docs/cuda.md](docs/cuda.md) for the full path. In short:

```sh
eval "$(sh scripts/setup_cuda_deps.sh --eval)"
blood test cuda/                                # 9 CUDA tests
blood build --release cuda_demo.main -o /tmp/cuda_demo
LD_LIBRARY_PATH="$PWD/.deps/cuda/lib:${LD_LIBRARY_PATH:-}" /tmp/cuda_demo
```

`cuda_demo` on the RTX 5060 Laptop (sm_120), `results/cuda_matmul.txt`:

| Shape | max err | CPU 1t | CPU par (28t) | GPU e2e | GPU 64v device-only | cuBLAS device-only |
|---|---:|---:|---:|---:|---:|---:|
| 64x784x128 | 0.0 | 0.175 ms / 74 GF/s | 0.133 ms / 97 GF/s | 0.131 ms / 98 GF/s | 0.054 ms / 236 GF/s | 0.0165 ms / 777 GF/s |
| 784x64x128 | 0.0 | 0.151 ms / 85 GF/s | 0.241 ms / 53 GF/s | 0.118 ms / 109 GF/s | 0.0051 ms / 2523 GF/s | 0.0108 ms / 1192 GF/s |
| 512³ | 0.0 | 3.30 ms / 81 GF/s | 0.605 ms / 444 GF/s | 0.557 ms / 482 GF/s | 0.119 ms / 2261 GF/s | 0.0908 ms / 2957 GF/s |
| 1024³ | 0.0 | 29.87 ms / 72 GF/s | 3.20 ms / 672 GF/s | 2.50 ms / 859 GF/s | 0.616 ms / 3485 GF/s | 1.235 ms / 1739 GF/s |

The `cuda/` package also has `DeviceTensor` (device-resident buffers), cuBLAS
wrappers (`sgemm_nn`, `sgemm_tn`, `sgemm_nt`), streams (`stream_create`,
`copy_htod_async_f32`, `copy_dtoh_async_f32`, events) and a double-buffered
`matmul64v` kernel with `float4` B loads. `cuda_demo streams` measures 32 MiB
H2D/D2H copies at ~7.2-8.0 GB/s, with async and two-stream copies within noise of
synchronous PCIe-bound copies (`results/cuda_streams.txt`). `cuda_demo mnist` trains
the full MNIST MLP on the GPU (see below).

A PyTorch GPU baseline is now available too: `torch==2.14.1+cu130` installed in
`/home/adeerkhan/github/blood/.venv-cu130` (the local system wheel remains
`2.14.1+cu126`, which lacks sm_120 kernels). `scripts/torch_gpu_matmul.py`
(`results/torch_gpu_matmul.txt`) measures batched PyTorch GPU matmul at
509 / 1715 / 3941 / 2102 GFLOP/s for 64x784x128 / 784x64x128 / 512³ / 1024³
(versus Blood `matmul64v` 236 / 2523 / 2261 / 3485 GFLOP/s in its saved run).

## Bend-lab diffusion-2d (two moons)

`demos/diffusion2d.blood` ports Bend-lab's `examples/diffusion/two_moons/main.bend`:
128 unnormalised two-moons points, 10 inputs (2 noised coordinates + 8 time
embedding values), 3 linear layers with SiLU (10→64→64→2), 64-step linear
schedule, 4000 full-batch AdamW steps (lr 0.01, wd 0), then 128 samples by the
ancestral DDPM loop and by DDIM (every 4th rung, eta 0). Compared with Bend-lab's
NumPy twin (`reference/test_diffusion.py`) and the Bend record
(`scripts/diffusion2d_compare.py`, `results/diffusion2d_compare.txt`):

| metric | Blood | NumPy twin | Bend record |
|---|---:|---:|---:|
| `data_mean` (x, y) | 0.5, 0.25 | 0.5, 0.25 | — |
| `data_std` (x, y) | 0.86602545, 0.4941236 | 0.866025, 0.494124 | — |
| `first_loss` | 152.9537000 | 152.9537048 | 152.9536900 |
| `final_loss` | 0.0569123 | 0.0569123 | 0.0649613 |
| `sample_mean` x / y | 0.385002 / 0.028343929 | 0.3850017 / 0.0283446 | 0.3850035 / — |
| `sample_std` x / y | 0.59922546 / 0.42350155 | 0.5992251 / 0.4235015 | 0.5992255 / — |
| `ddim_mean` x / y | 0.24796076 / -0.20402102 | 0.2479608 / -0.2040205 | — |
| `ddim_std` x / y | 0.37296665 / 0.6574882 | 0.3729667 / 0.6574883 | — |

The 101 printed loss lines stay within 4.8e-6 of the NumPy curve. Blood trains 4000
steps and samples both ways in 0.42 s wall. `should_print` matches
Bend-lab's `i = 1, 39, 79, ...` print schedule.

## Bend-lab looped transformer

Ported Bend-lab's `examples/looped_transformer` (a Bend arm of burn-lab/looped):
four stored blocks (prelude, two shared middle blocks looped `passes` times, coda),
`d=32`, 4 heads, FF=64, vocab 39, sequence length 66, batch 8, RoPE, RMSNorm,
SwiGLU, answer-only cross-entropy, BendTorch's uniform `[-0.5, 0.5)` `rand_f32`
init (seed 12345) and exact parameter order. New Tape ops built for it:
`RMSNorm`, `RoPE`, `LinearNB`, `GatherRows`, plus `Attention` generalized past 16
positions (all finite-difference tested).

`python3 scripts/looped_compare.py --full` (saved in `results/looped_compare.txt`):

| engine | arm | passes | train s | eval s | final loss | seen 1-8 | unseen 9-12 | hop 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Blood | plain | 1 | 16.95 | 0.49 | 2.0886405 | 16.50% | 18.55% | 20.31% |
| PyTorch 1t | plain | 1 | 24.67 | 0.00 | 2.0886402 | 16.50% | 18.55% | 20.31% |
| Blood | looped | 4 | 45.26 | 1.40 | 2.1453707 | 16.11% | 19.53% | 20.31% |
| PyTorch 1t | looped | 4 | 59.48 | 0.00 | 2.1453705 | 16.11% | 19.53% | 20.31% |

- Blood's first two non-zero training losses match Bend-lab's REPORT exactly:
  `3.7129683` / `3.8758838` vs `3.712968` / `3.8758836`.
- Gradients on batch 0: **43,777 numbers** (loss + 40 parameter gradients),
  1,873 bit-identical, worst **0.104** of the BendTorch tolerance vs PyTorch.
  20 AdamW steps: worst **0.014** of tolerance.
- Plain 2000-step final loss `2.0886405` matches Bend-lab's reported `2.0886405`,
  and the eval numbers (`16.50%` seen, `18.55%` unseen, `20.31%` hop 1) match both
  Bend-lab's REPORT (`16.5%`, `18.6%`, `20.3%`) and our PyTorch twin exactly.
- Both engines train at the same time, one thread each on its own core. Blood takes
  17.0 s against PyTorch's 24.7 s on the plain arm and 45.3 s against 59.5 s on the
  looped arm; more threads do not speed PyTorch up on a model this small.
- The looped arm is still below chance on the task, matching Bend-lab's conclusion that looping does not help here.
- The looped arm matches our PyTorch twin but not Bend-lab's REPORT row
  (2.2999907 / 10.3% / 10.7%). That row comes from a bug in Bend-lab: its `Repeat`
  goes back through the passes in forward order, so with more than one pass the
  gradients are wrong. PyTorch with the same mistake gives Bend-lab's seed 0 loss
  exactly (2.2960918); see `docs/parity.md` F13.

## More Bend-lab classical tasks

`scripts/classical_compare.py` (saved in `results/classical_compare.txt`):

| task | Blood | NumPy | Bend-lab record | gate |
|---|---:|---:|---:|---|
| wine-kmeans inertia / sizes | 50645.645 / [2384, 990, 3123] | 50645.5625 / same | 50645.644560 / same | 1.0 (Bend-lab's own) |
| cancer-naive-bayes accuracy | 0.98540145 | 0.985401459854 | 0.985401459854 | 1e-6 |
| iris-crossval mean accuracy (seed 42) | 0.93333334 | 0.93333333 | 0.9333333 (Bend run seed 42) | 1e-5 |
| cancer-knn accuracy | 0.978102189781 | 0.978102189781 | 0.978102189781 | 1e-6 |
| wine-pca explained variance | 0.275442604414 | 0.275442604414 | 0.275442604414 | 1e-3 |
| iris-mlp accuracy | 0.9866667 | 0.9866667 | 0.9733333 | 0.06 |

`wine-kmeans` matches Bend's F32 result exactly (`50645.645` vs `50645.644560`)
and matches NumPy's sizes; the NumPy inertia differs by 0.08 because F32 vs F64
summation over 6497 rows drifts, which is why Bend-lab's own test uses tolerance
1.0. `iris-crossval` reproduces Bend's xoshiro128** stratified folds and matches
Bend's seed-42 run; the NumPy record in `results/latest-numpy` came from a
different trainer/fold snapshot.

## Bend-lab periodic transformer

`demos/periodic_transformer.blood` ports Bend-lab's
`examples/transformers/periodic/main.bend`: embedding [8, 16], RMSNorm,
single-head causal attention over 2 sequences of 16 positions, output projection,
RMSNorm, linear head [16, 8] (no residual, matching the actual Bend example),
mean cross-entropy, 200 AdamW steps (lr 0.01, wd 0) on the periodic sequence
0..7. `scripts/periodic_compare.py`:

- first loss **2.3591433** against Bend-lab's recorded **2.3591437** (PyTorch twin
  2.3591430);
- final loss 0.0021142 vs PyTorch 0.0021143, accuracy **1.0** both;
- gradients on step 0: 1,313 numbers, worst **0.108** of the BendTorch tolerance;
- 200-step loss curve max |delta| **3.3e-6** (absolute), an honest float32 drift
  after Adam (`results/periodic_compare.txt`).

## GPU MNIST MLP training in Blood

`cuda_demo mnist` trains the 784-128-10 ReLU MLP with every matrix product in
cuBLAS and bias/ReLU/colsum/AdamW in NVRTC-compiled CUDA kernels, all launched from
Blood through `extern service` FFI. Same BendTorch init and seeded shuffle as the
CPU demo. `python3 scripts/cuda_mnist_compare.py`:

| engine | train ms (1 epoch) | loss | test acc |
|---|---:|---:|---:|
| Blood GPU (RTX 5060, cuBLAS + NVRTC kernels) | 194 | 0.3395316 | 94.10% |
| PyTorch GPU (torch 2.14.1+cu130, eager) | 1360 | 0.3395091 | 94.11% |
| Blood CPU parallel (28t PoolTasks) | 776 | 0.3394596 | 94.11% |
| PyTorch CPU 1 thread | n/a | 0.3395093 | 94.11% |

GPU evaluation of the 10k test rows takes 7 ms. GPU training is **4.0x** faster
than 28-thread Blood CPU (4.8x in an earlier run) and **~7x** faster than PyTorch
eager GPU on this tiny-batch MLP (PyTorch pays per-op launch/autograd overhead
for 938 tiny batches; on large matmuls PyTorch GPU is competitive, see below).
That CPU run is older than the CPU speedups since: an epoch now takes about 270 ms
(`results/mnist_compare.md`), so today the GPU would be about 1.4x faster. The two have not been timed
side by side again.
The isolated cu130 install needed a venv on the home filesystem because
`/tmp/opencode` is a small tmpfs (`Disk quota exceeded`). The `cuda_demo` tests check GPU forward
logits and one complete AdamW step (gradients, bias grads, ReLU backward, AdamW)
against a scalar CPU reference (both pass). A real bug in our demo was caught by
this comparison: the per-batch Adam step index was not incremented, which gave
93.59% instead of 94.10%; after the fix the 10-batch mean loss matches PyTorch to 7
digits (2.08515).

Full CUDA details are in [docs/cuda.md](docs/cuda.md).

## Benchmarks

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23, PyTorch 2.14.1 (CPU), NumPy 2.5.5. Release builds.
Laptop CPU frequency/load drifts across sessions (we observed 2–3× absolute drift),
so compare numbers inside one paired run. In the latest run other programs were using
a few cores, which slows runs with many threads the most; raw outputs are in [`results/`](results/).

### MNIST MLP — Blood vs PyTorch

784-128-10 ReLU, batch 64, Adam lr 1e-3, He normal init, 60k train / 10k test.
`python3 scripts/mnist_compare.py` (`results/mnist_compare.md`):

| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default (2 epochs) | Blood parallel (`PoolTasks`) | 271 | 96.52% | 0.1344 |
| default (2 epochs) | Blood sequential | 402 | 96.52% | 0.1344 |
| default (2 epochs) | PyTorch 1 thread | 906 | 96.80% | 0.1335 |
| default (2 epochs) | PyTorch default (20t) | 756 | 96.80% | 0.1335 |
| wide h=512 (1 epoch) | Blood parallel | 880 | 96.74% | 0.2282 |
| wide h=512 (1 epoch) | Blood sequential | 1562 | 96.74% | 0.2282 |
| wide h=512 (1 epoch) | PyTorch 1 thread | 2496 | 96.69% | 0.2266 |
| wide h=512 (1 epoch) | PyTorch default | 1436 | 96.66% | 0.2265 |
| batch=256 (1 epoch) | Blood parallel | 173 | 93.44% | 0.4379 |
| batch=256 (1 epoch) | Blood sequential | 370 | 93.44% | 0.4379 |
| batch=256 (1 epoch) | PyTorch 1 thread | 656 | 93.56% | 0.4435 |
| batch=256 (1 epoch) | PyTorch default | 568 | 93.56% | 0.4435 |

Blood parallel was the fastest run in all three configs, and Blood sequential beat PyTorch on one
thread in all three. The accuracies differ because the two draw different starting weights and batches.

### Kernels — paired run

`python3 scripts/bench_compare.py` (`results/bench_compare.md`; each PyTorch thread
config runs in its own fresh process because switching `torch.set_num_threads` in
one process leaves OpenMP pools spinning on this machine):

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.164 ms (78.4 GF/s) | 0.100 ms (128.5) | 0.118 ms (108.6) | 0.035 ms (363.8) | 0.077 ms (166.9) |
| 784x64x128 | 0.156 ms (82.6) | 0.094 ms (136.8) | 0.123 ms (104.6) | 0.034 ms (374.7) | 0.039 ms (332.9) |
| 512³ | 3.085 ms (87.0) | 0.592 ms (453.2) | 2.618 ms (102.5) | 0.423 ms (635.1) | 4.633 ms (57.9) |
| 1024³ | 26.171 ms (82.1) | 2.745 ms (782.4) | 21.882 ms (98.1) | 3.620 ms (593.3) | 6.889 ms (311.7) |

| Kernel | Blood | PyTorch 1t | PyTorch default |
|---|---:|---:|---:|
| Elementwise add, 1M f32 | 0.313 ms | 0.352 ms | 0.042 ms |
| cross_entropy, 64x65 | 0.0034 ms | 0.0069 ms | 0.0151 ms |
| softmax, 64x65 | 0.0031 ms | 0.0064 ms | 0.0096 ms |
| Adam step, 100,352 params | 0.045 ms | 0.162 ms | 0.169 ms |

What the kernels do: `f32x8` FMA matmul with a 4×16 register tile, `a` row slices,
B packed into contiguous 16-column panels (the last one zero-padded, so narrow and ragged
shapes stay on the SIMD path), and `jt`-outer loop order; fewer than 8 rows skip packing (fewer
than 25 when `b` is over 2 MB); matmul is split across `PoolTasks` row chunks for the parallel
path, from 0.8 million multiply-adds up.

## Status and next

Working: tensors, SIMD matmul, full transformer op set in the Tape (including
RMSNorm, RoPE, LinearNB, GatherRows, Softmax/SoftmaxCausal, LayerNorm, GELU,
Embedding, Transpose, RowBias, causal or full Attention with shared key/value heads,
2D RoPE), arithmetic with broadcasting, sums and means along axes, permute, narrow,
concatenate and stacked matmul, convolutions, max pooling, group/instance/batch norm, dropout, Adam/AdamW/SGD+momentum,
a `Trainer` with accumulation, clipping, schedules and checkpoints,
MNIST/MLP/tiny-Llama/flow-2d/char-LM/diffusion-digits/diffusion-2d/classical/
looped-transformer demos, BendTorch and Bend-lab twins passing, CUDA driver API +
NVRTC + cuBLAS + DeviceTensor + streams + double-buffered `matmul64v` + full GPU
MNIST training from Blood, benchmarks and report generator, 126 tests, clean lint.

Next tracks:
1. **Kernel quality**: our packed `matmul_f32_packed` inner loop is now branch-free
   per `p` step (verified by disassembly; LLVM unrolls it 2x), and in-place Adam +
   reused packing scratch cut MNIST train time ~13% (old 875-896 ms vs new 764-768 ms
   in interleaved runs). Cross-entropy and softmax on 64x65 now take about half of
   PyTorch 1t's time; PyTorch's single-thread matmul is still 1.2-1.4x as
   fast, and GELU and the forward pass of tanh take 4-9x as long as PyTorch's. `--lto thin`/`full` build but measured no gain; PGO needs
   `llvm-profdata`, which this machine lacks.
2. **CUDA completeness**: overlap copies and kernels with streams, a GPU backend
   for the generic Tape, and GPU kernels for softmax, layer norm, RoPE and
   cross-entropy.
3. **More Bend-lab ports**: vision / Mamba-style sequences; the report generator
   (`scripts/report.py`) writes `results/report.json`, `results/index.md` and
   `results/summary.svg`.
4. **Upstream Blood**: turn the local findings ledger into minimal repros and
   issues (Blood accepts issues, not outside PRs) after maintainer review.
