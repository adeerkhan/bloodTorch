# bloodTorch

A place to test and present **Blood** for machine learning: a small pure-Blood `f32`
tensor library, reverse-mode autodiff, an Adam optimizer, a real MNIST training
loop, and kernels benchmarked against PyTorch / NumPy.

This sits beside the `blood/` compiler checkout in `/home/adeerkhan/github/blood`, the
same way `bendtorch/` and `bend-lab/` sit beside `bend/`. The long-form assessment is
in [docs/case-for-blood.md](docs/case-for-blood.md).

## What is here

| Path | What it is |
|---|---|
| `torch/` | the library: `tensor.blood` (row-major `f32` tensors + 4x16 SIMD matmul), `autograd.blood` (tape, sequential + `PoolTasks` parallel backward), `nn.blood` (Adam, He init) |
| `demos/mnist.blood` | 784-128-10 ReLU MLP on raw IDX MNIST files: 13-test-verified autograd, Adam, per-epoch timings, validation accuracy |
| `bench/main.blood` | single-thread vs `PoolTasks` matmul throughput CLI |
| `scripts/mnist_torch.py` | matching PyTorch reference for the MNIST demo |
| `scripts/bench_ops.py` | PyTorch / NumPy matmul baselines for the same shapes |
| `docs/case-for-blood.md` | the case so far: what Blood gives ML, measured results, gaps, next steps |

## Quickstart

Requires Blood `0.0.23` and Clang 22 (see the parent workspace notes for the local
LLVM library path).

```sh
export PATH="$HOME/.blood/bin:$PATH"

blood test                                   # 13 tests (autograd finite-difference checks, kernels, Adam)
blood run --release demos.main -- --epochs 2 # full MNIST MLP, parallel PoolTasks path
blood run --release demos.main -- --epochs 1 --seq   # sequential path
blood bench torch/bench_tests.blood          # kernel micro-benchmarks
blood run --release bench.main -- 512 512 512 16     # seq vs parallel matmul
python3 scripts/mnist_torch.py --epochs 2 --threads 1  # PyTorch reference
python3 scripts/bench_ops.py                 # PyTorch / NumPy matmul baselines
```

MNIST files are expected in `data/mnist/` (`sh scripts/fetch_mnist.sh` downloads
them from `https://storage.googleapis.com/cvdf-datasets/mnist/`; `data/` is
gitignored).
The demo accepts `--data DIR --epochs N --batch N --hidden N --lr X --seed N
--train-limit N --seq`.

## Results (first slice)

Machine: Intel Core i7-14700HX (28 logical CPUs), 15 GiB RAM, Linux x86-64,
Clang 22.1.8, Blood 0.0.23, PyTorch 2.14.1 (CPU), NumPy 2.5.5. Release builds.
Laptop timings vary run to run; these are representative outputs.

**MNIST MLP** (784-128-10 ReLU, batch 64, Adam lr 1e-3, He normal init, 60k train,
10k test, 2 epochs):

| Run | Epoch 1 | Epoch 2 | Loss (e1 / e2) | Test acc (e1 / e2) |
|---|---:|---:|---|---|
| Blood, parallel (`PoolTasks`) | 1.50 s | 1.79 s | 0.2961 / 0.1344 | 95.40% / 96.51% |
| Blood, sequential | 2.32 s | 2.47 s | 0.2961 / 0.1344 | 95.40% / 96.51% |
| PyTorch CPU, 1 thread | 2.02 s | 1.88 s | 0.2997 / 0.1335 | 95.39% / 96.80% |
| PyTorch CPU, default threads (20) | 3.37 s | 3.41 s | 0.2997 / 0.1335 | 95.39% / 96.80% |

Load time: Blood 0.25 s vs PyTorch 1.1-1.3 s. Blood's parallel run is
bitwise-identical to its sequential run (row-chunked matmul keeps each output
element's reduction order); the small accuracy gap to PyTorch comes from a
different RNG / initialization and shuffle order. Epoch 1 phase split for the
parallel run: gather 48 ms, forward 227 ms, backward 978 ms, Adam 245 ms.
Release binary: 364 KB; `torch/` library is ~1,050 lines of Blood (no `unsafe`, no
FFI).

**Matmul, single thread** (`blood bench`, GFLOP/s) vs PyTorch 1 thread / NumPy:

| Shape | Blood | PyTorch 1t | NumPy |
|---|---:|---:|---:|
| 64x784x128 | 0.406 ms / 31.6 | 0.266 ms / 48.3 | 0.160 ms / 80.5 |
| 784x64x128 | 0.387 ms / 33.2 | 0.296 ms / 43.4 | 1.885 ms / 6.8 |
| 512x512x512 | 8.25 ms / 32.5 | 7.55 ms / 35.6 | 5.35 ms / 50.2 |
| 1024x1024x1024 | 137.8 ms / 15.6 | 43.5 ms / 49.3 | 13.6 ms / 157.5 |

**Matmul with `PoolTasks`** (28 logical CPUs): 512³ 8.79 ms -> 1.25 ms
(30.5 -> 215 GFLOP/s, 7.1x); 1024³ 131.9 ms -> 10.94 ms (16.3 -> 196 GFLOP/s,
12.0x); 64x784x128 0.40-0.75 ms -> 0.11-0.15 ms (~87-117 GFLOP/s).

## Status

Working: tensors, SIMD matmul, linear/ReLU/tanh/cross-entropy autograd, Adam,
MNIST MLP training, parallel forward/backward, benchmarks. 13 tests pass;
`blood lint` is clean.

Not yet: transformers, GPU/CUDA or WebGPU compute, BLAS/CBLAS provider wiring,
quantized/GGUF inference, bf16, data loaders beyond IDX, model serialization.
The case doc lists the gaps and the next tracks.
