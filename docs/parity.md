# Parity with BendTorch and Bend-lab

What bloodTorch has from [BendTorch](https://github.com/nuxyel/BendTorch) and
[Bend-lab](https://github.com/adeerkhan/bend-lab), what is missing, and how each row is checked.

| Status | Meaning |
|---|---|
| `done` | the check in the row passes |
| `partial` | some of it passes; the row says what is missing |
| `todo` | not started |
| `blocked` | cannot go on; the row says why |
| `won't do` | left out on purpose; the row says why |

Every `done` and `partial` check below passed on 2026-12-30, unless its row gives another date.
PyTorch comparisons use `|blood - torch| <= 1e-6 + 1e-5*|torch|` unless a row says otherwise.

## Fixes

| Id | Problem | Status | Measured |
|---|---|---|---|
| F1 | Matmul was scalar below 16 columns or 4 rows | `done` | 64x128x10: 38.9 to 3.7 us; 1x1024x1024: 3846 to 101 us (one thread) |
| F2 | Adam slowed down over 30x once moments went subnormal | `done` | MNIST epochs 2-6: 715 to 507 ms (all threads) |
| F3 | SGD with momentum slowed down the same way, and its loop was scalar | `done` | 100,352 weights, one thread: 172 to 24 us per step; after 1,000 steps without gradient 8,646 to 21 us; same bits otherwise |
| F4 | `Tensor.sum`, `Tensor.mean`, MSE and cross-entropy added up in one running `f32` | `done` | a million 0.1s: within 1e-6 relative, was off by about 1%. Norms still sum in `f32`: at widths up to 128 their scale is within 3e-7 |
| F5 | Softmax and cross-entropy were scalar, in five copies | `done` | one 8-lane kernel, one thread: softmax 64x65 30.8 to 3.0 us (PyTorch 5.8), cross-entropy 30.5 to 4.1 us (PyTorch 6.4); worst of eight shapes 1.3x PyTorch |
| F6 | Few rows times a very large matrix | `done` | 4x1024x1024: 576 to 195 us, PyTorch 127; 8x1024x1024: 648 to 332 us, PyTorch 223 (one thread) |
| F7 | Small matmuls gain little from threads | `partial`: 64x784x128 still takes about 65 us, PyTorch 26 | below 0.8 million multiply-adds the threads cost more than they saved and are no longer used: 64x128x10 went from 19.7 to 4.5 us. The rest is start-up: the pool starts chunks about 1.3 us apart, and most run on this CPU's slower cores (19 us a chunk against 10) |
| F8 | The looped transformer trains slower than PyTorch | `done` | 2,000 steps, both engines at once, one thread each: plain arm 17.0 s, PyTorch 24.7 s; looped arm 45.3 s, PyTorch 59.5 s. Before: 32.5 s and 84.2 s. The old PyTorch figure (17.9 s) was labelled one thread but used 20. Attention forward 976 to 228 us (PyTorch 237), backward 1,459 to 675 us (PyTorch 424) |
| F9 | Adam's update was written twice, one of them scalar | `done` | one shared 8-lane kernel; Llama step 84 to 10 us (22,752 weights, one thread) |
| F10 | `1 - beta` was computed in `f32` | `done` | betas are `f64` now. Second moments were off by 1.3e-5 relative, now within 1e-6. Training did not drift because of it: after 100 steps the tiny Llama was 0.5x as far from a float64 run as PyTorch before, 0.6x after |
| F11 | `backward_par` was only tested to 1e-5 | `done` | identical bits for loss and every gradient, seven batch sizes from 1 to 131 |
| F12 | diffusion-digits' final loss differed from both references | `done` | not a bug: one step's loss is mostly chance. Blood stays within 6e-6 of a `float64` run through step 298. Moving the starting weights by one rounding step makes the last loss anything from 0.012 to 0.063 in Blood (17 runs) and 0.027 to 0.070 in NumPy (18 runs). The mean over steps 2,000 to 2,998 agrees: 0.189 and 0.192. The first loss was 6.4e-6 off, now 1.3e-7 (F4) |
| F13 | The looped arm differs from Bend-lab's records | `done` | 2.1453705 is right; Bend-lab's is a bug there, not a seed difference. Its `Repeat` goes back through the passes in forward order, so each pass's gradient uses another pass's activations. PyTorch with that order gives its seed 0 record exactly (2.2960918) and seed 1 within 3e-7. Seeds 2 and 12345 land 0.0015 and 0.008 away, less than one rounding step in the starting weights moves them |
| F14 | `demos/flow2d.blood`'s header gave the wrong weight decay | `done` | the code was right: Bend-lab also runs 0. The 0.1 was the next field of its config, `1 - beta1` |
| F15 | README text and table disagreed on softmax and cross-entropy | `done` | both now come from `results/bench_compare.md`: 64x65 takes about half of PyTorch's one-thread time |
| F16 | Benchmark tables and charts predated F1 to F8 | `done` | every CPU result under `results/` was measured again and the charts redrawn. The CUDA results are the older ones |

## BendTorch: training

| Id | Item | Status | Check |
|---|---|---|---|
| T1 | SGD, momentum, Adam, AdamW | `done` | `scripts/mnist_twin_compare.py`, `scripts/mlp_compare.py` |
| T2 | One training step for any model and loss | `done` | `Trainer` in `torch/train.blood`. Ten demos use it instead of their own loops, and `demos/iris_mlp.blood` no longer writes out its gradients. Every training demo but that one prints what it printed before, digit for digit |
| T3 | Gradient accumulation | `done` | BendTorch `reference/test_accum.py` cases, 8 seeds, in `scripts/mlp_compare.py`: one batch gives a whole step's bits; four batches of 5 rows match PyTorch within 0.035 of tolerance, and one batch of 20 rows within 1.2e-7 |
| T4 | Learning-rate schedules, clipping by global norm | `done` | `scripts/mlp_compare.py`: warm-up and cosine against `LinearLR` and `CosineAnnealingLR` within 1e-6 relative; clipping against `clip_grad_norm_`, 96 steps, half of them clipped, worst 0.033 of tolerance |
| T5 | Adam with L2 decay, configuration check | `done` | BendTorch `reference/test_cfg.py` cases in `scripts/mlp_compare.py`; refused settings in `torch/train_tests.blood` fail with `BadConfig` and change nothing |
| T6 | Initializers: norm gains at 1, fan-in | `done` | `torch/train_tests.blood`: gains, biases, bound and spread over 100,000 draws, against PyTorch's rules for `nn.Linear` and `kaiming_normal_` |
| T7 | Checkpoints: save, resume, same bits | `done` | any model on a `Tape`: the character transformer, 30 steps, a new process and 20 more give the bytes of 50 straight (`scripts/char_lm_compare.py`); all five optimizers on the 7-6-3 MLP. A cut file, any one damaged byte or another model's file is refused |
| T8 | 7-6-3 MLP, every optimizer, 12 seeds | `done` | BendTorch `reference/test_mlp.py` cases in `scripts/mlp_compare.py`: 12,384 numbers, worst 0.089 of tolerance. Its BF16-moment optimizers wait for N4 |

## BendTorch: layers and losses

| Id | Item | Status | Check |
|---|---|---|---|
| L1 | Linear, LinearNB, Embedding, ReLU, Tanh, SiLU, exact GELU | `done` | finite differences in `torch/autograd_tests.blood`; twins |
| L2 | Softmax, LayerNorm, RMSNorm, RoPE, causal attention | `done` | same |
| L3 | CrossEntropy, MSE | `done` | same |
| L4 | Sigmoid, tanh-form GELU, LogSoftmax, NLL | `done` | `scripts/layers_compare.py act`: 10 seeds, NaN, infinities, signed zeros, subnormals; finite differences in `torch/layer_tests.blood` |
| L5 | Dropout with a reproducible mask | `done` | `scripts/layers_compare.py act`: the mask BendTorch defines, output and gradient bit for bit |
| L6 | GroupNorm, InstanceNorm | `done` | `scripts/layers_compare.py norm`; InstanceNorm is `Tape.group_norm` with one channel per group, and is also compared with `F.instance_norm` |
| L7 | BatchNorm | `done` | `scripts/layers_compare.py norm`: training and evaluation, output, gradients and running statistics |
| L8 | Conv2d with and without bias, im2col, col2im, MaxPool2d | `done` | `scripts/layers_compare.py conv`: also stride, padding, dilation and groups, and the window matrix against `F.unfold` and `F.fold`; `torch/conv.blood` |
| L9 | Conv1d, ConvTranspose1d with and without bias | `done` | `scripts/layers_compare.py conv`: groups, stride, padding, dilation and output padding |
| L10 | Full attention | `done` | `scripts/layers_compare.py attn`: `Tape.attention_with`, causal or full |
| L11 | Grouped-query attention | `done` | `scripts/layers_compare.py attn`: `kv_heads` in `Tape.attention_with`; the two-layer Llama uses the same kernel (`scripts/tiny_twin_compare.py`) |
| L12 | 2D RoPE | `done` | `scripts/layers_compare.py attn`: `Tape.rope_2d`; one row of patches gives the bits of `Tape.rope` |
| L13 | Tied embeddings, Tile, broadcasting add and multiply, residual | `done` | `scripts/layers_compare.py shape`: `Tape.add` and `mul` broadcast as PyTorch, `repeat_rows` is Tile; tied embeddings and residuals are built from existing layers |
| L14 | First layer without an input gradient | `done` | `Tape.constant` inputs get no gradient in any layer; all demo outputs unchanged, and an MNIST epoch takes 0.322 s where it took 0.470 s (one core, best of 8) |
| L15 | adaLN and AdaIN | `done` | `scripts/layers_compare.py ada`: built from existing layers, against PyTorch and the `AdaIN1d` form |

## BendTorch: tensors, number formats, files, SmolLM2

| Id | Item | Status | Check |
|---|---|---|---|
| N1 | Rank 0 to 4 with broadcasting, and gradients | `done` | `scripts/layers_compare.py tensor`: add, subtract, multiply, divide on the random shapes of BendTorch's `reference/test_tensor.py`, sizes 1 and 0 included, and special values; `torch/elementwise.blood` |
| N2 | Axis sum and mean, reshape, permute, narrow, concatenate, batched matmul | `done` | same; the shapes that must be refused are in `torch/shape_tests.blood`; `torch/axes.blood` |
| N3 | BF16 and F16 conversion | `done` | `scripts/formats_compare.py half`: all 65,536 patterns of each format up and back, and 1.3 million numbers down, with PyTorch's bits; `torch/half.blood` |
| N4 | BF16 weights, moments and layer rounding | `partial`: `Tape.bf16` and BF16 moments in `Adam`; training a Llama with them is open | the `adamw16m` and `adamw16mv` cases of `scripts/mlp_compare.py` (from BendTorch `test_mlp.py` and `test_accum.py`); still to come: `test_tiny_mixed.py`, `test_tiny_bf16opt.py` |
| N5 | Int8 weights and matmul | `done` | `scripts/formats_compare.py int8`: numbers and scales with PyTorch's bits, products within the tolerance; `torch/int8.blood` |
| N6 | Precise long sums and dot products | `done` | `scripts/formats_compare.py sums`: `sum_f64` and `dot_f64` within the error bound of an `f64` sum, up to a million terms; `torch/tensor.blood` |
| N7 | safetensors reader and writer | `done` | `scripts/formats_compare.py files`: 24 files in `f32`, F16 and BF16 read and written again with PyTorch's bits, 18 damaged files refused; `torch/safetensors.blood` |
| N8 | SmolLM2-135M: loss, 3 AdamW steps, cached generation, fine-tune | `todo` | |
| N9 | SmolLM2-360M and 1.7B | `won't do`: too large for a 15 GB machine kept light | |

## Bend-lab: packages

| Id | Item | Status | Check |
|---|---|---|---|
| P1 | `metrics` | `done` | `scripts/learn_compare.py metrics` against scikit-learn; `learn/metrics.blood` |
| P2 | `preprocess`, `pipeline` | `done` | `scripts/learn_compare.py prep`, Bend-lab's offset and cancellation cases included; `learn/preprocess.blood` |
| P3 | `split`, `select`, grid search | `done` | `scripts/learn_compare.py folds grid`: KFold and StratifiedKFold row for row, Bend-lab's seeded shuffle, GridSearchCV over GaussianNB; `learn/split.blood`, `learn/select.blood` |
| P4 | `cluster` | `partial`: k-means inside `demos/wine_kmeans.blood` | Blood's `pkg/kmeans` passes every exact case of Bend-lab's `cluster` tests (offset, translated, cancellation, ties, constant rows); using it needs the package fetched from GitHub, not yet done |
| P5 | `report` | `done` | `scripts/learn_compare.py metrics`: numbers and the printed text of `classification_report`; `learn/report.blood` |
| P6 | `generative` | `done` | noise, time embedding, linear and cosine schedules, DDIM rungs and step: `scripts/learn_compare.py ddim`; `torch/random.blood` |
| P7 | `datasets`, `hf` | `done` for local files | `scripts/learn_compare.py data`: five files held to their SHA-256; `learn/datasets.blood`. No download client: the files come from a Bend-lab cache through `scripts/fetch_classical_data.sh` |

## Bend-lab: examples

| Id | Item | Status | Check |
|---|---|---|---|
| E1 | k-NN, naive Bayes (cancer), PCA, k-means, iris MLP, iris cross-validation | `done` | `scripts/classical_compare.py` |
| E2 | Periodic transformer | `done` | `scripts/periodic_compare.py` |
| E3 | flow-2d | `done` | `scripts/flow2d_compare.py 6000` |
| E4 | diffusion-2d | `done` | `scripts/diffusion2d_compare.py` |
| E5 | diffusion-digits | `partial`: gates pass, final loss unexplained (F12) | `scripts/diffusion_digits_compare.py` |
| E6 | Looped transformer | `partial`: plain and looped arms, one seed; no eight-block arm, seed sweep or short convolution | `scripts/looped_compare.py`; with `--full`, last run 2026-12-26 |
| E7 | Attention forward pass | `todo` | checksum 1.76295 within 1e-4 |
| E8 | Logistic regression on iris | `todo` | loss 1.0986 to 1.0672 over four steps |
| E9 | Naive Bayes on heart failure | `todo` | accuracy 0.950000 within 1e-6 |
| E10 | CIFAR denoiser and CIFAR training | `todo` | first loss 1e-4 relative; loss drop 2e-3 relative |
| E11 | ViT denoiser on digits | `todo` | first loss 1e-4 relative; legibility at least 0.75 |
| E12 | DiT | `todo` | Bend-lab `dit_*_check.py`, `test_dit_full.py` |
| E13 | Rectified-flow layers | `todo` | 14 checks in `test_rectified_flow_layers.py` |
| E14 | Flow on 64x64 flowers | `todo` | held-out legibility within 0.05 |
| E15 | Five-level UNet on flowers | `todo` | twin within 2e-5; held-out legibility at least 0.40 |
| E16 | GLM-5.3-Flash small, dense | `todo` | golden logits, loss and gradients |
| E17 | GLM linear attention and hybrid | `todo` | Bend-lab `test_glm53_bwd.py` |
| E18 | Mamba-3 block and its variants | `todo` | forward 1e-5, backward 1e-4 relative |
| E19 | Mamba-3 tiny language model | `todo` | 6.2476 bits per byte within 0.02 |
| E20 | MambaViT on MNIST | `todo` | forward 1e-5, 120 gradients 1e-4 |
| E21 | TEM | `blocked`: needs a decision; its Python version failed at 64x64 | |
| E22 | HiT, Dimba | `won't do`: Python references only, never ported to Bend | |

## GPU

| Id | Item | Status | Check |
|---|---|---|---|
| G1 | Matmul, cuBLAS, streams, MNIST training | `done` | `blood test cuda/ cuda_demo/`; `scripts/cuda_mnist_compare.py`, last run 2026-12-26 |
| G2 | The Tape on the GPU | `todo` | |
| G3 | Softmax, cross-entropy, norms, RoPE, attention kernels | `todo` | |
| G4 | Char transformer and ViT training against PyTorch on the GPU | `todo` | |
| G5 | `blood test` without the CUDA libraries installed | `todo` | |
