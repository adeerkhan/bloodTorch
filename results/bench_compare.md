## Matmul (median ms; GFLOP/s in parentheses)

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.137 (93.6) | 0.119 (108.3) | 0.105 (122.1) | 0.020 (636.6) | 0.067 (191.6) |
| 784x64x128 | 0.126 (102.2) | 0.076 (168.2) | 0.111 (116.0) | 0.022 (575.0) | 0.034 (380.7) |
| 512x512x512 | 2.601 (103.2) | 0.530 (506.7) | 2.182 (123.0) | 0.355 (757.0) | 2.842 (94.4) |
| 1024x1024x1024 | 20.510 (104.7) | 2.635 (814.9) | 17.283 (124.3) | 2.678 (801.8) | 5.858 (366.6) |

## Elementwise add, 1M f32 (median ms)

| Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|
| 0.274 | 0.290 | 0.031 | 0.331 |

## Adam step, 100,352 parameters (median ms)

| Blood (Tape + Adam) | PyTorch Adam 1t | PyTorch Adam default |
|---|---:|---:|
| 0.098 | 0.143 | 0.124 |

Torch default threads=20; Python torch measurements in fresh processes (see docstring).
