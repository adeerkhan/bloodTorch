## Matmul (median ms; GFLOP/s in parentheses)

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.164 (78.4) | 0.100 (128.5) | 0.118 (108.6) | 0.035 (363.8) | 0.077 (166.9) |
| 784x64x128 | 0.156 (82.6) | 0.094 (136.8) | 0.123 (104.6) | 0.034 (374.7) | 0.039 (332.9) |
| 512x512x512 | 3.085 (87.0) | 0.592 (453.2) | 2.618 (102.5) | 0.423 (635.1) | 4.633 (57.9) |
| 1024x1024x1024 | 26.171 (82.1) | 2.745 (782.4) | 21.882 (98.1) | 3.620 (593.3) | 6.889 (311.7) |

## Elementwise add, 1M f32 (median ms)

| Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|
| 0.313 | 0.352 | 0.042 | 0.376 |

## Cross-entropy and softmax, 64x65 logits (median ms)

| Kernel | Blood | PyTorch 1t | PyTorch default |
|---|---:|---:|---:|
| cross_entropy | 0.0034 | 0.0069 | 0.0151 |
| softmax | 0.0031 | 0.0064 | 0.0096 |

## Adam step, 100,352 parameters (median ms)

| Blood (Tape + Adam) | PyTorch Adam 1t | PyTorch Adam default |
|---|---:|---:|
| 0.045 | 0.162 | 0.169 |

Torch default threads=20; Python torch measurements in fresh processes (see docstring).
