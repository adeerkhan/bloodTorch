## Matmul (median ms; GFLOP/s in parentheses)

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.140 (91.6) | 0.104 (123.2) | 0.105 (122.2) | 0.040 (321.1) | 0.070 (182.7) |
| 784x64x128 | 0.127 (101.2) | 0.058 (220.5) | 0.111 (116.1) | 0.032 (405.0) | 3.013 (4.3) |
| 512x512x512 | 2.630 (102.1) | 0.454 (591.8) | 2.206 (121.7) | 0.373 (720.3) | 5.417 (49.6) |
| 1024x1024x1024 | 22.984 (93.4) | 2.656 (808.5) | 17.777 (120.8) | 8.606 (249.5) | 15.737 (136.5) |

## Elementwise add, 1M f32 (median ms)

| Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|
| 0.299 | 0.288 | 3.256 | 0.341 |

## Cross-entropy and softmax, 64x65 logits (median ms)

| Kernel | Blood | PyTorch 1t | PyTorch default |
|---|---:|---:|---:|
| cross_entropy | 0.0264 | 0.0057 | 0.0143 |
| softmax | 0.0263 | 0.0051 | 0.1996 |

## Adam step, 100,352 parameters (median ms)

| Blood (Tape + Adam) | PyTorch Adam 1t | PyTorch Adam default |
|---|---:|---:|
| 0.099 | 0.143 | 1.702 |

Torch default threads=20; Python torch measurements in fresh processes (see docstring).
