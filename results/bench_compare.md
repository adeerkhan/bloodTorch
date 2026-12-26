## Matmul (median ms; GFLOP/s in parentheses)

| Shape | Blood 1t | Blood par (28t) | PyTorch 1t | PyTorch default (20t) | NumPy |
|---|---:|---:|---:|---:|---:|
| 64x784x128 | 0.179 (71.6) | 0.138 (92.9) | 0.141 (91.4) | 0.029 (442.8) | 0.086 (148.7) |
| 784x64x128 | 0.169 (76.1) | 0.147 (87.6) | 0.150 (85.8) | 0.030 (422.9) | 1.805 (7.1) |
| 512x512x512 | 3.458 (77.6) | 0.666 (402.8) | 3.301 (81.3) | 0.440 (610.1) | 5.292 (50.7) |
| 1024x1024x1024 | 29.781 (72.1) | 4.540 (473.0) | 24.897 (86.3) | 11.280 (190.4) | 6.034 (355.9) |

## Elementwise add, 1M f32 (median ms)

| Blood | PyTorch 1t | PyTorch default | NumPy |
|---|---:|---:|---:|
| 0.353 | 0.408 | 0.043 | 0.404 |

## Cross-entropy and softmax, 64x65 logits (median ms)

| Kernel | Blood | PyTorch 1t | PyTorch default |
|---|---:|---:|---:|
| cross_entropy | 0.0295 | 0.0078 | 0.0088 |
| softmax | 0.0347 | 0.0072 | 0.0066 |

## Adam step, 100,352 parameters (median ms)

| Blood (Tape + Adam) | PyTorch Adam 1t | PyTorch Adam default |
|---|---:|---:|
| 0.049 | 0.263 | 0.169 |

Torch default threads=20; Python torch measurements in fresh processes (see docstring).
