| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default | Blood parallel | 480 | 96.52% | 0.1344 |
| default | Blood sequential | 678 | 96.52% | 0.1344 |
| default | PyTorch 1 thread | 1028 | 96.80% | 0.1335 |
| default | PyTorch default | 840 | 96.80% | 0.1335 |
| wide h=512 | Blood parallel | 1565 | 96.74% | 0.2282 |
| wide h=512 | Blood sequential | 2759 | 96.74% | 0.2282 |
| wide h=512 | PyTorch 1 thread | 2639 | 96.69% | 0.2266 |
| wide h=512 | PyTorch default | 1906 | 96.66% | 0.2265 |
| batch=256 | Blood parallel | 370 | 93.44% | 0.4379 |
| batch=256 | Blood sequential | 649 | 93.44% | 0.4379 |
| batch=256 | PyTorch 1 thread | 694 | 93.56% | 0.4435 |
| batch=256 | PyTorch default | 485 | 93.56% | 0.4435 |
