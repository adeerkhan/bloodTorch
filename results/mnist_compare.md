| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default | Blood parallel | 271 | 96.52% | 0.1344 |
| default | Blood sequential | 402 | 96.52% | 0.1344 |
| default | PyTorch 1 thread | 906 | 96.80% | 0.1335 |
| default | PyTorch default | 756 | 96.80% | 0.1335 |
| wide h=512 | Blood parallel | 880 | 96.74% | 0.2282 |
| wide h=512 | Blood sequential | 1562 | 96.74% | 0.2282 |
| wide h=512 | PyTorch 1 thread | 2496 | 96.69% | 0.2266 |
| wide h=512 | PyTorch default | 1436 | 96.66% | 0.2265 |
| batch=256 | Blood parallel | 173 | 93.44% | 0.4379 |
| batch=256 | Blood sequential | 370 | 93.44% | 0.4379 |
| batch=256 | PyTorch 1 thread | 656 | 93.56% | 0.4435 |
| batch=256 | PyTorch default | 568 | 93.56% | 0.4435 |
