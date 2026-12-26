| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default | Blood parallel | 928 | 96.51% | 0.1344 |
| default | Blood sequential | 1171 | 96.51% | 0.1344 |
| default | PyTorch 1 thread | 1234 | 96.80% | 0.1335 |
| default | PyTorch default | 1187 | 96.80% | 0.1335 |
| wide h=512 | Blood parallel | 2856 | 96.74% | 0.2280 |
| wide h=512 | Blood sequential | 4543 | 96.74% | 0.2280 |
| wide h=512 | PyTorch 1 thread | 3635 | 96.69% | 0.2266 |
| wide h=512 | PyTorch default | 2572 | 96.66% | 0.2265 |
| batch=256 | Blood parallel | 563 | 93.43% | 0.4380 |
| batch=256 | Blood sequential | 948 | 93.43% | 0.4380 |
| batch=256 | PyTorch 1 thread | 875 | 93.56% | 0.4435 |
| batch=256 | PyTorch default | 618 | 93.56% | 0.4435 |
