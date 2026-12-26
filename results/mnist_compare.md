| Config | Run | Epoch ms | Test acc | Loss |
|---|---|---:|---:|---:|
| default | Blood parallel | 780 | 96.51% | 0.1344 |
| default | Blood sequential | 842 | 96.51% | 0.1344 |
| default | PyTorch 1 thread | 826 | 96.80% | 0.1335 |
| default | PyTorch default | 629 | 96.80% | 0.1335 |
| wide h=512 | Blood parallel | 2285 | 96.74% | 0.2280 |
| wide h=512 | Blood sequential | 3087 | 96.74% | 0.2280 |
| wide h=512 | PyTorch 1 thread | 2208 | 96.69% | 0.2266 |
| wide h=512 | PyTorch default | 1318 | 96.66% | 0.2265 |
| batch=256 | Blood parallel | 444 | 93.43% | 0.4380 |
| batch=256 | Blood sequential | 693 | 93.43% | 0.4380 |
| batch=256 | PyTorch 1 thread | 618 | 93.56% | 0.4435 |
| batch=256 | PyTorch default | 1604 | 93.56% | 0.4435 |
