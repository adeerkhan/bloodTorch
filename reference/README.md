# BendTorch PyTorch reference scripts

`oracle.py`, `mnist_ref.py` and `tiny_ref.py` are copied from
[BendTorch](https://github.com/nuxyel/BendTorch) (MIT, nuxyel) so that the
bloodTorch twins can be checked against the same PyTorch twins that BendTorch
uses. The only change is the default data directory: it reads
`data/bendtorch/{mnist,tiny}` (copied from BendTorch by
`scripts/fetch_bendtorch_data.sh`) instead of BendTorch's `data/`.
