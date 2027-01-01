# What makes BendTorch strong, and what BloodTorch should borrow

BendTorch is useful as more than a porting target. Its public README and reference oracle show a
project that turned a research codebase into a credible framework by combining four things:
**type-safe composition, exact PyTorch parity, proof/mutation discipline, and productized
benchmarking**. This note maps those ideas onto BloodTorch.

## 1. A model is a composable layer, not only a tape of ops

BendTorch's core abstraction is a layer with parameters `P`, input `X`, output `Y`, saved state `S`,
and a backward pass. `Seq`, `Fork`, `Both` and `Residual` compose layers whose types agree, so a
shape mismatch is a compile error rather than a training-time crash.

BloodTorch's `Tape` is different and in some ways more productive: ops build a dynamic graph and
reverse-mode autograd writes the backward formulas once. The gap is composition at the **model**
level. `torch/lightning.blood` adds a training-module boundary, but the next architectural step is a
small `Module`/`Layer` trait with parameter ownership and `Sequential`/`Residual` combinators over
Tape modules.

## 2. Laws and planted faults make correctness visible

BendTorch reports 58 proved laws and 233 planted bugs, of which 230 are caught by laws or tests.
Examples include adjoint laws for linear layers, causal-attention masking, GQA head routing,
parallel/sequential attention parity, and block-sum determinism.

BloodTorch already has strong parity evidence: finite-difference gradient tests, parallel-backward
bit parity, PyTorch/NumPy twins, and saved tolerances. It does **not** yet have:

- a mutation-testing script that plants faults and checks that tests fail;
- named invariant/law tests for attention, norms, convolution and broadcasting;
- a single scoreboard mapping every ported feature to its oracle.

The existing `scripts/*_compare.py` harnesses are a good base for both.

## 3. One training step, then many model demos

BendTorch keeps `Train.step` / `Train.accumulate` / `Train.flush` model-independent and builds MNIST,
the tiny Llama, SmolLM2-sized blocks and checkpoints from the same path. BloodTorch now has the same
low-level `Trainer`, plus the higher-level `fit` loop in `torch/lightning.blood`:

- `Supervised` and `Batch`;
- deterministic shuffled batch order;
- `LightningModule`;
- a concrete `Mlp`;
- train/validation loss and accuracy;
- early stopping;
- best-checkpoint bytes;
- TSV history via `FitReport.tsv()`.

The next Lightning-like features should be callbacks/loggers, file checkpoints, learning-rate
schedules inside `FitConfig`, and a data-loader API that avoids copying whole datasets for MNIST.

## 4. Performance claims are paired, measured and honest

BendTorch publishes a workload matrix against PyTorch and many other frameworks, pins hardware and
rounds, and explains where it is slower. Its `NOTES.md` records findings and decisions by date.

BloodTorch already follows the paired-run rule in `results/`, and the latest CPU numbers are strong
for the MLP and large matmul. The next gap is **layer-level performance**: convolution, norms,
attention, GELU/tanh and the new `learn` paths should have paired Blood/PyTorch benchmarks rather
than only correctness tests. A `scripts/layers_bench.py` plus saved output would make the next
optimization round evidence-driven.

## 5. Productization matters

BendTorch ships core/fast/GPU/load packages, a `Makefile` with `setup`, `check`, `mutate`, `bench`,
CI, a changelog, contribution guide, design notes and explicit limitations. BloodTorch has the
technical pieces but fewer maintainer workflows:

- no GitHub Actions workflow yet;
- no one-command CPU verify script;
- the evidence report is sometimes one commit behind `HEAD`;
- the local issue ledger is not yet connected to CI or the public issue list;
- GPU coverage is still MLP/matmul rather than the whole Tape.

A CPU CI job can run `blood check`, `blood test torch/ learn/ demos/`, and `blood lint`; CUDA tests
should remain an optional self-hosted job because they need the driver and `.deps/cuda` symlinks.

## 6. Keep the honest limitations section current

BendTorch's limitations doc explicitly says where it is 5–6× slower, where the GPU runtime dominates,
and which features are CPU-only. BloodTorch's `docs/case-for-blood.md` has the right instinct, but it
needs a Phase 2–6 update for the new layer library, `learn`, formats, Trainer and Lightning loop.

## Suggested order

1. **Verify and log the new Lightning path:** save the Iris output, add a smoke/evidence entry, run
   the full gate.
2. **Add a CPU CI workflow and `scripts/verify.sh`** so the 129 tests and lint stay green.
3. **Add layer benchmarks** for conv, norm, attention and activations.
4. **Introduce a Tape `Module` trait and `Sequential`** without replacing the dynamic Tape.
5. **Add mutation/invariant tests** for the most safety-critical kernels: attention masks,
   convolution indexing, broadcasting and parallel matmul.
6. **Expand the GPU backend** from MLP kernels to Tape ops: softmax, cross-entropy, norm, RoPE and
   attention.
