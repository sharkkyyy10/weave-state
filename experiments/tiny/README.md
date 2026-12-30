# The tiny experiment

A controlled testbed for adapter merging that runs on a laptop CPU in under three minutes.

```bash
python experiments/tiny/run.py           # full run, writes site/public/data/{experiment,conflicts}.json
python experiments/tiny/run.py --quick   # 200-step smoke run (used by scripts/check.sh)
python scripts/readme_numbers.py         # copy the measured numbers into README.md
```

## Design

- **Base model:** 4-layer causal transformer, d=128, 4 heads, MLP ratio 4, rotary positions,
  60-symbol vocabulary. Trained from scratch (seed 7) for 2,000 steps of 24 sequences on a mixed
  synthetic language: copy, predecessor lookup, a sparse bigram "grammar", 3-digit increment and
  carry-free digit-wise sums. The base model never sees the two adapter tasks and scores 0% on both.
- **Adapters:** rank-8 LoRA (alpha 16) on every block's `attn.q`, `attn.v` and `mlp.up`, 400 steps,
  learning rate 1e-2, with 25% of every batch replayed from the pretraining mix so an adapter also
  learns to leave unrelated behaviour alone.
  - **reverse:** reverse 6–10 distinct letters (`REV a b c = c b a`).
  - **arith:** add two 3-digit numbers (`ADD 1 2 3 + 4 5 6 = …`), written least-significant digit
    first so carries flow in the order the model writes digits.
- **Metric:** exact match of the whole answer under teacher forcing, which equals greedy decoding
  (a test checks this) at the cost of one forward pass.
- **Merges:** `sum`, `ties`, `orthogonal` and `auto` at the default conflict threshold 0.5, plus an
  `auto` threshold sweep that is reported but never used for the headline.

## Leases and forecast

- **Forecast** (before any adapter is trained): gradients of each task's loss with respect to every
  target weight on 32 probe batches; rank-8 gradient subspaces; per-layer `omega`, compared with the
  overlap measured after training.
- **Leases:** data-driven from the base model's activations on each task's probe batches. `arith`
  leases 8 read directions per layer first, then `reverse` leases 64 of the remaining 120 (reverse
  needs far more read directions; with 32 or fewer its adapter barely learns). Both leased adapters
  train with `LeaseConstraint`, then merge with `auto`.
- **Why leases fall short of the plan's 95% target here:** in layer 0 the two tasks' inputs are
  cleanly separable (letters vs digits), but from block 1 on, the 128-wide residual stream carries
  both tasks in nearly every direction: at most 2 directions per layer carry 100x more energy for one
  task than the other. A lease controls which inputs an adapter reads; when no direction is quiet
  for the other task, some of its inputs still reach the leased adapter.

## Merge oracle (moonshot)

Gradients and a diagonal Fisher (per-example, estimated from 32 batch means of 16 examples) are
collected for each task at the naive `sum` merge, and every (layer, strategy) pair's loss change is
predicted with `g·δ + ½ F·δ²`. The per-layer greedy choice is evaluated once on probe batches (not
the test set); if it is worse than the reference, the oracle falls back to it.

Expanding at each task's own optimum was tried first and was worse: at a confident optimum the
gradients and Fisher are nearly zero and the quadratic model cannot see the loss rising. Even at
the naive merge, the deltas here are as large as the base weights, so the local model misranks
strategies (see `oracle` in `experiment.json`). The acceptance checks are not met, so the oracle
stays off by default (`MOONSHOT=1` or `?moonshot=1` on the site surfaces it). A unit test shows the
predictions are exact when the loss is a diagonal quadratic.

## Reproducibility

Every random draw goes through `weave.rng`; torch runs with `use_deterministic_algorithms(True)`
and one intra-op thread per process. The two adapters train in separate processes (each single
threaded) so the full run fits the time budget; that does not change any result. On the same
platform (CPU, torch version, Python version) the outputs are bit-for-bit identical apart from
the `timing_s` field. Across platforms and torch versions, floating-point reductions differ and
training can land somewhere else entirely: across seeds the reverse adapter alone ranges from 4%
to 97%. Regenerate the files rather than comparing them across machines, and judge a result by
its spread over seeds (`python scripts/seed_sweep.py`, which writes `site/public/data/seeds.json`).

The full run also writes `experiments/tiny/.cache/` (base model and both adapters, git-ignored),
which `suite.yaml` uses so you can try the CLI on real adapters:

```bash
weave init && weave add experiments/tiny/.cache/reverse.safetensors && weave commit -m reverse --eval experiments/tiny/suite.yaml
```
