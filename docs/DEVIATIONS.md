# Deviations from the build plan

Everything below differs from `docs/BUILD_PLAN.md`, with the reason. Measured values live in
`site/public/data/experiment.json`; the README quotes them through `scripts/readme_numbers.py`.

## Results that miss the plan's targets

- **Leased merges keep about half of each task, not ≥ 95%.** Leases do what they promise in weight
  space (disjoint to ~1e-16, merged overlap ω ~1e-15, tested), but in the tiny model the two tasks'
  activations share nearly every direction from block 1 on: at most 2 directions per layer carry
  100x more energy for one task than the other. A lease controls which inputs an adapter reads, so
  some of the other task's inputs still reach it. The test asserts what holds (ω < 1e-4, leased
  merge beats the naive sum on both tasks, the target and whether it was met are recorded); the
  95% figure is reported as not met rather than tuned around.
- **The merge oracle misses two of its three acceptance numbers** (within 2% of the best uniform
  strategy; Spearman ≥ 0.7). Runtime (< 30 s) is met. Per the plan's moonshot rules the
  `MOONSHOT` flag stays off by default and the values are in the README; the oracle's maths is
  tested on a loss where the Taylor model is exact, and a test keeps the flag in agreement with the
  measured acceptance.

## Method choices the plan left open or that needed adjusting

- **Overlap ω is `min(ω_out, ω_in)`** (column and row spaces), not column spaces alone. A conflict
  then means both deltas read and write the same directions, and row-space leases give ω = 0
  exactly, which the plan's lease test requires.
- **The oracle expands around the naive `sum` merge**, not each task's own optimum. At a confident
  optimum the gradient and Fisher are near zero and the quadratic model cannot see the loss rise;
  that variant was tried first and was worse. The choice is confirmed once on probe data (never the
  test set) and falls back to the reference if worse.
- **Data-driven leases regularise by the branch's own energy scale** so sampling noise in the other
  branch's near-zero directions cannot tilt the block.
- **Tiny experiment design:** rotary positions; pretraining patterns that give the base model the
  skills the adapters compose (copy, predecessor lookup, increment, carry-free digit sums), with a
  higher learning rate for embeddings and MLPs; numbers written least-significant digit first;
  adapters trained with 25% replay of the pretraining mix; batch 24 for pretraining. Without these
  the base model could not support either adapter in the time budget (measured during design).
- **Parallel processes:** the four adapter trainings run in separate single-threaded processes.
  Each is deterministic; this only shortens the wall-clock time to fit the three-minute budget.
- **Exact-match accuracy under teacher forcing**, which equals greedy decoding (tested) at the cost
  of one forward pass.
- **Extra modules:** `weave/rng.py` (the single seeded-randomness helper the plan requires) and
  `weave/train.py` (the `weave.train.LeaseConstraint` import path the plan names). Extra dependency:
  `pyyaml` for `suite.yaml`.

## Toolkit and site

- **CSP:** the meta tag omits `frame-ancestors`. Browsers ignore that directive in a `<meta>` tag
  and log a console error, which would fail the required zero-console-errors test; the verbatim
  worker cannot add response headers.
- **Install instructions point at GitHub**, not PyPI: the package builds and passes `twine check`,
  but no PyPI credentials were available, so nothing was uploaded.
- **Process slip, fixed:** commit `feat: add subspace leases, lease-constrained training and
  conflict forecast` went in while `scripts/check.sh` reported two ruff line-length errors (a pipe
  hid the exit status). The next commit fixed them; since then every commit is made only when the
  gate's own exit status is zero. History was not rewritten (no force pushes).
- **`scripts/deploy.sh` accepts HTTP 202 for asset-upload buckets.** The live Cloudflare API
  answers 202 for every bucket except the last (201 with the completion token); the verbatim
  script stopped with "unexpected HTTP 202" on the first real deploy. One status pattern changed.
- **First-deploy race, not changed:** on the very first deploy `/healthz` returned 404 for a few
  seconds after the home page came up (the home check retries, the health check does not). The
  route was healthy moments later and the redeploy passed every smoke check, so the script was left
  as is.

## Additions after v1 (hardening and new features)

- **New commands beyond the plan:** `weave fsck`, `weave profile`, `weave replay`, the `regmean`
  strategy and `--balance`. They are additive; every plan command behaves as before, and commits
  without a merge recipe keep their old ids.
- **`auto` changes only when profiles exist:** with behavior profiles for both sides, `auto`
  resolves SEMANTIC layers with `regmean`. Without profiles it is exactly the plan's `auto`, and
  the experiment reports both (`auto` and `auto+profiles`).
- **Quick mode uses fewer probe batches** (4 instead of 32, 1 calibration batch) so the smoke test
  keeps its 60-second margin; the full run keeps the plan's 32.
- **Damage ground truth:** the semantic-conflict predictor is scored against the loss each task
  loses when the other adapter's change is added in one layer only, on the test batches. Nothing
  is selected with those numbers; RegMean's balance is chosen on separate probe batches.
- **`python -m weave.cli` registered only the first commands:** the `__main__` guard sat in the
  middle of the file. Moved to the end, with a test that runs the module form.
- **Single-seed semantic numbers were overstated:** v1.1 quoted one seed (Spearman 0.86, 79.8% of
  damage in the flagged layers, overlap "ranking it backwards"). Over seeds 1-7 the crosstalk
  Spearman ranges widely, overlap averages near zero, and the flagged-damage share swings from
  under half to over nine tenths. The README and site now quote the range from
  `site/public/data/seeds.json` (`python scripts/seed_sweep.py`), the table stays one seed and says
  so, and a test keeps every hand-written copy of the range in step with that file.
- **Reproducibility note was too optimistic:** "accuracies can move by a few examples" across
  platforms was wrong for this model, whose reverse adapter alone ranges from near 0% to near 100%
  across seeds. On one machine torch 2.14.1 and 2.15.0 still agree bit for bit.
