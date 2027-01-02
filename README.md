# Weave-State

**Git semantics for weights, including the conflicts.**

Version control for LoRA adapters: `commit`, `branch`, `diff`, `merge`, `bisect` and `blame`, applied to weight deltas. Two adapters that read and write the same directions in the same layer produce a merge conflict, reported per layer the way git reports conflicting lines, and every merge runs both parents' evaluation suites so each result comes with numbers.

Weave-State also finds the conflicts weight space cannot see. Git tells *textual* conflicts from *semantic* ones (edits that merge cleanly but break the program). Commits can carry a **behavior profile**, two small curvature matrices per layer, and a merge then predicts, layer by layer and without running anything, how much each side's change hurts the other side's behavior. Every merge records a recipe that `weave replay` re-derives bit for bit.

**Live:** https://weave-state.shantpaulchanditala.workers.dev · **Source:** https://github.com/sharkkyyy10/weave-state

![The conflict map: per-layer overlap between two adapters, with the details of one layer](docs/screenshot.png)

## Quickstart

```bash
pip install "git+https://github.com/sharkkyyy10/weave-state"   # Python 3.11+; CPU torch is enough

weave init
weave add adapter_model.safetensors --config adapter_config.json   # PEFT layout or plain layer.A / layer.B
weave commit -m "reverse adapter" --eval suite.yaml               # metrics are stored in the commit
weave branch arith && weave checkout arith
weave add arith.safetensors && weave commit -m "arith adapter" --eval suite.yaml
weave checkout main
weave merge arith                                                 # conflict table + both suites' deltas
weave profile HEAD --probe tasks:profile_reverse                  # behavior profile -> semantic conflicts
weave merge arith --strategy regmean --balance auto --balance-suite suite_val.yaml
weave replay                                                      # re-derive the merge bit for bit
weave fsck                                                        # verify every object, ref and lease
weave diff HEAD~1 HEAD --json
weave bisect --good v1 --bad HEAD --eval suite.yaml --metric acc --min 0.80
weave blame --eval suite.yaml --metric acc
weave export HEAD merged.safetensors
```

A real session on the tiny experiment's adapters is recorded in [`site/public/data/walkthrough.txt`](site/public/data/walkthrough.txt) by `scripts/walkthrough.py`.


## How it works

- **Content-addressed store (`.weave/`).** Each layer's `(A, B, alpha)` is a zstd-compressed safetensors blob named by the SHA-256 of its uncompressed bytes. Commits are canonical JSON (`parent`, `tree`, `message`, `author`, `time`, `metrics`); branches, `HEAD`, `HEAD~n` and detached checkouts work like git's.
- **Subspace diff.** Deltas `ΔW = (alpha/r)·B·A` stay in factored form, so a thin SVD costs two QR decompositions and an `r×r` core SVD. For both sides of a layer Weave-State keeps the singular vectors covering 95% of the energy and takes the principal angles between the spaces each delta writes to (columns) and reads from (rows). Overlap `ω` is the mean squared cosine, and the reported `ω` is the smaller of the two: a conflict needs both. Interference `ι` adds opposing signs: `ω · max(0, −cos(vec ΔW_a, vec ΔW_b))`, weighted by relative magnitude.
- **Three-way merge.** Side deltas are taken against the merge base. A layer changed on one side is taken unchanged; one changed on both sides is a CONFLICT when `ω ≥ 0.5` and both changes are significant (≥ 5% of that side's largest layer). Strategies per layer: `sum`, `ours`, `theirs`, `orthogonal` (keep the larger delta, project the other off its column and row spaces, report the energy lost), `ties` (TIES-merging) and `auto` (sum, or orthogonal for conflicts). `--layer-strategy 'model.layers.1*:theirs'` overrides by glob. Results are refactored by SVD into rank `min(r_a + r_b, --max-rank)` factors, with the truncation error reported.
- **Evaluation, bisect, blame.** `suite.yaml` lists `module:function(adapter, device) -> {metric: value}` entry points with thresholds. Results are cached per (suite, adapter tree), so `bisect` (binary search over first-parent history) and `blame` (ablate one transformer block at a time back to the parent, rank by metric drop, then walk history to where the drop first appears) never evaluate the same state twice.
- **Subspace leases** (`weave lease`, `weave.train.LeaseConstraint`). Each branch reserves an orthonormal block of input directions per layer, Gram–Schmidt orthogonal to every block already leased, seeded or chosen from activation samples. Training keeps `A = Ã·QQᵀ` inside the block, so leased branches merge with `ω = 0` by construction.
- **Conflict forecast** (`weave forecast A B`). Gradient subspaces on 32 probe batches per task, before training, compared layer by layer.
- **Behavior profiles and semantic conflicts** (`weave profile`, `merge`). A profile stores, per adapter layer, the K-FAC factors of the task's loss curvature measured on probe batches: the input moment `A = E[xxᵀ]` and the output-gradient moment `G`. The predicted loss a change `δW` costs that task is `½ tr(G δW A δWᵀ)`, computed on the low-rank factors. With profiles for both sides, `merge` adds a crosstalk column (each side's change measured on the other side's curvature) and marks the textually clean layers carrying 80% of the predicted damage as **SEMANTIC**; `auto` resolves them with `regmean`.
- **Balanced RegMean** (`--strategy regmean`). RegMean on deltas with a balance weight: the merged layer answers each side's own inputs the way that side's delta did, in closed form and kept low-rank. `--balance auto --balance-suite val.yaml` picks the weight that keeps most of the worst-off task, on validation data.
- **Replayable merges** (`weave replay`). Each merge commit records parents, base, strategy, overrides, threshold, rank cap, the calibrated balance, the hash of each profile used and a digest of the result. Replay re-runs it and checks the result bit for bit, and refuses if a profile changed.
- **Integrity and safety** (`weave fsck`). Re-hashes every blob and commit and checks trees, parents, refs, HEAD, the index, profiles and lease disjointness. Branch names follow git's ref-name rules and never become paths outside `.weave/`; adapters with NaN, infinite values or rank 0 are rejected; ref updates take git-style `.lock` files and commits compare-and-swap against the HEAD they read, so concurrent writers cannot lose a commit.
- **Merge oracle** (`weave oracle`, experimental, off by default). A second-order Taylor estimate `gᵀδ + ½ δᵀFδ` with a diagonal Fisher predicts every (layer, strategy) pair's loss and picks per layer.

## Results on the tiny experiment

A 4-layer, width-128 transformer trained from scratch on a synthetic language, plus two rank-8 adapters: **reverse** (reverse 6–10 symbols) and **arith** (add two 3-digit numbers). The full run fits the plan's three-minute budget on a laptop CPU (measured time in the source line below): `python experiments/tiny/run.py`. Details in [`experiments/tiny/README.md`](experiments/tiny/README.md).

<!-- results:start -->
**Merged reverse + arith: retained 14.8% / 11.4% of single-task accuracy with `auto` vs 14.8% / 11.4% with naive `sum`.**

Single-task accuracy: reverse 76.6%, arith 99.6% (exact match on 512 held-out examples each).

| strategy | reverse acc | arith acc | retained (reverse / arith) | conflicting layers |
|---|---:|---:|---:|---:|
| `sum` (naive) | 11.3% | 11.3% | 14.8% / 11.4% | 0 |
| `ties` | 0.0% | 3.5% | 0.0% / 3.5% | 0 |
| `orthogonal` | 26.0% | 9.0% | 33.9% / 9.0% | 0 |
| `auto` (default) | 11.3% | 11.3% | 14.8% / 11.4% | 0 |
| `leased` (subspace leases + `auto`) | 42.4% | 44.0% | 53.0% / 45.9% | 0 |
| `regmean` (profiles, balance chosen on probe data) | 45.9% | 47.7% | 60.0% / 47.9% | 0 |
| `auto` with profiles (RegMean on SEMANTIC layers) | 22.5% | 33.0% | 29.3% / 33.1% | 0 |

Semantic conflicts, over 7 seeds (1-7, `seeds.json`): predicted crosstalk ranks the measured single-layer damage with Spearman 0.37 to 0.88 (mean 0.73); weight-space overlap ω scores -0.53 to 0.24 (mean -0.17), which is uninformative. The share of damage in the layers flagged SEMANTIC varies from 48.1% to 91.4%, so it is not a stable headline. RegMean's worst task beats the leased merge's in 6 of 7 seeds and matches or beats `auto` with profiles in 7 of 7. The table is one seed: the reverse adapter alone reaches 4.1% to 97.3% depending on the seed. RegMean's balance was chosen on probe batches, not on the test batches.

Leased rows are relative to the leased single adapters (reverse 79.9%, arith 95.7%). Leases are disjoint to 2e-16 and the leased merge's largest overlap is ω = 3e-15, but the plan's 95% retention target is **not met**.

Merge oracle (moonshot, off by default): runtime 2.7 s (target < 30 s); its chosen merge's loss is +125.3% vs the best uniform strategy (`sum`; target within 2%); Spearman of predicted vs actual loss 0.00 (target 0.7). Acceptance **not met**.

Source: `site/public/data/experiment.json` (python experiments/tiny/run.py, seed 7, torch 2.15.0+cpu, full run 129 s on CPU).
<!-- results:end -->

What the numbers say:

- Weight-space overlap stays far below the conflict threshold in every layer, yet every merge strategy loses most of both tasks. Low `ω` means the deltas use different directions; it does not mean the merged model works, because each adapter still acts on the other task's inputs. That is why every merge also runs both evaluation suites.
- Subspace leases make the overlap exactly zero and lift both tasks' merged accuracy well above the naive sum (table above), but in this 128-wide model the two tasks' activations share almost every direction after the first block, so leased merges keep about half of each task.
- The forecast, made before training, predicts the rising read-and-write sharing in deeper blocks that limits leased merges.
- Behavior profiles see what overlap misses: across seeds the predicted crosstalk ranks the measured damage moderately to well, while overlap is uninformative (numbers above). How much of the damage the flagged layers carry swings widely from seed to seed. The flagged layers sit in the first four blocks in every seed, where a change travels through the most downstream computation.
- RegMean with a probe-calibrated balance usually keeps the most of the worse-off task without retraining: it beats the leased merge, which needed coordinated training, in most seeds but not all (counts above). Applying RegMean only to the SEMANTIC layers never does better than applying it everywhere.

## Honest limits

- The tiny model is a controlled testbed. Results on large models must be measured, not assumed from it.
- The plan's 95% retention target for leased merges and the oracle's acceptance numbers are **not met** on it; both are reported above as measured, and the oracle stays off by default.
- Results reproduce bit-for-bit only on the same platform and torch version. Elsewhere, expect them to move as much as they do between seeds: the reverse adapter alone ranges over 4% to 97% across seeds, because whether it learns the task at all depends on small numeric differences. Compare runs by their seed spread, never by one seed's numbers.
- The crosstalk predictor is validated on one tiny model and one pair of tasks, over 7 seeds, against single-layer damage; it ranks layers, and its absolute values are not calibrated loss changes. On a pretrained model (Qwen2.5-1.5B, 10 task adapters) it is unconfirmed: its ranking of single-layer damage is weak and the go/stop check on 5 pairs says STOP, but a retest on 256 test examples is INCONCLUSIVE, because the measured single-layer damage is itself mostly sampling noise (reliability 0.19). What the data does show is that merging all layers at once costs more than the single-layer damages add up to, and that repairing the top-ranked layers removes little of the merge's cost while RegMean everywhere removes most of it. Numbers in [`experiments/real/RESULTS.md`](experiments/real/RESULTS.md), paper draft in [`experiments/real/paper/`](experiments/real/paper/paper.pdf).
- Profiles hold second moments of activations and gradients, not examples, but any statistic of data can reveal something about it: share them like the probe data they came from.
- Every deviation from the build plan is listed in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## Prior art

Close prior art exists: Weave-State **builds on** the work below, and its contribution is the combination, version control with per-layer conflict reports, behavior profiles that turn K-FAC curvature into semantic-conflict detection, replayable merge recipes, subspace leases and conflict forecasting around existing merge algorithms, not a new merging technique.

- [Git-Theta](https://arxiv.org/abs/2306.04529) (Kandpal et al., ICML 2023): a git extension for model checkpoints with merges, low-rank update tracking and diffs. The version-control precedent.
- [OSRM](https://arxiv.org/abs/2505.22934) (Zhang & Zhou, ACL 2025): constrains the LoRA subspace before fine-tuning so merges interfere less; the data-driven leases follow its idea.
- [O-LoRA](https://arxiv.org/abs/2310.14152), [SOS-LoRA](https://arxiv.org/abs/2607.16252) and [ThanoRA](https://arxiv.org/abs/2505.18640): orthogonal-subspace training.
- [Task arithmetic](https://arxiv.org/abs/2212.04089), [TIES-merging](https://arxiv.org/abs/2306.01708) and [DARE](https://arxiv.org/abs/2311.03099): merge algorithms.
- [Fisher-weighted merging](https://arxiv.org/abs/2111.09832) (Matena & Raffel): the basis of the oracle's curvature estimate.
- [K-FAC](https://arxiv.org/abs/1503.05671) (Martens & Grosse, ICML 2015): the Kronecker-factored curvature behind behavior profiles and the crosstalk predictor.
- [RegMean](https://arxiv.org/abs/2212.09849) (Jin et al., ICLR 2023): the regression-mean merge that `regmean` applies to deltas, here with a calibrated balance.

## Privacy

Weave-State runs entirely on your machine and sends nothing anywhere. The site is static: no cookies, no analytics, no third-party scripts or fonts; it only fetches its own result files.

## Development

```bash
bash scripts/setup.sh     # .venv with CPU torch, site dependencies, Playwright Chromium
bash scripts/check.sh     # the quality gate: ruff, mypy --strict, pytest, experiment smoke, site checks, deploy dry run
python experiments/tiny/run.py && python scripts/readme_numbers.py && python scripts/walkthrough.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licensed; to cite, see [CITATION.cff](CITATION.cff).
