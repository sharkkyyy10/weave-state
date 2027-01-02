# Which layer breaks? Per-module merge damage on pretrained models

The tiny experiment showed that the K-FAC crosstalk score of `weave.semantic` ranks which
layers a merge damages, with a wide spread over seeds. This study asks the same question on open
pretrained models, against the baselines a skeptical reader would try first, and checks whether
the per-module map is useful for repairing merges.

## Setup

- **Models:** `Qwen/Qwen2.5-1.5B` (28 blocks) first; `Qwen/Qwen2.5-7B` only if the go/stop
  check passes. Weights stay frozen and stored in bf16; adapter paths run in float32.
- **Adapters:** one LoRA per task on all seven linear modules of every block (196 modules on
  1.5B), one recipe for all: rank 16, alpha 32, AdamW lr 2e-4, 400 steps of 8 examples, cosine
  schedule, loss on response tokens only (`train.py`). Rank is varied afterwards.
- **Tasks (10):** code (CodeAlpaca-20k), maths (orca-math-word-problems-200k), medicine (medical
  meadow flashcards), translation (opus-100 en-fr), safety (PKU-SafeRLHF, safe responses only),
  sql (sql-create-context), summary (samsum), reading (SQuAD), science (SciQ), finance
  (finance-alpaca). Per task: 3,200 training, 256 probe and 64 test examples, disjoint, from a
  seeded shuffle (`common.py`).
- **Damage (ground truth, `damage.py`):** for each ordered pair (t, o), with t's adapter on, add
  o's delta to one module and record the rise in t's test loss; then add it to all modules at
  once, to see whether single-module damage adds up. Damage is evaluated in true float32 (weights
  stay stored in bf16, as the checkpoint ships them; `common.exact_mode`). In bf16 arithmetic the
  rounding noise is larger than single-module damage itself (`noise.py`, see RESULTS.md), so a
  bf16 ground truth would rank noise.
- **Predictors (`probe.py`, `features.py`):** from the probe split and the weights only.
  - **crosstalk:** ½ tr(G_t δW_o A_t δW_oᵀ). The factors are collected exactly as in
    `weave.profile`, and stored projected onto the bank's adapter factors.
  - **first-order and taylor2 (secondary scores, added before any 1.5B result):**
    first-order is ⟨ḡ_t, δW_o⟩ with the mean probe gradient; taylor2 adds crosstalk to it. An
    adapter is not at an exact minimum of held-out loss, so the linear term need not vanish.
  - **update size alone:** ‖δW_o‖_F.
  - **weight overlap ω**, and **|cosine|** of the updates.
  - **diagonal-Fisher damage:** ½ Σ F_t ⊙ δW_o².
  - **activation energy:** E‖δW_o x‖².
  - **MergeProbe's per-layer features** (arXiv 2606.19549): update cosine, factor-subspace
    overlaps, Fisher-weighted cosine, gradient cosine, top-32 PCA activation-subspace overlap,
    norms and effective rank. They are scored one at a time, and through a gradient-boosted head
    trained leave-one-pair-out. MergeProbe reads features from checkpoints at 10% of training;
    here they come from the finished adapters, which gives them more information, not less.
- **Statistics (`analyze.py`):** Spearman correlation between score and damage within each
  ordered pair, never pooled; an unordered pair is the mean of its two directions; 95% intervals
  from resampling pairs.

## Go/stop rule (fixed before any 1.5B result)

Run 5 pairs on the 1.5B model: code:maths, medicine:science, translation:summary,
safety:finance, sql:reading. **GO** only if the mean within-pair Spearman of crosstalk is at
least 0.5, **and** crosstalk beats update size alone, with the 95% interval of the paired
difference above zero. Otherwise **STOP**, and the result is reported as it is.

## Usefulness (`repair.py`)

Merge with `sum`, but use balanced RegMean (balance 0.5, never tuned) at only the 3 (or 10)
modules with the highest predicted crosstalk. Compare against:
- 3 random modules
- the 3 largest updates
- the 3 modules with the largest measured single-module damage (a reference that uses test
  data; not a ceiling, since single-module damage need not add up)
- `sum`, TIES and RegMean applied everywhere

`efficiency.py` measures how crosstalk's ranking changes with fewer probe examples, and how long
the score takes to compute.

## Is the ground truth reliable? (`retest.py`, `reliability.py`)

The first run measured damage on 64 test examples and kept only totals, so it cannot say how much
of the weak ranking is sampling noise. The retest uses 256 examples (those 64 and 192 new ones)
and keeps every example's loss, for the same 5 pairs.

The reading was fixed, and pushed, before any retest data existed. Reliability is the Spearman
correlation between damages from disjoint halves (128 examples each, 200 splits), stepped up to
256 examples with Spearman-Brown. The corrected correlation is crosstalk's correlation divided by
the square root of that reliability.

- **INCONCLUSIVE** if mean reliability is below 0.2: the damage is mostly noise.
- **NOISE HID IT** if the mean corrected correlation is at least 0.5: the claim that the score
  fails is withdrawn.
- **SCORE FAILS** otherwise: noise does not explain the weak ranking.

Outcome: **INCONCLUSIVE**, narrowly (mean reliability 0.192). The go/stop decision stands as a decision
to stop spending on this, but it is not evidence that the score fails. Details in [`RESULTS.md`](RESULTS.md).

## Reproduce

```bash
python -m venv ~/.cache/weave-gpu && . ~/.cache/weave-gpu/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install transformers datasets safetensors scipy scikit-learn -e .   # from the repo root
cd experiments/real
python train.py --size 1b
python probe.py --size 1b
python damage.py --size 1b --pairs code:maths medicine:science translation:summary safety:finance sql:reading
python features.py --size 1b && python analyze.py --size 1b
python retest.py --size 1b --pairs code:maths medicine:science translation:summary safety:finance sql:reading
python reliability.py --size 1b
```

Large files (adapters, profiles, gradients) go to `~/.cache/weave-real/`; the small JSON results
under `results/` are committed. Numbers are reported in [`RESULTS.md`](RESULTS.md) once measured.
