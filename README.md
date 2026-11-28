# Weave-State

**Git semantics for weights, including the conflicts.**

Weave-State is version control for LoRA adapters: `commit`, `branch`, `diff`, `merge`, `bisect` and `blame`, applied to weight deltas. Two adapters that use the same directions in the same layers produce a merge conflict, reported per layer the way git reports conflicting lines.

## Results on the tiny experiment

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

Leased rows are relative to the leased single adapters (reverse 79.9%, arith 95.7%). Leases are disjoint to 2e-16 and the leased merge's largest overlap is ω = 3e-15, but the plan's 95% retention target is **not met**.

Merge oracle (moonshot, off by default): runtime 2.6 s (target < 30 s); its chosen merge's loss is +125.3% vs the best uniform strategy (`sum`; target within 2%); Spearman of predicted vs actual loss 0.00 (target 0.7). Acceptance **not met**.

Source: `site/public/data/experiment.json` (python experiments/tiny/run.py, seed 7, torch 2.15.0+cpu, full run 108 s on CPU).
<!-- results:end -->
