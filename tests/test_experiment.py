from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from weave import rng
from weave.experiment import (
    ADD,
    DIGIT0,
    EQ,
    PAD,
    REV,
    build_model,
    collate,
    deterministic,
    evaluate,
    pretrain,
    sample,
    validate_results,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site" / "public" / "data"


def digits_value(tokens: list[int]) -> int:
    return sum((t - DIGIT0) * 10**i for i, t in enumerate(tokens))


def test_task_formats() -> None:
    r = rng(1)
    for _ in range(50):
        e = sample("reverse", r)
        eq = e.tokens.index(EQ)
        assert e.tokens[1] == REV and e.tokens[eq + 1 : -1] == e.tokens[2:eq][::-1]
        assert 6 <= eq - 2 <= 10 and e.answer_start == eq + 1
        a = sample("arith", r)
        assert a.tokens[1] == ADD
        x, y, z = digits_value(a.tokens[2:5]), digits_value(a.tokens[6:9]), digits_value(a.tokens[10:14])
        assert x + y == z
        d = sample("dsum", r)
        for i in range(3):
            assert (d.tokens[2 + i] + d.tokens[6 + i] - 2 * DIGIT0) % 10 == d.tokens[10 + i] - DIGIT0


def greedy_exact(model: torch.nn.Module, tokens: list[int], answer_start: int) -> bool:
    seq = tokens[:answer_start]
    while len(seq) < len(tokens):
        logits = model(torch.tensor([seq]))
        seq.append(int(logits[0, -1].argmax()))
    return seq == tokens


def test_teacher_forced_exact_match_equals_greedy_decoding() -> None:
    deterministic(1)
    model = build_model(3)
    model.eval()
    r = rng(3)
    examples = [sample(k, r) for k in ("arith", "reverse") for _ in range(16)]
    # Make some answers correct by construction: replace each answer with the model's greedy output.
    fixed = []
    for i, e in enumerate(examples):
        if i % 2:
            seq = e.tokens[: e.answer_start]
            with torch.no_grad():
                while len(seq) < len(e.tokens):
                    seq.append(int(model(torch.tensor([seq]))[0, -1].argmax()))
            e = type(e)(seq, e.answer_start)
        fixed.append(e)
    with torch.no_grad():
        for e in fixed:
            batch = collate([e], answer_only=True)
            tf = evaluate(model, None, [batch])["acc"] == 1.0
            assert tf == greedy_exact(model, list(e.tokens), e.answer_start)


def test_training_is_deterministic() -> None:
    deterministic(1)
    a, b = pretrain(5, 3, batch_size=4), pretrain(5, 3, batch_size=4)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert ka == kb and torch.equal(va, vb)


def test_collate_masks_answers_only() -> None:
    e = sample("arith", rng(2))
    b = collate([e], answer_only=True)
    assert int(b.mask.sum()) == len(e.tokens) - e.answer_start
    assert int(b.inputs[0, -1]) != PAD


def test_quick_run_is_fast_and_valid(tmp_path: Path) -> None:
    start = time.perf_counter()
    subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "tiny" / "run.py"), "--quick", "--out", str(tmp_path)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 60, f"quick run took {elapsed:.1f}s"
    exp = json.loads((tmp_path / "experiment.json").read_text())
    conflicts = json.loads((tmp_path / "conflicts.json").read_text())
    assert validate_results(exp, conflicts) == []
    assert exp["quick"] is True


def test_committed_results_are_valid_and_full() -> None:
    exp = json.loads((DATA / "experiment.json").read_text())
    conflicts = json.loads((DATA / "conflicts.json").read_text())
    assert validate_results(exp, conflicts) == []
    assert exp["quick"] is False
    assert exp["config"]["pretrain_steps"] == 2000
    assert exp["timing_s"]["total"] < 180, "full run must finish in under 3 minutes"


def test_readme_numbers_match_committed_results() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "readme_numbers.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr


def test_validator_rejects_bad_files() -> None:
    assert validate_results({}, {})
    bad = {"strategies": [{"name": "x", "acc": {"reverse": 2.0, "arith": 0.1}, "loss": {}, "retained": {}}]}
    assert validate_results(bad, {"threshold": 0.5, "layers": [{"layer": "x"}]})


def test_committed_leased_merge_is_conflict_free_and_beats_naive_sum() -> None:
    exp = json.loads((DATA / "experiment.json").read_text())
    rows = {r["name"]: r for r in exp["strategies"]}
    leased, naive = rows["leased"], rows["sum"]
    lease = exp["leases"]
    assert lease["max_cross_gram"] < 1e-6  # disjoint bases
    assert leased["max_omega"] < 1e-4 and leased["conflicts"] == 0
    for task in ("reverse", "arith"):
        assert leased["acc"][task] > naive["acc"][task]
    # The plan's 95% retention target is recorded, measured and published, met or not.
    assert lease["target_retention"] == 0.95
    assert lease["target_met"] == all(v >= 0.95 for v in lease["retained"].values())
    print(f"leased retention (vs leased single adapters): {lease['retained']}")


def test_committed_forecast_is_recorded() -> None:
    exp = json.loads((DATA / "experiment.json").read_text())
    conflicts = json.loads((DATA / "conflicts.json").read_text())
    assert exp["forecast"]["probe_batches"] == 32
    assert all("forecast_omega" in layer for layer in conflicts["layers"])
    assert -1.0 <= exp["forecast"]["spearman_vs_measured_omega"] <= 1.0


def test_committed_semantic_results_are_self_consistent() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "tiny"))
    from run import spearman

    exp = json.loads((DATA / "experiment.json").read_text())
    conflicts = json.loads((DATA / "conflicts.json").read_text())
    sem = exp["semantic"]
    layers = {row["layer"] for row in conflicts["layers"]}
    assert len(sem["points"]) == 2 * len(layers)
    assert set(sem["flagged"]) <= layers
    assert {row["layer"] for row in conflicts["layers"] if row["semantic"]} == set(sem["flagged"])
    rho = spearman([p["predicted"] for p in sem["points"]], [p["damage"] for p in sem["points"]])
    assert abs(rho - sem["spearman_crosstalk_vs_damage"]) < 0.05  # stored damage is rounded to 4 dp
    total = sum(max(0.0, p["damage"]) for p in sem["points"])
    flagged = sum(max(0.0, p["damage"]) for p in sem["points"] if p["layer"] in sem["flagged"])
    assert abs(flagged / total - sem["flagged_damage_share"]) < 1e-3
    # The balance is chosen on probe data, and the reported regmean rows use exactly that balance.
    assert sem["balance"]["on"] == "probe batches"
    best = max(sem["balance"]["trials"], key=lambda t: (t["worst_retention"], -abs(t["balance"] - 0.5)))
    assert best["balance"] == sem["balance"]["chosen"]
    for row in exp["strategies"]:
        if row["name"] in ("regmean", "auto+profiles"):
            assert row["balance"] == sem["balance"]["chosen"]


def test_committed_seed_sweep_is_consistent() -> None:
    """seeds.json summarises its own runs, contains the seed the table shows, and every hand-written
    copy of its reverse-accuracy range agrees with it."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import seed_sweep

    sw = json.loads((DATA / "seeds.json").read_text())
    assert len(sw["seeds"]) >= 5 and sw["seeds"] == sorted(set(sw["seeds"]))
    for key in ("spearman_crosstalk_vs_damage", "spearman_omega_vs_damage", "flagged_damage_share"):
        assert sw["summary"][key] == seed_sweep.spread([r[key] for r in sw["runs"]])
    exp = json.loads((DATA / "experiment.json").read_text())
    shown = next(r for r in sw["runs"] if r["seed"] == exp["seeds"]["base"])
    assert shown["spearman_crosstalk_vs_damage"] == exp["semantic"]["spearman_crosstalk_vs_damage"]
    assert shown["flagged_damage_share"] == exp["semantic"]["flagged_damage_share"]
    rev = sw["summary"]["single_acc"]["reverse"]
    phrase = f"{round(100 * rev['min'])}% to {round(100 * rev['max'])}%"
    for doc in ("README.md", "site/index.html", "experiments/tiny/README.md"):
        text = " ".join((ROOT / doc).read_text().split())
        assert phrase in text, f"{doc} should quote the reverse range as {phrase}"
