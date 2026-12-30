from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from conftest import make_adapter
from test_semantic import PROBE
from typer.testing import CliRunner

from weave.adapter import save_adapter
from weave.cli import app
from weave.store import Repo

run = CliRunner().invoke


def diverged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "probemod.py").write_text(PROBE)
    (tmp_path / "suite.yaml").write_text(textwrap.dedent("tasks:\n  - name: t\n    entry: probemod:score\n"))
    layers = {f"model.layers.{i}.attn.q": (12, 12) for i in range(3)}
    save_adapter(make_adapter(1, layers), tmp_path / "a.safetensors")
    save_adapter(make_adapter(2, layers), tmp_path / "b.safetensors")
    assert run(app, ["init"]).exit_code == 0
    repo = Repo.find()
    repo.commit("root", tree={}, timestamp=0)
    for cmd in (
        ["branch", "other"],
        ["add", "a.safetensors"],
        ["commit", "-m", "a", "--eval", "suite.yaml"],
        ["checkout", "other"],
        ["add", "b.safetensors"],
        ["commit", "-m", "b", "--eval", "suite.yaml"],
        ["checkout", "main"],
    ):
        out = run(app, cmd)
        assert out.exit_code == 0, (cmd, out.output)
    return repo


def test_merge_records_a_recipe_that_replays_bit_for_bit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = diverged(tmp_path, monkeypatch)
    out = run(app, ["merge", "other", "--strategy", "ties", "--layer-strategy", "*.0.*:orthogonal"])
    assert out.exit_code == 0, out.output
    recipe = repo.read_commit(repo.head_commit() or "").recipe
    assert (
        recipe is not None
        and recipe["strategy"] == "ties"
        and recipe["layer_strategies"] == [["*.0.*", "orthogonal"]]
    )
    out = run(app, ["replay"])
    assert out.exit_code == 0 and "bit-for-bit" in out.output, out.output


def test_replay_with_profiles_and_calibrated_balance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = diverged(tmp_path, monkeypatch)
    for rev in ("main", "other"):
        assert run(app, ["profile", rev, "--probe", "probemod:probe", "--batches", "2"]).exit_code == 0
    out = run(app, ["merge", "other", "--strategy", "regmean", "--balance", "auto"])
    assert out.exit_code == 0, out.output
    recipe = repo.read_commit(repo.head_commit() or "").recipe
    assert recipe is not None and recipe["profiles"] is not None and 0 < recipe["balance"] < 1
    assert run(app, ["replay", "HEAD"]).exit_code == 0
    # Regenerating a profile after the merge breaks replay loudly instead of silently differing.
    ours = recipe["ours"]
    path = repo.profile_path(ours)
    path.write_bytes(path.read_bytes() + b" ")
    out = run(app, ["replay", "HEAD"])
    assert out.exit_code == 1 and "profile changed" in out.output


def test_tampered_recipe_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = diverged(tmp_path, monkeypatch)
    assert run(app, ["merge", "other", "--strategy", "sum"]).exit_code == 0
    cid = repo.head_commit() or ""
    path = repo.dir / "commits" / f"{cid}.json"
    data = json.loads(path.read_text())
    data["recipe"]["strategy"] = "orthogonal"
    path.write_text(json.dumps(data))
    out = run(app, ["replay"])
    assert out.exit_code == 1 and "mismatch" in out.output


def test_no_commit_merge_keeps_its_recipe_and_flags_later_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = diverged(tmp_path, monkeypatch)
    assert run(app, ["merge", "other", "--no-commit"]).exit_code == 0
    assert repo.merge_recipe() is not None
    save_adapter(make_adapter(9, {"extra.layer": (4, 4)}), tmp_path / "x.safetensors")
    assert run(app, ["add", "x.safetensors", "--update"]).exit_code == 0
    assert run(app, ["commit", "-m", "merge plus a tweak"]).exit_code == 0
    recipe = repo.read_commit(repo.head_commit() or "").recipe
    assert recipe is not None and recipe["edited_after_merge"] is True
    assert repo.merge_recipe() is None
    out = run(app, ["replay"])
    assert out.exit_code == 0 and "edited after the merge" in out.output


def test_ordinary_commits_have_no_recipe_and_ids_are_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = diverged(tmp_path, monkeypatch)
    c = repo.read_commit(repo.head_commit() or "")
    assert c.recipe is None and "recipe" not in c.to_json()
    out = run(app, ["replay"])
    assert out.exit_code == 1 and "no merge recipe" in out.output
