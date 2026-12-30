from __future__ import annotations

from pathlib import Path

import pytest
import torch
from conftest import make_adapter
from hypothesis import given, settings
from hypothesis import strategies as st
from safetensors.torch import save_file

from weave.adapter import AdapterFormatError, LoraLayer, load_adapter
from weave.lease import LeaseError, LeaseRegistry
from weave.store import Repo, WeaveError, check_ref_name, ref_name_problem


@pytest.mark.parametrize(
    "name",
    [
        "-rf",
        "HEAD",
        "@",
        ".hidden",
        "a/.hidden",
        "x.lock",
        "a/b.lock",
        "../x",
        "a/../b",
        "a..b",
        "a//b",
        "/a",
        "a/",
        "a.",
        "",
        "a b",
        "a~1",
        "a^",
        "a:b",
        "x" * 201,
        "0" * 40,
    ],
)
def test_git_style_ref_names_are_rejected(name: str) -> None:
    assert ref_name_problem(name) is not None
    with pytest.raises(WeaveError):
        check_ref_name(name)


@pytest.mark.parametrize("name", ["main", "feature/arith", "v1.0", "team-a/exp_2", "release/2026.12"])
def test_ordinary_ref_names_are_accepted(name: str) -> None:
    assert ref_name_problem(name) is None


@settings(max_examples=200, deadline=None)
@given(st.text(min_size=1, max_size=40))
def test_no_ref_name_can_address_a_path_outside_refs(name: str) -> None:
    if ref_name_problem(name) is None:
        assert ".." not in name and not name.startswith("/")


def test_invalid_names_never_touch_the_filesystem(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path / "r")
    (tmp_path / "r" / "secret.txt").write_text("not a commit")
    assert repo.branch_commit("../../secret.txt") is None
    with pytest.raises(WeaveError):
        repo.resolve("../../secret.txt")
    with pytest.raises(WeaveError):
        repo.set_branch("../escape", "0" * 64)
    assert not (tmp_path / "r" / ".weave" / "escape").exists()


def test_lease_names_cannot_escape_the_lease_folder(tmp_path: Path) -> None:
    reg = LeaseRegistry.load(tmp_path / ".weave")
    for bad in ("../../escape", "../x", ".hidden", "a.lock"):
        with pytest.raises(LeaseError):
            reg.lease(bad, 2, {"l": 8})
    assert list(tmp_path.rglob("*.safetensors")) == []
    reg.lease("team/a", 2, {"l": 8})
    assert (tmp_path / ".weave" / "leases" / "team__a.safetensors").exists()


def test_non_finite_and_degenerate_adapters_are_rejected(tmp_path: Path) -> None:
    for name, a, b in [
        ("nan", torch.full((2, 4), float("nan")), torch.ones(4, 2)),
        ("inf", torch.ones(2, 4), torch.full((4, 2), float("inf"))),
        ("rank0", torch.zeros(0, 4), torch.zeros(4, 0)),
        ("int", torch.ones(2, 4, dtype=torch.int32), torch.ones(4, 2, dtype=torch.int32)),
    ]:
        save_file({"x.A": a, "x.B": b}, str(tmp_path / f"{name}.st"))
        with pytest.raises(AdapterFormatError):
            load_adapter(tmp_path / f"{name}.st")
    with pytest.raises(AdapterFormatError):
        LoraLayer(A=torch.ones(1, 2), B=torch.ones(2, 1), alpha=float("nan"))


def test_commit_refuses_to_overwrite_a_branch_that_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Repo.init(tmp_path)
    repo.stage(make_adapter(1))
    first = repo.commit("one", timestamp=1)
    other = Repo(repo.root)  # a second process
    other.stage(make_adapter(2))
    real = Repo.head_commit
    # The second process read HEAD before the first one committed again: simulate that.
    monkeypatch.setattr(Repo, "head_commit", lambda self: first)
    repo.stage(make_adapter(3))
    monkeypatch.setattr(Repo, "head_commit", real)
    winner = repo.commit("two", timestamp=2)
    monkeypatch.setattr(Repo, "head_commit", lambda self: first)
    with pytest.raises(WeaveError, match="moved"):
        other.commit("lost update", timestamp=3)
    monkeypatch.setattr(Repo, "head_commit", real)
    assert repo.head_commit() == winner  # the first writer's commit survived


def test_a_held_lock_blocks_ref_updates(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    repo.stage(make_adapter(1))
    repo.commit("one", timestamp=1)
    lock = repo.dir / "refs" / "heads" / "main.lock"
    lock.write_text("")
    repo.stage(make_adapter(2))
    with pytest.raises(WeaveError, match="another weave process"):
        repo.commit("two", timestamp=2)
    lock.unlink()
    repo.commit("two", timestamp=2)
    assert not lock.exists()
