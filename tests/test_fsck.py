from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_adapter
from typer.testing import CliRunner

from weave.cli import app
from weave.fsck import fsck
from weave.objects import compress, decompress
from weave.store import Repo


def repo_with_history(tmp_path: Path) -> tuple[Repo, list[str]]:
    repo = Repo.init(tmp_path)
    ids = []
    for i in range(3):
        repo.stage(make_adapter(i))
        ids.append(repo.commit(f"c{i}", timestamp=i))
    return repo, ids


def test_clean_repository_passes(tmp_path: Path) -> None:
    repo, _ = repo_with_history(tmp_path)
    rep = fsck(repo)
    assert rep.ok, rep.errors
    assert rep.commits == 3 and rep.objects == 6
    assert any("not referenced" in w for w in rep.warnings) is False


def test_flipped_bit_in_an_object_is_an_error(tmp_path: Path) -> None:
    repo, ids = repo_with_history(tmp_path)
    oid = next(iter(repo.read_commit(ids[0]).tree.values()))
    path = repo.dir / "objects" / oid
    raw = bytearray(decompress(path.read_bytes()))
    raw[len(raw) // 2] ^= 1
    path.write_bytes(compress(bytes(raw)))
    rep = fsck(repo)
    assert not rep.ok and any("does not match its id" in e for e in rep.errors)
    assert any("references missing or bad object" in e for e in rep.errors)


def test_edited_commit_missing_parent_and_dangling_ref(tmp_path: Path) -> None:
    repo, ids = repo_with_history(tmp_path)
    path = repo.dir / "commits" / f"{ids[1]}.json"
    data = json.loads(path.read_text())
    data["message"] = "rewritten"
    path.write_text(json.dumps(data))
    (repo.dir / "commits" / f"{ids[0]}.json").unlink()
    (repo.dir / "refs" / "heads" / "ghost").write_text("f" * 64 + "\n")
    rep = fsck(repo)
    assert any("content does not match" in e for e in rep.errors)
    assert any("ghost: points at missing commit" in e for e in rep.errors)


def test_stale_lock_and_unreachable_commit_are_warnings(tmp_path: Path) -> None:
    repo, ids = repo_with_history(tmp_path)
    repo.set_branch("main", ids[1])  # drops ids[2] from every ref
    (repo.dir / "refs" / "heads" / "main.lock").write_text("")
    rep = fsck(repo)
    assert rep.ok
    assert any("stale lock" in w for w in rep.warnings)
    assert any("unreachable commit" in w for w in rep.warnings)


def test_cli_fsck_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, _ = repo_with_history(tmp_path)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    ok = runner.invoke(app, ["fsck"])
    assert ok.exit_code == 0 and "ok" in ok.output
    (repo.dir / "HEAD").write_text("deadbeef\n")
    bad = runner.invoke(app, ["fsck"])
    assert bad.exit_code == 1 and "DAMAGED" in bad.output
