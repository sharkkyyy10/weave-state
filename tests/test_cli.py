from __future__ import annotations

from pathlib import Path

import pytest
import torch
from conftest import make_adapter
from typer.testing import CliRunner

from weave.adapter import load_adapter, save_adapter
from weave.cli import app

runner = CliRunner()


def run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_cli_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    save_adapter(make_adapter(1), tmp_path / "a1.safetensors", tmp_path / "a1.json")
    save_adapter(make_adapter(2), tmp_path / "a2.safetensors", tmp_path / "a2.json")
    run("init")
    run("config", "set", "user.name", "alice")
    assert "alice" in run("config", "get", "user.name")
    run("add", "a1.safetensors", "--config", "a1.json")
    assert "new" in run("status")
    run("commit", "-m", "first adapter")
    run("branch", "exp")
    run("checkout", "exp")
    run("add", "a2.safetensors", "--config", "a2.json")
    run("commit", "-m", "second adapter")
    out = run("log")
    assert "second adapter" in out and "first adapter" in out and "alice" in out
    assert "* exp" in run("branch")
    run("checkout", "main")
    run("export", "exp", "out.safetensors")
    back = load_adapter(tmp_path / "out.safetensors")
    ref = make_adapter(2)
    for name in ref.names():
        assert torch.equal(back[name].A, ref[name].A)
    assert "nothing to commit" in run("status")


def test_cli_errors_are_friendly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["log"])
    assert result.exit_code == 1 and "not a weave repository" in result.output
    run("init")
    result = runner.invoke(app, ["commit", "-m", "x"])
    assert result.exit_code == 1 and "nothing staged" in result.output


def test_version() -> None:
    assert "weave 1.0.0" in run("--version")


def test_cli_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.chdir(tmp_path)
    save_adapter(make_adapter(1), tmp_path / "a1.safetensors")
    save_adapter(make_adapter(2), tmp_path / "a2.safetensors")
    run("init")
    run("add", "a1.safetensors")
    run("commit", "-m", "one")
    run("add", "a2.safetensors")
    run("commit", "-m", "two")
    out = run("diff", "HEAD~1", "HEAD")
    assert "modified" in out and "2 layers changed" in out
    rows = json.loads(run("diff", "HEAD~1", "HEAD", "--json"))
    assert {r["change"] for r in rows} == {"modified"} and all(r["norm_change"] > 0 for r in rows)
