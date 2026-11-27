"""Command-line interface: ``weave <command>``."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import ParamSpec, TypeVar

import typer
from rich.console import Console

from weave import __version__
from weave.adapter import AdapterFormatError, load_adapter, save_adapter
from weave.store import Repo, WeaveError

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Version control for LoRA adapters.")
config_app = typer.Typer(no_args_is_help=True, help="Read or set repository settings.")
app.add_typer(config_app, name="config")

console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

P = ParamSpec("P")
R = TypeVar("R")


def friendly(fn: Callable[P, R]) -> Callable[P, R]:
    """Turn expected errors into a one-line message and exit code 1."""

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except (WeaveError, AdapterFormatError, FileNotFoundError) as exc:
            err_console.print(f"[bold red]error:[/] {exc}")
            raise typer.Exit(1) from exc

    return wrapper


def _version(value: bool) -> None:
    if value:
        typer.echo(f"weave {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show version."),
) -> None:
    """Version control for LoRA adapters: commit, branch, diff, merge, bisect and blame."""


def short(cid: str) -> str:
    return cid[:10]


@app.command()
@friendly
def init(path: Path = typer.Argument(Path("."), help="Directory to initialise.")) -> None:
    """Create an empty repository in PATH/.weave."""
    repo = Repo.init(path)
    console.print(f"Initialised empty Weave-State repository in {repo.dir}")


@config_app.command("get")
@friendly
def config_get(key: str) -> None:
    """Print a setting (for user.name the git fallback is applied)."""
    repo = Repo.find()
    value = repo.author() if key == "user.name" else repo.config().get(key)
    if value is None:
        raise typer.Exit(1)
    console.print(value)


@config_app.command("set")
@friendly
def config_set(key: str, value: str) -> None:
    """Set a repository-local setting, e.g. ``weave config set user.name alice``."""
    Repo.find().set_config(key, value)


@app.command()
@friendly
def add(
    adapter: Path = typer.Argument(..., help="Adapter .safetensors (PEFT layout or plain layer.A/layer.B)."),
    config: Path | None = typer.Option(None, "--config", help="adapter_config.json with r and alpha."),
    update: bool = typer.Option(False, "--update", help="Keep staged layers this adapter does not contain."),
) -> None:
    """Stage an adapter snapshot for the next commit."""
    repo = Repo.find()
    ad = load_adapter(adapter, config)
    tree = repo.stage(ad, update=update)
    console.print(f"staged {len(ad)} layers ({len(tree)} in index)")


@app.command()
@friendly
def commit(
    message: str = typer.Option(..., "-m", "--message", help="Commit message."),
    eval_suite: Path | None = typer.Option(
        None, "--eval", help="Evaluate with suite.yaml and store metrics."
    ),
    device: str = typer.Option("cpu", help="Device passed to evaluation entry points."),
) -> None:
    """Record the staged adapter as a new commit."""
    repo = Repo.find()
    if not repo.read_index():
        raise WeaveError("nothing staged (use `weave add`)")
    head = repo.head_commit()
    if head is not None and repo.read_commit(head).tree == repo.read_index() and eval_suite is None:
        raise WeaveError("nothing to commit: the index matches HEAD")
    metrics: dict[str, float] = {}
    suite_rel: str | None = None
    if eval_suite is not None:
        from weave.evaluate import load_suite, run_suite

        suite = load_suite(eval_suite)
        result = run_suite(suite, repo.read_tree(repo.read_index()), device)
        metrics = result.metrics
        suite_rel = _rel(repo, eval_suite)
        for line in result.lines():
            console.print(line)
    cid = repo.commit(message, metrics=metrics, suite=suite_rel)
    console.print(f"[{repo.head_ref() or 'detached'} {short(cid)}] {message}")


def _rel(repo: Repo, path: Path) -> str:
    p = path.resolve()
    try:
        return str(p.relative_to(repo.root))
    except ValueError:
        return str(p)


@app.command()
@friendly
def branch(
    name: str | None = typer.Argument(None, help="Branch to create; omit to list branches."),
    start: str | None = typer.Option(None, "--from", help="Start point (default HEAD)."),
) -> None:
    """List branches, or create one."""
    repo = Repo.find()
    if name is None:
        current = repo.head_ref()
        for b in repo.branches():
            mark = "*" if b == current else " "
            console.print(f"{mark} {b}  {short(repo.branch_commit(b) or '')}")
        return
    cid = repo.create_branch(name, start)
    console.print(f"created branch {name} at {short(cid)}")


@app.command()
@friendly
def checkout(target: str = typer.Argument(..., help="Branch or commit.")) -> None:
    """Switch HEAD to a branch (or detach at a commit) and reset the index."""
    repo = Repo.find()
    cid = repo.checkout(target)
    where = repo.head_ref()
    console.print(f"on branch {where}" if where else f"HEAD detached at {short(cid or '')}")


@app.command()
@friendly
def log(
    rev: str = typer.Argument("HEAD"),
    limit: int = typer.Option(50, "-n", help="Maximum commits to show."),
) -> None:
    """Show first-parent history."""
    repo = Repo.find()
    for i, cid in enumerate(repo.first_parent_chain(repo.resolve(rev))):
        if i >= limit:
            break
        c = repo.read_commit(cid)
        when = dt.datetime.fromtimestamp(c.time, tz=dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
        merge = "  (merge)" if len(c.parent) > 1 else ""
        console.print(f"[yellow]{short(cid)}[/] {c.message}{merge}")
        console.print(f"  {c.author} · {when} · {len(c.tree)} layers")
        if c.metrics:
            console.print("  " + "  ".join(f"{k}={v:.4f}" for k, v in sorted(c.metrics.items())))


@app.command()
@friendly
def status() -> None:
    """Show the current branch and staged changes."""
    repo = Repo.find()
    head = repo.head_commit()
    console.print(
        f"on branch {repo.head_ref()}" if repo.head_ref() else f"HEAD detached at {short(head or '')}"
    )
    index = repo.read_index()
    base = repo.read_commit(head).tree if head else {}
    changed = sorted(k for k in index.keys() | base.keys() if index.get(k) != base.get(k))
    if not changed:
        console.print("nothing to commit")
    for name in changed:
        state = "new" if name not in base else "deleted" if name not in index else "modified"
        console.print(f"  {state:<9} {name}")


@app.command()
@friendly
def export(
    rev: str = typer.Argument(..., help="Revision to export."),
    out: Path = typer.Argument(..., help="Output .safetensors path."),
    config: Path | None = typer.Option(None, "--config", help="Config path (default: next to OUT)."),
) -> None:
    """Write a revision as a PEFT-style adapter."""
    repo = Repo.find()
    ad = repo.adapter_at(rev)
    cfg = save_adapter(ad, out, config)
    console.print(f"wrote {out} and {cfg} ({len(ad)} layers)")


def _fmt(x: float | None, digits: int = 4) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


@app.command()
@friendly
def diff(
    rev_a: str = typer.Argument(..., help="Old revision."),
    rev_b: str = typer.Argument(..., help="New revision."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
    top_k: int = typer.Option(3, "--top-k", help="Principal angles to report per layer."),
) -> None:
    """Per-layer |dW|_F change, rank usage and the principal directions that moved most."""
    import json

    from rich.table import Table

    from weave.diff import diff_adapters

    repo = Repo.find()
    rows = diff_adapters(repo.adapter_at(rev_a), repo.adapter_at(rev_b), top_k=top_k)
    if as_json:
        typer.echo(json.dumps([r.to_json() for r in rows], indent=2))
        return
    table = Table(box=None, header_style="bold")
    for col in ("layer", "change", "|dW| a→b", "Δ|dW|", "rank a→b", "top angles (°)"):
        table.add_column(col, justify="left" if col in ("layer", "change", "top angles (°)") else "right")
    for r in rows:
        if r.change == "unchanged":
            continue
        angles = ", ".join(f"{a:.1f}" for a in r.angles_out_deg) or "—"
        table.add_row(
            r.layer,
            r.change,
            f"{r.norm_a:.3f}→{r.norm_b:.3f}",
            _fmt(r.norm_change, 3),
            f"{r.energy_rank_a}/{r.rank_a}→{r.energy_rank_b}/{r.rank_b}",
            angles,
        )
    console.print(table)
    unchanged = sum(r.change == "unchanged" for r in rows)
    console.print(f"{len(rows) - unchanged} layers changed, {unchanged} unchanged")
