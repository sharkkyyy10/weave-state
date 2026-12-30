"""Command-line interface: ``weave <command>``."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import typer
from rich.console import Console
from rich.markup import escape

from weave import __version__
from weave.adapter import AdapterFormatError, load_adapter, save_adapter
from weave.evaluate import tree_digest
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
    unchanged = head is not None and repo.read_commit(head).tree == repo.read_index()
    if unchanged and eval_suite is None and repo.merge_head() is None:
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
    pending = repo.merge_head()
    recipe = repo.merge_recipe() if pending else None
    if recipe is not None and recipe.get("result") != tree_digest(repo.read_index()):
        recipe = {**recipe, "edited_after_merge": True}
    cid = repo.commit(
        message, metrics=metrics, suite=suite_rel, extra_parents=(pending,) if pending else (), recipe=recipe
    )
    repo.set_merge_head(None)
    console.print(escape(f"[{repo.head_ref() or 'detached'} {short(cid)}] {message}"))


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


def _status_style(status: str) -> str:
    if status == "CONFLICT":
        return "[bold red]CONFLICT[/]"
    return "[bold magenta]SEMANTIC[/]" if status == "SEMANTIC" else status


def _evaluate_suites(
    repo: Repo, adapter_paths: list[Path], adapter: object, device: str
) -> tuple[dict[str, float], str | None]:
    from weave.adapter import Adapter
    from weave.evaluate import load_suite, run_suite

    assert isinstance(adapter, Adapter)
    metrics: dict[str, float] = {}
    first: str | None = None
    for path in adapter_paths:
        suite = load_suite(path)
        metrics.update(run_suite(suite, adapter, device, root=repo.root).metrics)
        first = first or _rel(repo, path)
    return metrics, first


@app.command()
@friendly
def merge(
    rev: str = typer.Argument(..., help="Revision to merge into HEAD."),
    strategy: str = typer.Option("auto", "--strategy", help="auto|ours|theirs|orthogonal|ties|sum"),
    layer_strategy: list[str] = typer.Option(
        [], "--layer-strategy", help="Per-layer override PATTERN:strategy (glob, repeatable)."
    ),
    conflict_threshold: float = typer.Option(
        0.5, "--conflict-threshold", help="Overlap that counts as a clash."
    ),
    max_rank: int = typer.Option(64, "--max-rank", help="Rank cap for refactored layers."),
    message: str | None = typer.Option(None, "-m", "--message", help="Merge commit message."),
    no_commit: bool = typer.Option(
        False, "--no-commit", help="Stage the result; finish with `weave commit`."
    ),
    no_ff: bool = typer.Option(
        False, "--no-ff", help="Create a merge commit even when fast-forward is possible."
    ),
    eval_suite: Path | None = typer.Option(None, "--eval", help="Extra suite to evaluate the result with."),
    device: str = typer.Option("cpu", help="Device passed to evaluation entry points."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
    balance: str = typer.Option(
        "0.5", "--balance", help="Weight of HEAD's behavior in regmean (0..1), or 'auto' to calibrate."
    ),
    balance_metric: str = typer.Option("acc", "--balance-metric", help="Suite metric 'auto' keeps most of."),
    balance_suite: Path | None = typer.Option(
        None, "--balance-suite", help="Validation suite for --balance auto (default: the parents' suites)."
    ),
    use_profiles: bool = typer.Option(True, "--profiles/--no-profiles", help="Use stored behavior profiles."),
) -> None:
    """Merge REV into HEAD with per-layer conflict detection, then evaluate both parents' suites.

    With behavior profiles for both sides (`weave profile`), layers that merge cleanly in weight
    space but carry most of the predicted behavioral damage are reported as SEMANTIC conflicts.
    """
    import json

    from rich.table import Table

    from weave.adapter import Adapter
    from weave.merge import merge_adapters, parse_layer_strategies
    from weave.strategies import CHOICES

    if strategy not in CHOICES:
        raise WeaveError(f"unknown strategy {strategy!r} (choose from {', '.join(CHOICES)})")
    try:
        overrides = parse_layer_strategies(layer_strategy)
    except ValueError as exc:
        raise WeaveError(str(exc)) from exc
    repo = Repo.find()
    head = repo.head_commit()
    if head is None:
        raise WeaveError("HEAD has no commits yet")
    other = repo.resolve(rev)
    if other in repo.ancestors(head):
        console.print("Already up to date.")
        return
    if head in repo.ancestors(other) and not no_ff:
        repo.update_head(other)
        repo.write_index(repo.read_commit(other).tree)
        console.print(f"Fast-forward {short(head)}..{short(other)}")
        return
    base_id = repo.merge_base(head, other)
    base = repo.read_tree(repo.read_commit(base_id).tree) if base_id else Adapter()
    ours_c, theirs_c = repo.read_commit(head), repo.read_commit(other)
    profiles = None
    if use_profiles:
        p_ours, p_theirs = repo.read_profile(head), repo.read_profile(other)
        if p_ours is not None and p_theirs is not None:
            profiles = (p_ours, p_theirs)
    needs_profiles = strategy == "regmean" or any(s == "regmean" for _, s in overrides)
    if needs_profiles and profiles is None:
        raise WeaveError("regmean needs behavior profiles for both sides: run `weave profile` on each")
    suites = [repo.root / c.suite for c in (ours_c, theirs_c) if c.suite]
    if eval_suite is not None:
        suites.append(eval_suite)
    unique = list(dict.fromkeys(p.resolve() for p in suites))
    ours_ad, theirs_ad = repo.read_tree(ours_c.tree), repo.read_tree(theirs_c.tree)

    def do_merge(b: float) -> Any:
        try:
            return merge_adapters(
                ours_ad,
                theirs_ad,
                base,
                strategy=strategy,
                layer_strategies=overrides,
                threshold=conflict_threshold,
                max_rank=max_rank,
                profiles=profiles,
                balance=b,
            )
        except ValueError as exc:
            raise WeaveError(str(exc)) from exc

    calibration: list[Any] = []
    if balance == "auto":
        from weave.merge import calibrate_balance

        cal_suites = [balance_suite.resolve()] if balance_suite is not None else unique
        if not cal_suites:
            raise WeaveError(
                "--balance auto needs evaluation suites (commit with --eval, or --balance-suite)"
            )
        # Targets come from the parents measured on the same calibration suite, so the ratio
        # never mixes data splits.
        on_ours = _evaluate_suites(repo, cal_suites, ours_ad, device)[0]
        on_theirs = _evaluate_suites(repo, cal_suites, theirs_ad, device)[0]
        targets = {
            k: max(on_ours.get(k, 0.0), on_theirs.get(k, 0.0))
            for k in set(on_ours) | set(on_theirs)
            if k.endswith(f"/{balance_metric}") or k == balance_metric
        }
        targets = {k: v for k, v in targets.items() if v > 0}
        if not targets:
            raise WeaveError(f"no parent reports a positive {balance_metric!r} on the calibration suite")
        chosen_b, calibration = calibrate_balance(
            lambda b: _evaluate_suites(repo, cal_suites, do_merge(b).adapter, device)[0], targets
        )
    else:
        try:
            chosen_b = float(balance)
        except ValueError as exc:
            raise WeaveError(f"--balance must be a number in (0, 1) or 'auto', got {balance!r}") from exc
        if not 0.0 < chosen_b < 1.0:
            raise WeaveError(f"--balance must be strictly between 0 and 1, got {chosen_b}")
    result = do_merge(chosen_b)
    metrics, suite_rel = _evaluate_suites(repo, unique, result.adapter, device)

    if as_json:
        payload = {
            "base": base_id,
            "rows": [r.to_json() for r in result.rows],
            "balance": chosen_b,
            "semantic": result.semantic_count,
            "metrics": metrics,
            "parents": {"ours": ours_c.metrics, "theirs": theirs_c.metrics},
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        table = Table(box=None, header_style="bold", pad_edge=False)
        for col, just in (
            ("layer", "left"),
            ("overlap", "right"),
            ("interference", "right"),
            ("status", "left"),
            ("strategy", "left"),
            ("energy lost", "right"),
            *([("crosstalk", "right")] if profiles else []),
        ):
            table.add_column(col, justify=just)  # type: ignore[arg-type]
        for r in result.rows:
            lost = f"{r.energy_lost:.1%}" if r.strategy == "orthogonal" else ""
            extra = [f"{r.crosstalk:.2e}"] if profiles else []
            table.add_row(
                r.layer,
                f"{r.overlap:.2f}",
                f"{r.interference:.2f}",
                _status_style(r.status),
                r.strategy,
                lost,
                *extra,
            )
        console.print(table)
        summary = f"{result.conflict_count} conflicting layers of {len(result.rows)} merged"
        if profiles:
            summary += f", {result.semantic_count} semantic conflicts (crosstalk predicted from profiles)"
        console.print(summary)
        if calibration:
            trials = ", ".join(f"{t.balance:.1f}→{t.score:.2f}" for t in calibration)
            console.print(f"balance calibrated to {chosen_b:.1f} (worst-task retention: {trials})")
        if metrics:
            mt = Table(box=None, header_style="bold", pad_edge=False)
            for col in ("metric", "merged", "Δ vs ours", "Δ vs theirs"):
                mt.add_column(col, justify="left" if col == "metric" else "right")
            for key, value in sorted(metrics.items()):
                d_o = f"{value - ours_c.metrics[key]:+.4f}" if key in ours_c.metrics else "—"
                d_t = f"{value - theirs_c.metrics[key]:+.4f}" if key in theirs_c.metrics else "—"
                mt.add_row(key, f"{value:.4f}", d_o, d_t)
            console.print(mt)

    tree = repo.write_tree(result.adapter)
    recipe = {
        "version": 1,
        "weave": __version__,
        "ours": head,
        "theirs": other,
        "base": base_id,
        "strategy": strategy,
        "layer_strategies": [list(o) for o in overrides],
        "threshold": conflict_threshold,
        "max_rank": max_rank,
        "balance": chosen_b,
        "profiles": {
            "ours": _file_sha(repo.profile_path(head)),
            "theirs": _file_sha(repo.profile_path(other)),
        }
        if profiles
        else None,
        "result": tree_digest(tree),
    }
    if no_commit:
        repo.write_index(tree)
        repo.set_merge_head(other, recipe)
        if not as_json:
            console.print("merge staged; record it with `weave commit -m ...`")
        return
    branch_name = repo.head_ref() or short(head)
    msg = message or f"merge {rev} into {branch_name}"
    repo.write_index(tree)
    cid = repo.commit(msg, metrics=metrics, suite=suite_rel, extra_parents=(other,), recipe=recipe)
    repo.set_merge_head(None)
    if not as_json:
        console.print(escape(f"[{branch_name} {short(cid)}] {msg}"))


class _SuiteMeter:
    """Evaluate adapters with a suite, caching results per adapter tree."""

    def __init__(self, repo: Repo, suite_path: Path, metric: str, device: str) -> None:
        from weave.evaluate import MetricCache, load_suite

        self.repo = repo
        self.suite = load_suite(suite_path)
        self.cache = MetricCache(repo.dir / "cache" / "metrics", self.suite.digest())
        self.metric = metric
        self.device = device
        self.runs = 0

    def metrics_for(self, adapter: object) -> dict[str, float]:
        from weave.adapter import Adapter
        from weave.evaluate import run_suite

        assert isinstance(adapter, Adapter)
        tree = self.repo.write_tree(adapter)
        cached = self.cache.get(tree)
        if cached is not None:
            return cached
        self.runs += 1
        metrics = run_suite(self.suite, adapter, self.device, root=self.repo.root).metrics
        self.cache.put(tree, metrics)
        return metrics

    def value(self, adapter: object) -> float:
        from weave.evaluate import pick_metric

        metrics = self.metrics_for(adapter)
        return metrics[pick_metric(metrics, self.metric)]


@app.command("bisect")
@friendly
def bisect_cmd(
    good: str = typer.Option(..., "--good", help="A revision known to be good."),
    bad: str = typer.Option(..., "--bad", help="A revision known to be bad."),
    eval_suite: Path = typer.Option(..., "--eval", help="suite.yaml used to measure each commit."),
    metric: str = typer.Option(..., "--metric", help="Metric name, e.g. acc or reverse/acc."),
    min_value: float | None = typer.Option(None, "--min", help="Good when metric >= this."),
    max_value: float | None = typer.Option(None, "--max", help="Good when metric <= this."),
    verify: bool = typer.Option(False, "--verify-endpoints", help="Also evaluate --good and --bad."),
    device: str = typer.Option("cpu", help="Device passed to evaluation entry points."),
) -> None:
    """Binary-search first-parent history for the first commit that fails the threshold."""
    from weave.bisect import bisect

    if min_value is None and max_value is None:
        raise WeaveError("give --min and/or --max")
    repo = Repo.find()
    meter = _SuiteMeter(repo, eval_suite, metric, device)

    def measure(cid: str) -> tuple[float, bool]:
        value = meter.value(repo.adapter_at(cid))
        ok = (min_value is None or value >= min_value) and (max_value is None or value <= max_value)
        mark = "[green]good[/]" if ok else "[red]bad[/]"
        console.print(f"  {short(cid)}  {metric}={value:.4f}  {mark}")
        return value, ok

    result = bisect(repo, good, bad, measure, verify_endpoints=verify)
    c = repo.read_commit(result.first_bad)
    console.print(
        f"first bad commit: [yellow]{short(result.first_bad)}[/] {escape(c.message)}"
        f"  ({len(result.steps)} probes, {meter.runs} suite runs, {result.candidates} candidates)"
    )


@app.command("blame")
@friendly
def blame_cmd(
    rev: str = typer.Argument("HEAD", help="Commit whose change to explain."),
    eval_suite: Path = typer.Option(..., "--eval", help="suite.yaml used to measure ablations."),
    metric: str = typer.Option(..., "--metric", help="Metric name, e.g. acc or reverse/acc."),
    group: str = typer.Option("block", "--group", help="block, layer, or a regex naming the group."),
    lower_is_better: bool = typer.Option(False, "--lower-is-better", help="For losses and error rates."),
    depth: int = typer.Option(20, "--depth", help="How far back to walk history."),
    against: str | None = typer.Option(
        None, "--against", help="Ablate back to this revision (default parent)."
    ),
    device: str = typer.Option("cpu", help="Device passed to evaluation entry points."),
) -> None:
    """Rank layer groups by the metric drop their change caused, then find where it first appeared."""
    from rich.table import Table

    from weave.adapter import Adapter
    from weave.blame import blame

    repo = Repo.find()
    meter = _SuiteMeter(repo, eval_suite, metric, device)

    def measure(adapter: Adapter) -> float:
        return meter.value(adapter)

    result = blame(
        repo, rev, measure, group=group, higher_is_better=not lower_is_better, depth=depth, against=against
    )
    console.print(f"{metric} at {short(result.target)}: {result.baseline:.4f}")
    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("group", "layers", f"{metric} if reverted", "drop caused"):
        table.add_column(col, justify="left" if col in ("group", "layers") else "right")
    for g in result.groups:
        table.add_row(g.group, str(len(g.layers)), f"{g.ablated:.4f}", f"{g.drop:+.4f}")
    console.print(table)
    if result.origin is not None:
        c = repo.read_commit(result.origin)
        top = result.groups[0].group
        console.print(f"{top}: drop first appears in [yellow]{short(result.origin)}[/] {escape(c.message)}")


@app.command("lease")
@friendly
def lease_cmd(
    branch: str | None = typer.Argument(None, help="Branch to lease directions for."),
    rank: int = typer.Option(8, "--rank", help="Input directions per layer."),
    source: Path | None = typer.Option(None, "--from", help="Adapter whose layers to lease (default HEAD)."),
    samples: Path | None = typer.Option(
        None, "--samples", help="Activation samples, safetensors keys 'branch::layer' -> (n, in)."
    ),
    seed: int = typer.Option(0, "--seed", help="Seed for a new registry's random directions."),
    list_all: bool = typer.Option(False, "--list", help="Show the registry."),
    release: bool = typer.Option(False, "--release", help="Give the branch's lease back."),
    export_to: Path | None = typer.Option(None, "--export", help="Write the branch's bases to a file."),
) -> None:
    """Reserve disjoint input subspaces per layer so parallel branches merge conflict-free."""
    import torch
    from safetensors.torch import load_file, save_file

    from weave.lease import LeaseError, LeaseRegistry

    repo = Repo.find()
    reg = LeaseRegistry.load(repo.dir, seed=seed)
    try:
        if list_all or branch is None:
            if not reg.leases:
                console.print("no leases")
            for name, info in sorted(reg.leases.items(), key=lambda kv: kv[1]["order"]):
                kind = "data-driven" if info["data_driven"] else "seeded"
                console.print(f"{name:<20} rank {info['rank']:<4} {len(info['layers'])} layers  {kind}")
            return
        if release:
            reg.release(branch)
            console.print(f"released lease of {branch}")
            return
        if export_to is not None:
            save_file({k: v.float().contiguous() for k, v in reg.basis(branch).items()}, str(export_to))
            console.print(f"wrote {export_to}")
            return
        adapter = load_adapter(source) if source is not None else repo.adapter_at("HEAD")
        layers = {n: adapter[n].in_features for n in adapter.names()}
        data: dict[str, dict[str, torch.Tensor]] | None = None
        if samples is not None:
            data = {}
            for key, value in load_file(str(samples)).items():
                b, _, layer = key.partition("::")
                data.setdefault(b, {})[layer] = value
        bases = reg.lease(branch, rank, layers, data)
    except LeaseError as exc:
        raise WeaveError(str(exc)) from exc
    console.print(f"leased {rank} directions in each of {len(bases)} layers to {branch}")


@app.command("forecast")
@friendly
def forecast_cmd(
    branch_a: str = typer.Argument(..., help="First branch."),
    branch_b: str = typer.Argument(..., help="Second branch."),
    probe_a: str = typer.Option(..., "--probe-a", help="module:function giving branch A's probe gradients."),
    probe_b: str = typer.Option(..., "--probe-b", help="module:function giving branch B's probe gradients."),
    batches: int = typer.Option(32, "--batches", help="Probe batches per branch."),
    rank: int = typer.Option(8, "--rank", help="Gradient-subspace rank per layer."),
    device: str = typer.Option("cpu", help="Device passed to the probe functions."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Forecast per-layer conflict between two branches from gradient subspaces."""
    import json

    from rich.table import Table

    from weave.adapter import Adapter
    from weave.evaluate import resolve_entry
    from weave.forecast import forecast, gradient_subspaces

    repo = Repo.find()
    subs = []
    for branch, entry in ((branch_a, probe_a), (branch_b, probe_b)):
        cid = repo.branch_commit(branch)
        adapter = repo.read_tree(repo.read_commit(cid).tree) if cid else Adapter()
        fn = resolve_entry(entry, [Path.cwd(), repo.root])
        grads = fn(adapter, device, batches)  # type: ignore[call-arg]
        subs.append(gradient_subspaces(grads, rank))  # type: ignore[arg-type]
    rows = forecast(subs[0], subs[1])
    if as_json:
        typer.echo(json.dumps([r.to_json() for r in rows], indent=2))
        return
    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("layer", "forecast ω", "write", "read", "pressure"):
        table.add_column(col, justify="left" if col == "layer" else "right")
    for r in rows:
        table.add_row(
            r.layer, f"{r.omega:.2f}", f"{r.omega_out:.2f}", f"{r.omega_in:.2f}", f"{r.pressure:.2f}"
        )
    console.print(table)


def _moonshot_hidden() -> bool:
    from weave.oracle import moonshot_enabled

    return not moonshot_enabled()


@app.command("oracle", hidden=_moonshot_hidden())
@friendly
def oracle_cmd(
    rev: str = typer.Argument(..., help="Revision to merge into HEAD."),
    probe_ours: str = typer.Option(..., "--probe-ours", help="module:function: HEAD's task gradients."),
    probe_theirs: str = typer.Option(..., "--probe-theirs", help="module:function: REV's task gradients."),
    batches: int = typer.Option(32, "--batches", help="Probe batches per task."),
    batch_size: int = typer.Option(16, "--probe-batch-size", help="Examples per probe batch."),
    apply: bool = typer.Option(False, "--apply", help="Stage the chosen merge (finish with `weave commit`)."),
    device: str = typer.Option("cpu", help="Device passed to the probe functions."),
) -> None:
    """Predict post-merge loss per (layer, strategy) and pick a strategy per layer (experimental)."""
    from rich.table import Table

    from weave.adapter import Adapter
    from weave.evaluate import resolve_entry
    from weave.merge import merge_adapters
    from weave.oracle import curvature, oracle

    repo = Repo.find()
    head = repo.head_commit()
    if head is None:
        raise WeaveError("HEAD has no commits yet")
    other = repo.resolve(rev)
    base_id = repo.merge_base(head, other)
    base = repo.read_tree(repo.read_commit(base_id).tree) if base_id else Adapter()
    ours, theirs = repo.adapter_at(head), repo.adapter_at(other)
    reference = merge_adapters(ours, theirs, base, strategy="sum").adapter
    curv = {}
    for label, entry in (("ours", probe_ours), ("theirs", probe_theirs)):
        fn = resolve_entry(entry, [Path.cwd(), repo.root])
        curv[label] = curvature(fn(reference, device, batches), batch_size)  # type: ignore[call-arg,arg-type]
    res = oracle(ours, theirs, curv, reference, base)
    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("layer", "choice", *[f"Δloss {s}" for s in res.candidates]):
        table.add_column(col, justify="left" if col in ("layer", "choice") else "right")
    for layer, choice in res.assignment.items():
        cells = [f"{sum(res.table[layer][s].values()):+.3f}" for s in res.candidates]
        table.add_row(layer, choice, *cells)
    console.print(table)
    total = sum(res.predicted_choice.values())
    console.print(f"predicted change in summed task loss vs naive sum: {total:+.4f}")
    if apply:
        repo.write_index(repo.write_tree(res.adapter))
        repo.set_merge_head(other)
        console.print("chosen merge staged; record it with `weave commit -m ...`")


@app.command("fsck")
@friendly
def fsck_cmd(
    no_leases: bool = typer.Option(False, "--no-leases", help="Skip the lease disjointness check."),
) -> None:
    """Verify every object, commit, ref and lease; exit 1 if the repository is damaged."""
    from weave.fsck import fsck

    report = fsck(Repo.find(), check_leases=not no_leases)
    for w in report.warnings:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    for e in report.errors:
        console.print(f"[bold red]error:[/] {escape(e)}")
    console.print(
        f"checked {report.objects} objects and {report.commits} commits: {'ok' if report.ok else 'DAMAGED'}"
    )
    if not report.ok:
        raise typer.Exit(1)


@app.command("profile")
@friendly
def profile_cmd(
    rev: str = typer.Argument("HEAD", help="Commit to profile."),
    probe: str = typer.Option(..., "--probe", help="module:function(adapter, device, batches) -> Profile."),
    batches: int = typer.Option(16, "--batches", help="Probe batches."),
    device: str = typer.Option("cpu", help="Device passed to the probe function."),
) -> None:
    """Store a behavior profile (K-FAC factors per layer) for a commit, used to find semantic conflicts."""
    from weave.evaluate import resolve_entry
    from weave.profile import Profile

    repo = Repo.find()
    cid = repo.resolve(rev)
    fn = resolve_entry(probe, [Path.cwd(), repo.root])
    prof = fn(repo.adapter_at(cid), device, batches)  # type: ignore[call-arg]
    if not isinstance(prof, Profile):
        raise WeaveError(f"{probe} must return a weave.profile.Profile")
    missing = sorted(set(repo.read_commit(cid).tree) - set(prof.layers))
    if missing:
        raise WeaveError(f"profile does not cover {len(missing)} layer(s), e.g. {missing[0]}")
    prof.meta.setdefault("probe", probe)
    path = repo.write_profile(cid, prof)
    console.print(
        f"profiled {short(cid)}: {len(prof.layers)} layers, {prof.batches} batches -> {_rel(repo, path)}"
    )


def _file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.command("replay")
@friendly
def replay_cmd(rev: str = typer.Argument("HEAD", help="Merge commit to re-derive.")) -> None:
    """Re-run a merge from its recorded recipe and check the result is bit-for-bit identical."""
    from weave.adapter import Adapter
    from weave.merge import merge_adapters

    repo = Repo.find()
    cid = repo.resolve(rev)
    commit = repo.read_commit(cid)
    recipe = commit.recipe
    if not recipe:
        raise WeaveError(f"{short(cid)} has no merge recipe (made by an older weave, or not a merge)")
    if recipe.get("version") != 1:
        raise WeaveError(f"unsupported recipe version {recipe.get('version')!r}")
    profiles = None
    if recipe.get("profiles"):
        loaded = []
        for side in ("ours", "theirs"):
            path = repo.profile_path(recipe[side])
            if not path.exists() or _file_sha(path) != recipe["profiles"][side]:
                raise WeaveError(f"the {side} profile changed or is missing since the merge; cannot replay")
            prof = repo.read_profile(recipe[side])
            assert prof is not None
            loaded.append(prof)
        profiles = (loaded[0], loaded[1])
    base = repo.read_tree(repo.read_commit(recipe["base"]).tree) if recipe.get("base") else Adapter()
    result = merge_adapters(
        repo.adapter_at(recipe["ours"]),
        repo.adapter_at(recipe["theirs"]),
        base,
        strategy=recipe["strategy"],
        layer_strategies=[(p, s) for p, s in recipe["layer_strategies"]],
        threshold=float(recipe["threshold"]),
        max_rank=int(recipe["max_rank"]),
        profiles=profiles,
        balance=float(recipe["balance"]),
    )
    from weave.objects import encode_layer, sha256

    tree = {n: sha256(encode_layer(result.adapter[n])) for n in result.adapter.names()}
    digest = tree_digest(tree)
    if digest != recipe["result"]:
        console.print(
            f"[bold red]mismatch:[/] replay gives {digest[:12]}, recipe recorded {recipe['result'][:12]}"
        )
        raise typer.Exit(1)
    if recipe.get("edited_after_merge") or tree_digest(commit.tree) != digest:
        console.print(f"replayed {short(cid)} bit-for-bit; the commit was edited after the merge was staged")
        return
    console.print(f"replayed {short(cid)} bit-for-bit: {len(tree)} layers, result {digest[:12]}")


if __name__ == "__main__":  # keep last: every command must be registered before app() runs
    app()
