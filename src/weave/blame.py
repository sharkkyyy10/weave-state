"""``weave blame``: attribute a metric change to layer groups and commits by ablation.

For the target commit, each layer group (by default one transformer block) is reverted to the
parent's version in turn and the metric re-measured. Groups are ranked by the metric drop their
change caused. Then history is walked back through the commits that touched the top group to
find where the drop first appears.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from weave.adapter import Adapter
from weave.store import Repo

BLOCK_RE = re.compile(r"(?:^|\.)(?:layers|layer|blocks|block|h)\.(\d+)(?:\.|$)")


def block_group(layer: str) -> str:
    m = BLOCK_RE.search(layer)
    return f"block {int(m.group(1))}" if m else layer


def make_grouper(group: str) -> Callable[[str], str]:
    """``block`` (default), ``layer`` (one group per layer) or a regex whose first group names it."""
    if group == "block":
        return block_group
    if group == "layer":
        return lambda name: name
    pattern = re.compile(group)

    def by_regex(name: str) -> str:
        m = pattern.search(name)
        return (m.group(1) if m.groups() else m.group(0)) if m else name

    return by_regex


@dataclass(frozen=True)
class GroupBlame:
    group: str
    layers: list[str]
    ablated: float
    drop: float  # metric cost of this group's change: ablated - baseline (sign-adjusted)


@dataclass(frozen=True)
class CommitBlame:
    commit: str
    drop: float


@dataclass
class BlameResult:
    target: str
    parent: str | None
    baseline: float
    groups: list[GroupBlame]
    history: list[CommitBlame] = field(default_factory=list)
    origin: str | None = None


def revert_layers(target: Adapter, parent: Adapter, layers: list[str]) -> Adapter:
    """``target`` with ``layers`` restored to ``parent`` (dropped if the parent lacks them)."""
    out = dict(target.layers)
    for name in layers:
        if name in parent:
            out[name] = parent[name]
        else:
            out.pop(name, None)
    return Adapter(out)


def changed_layers(a: Adapter, b: Adapter) -> list[str]:
    names = set(a.names()) | set(b.names())
    out = []
    for n in sorted(names):
        la, lb = a.layers.get(n), b.layers.get(n)
        if (
            la is None
            or lb is None
            or (
                la is not lb
                and not (
                    la.alpha == lb.alpha
                    and la.A.shape == lb.A.shape
                    and la.B.shape == lb.B.shape
                    and bool((la.A == lb.A).all())
                    and bool((la.B == lb.B).all())
                )
            )
        ):
            out.append(n)
    return out


def _parent_adapter(repo: Repo, cid: str) -> tuple[str | None, Adapter]:
    parents = repo.read_commit(cid).parent
    if not parents:
        return None, Adapter()
    return parents[0], repo.read_tree(repo.read_commit(parents[0]).tree)


def blame(
    repo: Repo,
    rev: str,
    measure: Callable[[Adapter], float],
    group: str = "block",
    higher_is_better: bool = True,
    depth: int = 20,
    min_drop: float = 1e-6,
    against: str | None = None,
) -> BlameResult:
    """Blame ``rev``'s metric on layer groups, then on commits.

    Groups are ablated back to ``against`` (default: the first parent). The origin is the oldest
    commit on the first-parent walk whose own change to the top group caused at least half of
    the largest single-commit drop.
    """
    sign = 1.0 if higher_is_better else -1.0
    grouper = make_grouper(group)
    target = repo.resolve(rev)
    t_adapter = repo.read_tree(repo.read_commit(target).tree)
    if against is None:
        parent_id, p_adapter = _parent_adapter(repo, target)
    else:
        parent_id = repo.resolve(against)
        p_adapter = repo.read_tree(repo.read_commit(parent_id).tree)
    baseline = measure(t_adapter)
    groups: dict[str, list[str]] = {}
    for name in changed_layers(t_adapter, p_adapter):
        groups.setdefault(grouper(name), []).append(name)
    ranked: list[GroupBlame] = []
    for g, names in groups.items():
        ablated = measure(revert_layers(t_adapter, p_adapter, names))
        ranked.append(GroupBlame(g, names, ablated, sign * (ablated - baseline)))
    ranked.sort(key=lambda gb: (-gb.drop, gb.group))
    result = BlameResult(target=target, parent=parent_id, baseline=baseline, groups=ranked)
    if not ranked or ranked[0].drop < min_drop:
        return result

    top = ranked[0].group
    for i, cid in enumerate(repo.first_parent_chain(target)):
        if i >= depth or (against is not None and cid == parent_id):
            break
        c_adapter = repo.read_tree(repo.read_commit(cid).tree)
        _, cp_adapter = _parent_adapter(repo, cid)
        touched = [n for n in changed_layers(c_adapter, cp_adapter) if grouper(n) == top]
        if not touched:
            continue
        base_c = baseline if cid == target else measure(c_adapter)
        drop = sign * (measure(revert_layers(c_adapter, cp_adapter, touched)) - base_c)
        result.history.append(CommitBlame(cid, drop))
    peak = max((h.drop for h in result.history), default=0.0)
    if peak >= min_drop:
        for h in result.history:  # newest first, so the last qualifying entry is the oldest
            if h.drop >= 0.5 * peak:
                result.origin = h.commit
    return result
