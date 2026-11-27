"""``weave bisect``: binary search over first-parent history for the first bad commit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from weave.store import Repo, WeaveError


@dataclass(frozen=True)
class BisectStep:
    commit: str
    value: float
    good: bool


@dataclass
class BisectResult:
    first_bad: str
    last_good: str
    candidates: int
    evaluations: int
    steps: list[BisectStep] = field(default_factory=list)


def first_parent_range(repo: Repo, good: str, bad: str) -> list[str]:
    """Commits from ``good`` (inclusive) to ``bad`` (inclusive) along bad's first-parent chain."""
    chain: list[str] = []
    for cid in repo.first_parent_chain(bad):
        chain.append(cid)
        if cid == good:
            return list(reversed(chain))
    raise WeaveError("the good revision is not on the bad revision's first-parent history")


def bisect(
    repo: Repo,
    good: str,
    bad: str,
    measure: Callable[[str], tuple[float, bool]],
    verify_endpoints: bool = False,
) -> BisectResult:
    """Find the first commit after ``good`` for which ``measure`` reports not-ok.

    ``measure(commit) -> (value, ok)``. Like ``git bisect``, the endpoints are trusted unless
    ``verify_endpoints`` is set, so n candidates take at most ceil(log2(n)) evaluations.
    """
    good_id, bad_id = repo.resolve(good), repo.resolve(bad)
    if good_id == bad_id:
        raise WeaveError("good and bad are the same commit")
    chain = first_parent_range(repo, good_id, bad_id)
    steps: list[BisectStep] = []
    evaluations = 0

    def probe(cid: str) -> bool:
        nonlocal evaluations
        value, ok = measure(cid)
        evaluations += 1
        steps.append(BisectStep(cid, value, ok))
        return ok

    if verify_endpoints:
        if not probe(chain[0]):
            raise WeaveError("the good revision does not pass the threshold")
        if probe(chain[-1]):
            raise WeaveError("the bad revision passes the threshold")
    lo, hi = 0, len(chain) - 1  # chain[lo] is good, chain[hi] is bad
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if probe(chain[mid]):
            lo = mid
        else:
            hi = mid
    return BisectResult(
        first_bad=chain[hi],
        last_good=chain[lo],
        candidates=len(chain) - 1,
        evaluations=evaluations,
        steps=steps,
    )
