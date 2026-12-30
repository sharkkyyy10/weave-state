"""``weave fsck``: verify every object, commit, ref and lease in a repository.

Errors mean the repository is damaged (a blob whose bytes no longer match its id, a commit that
references something missing, a ref pointing nowhere, overlapping leases). Warnings are things
worth knowing that do not damage history (stale lock files, unreachable objects).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from weave.adapter import AdapterFormatError
from weave.objects import Commit, decode_layer, decompress, sha256
from weave.store import Repo, ref_name_problem

HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class FsckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    objects: int = 0
    commits: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def fsck(repo: Repo, check_leases: bool = True) -> FsckReport:
    rep = FsckReport()
    objdir, comdir = repo.dir / "objects", repo.dir / "commits"
    good_objects: set[str] = set()
    for path in sorted(objdir.iterdir()) if objdir.exists() else []:
        if path.name.endswith(".tmp") or path.name.startswith("."):
            rep.warnings.append(f"leftover temporary file {path.name} in objects/")
            continue
        rep.objects += 1
        if not HEX64.match(path.name):
            rep.errors.append(f"object {path.name}: name is not a sha-256 id")
            continue
        try:
            raw = decompress(path.read_bytes())
        except Exception as exc:  # zstd raises its own error types
            rep.errors.append(f"object {path.name}: cannot decompress ({exc})")
            continue
        if sha256(raw) != path.name:
            rep.errors.append(f"object {path.name}: content does not match its id")
            continue
        try:
            decode_layer(raw)
        except (AdapterFormatError, KeyError, ValueError) as exc:
            rep.errors.append(f"object {path.name}: not a valid layer ({exc})")
            continue
        good_objects.add(path.name)

    commits: dict[str, Commit] = {}
    for path in sorted(comdir.glob("*.json")) if comdir.exists() else []:
        rep.commits += 1
        cid = path.stem
        try:
            data = path.read_bytes()
            commit = Commit.from_json(json.loads(data))
        except (ValueError, KeyError, TypeError) as exc:
            rep.errors.append(f"commit {cid[:10]}: unreadable ({exc})")
            continue
        if commit.id != cid or sha256(data) != cid:
            rep.errors.append(f"commit {cid[:10]}: content does not match its id")
            continue
        commits[cid] = commit
    for cid, commit in commits.items():
        for layer, oid in commit.tree.items():
            if oid not in good_objects:
                rep.errors.append(
                    f"commit {cid[:10]}: layer {layer} references missing or bad object {oid[:10]}"
                )
        for parent in commit.parent:
            if parent not in commits:
                rep.errors.append(f"commit {cid[:10]}: parent {parent[:10]} is missing")

    heads = repo.dir / "refs" / "heads"
    tips: list[str] = []
    for path in sorted(heads.rglob("*")) if heads.exists() else []:
        if not path.is_file():
            continue
        name = str(path.relative_to(heads))
        if name.endswith(".lock"):
            rep.warnings.append(f"stale lock file refs/heads/{name}")
            continue
        if ref_name_problem(name) is not None:
            rep.errors.append(f"ref {name!r}: invalid branch name")
            continue
        target = path.read_text().strip()
        if target not in commits:
            rep.errors.append(f"ref {name}: points at missing commit {target[:10]}")
        else:
            tips.append(target)
    head = (repo.dir / "HEAD").read_text().strip() if (repo.dir / "HEAD").exists() else ""
    if head.startswith("ref: refs/heads/"):
        branch = head[len("ref: refs/heads/") :]
        if ref_name_problem(branch) is not None:
            rep.errors.append(f"HEAD names an invalid branch {branch!r}")
        elif not (heads / branch).exists() and commits:
            rep.warnings.append(f"HEAD points at branch {branch!r}, which has no commits")
    elif head in commits:
        tips.append(head)
    else:
        rep.errors.append("HEAD is neither a branch nor an existing commit")
    for lock in ("HEAD.lock",):
        if (repo.dir / lock).exists():
            rep.warnings.append(f"stale lock file {lock}")
    merge_head = repo.merge_head()
    if merge_head is not None and merge_head not in commits:
        rep.errors.append(f"MERGE_HEAD points at missing commit {merge_head[:10]}")
    for layer, oid in repo.read_index().items():
        if oid not in good_objects:
            rep.errors.append(f"index: layer {layer} references missing or bad object {oid[:10]}")

    reachable: set[str] = set()
    stack = list(tips) + ([merge_head] if merge_head in commits else [])
    while stack:
        c = stack.pop()
        if c in reachable or c not in commits:
            continue
        reachable.add(c)
        stack.extend(commits[c].parent)
    dangling = sorted(set(commits) - reachable)
    if dangling:
        rep.warnings.append(f"{len(dangling)} unreachable commit(s), e.g. {dangling[0][:10]}")
    used = {oid for c in reachable for oid in commits[c].tree.values()} | set(repo.read_index().values())
    unused = good_objects - used
    if unused:
        rep.warnings.append(f"{len(unused)} object(s) not referenced by any reachable commit or the index")

    profdir = repo.dir / "profiles"
    for path in sorted(profdir.glob("*.safetensors")) if profdir.exists() else []:
        if path.stem not in commits:
            rep.warnings.append(f"profile {path.name} belongs to no known commit")
            continue
        tree = commits[path.stem].tree
        try:
            from weave.profile import Profile

            prof = Profile.load(path)
        except (OSError, ValueError) as exc:
            rep.errors.append(f"profile {path.stem[:10]}: unreadable ({exc})")
            continue
        missing = set(tree) - set(prof.layers)
        if missing:
            rep.errors.append(f"profile {path.stem[:10]}: does not cover {len(missing)} layer(s)")

    if check_leases and (repo.dir / "leases.json").exists():
        from weave.lease import LeaseError, LeaseRegistry, max_cross_gram

        try:
            reg = LeaseRegistry.load(repo.dir)
            bases = {b: reg.basis(b) for b in reg.leases}
            worst = max_cross_gram(bases)
            if worst > 1e-6:
                rep.errors.append(f"leases overlap: largest |B_i^T B_j| entry is {worst:.2e}")
        except (LeaseError, OSError, ValueError) as exc:
            rep.errors.append(f"leases: {exc}")
    return rep
