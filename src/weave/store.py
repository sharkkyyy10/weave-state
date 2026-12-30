"""The ``.weave/`` repository: objects, commits, refs, HEAD and the staging index."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weave.adapter import Adapter, LoraLayer
from weave.objects import Commit, compress, decode_layer, decompress, encode_layer, sha256
from weave.profile import Profile

WEAVE_DIR = ".weave"
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
MAX_REF_LEN = 200
_ANY = object()  # "do not check the current value" for compare-and-swap ref updates


class WeaveError(RuntimeError):
    """A user-facing error (bad revision, missing repository, ...)."""


def ref_name_problem(name: str) -> str | None:
    """Why ``name`` is not a valid branch name (git check-ref-format rules), or None if it is."""
    if not name or len(name) > MAX_REF_LEN:
        return f"must be 1 to {MAX_REF_LEN} characters"
    if not BRANCH_RE.match(name):
        return "may only contain letters, digits and . _ / -"
    if name in ("HEAD", "@") or name.startswith("-"):
        return "is reserved or starts with '-'"
    if ".." in name or "//" in name or name.startswith("/") or name.endswith("/") or name.endswith("."):
        return "contains '..' or '//', or starts or ends with '/' or ends with '.'"
    for part in name.split("/"):
        if part.startswith(".") or part.endswith(".lock"):
            return "has a component starting with '.' or ending with '.lock'"
    if re.fullmatch(r"[0-9a-f]{40,64}", name):
        return "looks like a commit id"
    return None


def check_ref_name(name: str) -> str:
    problem = ref_name_problem(name)
    if problem is not None:
        raise WeaveError(f"invalid branch name {name!r}: {problem}")
    return name


class _RefLock:
    """An exclusive ``<ref>.lock`` file, like git's, so concurrent writers cannot lose updates."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = path.with_name(path.name + ".lock")

    def __enter__(self) -> _RefLock:
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            raise WeaveError(
                f"{self.lock} exists: another weave process is updating this ref "
                "(delete the file if no other process is running)"
            ) from None
        os.close(fd)
        return self

    def __exit__(self, *exc: object) -> None:
        self.lock.unlink(missing_ok=True)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _git_user_name() -> str | None:
    try:
        out = subprocess.run(
            ["git", "config", "user.name"], capture_output=True, text=True, check=False, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    name = out.stdout.strip()
    return name or None


def now() -> int:
    """Commit timestamp: ``SOURCE_DATE_EPOCH`` when set (reproducible builds), else wall clock."""
    env = os.environ.get("SOURCE_DATE_EPOCH")
    return int(env) if env else int(time.time())


@dataclass
class Repo:
    """A Weave-State repository rooted at ``root`` (the directory containing ``.weave``)."""

    root: Path

    # ---- layout -------------------------------------------------------------------------
    @property
    def dir(self) -> Path:
        return self.root / WEAVE_DIR

    @staticmethod
    def init(path: str | Path = ".", branch: str = "main") -> Repo:
        root = Path(path).resolve()
        d = root / WEAVE_DIR
        if (d / "HEAD").exists():
            raise WeaveError(f"repository already exists at {d}")
        for sub in ("objects", "commits", "refs/heads", "cache"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        _atomic_write(d / "HEAD", f"ref: refs/heads/{branch}\n".encode())
        _atomic_write(d / "config.json", b"{}\n")
        _atomic_write(d / "index.json", b"{}\n")
        return Repo(root)

    @staticmethod
    def find(start: str | Path = ".") -> Repo:
        cur = Path(start).resolve()
        for candidate in (cur, *cur.parents):
            if (candidate / WEAVE_DIR / "HEAD").exists():
                return Repo(candidate)
        raise WeaveError("not a weave repository (run `weave init`)")

    # ---- config -------------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        path = self.dir / "config.json"
        data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
        return data

    def set_config(self, key: str, value: str | None) -> None:
        cfg = self.config()
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
        _atomic_write(self.dir / "config.json", (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode())

    def author(self) -> str:
        name = self.config().get("user.name")
        if isinstance(name, str) and name:
            return name
        return _git_user_name() or "unknown"

    # ---- blobs --------------------------------------------------------------------------
    def write_layer(self, layer: LoraLayer) -> str:
        raw = encode_layer(layer)
        oid = sha256(raw)
        path = self.dir / "objects" / oid
        if not path.exists():
            _atomic_write(path, compress(raw))
        return oid

    def read_layer(self, oid: str) -> LoraLayer:
        path = self.dir / "objects" / oid
        if not path.exists():
            raise WeaveError(f"missing object {oid}")
        raw = decompress(path.read_bytes())
        if sha256(raw) != oid:
            raise WeaveError(f"object {oid} is corrupt")
        return decode_layer(raw)

    def write_tree(self, adapter: Adapter) -> dict[str, str]:
        return {name: self.write_layer(adapter[name]) for name in adapter.names()}

    def read_tree(self, tree: dict[str, str]) -> Adapter:
        return Adapter({name: self.read_layer(oid) for name, oid in sorted(tree.items())})

    # ---- commits ------------------------------------------------------------------------
    def write_commit(self, commit: Commit) -> str:
        for oid in commit.tree.values():
            if not (self.dir / "objects" / oid).exists():
                raise WeaveError(f"commit references missing object {oid}")
        cid = commit.id
        path = self.dir / "commits" / f"{cid}.json"
        if not path.exists():
            _atomic_write(path, commit.encode())
        return cid

    def read_commit(self, cid: str) -> Commit:
        path = self.dir / "commits" / f"{cid}.json"
        if not path.exists():
            raise WeaveError(f"unknown commit {cid}")
        return Commit.from_json(json.loads(path.read_text()))

    def adapter_at(self, rev: str) -> Adapter:
        return self.read_tree(self.read_commit(self.resolve(rev)).tree)

    def all_commits(self) -> list[str]:
        return sorted(p.stem for p in (self.dir / "commits").glob("*.json"))

    # ---- refs and HEAD -------------------------------------------------------------------
    def head_ref(self) -> str | None:
        """The branch HEAD points at, or None when detached."""
        text = (self.dir / "HEAD").read_text().strip()
        return text[len("ref: refs/heads/") :] if text.startswith("ref: ") else None

    def branches(self) -> list[str]:
        base = self.dir / "refs" / "heads"
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())

    def branch_commit(self, name: str) -> str | None:
        if ref_name_problem(name) is not None:
            return None  # never read a path built from an invalid (possibly traversing) name
        path = self.dir / "refs" / "heads" / name
        return path.read_text().strip() if path.exists() else None

    def head_commit(self) -> str | None:
        text = (self.dir / "HEAD").read_text().strip()
        if text.startswith("ref: "):
            return self.branch_commit(text[len("ref: refs/heads/") :])
        return text

    def set_branch(self, name: str, cid: str, expect: object = _ANY) -> None:
        """Point branch ``name`` at ``cid``. With ``expect`` (a commit id, or None for "must not
        exist"), the update only happens if the branch still holds that value."""
        check_ref_name(name)
        path = self.dir / "refs" / "heads" / name
        with _RefLock(path):
            if expect is not _ANY:
                current = path.read_text().strip() if path.exists() else None
                if current != expect:
                    raise WeaveError(f"branch {name!r} moved to {current} while this command ran; retry")
            _atomic_write(path, f"{cid}\n".encode())

    def update_head(self, cid: str, expect: object = _ANY) -> None:
        """Advance whatever HEAD points at (branch or detached) to ``cid``, compare-and-swap
        against ``expect`` when given."""
        branch = self.head_ref()
        if branch is None:
            path = self.dir / "HEAD"
            with _RefLock(path):
                if expect is not _ANY and path.read_text().strip() != expect:
                    raise WeaveError("HEAD moved while this command ran; retry")
                _atomic_write(path, f"{cid}\n".encode())
        else:
            self.set_branch(branch, cid, expect)

    def create_branch(self, name: str, start: str | None = None) -> str:
        check_ref_name(name)
        if self.branch_commit(name) is not None:
            raise WeaveError(f"branch {name!r} already exists")
        cid = self.resolve(start) if start else self.head_commit()
        if cid is None:
            raise WeaveError("cannot create a branch before the first commit")
        self.set_branch(name, cid, expect=None)
        return cid

    def checkout(self, target: str) -> str | None:
        """Point HEAD at a branch (or detach at a commit) and reset the index to its tree."""
        if target in self.branches() or (self.branch_commit(target) is None and target == self.head_ref()):
            _atomic_write(self.dir / "HEAD", f"ref: refs/heads/{target}\n".encode())
            cid = self.branch_commit(target)
        else:
            cid = self.resolve(target)
            _atomic_write(self.dir / "HEAD", f"{cid}\n".encode())
        self.write_index(self.read_commit(cid).tree if cid else {})
        return cid

    # ---- index --------------------------------------------------------------------------
    def read_index(self) -> dict[str, str]:
        path = self.dir / "index.json"
        data: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}
        return data

    def write_index(self, tree: dict[str, str]) -> None:
        _atomic_write(
            self.dir / "index.json", (json.dumps(dict(sorted(tree.items())), indent=2) + "\n").encode()
        )

    def stage(self, adapter: Adapter, update: bool = False) -> dict[str, str]:
        """Stage an adapter snapshot. ``update`` keeps staged layers the adapter does not contain."""
        tree = self.read_index() if update else {}
        tree.update(self.write_tree(adapter))
        self.write_index(tree)
        return tree

    def commit(
        self,
        message: str,
        metrics: dict[str, float] | None = None,
        suite: str | None = None,
        extra_parents: tuple[str, ...] = (),
        tree: dict[str, str] | None = None,
        timestamp: int | None = None,
        recipe: dict[str, Any] | None = None,
    ) -> str:
        head = self.head_commit()
        parents = ((head,) if head else ()) + extra_parents
        commit = Commit(
            parent=parents,
            tree=dict(self.read_index() if tree is None else tree),
            message=message,
            author=self.author(),
            time=now() if timestamp is None else timestamp,
            metrics=dict(metrics or {}),
            suite=suite,
            recipe=recipe,
        )
        cid = self.write_commit(commit)
        self.update_head(cid, expect=head)
        self.write_index(commit.tree)
        return cid

    # ---- behavior profiles -----------------------------------------------------------------
    def profile_path(self, cid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            raise WeaveError(f"not a commit id: {cid!r}")
        return self.dir / "profiles" / f"{cid}.safetensors"

    def write_profile(self, cid: str, profile: Profile) -> Path:
        self.read_commit(cid)  # must exist
        path = self.profile_path(cid)
        profile.save(path)
        return path

    def read_profile(self, cid: str) -> Profile | None:
        path = self.profile_path(cid)
        if not path.exists():
            return None
        try:
            return Profile.load(path)
        except (OSError, ValueError) as exc:
            raise WeaveError(f"profile for {cid[:10]} is unreadable: {exc}") from exc

    # ---- pending merge -------------------------------------------------------------------
    def merge_head(self) -> str | None:
        path = self.dir / "MERGE_HEAD"
        return path.read_text().strip() if path.exists() else None

    def set_merge_head(self, cid: str | None, recipe: dict[str, Any] | None = None) -> None:
        path = self.dir / "MERGE_HEAD"
        recipe_path = self.dir / "MERGE_RECIPE"
        if cid is None:
            path.unlink(missing_ok=True)
            recipe_path.unlink(missing_ok=True)
        else:
            _atomic_write(path, f"{cid}\n".encode())
            if recipe is not None:
                _atomic_write(recipe_path, (json.dumps(recipe, indent=2, sort_keys=True) + "\n").encode())
            else:
                recipe_path.unlink(missing_ok=True)

    def merge_recipe(self) -> dict[str, Any] | None:
        path = self.dir / "MERGE_RECIPE"
        data: dict[str, Any] | None = json.loads(path.read_text()) if path.exists() else None
        return data

    # ---- revisions ----------------------------------------------------------------------
    def resolve(self, rev: str) -> str:
        """Resolve ``HEAD``, a branch, a (prefix of a) commit id, with optional ``~n`` / ``^``."""
        m = re.match(r"^(.*?)((?:~\d*|\^)*)$", rev)
        assert m is not None
        base, suffix = m.group(1), m.group(2)
        cid = self._resolve_base(base)
        for step in re.findall(r"~\d*|\^", suffix):
            n = 1 if step in ("~", "^") else int(step[1:])
            for _ in range(n):
                parents = self.read_commit(cid).parent
                if not parents:
                    raise WeaveError(f"{rev}: walked past the root commit")
                cid = parents[0]
        return cid

    def _resolve_base(self, base: str) -> str:
        if base in ("HEAD", "@", ""):
            cid = self.head_commit()
            if cid is None:
                raise WeaveError("HEAD has no commits yet")
            return cid
        if (branch := self.branch_commit(base)) is not None:
            return branch
        if re.fullmatch(r"[0-9a-f]{4,64}", base):
            matches = [c for c in self.all_commits() if c.startswith(base)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise WeaveError(f"ambiguous revision {base!r}")
        raise WeaveError(f"unknown revision {base!r}")

    # ---- history ------------------------------------------------------------------------
    def first_parent_chain(self, cid: str) -> Iterator[str]:
        cur: str | None = cid
        while cur is not None:
            yield cur
            parents = self.read_commit(cur).parent
            cur = parents[0] if parents else None

    def ancestors(self, cid: str) -> set[str]:
        seen: set[str] = set()
        queue = deque([cid])
        while queue:
            c = queue.popleft()
            if c in seen:
                continue
            seen.add(c)
            queue.extend(self.read_commit(c).parent)
        return seen

    def merge_base(self, a: str, b: str) -> str | None:
        """The nearest common ancestor of ``a`` and ``b`` (BFS order from ``b``), or None."""
        anc_a = self.ancestors(a)
        queue = deque([b])
        seen: set[str] = set()
        while queue:
            c = queue.popleft()
            if c in anc_a:
                return c
            if c in seen:
                continue
            seen.add(c)
            queue.extend(self.read_commit(c).parent)
        return None
