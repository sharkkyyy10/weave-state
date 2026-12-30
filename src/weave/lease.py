"""Subspace leases: coordination for teams training adapters in parallel.

``weave lease <branch> --rank r`` reserves, for every adapter-target layer, an orthonormal block
of input directions for that branch's LoRA ``A`` matrices. Blocks are disjoint by construction:
each new block is Gram-Schmidt orthogonalised against every block already leased in that layer.
Training with :class:`weave.constraint.LeaseConstraint` keeps ``A`` inside its block, so two
leased branches produce deltas whose input (row) spaces are orthogonal and whose overlap
``omega = min(omega_out, omega_in)`` is zero.

Directions are seeded random by default. When a team supplies activation samples (the inputs
each branch's data sends into each layer), a block is chosen OSRM-style instead: the directions
that carry the most of this branch's activation energy relative to the other branches'.

The registry lives in ``.weave/leases.json``; each branch's bases are stored explicitly in
``.weave/leases/<branch>.safetensors`` so a lease never changes once granted.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from weave.rng import torch_generator

DTYPE = torch.float64
TOL = 1e-10
RIDGE = 1e-2


class LeaseError(ValueError):
    """Raised for impossible or conflicting lease requests."""


def gram_schmidt(vectors: torch.Tensor, against: torch.Tensor | None = None) -> torch.Tensor:
    """Orthonormalise the columns of ``vectors`` (modified Gram-Schmidt, applied twice), after
    removing ``span(against)``. Columns that become numerically zero are dropped."""
    v = vectors.to(DTYPE).clone()
    basis: list[torch.Tensor] = []
    fixed = against.to(DTYPE) if against is not None and against.numel() else None
    for j in range(v.shape[1]):
        x = v[:, j]
        norm0 = float(x.norm())
        for _ in range(2):  # re-orthogonalisation keeps the error near machine precision
            if fixed is not None:
                x = x - fixed @ (fixed.T @ x)
            for q in basis:
                x = x - q * (q @ x)
        n = float(x.norm())
        if norm0 > 0 and n > 1e-8 * norm0:
            basis.append(x / n)
    if not basis:
        return torch.zeros(v.shape[0], 0, dtype=DTYPE)
    return torch.stack(basis, 1)


def second_moment(x: torch.Tensor) -> torch.Tensor:
    x = x.to(DTYPE)
    return x.T @ x / max(1, x.shape[0])


def data_directions(
    own: torch.Tensor, others: list[torch.Tensor], k: int, taken: torch.Tensor | None
) -> torch.Tensor:
    """Top-``k`` directions maximising ``v' S_own v / v' (S_other + eps I) v`` inside the
    orthogonal complement of ``taken``. ``own``/``others`` are ``(n, dim)`` activation samples."""
    s_own = second_moment(own)
    dim = s_own.shape[0]
    s_other = sum((second_moment(o) for o in others), torch.zeros(dim, dim, dtype=DTYPE))
    eye = torch.eye(dim, dtype=DTYPE)
    if taken is not None and taken.numel():
        w, vecs_p = torch.linalg.eigh(eye - taken @ taken.T)
        free = vecs_p[:, w > 0.5]  # orthonormal basis of the free complement
    else:
        free = eye
    a = free.T @ s_own @ free
    b = free.T @ s_other @ free
    # Regularise on the scale of this branch's own energy: directions where the others are
    # merely "a bit quieter than noise" must not win over directions that carry this task.
    scale = float(torch.trace(a)) / max(1, a.shape[0])
    b = b + (RIDGE * scale if scale > 0 else 1.0) * torch.eye(b.shape[0], dtype=DTYPE)
    chol = torch.linalg.cholesky(b)
    inv = torch.linalg.inv(chol)
    m = inv @ a @ inv.T
    _, vecs = torch.linalg.eigh((m + m.T) / 2)
    gen = inv.T @ vecs[:, -k:].flip(1)  # generalised eigenvectors, best first
    return gram_schmidt(free @ gen, taken)


@dataclass
class LeaseRegistry:
    """The lease file of one repository."""

    root: Path
    seed: int = 0
    dims: dict[str, int] = field(default_factory=dict)
    leases: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ---- persistence ----------------------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.root / "leases.json"

    def basis_path(self, branch: str) -> Path:
        from weave.store import ref_name_problem

        problem = ref_name_problem(branch)
        if problem is not None:
            raise LeaseError(f"invalid branch name {branch!r}: {problem}")
        folder = (self.root / "leases").resolve()
        path = (folder / f"{branch.replace('/', '__')}.safetensors").resolve()
        if path.parent != folder:  # defence in depth: never write outside .weave/leases
            raise LeaseError(f"branch name {branch!r} escapes the lease folder")
        return path

    @staticmethod
    def load(weave_dir: str | Path, seed: int = 0) -> LeaseRegistry:
        root = Path(weave_dir)
        path = root / "leases.json"
        if not path.exists():
            return LeaseRegistry(root=root, seed=seed)
        data = json.loads(path.read_text())
        return LeaseRegistry(
            root=root, seed=int(data["seed"]), dims=dict(data["layers"]), leases=dict(data["leases"])
        )

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "seed": self.seed, "layers": self.dims, "leases": self.leases}
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

    # ---- queries ----------------------------------------------------------------------------
    def basis(self, branch: str) -> dict[str, torch.Tensor]:
        if branch not in self.leases:
            raise LeaseError(f"branch {branch!r} holds no lease")
        tensors = load_file(str(self.basis_path(branch)))
        return {k: v.to(DTYPE) for k, v in tensors.items()}

    def taken(self, layer: str, exclude: str | None = None) -> torch.Tensor | None:
        blocks = [
            self.basis(b)[layer] for b in sorted(self.leases) if b != exclude and layer in self.basis(b)
        ]
        return torch.cat(blocks, 1) if blocks else None

    def used(self, layer: str) -> int:
        return sum(int(info["layers"].get(layer, 0)) for info in self.leases.values())

    # ---- granting ---------------------------------------------------------------------------
    def lease(
        self,
        branch: str,
        rank: int,
        layers: Mapping[str, int],
        samples: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Reserve ``rank`` input directions per layer for ``branch``.

        ``layers`` maps layer name to input width. ``samples`` optionally maps branch name to
        ``{layer: (n, dim) activations}``; when it contains ``branch``, the block is data-driven
        (other branches' samples are what the block avoids).
        """
        if rank < 1:
            raise LeaseError("rank must be at least 1")
        self.basis_path(branch)  # validates the name before anything is computed
        if branch in self.leases:
            raise LeaseError(f"branch {branch!r} already holds a lease (release it first)")
        for name, dim in layers.items():
            if self.dims.setdefault(name, int(dim)) != int(dim):
                raise LeaseError(f"layer {name!r} has width {dim}, registry says {self.dims[name]}")
            if self.used(name) + rank > dim:
                raise LeaseError(
                    f"layer {name!r}: {self.used(name)} of {dim} directions leased, cannot add {rank}"
                )
        own = samples.get(branch) if samples is not None else None
        bases: dict[str, torch.Tensor] = {}
        for name in sorted(layers):
            dim = int(layers[name])
            taken = self.taken(name)
            if own is not None and name in own:
                assert samples is not None
                others = [s[name] for b, s in samples.items() if b != branch and name in s]
                q = data_directions(own[name], others, rank, taken)
            else:
                g = torch_generator(self.seed, "lease", name, branch)
                q = gram_schmidt(torch.randn(dim, rank + 4, generator=g, dtype=DTYPE), taken)[:, :rank]
            if q.shape[1] < rank:
                raise LeaseError(f"layer {name!r}: could only find {q.shape[1]} free directions")
            bases[name] = q.contiguous()
        self.basis_path(branch).parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in bases.items()}, str(self.basis_path(branch)))
        self.leases[branch] = {
            "rank": rank,
            "order": len(self.leases),
            "data_driven": own is not None,
            "layers": {name: rank for name in bases},
        }
        self.save()
        return bases

    def release(self, branch: str) -> None:
        if branch not in self.leases:
            raise LeaseError(f"branch {branch!r} holds no lease")
        del self.leases[branch]
        self.basis_path(branch).unlink(missing_ok=True)
        self.save()


def max_cross_gram(bases: Mapping[str, Mapping[str, torch.Tensor]]) -> float:
    """Largest ``|B_i^T B_j|`` entry over all branch pairs and shared layers (0 = disjoint)."""
    names = sorted(bases)
    worst = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for layer in bases[a].keys() & bases[b].keys():
                worst = max(worst, float((bases[a][layer].T @ bases[b][layer]).abs().max()))
    return worst
