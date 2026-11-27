"""Subspace mathematics on low-rank weight deltas.

Deltas are kept in factored form ``dW = L @ R`` (``L: out x k``, ``R: k x in``). A thin SVD of a
factored delta costs two QR decompositions plus an SVD of a ``k x k`` core, so analysis stays
cheap even for 4096-wide layers. Sums and differences of factored deltas are concatenations,
so a three-way merge's side deltas (``ours - base``) stay factored too.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import torch

from weave.adapter import LoraLayer

DTYPE = torch.float64
RANK_TOL = 1e-10
DEFAULT_ENERGY = 0.95


@dataclass(frozen=True)
class Spectrum:
    """Thin SVD ``dW = U diag(S) V^T`` restricted to non-negligible singular values."""

    U: torch.Tensor
    S: torch.Tensor
    V: torch.Tensor

    @property
    def rank(self) -> int:
        return int(self.S.numel())

    @property
    def norm(self) -> float:
        return float(self.S.square().sum().sqrt())

    def energy_rank(self, energy: float = DEFAULT_ENERGY, cap: int | None = None) -> int:
        """Smallest k whose singular values cover ``energy`` of the squared Frobenius norm."""
        if self.rank == 0:
            return 0
        e = self.S.square()
        cum = torch.cumsum(e, 0) / e.sum()
        k = int(torch.searchsorted(cum, torch.tensor(energy, dtype=cum.dtype) - 1e-12).item()) + 1
        k = min(k, self.rank)
        return min(k, cap) if cap is not None else k

    def truncate(self, k: int) -> Spectrum:
        return Spectrum(self.U[:, :k], self.S[:k], self.V[:, :k])


@dataclass(frozen=True)
class Factored:
    """A weight delta in factored form ``L @ R``."""

    L: torch.Tensor
    R: torch.Tensor

    @staticmethod
    def from_layer(layer: LoraLayer) -> Factored:
        left, right = layer.scaled_factors(DTYPE)
        return Factored(left, right)

    @staticmethod
    def zeros(out_features: int, in_features: int) -> Factored:
        return Factored(torch.zeros(out_features, 0, dtype=DTYPE), torch.zeros(0, in_features, dtype=DTYPE))

    @staticmethod
    def from_dense(dense: torch.Tensor) -> Factored:
        """Exact factorisation of a dense matrix (via its SVD, dropping null directions)."""
        s = svd_dense(dense.to(DTYPE))
        return Factored(s.U * s.S, s.V.T.contiguous())

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.L.shape[0]), int(self.R.shape[1])

    def __add__(self, other: Factored) -> Factored:
        return Factored(torch.cat([self.L, other.L], 1), torch.cat([self.R, other.R], 0))

    def __sub__(self, other: Factored) -> Factored:
        return Factored(torch.cat([self.L, -other.L], 1), torch.cat([self.R, other.R], 0))

    def dense(self) -> torch.Tensor:
        return torch.matmul(self.L, self.R)

    @cached_property
    def spectrum(self) -> Spectrum:
        return svd_factored(self.L, self.R)

    @property
    def norm(self) -> float:
        return self.spectrum.norm


def _trim(u: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> Spectrum:
    if s.numel() == 0:
        return Spectrum(u[:, :0], s[:0], v[:, :0])
    keep = s > s[0] * RANK_TOL
    k = int(keep.sum())
    return Spectrum(u[:, :k].contiguous(), s[:k].contiguous(), v[:, :k].contiguous())


def svd_factored(left: torch.Tensor, right: torch.Tensor) -> Spectrum:
    """Thin SVD of ``left @ right`` without forming the product."""
    left, right = left.to(DTYPE), right.to(DTYPE)
    if left.shape[1] == 0:
        return Spectrum(left[:, :0], torch.zeros(0, dtype=DTYPE), right.T[:, :0])
    q1, r1 = torch.linalg.qr(left)
    q2, r2 = torch.linalg.qr(right.T)
    u, s, vh = torch.linalg.svd(r1 @ r2.T)
    return _trim(q1 @ u, s, q2 @ vh.T)


def svd_dense(dense: torch.Tensor) -> Spectrum:
    u, s, vh = torch.linalg.svd(dense.to(DTYPE), full_matrices=False)
    return _trim(u, s, vh.T)


def principal_cosines(ua: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
    """Cosines of the principal angles between span(ua) and span(ub), descending."""
    k = min(ua.shape[1], ub.shape[1])
    if k == 0:
        return torch.zeros(0, dtype=DTYPE)
    sv: torch.Tensor = torch.linalg.svdvals(torch.matmul(ua.T.to(DTYPE), ub.to(DTYPE)))
    return sv[:k].clamp(0.0, 1.0)


def overlap(ua: torch.Tensor, ub: torch.Tensor) -> float:
    """``omega = mean(cos^2 theta_i)`` over the min(k_a, k_b) principal angles (0 = orthogonal)."""
    c = principal_cosines(ua, ub)
    return float(c.square().mean()) if c.numel() else 0.0


def frobenius_inner(a: Factored, b: Factored) -> float:
    """``<L_a R_a, L_b R_b>_F`` computed on the factors."""
    if a.L.shape[1] == 0 or b.L.shape[1] == 0:
        return 0.0
    return float(((a.L.T @ b.L) * (a.R @ b.R.T)).sum())


def vec_cosine(a: Factored, b: Factored) -> float:
    na, nb = a.norm, b.norm
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, frobenius_inner(a, b) / (na * nb)))


@dataclass(frozen=True)
class SubspaceComparison:
    """How two deltas of the same layer relate."""

    omega: float
    omega_out: float
    omega_in: float
    cos_out: list[float]
    cos_in: list[float]
    vec_cos: float
    interference: float
    k_a: int
    k_b: int


def compare(a: Factored, b: Factored, energy: float = DEFAULT_ENERGY) -> SubspaceComparison:
    """Overlap of the energy-truncated column (output) and row (input) spaces.

    ``omega = min(omega_out, omega_in)``: two deltas only collide when they both read the same
    input directions and write the same output directions. ``interference`` additionally needs
    opposing signs: ``iota = omega * max(0, -cos(vec a, vec b)) * min(|a|,|b|) / max(|a|,|b|)``.
    """
    sa, sb = a.spectrum, b.spectrum
    cap = sa.rank + sb.rank
    ka, kb = sa.energy_rank(energy, cap), sb.energy_rank(energy, cap)
    ta, tb = sa.truncate(ka), sb.truncate(kb)
    c_out = principal_cosines(ta.U, tb.U)
    c_in = principal_cosines(ta.V, tb.V)
    w_out = float(c_out.square().mean()) if c_out.numel() else 0.0
    w_in = float(c_in.square().mean()) if c_in.numel() else 0.0
    omega = min(w_out, w_in)
    vc = vec_cosine(a, b)
    na, nb = sa.norm, sb.norm
    rel = min(na, nb) / max(na, nb) if max(na, nb) > 0 else 0.0
    iota = omega * max(0.0, -vc) * rel
    return SubspaceComparison(
        omega=omega,
        omega_out=w_out,
        omega_in=w_in,
        cos_out=[float(x) for x in c_out],
        cos_in=[float(x) for x in c_in],
        vec_cos=vc,
        interference=iota,
        k_a=ka,
        k_b=kb,
    )
