from __future__ import annotations

import math

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from weave import torch_generator
from weave.adapter import LoraLayer
from weave.subspace import Factored, compare, overlap, principal_cosines, svd_dense, svd_factored


def orthonormal(d: int, k: int, seed: int, label: str = "") -> torch.Tensor:
    g = torch_generator(seed, label)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return q


def test_factored_svd_matches_dense() -> None:
    g = torch_generator(0)
    left, right = (
        torch.randn(40, 6, generator=g, dtype=torch.float64),
        torch.randn(6, 30, generator=g, dtype=torch.float64),
    )
    f, d = svd_factored(left, right), svd_dense(left @ right)
    assert f.rank == d.rank == 6
    assert torch.allclose(f.S, d.S, atol=1e-10)
    assert torch.allclose((f.U * f.S) @ f.V.T, left @ right, atol=1e-10)


def test_identical_deltas_give_overlap_one() -> None:
    g = torch_generator(1)
    layer = LoraLayer(A=torch.randn(8, 64, generator=g), B=torch.randn(48, 8, generator=g), alpha=16.0)
    f = Factored.from_layer(layer)
    c = compare(f, f)
    assert math.isclose(c.omega, 1.0, abs_tol=1e-9)
    assert math.isclose(c.vec_cos, 1.0, abs_tol=1e-9)
    assert c.interference == 0.0


def test_constructed_orthogonal_deltas_give_tiny_overlap() -> None:
    q_out = orthonormal(64, 16, 2, "out")
    q_in = orthonormal(48, 16, 2, "in")
    a = Factored(q_out[:, :8], q_in[:, :8].T)
    b = Factored(q_out[:, 8:], q_in[:, 8:].T)
    c = compare(a, b)
    assert c.omega < 1e-6
    assert c.omega_out < 1e-6 and c.omega_in < 1e-6


def test_opposed_deltas_interfere() -> None:
    q_out, q_in = orthonormal(32, 4, 3, "o"), orthonormal(32, 4, 3, "i")
    a = Factored(q_out, q_in.T)
    b = Factored(-0.5 * q_out, q_in.T)
    c = compare(a, b)
    assert math.isclose(c.omega, 1.0, abs_tol=1e-9)
    assert math.isclose(c.vec_cos, -1.0, abs_tol=1e-9)
    assert math.isclose(c.interference, 0.5, abs_tol=1e-9)  # omega * 1 * (0.5 / 1)


def test_overlap_needs_both_read_and_write_spaces() -> None:
    # Same output directions, disjoint input directions: writes collide, reads do not.
    q_out, q_in = orthonormal(32, 4, 4, "o"), orthonormal(32, 8, 4, "i")
    c = compare(Factored(q_out, q_in[:, :4].T), Factored(q_out, q_in[:, 4:].T))
    assert c.omega_out > 0.99 and c.omega_in < 1e-9 and c.omega < 1e-9


@settings(max_examples=25, deadline=None)
@given(d=st.integers(256, 1024), k=st.integers(8, 32), seed=st.integers(0, 2**31))
def test_random_high_dimensional_deltas_overlap_k_over_d(d: int, k: int, seed: int) -> None:
    a = Factored(orthonormal(d, k, seed, "ao"), orthonormal(d, k, seed, "ai").T)
    b = Factored(orthonormal(d, k, seed, "bo"), orthonormal(d, k, seed, "bi").T)
    omega = compare(a, b).omega
    # omega = |Ua^T Ub|_F^2 / k has mean k/d and standard deviation about sqrt(2)/d.
    assert abs(omega - k / d) < 6 * math.sqrt(2) / d


def test_principal_cosines_and_overlap_edge_cases() -> None:
    u = orthonormal(10, 3, 5)
    assert torch.allclose(principal_cosines(u, u), torch.ones(3, dtype=torch.float64))
    assert overlap(u[:, :0], u) == 0.0
    z = Factored.zeros(5, 4)
    assert z.norm == 0.0 and z.spectrum.rank == 0


def test_energy_rank() -> None:
    s = svd_dense(torch.diag(torch.tensor([3.0, 2.0, 1.0, 0.1], dtype=torch.float64)))
    # energies 9, 4, 1, 0.01 of 14.01: two values cover 92.8%, three cover 99.9%.
    assert s.energy_rank(0.95) == 3
    assert s.energy_rank(0.9) == 2
    assert s.energy_rank(0.95, cap=2) == 2
