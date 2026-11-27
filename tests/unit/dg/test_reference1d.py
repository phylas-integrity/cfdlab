"""Unit tests for cfdlab.dg.reference1d.ReferenceInterval (nodal DG on GLL nodes; Hesthaven and Warburton 2008)."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import legendre as npleg

from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.sem.gll import gll_differentiation_matrix, gll_nodes_weights
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

ORDERS = [1, 2, 3, 4, 5, 6, 7, 8]


def _lagrange_mass(r):
    """Exact Lagrange mass matrix int_{-1}^{1} l_i l_j by the (p + 1)-point Gauss-Legendre rule (degree 2p + 1)."""
    n = r.size
    xq, wq = npleg.leggauss(n)
    lag = np.ones((n, xq.size))
    for i in range(n):
        for j in range(n):
            if i != j:
                lag[i] *= (xq - r[j]) / (r[i] - r[j])
    return (lag * wq) @ lag.T, np.abs(lag) * np.sqrt(wq)


def test_hand_values_p1_p2():
    """Hand values of the reference matrices for p = 1 and p = 2.

    p = 1: V = [[1, -sqrt 3], [1, sqrt 3]] / sqrt 2, Dr = [[-1, 1], [-1, 1]] / 2, M = [[2, 1], [1, 2]] / 3;
    p = 2: M = [[4, 2, -1], [2, 16, 2], [-1, 2, 4]] / 15 and mean weights (1, 4, 1) / 6 (Simpson).
    """
    ref = ReferenceInterval(1)
    s = 1.0 / np.sqrt(2.0)
    t = np.sqrt(1.5)
    assert bool(jnp.array_equal(ref.r, jnp.asarray([-1.0, 1.0])))
    assert_array_roundoff(ref.V, np.array([[s, -t], [s, t]]), n_ops=4, dtype="float64", label="ref1d.V.p1")
    assert_array_roundoff(ref.Dr, np.array([[-0.5, 0.5], [-0.5, 0.5]]), n_ops=16, dtype="float64", label="ref1d.Dr.p1")
    assert_array_roundoff(ref.M, np.array([[2, 1], [1, 2]]) / 3.0, n_ops=16, dtype="float64", label="ref1d.M.p1")
    assert_array_roundoff(ref.mean_weights, [0.5, 0.5], n_ops=16, dtype="float64", label="ref1d.w.p1")
    ref2 = ReferenceInterval(2)
    m2 = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 15.0
    assert_array_roundoff(ref2.M, m2, n_ops=27, dtype="float64", label="ref1d.M.p2")
    assert_array_roundoff(ref2.mean_weights, np.array([1, 4, 1]) / 6.0, n_ops=27, dtype="float64", label="ref1d.w.p2")


@pytest.mark.parametrize("p", ORDERS)
def test_shapes_and_nodes(p):
    """Fields have the contract shapes; r are the Phase 06 GLL nodes (bitwise); V_ij = sqrt((2j+1)/2) P_j(r_i)."""
    ref = ReferenceInterval(p)
    n = p + 1
    assert ref.order == p
    assert ref.r.shape == (n,)
    for a in (ref.V, ref.Dr, ref.M, ref.Minv):
        assert a.shape == (n, n)
        assert a.dtype == jnp.zeros(1).dtype
    assert ref.mean_weights.shape == (n,)
    assert bool(jnp.array_equal(ref.r, gll_nodes_weights(p)[0]))
    r = np.asarray(ref.r)
    want = np.stack([np.sqrt((2 * j + 1) / 2) * npleg.legval(r, np.eye(n)[j]) for j in range(n)], axis=1)
    assert_array_roundoff(ref.V, want, n_ops=4 * n, dtype="float64", label=f"ref1d.V.p{p}")


@pytest.mark.parametrize("p", ORDERS)
def test_mass_matrix_is_exact_lagrange_mass(p):
    """The mass matrix M = (V V^T)^{-1} is the exact Lagrange mass matrix (orthonormal Legendre columns of V).

    M equals int l_i l_j; M Minv = I; the mean weights are the GLL weights / 2 and sum to 1 (int l_i is integrated
    exactly by GLL).
    """
    ref = ReferenceInterval(p)
    n = p + 1
    want, _ = _lagrange_mass(np.asarray(ref.r))
    cond = float(np.linalg.cond(np.asarray(ref.V))) ** 2
    assert_roundoff(
        float(np.max(np.abs(np.asarray(ref.M) - want))),
        scale=cond * float(np.max(np.abs(want))),
        n_ops=2 * n**2,
        dtype="float64",
        label=f"ref1d.M.p{p}",
    )
    eye = np.asarray(ref.M) @ np.asarray(ref.Minv)
    scale = float(np.max(np.abs(np.asarray(ref.M)) @ np.abs(np.asarray(ref.Minv))))
    assert_roundoff(
        float(np.max(np.abs(eye - np.eye(n)))),
        scale=cond * scale,
        n_ops=2 * n**2,
        dtype="float64",
        label=f"ref1d.MMinv.p{p}",
    )
    w = np.asarray(gll_nodes_weights(p)[1])
    assert_roundoff(
        float(np.max(np.abs(np.asarray(ref.mean_weights) - w / 2))),
        scale=cond,
        n_ops=2 * n**2,
        dtype="float64",
        label=f"ref1d.mean_w.p{p}",
    )
    assert_roundoff(
        float(jnp.sum(ref.mean_weights)) - 1.0,
        scale=cond,
        n_ops=2 * n**2,
        dtype="float64",
        label=f"ref1d.mean_w_sum.p{p}",
    )


@pytest.mark.parametrize("p", ORDERS)
def test_differentiation_exact_on_polynomials(p):
    """The nodal derivative Dr = Vr V^{-1} is exact on P_p (nodal interpolation reproduces P_p).

    Dr differentiates every monomial r^k, k <= p, and equals the Phase 06 GLL collocation matrix (the same
    operator; Hesthaven and Warburton 2008, ch. 3).
    """
    ref = ReferenceInterval(p)
    r = np.asarray(ref.r)
    dr = np.asarray(ref.Dr)
    cond = float(np.linalg.cond(np.asarray(ref.V)))
    for k in range(p + 1):
        got = dr @ r**k
        want = k * r ** max(k - 1, 0) if k else np.zeros_like(r)
        scale = float(np.max(np.abs(dr) @ np.abs(r**k))) * cond
        assert_roundoff(
            float(np.max(np.abs(got - want))),
            scale=scale,
            n_ops=4 * (p + 1),
            dtype="float64",
            label=f"ref1d.Dr_exact.p{p}.k{k}",
        )
    d06 = np.asarray(gll_differentiation_matrix(p))
    assert_roundoff(
        float(np.max(np.abs(dr - d06))),
        scale=cond * float(np.max(np.abs(d06))),
        n_ops=4 * (p + 1),
        dtype="float64",
        label=f"ref1d.Dr_gll.p{p}",
    )


@pytest.mark.parametrize("p", ORDERS)
def test_summation_by_parts(p):
    """Summation by parts: M Dr + (M Dr)^T = diag(-1, 0, ..., 0, 1) (Hesthaven and Warburton 2008, ch. 3).

    This discrete integration by parts is the identity behind the DG energy and conservation laws of P07-C07.
    """
    ref = ReferenceInterval(p)
    s = np.asarray(ref.M) @ np.asarray(ref.Dr)
    b = np.zeros((p + 1, p + 1))
    b[0, 0], b[-1, -1] = -1.0, 1.0
    scale = (
        float(np.max(np.abs(np.asarray(ref.M)) @ np.abs(np.asarray(ref.Dr))))
        * float(np.linalg.cond(np.asarray(ref.V))) ** 2
    )
    assert_roundoff(
        float(np.max(np.abs(s + s.T - b))), scale=scale, n_ops=4 * (p + 1), dtype="float64", label=f"ref1d.sbp.p{p}"
    )


def test_int_config_accepted():
    """An integer-valued order passes and is stored as int (no float configuration on the reference element)."""
    ref = ReferenceInterval(np.int64(3).item())
    assert ref.order == 3
    assert isinstance(ref.order, int)


def test_invalid_config_raises():
    """Value order < 1 raises ValueError naming the field (contract section 2.2 table)."""
    with pytest.raises(ValueError, match="order"):
        ReferenceInterval(0)
