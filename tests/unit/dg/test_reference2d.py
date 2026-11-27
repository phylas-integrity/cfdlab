"""Unit tests for cfdlab.dg.reference2d (warp-and-blend nodes, Dubiner basis, ReferenceTriangle; HW 2008 ch. 6)."""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.dg.reference2d import ReferenceTriangle, dubiner_vandermonde, warp_blend_nodes
from cfdlab.fem.quadrature import triangle_rule
from cfdlab.sem.gll import gll_nodes_weights
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

ORDERS = [1, 2, 3, 4, 5, 6, 7, 8]
# Vertices of the reference triangle; face f runs counterclockwise from vertex f to vertex f + 1.
_VERTS = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
_COND_BOUND = 20.0  # cond(V) < 20 for p <= 8 (test_vandermonde_condition)


def _rule(n):
    """Return the conical rule mapped to the (-1,-1), (1,-1), (-1,1) triangle: r = 2 xi - 1, weights times 4."""
    q = triangle_rule(n)
    x = 2.0 * np.asarray(q.points) - 1.0
    return x[:, 0], x[:, 1], 4.0 * np.asarray(q.weights)


def test_hand_values_p1_p2():
    """Hand values of the p = 1 and p = 2 reference triangles.

    p = 1: the nodes are the vertices, Dr rows (-1/2, 1/2, 0), Ds rows (-1/2, 0, 1/2), M = (area 2 / 12) times
    [[2,1,1],[1,2,1],[1,1,2]]; p = 2: vertices and edge midpoints (the warp vanishes because the 3-point GLL and
    equidistant sets coincide).
    """
    ref = ReferenceTriangle(1)
    assert bool(jnp.array_equal(ref.r, jnp.asarray([-1.0, 1.0, -1.0])))
    assert bool(jnp.array_equal(ref.s, jnp.asarray([-1.0, -1.0, 1.0])))
    assert bool(jnp.array_equal(ref.face_nodes, jnp.asarray([[0, 1], [1, 2], [2, 0]])))
    assert_array_roundoff(ref.Dr, np.tile([-0.5, 0.5, 0.0], (3, 1)), n_ops=27, dtype="float64", label="ref2d.Dr.p1")
    assert_array_roundoff(ref.Ds, np.tile([-0.5, 0.0, 0.5], (3, 1)), n_ops=27, dtype="float64", label="ref2d.Ds.p1")
    m = (np.ones((3, 3)) + np.eye(3)) / 6.0
    assert_array_roundoff(ref.M, m, n_ops=27, dtype="float64", label="ref2d.M.p1")
    r, s = warp_blend_nodes(2)
    assert_array_roundoff(r, [-1.0, 0.0, 1.0, -1.0, 0.0, -1.0], n_ops=16, dtype="float64", label="ref2d.r.p2")
    assert_array_roundoff(s, [-1.0, -1.0, -1.0, 0.0, 0.0, 1.0], n_ops=16, dtype="float64", label="ref2d.s.p2")


@pytest.mark.parametrize("p", ORDERS)
def test_nodes_and_faces(p):
    """Warp and blend with alpha = 0 puts the Phase 06 GLL points on every edge (Warburton 2006).

    There are (p+1)(p+2)/2 nodes in the closed triangle; face f carries p + 1 nodes at the GLL points of its
    parameter, listed counterclockwise from vertex f to vertex f + 1.
    """
    ref = ReferenceTriangle(p)
    n_p = (p + 1) * (p + 2) // 2
    r, s = np.asarray(ref.r), np.asarray(ref.s)
    assert r.shape == (n_p,)
    assert ref.face_nodes.shape == (3, p + 1)
    assert ref.lift.shape == (n_p, 3 * (p + 1))
    eps = 1e-15
    assert bool(np.all(r >= -1.0 - eps) and np.all(s >= -1.0 - eps) and np.all(r + s <= eps))
    gll = np.asarray(gll_nodes_weights(p)[0])
    for f in range(3):
        a, b = _VERTS[f], _VERTS[(f + 1) % 3]
        idx = np.asarray(ref.face_nodes[f])
        pts = np.stack([r[idx], s[idx]], axis=1)
        want = a + 0.5 * (gll[:, None] + 1.0) * (b - a)
        assert_array_roundoff(pts, want, n_ops=16 * (p + 1), dtype="float64", label=f"ref2d.face_gll.p{p}.f{f}")
    assert np.unique(np.asarray(ref.face_nodes)).size == 3 * p


@pytest.mark.parametrize("p", ORDERS)
def test_dubiner_orthonormal(p):
    """The Dubiner basis is orthonormal on the reference triangle (Hesthaven and Warburton 2008, section 6.1).

    Vq^T W Vq = I with the conical rule n = p + 1 (exact to degree 2p + 1).
    """
    rq, sq, wq = _rule(p + 1)
    v, vr, vs = (np.asarray(a) for a in dubiner_vandermonde(p, jnp.asarray(rq), jnp.asarray(sq)))
    n_p = (p + 1) * (p + 2) // 2
    assert v.shape == (rq.size, n_p)
    assert vr.shape == (rq.size, n_p)
    assert vs.shape == (rq.size, n_p)
    gram = (v * wq[:, None]).T @ v
    scale = float(np.max((np.abs(v) * wq[:, None]).T @ np.abs(v)))
    assert_roundoff(
        float(np.max(np.abs(gram - np.eye(n_p)))),
        scale=scale,
        n_ops=4 * rq.size,
        dtype="float64",
        label=f"ref2d.ortho.p{p}",
    )


@pytest.mark.parametrize("p", ORDERS)
def test_derivatives_exact_on_polynomials(p):
    """Dr = Vr V^{-1} and Ds = Vs V^{-1} are exact on P_p (nodal interpolation reproduces P_p).

    Every monomial r^a s^b with a + b <= p is differentiated exactly at the nodes; this checks Vr and Vs through
    the chain rule in the collapsed coordinates (a, b).
    """
    ref = ReferenceTriangle(p)
    r, s = np.asarray(ref.r), np.asarray(ref.s)
    dr, ds = np.asarray(ref.Dr), np.asarray(ref.Ds)
    for a in range(p + 1):
        for b in range(p + 1 - a):
            u = r**a * s**b
            want_r = a * r ** max(a - 1, 0) * s**b
            want_s = b * r**a * s ** max(b - 1, 0)
            for d, want, tag in ((dr, want_r, "r"), (ds, want_s, "s")):
                defect = float(np.max(np.abs(d @ u - want)))
                scale = _COND_BOUND * float(np.max(np.abs(d) @ np.abs(u)))
                assert_roundoff(defect, scale=scale, n_ops=4 * r.size, dtype="float64", label=f"ref2d.D{tag}.p{p}")


@pytest.mark.parametrize("p", ORDERS)
def test_mass_and_lift(p):
    """M is the exact Lagrange mass matrix and lift = M^{-1} E with the 1D GLL face mass (HW 2008, section 6.2).

    M equals sum_q w_q l_i l_j with l = Vq V^{-1}; M lift equals E built from ReferenceInterval(p).M; and
    1^T M lift equals, per face, the 1D GLL weights (the conservation identity 1^T M M^{-1} E = 1^T E).
    """
    ref = ReferenceTriangle(p)
    v = np.asarray(dubiner_vandermonde(p, ref.r, ref.s)[0])
    rq, sq, wq = _rule(p + 1)
    lq = np.asarray(dubiner_vandermonde(p, jnp.asarray(rq), jnp.asarray(sq))[0]) @ np.linalg.inv(v)
    m_exact = (lq * wq[:, None]).T @ lq
    cond2 = float(np.linalg.cond(v)) ** 2
    scale = cond2 * float(np.max((np.abs(lq) * wq[:, None]).T @ np.abs(lq)))
    mm, lift = np.asarray(ref.M), np.asarray(ref.lift)
    n_p = mm.shape[0]
    assert_roundoff(
        float(np.max(np.abs(mm - m_exact))), scale=scale, n_ops=4 * rq.size, dtype="float64", label=f"ref2d.M.p{p}"
    )
    e = np.zeros((n_p, 3 * (p + 1)))
    m1 = np.asarray(ReferenceInterval(p).M)
    for f in range(3):
        e[np.ix_(np.asarray(ref.face_nodes[f]), np.arange(f * (p + 1), (f + 1) * (p + 1)))] = m1
    s_lift = float(np.max(np.abs(mm) @ np.abs(lift)))
    assert_roundoff(
        float(np.max(np.abs(mm @ lift - e))),
        scale=cond2 * s_lift,
        n_ops=4 * n_p,
        dtype="float64",
        label=f"ref2d.lift.p{p}",
    )
    w = np.asarray(gll_nodes_weights(p)[1])
    got = np.ones(n_p) @ mm @ lift
    s_cons = float(np.max(np.ones(n_p) @ np.abs(mm) @ np.abs(lift)))
    assert_roundoff(
        float(np.max(np.abs(got - np.tile(w, 3)))),
        scale=cond2 * s_cons,
        n_ops=4 * n_p,
        dtype="float64",
        label=f"ref2d.lift_cons.p{p}",
    )


@pytest.mark.parametrize("p", ORDERS)
def test_vandermonde_condition(p):
    """The 2-norm cond(V) stays below 20 for p = 1..8 (section 9; measured 2.00 .. 13.97 with alpha = 0)."""
    r, s = warp_blend_nodes(p)
    cond = float(np.linalg.cond(np.asarray(dubiner_vandermonde(p, r, s)[0])))
    assert_positive([_COND_BOUND - cond], scale=_COND_BOUND, label=f"ref2d.cond.p{p}")


def test_int_config_accepted():
    """An integer-valued order is accepted and stored as int (no float configuration on the reference triangle)."""
    ref = ReferenceTriangle(np.int64(2).item())
    assert ref.order == 2
    assert isinstance(ref.order, int)
    assert warp_blend_nodes(2)[0].shape == (6,)


@pytest.mark.parametrize(("make", "order"), [(ReferenceTriangle, 0), (ReferenceTriangle, 9), (warp_blend_nodes, 0)])
def test_invalid_config_raises(make, order):
    """Values order < 1 and (ReferenceTriangle) order > 8 raise ValueError naming the field."""
    with pytest.raises(ValueError, match="order"):
        make(order)
