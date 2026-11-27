"""Unit tests for cfdlab.dg.operators: nodal DG strong-form operators in 1D and 2D (contract section 3.14).

Hesthaven and Warburton 2008, eqs. 3.5 and 6.4. The D4 checklist: hand values (p = 1, K = 2 upwind and central
by hand; exactness of the volume term on linear data away from the periodic seam), free stream, elementwise
conservation, the semi-discrete energy identity (Hesthaven and Warburton 2008, section 4.2), dtypes, jit, vmap,
check_grads, retracing and the int-config rule. The operators have no ValueError rule (section 2.2 table).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit


def _smooth1d(x):
    return 0.5 + jnp.sin(2.0 * jnp.pi * x) + 0.3 * jnp.cos(4.0 * jnp.pi * x + 0.7)


def _smooth2d(x):
    xx, yy = x[..., 0], x[..., 1]
    return 0.5 + jnp.sin(2 * jnp.pi * xx) * jnp.cos(2 * jnp.pi * yy) + 0.3 * jnp.sin(2 * jnp.pi * (xx + 2 * yy) + 0.4)


def _noisy(u, seed=0):
    rng = np.random.default_rng(seed)
    return u + 0.1 * jnp.asarray(rng.standard_normal(u.shape))


def _op1d(flux, k=16, p=3, law=None):
    return DGOperator1D(DGMesh1D(k, p, 0.0, 1.0), LinearAdvection(1.0) if law is None else law, flux)


def _state1d(op, fn=_smooth1d):
    return fn(op.mesh.coordinates("dof"))  # (K, p + 1, 1)


def _op2d(theta, n=4, p=2, beta=(1.0, 0.5)):
    return DGAdvectionOperator2D(DGTriangleMesh((n, n), p, (0.0, 0.0), (1.0, 1.0)), beta, theta)


def _state2d(op, fn=_smooth2d):
    return fn(op.mesh.coordinates("dof"))[..., None]  # (K, np, 1)


def _rowsum(a):
    return float(np.max(np.sum(np.abs(np.asarray(a)), axis=1)))


def _rhs_scale(op, s):
    """Return the summed magnitude of the cancelling terms of rhs: volume term plus both lifted face terms."""
    if isinstance(op, DGOperator1D):
        ref = op.mesh.reference
        fmax = float(jnp.max(jnp.abs(op.law.flux(s)))) + float(jnp.max(jnp.abs(s)))
        return 2.0 / op.mesh.h() * (_rowsum(ref.Dr) + 2.0 * float(jnp.max(jnp.abs(ref.Minv)))) * 2.0 * fmax
    geo, ref = op.mesh.geometric, op.mesh.reference
    metric = max(float(jnp.max(jnp.abs(geo[k]))) for k in ("rx", "sx", "ry", "sy"))
    bsum = abs(op.beta[0]) + abs(op.beta[1])
    umax = float(jnp.max(jnp.abs(s)))
    vol = bsum * 2.0 * metric * max(_rowsum(ref.Dr), _rowsum(ref.Ds)) * umax
    return vol + _rowsum(ref.lift) * float(jnp.max(geo["Fscale"])) * 2.0 * bsum * umax


@pytest.mark.parametrize(
    ("flux", "want"),
    [(Rusanov(), [[-2.0, -2.0], [8.0, -4.0]]), (CentralFlux(), [[-4.0, 2.0], [4.0, -2.0]])],
    ids=["upwind", "central"],
)
def test_hand_value_1d(flux, want):
    """Hand value (HW eq. 3.5), p = 1, K = 2 on [0, 1), a = 1, u = (0, 1 | 0, 0).

    h = 1/2, Dr = [[-1/2, 1/2], [-1/2, 1/2]], M^-1 = [[2, -1], [-1, 2]]. Upwind: F_{1/2} = 1, F_0 = 0, so element 0
    is -(2/h) Dr u = (-2, -2) and element 1 gets (2/h) M^-1 e_0 = (8, -4). Central: F_{1/2} = 1/2, element 0 is
    (-2, -2) + 4 (1/2) (-1, 2) = (-4, 2) and element 1 is 4 (1/2) (2, -1) = (4, -2).
    """
    op = DGOperator1D(DGMesh1D(2, 1, 0.0, 1.0), LinearAdvection(1.0), flux)
    s = jnp.asarray([[[0.0], [1.0]], [[0.0], [0.0]]])
    assert_array_roundoff(op.rhs(s)[..., 0], np.asarray(want), n_ops=16, dtype="float64", label="dg1d.hand")
    f_right = 1.0 if isinstance(flux, Rusanov) else 0.5
    assert_array_roundoff(op.face_fluxes(s)[:, 0], np.array([f_right, 0.0]), n_ops=4, dtype="float64", label="dg1d.F")


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_linear_data_away_from_seam_1d(p):
    """Volume term exact on polynomials: u = x has no interior jumps, so rhs = -a u' = -a on elements 1..K-2.

    Scale: the summed magnitudes of the volume and lifted face terms (section 2.2 rule).
    """
    op = _op1d(Rusanov(), k=6, p=p, law=LinearAdvection(-0.8))
    s = op.mesh.coordinates("dof")
    got = op.rhs(s)[1:-1]
    assert_roundoff(
        float(jnp.max(jnp.abs(got - 0.8))),
        scale=_rhs_scale(op, s),
        n_ops=4 * (p + 1),
        dtype="float64",
        label=f"dg1d.linear.{p}",
    )


@pytest.mark.parametrize("p", [1, 2, 3])
def test_linear_data_away_from_seam_2d(p):
    """2D volume term (HW eq. 6.4): u = 0.3 + 1.7 x - 0.9 y gives rhs = -beta . grad u = -1.25 off the seam."""
    op = _op2d(1.0, n=4, p=p)
    s = _state2d(op, lambda x: 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1])
    verts = op.mesh.coordinates("dof")[:, op.mesh.reference.face_nodes[:, 0]]
    inner = np.asarray(jnp.all((verts > 0.1) & (verts < 0.9), axis=(1, 2)))
    assert int(inner.sum()) == 8
    got = op.rhs(s)[inner]
    n_ops = 6 * s.shape[1]
    assert_roundoff(
        float(jnp.max(jnp.abs(got + 1.25))),
        scale=_rhs_scale(op, s),
        n_ops=n_ops,
        dtype="float64",
        label=f"dg2d.linear.{p}",
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: _op1d(Rusanov()),
        lambda: _op1d(CentralFlux()),
        lambda: _op1d(Rusanov(), law=Burgers()),
        lambda: _op1d(HLLC(), p=2, law=Euler1D(1.4)),
        lambda: _op2d(1.0),
        lambda: _op2d(0.0, p=3),
    ],
    ids=["adv-upwind", "adv-central", "burgers", "euler-hllc", "2d-upwind", "2d-central"],
)
def test_free_stream(make):
    """Free-stream preservation: a constant state is a steady state (consistency, F(u, u) = f(u), Dr 1 = 0)."""
    op = make()
    if isinstance(op, DGOperator1D):
        k, n_p = op.mesh.cells.shape
        const = jnp.asarray([1.2, 0.3, 2.5])[: op.law.ncomp]
        s = jnp.broadcast_to(const, (k, n_p, op.law.ncomp))
    else:
        s = jnp.full((*op.mesh.cells.shape, 1), 1.2)
    out = op.rhs(s)
    assert out.shape == s.shape
    assert_roundoff(
        float(jnp.max(jnp.abs(out))),
        scale=_rhs_scale(op, s),
        n_ops=4 * s.shape[1] ** 2,
        dtype="float64",
        label="dg.free_stream",
    )


def _faces2d(op, s):
    """Interior / exterior face traces (K, 3, nfp), beta . n (K, 3), sJ (K, 3) and the 1D GLL face mass."""
    u = s[..., 0]
    um = u[:, op.mesh.reference.face_nodes]
    up = u.reshape(-1)[op.mesh.neighbor_nodes]
    geo = op.mesh.geometric
    bn = op.beta[0] * geo["nx"] + op.beta[1] * geo["ny"]
    return um, up, bn, geo["sJ"], ReferenceInterval(op.mesh.reference.order).M


@pytest.mark.parametrize(
    "make",
    [
        lambda: _op1d(Rusanov(), p=1),
        lambda: _op1d(CentralFlux(), p=4),
        lambda: _op1d(Rusanov(), p=2, law=Burgers()),
        lambda: _op1d(HLLC(), p=2, law=Euler1D(1.4)),
    ],
    ids=["adv-upwind-p1", "adv-central-p4", "burgers-p2", "euler-hllc-p2"],
)
def test_elementwise_conservation_1d(make):
    """Elementwise conservation (HW section 3.5): (h/2) w . du_K = -(F_{K+1/2} - F_{K-1/2}), w^T Dr = e_p - e_0."""
    op = make()
    x = op.mesh.coordinates("dof")
    if op.law.ncomp == 3:
        rho, v, pr = 1 + 0.2 * jnp.sin(2 * jnp.pi * x), 0.5 + 0.1 * jnp.cos(2 * jnp.pi * x), 1 + 0.1 * x
        s = op.law.from_primitive(jnp.concatenate([rho, v, pr], axis=-1))
    else:
        s = _noisy(1.0 + 0.2 * jnp.sin(2 * jnp.pi * x))
    du = op.rhs(s)
    f_r = op.face_fluxes(s)
    f_l = jnp.roll(f_r, 1, axis=0)
    w = 0.5 * op.mesh.h() * jnp.sum(op.mesh.reference.M, axis=1)
    lhs = jnp.einsum("j,kjc->kc", w, du)
    scale = jnp.einsum("j,kjc->kc", w, jnp.abs(du)) + jnp.abs(f_r) + jnp.abs(f_l)
    ratio = jnp.abs(lhs + f_r - f_l) / scale
    n_p = s.shape[1]
    k = int(jnp.argmax(ratio.reshape(-1)))
    assert_roundoff(
        float(jnp.abs(lhs + f_r - f_l).reshape(-1)[k]),
        scale=float(scale.reshape(-1)[k]),
        n_ops=4 * n_p**2,
        dtype="float64",
        label="dg1d.conservation",
    )


@pytest.mark.parametrize("theta", [1.0, 0.0])
def test_elementwise_conservation_2d(theta):
    """2D face-integral form: int_K du/dt = J 1^T M du_K = -sum_faces sJ 1^T M_1D F_n (HW section 6.2)."""
    op = _op2d(theta, n=3, p=2)
    s = _noisy(_state2d(op))
    du = op.rhs(s)[..., 0]
    um, up, bn, sj, m1 = _faces2d(op, s)
    fn = bn[..., None] * 0.5 * (um + up) - theta * jnp.abs(bn)[..., None] * 0.5 * (up - um)
    face = jnp.sum(sj * jnp.einsum("ij,kfj->kf", m1, fn), axis=1)
    jac, m = op.mesh.geometric["J"], op.mesh.reference.M
    lhs = jac * jnp.sum(du @ m, axis=1)
    scale = jac * jnp.sum(jnp.abs(du) @ jnp.abs(m), axis=1) + jnp.sum(
        sj * jnp.einsum("ij,kfj->kf", jnp.abs(m1), jnp.abs(fn)), axis=1
    )
    k = int(jnp.argmax(jnp.abs(lhs + face) / scale))
    n_p = s.shape[1]
    assert_roundoff(
        float(jnp.abs(lhs + face)[k]),
        scale=float(scale[k]),
        n_ops=4 * n_p**2,
        dtype="float64",
        label=f"dg2d.conservation.{theta}",
    )
    assert_roundoff(
        float(jnp.abs(jnp.sum(lhs))),
        scale=float(jnp.sum(scale)),
        n_ops=4 * n_p**2 * s.shape[0],
        dtype="float64",
        label="dg2d.global",
    )


@pytest.mark.parametrize("p", [1, 2, 3, 4])
@pytest.mark.parametrize("flux", [Rusanov(), CentralFlux()], ids=["upwind", "central"])
def test_energy_identity_1d(p, flux):
    """Semi-discrete energy identity (HW section 4.2): dE/dt = sum_K (h/2) u^T M du = -(theta |a|/2) sum [u]^2.

    theta = 1 for Rusanov (S = |a|), 0 for the central flux; the jump sum is computed here from the traces and
    jump_dissipation must equal it. Upwind rates are negative (assert_positive on -rate).
    """
    a = -1.0
    op = _op1d(flux, k=16, p=p, law=LinearAdvection(a))
    s = _noisy(_state1d(op))
    du = op.rhs(s)
    m = 0.5 * op.mesh.h() * op.mesh.reference.M
    rate = jnp.sum(jnp.einsum("kic,ij,kjc->k", s, m, du))
    jump = jnp.roll(s[:, 0, 0], -1) - s[:, -1, 0]
    theta = 1.0 if isinstance(flux, Rusanov) else 0.0
    terms = -theta * abs(a) / 2.0 * jnp.sum(jump**2)
    assert_array_roundoff(op.jump_dissipation(s), terms, n_ops=4 * 16, dtype="float64", label="dg1d.jump")
    scale = float(jnp.sum(jnp.abs(jnp.einsum("kic,ij,kjc->kij", s, m, du))) + jnp.abs(terms))
    assert_roundoff(
        float(jnp.abs(rate - terms)), scale=scale, n_ops=4 * (p + 1) ** 2, dtype="float64", label=f"dg1d.energy.{p}"
    )
    if theta:
        assert_positive([-float(rate)], scale=scale, label="dg1d.energy.decay")


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("theta", [1.0, 0.0])
def test_energy_identity_2d(p, theta):
    """2D energy identity: sum_K J u^T M du = -(theta/2) sum_faces int |beta . n| [u]^2 (1D GLL face mass)."""
    op = _op2d(theta, n=3, p=p)
    s = _noisy(_state2d(op))
    du = op.rhs(s)[..., 0]
    u = s[..., 0]
    jac, m = op.mesh.geometric["J"], op.mesh.reference.M
    summands = jac[:, None, None] * u[:, :, None] * m[None] * du[:, None, :]
    rate = jnp.sum(summands)
    um, up, bn, sj, m1 = _faces2d(op, s)
    jump = up - um
    terms = -theta / 4.0 * jnp.sum(sj * jnp.abs(bn) * jnp.einsum("kfi,ij,kfj->kf", jump, m1, jump))
    n_p = s.shape[1]
    assert_array_roundoff(op.jump_dissipation(s), terms, n_ops=8 * n_p * 18, dtype="float64", label="dg2d.jump")
    scale = float(jnp.sum(jnp.abs(summands)) + jnp.abs(terms))
    assert_roundoff(
        float(jnp.abs(rate - terms)), scale=scale, n_ops=4 * n_p**2, dtype="float64", label=f"dg2d.energy.{p}"
    )
    if theta:
        assert_positive([-float(rate)], scale=scale, label="dg2d.energy.decay")


@pytest.mark.parametrize("dim", [1, 2])
def test_totals_means_energy_hand_values(dim):
    """Hand values: totals(1) = |Omega|, energy(1) = |Omega|/2 (= energy_scale(1) for p = 1), linear means.

    Cell means of linear data are the centroid values (GLL / warp-blend mass matrices are exact on degree 2p);
    the p = 1 mass matrices have positive entries, so energy_scale(1) = energy(1) there.
    """
    if dim == 1:
        op = _op1d(Rusanov(), k=5, p=3)
        s = op.mesh.coordinates("dof")
        centre = op.mesh.coordinates("cell")
        area = 1.0
    else:
        op = _op2d(1.0, n=3, p=2)
        s = _state2d(op, lambda x: 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1])
        c = op.mesh.coordinates("cell")
        centre = (0.3 + 1.7 * c[:, 0] - 0.9 * c[:, 1])[:, None]
        area = 1.0
    ones = jnp.ones_like(s)
    n_ops = 4 * s.shape[0] * s.shape[1]
    assert_array_roundoff(op.totals(ones), jnp.asarray([area]), n_ops=n_ops, dtype="float64", label=f"dg{dim}.totals")
    assert_roundoff(abs(float(op.energy(ones)) - 0.5 * area), scale=area, n_ops=n_ops, dtype="float64", label="dg.E")
    lin = _op1d(Rusanov(), k=5, p=1) if dim == 1 else _op2d(1.0, n=3, p=1)
    escale = float(lin.energy_scale(jnp.ones_like(_state1d(lin) if dim == 1 else _state2d(lin))))
    assert_roundoff(abs(escale - 0.5 * area), scale=area, n_ops=n_ops, dtype="float64", label="dg.Escale.p1")
    assert op.totals(s).shape == (1,)
    assert_array_roundoff(op.cell_means(s), centre, n_ops=4 * s.shape[1], dtype="float64", label=f"dg{dim}.means")
    assert float(op.energy_scale(_noisy(s) - 0.5)) >= float(op.energy(_noisy(s) - 0.5))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [1, 2])
def test_dtype_and_jit_equals_eager(dtype, dim):
    """Dtype contract: float32 stays float32 (float64 too) in every method; jit equals eager."""
    op = _op1d(Rusanov(), k=6, p=2) if dim == 1 else _op2d(1.0, n=2, p=2)
    s = (_state1d(op) if dim == 1 else _state2d(op)).astype(dtype)
    outs = (op.rhs(s), op.cell_means(s), op.totals(s), op.energy(s), op.energy_scale(s), op.jump_dissipation(s))
    if isinstance(op, DGOperator1D):
        outs = (*outs, op.face_fluxes(s))
    for out in outs:
        assert out.dtype == dtype
    jitted = eqx.filter_jit(lambda o, v: o.rhs(v))(op, s)
    tag = np.dtype(dtype).name
    assert_array_roundoff(jitted, outs[0], n_ops=4 * s.shape[1] ** 2, dtype=tag, label=f"dg{dim}.jit.{tag}")


@pytest.mark.parametrize("dim", [1, 2])
def test_vmap_rhs(dim):
    """The rhs batches over states: vmap equals the per-state loop."""
    op = _op1d(Rusanov(), k=4, p=2) if dim == 1 else _op2d(1.0, n=2, p=1)
    s0 = _state1d(op) if dim == 1 else _state2d(op)
    batch = jnp.stack([s0, 2.0 * s0 - 0.3, _noisy(s0)])
    out = jax.vmap(op.rhs)(batch)
    assert out.shape == batch.shape
    for k in range(3):
        assert_array_roundoff(out[k], op.rhs(batch[k]), n_ops=36, dtype="float64", label=f"dg{dim}.vmap")


@pytest.mark.parametrize("dim", [1, 2])
def test_check_grads(dim):
    """The rhs is linear in the state for linear advection, energy is quadratic: check_grads (fwd and rev)."""
    op = _op1d(Rusanov(), k=4, p=2) if dim == 1 else _op2d(1.0, n=2, p=1)
    s = _noisy(_state1d(op) if dim == 1 else _state2d(op))
    check_grads(eqx.filter_jit(op.rhs), (s,), order=1, modes=("fwd", "rev"))
    check_grads(eqx.filter_jit(op.energy), (s,), order=2, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted rhs calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    op = _op2d(1.0, n=2, p=1)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(o, v):
        return o.rhs(v)

    s = _state2d(op)
    assert run(op, s).shape == run(op, 2.0 * s).shape == s.shape


def test_int_config_accepted():
    """Int beta and theta are accepted and stored as float (beartype hook rule, section 2.2)."""
    op = DGAdvectionOperator2D(DGTriangleMesh((2, 2), 1, (0, 0), (1, 1)), (1, 0), 1)
    assert op.beta == (1.0, 0.0)
    assert isinstance(op.beta[0], float)
    assert isinstance(op.theta, float)


def test_jump_dissipation_needs_linear_advection():
    """jump_dissipation is the linear-advection identity; a nonlinear law raises TypeError (not a config rule)."""
    op = _op1d(Rusanov(), law=Burgers())
    with pytest.raises(TypeError, match="LinearAdvection"):
        op.jump_dissipation(_state1d(op))
