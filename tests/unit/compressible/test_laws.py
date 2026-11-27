"""Unit tests of the multi-D Euler sweep laws (Toro 2009 doi:10.1007/b79761; Roe 1981 doi:10.1016/0021-9991(81)90128-5).

Contract docs/design/phase-04.md section 4.3: the Euler equations in a face-normal frame with passive transverse
momenta, ``f = (m_n, m_n v_n + p, m_t v_n, (E + p) v_n)``. No reference key is used.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.compressible.eos import IdealGas
from cfdlab.compressible.laws import AbstractEulerSweep, EulerSweep2D, EulerSweep3D
from cfdlab.fv.laws import AbstractGasDynamicsLaw, Euler1D, RoeEigensystem
from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
EULER = Euler1D(GAMMA)
LAWS = {2: EulerSweep2D(eos=EOS), 3: EulerSweep3D(eos=EOS)}
NDIMS = [2, 3]
RED = [0, 1, -1]  # components (rho, m_n, E) of the Euler1D reduction
# Compiled once per law (Hypothesis runs 200 examples; eager dispatch under the beartype hook is the cost).
JAC = {d: jax.jit(jax.jacfwd(law.flux)) for d, law in LAWS.items()}
HESS = {d: jax.jit(jax.hessian(law.entropy)) for d, law in LAWS.items()}
PRIM = {d: jax.jit(lambda u, law=law: (law.to_primitive(u), law.positive_parts(u))) for d, law in LAWS.items()}
CONS = {d: jax.jit(law.from_primitive) for d, law in LAWS.items()}
ETA = {d: jax.jit(law.entropy) for d, law in LAWS.items()}
ROE = {d: jax.jit(lambda a, b, law=law: (law.roe(a, b), law.flux(a), law.flux(b))) for d, law in LAWS.items()}


def _cons(w):
    """Conserved image (rho, rho v, p/(gamma - 1) + rho |v|^2/2) of primitive w, written in NumPy."""
    w = np.asarray(w, np.float64)
    rho, v, p = w[..., :1], w[..., 1:-1], w[..., -1:]
    e = p / (GAMMA - 1.0) + 0.5 * rho * np.sum(v * v, axis=-1, keepdims=True)
    return np.concatenate([rho, rho * v, e], axis=-1)


def _prim_batch(d):
    """Return a fixed admissible primitive batch (rho, v_1..v_D, p), shape (4, D + 2), nonzero transverse v."""
    base = np.array(
        [
            [1.0, 0.3, -0.2, 0.7, 1.0],
            [0.6, -1.1, 0.4, 0.05, 0.5],
            [2.0, 2.5, 1.5, -3.0, 3.0],
            [0.5, 0.2, -4.0, 1.0, 0.7],
        ]
    )
    return np.concatenate([base[:, : 1 + d], base[:, -1:]], axis=1)


def test_class_attributes():
    """Sweep laws: ncomp D + 2, names in the face frame, genuinely nonlinear acoustic fields only (Toro 2009, ch. 3)."""
    two, three = LAWS[2], LAWS[3]
    assert two.ncomp == 4
    assert three.ncomp == 5
    assert two.names == ("rho", "m_n", "m_t", "E")
    assert three.names == ("rho", "m_n", "m_t1", "m_t2", "E")
    assert two.genuinely_nonlinear == (True, False, False, True)
    assert three.genuinely_nonlinear == (True, False, False, False, True)
    for law in (two, three):
        assert isinstance(law, AbstractEulerSweep)
        assert isinstance(law, AbstractGasDynamicsLaw)
        assert law.eos is EOS


def test_hand_values():
    """2D flux by hand at rho = 1, v = (2, 0.5), p = 1: E = 4.625, f = (2, 5, 1, 11.25), lam = (2 - c, 2, 2, 2 + c)."""
    law = LAWS[2]
    u = jnp.array([1.0, 2.0, 0.5, 4.625])
    np.testing.assert_array_equal(np.asarray(law.flux(u)), np.array([2.0, 5.0, 1.0, 11.25]))
    assert_roundoff(float(law.pressure(u)) - 1.0, scale=4.625, n_ops=8, dtype="float64", label="hand p")
    c = float(law.sound_speed(u))
    assert_roundoff(c - float(np.sqrt(1.4)), scale=1.4, n_ops=10, dtype="float64", label="hand c")
    lam = np.asarray(law.eigenvalues(u))
    assert_array_roundoff(lam, np.array([2.0 - c, 2.0, 2.0, 2.0 + c]), n_ops=4, dtype="float64", label="hand lam")
    assert_array_roundoff(law.to_primitive(u), np.array([1.0, 2.0, 0.5, 1.0]), n_ops=10, dtype="float64", label="w")
    np.testing.assert_array_equal(np.asarray(law.positive_parts(u)).shape, (2,))


@pytest.mark.parametrize("d", NDIMS)
@given(data=S.admissible_gas_states(3))
def test_jacobian_eigenvalues(d, data):
    """Hyperbolicity: eigenvalues of jax.jacfwd(flux) are (v_n - c, v_n x D, v_n + c), ascending (Toro 2009, ch. 3).

    Scale: Bauer-Fike, ``cond(V) ||A||_2`` with ``V`` the LAPACK eigenvector matrix (Phase 03 amendment 1).
    """
    w = np.concatenate([data[: 1 + d], data[-1:]])
    law = LAWS[d]
    u = jnp.asarray(_cons(w))
    a = np.asarray(JAC[d](u))
    ev, vecs = np.linalg.eig(a)
    ev = np.sort(np.real(ev))
    lam = np.asarray(law.eigenvalues(u))
    assert np.all(np.diff(lam) >= 0)
    assert lam[0] < lam[1] < lam[-1]
    scale = float(np.linalg.cond(vecs) * np.linalg.norm(a, 2))
    assert_roundoff(float(np.max(np.abs(ev - lam))), scale=scale, n_ops=200, dtype="float64", label=f"D={d} jac eig")


@pytest.mark.parametrize("d", NDIMS)
@given(lr=S.gas_riemann_problems(3))
def test_roe_property(d, lr):
    """Roe (1981): sum_k alpha_k r_k = u_R - u_L and A~ (u_R - u_L) = R (lam~ alpha) = f(u_R) - f(u_L).

    ``A~ d`` is formed from the eigensystem (Phase 03 amendment 2); scale ``|f_L| + |f_R| + max|lam| (|u_L| +
    |u_R|)`` maxed over components, ``n_ops = 100``.
    """
    ul = _cons(np.concatenate([lr[0][: 1 + d], lr[0][-1:]]))
    ur = _cons(np.concatenate([lr[1][: 1 + d], lr[1][-1:]]))
    e, fl, fr = ROE[d](jnp.asarray(ul), jnp.asarray(ur))
    r = np.asarray(e.r).T  # columns are the eigenvectors
    lam, alpha = np.asarray(e.lam), np.asarray(e.alpha)
    assert np.all(np.diff(lam) >= 0)
    df = np.asarray(fr) - np.asarray(fl)
    scale = float(np.max(np.abs(fl) + np.abs(fr) + np.max(np.abs(lam)) * (np.abs(ul) + np.abs(ur))))
    defect = float(np.max(np.abs(r @ (lam * alpha) - df)))
    assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label=f"D={d} roe A du = df")
    defect = float(np.max(np.abs(r @ alpha - (ur - ul))))
    assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label=f"D={d} roe sum alpha r = du")


def _embed(u1, d, axis=-1):
    """Insert D - 1 zero transverse momenta into Euler1D states (rho, m, E) -> (rho, m, 0..., E)."""
    zeros = jnp.zeros((*u1.shape[:-1], d - 1), u1.dtype)
    return jnp.concatenate([u1[..., :2], zeros, u1[..., 2:]], axis=axis)


@pytest.mark.parametrize("d", NDIMS)
def test_zero_transverse_reduces_to_euler1d(d):
    """With zero transverse velocity every method equals Euler1D on components (0, 1, -1) (Toro 2009, ch. 3)."""
    law = LAWS[d]
    w1 = np.array([[1.0, 0.3, 1.0], [0.6, -1.1, 0.5], [2.0, 2.5, 3.0], [0.5, 0.2, 0.7]])
    u1 = EULER.from_primitive(jnp.asarray(w1))
    u = _embed(u1, d)
    scale_u = float(jnp.max(jnp.abs(u1)))
    f, f1 = law.flux(u), EULER.flux(u1)
    assert_array_roundoff(f[:, RED], f1, n_ops=20, dtype="float64", label=f"D={d} flux")
    np.testing.assert_array_equal(np.asarray(f[:, 2:-1]), 0.0)
    lam, lam1 = law.eigenvalues(u), EULER.eigenvalues(u1)
    assert_array_roundoff(lam[:, RED], lam1, n_ops=20, dtype="float64", label=f"D={d} lam")
    assert_array_roundoff(
        lam[:, 2:-1], jnp.broadcast_to(lam1[:, 1:2], (4, d - 1)), n_ops=20, dtype="float64", label="shear"
    )
    assert_array_roundoff(law.pressure(u), EULER.pressure(u1), n_ops=20, dtype="float64", label=f"D={d} p")
    assert_array_roundoff(law.sound_speed(u), EULER.sound_speed(u1), n_ops=20, dtype="float64", label=f"D={d} c")
    wp = law.to_primitive(u)
    assert_array_roundoff(wp[:, RED], EULER.to_primitive(u1), n_ops=20, dtype="float64", label=f"D={d} to_prim")
    back = law.from_primitive(wp)
    assert_roundoff(float(jnp.max(jnp.abs(back - u))), scale=scale_u, n_ops=20, dtype="float64", label="from_prim")
    assert_array_roundoff(law.positive_parts(u), EULER.positive_parts(u1), n_ops=20, dtype="float64", label="pos")
    s_eta = float(jnp.max(jnp.abs(EULER.entropy(u1)) + u1[:, 0] * u1[:, 2] / EULER.pressure(u1)))
    eta_defect = float(jnp.max(jnp.abs(law.entropy(u) - EULER.entropy(u1))))
    assert_roundoff(eta_defect, scale=s_eta, n_ops=20, dtype="float64", label=f"D={d} eta")
    ur, ur1 = u[::-1], u1[::-1]
    e, e1 = law.roe(u, ur), EULER.roe(u1, ur1)
    assert_array_roundoff(e.lam[:, RED], e1.lam, n_ops=40, dtype="float64", label=f"D={d} roe lam")
    s_alpha = float(jnp.max(jnp.abs(e1.alpha)) + jnp.max(jnp.abs(ur1 - u1)))
    a_defect = float(jnp.max(jnp.abs(e.alpha[:, RED] - e1.alpha)))
    assert_roundoff(a_defect, scale=s_alpha, n_ops=100, dtype="float64", label=f"D={d} roe alpha")
    np.testing.assert_array_equal(np.asarray(e.alpha[:, 2:-1]), 0.0)
    r_red = e.r[:, RED][:, :, RED]
    assert_array_roundoff(r_red, e1.r, n_ops=40, dtype="float64", label=f"D={d} roe r")


@pytest.mark.parametrize("d", NDIMS)
@given(data=S.admissible_gas_states(3))
def test_entropy_convex(d, data):
    """Tadmor (1987): eta = -rho s/(gamma - 1), s = log p - gamma log rho, has a positive definite Hessian."""
    w = np.concatenate([data[: 1 + d], data[-1:]])
    u = jnp.asarray(_cons(w))
    hess = np.asarray(HESS[d](u))
    assert_array_roundoff(hess, hess.T, n_ops=20, dtype="float64", label=f"D={d} hessian symmetric")
    np.linalg.cholesky(0.5 * (hess + hess.T))  # raises LinAlgError unless positive definite
    s = np.log(w[-1]) - GAMMA * np.log(w[0])
    eta = float(ETA[d](u))
    # Conditioning of eta(u): the recovered pressure carries an error of about u (gamma - 1) E (contract of Euler1D).
    scale = abs(eta) + float(w[0] * u[-1] / w[-1])
    assert_roundoff(eta + w[0] * s / (GAMMA - 1.0), scale=scale, n_ops=20, dtype="float64", label=f"D={d} eta")


@pytest.mark.parametrize("d", NDIMS)
@given(data=S.admissible_gas_states(3))
def test_primitive_round_trip(d, data):
    """Primitive map (rho, v_n, v_t, p) is a bijection on admissible states; positive parts are (rho, p)."""
    w = np.concatenate([data[: 1 + d], data[-1:]])
    u = jnp.asarray(_cons(w))
    scale = float(max(np.max(np.abs(np.asarray(u))), np.max(np.abs(w))))
    w_back, pp = PRIM[d](u)
    back = np.asarray(w_back)
    assert_roundoff(float(np.max(np.abs(back - w))), scale=scale, n_ops=20, dtype="float64", label=f"D={d} w")
    again = np.asarray(CONS[d](jnp.asarray(back)))
    assert_roundoff(float(np.max(np.abs(again - np.asarray(u)))), scale=scale, n_ops=20, dtype="float64", label="u")
    pp = np.asarray(pp)
    assert pp.shape == (2,)
    assert_roundoff(float(np.max(np.abs(pp - w[[0, -1]]))), scale=scale, n_ops=20, dtype="float64", label="pos")


def _apply_all(law, u):
    e = law.roe(u, u[::-1])
    return (
        law.flux(u),
        law.eigenvalues(u),
        e.lam,
        e.alpha,
        e.r,
        law.to_primitive(u),
        law.from_primitive(u),
        law.entropy(u),
        law.pressure(u),
        law.sound_speed(u),
        law.positive_parts(u),
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("d", NDIMS)
def test_dtype_jit_vmap(d, dtype):
    """Contract: dtype preserved, jit equals eager, vmap over a batch axis equals the per-point loop."""
    law = LAWS[d]
    dname = str(np.dtype(dtype))
    u = jnp.asarray(_cons(_prim_batch(d)), dtype=dtype)
    eager = _apply_all(law, u)
    jitted = eqx.filter_jit(_apply_all)(law, u)
    for a, b in zip(eager, jitted, strict=True):
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert_array_roundoff(a, b, n_ops=40, dtype=dname, label=f"D={d} {dname} jit")
    flux_vm = jax.vmap(law.flux)(u)
    assert flux_vm.shape == u.shape
    loop = jnp.stack([law.flux(x) for x in u])
    assert_array_roundoff(flux_vm, loop, n_ops=10, dtype=dname, label=f"D={d} vmap")
    e = law.roe(u, u[::-1])
    assert isinstance(e, RoeEigensystem)
    assert e.lam.shape == u.shape
    assert e.alpha.shape == u.shape
    assert e.r.shape == (*u.shape, law.ncomp)
    assert law.entropy(u).shape == (4,)
    assert law.pressure(u).shape == (4,)
    assert law.positive_parts(u).shape == (4, 2)
    grid = jnp.broadcast_to(u, (3, 4, d + 2))
    assert law.flux(grid).shape == (3, 4, d + 2)
    assert law.roe(grid, grid[::-1]).r.shape == (3, 4, d + 2, d + 2)


@pytest.mark.parametrize("d", NDIMS)
def test_no_retracing(d):
    """Static configuration: repeated calls with equal shapes trace once."""
    law = LAWS[d]

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return law.flux(u) + law.roe(u, u[::-1]).alpha + law.to_primitive(u)

    fj = jax.jit(f)
    u = jnp.asarray(_cons(_prim_batch(d)))
    for k in range(3):
        fj(u * (1.0 + 0.1 * k))


@pytest.mark.parametrize("d", NDIMS)
def test_check_grads(d):
    """Smooth on admissible states: flux, Roe linearization, primitive maps and entropy pass check_grads."""
    law = LAWS[d]
    u = jnp.asarray(_cons(_prim_batch(d)))
    j = jnp.asarray  # check_grads perturbs with NumPy arrays; the jaxtyping hook needs jax arrays
    check_grads(lambda a: law.flux(j(a)), (u,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a: law.entropy(j(a)), (u,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a: law.to_primitive(j(a)), (u,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a: law.eigenvalues(j(a)), (u,), order=1, modes=["fwd", "rev"])
    check_grads(lambda a, b: law.roe(j(a), j(b)).alpha, (u, u[::-1]), order=1, modes=["fwd", "rev"])
    check_grads(lambda a, b: law.roe(j(a), j(b)).lam, (u, u[::-1]), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("sweep2d_gamma_one", lambda: EulerSweep2D(eos=IdealGas(1.0, 1.0))),
        ("sweep3d_gas_constant_zero", lambda: EulerSweep3D(eos=IdealGas(1.4, 0.0))),
    ],
)
def test_invalid_config_raises(rule, build):
    """Section 2.3: the sweep laws add no rule beyond the injected IdealGas (gamma <= 1, gas_constant <= 0)."""
    with pytest.raises(ValueError, match=r"gamma must be > 1|gas_constant must be > 0"):
        build()


def test_abstract_sweep_not_instantiable():
    """AbstractEulerSweep is abstract (ncomp, names, genuinely_nonlinear and eos stay abstract)."""
    with pytest.raises(TypeError):
        AbstractEulerSweep()  # pyright: ignore[reportAbstractUsage, reportCallIssue]  # why: abstract, must not build
