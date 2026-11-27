"""Unit tests of the 1D conservation laws (Toro 2009 doi:10.1007/b79761; Roe 1981 doi:10.1016/0021-9991(81)90128-5)."""

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection, RoeEigensystem
from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EULER = Euler1D(GAMMA)
LAWS = {"advection": LinearAdvection(-1.5), "burgers": Burgers(), "euler": EULER}
SCALAR = st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False, width=64)


def _c(w):
    return np.sqrt(GAMMA * w[2] / w[0])


def no_vacuum(lr):
    """Pressure positivity condition of Toro (2009) chapter 4: u_R - u_L < 2 (c_L + c_R)/(gamma - 1)."""
    left, right = lr
    return right[1] - left[1] < 2.0 * (_c(left) + _c(right)) / (GAMMA - 1.0)


def _cons(w):
    return np.asarray(EULER.from_primitive(jnp.asarray(w)))


def _states(name):
    """Return a small batch of admissible conservative states of shape (4, ncomp)."""
    if name == "euler":
        w = np.array([[1.0, 0.0, 1.0], [0.125, 0.3, 0.1], [2.0, -1.5, 3.0], [0.5, 4.0, 0.2]])
        return jnp.asarray(_cons(w))
    return jnp.array([[-1.0], [0.25], [0.5], [2.0]])


def _roe_scale(law, ul, ur, lam):
    """Scale of the Roe identity: max over components of |f_L| + |f_R| + max|lam| (|u_L| + |u_R|)."""
    fl, fr = np.asarray(law.flux(jnp.asarray(ul))), np.asarray(law.flux(jnp.asarray(ur)))
    return float(np.max(np.abs(fl) + np.abs(fr) + np.max(np.abs(lam)) * (np.abs(ul) + np.abs(ur))))


def test_hand_values():
    """Physical fluxes by hand: f = a u, u^2/2, and Euler (m, m v + p, (E + p) v) at rho = 1, v = 2, p = 1."""
    assert float(LinearAdvection(2.0).flux(jnp.array([3.0]))[0]) == 6.0
    assert float(Burgers().flux(jnp.array([3.0]))[0]) == 4.5
    u = jnp.array([1.0, 2.0, 4.5])  # E = p/(gamma - 1) + rho v^2/2 = 2.5 + 2
    np.testing.assert_array_equal(np.asarray(EULER.flux(u)), np.array([2.0, 5.0, 11.0]))
    assert_roundoff(float(EULER.pressure(u)) - 1.0, scale=4.5, n_ops=6, dtype="float64", label="hand p")
    c = float(EULER.sound_speed(u))
    assert_roundoff(c - float(np.sqrt(1.4)), scale=1.4, n_ops=8, dtype="float64", label="hand c")
    lam = np.asarray(EULER.eigenvalues(u))
    assert_array_roundoff(lam, np.array([2.0 - c, 2.0, 2.0 + c]), n_ops=4, dtype="float64", label="hand lam")
    assert EULER.ncomp == 3
    assert EULER.names == ("rho", "m", "E")
    assert EULER.genuinely_nonlinear == (True, False, True)
    assert Burgers().genuinely_nonlinear == (True,)
    assert LinearAdvection(1.0).genuinely_nonlinear == (False,)


@given(w=S.admissible_euler_states(GAMMA))
def test_euler_jacobian_eigenvalues(w):
    """Hyperbolicity: the eigenvalues of jax.jacfwd(flux) are (v - c, v, v + c), ascending (Toro 2009, ch. 3).

    Scale: the reference eigenvalues come from LAPACK geev, which is backward stable, so by the Bauer-Fike
    theorem (Higham 2002, doi:10.1137/1.9780898718027) their error is bounded by ``kappa_2(V) ||A||_2 u`` with
    ``V`` the eigenvector matrix. ``max |lam|`` alone (contract section 3) is too small at high Mach number:
    measured on 20000 draws of the strategy's ranges it is exceeded by up to 2.7e3 times the round-off
    tolerance (13 percent of draws), all from the eigensolver, not from ``eigenvalues``.
    """
    u = jnp.asarray(_cons(w))
    a = np.asarray(jax.jacfwd(EULER.flux)(u))
    ev, vecs = np.linalg.eig(a)
    ev = np.sort(np.real(ev))
    lam = np.asarray(EULER.eigenvalues(u))
    assert np.all(np.diff(lam) > 0)
    scale = float(np.linalg.cond(vecs) * np.linalg.norm(a, 2))
    assert_roundoff(
        float(np.max(np.abs(ev - lam))), scale=scale, n_ops=200, dtype="float64", label="euler jacobian eigenvalues"
    )


@pytest.mark.parametrize("name", ["advection", "burgers"])
@given(u=SCALAR)
def test_scalar_jacobian_eigenvalues(name, u):
    """Scalar laws: df/du equals the characteristic speed (a, or u for Burgers)."""
    law = LAWS[name]
    x = jnp.array([u])
    d = float(jax.jacfwd(law.flux)(x)[0, 0])
    lam = float(law.eigenvalues(x)[0])
    assert_roundoff(d - lam, scale=abs(lam) + 1.0, n_ops=4, dtype="float64", label=f"{name} jacobian")


@given(lr=S.riemann_problems(GAMMA).filter(no_vacuum))
def test_euler_roe_property(lr):
    """Roe (1981): A~ (u_R - u_L) = f(u_R) - f(u_L) with A~ = R diag(lam~) R^-1, and sum_k alpha_k r_k = u_R - u_L.

    The second identity says ``alpha = R^-1 (u_R - u_L)``, so ``A~ (u_R - u_L) = R diag(lam~) alpha``; the
    product is formed from the eigensystem without inverting ``R`` numerically (``cond(R)`` reaches about
    ``H~/c~``, and a LAPACK inverse exceeded the contract tolerance by 2.9 times on 20000 draws, while the
    eigensystem form stayed below 0.12 of it).
    """
    ul, ur = _cons(lr[0]), _cons(lr[1])
    e = EULER.roe(jnp.asarray(ul), jnp.asarray(ur))
    r = np.asarray(e.r).T  # columns are the eigenvectors
    lam, alpha = np.asarray(e.lam), np.asarray(e.alpha)
    assert np.all(np.diff(lam) > 0)
    df = np.asarray(EULER.flux(jnp.asarray(ur))) - np.asarray(EULER.flux(jnp.asarray(ul)))
    scale = _roe_scale(EULER, ul, ur, lam)
    defect = float(np.max(np.abs(r @ (lam * alpha) - df)))
    assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label="euler roe A du = df")
    defect = float(np.max(np.abs(r @ alpha - (ur - ul))))
    assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label="euler roe sum alpha r = du")


@pytest.mark.parametrize("name", ["advection", "burgers"])
@given(ul=SCALAR, ur=SCALAR)
def test_scalar_roe_property(name, ul, ur):
    """Roe property for scalar laws: lam~ (u_R - u_L) = f(u_R) - f(u_L) (Murman speed for Burgers), alpha r = du."""
    law = LAWS[name]
    a, b = jnp.array([ul]), jnp.array([ur])
    e = law.roe(a, b)
    assert e.r.shape == (1, 1)
    lam = np.asarray(e.lam)
    df = float(law.flux(b)[0] - law.flux(a)[0])
    scale = _roe_scale(law, np.asarray(a), np.asarray(b), lam)
    defect = float(e.lam[0] * e.alpha[0] * e.r[0, 0]) - df
    assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label=f"{name} roe")
    assert float(e.alpha[0] * e.r[0, 0]) == float(b[0] - a[0])


@given(w=S.admissible_euler_states(GAMMA))
def test_euler_primitive_round_trip(w):
    """Primitive map is a bijection on admissible states: w -> u -> w and u -> w -> u at round-off."""
    u = jnp.asarray(_cons(w))
    scale = float(max(np.max(np.abs(np.asarray(u))), np.max(np.abs(w))))
    back = EULER.to_primitive(u)
    assert_roundoff(float(np.max(np.abs(np.asarray(back) - w))), scale=scale, n_ops=10, dtype="float64", label="w")
    again = EULER.from_primitive(back)
    defect = float(np.max(np.abs(np.asarray(again - u))))
    assert_roundoff(defect, scale=scale, n_ops=10, dtype="float64", label="u")
    pp = np.asarray(EULER.positive_parts(u))
    assert pp.shape == (2,)
    defect = float(np.max(np.abs(pp - np.array([w[0], w[2]]))))
    assert_roundoff(defect, scale=scale, n_ops=10, dtype="float64", label="positive parts")


@given(w=S.admissible_euler_states(GAMMA))
def test_euler_entropy_convex(w):
    """Tadmor (1987): eta = -rho s/(gamma - 1), s = log(p rho^-gamma), has a positive definite Hessian."""
    u = jnp.asarray(_cons(w))
    hess = np.asarray(jax.hessian(EULER.entropy)(u))
    assert_array_roundoff(hess, hess.T, n_ops=20, dtype="float64", label="hessian symmetric")
    np.linalg.cholesky(0.5 * (hess + hess.T))  # raises LinAlgError unless positive definite
    s = np.log(w[2]) - GAMMA * np.log(w[0])
    eta = float(EULER.entropy(u))
    # The pressure recovered from (rho, m, E) carries an error of about u (gamma - 1) E, which log(p) turns into
    # rho/(gamma - 1) * (gamma - 1) E/p in eta: the scale is the conditioning of eta(u), plus |eta| itself.
    scale = abs(eta) + float(w[0] * u[2] / w[2])
    assert_roundoff(eta + w[0] * s / (GAMMA - 1.0), scale=scale, n_ops=20, dtype="float64", label="eta")


@pytest.mark.parametrize("name", ["advection", "burgers"])
def test_scalar_entropy_and_empty_positive_parts(name):
    """Scalar laws: eta = u^2/2 (Hessian 1), positive_parts has shape (*pts, 0), primitive equals conservative."""
    law = LAWS[name]
    u = _states(name)
    assert law.positive_parts(u).shape == (4, 0)
    np.testing.assert_array_equal(np.asarray(law.entropy(u)), 0.5 * np.asarray(u[:, 0]) ** 2)
    assert float(jax.hessian(law.entropy)(jnp.array([0.7]))[0, 0]) == 1.0
    np.testing.assert_array_equal(np.asarray(law.to_primitive(u)), np.asarray(u))
    np.testing.assert_array_equal(np.asarray(law.from_primitive(u)), np.asarray(u))


def _apply_all(law, u):
    e = law.roe(u, u[::-1])
    return (law.flux(u), law.eigenvalues(u), e.lam, e.alpha, e.r, law.to_primitive(u), law.entropy(u))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", list(LAWS))
def test_dtype_jit_vmap(name, dtype):
    """Contract: dtype preserved, jit equals eager, vmap over a batch axis equals the per-point loop."""
    law = LAWS[name]
    dname = str(np.dtype(dtype))
    u = _states(name).astype(dtype)
    eager = _apply_all(law, u)
    jitted = eqx.filter_jit(_apply_all)(law, u)
    for a, b in zip(eager, jitted, strict=True):
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert_array_roundoff(a, b, n_ops=40, dtype=dname, label=f"{name} jit")
    flux_vm = jax.vmap(law.flux)(u)
    assert flux_vm.shape == u.shape
    loop = jnp.stack([law.flux(x) for x in u])
    assert_array_roundoff(flux_vm, loop, n_ops=10, dtype=dname, label=f"{name} vmap")
    e = law.roe(u, u[::-1])
    assert isinstance(e, RoeEigensystem)
    assert e.lam.shape == u.shape
    assert e.alpha.shape == u.shape
    assert e.r.shape == (*u.shape, law.ncomp)
    assert law.entropy(u).shape == (4,)
    assert law.from_primitive(law.to_primitive(u)).dtype == dtype


@pytest.mark.parametrize("name", list(LAWS))
def test_no_retracing(name):
    """Static configuration: repeated calls with equal shapes trace once."""
    law = LAWS[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return law.flux(u) + law.roe(u, u[::-1]).alpha

    fj = jax.jit(f)
    u = _states(name)
    for k in range(3):
        fj(u * (1.0 + 0.1 * k))


@pytest.mark.parametrize("name", list(LAWS))
def test_check_grads(name):
    """Smooth on admissible states: flux, Roe linearization and entropy pass check_grads (fwd and rev, order 2)."""
    law = LAWS[name]
    u = _states(name)
    j = jnp.asarray
    check_grads(lambda a: law.flux(j(a)), (u,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a: law.entropy(j(a)), (u,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a, b: law.roe(j(a), j(b)).alpha, (u, u[::-1]), order=1, modes=["fwd", "rev"])
    check_grads(lambda a, b: law.roe(j(a), j(b)).lam, (u, u[::-1]), order=1, modes=["fwd", "rev"])


def test_burgers_roe_grad_finite_at_equal_states():
    """Murman speed (u_L + u_R)/2 has no division: the gradient is finite (1/2) at u_L = u_R."""
    law = Burgers()
    g = jax.grad(lambda a: law.roe(a, jnp.array([0.3])).lam[0])(jnp.array([0.3]))
    assert float(g[0]) == 0.5


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("advection_a_zero", lambda: LinearAdvection(0.0)),
        ("advection_a_int_zero", lambda: LinearAdvection(0)),
        ("euler_gamma_one", lambda: Euler1D(1.0)),
        ("euler_gamma_below_one", lambda: Euler1D(0.5)),
    ],
)
def test_invalid_config_raises(rule, build):
    """Section 2.3 rules: LinearAdvection a == 0 and Euler1D gamma <= 1 raise ValueError."""
    with pytest.raises(ValueError, match=r"a must be nonzero|gamma must be > 1"):
        build()


def test_int_parameters_coerced():
    """Static float configuration: int input is coerced with float()."""
    assert isinstance(LinearAdvection(2).a, float)
    assert isinstance(Euler1D(2).gamma, float)
