"""cfdlab.time.exponential: contour phi functions and the Cox-Matthews ETD steppers.

Laws checked: the phi functions phi_k(z) = (e^z - sum_{m<k} z^m/m!)/z^k (phi_k(0) = 1/k!) by the
Kassam and Trefethen (2005) contour average, against mpmath with 50 digits; one step of ETD1,
ETDRK2, ETDRK3 and ETDRK4 (Cox and Matthews 2002, eqs. (4), (22), (23)-(25), (26)-(29)) against the
same formulas evaluated in 50-digit arithmetic; exactness of every ETD method for constant forcing
(variation of constants); reduction to forward Euler, Heun, Kutta's third-order method and
classical RK4 at L = 0; the diagonal operator and the linear-part consistency check. No
reference-registry key is used (all values are derived).
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, SolverMetadata
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import (
    ETD1,
    ETDRK2,
    ETDRK3,
    ETDRK4,
    DiagonalLinearOperator,
    ETDCoefficients,
    check_linear_part,
    phi_functions,
)
from cfdlab.time.tableaus import FORWARD_EULER, RK4_CLASSICAL, SSPRK2_TABLEAU

pytestmark = pytest.mark.unit

mp.mp.dps = 50

M = 32  # contour points (the P02-C01 configuration)
RADIUS = 1.0  # contour radius
STEPPERS = (ETD1, ETDRK2, ETDRK3, ETDRK4)
N_VALUES = {ETD1: 2, ETDRK2: 3, ETDRK3: 7, ETDRK4: 6}
# Test problem: y' = lam y + a y^2 + b cos(w t), componentwise.
LAM = (-2.0, -0.5, -8.0, 0.0)
Y0 = (0.3, -0.7, 1.1, 0.5)
T0 = 0.4
DT = 0.25
PARAMS = {"a": -0.8, "b": 0.6, "w": 1.3}

_META = SolverMetadata(
    key="test.etd_quadratic",
    family="toy",
    equations="riccati",
    ad_modes=frozenset({"jvp", "vjp_unrolled"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1006/jcph.2002.6995",),
)


class _Quadratic(AbstractModel[Any]):
    """Final test model ``s' = lam s + a s^2 + b cos(w t)``; ``implicit_rhs`` is the linear part."""

    metadata: ClassVar[SolverMetadata] = _META
    lam: Any

    def explicit_rhs(self, s, t, params):
        return params["a"] * s * s + params["b"] * jnp.cos(params["w"] * t)

    def implicit_rhs(self, s, t, params):
        return self.lam * s

    def max_stable_dt(self, s, params):
        return 1.0 / jnp.max(jnp.abs(self.lam))

    def conserved_totals(self, s):
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self):
        return 8


class _Rotation(AbstractModel[Any]):
    """Final test model on the PyTree state ``{"u", "v"}``: ``u' = lam u - v``, ``v' = lam v + u / 2``."""

    metadata: ClassVar[SolverMetadata] = _META
    lam: Any

    def explicit_rhs(self, s, t, params):
        return {"u": -s["v"], "v": 0.5 * s["u"]}

    def implicit_rhs(self, s, t, params):
        return {"u": self.lam * s["u"], "v": self.lam * s["v"]}

    def max_stable_dt(self, s, params):
        return 1.0 / jnp.max(jnp.abs(self.lam))

    def conserved_totals(self, s):
        return jnp.zeros((0,), s["u"].dtype)

    def ops_per_step(self):
        return 8


def _stepper(cls, lam, *, n_points=M, radius=RADIUS):
    return cls(linear=DiagonalLinearOperator(jnp.asarray(lam)), n_points=n_points, radius=radius)


def _params(dtype="float64", **over):
    p = {**PARAMS, **over}
    return {k: jnp.asarray(v, dtype) for k, v in p.items()}


def _one_step(cls, lam, y0, params, *, t=T0, dt=DT):
    model = _Quadratic(lam=jnp.asarray(lam))
    st = _stepper(cls, lam)
    ss = st.init(model, y0, t, dt, params)
    return st.step(model, y0, ss, t, dt, params)


# ---------------------------------------------------------------- 50-digit references


def _mp_phi(k, z):
    if k == 0:
        return mp.exp(z)
    if z == 0:
        return mp.mpf(1) / mp.factorial(k)
    return (mp.exp(z) - mp.fsum(z**m / mp.factorial(m) for m in range(k))) / z**k


def _mp_step(name, lam, y, t, dt, a, b, w):
    """One step of the Cox-Matthews formula ``name`` in 50 digits; returns (value, summed term magnitude)."""
    lam, y, t, dt, a, b, w = (mp.mpf(v) for v in (lam, y, t, dt, a, b, w))

    def n(u, tt):
        return a * u * u + b * mp.cos(w * tt)

    z = lam * dt
    e, p1, p2, p3 = (_mp_phi(k, z) for k in range(4))
    e2, q1 = _mp_phi(0, z / 2), _mp_phi(1, z / 2)
    n0 = n(y, t)
    if name == "ETD1":
        terms = [e * y, dt * p1 * n0]
    elif name == "ETDRK2":
        ya = e * y + dt * p1 * n0
        na = n(ya, t + dt)
        terms = [e * y, dt * p1 * n0, dt * p2 * na, -dt * p2 * n0]
    elif name == "ETDRK3":
        ya = e2 * y + dt / 2 * q1 * n0
        na = n(ya, t + dt / 2)
        yb = e * y + dt * p1 * (2 * na - n0)
        nb = n(yb, t + dt)
        terms = [e * y, dt * (p1 - 3 * p2 + 4 * p3) * n0, dt * (4 * p2 - 8 * p3) * na, dt * (4 * p3 - p2) * nb]
    else:
        ya = e2 * y + dt / 2 * q1 * n0
        na = n(ya, t + dt / 2)
        yb = e2 * y + dt / 2 * q1 * na
        nb = n(yb, t + dt / 2)
        yc = e2 * ya + dt / 2 * q1 * (2 * nb - n0)
        nc = n(yc, t + dt)
        f1, f2, f3 = p1 - 3 * p2 + 4 * p3, p2 - 2 * p3, 4 * p3 - p2
        terms = [e * y, dt * f1 * n0, 2 * dt * f2 * na, 2 * dt * f2 * nb, dt * f3 * nc]
    return float(mp.fsum(terms)), float(mp.fsum(abs(x) for x in terms))


def _contour_scale(k, z):
    """S_k(z) = (1/M) sum_j (|e^{t_j}| + sum_{m<k} |t_j|^m/m!)/|t_j|^k, t_j = z + r w_j (summed magnitudes)."""
    z = mp.mpc(z)
    tot = mp.mpf(0)
    for j in range(1, M + 1):
        tj = z + RADIUS * mp.exp(2j * mp.pi * (j - mp.mpf(1) / 2) / M)
        tot += (abs(mp.exp(tj)) + mp.fsum(abs(tj) ** m / mp.factorial(m) for m in range(k))) / abs(tj) ** k
    return float(tot / M)


# ---------------------------------------------------------------- DiagonalLinearOperator


def test_diagonal_operator_apply():
    """L s = diag(eigenvalues) s leafwise, with broadcasting, under vmap, and float32 kept float32."""
    lam = jnp.asarray([-1.0, 2.0, 0.5])
    op = DiagonalLinearOperator(lam)
    s = {"u": jnp.asarray([1.0, 2.0, 3.0]), "v": jnp.asarray([[1.0, 1.0, 1.0], [2.0, 0.0, -2.0]])}
    out = op.apply(s)
    assert_array_roundoff(out["u"], np.asarray([-1.0, 4.0, 1.5]), n_ops=1, dtype="float64", label="diag_u")
    assert_array_roundoff(
        out["v"], np.asarray([[-1.0, 2.0, 0.5], [-2.0, 0.0, -1.0]]), n_ops=1, dtype="float64", label="diag_v"
    )
    batch = jnp.arange(6.0).reshape(2, 3)
    assert_array_roundoff(jax.vmap(op.apply)(batch), batch * lam, n_ops=1, dtype="float64", label="diag_vmap")
    op32 = DiagonalLinearOperator(lam.astype(jnp.float32))
    assert op32.apply(batch.astype(jnp.float32)).dtype == jnp.float32


# ---------------------------------------------------------------- phi_functions

Z_POINTS = (0.0, -1e-12, 1e-12, -1e-8, -1e-4, 1e-2, -0.1, 1.0, -1.0, -1.0 + 0.02j, 1e-5j, 10j, -10.0, -100.0)


@pytest.mark.parametrize("z", Z_POINTS, ids=str)
def test_phi_functions_match_mpmath(z):
    """Contour average phi_k(z), k = 0..3, equals the 50-digit phi_k within C gamma(M + k + 8) S_k(z)."""
    zz = jnp.asarray(z)
    phis = phi_functions(zz, n_max=3, n_points=M, radius=RADIUS)
    assert len(phis) == 4
    zmp = mp.mpc(z) if isinstance(z, complex) else mp.mpf(z)
    for k, phi in enumerate(phis):
        ref = complex(_mp_phi(k, zmp))
        got = complex(phi)
        assert phi.dtype == zz.dtype
        scale = abs(ref) if k == 0 else _contour_scale(k, z)
        n_ops = 2 if k == 0 else M + k + 8
        assert_roundoff(abs(got - ref), scale=scale, n_ops=n_ops, dtype="float64", label=f"phi{k}({z})")


def test_phi_functions_shape_dtype_vmap():
    """Each phi_k keeps the input shape; float32/float64/complex64/complex128 are preserved; vmap equals batch."""
    z = jnp.asarray([[-1.0, 0.0, 0.5], [-3.0, 2.0, -0.25]])
    for dt in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128):
        out = phi_functions(z.astype(dt), n_max=2, n_points=M, radius=RADIUS)
        assert len(out) == 3
        for p in out:
            assert p.shape == z.shape
            assert p.dtype == dt
    assert len(phi_functions(z, n_max=0, n_points=M, radius=RADIUS)) == 1
    full = phi_functions(z, n_max=3, n_points=M, radius=RADIUS)
    mapped = jax.vmap(lambda r: phi_functions(r, n_max=3, n_points=M, radius=RADIUS))(z)
    for a, b in zip(mapped, full, strict=True):
        assert_array_roundoff(a, b, n_ops=M + 11, dtype="float64", label="phi_vmap")


def test_phi_functions_jit_no_retrace():
    """Jitted phi functions equal eager ones and trace once for repeated equal-shape calls."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(z):
        return phi_functions(z, n_max=3, n_points=M, radius=RADIUS)

    f = jax.jit(run)
    for k in range(3):
        z = jnp.linspace(-2.0, 1.0, 5) + 0.1 * k
        for a, b in zip(f(z), phi_functions(z, n_max=3, n_points=M, radius=RADIUS), strict=True):
            assert_array_roundoff(a, b, n_ops=M + 11, dtype="float64", label="phi_jit")


@pytest.mark.slow  # 15.0 s measured (contract section 10: tests over 10 s are marked slow)
def test_phi_functions_grads():
    """phi_k is entire, so the contour average is differentiable: check_grads (fwd and rev, order 1) in z."""

    def f(z):
        return jnp.stack(phi_functions(jnp.asarray(z), n_max=3, n_points=M, radius=RADIUS))

    check_grads(f, (jnp.asarray([-2.0, -0.3, 0.0, 0.7]),), order=1, modes=("fwd", "rev"))
    check_grads(f, (jnp.asarray([-1.0 + 0.5j, 0.2j]),), order=1, modes=("fwd", "rev"))


def test_phi_recurrence():
    """Recurrence of the phi functions (Hochbruck and Ostermann 2010): z phi_{k+1}(z) = phi_k(z) - 1/k!."""
    z = jnp.asarray([-3.0, -0.5, 0.25, 1.5])
    phis = phi_functions(z, n_max=3, n_points=M, radius=RADIUS)
    fact = (1.0, 1.0, 2.0)
    for k in range(3):
        lhs = z * phis[k + 1]
        rhs = phis[k] - 1.0 / fact[k]
        scale = float(jnp.max(jnp.abs(phis[k]))) + 1.0
        assert_roundoff(float(jnp.max(jnp.abs(lhs - rhs))), scale=scale, n_ops=M + 12, dtype="float64", label=f"rec{k}")


# ---------------------------------------------------------------- ValueError rules


def _phi(**kw):
    args = {"n_max": 3, "n_points": M, "radius": RADIUS, **kw}
    return lambda: phi_functions(jnp.asarray([0.0]), **args)


INVALID = [
    ("phi_n_max_negative", _phi(n_max=-1), "n_max"),
    ("phi_n_max_above_3", _phi(n_max=4), "n_max"),
    ("phi_n_points_below_8", _phi(n_points=6), "n_points"),
    ("phi_n_points_odd", _phi(n_points=33), "n_points"),
    ("phi_radius_zero", _phi(radius=0.0), "radius"),
    ("phi_radius_negative", _phi(radius=-1.0), "radius"),
]
for _cls in STEPPERS:
    INVALID += [
        (f"{_cls.__name__}_n_points_below_8", lambda c=_cls: _stepper(c, LAM, n_points=4), "n_points"),
        (f"{_cls.__name__}_n_points_odd", lambda c=_cls: _stepper(c, LAM, n_points=9), "n_points"),
        (f"{_cls.__name__}_radius_zero", lambda c=_cls: _stepper(c, LAM, radius=0.0), "radius"),
        (f"{_cls.__name__}_radius_negative", lambda c=_cls: _stepper(c, LAM, radius=-0.5), "radius"),
    ]


@pytest.mark.parametrize(("rule", "build", "match"), INVALID, ids=[r[0] for r in INVALID])
def test_invalid_config_raises(rule, build, match):
    """Section 2.2 ValueError table: n_max outside [0, 3], n_points < 8 or odd, radius <= 0."""
    with pytest.raises(ValueError, match=match):
        build()


# ---------------------------------------------------------------- steppers


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_one_step_matches_cox_matthews(cls):
    """One ETD step equals Cox and Matthews (2002) evaluated with 50-digit phi functions, per component."""
    y0 = jnp.asarray(Y0)
    y1, ss = _one_step(cls, LAM, y0, _params())
    assert isinstance(ss, ETDCoefficients)
    for i in range(len(LAM)):
        ref, scale = _mp_step(cls.__name__, LAM[i], Y0[i], T0, DT, PARAMS["a"], PARAMS["b"], PARAMS["w"])
        assert_roundoff(
            float(y1[i]) - ref, scale=scale, n_ops=M + 10 * cls.order, dtype="float64", label=f"{cls.__name__}[{i}]"
        )


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_exact_for_constant_forcing(cls):
    """Variation of constants: for y' = lam y + b every ETD method returns e^z y + dt phi_1(z) b exactly."""
    lam = (-2.0, -0.5, -8.0, 3.0)
    y0 = jnp.asarray(Y0)
    y1, _ = _one_step(cls, lam, y0, _params(a=0.0, w=0.0))
    for i in range(len(lam)):
        z = mp.mpf(lam[i]) * DT
        e_y = mp.exp(z) * Y0[i]
        forced = mp.mpf(DT) * _mp_phi(1, z) * PARAMS["b"]
        assert_roundoff(
            float(y1[i]) - float(e_y + forced),
            scale=float(abs(e_y) + abs(forced)),
            n_ops=M + 10 * cls.order,
            dtype="float64",
            label=f"{cls.__name__}_const[{i}]",
        )


_KUTTA3 = (((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (-1.0, 2.0, 0.0)), (1 / 6, 2 / 3, 1 / 6), (0.0, 0.5, 1.0))
_RK_OF = {
    ETD1: (FORWARD_EULER.a, FORWARD_EULER.b, FORWARD_EULER.c),
    ETDRK2: (SSPRK2_TABLEAU.a, SSPRK2_TABLEAU.b, SSPRK2_TABLEAU.c),
    ETDRK3: _KUTTA3,
    ETDRK4: (RK4_CLASSICAL.a, RK4_CLASSICAL.b, RK4_CLASSICAL.c),
}


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_zero_linear_part_is_runge_kutta(cls):
    """At L = 0 (phi_k(0) = 1/k!) ETD1, ETDRK2, ETDRK3, ETDRK4 are Euler, Heun, Kutta-3 and classical RK4."""
    a, b, c = _RK_OF[cls]
    y = np.asarray(Y0)

    def f(u, t):
        return PARAMS["a"] * u * u + PARAMS["b"] * np.cos(PARAMS["w"] * t)

    ks = []
    for i in range(len(b)):
        ks.append(f(y + DT * sum(a[i][j] * ks[j] for j in range(i)), T0 + c[i] * DT))
    ref = y + DT * sum(bi * k for bi, k in zip(b, ks, strict=True))
    scale = float(np.max(np.abs(y) + DT * sum(abs(bi) * np.abs(k) for bi, k in zip(b, ks, strict=True))))
    y1, _ = _one_step(cls, (0.0,) * len(Y0), jnp.asarray(Y0), _params())
    assert_roundoff(
        float(np.max(np.abs(np.asarray(y1) - ref))),
        scale=scale,
        n_ops=M + 10 * cls.order,
        dtype="float64",
        label=f"{cls.__name__}_rk",
    )


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_shapes_dtypes_vmap_jit(cls):
    """Coefficient count and shapes; PyTree states; vmap equals a loop; jit equals eager; float32 stays float32."""
    lam = jnp.asarray(LAM)
    model = _Quadratic(lam=lam)
    st = _stepper(cls, lam)
    p = _params()
    y0 = jnp.asarray(Y0)
    ss = st.init(model, y0, T0, DT, p)
    assert len(ss.values) == N_VALUES[cls]
    assert all(v.shape == lam.shape for v in ss.values)
    eager = st.step(model, y0, ss, T0, DT, p)[0]
    jitted = eqx.filter_jit(st.step)(model, y0, ss, T0, DT, p)[0]
    assert_array_roundoff(jitted, eager, n_ops=M + 10 * cls.order, dtype="float64", label=f"{cls.__name__}_jit")
    batch = jnp.stack([y0, 0.5 * y0, -y0])
    mapped = jax.vmap(lambda s: st.step(model, s, ss, T0, DT, p)[0])(batch)
    for r in range(batch.shape[0]):
        loop = st.step(model, batch[r], ss, T0, DT, p)[0]
        assert_array_roundoff(mapped[r], loop, n_ops=M + 10 * cls.order, dtype="float64", label=f"{cls.__name__}_vmap")
    # float32 state, eigenvalues and parameters with a Python-float dt stay float32
    lam32 = lam.astype(jnp.float32)
    st32 = _stepper(cls, lam32)
    p32 = _params("float32")
    ss32 = st32.init(_Quadratic(lam=lam32), y0.astype(jnp.float32), T0, DT, p32)
    assert all(v.dtype == jnp.float32 for v in ss32.values)
    y32 = st32.step(_Quadratic(lam=lam32), y0.astype(jnp.float32), ss32, T0, DT, p32)[0]
    assert y32.dtype == jnp.float32
    assert_array_roundoff(y32, eager, n_ops=M + 10 * cls.order, dtype="float32", label=f"{cls.__name__}_f32")
    # PyTree state: each leaf advanced with the same coefficients
    tree = {"u": jnp.asarray([1.0, -0.5, 0.25, 2.0]), "v": jnp.asarray([0.0, 1.0, -1.0, 0.5])}
    rot = _Rotation(lam=lam)
    sst = st.init(rot, tree, 0.0, DT, p)
    out = st.step(rot, tree, sst, 0.0, DT, p)[0]
    assert set(out) == {"u", "v"}
    assert out["u"].shape == (4,)
    assert out["v"].dtype == jnp.float64


def test_pytree_step_matches_array_step():
    """A PyTree state {u, v} gives the same ETDRK4 step as the stacked array state (leafwise coefficients)."""

    class _Stacked(AbstractModel[Any]):
        metadata: ClassVar[SolverMetadata] = _META
        lam: Any

        def explicit_rhs(self, s, t, params):
            return jnp.stack([-s[1], 0.5 * s[0]])

        def implicit_rhs(self, s, t, params):
            return self.lam * s

        def max_stable_dt(self, s, params):
            return 1.0

        def conserved_totals(self, s):
            return jnp.zeros((0,), s.dtype)

        def ops_per_step(self):
            return 8

    lam = jnp.asarray(LAM)
    u, v = jnp.asarray([1.0, -0.5, 0.25, 2.0]), jnp.asarray([0.0, 1.0, -1.0, 0.5])
    st = _stepper(ETDRK4, lam)
    tree_out = st.step(
        _Rotation(lam=lam), {"u": u, "v": v}, st.init(_Rotation(lam=lam), {"u": u, "v": v}, 0.0, DT, {}), 0.0, DT, {}
    )[0]
    arr = jnp.stack([u, v])
    arr_out = st.step(_Stacked(lam=lam), arr, st.init(_Stacked(lam=lam), arr, 0.0, DT, {}), 0.0, DT, {})[0]
    assert_array_roundoff(
        jnp.stack([tree_out["u"], tree_out["v"]]), arr_out, n_ops=M + 40, dtype="float64", label="tree"
    )


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_step_grads(cls):
    """One step is differentiable in the state, the params and (through the contour average) the eigenvalues."""
    lam = jnp.asarray(LAM)
    model = _Quadratic(lam=lam)

    def wrt_state_params(s, a, b):
        st = _stepper(cls, lam)
        p = {"a": a, "b": b, "w": jnp.asarray(PARAMS["w"])}
        return st.step(model, s, st.init(model, s, T0, DT, p), T0, DT, p)[0]

    check_grads(
        wrt_state_params,
        (jnp.asarray(Y0), jnp.asarray(PARAMS["a"]), jnp.asarray(PARAMS["b"])),
        order=1,
        modes=("fwd", "rev"),
    )

    def wrt_eigenvalues(ev):
        st = _stepper(cls, ev)
        p = _params()
        y0 = jnp.asarray(Y0)
        return st.step(model, y0, st.init(model, y0, T0, DT, p), T0, DT, p)[0]

    check_grads(wrt_eigenvalues, (lam,), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize("cls", STEPPERS, ids=lambda c: c.__name__)
def test_step_no_retrace(cls):
    """Repeated jitted init+step calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    model = _Quadratic(lam=jnp.asarray(LAM))

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(st, s, t, dt, p):
        return st.step(model, s, st.init(model, s, t, dt, p), t, dt, p)[0]

    f = eqx.filter_jit(run)
    for k in range(3):
        f(
            _stepper(cls, jnp.asarray(LAM) * (1.0 + k)),
            jnp.asarray(Y0) * k,
            jnp.asarray(0.1 * k),
            jnp.asarray(DT),
            _params(),
        )


# ---------------------------------------------------------------- check_linear_part


def test_check_linear_part():
    """Defect max |implicit_rhs(s) - L s|: 0 for a consistent model, max |(lam - mu) s| for an inconsistent L."""
    lam = jnp.asarray(LAM)
    s = jnp.asarray(Y0)
    model = _Quadratic(lam=lam)
    p = _params()
    ok = check_linear_part(model, DiagonalLinearOperator(lam), s, T0, p)
    assert ok.shape == ()
    assert_roundoff(float(ok), scale=float(jnp.max(jnp.abs(lam * s))), n_ops=2, dtype="float64", label="clp_ok")
    mu = lam + jnp.asarray([0.0, 0.1, 0.0, -0.3])
    bad = check_linear_part(model, DiagonalLinearOperator(mu), s, T0, p)
    expected = float(np.max(np.abs((np.asarray(LAM) - np.asarray(mu)) * np.asarray(Y0))))
    assert_roundoff(
        float(bad) - expected, scale=float(jnp.max(jnp.abs(mu * s))), n_ops=2, dtype="float64", label="clp_bad"
    )
    jitted = eqx.filter_jit(check_linear_part)(model, DiagonalLinearOperator(mu), s, T0, p)
    assert_roundoff(float(jitted) - float(bad), scale=expected, n_ops=2, dtype="float64", label="clp_jit")
    tree = {"u": s, "v": 2.0 * s}
    tree_bad = check_linear_part(_Rotation(lam=lam), DiagonalLinearOperator(mu), tree, 0.0, p)
    assert_roundoff(float(tree_bad) - 2.0 * expected, scale=2.0 * expected, n_ops=2, dtype="float64", label="clp_tree")
    f32 = check_linear_part(
        _Quadratic(lam=lam.astype(jnp.float32)),
        DiagonalLinearOperator(mu.astype(jnp.float32)),
        s.astype(jnp.float32),
        T0,
        p,
    )
    assert f32.dtype == jnp.float32
