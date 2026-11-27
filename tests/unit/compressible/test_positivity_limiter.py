"""Unit tests of the Zhang-Shu positivity-preserving scaling limiter (contract docs/design/phase-04.md section 7).

Laws checked: the two-point Gauss-Lobatto decomposition ``u_bar = (u^+_{i-1/2} + u^-_{i+1/2})/2`` is preserved by the
scaling ``u_bar + theta (q - u_bar)``; concavity of ``p`` in the conservative variables gives limited face pressures
``>= eps_c`` (Zhang and Shu 2010 doi:10.1016/j.jcp.2010.08.016; Zhang and Shu 2011 doi:10.1098/rspa.2011.0153);
inactive cells keep their faces bitwise. No reference key is used.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.compressible.eos import IdealGas
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.fv.laws import Euler1D
from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
LAWS = {1: Euler1D(GAMMA), 2: EulerSweep2D(eos=EOS), 3: EulerSweep3D(eos=EOS)}
EPS = 1e-13  # the rows' floor scale
LIM = ZhangShuLimiter(EPS)


def _p(u):
    """Pressure (gamma - 1)(E - |m|^2/(2 rho)) in NumPy."""
    u = np.asarray(u, np.float64)
    return (GAMMA - 1.0) * (u[..., -1] - 0.5 * np.sum(u[..., 1:-1] ** 2, axis=-1) / u[..., 0])


def _cons(w):
    """Conserved image of primitive (rho, v..., p) in NumPy."""
    w = np.asarray(w, np.float64)
    rho, v, p = w[..., :1], w[..., 1:-1], w[..., -1:]
    return np.concatenate([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * np.sum(v * v, -1, keepdims=True)], -1)


def _line(ubar, left, right):
    """Assemble the limiter input from per-cell (average, left face, right face), cells ``j = 0..n+1``.

    Cell ``j`` owns ``w_plus[j - 1]`` (left face, ``j >= 1``) and ``w_minus[j]`` (right face, ``j <= n``); the
    left face of cell 0 and the right face of cell ``n + 1`` do not exist (contract section 7 layout).
    """
    ubar, left, right = (np.asarray(a, np.float64) for a in (ubar, left, right))
    return jnp.asarray(ubar), jnp.asarray(right[:-1]), jnp.asarray(left[1:])


@jax.jit
def _lim(cells, wm, wp):
    return LIM(LAWS[cells.shape[-1] - 2], cells, wm, wp)


def _smooth_line(ndim, n=12):
    """Smooth admissible averages with linear-reconstruction faces ``u_bar -+ slope/2`` (inactive limiter)."""
    x = (np.arange(n + 2) + 0.5) / n
    cols = [1.0 + 0.2 * np.sin(2 * np.pi * x + 0.3)]
    cols += [0.4 + 0.1 * np.cos(2 * np.pi * x + 0.5 * d) for d in range(ndim)]
    cols += [1.0 + 0.1 * np.cos(2 * np.pi * x + 2.0)]
    ubar = _cons(np.stack(cols, -1))
    slope = np.gradient(ubar, axis=0)
    return ubar, ubar - 0.5 * slope, ubar + 0.5 * slope


def test_degenerate_floor_uniform_state():
    """Section 7 degenerate floor: a uniform state with ``p = 1e-14 < eps`` gives ``theta = 0``.

    ``eps_c = p(u_bar)``; a face pressure below it by round-off (the last bits of a reconstruction) gives
    ``theta = 0``: the faces equal the average.
    """
    ubar1 = _cons(np.array([1.0, 0.0, 0.0, 1e-14]))
    ubar = np.tile(ubar1, (5, 1))
    dE = np.array([0.0, 0.0, 0.0, 4.0 * np.spacing(ubar1[-1])])
    left, right = ubar - dE, ubar + dE  # average exact; left face pressure below p(u_bar)
    assert np.all(_p(left) < _p(ubar))
    cells, wm, wp = _line(ubar, left, right)
    om, op, active = _lim(cells, wm, wp)
    assert np.all(np.asarray(active)[1:])  # every cell owning a left face fires on the degenerate floor
    np.testing.assert_array_equal(np.asarray(op), ubar[1:])  # theta = 0: the face is the average bitwise
    np.testing.assert_array_equal(np.asarray(om)[1:], ubar[1:-1])


def test_hand_case_negative_face_pressure():
    """Hand case, pressure step: face pressure ``p = 0.4 (1 - 1.125) = -0.05``.

    ``theta_p = (1 - eps_c)/(1 + 0.05)``, both faces scaled toward ``u_bar = (1, 0, 2.5)``; the limited face
    pressure is ``>= eps_c``; neighbours are inactive.
    """
    ubar = np.tile([1.0, 0.0, 2.5], (3, 1))
    left, right = ubar.copy(), ubar.copy()
    left[1], right[1] = [1.0, 1.5, 1.0], [1.0, -1.5, 4.0]
    assert_roundoff(float(_p(left[1])) + 0.05, scale=1.0 + 1.125, n_ops=4, dtype="float64", label="hand p_face")
    cells, wm, wp = _line(ubar, left, right)
    om, op, active = _lim(cells, wm, wp)
    np.testing.assert_array_equal(np.asarray(active), [False, True, False])
    theta = (1.0 - EPS) / 1.05
    want_l = ubar[1] + theta * (left[1] - ubar[1])
    want_r = ubar[1] + theta * (right[1] - ubar[1])
    assert_array_roundoff(np.asarray(op)[0], want_l, n_ops=10, dtype="float64", label="hand left face")
    assert_array_roundoff(np.asarray(om)[1], want_r, n_ops=10, dtype="float64", label="hand right face")
    p_l = float(_p(np.asarray(op)[0]))
    assert_roundoff(max(0.0, EPS - p_l), scale=2.5 + 1.125, n_ops=20, dtype="float64", label="p_face >= eps_c")
    np.testing.assert_array_equal(np.asarray(om)[0], ubar[0])  # inactive neighbour bitwise
    np.testing.assert_array_equal(np.asarray(op)[1], ubar[2])


def test_hand_case_negative_face_density():
    """Hand case, density step: faces ``rho = -0.2, 2.2`` around ``rho_bar = 1``.

    ``theta_rho = (1 - eps_c)/1.2``; the limited left face density is ``eps_c`` up to round-off and the pressure
    step then keeps ``p >= eps_c``.
    """
    w = np.array([1.0, 0.3, -0.2, 2.0])
    ubar = np.tile(_cons(w), (3, 1))
    left, right = ubar.copy(), ubar.copy()
    left[1, 0], right[1, 0] = -0.2, 2.2
    cells, wm, wp = _line(ubar, left, right)
    om, op, active = _lim(cells, wm, wp)
    assert bool(np.asarray(active)[1])
    lf, rf = np.asarray(op)[0], np.asarray(om)[1]
    assert_roundoff(0.5 * (lf[0] + rf[0]) - 1.0, scale=2.2, n_ops=10, dtype="float64", label="density average")
    assert_roundoff(max(0.0, EPS - lf[0]), scale=2.2, n_ops=10, dtype="float64", label="rho_face >= eps_c")
    assert_positive(np.array([_p(lf), _p(rf)]), scale=float(_p(ubar[1])), label="density hand p")


def _triple_line(t):
    """Three-cell line around the drawn cell: neighbours and their outer faces equal ``u_bar`` (admissible)."""
    ubar, um, up = (np.asarray(a, np.float64) for a in t)
    avg = np.stack([ubar, ubar, ubar])
    left, right = avg.copy(), avg.copy()
    left[1], right[1] = um, up
    return avg, left, right


LIM_WIDE = ZhangShuLimiter(1e-6)  # largest admissible eps: floor far above the round-off of p near eps_c


@jax.jit
def _lim_wide(cells, wm, wp):
    return LIM_WIDE(LAWS[cells.shape[-1] - 2], cells, wm, wp)


def _check_triple(t, ndim):
    avg, left, right = _triple_line(t)
    ubar = avg[1]
    faces_in = np.stack([left[1], right[1]])
    scale_u = float(np.max(np.abs(ubar)))
    for name, fn, eps in (("eps=1e-13", _lim, EPS), ("eps=1e-6", _lim_wide, 1e-6)):
        om, op, _ = fn(*_line(avg, left, right))
        faces = np.stack([np.asarray(op)[0], np.asarray(om)[1]])
        eps_c = min(eps, ubar[0], float(_p(ubar)))
        # two-point decomposition kept: (u^+ + u^-)/2 = u_bar
        assert_roundoff(
            float(np.max(np.abs(0.5 * (faces[0] + faces[1]) - ubar))),
            scale=scale_u,
            n_ops=10,
            dtype="float64",
            label=f"{ndim}D {name} average",
        )
        # theta in [0, 1]: every component moves toward u_bar and not past it
        d_in, d_out = faces_in - ubar, faces - ubar
        assert np.all(d_in * d_out >= 0.0)
        excess = float(np.max(np.abs(d_out) - np.abs(d_in)))
        assert_roundoff(max(0.0, excess), scale=scale_u, n_ops=10, dtype="float64", label=f"{ndim}D {name} theta")
        # admissible: rho > 0 and p >= eps_c up to the round-off of p = (gamma - 1)(E - |m|^2/(2 rho))
        assert_positive(faces[:, 0], scale=float(ubar[0]), label=f"{ndim}D {name} rho_face")
        kin = 0.5 * np.sum(faces[:, 1:-1] ** 2, axis=-1) / faces[:, 0]
        scale_p = float(np.max(np.abs(faces[:, -1]) + kin))
        short = float(np.max(eps_c - _p(faces)))
        assert_roundoff(max(0.0, short), scale=scale_p, n_ops=20, dtype="float64", label=f"{ndim}D {name} p>=eps_c")
        if eps == 1e-6:
            assert_positive(_p(faces), scale=float(_p(ubar)), label=f"{ndim}D {name} p_face")


@given(S.gas_face_triples(1))
def test_limited_faces_admissible_1d(t):
    """Zhang-Shu 2010: limited faces of any face pair around an admissible average are admissible (1D Euler)."""
    _check_triple(t, 1)


@given(S.gas_face_triples(2))
def test_limited_faces_admissible_2d(t):
    """Zhang-Shu 2010: limited faces of any face pair around an admissible average are admissible (2D sweep)."""
    _check_triple(t, 2)


@given(S.gas_face_triples(3))
def test_limited_faces_admissible_3d(t):
    """Zhang-Shu 2010: limited faces of any face pair around an admissible average are admissible (3D sweep)."""
    _check_triple(t, 3)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_smooth_data_inactive_bitwise(ndim):
    """Inactive on smooth flow (P04-C08): ``active == False`` and bitwise unchanged faces.

    Admissible linear-reconstruction faces; ``jnp.where(theta < 1, limited, original)`` returns them bitwise.
    """
    ubar, left, right = _smooth_line(ndim)
    cells, wm, wp = _line(ubar, left, right)
    om, op, active = _lim(cells, wm, wp)
    assert active.shape == (ubar.shape[0],)
    assert not bool(np.any(np.asarray(active)))
    np.testing.assert_array_equal(np.asarray(om), np.asarray(wm))
    np.testing.assert_array_equal(np.asarray(op), np.asarray(wp))


def _mixed_line(ndim):
    """Smooth line with two cells forced active (negative face density and negative face pressure).

    The density-limited cell is at rest (zero momenta), so its limited face ``rho = eps_c`` does not carry a
    kinetic energy ``|m|^2/(2 eps_c)``: the output stays a well-conditioned function of the input.
    """
    ubar, left, right = _smooth_line(ndim, n=6)
    for a in (ubar, left, right):
        a[2, 1:-1] = 0.0
    left[2, 0], right[2, 0] = -0.1 * ubar[2, 0], 2.1 * ubar[2, 0]
    kick = np.zeros(ndim + 2)
    kick[1] = 1.2 * np.sqrt(2.0 * ubar[5, 0] * ubar[5, -1])  # |m|^2/(2 rho) > E on the left face
    left[5] += kick
    right[5] -= kick
    return ubar, left, right


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype-generic: float32 stays float32; jit equals eager; vmap over lines equals the per-line call.

    Uses ``eps = 1e-6``: a floor below the round-off of ``rho_bar - eps_c`` (``eps = 1e-13`` against the float32
    unit round-off 6e-8) is not representable, and the limited face density then rounds to 0 (module limitation).
    """
    dname = jnp.dtype(dtype).name
    ubar, left, right = _mixed_line(2)
    args = tuple(a.astype(dtype) for a in _line(ubar, left, right))
    law = LAWS[2]
    lim = LIM_WIDE
    eager = lim(law, *args)
    jitted = eqx.filter_jit(lim)(law, *args)
    assert np.asarray(eager[2]).tolist() == [False, False, True, False, False, True, False, False]
    for a, b in zip(eager[:2], jitted[:2], strict=True):
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert a.shape == (7, 4)
        assert_array_roundoff(b, a, n_ops=40, dtype=dname, label=f"{dname} jit")
    assert eager[2].dtype == jnp.bool_
    stacked = tuple(jnp.stack([a, a * 1.1]) for a in args)
    batch = jax.vmap(lambda c, m, p: lim(law, c, m, p))(*stacked)
    assert batch[0].shape == (2, 7, 4)
    single = lim(law, *(a * 1.1 for a in args))
    assert_array_roundoff(batch[0][1], single[0], n_ops=40, dtype=dname, label=f"{dname} vmap minus")
    assert_array_roundoff(batch[1][1], single[1], n_ops=40, dtype=dname, label=f"{dname} vmap plus")
    if dtype == jnp.float32:
        ref = lim(law, *_line(ubar, left, right))
        assert_array_roundoff(eager[0], ref[0], n_ops=40, dtype=dname, label="float32 vs float64")


def test_no_retracing():
    """Static configuration: repeated calls with equal shapes trace once."""
    ubar, left, right = _mixed_line(3)
    args = _line(ubar, left, right)

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(c, m, p):
        return LIM(LAWS[3], c, m, p)

    fj = jax.jit(f)
    for k in range(3):
        fj(*(a * (1.0 + 0.01 * k) for a in args))


@pytest.mark.parametrize("ndim", [1, 3])
def test_check_grads(ndim):
    """Section 11: piecewise differentiable; check_grads (fwd and rev, order 1) away from the activation kinks.

    Whole line: inactive cells (identity branch) and the pressure-active cell. Density-active cell: with respect to
    the density and energy components only (momenta held at 0), because a face limited to ``rho = eps_c`` has
    ``d^2 p/dm^2 = -(gamma - 1)/eps_c``, far beyond the reach of a finite-difference check.
    """
    ubar, left, right = _mixed_line(ndim)
    law = LAWS[ndim]
    j = jnp.asarray
    pres = [a.copy() for a in (ubar, left, right)]
    pres[1][2], pres[2][2] = ubar[2], ubar[2]  # density cell made inactive: whole-line check
    check_grads(lambda c, m, p: LIM(law, j(c), j(m), j(p))[:2], _line(*pres), order=1, modes=["fwd", "rev"])
    cells, wm, wp = _line(ubar, left, right)
    keep = np.array([0, ndim + 1])

    def dens(x):
        c, m, p = (j(a).at[:, keep].set(xa) for a, xa in zip((cells, wm, wp), x, strict=True))
        return LIM(law, c, m, p)[:2]

    check_grads(
        lambda a, b, c: dens((a, b, c)), (cells[:, keep], wm[:, keep], wp[:, keep]), order=1, modes=["fwd", "rev"]
    )


@pytest.mark.parametrize(
    ("rule", "eps"),
    [("eps_zero", 0.0), ("eps_negative", -1e-13), ("eps_above_1e-6", 2e-6)],
)
def test_invalid_config_raises(rule, eps):
    """Section 2.3 rule: ZhangShuLimiter ``eps <= 0`` or ``eps > 1e-6`` raises ValueError."""
    with pytest.raises(ValueError, match=r"eps must satisfy 0 < eps <= 1e-6"):
        ZhangShuLimiter(eps)


def test_float_config_and_bounds():
    """Static float configuration: the floor is stored as a float; the bound ``eps = 1e-6`` itself is allowed."""
    assert isinstance(ZhangShuLimiter(1e-6).eps, float)
    assert ZhangShuLimiter(1e-13).eps == EPS
