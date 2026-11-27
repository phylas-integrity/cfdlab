"""P05-C05: Rhie-Chow interpolation removes the pressure checkerboard (contract docs/design/phase-05.md section 10).

Collocated finite volume with Rhie-Chow face fluxes (Rhie and Chow 1983, doi:10.2514/3.8284) and the unrelaxed
coefficient ``d = 1/a_P`` (Majumdar 1988, doi:10.1080/10407788808913607), driven by SIMPLE (Patankar and
Spalding 1972, doi:10.1016/0017-9310(72)90054-3) and SIMPLEC (van Doormaal and Raithby 1984,
doi:10.1080/01495728408961817) on the periodic 16 x 16 steady forced Taylor-Green case (Taylor and Green 1937,
doi:10.1098/rspa.1937.0036), ``nu = 0.2`` (amendment 11),
``f = 2 nu (sin x cos y, -cos x sin y)`` (amendment 9: the test
builds the right-hand side), dense LU for both linear solves inside SIMPLE. Claims: the correction operator's
kernel is the constants only; a checkerboard start converges to round-off amplitude; the converged state does
not depend on the relaxation factors (the difference vanishes linearly with the iteration tolerance). Negative
controls use test-local SIMPLE loops: linear interpolation of the face velocity (no Rhie-Chow) keeps the
checkerboard, and the relaxed coefficient ``alpha_u / a_P`` keeps a relaxation dependence.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.incompressible.collocated import make_collocated, rhie_chow_flux
from cfdlab.incompressible.simple import SIMPLE
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.tolerances import (
    assert_convergence_order,
    assert_roundoff,
    assert_within_band,
    roundoff_atol,
)

pytestmark = pytest.mark.unit

F64 = jnp.float64
N = 16
NU = 0.2  # amendment 11: iteration radius 1.0098 to 1.0740 at nu = 0.1, 0.9525 to 0.9737 at nu = 0.2
SIMPLE_TOLS = (1.0e-7, 1.0e-9, 1.0e-11)  # requested iteration tolerances (solver configuration)
RELAX_PAIRS = ((0.7, 0.3), (0.6, 0.4), (0.8, 0.2))
MAX_ITER = 1000
CB_AMPLITUDE = 0.1
CB_BAND = 0.05  # negative-control band of P05-C05 (step-0 decision list, docs/decisions/references.md)


def _checkerboard():
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return jnp.asarray((-1.0) ** (i + j))


def _case(p0=None):
    """Model, start state (Taylor-Green cells, exact face fluxes, pressure p0) and forced params."""
    m = make_collocated(shape=(N, N))
    c = m.grid.coordinates("cell").astype(F64)
    x, y = c[..., 0], c[..., 1]
    h = m.grid.spacing[0]
    u, v = jnp.sin(x) * jnp.cos(y), -jnp.cos(x) * jnp.sin(y)
    fe = jnp.sin(x + h / 2) * jnp.cos(y)
    fn = -jnp.cos(x) * jnp.sin(y + h / 2)
    p = jnp.zeros_like(u) if p0 is None else p0
    return m, (u, v, p, fe, fn), {"nu": NU, "force": (2 * NU * u, 2 * NU * v)}


def _simple(variant, relax=(0.7, 0.3), tol=SIMPLE_TOLS[-1]):
    lu = DenseLU(throw=False)
    return SIMPLE(
        variant=variant,
        relax_u=relax[0],
        relax_p=relax[1],
        momentum_solver=lu,
        pressure_solver=lu,
        tol=tol,
        max_iter=MAX_ITER,
    )


def _east(a):
    return jnp.roll(a, -1, 0)


def _north(a):
    return jnp.roll(a, -1, 1)


def _matrix(fun):
    """Dense matrix of a linear map on (N, N) cell arrays."""
    return np.asarray(jax.jacfwd(lambda z: fun(z.reshape(N, N)).ravel())(jnp.zeros(N * N, F64)))


def _null_count(mat):
    """Count the singular values at round-off of the largest (constants: n_ops = 5)."""
    sv = np.linalg.svd(mat, compute_uv=False)
    atol = roundoff_atol(5, float(sv[0]), F64)
    return int(np.sum(sv <= atol)), sv, atol


def _local_simple(m, s0, params, relax, flux_kind, tol, max_iter=MAX_ITER):
    """Test-local SIMPLE loop (dense solves) with a replaceable face flux, for the negative controls.

    ``flux_kind = "linear"``: ``F* = bar(u*)`` and the correction ``F = F* - bar(d' grad_c p')`` (no Rhie-Chow;
    wide-stencil correction operator ``D bar(d' G_c)`` with the checkerboards in its kernel; minimum-norm
    solve). ``flux_kind = "rc_relaxed"``: Rhie-Chow with the relaxed coefficient ``alpha_u / a_P`` (the
    coefficient that Majumdar 1988 shows makes the fixed point depend on the relaxation).
    """
    hx, hy = m.grid.spacing
    au, ap = relax
    k = (1 - au) / au
    fx, fy = params["force"]

    @jax.jit
    def step(s):
        u, v, p, fe, fn = s
        op, a_p = m.momentum_operator((fe, fn), params)
        mat = op.as_matrix() + jnp.diag(k * a_p.ravel())
        gx, gy = m.central_gradient(p)
        us = jnp.linalg.solve(mat, (fx - gx + k * a_p * u).ravel()).reshape(N, N)
        vs = jnp.linalg.solve(mat, (fy - gy + k * a_p * v).ravel()).reshape(N, N)
        dp = au / a_p
        de, dn = 0.5 * (dp + _east(dp)), 0.5 * (dp + _north(dp))
        if flux_kind == "linear":
            fes, fns = 0.5 * (us + _east(us)), 0.5 * (vs + _north(vs))

            def corr(q):
                qx, qy = m.central_gradient(q)
                return 0.5 * (dp * qx + _east(dp * qx)), 0.5 * (dp * qy + _north(dp * qy))
        else:
            fes, fns = rhie_chow_flux(us, vs, p, dp, m.grid)

            def corr(q):
                return de * (_east(q) - q) / hx, dn * (_north(q) - q) / hy

        def div(a, b):
            return (a - jnp.roll(a, 1, 0)) / hx + (b - jnp.roll(b, 1, 1)) / hy

        amat = jax.jacfwd(lambda z: div(*corr(z.reshape(N, N))).ravel())(jnp.zeros(N * N, F64))
        pc = jnp.linalg.lstsq(amat, div(fes, fns).ravel())[0].reshape(N, N)
        cx, cy = corr(pc)
        gpx, gpy = m.central_gradient(pc)
        new = (us - dp * gpx, vs - dp * gpy, p + ap * pc, fes - cx, fns - cy)
        op2, _ = m.momentum_operator(new[3:], params)
        g2 = m.central_gradient(new[2])
        res = jnp.maximum(
            jnp.maximum(jnp.max(jnp.abs(op2.mv(new[0]) + g2[0] - fx)), jnp.max(jnp.abs(op2.mv(new[1]) + g2[1] - fy))),
            jnp.max(jnp.abs(div(new[3], new[4]))),
        )
        return new, res

    s = s0
    for _ in range(max_iter):
        s, res = step(s)
        if float(res) <= tol:
            break
    return s


def _amplitude(p):
    return abs(float(jnp.mean(p * _checkerboard())))


def test_correction_operator_null_space():
    """Rhie-Chow correction operator sum_f d_f (p_N - p_P)/h^2 has the constants as its only kernel (P05-C05).

    Negative control: the linear-interpolation operator D(bar(d G_c p)) also annihilates the three
    checkerboards (-1)^i, (-1)^j, (-1)^(i+j), so its kernel is four-dimensional.
    """
    m, s0, params = _case()
    res = _simple("simple").solve(m, s0, params)
    assert bool(res.converged)
    _, a_p = m.momentum_operator(res.state[3:], params)
    d = 1.0 / a_p
    d_face = (0.5 * (d + _east(d)), 0.5 * (d + _north(d)))
    op = m.pressure_correction_operator(d_face)
    count, sv, atol = _null_count(_matrix(op.mv))
    assert count == 1
    assert float(sv[-2]) > 1.0e3 * atol  # the next singular value is far above round-off
    assert_roundoff(float(sv[-1]), scale=float(sv[0]), n_ops=5, dtype=F64, label="rc_null_constant")
    hx, hy = m.grid.spacing

    def linear(q):
        qx, qy = m.central_gradient(q)
        fe, fn = 0.5 * (d * qx + _east(d * qx)), 0.5 * (d * qy + _north(d * qy))
        return (fe - jnp.roll(fe, 1, 0)) / hx + (fn - jnp.roll(fn, 1, 1)) / hy

    count_lin, _, _ = _null_count(_matrix(linear))
    assert count_lin == 4


@pytest.mark.parametrize("variant", ["simple", "simplec"])
def test_no_checkerboard(variant):
    """A pressure checkerboard 0.1 (-1)^(i+j) decays to round-off under Rhie-Chow SIMPLE (Rhie and Chow 1983).

    Negative control (test-local loop, linear face interpolation): the amplitude stays 0.1 because the
    checkerboard lies in the kernel of the wide-stencil correction operator and the central gradient.
    """
    m, s0, params = _case(CB_AMPLITUDE * _checkerboard())
    res = _simple(variant).solve(m, s0, params)
    assert bool(res.converged)
    p = res.state[2]
    assert_roundoff(
        _amplitude(p), scale=float(jnp.max(jnp.abs(p))), n_ops=N * N, dtype=F64, label=f"checkerboard_{variant}"
    )
    s_lin = _local_simple(m, s0, params, (0.7, 0.3), "linear", SIMPLE_TOLS[0], max_iter=60)
    assert_within_band(
        _amplitude(s_lin[2]), ref=CB_AMPLITUDE, band=CB_BAND, label="checkerboard_no_rc", band_kind="proposed"
    )


def _max_diff(states):
    """Maximum state difference over all pairs of converged states (every component)."""
    return max(
        float(jnp.max(jnp.abs(a - b)))
        for k, s in enumerate(states)
        for r in states[k + 1 :]
        for a, b in zip(s, r, strict=True)
    )


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["simple", "simplec"])
def test_simple_independent_of_relaxation(variant):
    """With the unrelaxed coefficient the SIMPLE fixed point is independent of (alpha_u, alpha_p) (Majumdar 1988).

    The maximum state difference over the relaxation pairs vanishes linearly with the iteration tolerance.
    Negative control (test-local loop, Rhie-Chow with d = alpha_u / a_P): the difference does not vanish.
    """
    m, s0, params = _case()
    diffs = []
    for tol in SIMPLE_TOLS:
        results = [_simple(variant, relax, tol).solve(m, s0, params) for relax in RELAX_PAIRS]
        assert all(bool(r.converged) for r in results)
        diffs.append(_max_diff([r.state for r in results]))
    ref = float(jnp.max(jnp.abs(s0[0])))
    assert_convergence_order(
        SIMPLE_TOLS, diffs, expected=1.0, reference_abs=ref, label=f"simple_relax_independence_{variant}"
    )
    if variant == "simple":
        relaxed = [_local_simple(m, s0, params, relax, "rc_relaxed", SIMPLE_TOLS[-1]) for relax in RELAX_PAIRS[:2]]
        assert _max_diff(relaxed) > 1.0e6 * SIMPLE_TOLS[-1]


PISO_NU = 0.1  # PISO stays at nu = 0.1 (amendment 11 changes the SIMPLE fixed-point cases only)
PISO_CG_RTOL = 1.0e-13  # requested pressure CG tolerance (solver configuration)
PISO_CG_ATOL = 1.0e-13  # lineax tests componentwise in |b| and |y|: a zero absolute tolerance never converges here


def _linear_piso_step(m, s, s_prev, started, dt, cg):
    """Test-local PISO step without Rhie-Chow: F = bar(u_hat) - bar(d grad_c p), wide-stencil pressure operator.

    The pressure operator -D bar(d G_c) is symmetric positive semi-definite with the constant and the three
    checkerboards in its kernel; CG warm-started from p^n never changes those components.
    """
    import lineax as lx

    params = {"nu": PISO_NU}
    hx, hy = m.grid.spacing
    u, v, p, fe, fn = s
    uo, vo, _, feo, fno = s_prev
    beta = 1.5 if started else 1.0
    hu = (2 * u - 0.5 * uo if started else u) / dt
    hv = (2 * v - 0.5 * vo if started else v) / dt
    flux = (2 * fe - feo, 2 * fn - fno) if started else (fe, fn)
    op, a_p = m.momentum_operator(flux, params)
    a_t = a_p + beta / dt
    mat = op.as_matrix() + (beta / dt) * jnp.eye(N * N)
    gx, gy = m.central_gradient(p)
    us = jnp.linalg.solve(mat, (hu - gx).ravel()).reshape(N, N)
    vs = jnp.linalg.solve(mat, (hv - gy).ravel()).reshape(N, N)
    d = 1.0 / a_t

    def faces(q):
        qx, qy = m.central_gradient(q)
        return 0.5 * (d * qx + _east(d * qx)), 0.5 * (d * qy + _north(d * qy))

    def div(a, b):
        return (a - jnp.roll(a, 1, 0)) / hx + (b - jnp.roll(b, 1, 1)) / hy

    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    p_op = lx.FunctionLinearOperator(lambda q: -div(*faces(q)), jax.ShapeDtypeStruct((N, N), F64), tags=tags)
    for _ in range(2):
        u_hat = (hu - (mat @ us.ravel()).reshape(N, N) + a_t * us) / a_t
        v_hat = (hv - (mat @ vs.ravel()).reshape(N, N) + a_t * vs) / a_t
        fe_hat, fn_hat = 0.5 * (u_hat + _east(u_hat)), 0.5 * (v_hat + _north(v_hat))
        p = cg.solve(p_op, -div(fe_hat, fn_hat), x0=p).value
        cx, cy = faces(p)
        gx, gy = m.central_gradient(p)
        us, vs = u_hat - d * gx, v_hat - d * gy
        fe, fn = fe_hat - cx, fn_hat - cy
    return (us, vs, p, fe, fn)


@pytest.mark.slow
def test_no_checkerboard_piso():
    """PISO with Rhie-Chow fluxes removes a 0.1 (-1)^(i+j) pressure checkerboard (Issa 1986; Rhie and Chow 1983).

    Periodic 16 x 16 Taylor-Green, p0 = p_TG + 0.1 (-1)^(i+j), nu = 0.1, dt = h/16, 8 steps, 2 correctors,
    momentum DenseLU, pressure CG (relative 1e-13, absolute 1e-13, see PISO_CG_ATOL) warm-started from p^n.
    Negative control (test-local stepper, linear interpolation of d grad_c p): the amplitude stays 0.1.
    """
    from cfdlab.incompressible.piso import PISO
    from cfdlab.linalg.krylov import CG

    m, s, _ = _case()
    c = m.grid.coordinates("cell").astype(F64)
    p0 = 0.25 * (jnp.cos(2 * c[..., 0]) + jnp.cos(2 * c[..., 1])) + CB_AMPLITUDE * _checkerboard()
    s0 = (s[0], s[1], p0, s[3], s[4])
    params = {"nu": PISO_NU}
    dt = m.grid.spacing[0] / 16
    cg = CG(rtol=PISO_CG_RTOL, atol=PISO_CG_ATOL, max_steps=5000)
    piso = PISO(momentum_solver=DenseLU(throw=False), pressure_solver=cg, n_correctors=2)
    st, ss = s0, piso.init(m, s0, 0.0, dt, params)
    step = jax.jit(lambda a, b: piso.step(m, a, b, 0.0, dt, params))
    for _ in range(8):
        st, ss = step(st, ss)
    p = st[2]
    assert_roundoff(_amplitude(p), scale=float(jnp.max(jnp.abs(p))), n_ops=N * N, dtype=F64, label="checkerboard_piso")
    lin, prev = s0, s0
    for k in range(8):
        lin, prev = _linear_piso_step(m, lin, prev, k > 0, dt, cg), lin
    assert_within_band(
        _amplitude(lin[2]), ref=CB_AMPLITUDE, band=CB_BAND, label="checkerboard_piso_no_rc", band_kind="proposed"
    )
