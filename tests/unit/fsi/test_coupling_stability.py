"""P7F-C05: added-mass stability of Gauss-Seidel coupling and IQN-ILS (contract docs/design/phase-7F.md rev. 2).

Problem (section 8 C05, the C01 (b) channel): ``PotentialChannel`` on ``[0, 1] x [0, 1/4]`` (Q1 ``32 x 8``,
``rho_f = 1``) coupled to a clamped-clamped ``EulerBernoulliBeam`` of 32 elements (``h_s = 0.1``, ``EI = 1``),
``dt = 1e-3``, density ratios ``rho_s / rho_f in {100, 10, 1, 0.1, 0.01}``, one coupled step from a random
interface state, coupling relative tolerance ``C05_RTOL`` (1e-10).

Theory (Causin, Gerbeau and Nobile 2005, doi:10.1016/j.cma.2004.12.005). The step is affine in the iterate: the
fluid returns ``L = -rho_f M_A a`` with ``a = 2 ((x - x^n) / dt - v^n) / dt``, the beam (amendment 3, ``f = B L``)
returns ``x = P u^{n+1}`` with ``(M + dt^2 K / 4) dv = dt (B L - K (u^n + dt v^n / 2))``, so the Jacobian of the
Dirichlet-Neumann map is ``G = -rho_f S^{-1} M_A`` with ``S^{-1} = P (M + dt^2 K / 4)^{-1} B``. Gauss-Seidel
(``ConstantRelaxation(1)``) residuals obey ``r_k = G^k r_0`` and diverge iff ``rho_GS = rho(G) > 1``. IQN-ILS on an
affine map of dimension ``n_if`` converges in at most ``n_if + 1`` iterations (Degroote, Bathe and Vierendeels
2009, doi:10.1016/j.compstruc.2008.11.013, section 3.3).

The random datum (C01 (b) "random load ``normal(key(0))``"): the beam starts from a random displacement
``u^n ~ normal(key(0))`` at rest, so the first residual ``r_0 = F(x_0) - x_0`` is the response to the random
elastic load ``-K u^n``.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.base import FSIState
from cfdlab.fsi.beam import EulerBernoulliBeam
from cfdlab.fsi.closed_forms import channel_mode_added_mass
from cfdlab.fsi.coupling import COUPLING_ATOL, IQNILS, Aitken, ConstantRelaxation
from cfdlab.fsi.potential import PotentialChannel
from cfdlab.fsi.stepping import PartitionedFSIModel, PartitionedMidpoint
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_positive

pytestmark = pytest.mark.unit

LENGTH, HEIGHT = 1.0, 0.25
NX, NY = 32, 8
N_EL = 32
H_S, EI = 0.1, 1.0
RHO_F = 1.0
DT = 1e-3
RATIOS = (100.0, 10.0, 1.0, 0.1, 0.01)
C05_RTOL = 1e-10  # coupling solver setting of section 8 C05 (not an assertion tolerance)
MAX_ITER = 200  # section 8 C05
K_GS = 30  # max_iter_GS of the divergence test (section 8 C05)
PARAMS = None


def _channel(nx=NX, ny=NY):
    space = FunctionSpace(structured_quad_mesh((nx, ny), (0.0, 0.0), (LENGTH, HEIGHT)), 1)
    return PotentialChannel(space=space, rho_f=RHO_F, solver=DenseLU(throw=False))


def _beam(ratio):
    return EulerBernoulliBeam(N_EL, LENGTH, ratio * RHO_F * H_S, EI, "clamped-clamped")


def _gs_operator(ma, beam):
    """``G = -rho_f P (M + dt^2 K / 4)^{-1} B M_A`` in float64 NumPy (the Jacobian of the interface map)."""
    a = beam.mass_matrix() + (DT * DT / 4) * beam.stiffness_matrix()
    return -RHO_F * np.linalg.solve(a, beam.load_matrix())[0::2] @ ma


def _radius(ma, ratio):
    return float(np.max(np.abs(np.linalg.eigvals(_gs_operator(ma, _beam(ratio))))))


def _state(beam):
    u0 = jax.random.normal(jax.random.key(0), (beam.n_dof,), jnp.float64)
    ss = (u0, jnp.zeros_like(u0))
    return FSIState(fluid=jnp.zeros((beam.n_interface,), jnp.float64), structure=ss)


def _interface_map(fluid, beam, s):
    """``F(x) = P S(L(x))`` through the public partition API (the map of ``fsi.stepping``)."""
    xn = beam.interface_displacement(s.structure)

    def fmap(x):
        _, load = fluid.solve(s.fluid, xn, x, DT, PARAMS)
        return beam.interface_displacement(beam.solve(s.structure, load, DT, PARAMS))

    return fmap


def _coupled(fluid, beam, s, accelerator, max_iter):
    scale = float(jnp.linalg.norm(beam.interface_displacement(s.structure)))
    stepper = PartitionedMidpoint(
        accelerator=accelerator,
        adjoint_solver=DenseLU(throw=False),
        rtol=C05_RTOL,
        atol=COUPLING_ATOL * scale,
        max_iter=max_iter,
    )
    _, sol, _ = stepper.step_with_coupling(PartitionedFSIModel(fluid=fluid, structure=beam), s, 0.0, DT, PARAMS)
    return sol


@pytest.mark.slow  # measured 10.7 s, reruns 9.2 and 11.5 s (loaded laptop, 2026-11-30; idle re-time at step 23)
def test_gauss_seidel_radius_and_threshold():
    """Added-mass instability (Causin et al. 2005): ``rho_GS = rho_f lambda_max(S^{-1} M_A)`` and the threshold.

    (i) The assembled ``G`` is the Jacobian of the coupled interface map (forward mode through the partitions),
    to round-off of one fluid plus one structure solve. (ii) ``lambda_max(M_A)`` converges at order 2 (Q1, lumped
    wall mass) to the separation-of-variables first mode ``(L / pi) coth(pi H / L)`` over ``16 x 4, 32 x 8,
    64 x 16``, so the ``32 x 8`` operator used below carries the observed Q1 error. (iii) ``rho_GS`` decreases
    with ``r = rho_s / rho_f``; ``r*`` solves ``rho_GS(r*) = 1`` (brentq on the bracket ``[0.01, 100]``, whose ends
    straddle 1) and ``rho_GS > 1`` exactly for the ratios below ``r*``.
    """
    exact = channel_mode_added_mass(LENGTH, HEIGHT, 1)
    hs, errs, ma = [], [], None
    for nx in (16, 32, 64):
        m = np.asarray(_channel(nx, nx // 4).added_mass_operator())
        hs.append(LENGTH / nx)
        errs.append(abs(float(np.linalg.eigvalsh(m)[-1]) - exact))
        if nx == NX:
            ma = m
    assert ma is not None
    print(f"C05 lambda_max(M_A) errors {errs} vs continuous {exact:.6f}")
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=exact, label="c05.lambda_max_MA")

    fluid = _channel()
    for ratio in (RATIOS[0], RATIOS[-1]):
        beam = _beam(ratio)
        s = _state(beam)
        x0 = beam.predict(s.structure, DT)
        jac = np.asarray(jax.jacfwd(_interface_map(fluid, beam, s))(x0))
        n_ops = fluid.ops_per_solve() + beam.ops_per_solve()
        assert_array_roundoff(jac, _gs_operator(ma, beam), n_ops=n_ops, dtype="float64", label=f"c05.G_jac[{ratio}]")

    radii = [_radius(ma, r) for r in RATIOS]
    print(f"C05 rho_GS at {RATIOS}: {radii}")
    # RATIOS run from 100 down to 0.01, so rho_GS increases along the list
    assert_positive(np.diff(np.log(radii)), scale=1.0, label="c05.rho_GS_decreasing")
    assert_positive([radii[-1] - 1.0, 1.0 - radii[0]], scale=1.0, label="c05.bracket_straddles_1")
    r_star = brentq(lambda r: _radius(ma, r) - 1.0, RATIOS[-1], RATIOS[0])
    print(f"C05 r* = {r_star:.6f}")
    signs = [(rho - 1.0) * (r_star - r) for r, rho in zip(RATIOS, radii, strict=True)]
    assert_positive(signs, scale=1.0, label="c05.rho_GS_gt_1_iff_r_lt_rstar")


@pytest.mark.slow  # measured 15.3 s (loaded laptop, 2026-11-30; idle re-time at step 23)
def test_gauss_seidel_diverges_below_threshold():
    """Gauss-Seidel divergence below ``r*``, decided from ``rho_GS`` (power iteration bounds, no literal threshold).

    ``G = Q Lambda Q^{-1}`` (float64 eigen-decomposition, ``kappa_Q = cond_2(Q)``), ``c = Q^{-1} r_0`` and
    ``alpha = |c_1| / ||c||`` the share of the dominant eigenvalue: ``r_K = Q Lambda^K c`` gives
    ``(alpha / kappa_Q) rho_GS^K <= ||r_K|| / ||r_0|| <= kappa_Q rho_GS^K``. With ``K = 30``, every ratio with
    ``rho_GS > 1`` must not converge, must satisfy both bounds, and its lower bound must exceed 1 (diverged).
    Every ratio with ``rho_GS < 1`` must converge within ``K_conv = ceil(log(rtol / kappa_Q) / log(rho_GS))``.
    The equivalence ``diverged <=> r < r*`` then holds over the five ratios (``r*`` of the previous test).
    """
    fluid = _channel()
    ma = np.asarray(fluid.added_mass_operator())
    r_star = brentq(lambda r: _radius(ma, r) - 1.0, RATIOS[-1], RATIOS[0])
    for ratio in RATIOS:
        beam = _beam(ratio)
        s = _state(beam)
        lam, q = np.linalg.eig(_gs_operator(ma, beam))
        k = int(np.argmax(np.abs(lam)))
        rho, kappa = float(np.abs(lam[k])), float(np.linalg.cond(q))
        x0 = beam.predict(s.structure, DT)
        r0 = np.asarray(_interface_map(fluid, beam, s)(x0) - x0)
        c = np.linalg.solve(q, r0)
        alpha = float(np.abs(c[k]) / np.linalg.norm(c))
        r0_norm = float(np.linalg.norm(r0))
        print(f"C05 r={ratio}: rho_GS {rho:.6g}, kappa_Q {kappa:.6g}, alpha {alpha:.4g}, |r_0| {r0_norm:.4g}")
        if rho > 1.0:
            sol = _coupled(fluid, beam, s, ConstantRelaxation(1.0), K_GS)
            growth = float(sol.residual_norm) / r0_norm
            lower = math.log(alpha / kappa) + K_GS * math.log(rho)
            upper = math.log(kappa) + K_GS * math.log(rho)
            print(f"  GS K={K_GS}: |r_K|/|r_0| {growth:.4g}, bounds [{math.exp(lower):.4g}, {math.exp(upper):.4g}]")
            assert not bool(sol.converged)
            assert int(sol.n_iter) == K_GS
            assert_positive(
                [math.log(growth) - lower, upper - math.log(growth), lower],
                scale=K_GS * math.log(rho),
                label=f"c05.gs_diverges[{ratio}]",
            )
            diverged = True
        else:
            sol = _coupled(fluid, beam, s, ConstantRelaxation(1.0), MAX_ITER)
            k_conv = math.ceil(math.log(C05_RTOL / kappa) / math.log(rho))
            print(f"  GS converged {bool(sol.converged)} in {int(sol.n_iter)} iterations, K_conv {k_conv}")
            assert bool(sol.converged)
            assert int(sol.n_iter) <= k_conv
            diverged = False
        assert diverged == (ratio < r_star)


@pytest.mark.slow  # measured 41.0 s (loaded laptop, 2026-11-30; idle re-time at step 23)
def test_iqnils_iterations_bounded():
    """IQN-ILS on an affine map of dimension ``n_if`` converges in at most ``n_if + 1`` iterations (Degroote et al.

    2009, section 3.3: the least-squares update spans the Krylov space of ``G``). ``IQNILS(omega0 = 0.5,
    history = 32)`` keeps every column (``history >= n_if = 31``) and must converge at every ratio, including
    those where Gauss-Seidel diverges, with ``n_iter <= n_if + 1 = 32``. Aitken (``omega0 = 0.5``,
    ``omega_max = 1``) is printed for comparison, not asserted.
    """
    fluid = _channel()
    for ratio in RATIOS:
        beam = _beam(ratio)
        s = _state(beam)
        n_if = beam.n_interface
        sol = _coupled(fluid, beam, s, IQNILS(0.5, 32), MAX_ITER)
        ait = _coupled(fluid, beam, s, Aitken(0.5, 1.0), MAX_ITER)
        print(
            f"C05 r={ratio}: IQN-ILS {int(sol.n_iter)} iterations (converged {bool(sol.converged)}), "
            f"Aitken {int(ait.n_iter)} (converged {bool(ait.converged)})"
        )
        assert bool(sol.converged)
        assert int(sol.n_iter) <= n_if + 1
