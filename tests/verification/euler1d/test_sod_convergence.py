"""L1 density convergence on Sod's shock tube for the HLLC MUSCL-superbee Euler row (criterion P03-C10).

Sod (1978) problem: primitive ``(rho, v, p) = (1, 0, 1)`` left and ``(0.125, 0, 0.1)`` right of ``x0 = 0.5`` on
``[0, 1]``, ``gamma = 1.4``, ``t_end = 0.2``, transmissive (``Extrapolate``) sides, fixed ``dt = 0.25 h``
(``n_steps = 0.8 N``, CFL at most 0.44). These numbers define the problem; they are not compared values, so no
reference-registry key is read. The compared reference is ``exact_cell_averages(..., n_gauss = 8)`` (Toro 2009,
chapter 4), validated by P03-C01 and tests/unit/fv/test_exact_riemann.py.

The L1 error of a captured contact behaves like ``h^{p/(p+1)}`` for a scheme of order ``p`` (the contact
spreads), shocks contribute ``O(h)``; the compressive superbee limiter keeps the contact a few cells wide, so the
row converges at order 1 (Harten, Engquist, Osher and Chakravarthy 1987; LeVeque 2002, section 15.6). The
contract is docs/design/phase-03.md, section 10 P03-C10 (prototype errors 2.837e-3 .. 1.745e-4, fit 1.019).

References
----------
- Sod, G. A. (1978), A survey of several finite difference methods for systems of nonlinear hyperbolic
  conservation laws, Journal of Computational Physics 27, 1-31. doi:10.1016/0021-9991(78)90023-2
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer.
  doi:10.1007/b79761
- Harten, A., Engquist, B., Osher, S. and Chakravarthy, S. R. (1987), Uniformly high order accurate essentially
  non-oscillatory schemes, III, Journal of Computational Physics 71, 231-303. doi:10.1016/0021-9991(87)90031-3
- LeVeque, R. J. (2002), Finite Volume Methods for Hyperbolic Problems, Cambridge University Press.
  doi:10.1017/CBO9780511791253
"""

import functools
import itertools
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate, GhostBC
from cfdlab.core.interfaces import AbstractModel, SnapshotRecorder, SolverMetadata
from cfdlab.fv.cases import WENO5Z_EPS, WENO5Z_Q
from cfdlab.fv.laws import Euler1D
from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant
from cfdlab.fv.reconstruction.limiters import MC, Minmod, Superbee
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5Z
from cfdlab.fv.riemann.exact import exact_cell_averages
from cfdlab.fv.riemann.fluxes import HLL, HLLC, AbstractNumericalFlux
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order, observed_order
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.verification

KEY = "fv1d.euler.hllc.muscl_superbee.ssprk3"
LEFT = (1.0, 0.0, 1.0)  # Sod (1978) problem definition, primitive (rho, v, p)
RIGHT = (0.125, 0.0, 0.1)
GAMMA = 1.4
X0 = 0.5
T_END = 0.2
DT_OVER_H = 0.25
N_GAUSS = 8
LEVELS = (100, 200, 400, 800, 1600)
N_SNAPSHOTS = 4


class _LocalFV(AbstractModel[Any]):
    """Test-local Euler model over ``FiniteVolume1D`` for unregistered scheme pairs (not a registry row)."""

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="local.euler1d.sod_context.ssprk3",
        family="fv",
        equations="euler1d",
        ad_modes=frozenset({"jvp"}),
        space_order=1,
        time_order=3,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    scheme: FiniteVolume1D

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s: Any) -> Any:
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        return self.scheme.ops_per_step()


def _local_model(recon: AbstractReconstruction, flux: AbstractNumericalFlux, n: int) -> _LocalFV:
    side = Extrapolate()
    scheme = FiniteVolume1D(
        law=Euler1D(GAMMA),
        reconstruction=recon,
        flux=flux,
        grid=UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=recon.halo),
        bc=GhostBC(rules=((side, side),), order=2),
        variables="primitive",
    )
    return _LocalFV(scheme=scheme)


def _l1_density_error(model: AbstractModel[Any], n: int) -> float:
    """Return ``E_N = h sum_i |rho_i(t_end) - rho_exact,i|`` for Sod's data, ``dt = 0.25 h``."""
    n_steps = round(T_END * n / DT_OVER_H)
    assert n_steps % N_SNAPSHOTS == 0
    h = 1.0 / n
    law = Euler1D(GAMMA)
    x = (np.arange(n) + 0.5) * h
    prim = np.where((x < X0)[:, None], np.asarray(LEFT), np.asarray(RIGHT))
    u0 = law.from_primitive(jnp.asarray(prim))
    run = jax.jit(
        lambda u: integrate(
            model,
            SSPRK3(),
            u,
            t0=0.0,
            dt=T_END / n_steps,
            n_snapshots=N_SNAPSHOTS,
            recorder=SnapshotRecorder((), n_steps // N_SNAPSHOTS),
            params={},
            checkpoint_inner=False,
        )[0]
    )
    rho = np.asarray(run(u0))[:, 0]
    assert np.all(np.isfinite(rho))
    edges = jnp.asarray(np.arange(n + 1) * h)
    exact = exact_cell_averages(jnp.asarray(LEFT), jnp.asarray(RIGHT), GAMMA, edges, T_END, X0, n_gauss=N_GAUSS)
    return float(h * np.sum(np.abs(rho - np.asarray(exact)[:, 0])))


@functools.cache
def _row_errors(key: str) -> tuple[float, ...]:
    """Return the L1 density errors of the registered row ``key`` on ``LEVELS`` (cached)."""
    return tuple(
        _l1_density_error(registry.get(key).factory(n=n, boundary="extrapolate", gamma=GAMMA), n) for n in LEVELS
    )


@pytest.mark.slow
def test_sod_l1_density_order() -> None:
    """First-order L1 convergence of density on Sod's problem (Sod 1978; Harten et al. 1987 contact spreading).

    Row ``fv1d.euler.hllc.muscl_superbee.ssprk3``, levels N = 100 .. 1600:
    ``assert_convergence_order(hs, E_N, expected = 1, reference_abs = 1, n_ops_hint = 1280)`` (the finest
    level's step count; floor ``PLATEAU_FACTOR C_ROUNDOFF gamma(1280) = 1.4e-10``).
    """
    errs = _row_errors(KEY)
    hs = [1.0 / n for n in LEVELS]
    assert_convergence_order(
        hs,
        list(errs),
        expected=1.0,
        reference_abs=1.0,
        n_ops_hint=round(T_END * LEVELS[-1] / DT_OVER_H),
        label=f"{KEY}:sod L1 density",
    )


CONTEXT_SCHEMES: dict[str, tuple[AbstractReconstruction, AbstractNumericalFlux]] = {
    "hllc_pc": (PiecewiseConstant(), HLLC()),
    "hllc_muscl_minmod": (MUSCL(Minmod()), HLLC()),
    "hllc_muscl_mc": (MUSCL(MC()), HLLC()),
    "hllc_weno5z": (WENO5Z(WENO5Z_EPS, WENO5Z_Q), HLLC()),
    "hll_muscl_superbee": (MUSCL(Superbee()), HLL()),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CONTEXT_SCHEMES))
def test_sod_l1_rates_logged(name: str) -> None:
    """Context rates on Sod's problem (contact spreading ``h^{p/(p+1)}``, Harten et al. 1987), logged only.

    The L1 density errors of each unregistered scheme pair decrease monotonically over N = 100 .. 1600; the
    fitted and local orders are printed (contract prototype: HLLC PC 0.657, minmod 0.826, MC 0.866, WENO-Z 0.974,
    HLL superbee 1.023), not asserted.
    """
    recon, flux = CONTEXT_SCHEMES[name]
    errs = [_l1_density_error(_local_model(recon, flux, n), n) for n in LEVELS]
    fit, local = observed_order([1.0 / n for n in LEVELS], errs)
    print(f"sod {name}: errors {[f'{e:.4e}' for e in errs]}, fit {fit:.3f}, local {[f'{p:.3f}' for p in local]}")
    assert all(b < a for a, b in itertools.pairwise(errs)), f"{name}: errors not decreasing {errs}"
