"""Morris viscous operator on the Taylor-Green vortex: semi-discrete decay rate (criterion P09-C04).

Periodic unit square, regular ``n x n`` lattice, ``h = 3 dx``, Wendland C2, ``rho = 1``, ``m = dx^2``, ``eta = 0``,
``nu = 0.01`` and the Taylor-Green field ``u = -cos 2 pi x sin 2 pi y``, ``v = sin 2 pi x cos 2 pi y`` (Taylor and
Green 1937). Because ``nu Lap u = -8 pi^2 nu u``, the kinetic energy decays at the rate ``-16 pi^2 nu`` and the
semi-discrete rate is ``lambda_h = sum m v . a_visc / KE`` with ``a_visc`` the Morris operator (Morris, Fox and Zhu
1997). The relative error ``|lambda_h / (-16 pi^2 nu) - 1|`` converges at order 2 over ``n = 32, 64, 128`` at fixed
``h / dx = 3``; at fixed ``h = 1.3 dx`` it plateaus (negative control: the test documents why ``h = 3 dx`` is fixed).
The second test checks that ``DeltaWCSPH`` and ``ISPH`` evaluate the same viscous operator as ``morris_viscosity``.

References
----------
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones. Proc. R. Soc.
  Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from cfdlab.linalg.krylov import CG
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.sph.cases import taylor_green_state
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.isph import ISPH, isph_state
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.operators import morris_viscosity, pair_geometry
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.verification

NU = 0.01
LEVELS = (32, 64, 128)
MAX_NEIGHBOURS = 192
SOLVER_TOL = 1.0e-10  # CG configuration of the ISPH model (unused by the explicit viscous term)
EXACT_RATE = -16.0 * math.pi**2 * NU


def _spec(n: int, h: float) -> CellListSpec:
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=64,
        max_neighbours=MAX_NEIGHBOURS,
        ndim=2,
    )


def _lattice(n: int, h_ratio: float) -> tuple[Any, Any, Any, float]:
    """Taylor-Green lattice state, its pair geometry and the masses ``dx^2`` at ``h = h_ratio dx``."""
    h = h_ratio / n
    s, _ = taylor_green_state(n, h_ratio=h_ratio)
    p = s.particles
    spec = _spec(n, h)
    nl = neighbour_list(p, spec)
    assert not bool(nl.overflow)
    pg = pair_geometry(p.positions, p.active, nl, spec, WendlandC2(ndim=2), h)
    return s, pg, jnp.full(n * n, 1.0 / n**2), h


def _rate_error(n: int, h_ratio: float) -> float:
    """``|lambda_h / (-16 pi^2 nu) - 1|`` with ``lambda_h = sum m v . a_visc / KE`` (``eta = 0``)."""
    s, pg, m, h = _lattice(n, h_ratio)
    v = s.particles.velocities
    a = morris_viscosity(pg, m, jnp.ones_like(m), v, nu=NU, eta=0.0, h=h)
    ke = 0.5 * jnp.sum(m * jnp.sum(v * v, axis=-1))
    lam = jnp.sum(m * jnp.sum(v * a, axis=-1)) / ke
    return abs(float(lam) / EXACT_RATE - 1.0)


@pytest.mark.slow  # measured 72 s (loaded laptop, six lattice levels)
def test_morris_decay_rate_order(record_property):
    """Morris, Fox and Zhu (1997) viscous operator reproduces the Taylor-Green decay rate -16 pi^2 nu at order 2.

    At ``h = 3 dx`` the error is second order in ``dx``; at fixed ``h = 1.3 dx`` it plateaus and the order check
    must raise (the negative control that fixes ``h / dx = 3``).
    """
    errs = [_rate_error(n, 3.0) for n in LEVELS]
    hs = [1.0 / n for n in LEVELS]
    record_property("morris_errors", errs)
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=1.0, label="morris_decay_rate", n_ops_hint=2 * MAX_NEIGHBOURS
    )
    plateau = [_rate_error(n, 1.3) for n in LEVELS]
    record_property("morris_plateau_errors", plateau)
    with pytest.raises(ToleranceError):
        assert_convergence_order(
            hs,
            plateau,
            expected=2.0,
            reference_abs=1.0,
            label="morris_decay_rate_h1.3dx",
            n_ops_hint=2 * MAX_NEIGHBOURS,
        )


def test_wcsph_and_isph_share_the_operator():
    """Shared-operator check: DeltaWCSPH and ISPH viscous accelerations equal ``morris_viscosity`` (Morris 1997).

    On the lattice the density is ``rho0 = 1`` so the Tait pressure vanishes and the WCSPH tendency is the viscous
    term alone; the ISPH tendency adds no body force (``params = {}``).
    """
    n = 32
    s, pg, m, h = _lattice(n, 3.0)
    v = s.particles.velocities
    ref = morris_viscosity(pg, m, jnp.ones_like(m), v, nu=NU, eta=0.0, h=h)
    # scale = sum_j |terms|, the summed magnitudes of the pair contributions
    vij = v[:, None, :] - jnp.where(pg.mask[..., None], v[pg.j], 0.0)
    coef = m[pg.j] * NU * 2.0 * jnp.sum(pg.xij * pg.gW, axis=-1) / pg.r**2
    terms = jnp.where(pg.mask[..., None], jnp.abs(coef[..., None] * vij), 0.0)
    scale = float(jnp.max(jnp.sum(terms, axis=1)))
    assert scale > 0.0

    eos = TaitEOS(rho0=1.0, c0=10.0)
    wc = DeltaWCSPH(kernel=WendlandC2(ndim=2), eos=eos, spec=_spec(n, h), h=h, cap=n * n, nu=NU, eta=0.0, delta=0.1)
    a_wc = wc.explicit_rhs(s, 0.0, {}).particles.velocities
    isph = ISPH(
        kernel=WendlandC2(ndim=2),
        spec=_spec(n, h),
        h=h,
        nu=NU,
        eta=0.0,
        rho0=1.0,
        solver=CG(rtol=SOLVER_TOL, atol=SOLVER_TOL),
        cap=n * n,
    )
    a_is = isph.explicit_rhs(isph_state(s), 0.0, {}).particles.velocities
    for name, a in (("deltawcsph", a_wc), ("isph", a_is)):
        assert_roundoff(
            float(jnp.max(jnp.abs(a - ref))),
            scale=scale,
            n_ops=8 * MAX_NEIGHBOURS,
            dtype="float64",
            label=f"shared_operator_{name}",
        )
    assert float(jnp.max(jnp.abs(ref))) > 0.0
    jax.block_until_ready(ref)
