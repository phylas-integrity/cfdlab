"""P03-C02: observed order of the FV face reconstructions on smooth data (contract phase-03.md section 10).

Truncation error of the face values of each reconstruction on exact cell averages of smooth functions:
WENO5 (Jiang and Shu 1996; Borges et al. 2008), ENO (Harten et al. 1987), MUSCL (van Leer 1979),
fixed-stencil upwind-biased linear reconstructions and piecewise constant.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.interfaces import Field
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import MC, Minmod, Superbee, VanLeer
from cfdlab.fv.reconstruction.linear import UpwindLinear
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order

pytestmark = pytest.mark.verification

LEVELS = (32, 64, 128, 256)
N_OPS_HINT = 60
RECONS = {
    "weno5js": WENO5JS(1e-6),
    "weno5z": WENO5Z(1e-40, 1),
    "linear5": UpwindLinear(5),
    "eno3": ENO(3),
    "linear3": UpwindLinear(3),
    "muscl_minmod": MUSCL(Minmod()),
    "muscl_vanleer": MUSCL(VanLeer()),
    "muscl_superbee": MUSCL(Superbee()),
    "muscl_mc": MUSCL(MC()),
    "eno2": ENO(2),
    "pc": PiecewiseConstant(),
    "linear1": UpwindLinear(1),
}
LIMITERS = {"minmod": Minmod(), "vanleer": VanLeer(), "superbee": Superbee(), "mc": MC()}


def _periodic_face_error(recon, n):
    """Max face error of `recon` on exact averages of sin(2 pi x), padded by GhostBC(Periodic)."""
    grid = UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=recon.halo)
    h = 1.0 / n
    xc = (np.arange(n) + 0.5) * h
    avg = np.sin(2 * np.pi * xc) * np.sin(np.pi * h) / (np.pi * h)
    bc = GhostBC(rules=((Periodic(), Periodic()),), order=2)
    w = bc.pad(Field(data=jnp.asarray(avg[:, None]), domain=grid, location="cell", names=("u",)), 0.0, None)
    wm, wp = (np.asarray(a)[:, 0] for a in recon(w))
    exact = np.sin(2 * np.pi * np.arange(n + 1) * h)
    return h, float(max(np.max(np.abs(wm - exact)), np.max(np.abs(wp - exact))))


@pytest.mark.parametrize("name", list(RECONS))
def test_face_value_order(name):
    """Face values of a reconstruction of design order p converge at O(h^p) on periodic sin(2 pi x)."""
    recon = RECONS[name]
    hs, errs = zip(*(_periodic_face_error(recon, n) for n in LEVELS), strict=True)
    print(f"{name}: errs {[f'{e:.3e}' for e in errs]}")
    if name.startswith("weno"):
        print(f"{name}: unordered extra N = 512 error {_periodic_face_error(recon, 512)[1]:.3e}")
    assert_convergence_order(
        hs, errs, expected=float(recon.order), reference_abs=1.0, n_ops_hint=N_OPS_HINT, label=f"P03-C02 {name}"
    )


def _monotone_face_error(limiter, n):
    """Max face error of MUSCL(limiter) on exact averages of sin(x) on [0, 1] (exact ghost averages)."""
    recon = MUSCL(limiter)
    g = recon.halo
    h = 1.0 / n
    xc = (np.arange(-g, n + g) + 0.5) * h
    avg = 2.0 * np.sin(xc) * np.sin(h / 2) / h
    wm, wp = (np.asarray(a)[:, 0] for a in recon(jnp.asarray(avg[:, None])))
    exact = np.sin(np.arange(n + 1) * h)
    return h, float(max(np.max(np.abs(wm - exact)), np.max(np.abs(wp - exact))))


@pytest.mark.parametrize("lname", list(LIMITERS))
def test_muscl_order_on_monotone_data(lname):
    """MUSCL with a TVD limiter is second order on monotone smooth data sin(x), x in [0, 1] (no extremum)."""
    hs, errs = zip(*(_monotone_face_error(LIMITERS[lname], n) for n in LEVELS), strict=True)
    print(f"{lname}: errs {[f'{e:.3e}' for e in errs]}")
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=float(np.sin(1.0)), n_ops_hint=N_OPS_HINT, label=f"P03-C02 muscl {lname}"
    )
