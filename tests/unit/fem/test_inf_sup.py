"""P07-C05: discrete inf-sup constant and pressure null modes of Stokes pairs (contract sections 3.9 and 8).

Malkus 1981 and Chapelle and Bathe 1993 (the inf-sup eigenproblem ``B A^-1 B^T q = lam M_p q``), Taylor and Hood
1973 and Brezzi 1974 (P2-P1 is inf-sup stable), Hughes, Franca and Balestra 1986 (PSPG restores a single pressure
mode for P1-P1). Structured triangles ``N`` in {4, 8, 16, 32} on the unit square (N = 32 slow). ``A`` is the
vector Laplacian on the free velocity dofs (unit viscosity), ``B`` the divergence block, ``M_p`` the pressure mass.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps
from jax.experimental import sparse as jsparse

from cfdlab.fem.constraints import free_slip_dofs, no_slip_dofs
from cfdlab.fem.forms import DiffusionForm, DivergenceForm, MassForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.stokes import PSPGStokes, discrete_inf_sup
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import ToleranceError, assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

_UNIT = {"eta": lambda x: 1.0 + 0.0 * x[..., 0]}
_LEVELS = [4, 8, 16, pytest.param(32, marks=pytest.mark.slow)]
# Contract P07-C05 table: number of zero eigenvalues per (pair, walls).
_ZEROS = {("TH", "no_slip"): 1, ("TH", "free_slip"): 1, ("P1P1", "no_slip"): 8, ("P1P1", "free_slip"): 4}


def _scipy(m):
    """BCOO to SciPy CSR (duplicates summed), float64."""
    idx = np.asarray(m.indices)
    return sps.csr_matrix((np.asarray(m.data, dtype=np.float64), (idx[:, 0], idx[:, 1])), shape=m.shape)


def _bcoo(m):
    coo = sps.coo_matrix(m)
    data, idx = jnp.asarray(coo.data), jnp.asarray(np.stack([coo.row, coo.col], axis=1))
    return jsparse.BCOO((data, idx), shape=(int(m.shape[0]), int(m.shape[1])))


def _spectrum(pair, n, walls, pspg=False):
    """Every eigenvalue of ``(B A^-1 B^T [+ C]) q = lam M_p q`` (``n_eigs = n_p``) and the zero count."""
    mesh = structured_simplex_mesh((n, n), (0.0, 0.0), (1.0, 1.0))
    pu = 2 if pair == "TH" else 1
    scalar, vel, pre = FunctionSpace(mesh, pu), FunctionSpace(mesh, pu, components=2), FunctionSpace(mesh, 1)
    a = sps.csr_matrix(sps.kron(_scipy(DiffusionForm(scalar).to_bcoo(None)), sps.eye(2)))
    wall = np.asarray(free_slip_dofs(vel, (0.0, 0.0), (1.0, 1.0)) if walls == "free_slip" else no_slip_dofs(vel))
    free = np.setdiff1d(np.arange(2 * scalar.dofmap.n_dofs), wall)
    b = _scipy(DivergenceForm(vel, pre).to_bcoo(None))[:, free]
    m = MassForm(pre).to_bcoo(None)
    c = None
    if pspg:
        c = PSPGStokes(vel, pre, walls=walls)._system._c_form().to_bcoo(_UNIT)
    n_p = pre.dofmap.n_dofs
    eigs, zeros = discrete_inf_sup(_bcoo(a[free][:, free]), _bcoo(b), m, n_eigs=n_p, c=c)
    return eigs, zeros


def _assert_single_mode(eigs, label):
    """One zero eigenvalue at round-off (scale lam_max, n_ops = n_p) and lam_1 clear of round-off."""
    n_p, lam_max = eigs.size, float(eigs[-1])
    assert_roundoff(float(eigs[0]), scale=lam_max, n_ops=n_p, dtype="float64", label=f"{label}.lam0")
    gap = float(eigs[1]) - 1000.0 * roundoff_atol(n_p, lam_max, "float64")
    assert_positive([gap], scale=lam_max, label=f"{label}.lam1")


def _beta(eigs, zeros):
    """``beta_h = sqrt(lambda_min^+)``, the first eigenvalue after the zero modes."""
    return float(np.sqrt(eigs[zeros]))


@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
@pytest.mark.parametrize("n", _LEVELS)
def test_taylor_hood_single_pressure_mode(n, walls):
    """Taylor-Hood P2-P1 (Taylor and Hood 1973): exactly one pressure null mode (the constants) at every N."""
    eigs, zeros = _spectrum("TH", n, walls)
    assert zeros == _ZEROS[("TH", walls)]
    _assert_single_mode(eigs, f"infsup.TH.{walls}.N{n}")


@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
@pytest.mark.parametrize("n", _LEVELS[1:])
def test_taylor_hood_beta_bounded(n, walls):
    """Brezzi 1974 / Chapelle and Bathe 1993: beta_h(N) / beta_h(4) stays above 1/2 (O(h) decay gives 1/8)."""
    e4, z4 = _spectrum("TH", 4, walls)
    en, zn = _spectrum("TH", n, walls)
    assert_positive([_beta(en, zn) / _beta(e4, z4) - 0.5], scale=1.0, label=f"infsup.TH.{walls}.bound.N{n}")


@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
@pytest.mark.parametrize("n", _LEVELS)
def test_p1p1_spurious_modes(n, walls):
    """Negative control (Brezzi 1974): equal-order P1-P1 has 8 (no slip) / 4 (free slip) pressure null modes.

    The single-mode assertion of the Taylor-Hood test must fail (``pytest.raises(ToleranceError)``).
    """
    eigs, zeros = _spectrum("P1P1", n, walls)
    assert zeros == _ZEROS[("P1P1", walls)]
    with pytest.raises(ToleranceError):
        _assert_single_mode(eigs, f"infsup.P1P1.{walls}.N{n}")


@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
@pytest.mark.parametrize("n", [16, pytest.param(32, marks=pytest.mark.slow)])
def test_p1p1_beta_decays(n, walls):
    """Negative control (Chapelle and Bathe 1993): P1-P1 beta_h ~ h, so the Taylor-Hood bound assertion fails."""
    e4, z4 = _spectrum("P1P1", 4, walls)
    en, zn = _spectrum("P1P1", n, walls)
    with pytest.raises(ToleranceError):
        assert_positive([_beta(en, zn) / _beta(e4, z4) - 0.5], scale=1.0, label=f"infsup.P1P1.{walls}.bound.N{n}")


@pytest.mark.parametrize("n", [4, 8, 16])
def test_pspg_single_pressure_mode(n):
    """PSPG P1-P1 (Hughes, Franca and Balestra 1986; delta = 1/3): B A^-1 B^T + C has a single null mode."""
    eigs, zeros = _spectrum("P1P1", n, "no_slip", pspg=True)
    assert zeros == 1
    _assert_single_mode(eigs, f"infsup.PSPG.no_slip.N{n}")
