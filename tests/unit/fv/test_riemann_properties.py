"""Properties of the numerical fluxes: consistency, conservation, mirror symmetry (criterion P03-C04).

For every flux ``F`` of ``cfdlab.fv.riemann.fluxes`` (Rusanov, HLL, HLLC on Euler only, Roe without and with
the Harten fix) and the laws ``Euler1D(1.4)``, ``Burgers()`` and ``LinearAdvection(1)``: consistency
``F(u, u) = f(u)`` (Lax-Wendroff theorem hypothesis; LeVeque 2002, section 12.10), discrete conservation of
the finite-volume update with one flux per face (the face sum telescopes on a periodic array), and mirror
symmetry ``F(M u_R, M u_L) = -M F(u_L, u_R)`` with ``M = diag(1, -1, 1)`` (Euler) or ``M = -1`` (Burgers),
which holds because the reflection ``x -> -x`` maps the Riemann problem onto itself (Toro 2009, chapter 4).
Euler pairs come from ``riemann_problems()`` filtered by the pressure positivity condition ``no_vacuum``
(Toro 2009, chapter 4), scalar pairs from ``st.floats(-3, 3)``. Flux identities use
``S_F = max over components (|f(u_L)| + |f(u_R)| + S (|u_L| + |u_R|))``, ``S`` the spectral radius of both
states, and ``n_ops = 100``.

The contract is docs/design/phase-03.md, section 10 P03-C04. No reference-registry key is used.

References
----------
- LeVeque, R. J. (2002), Finite Volume Methods for Hyperbolic Problems, Cambridge University Press.
  doi:10.1017/CBO9780511791253
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer.
  doi:10.1007/b79761
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.fv.laws import AbstractConservationLaw, Burgers, Euler1D, LinearAdvection
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.riemann.fluxes import HLL, HLLC, AbstractNumericalFlux, Roe, Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.strategies import admissible_euler_states, riemann_problems
from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

DTYPE = "float64"
GAMMA = 1.4
FLUX_N_OPS = 100
N_CELLS = 16
SCALAR_RANGE = 3.0
FLUXES: dict[str, AbstractNumericalFlux] = {
    "rusanov": Rusanov(),
    "hll": HLL(),
    "hllc": HLLC(),
    "roe": Roe("none"),
    "roe_harten": Roe("harten", delta=0.5),
}
LAWS: dict[str, AbstractConservationLaw] = {
    "euler": Euler1D(GAMMA),
    "burgers": Burgers(),
    "advection": LinearAdvection(1.0),
}
CASES = [(f, law) for law in LAWS for f in FLUXES if f != "hllc" or law == "euler"]
MIRROR_CASES = [(f, law) for f, law in CASES if law != "advection"]
MIRROR = {"euler": np.array([1.0, -1.0, 1.0]), "burgers": np.array([-1.0])}


def no_vacuum(left: np.ndarray, right: np.ndarray) -> bool:
    """Pressure positivity condition ``u_R - u_L < 2 (c_L + c_R)/(gamma - 1)`` on primitive states (Toro ch. 4)."""
    c_l, c_r = np.sqrt(GAMMA * left[2] / left[0]), np.sqrt(GAMMA * right[2] / right[0])
    return bool(right[1] - left[1] < 2.0 * (c_l + c_r) / (GAMMA - 1.0))


def _cons(w: np.ndarray) -> np.ndarray:
    """Return the conservative Euler state ``(rho, rho v, p/(gamma - 1) + rho v^2/2)`` of primitive ``w``."""
    rho, v, p = w[..., 0], w[..., 1], w[..., 2]
    return np.stack([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * v * v], axis=-1)


def _pairs(law: str) -> st.SearchStrategy[tuple[np.ndarray, np.ndarray]]:
    """Return ``(u_L, u_R)`` conservative pairs: filtered Euler Riemann problems or scalar floats in ``[-3, 3]``."""
    if law == "euler":
        return (
            riemann_problems(GAMMA)
            .filter(lambda lr: no_vacuum(lr[0], lr[1]))
            .map(lambda lr: (_cons(lr[0]), _cons(lr[1])))
        )
    x = st.floats(-SCALAR_RANGE, SCALAR_RANGE, allow_nan=False, allow_infinity=False)
    return st.tuples(x, x).map(lambda ab: (np.array([ab[0]]), np.array([ab[1]])))


def _arrays(law: str) -> st.SearchStrategy[np.ndarray]:
    """Return ``(16, ncomp)`` conservative arrays of admissible states."""
    if law == "euler":
        return st.lists(admissible_euler_states(GAMMA), min_size=N_CELLS, max_size=N_CELLS).map(
            lambda ws: _cons(np.stack(ws))
        )
    x = st.floats(-SCALAR_RANGE, SCALAR_RANGE, allow_nan=False, allow_infinity=False)
    return st.lists(x, min_size=N_CELLS, max_size=N_CELLS).map(lambda v: np.asarray(v, np.float64)[:, None])


@functools.cache
def _flux_fn(flux: str, law: str) -> Any:
    """Return the jitted ``(u_L, u_R) -> F(law, u_L, u_R)`` (one compile per case)."""
    return jax.jit(lambda ul, ur: FLUXES[flux](LAWS[law], ul, ur))


def _call(flux: str, law: str, ul: np.ndarray, ur: np.ndarray) -> np.ndarray:
    return np.asarray(_flux_fn(flux, law)(jnp.asarray(ul), jnp.asarray(ur)))


def flux_scale(law: str, ul: np.ndarray, ur: np.ndarray) -> float:
    """``S_F = max over components (|f(u_L)| + |f(u_R)| + S (|u_L| + |u_R|))``, ``S`` the spectral radius."""
    lw = LAWS[law]
    fl, fr = np.asarray(lw.flux(jnp.asarray(ul))), np.asarray(lw.flux(jnp.asarray(ur)))
    s = max(
        float(jnp.max(jnp.abs(lw.eigenvalues(jnp.asarray(ul))))),
        float(jnp.max(jnp.abs(lw.eigenvalues(jnp.asarray(ur))))),
    )
    return float(np.max(np.abs(fl) + np.abs(fr) + s * (np.abs(ul) + np.abs(ur))))


@pytest.mark.parametrize(("flux", "law"), CASES)
@given(data=st.data())
def test_consistency(flux: str, law: str, data: st.DataObject) -> None:
    """Consistency ``F(u, u) = f(u)`` (LeVeque 2002, section 12.10; hypothesis of the Lax-Wendroff theorem).

    Law: every flux reduces to the physical flux for equal states. Both states of each pair are tested,
    ``assert_roundoff`` with ``scale = S_F(u, u)``, ``n_ops = 100``. 200 Hypothesis examples. No reference key.
    """
    ul, ur = data.draw(_pairs(law))
    for side, u in (("left", ul), ("right", ur)):
        out = _call(flux, law, u, u)
        exact = np.asarray(LAWS[law].flux(jnp.asarray(u)))
        assert np.all(np.isfinite(out)), f"{flux}/{law}: non-finite F(u, u) for u={u!r}"
        assert_roundoff(
            float(np.max(np.abs(out - exact))),
            scale=flux_scale(law, u, u),
            n_ops=FLUX_N_OPS,
            dtype=DTYPE,
            label=f"{flux}/{law} consistency ({side})",
        )


@functools.cache
def _scheme(flux: str, law: str) -> FiniteVolume1D:
    """Return piecewise-constant ``FiniteVolume1D`` on 16 periodic cells with conservative variables."""
    return FiniteVolume1D(
        law=LAWS[law],
        reconstruction=PiecewiseConstant(),
        flux=FLUXES[flux],
        grid=UniformGrid(shape=(N_CELLS,), lower=(0.0,), upper=(1.0,), halo=1),
        bc=GhostBC(rules=((Periodic(), Periodic()),), order=2),
        variables="conservative",
    )


@functools.cache
def _face_and_rhs(flux: str, law: str) -> Any:
    """Return the jitted ``u -> (face_fluxes(u), rhs(u))`` of ``_scheme(flux, law)``."""
    scheme = _scheme(flux, law)
    return jax.jit(lambda u: (scheme.face_fluxes(u, 0.0, None), scheme.rhs(u, 0.0, None)))


@pytest.mark.parametrize(("flux", "law"), CASES)
@given(data=st.data())
def test_conservation(flux: str, law: str, data: st.DataObject) -> None:
    """Discrete conservation of the finite-volume update (LeVeque 2002, section 4.1): the face sum telescopes.

    Law: on a periodic array of 16 admissible states, ``sum_i (F_{i+1/2} - F_{i-1/2}) = 0`` per component,
    ``assert_roundoff`` with ``scale = 2 sum_i |F_{i+1/2}|``, ``n_ops = 2 n`` (the sum
    telescopes to ``F_{n-1/2} - F_{-1/2}``, two evaluations of the periodic wrap face that XLA may round
    differently in the last bit); ``rhs`` uses the same face values, so the flux leaving cell ``i`` is bitwise
    the flux entering cell ``i + 1``. 200 examples. No reference key.
    """
    u = data.draw(_arrays(law))
    f, rhs = (np.asarray(x) for x in _face_and_rhs(flux, law)(jnp.asarray(u)))
    assert f.shape == (N_CELLS + 1, u.shape[1])
    assert np.all(np.isfinite(f)), f"{flux}/{law}: non-finite face flux"
    h = _scheme(flux, law).h
    assert np.array_equal(rhs, -(f[1:] - f[:-1]) * (1.0 / h)), f"{flux}/{law}: rhs does not use one flux per face"
    for c in range(u.shape[1]):
        assert_roundoff(
            float(np.sum(f[1:, c] - f[:-1, c])),
            scale=2.0 * float(np.sum(np.abs(f[1:, c]))),
            n_ops=2 * N_CELLS,
            dtype=DTYPE,
            label=f"{flux}/{law} conservation component {c}",
        )


@pytest.mark.parametrize(("flux", "law"), MIRROR_CASES)
@given(data=st.data())
def test_mirror_symmetry(flux: str, law: str, data: st.DataObject) -> None:
    """Mirror symmetry ``F(M u_R, M u_L) = -M F(u_L, u_R)`` (reflection invariance, Toro 2009, chapter 4).

    Law: ``x -> -x`` maps the Riemann problem ``(u_L, u_R)`` to ``(M u_R, M u_L)`` with ``M = diag(1, -1, 1)``
    (Euler) or ``M = -1`` (Burgers) and reverses the flux. ``assert_roundoff`` with ``scale = S_F``,
    ``n_ops = 100``. Linear advection is excluded (reflection reverses the wind). 200 examples. No reference key.
    """
    ul, ur = data.draw(_pairs(law))
    m = MIRROR[law]
    out = _call(flux, law, ul, ur)
    mirrored = _call(flux, law, m * ur, m * ul)
    assert np.all(np.isfinite(out)), f"{flux}/{law}: non-finite F(u_L, u_R)"
    assert np.all(np.isfinite(mirrored)), f"{flux}/{law}: non-finite F(M u_R, M u_L)"
    assert_roundoff(
        float(np.max(np.abs(mirrored + m * out))),
        scale=flux_scale(law, ul, ur),
        n_ops=FLUX_N_OPS,
        dtype=DTYPE,
        label=f"{flux}/{law} mirror symmetry",
    )


@pytest.mark.parametrize("law", ["burgers", "advection"])
def test_hllc_rejects_scalar_law(law: str) -> None:
    """HLLC is defined for the Euler equations only (Toro, Spruce and Speares 1994): scalar laws raise ValueError.

    Law: the HLLC contact wave needs a pressure and a velocity (contract section 2.3). No reference key.
    """
    u = jnp.zeros((1,), jnp.float64)
    with pytest.raises(ValueError, match="Euler"):
        HLLC()(LAWS[law], u, u)
