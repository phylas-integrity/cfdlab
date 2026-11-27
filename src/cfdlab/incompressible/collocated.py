"""Collocated finite-volume incompressible Navier-Stokes with Rhie-Chow face interpolation (2D, periodic).

Discretization: cell-centred ``u``, ``v``, ``p`` on a periodic ``UniformGrid`` with spacings ``(h_x, h_y)``,
plus the stored face-normal velocities ``F_east[i, j]`` at ``x_{i+1/2}`` and ``F_north[i, j]`` at
``y_{j+1/2}`` (the convecting face fluxes per unit face area). Every operator is the finite-volume form
divided by the cell volume ``V = h_x h_y`` (per-unit-volume form). For ``phi`` in ``{u, v}``:

``A(F) phi = [F_e (phi_P + phi_E) - F_w (phi_W + phi_P)] / (2 h_x) + [F_n (...) - F_s (...)] / (2 h_y)
- nu [(phi_E - 2 phi_P + phi_W) / h_x^2 + (phi_N - 2 phi_P + phi_S) / h_y^2]``

(central convection of the stored fluxes, compact diffusion), with central coefficient
``a_P = (F_e - F_w) / (2 h_x) + (F_n - F_s) / (2 h_y) + 2 nu (1/h_x^2 + 1/h_y^2)``. The cell pressure
gradient is central, ``grad_c p = ((p_E - p_W) / (2 h_x), (p_N - p_S) / (2 h_y))``. Rhie-Chow face
velocity (Rhie and Chow 1983) on the east face, ``d_f = (d_P + d_E) / 2``:

``F_e = (u_P + u_E) / 2 - d_f [(p_E - p_P) / h_x - (grad_c p_P + grad_c p_E)_x / 2]``,

where ``d_cell = V / a_P^FV = 1 / a_P`` comes from the unrelaxed central coefficient, so that a converged
SIMPLE solution does not depend on the relaxation factors (Majumdar 1988; contract decision 5). The
pressure-correction operator is ``M p = sum_f d_f (p_N - p_P) / h_f^2`` (the divergence of ``-d grad_f p``,
compact two-point face differences), symmetric negative semi-definite with the constants as its kernel.
``explicit_rhs`` is the semi-discrete momentum tendency ``-A(F) u - grad_c p`` with the stored fluxes; the
pressure and flux slots have zero tendency. SIMPLE and PISO use the assembly hooks ``momentum_operator``,
``central_gradient`` and ``pressure_correction_operator``.

Design order: 2 in space (central differences, midpoint face averages); time order is set by the injected
stepper (``time_order = None``).

AD modes: all operators are pure ``jax.numpy`` polynomials in the state and ``nu``; forward and reverse mode,
``jit`` and ``vmap`` work. The registry row declares ``ad_modes = {"jvp", "vjp_unrolled", "vjp_checkpointed"}``
(step 29c, measured in tests/ad/test_incompressible_ad.py, with the PISO stepper configuration).

Invariants: periodic shift equivariance (registry claim ``translation``); the conservative central form
conserves ``sum_P (u, v) V`` exactly for any stored flux (telescoping sums). With Rhie-Chow the
pressure-correction kernel is the constants only; linear interpolation of ``d grad_c p`` to the faces has a
wide stencil whose kernel also holds the checkerboards (P05-C05).

Limitations: 2D, uniform spacing, periodic boundaries only in Phase 05 (contract Q5, amendment 5): the
``GhostBC`` must hold ``Periodic`` rules on both axes, and neighbours are taken by periodic shifts.

References
----------
- Rhie, C. M. and Chow, W. L. (1983). Numerical study of the turbulent flow past an airfoil with trailing
  edge separation. AIAA Journal 21, 1525-1532. doi:10.2514/3.8284
- Majumdar, S. (1988). Role of underrelaxation in momentum interpolation for calculation of flow with
  nonstaggered grids. Numerical Heat Transfer 13, 125-132. doi:10.1080/10407788808913607
- Ferziger, J. H. and Peric, M. (2002). Computational Methods for Fluid Dynamics, 3rd ed., Springer.
  doi:10.1007/978-3-642-56026-2
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  Proc. R. Soc. Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036 (smoke case)
"""

import math
from typing import ClassVar, TypeAlias

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.interfaces import AbstractModel, Case, Params, SolverEntry, SolverMetadata
from cfdlab.grids.uniform import UniformGrid
from cfdlab.time.cfl import advective_dt, diffusive_dt
from cfdlab.time.explicit import RK4
from cfdlab.verification.exact.incompressible import taylor_green

__all__ = [
    "COLLOCATED_ROW",
    "CollocatedNavierStokes",
    "CollocatedState",
    "make_collocated",
    "rhie_chow_flux",
]

CollocatedState: TypeAlias = tuple[
    Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"]
]
"""``(u, v, p, F_east, F_north)``: cell velocities and pressure, east and north face-normal velocities."""

CellArray: TypeAlias = Float[Array, "nx ny"]

_OPS_PER_RHS = 40  # dependent chain of one tendency: shifts, face averages, products, differences, sums


def _east(a: CellArray) -> CellArray:
    """Value of the east neighbour ``a[i + 1, j]`` (periodic)."""
    return jnp.roll(a, -1, axis=0)


def _west(a: CellArray) -> CellArray:
    """Value of the west neighbour ``a[i - 1, j]`` (periodic)."""
    return jnp.roll(a, 1, axis=0)


def _north(a: CellArray) -> CellArray:
    """Value of the north neighbour ``a[i, j + 1]`` (periodic)."""
    return jnp.roll(a, -1, axis=1)


def _south(a: CellArray) -> CellArray:
    """Value of the south neighbour ``a[i, j - 1]`` (periodic)."""
    return jnp.roll(a, 1, axis=1)


def _check_grid(grid: UniformGrid) -> tuple[float, float]:
    """Return ``(h_x, h_y)``; raise ValueError unless the grid is 2D."""
    if grid.ndim != 2:
        raise ValueError(f"the collocated solver is 2D only, got a grid with ndim={grid.ndim}")
    hx, hy = grid.spacing
    return hx, hy


def _check_shapes(grid: UniformGrid, **arrays: Array) -> None:
    """Raise ValueError if any array is not of shape ``grid.shape``."""
    for name, a in arrays.items():
        if tuple(a.shape) != grid.shape:
            raise ValueError(f"{name} must have shape grid.shape={grid.shape}, got {tuple(a.shape)}")


def _gradient(p: CellArray, hx: float, hy: float) -> tuple[CellArray, CellArray]:
    """Central cell gradient ``((p_E - p_W) / (2 h_x), (p_N - p_S) / (2 h_y))``."""
    return (_east(p) - _west(p)) / (2.0 * hx), (_north(p) - _south(p)) / (2.0 * hy)


def _momentum_apply(
    fe: CellArray, fn: CellArray, phi: CellArray, nu: Float[Array, ""], hx: float, hy: float
) -> CellArray:
    """``A(F) phi``: central convection of the stored fluxes minus the compact 5-point diffusion."""
    pe, pw, pn, ps = _east(phi), _west(phi), _north(phi), _south(phi)
    conv = (fe * (phi + pe) - _west(fe) * (pw + phi)) / (2.0 * hx) + (fn * (phi + pn) - _south(fn) * (ps + phi)) / (
        2.0 * hy
    )
    diff = nu * ((pe - 2.0 * phi + pw) / (hx * hx) + (pn - 2.0 * phi + ps) / (hy * hy))
    return conv - diff


def _nu(params: Params, like: Array) -> Float[Array, ""]:
    """``params["nu"]`` as a 0-d array in the dtype of ``like``."""
    return jnp.asarray(params["nu"]).astype(like.dtype)


def rhie_chow_flux(
    u: CellArray, v: CellArray, p: CellArray, d_cell: CellArray, grid: UniformGrid
) -> tuple[CellArray, CellArray]:
    r"""Return the Rhie-Chow face-normal velocities ``(F_east, F_north)`` of cell fields on a periodic grid.

    Parameters
    ----------
    u, v, p : Array of shape ``grid.shape``
        Cell-centred velocity components and pressure.
    d_cell : Array of shape ``grid.shape``
        Cell coefficient ``V / a_P^FV = 1 / a_P`` (unrelaxed central coefficient, decision 5).
    grid : UniformGrid
        2D grid of the cells (periodic neighbours).

    Returns
    -------
    tuple of Array
        ``F_east[i, j]`` at ``x_{i+1/2}`` and ``F_north[i, j]`` at ``y_{j+1/2}``, dtype of ``u``.

    Raises
    ------
    ValueError
        If ``grid.ndim != 2`` or an array is not of shape ``grid.shape``.

    Notes
    -----
    With ``d_f = (d_P + d_E) / 2`` and the central gradient ``g = grad_c p``:

    .. math::

        F_e = \tfrac12 (u_P + u_E) - d_f \Big[ \frac{p_E - p_P}{h_x} - \tfrac12 (g_{x,P} + g_{x,E}) \Big]

    and the same along ``y`` for ``F_n``. The bracket is ``O(h^2)`` on smooth pressure and ``-2 (-1)^{i+j}
    / h_x`` on a checkerboard, which the central gradient does not see; this is what removes the
    checkerboard from the pressure-correction kernel.

    References
    ----------
    - Rhie, C. M. and Chow, W. L. (1983). doi:10.2514/3.8284
    - Majumdar, S. (1988). doi:10.1080/10407788808913607

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> g = UniformGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    >>> one = jnp.ones((4, 4))
    >>> fe, fn = rhie_chow_flux(2.0 * one, one, one, one, g)
    >>> float(fe[0, 0]), float(fn[0, 0])
    (2.0, 1.0)
    """
    hx, hy = _check_grid(grid)
    _check_shapes(grid, u=u, v=v, p=p, d_cell=d_cell)
    gx, gy = _gradient(p, hx, hy)
    d_e = 0.5 * (d_cell + _east(d_cell))
    d_n = 0.5 * (d_cell + _north(d_cell))
    fe = 0.5 * (u + _east(u)) - d_e * ((_east(p) - p) / hx - 0.5 * (gx + _east(gx)))
    fn = 0.5 * (v + _north(v)) - d_n * ((_north(p) - p) / hy - 0.5 * (gy + _north(gy)))
    return fe, fn


_METADATA = SolverMetadata(
    key="fv2d.ins.collocated.rhiechow",
    family="fv",
    equations="ins2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=2,
    time_order=None,
    invariants=frozenset({"translation"}),
    dtypes_verified=frozenset({"float64"}),
    references=("10.2514/3.8284", "10.1080/10407788808913607", "10.1007/978-3-642-56026-2"),
)


class CollocatedNavierStokes(AbstractModel[CollocatedState]):
    r"""Final. Collocated finite-volume incompressible Navier-Stokes model with Rhie-Chow fluxes (2D, periodic).

    Parameters
    ----------
    grid : UniformGrid
        2D grid of the cells; its periodicity is given by ``bc``.
    bc : GhostBC
        Phase 01 boundary condition with ``Periodic`` rules on both axes (walls: contract Q5).

    Raises
    ------
    ValueError
        At construction if ``grid.ndim != 2``, ``bc`` does not have one rule pair per grid axis, or a rule
        is not ``Periodic`` (the collocated solver is periodic-only in Phase 05).

    Notes
    -----
    State ``(u, v, p, F_east, F_north)``. Semi-discrete momentum with the stored fluxes:

    .. math::

        \frac{d u}{d t} = -A(F) u - (\mathrm{grad}_c p)_x, \quad
        \frac{d v}{d t} = -A(F) v - (\mathrm{grad}_c p)_y, \quad
        \frac{d p}{d t} = \frac{d F}{d t} = 0,

    ``nu = params["nu"]``. See the module docstring for ``A(F)``, ``a_P`` and the correction operator.

    References
    ----------
    - Rhie, C. M. and Chow, W. L. (1983). doi:10.2514/3.8284
    - Ferziger, J. H. and Peric, M. (2002). doi:10.1007/978-3-642-56026-2

    Examples
    --------
    >>> m = make_collocated(shape=(8, 8))
    >>> m.metadata.key
    'fv2d.ins.collocated.rhiechow'
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    grid: UniformGrid
    bc: GhostBC

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        _check_grid(self.grid)
        if len(self.bc.rules) != self.grid.ndim:
            raise ValueError(f"bc has {len(self.bc.rules)} rule pairs but the grid has {self.grid.ndim} axes")
        for d, pair in enumerate(self.bc.rules):
            if not all(isinstance(r, Periodic) for r in pair):
                raise ValueError(
                    f"axis {d} has rules {pair!r}: the collocated solver supports Periodic rules only in Phase 05 (Q5)"
                )

    def _spacing(self) -> tuple[float, float]:
        hx, hy = self.grid.spacing
        return hx, hy

    def momentum_operator(
        self, flux: tuple[CellArray, CellArray], params: Params
    ) -> tuple[lx.AbstractLinearOperator, CellArray]:
        """Return the steady momentum operator ``A(F)`` of one velocity component and its diagonal ``a_P``.

        Parameters
        ----------
        flux : tuple of Array
            Stored face fluxes ``(F_east, F_north)`` of shape ``grid.shape``.
        params : PyTree
            ``params["nu"]``, the kinematic viscosity.

        Returns
        -------
        tuple
            ``lineax.FunctionLinearOperator`` on cell arrays of shape ``grid.shape`` (not symmetric:
            convection), and ``a_P`` of shape ``grid.shape``. Both components share the operator.

        Raises
        ------
        ValueError
            If a flux array is not of shape ``grid.shape``.
        """
        fe, fn = flux
        _check_shapes(self.grid, F_east=fe, F_north=fn)
        hx, hy = self._spacing()
        nu = _nu(params, fe)

        def apply(phi: CellArray) -> CellArray:
            return _momentum_apply(fe, fn, phi, nu, hx, hy)

        a_p = (fe - _west(fe)) / (2.0 * hx) + (fn - _south(fn)) / (2.0 * hy) + 2.0 * nu * (1.0 / hx**2 + 1.0 / hy**2)
        structure = jax.ShapeDtypeStruct(self.grid.shape, fe.dtype)
        return lx.FunctionLinearOperator(apply, structure), a_p

    def central_gradient(self, p: CellArray) -> tuple[CellArray, CellArray]:
        """Return the central cell pressure gradient ``((p_E - p_W)/(2 h_x), (p_N - p_S)/(2 h_y))``.

        Parameters
        ----------
        p : Array of shape ``grid.shape``
            Cell pressure.

        Returns
        -------
        tuple of Array
            The two gradient components, dtype of ``p``.

        Raises
        ------
        ValueError
            If ``p`` is not of shape ``grid.shape``.
        """
        _check_shapes(self.grid, p=p)
        return _gradient(p, *self._spacing())

    def pressure_correction_operator(self, d_face: tuple[CellArray, CellArray]) -> lx.AbstractLinearOperator:
        """Return ``M p = sum_f d_f (p_N - p_P) / h_f^2``, symmetric negative semi-definite.

        Parameters
        ----------
        d_face : tuple of Array
            Face coefficients ``(d_east, d_north)`` of shape ``grid.shape`` (east and north faces of each cell).

        Returns
        -------
        lineax.FunctionLinearOperator
            Operator on cell arrays tagged ``symmetric_tag`` and ``negative_semidefinite_tag``; its kernel is
            the constants when every ``d_f > 0``.

        Raises
        ------
        ValueError
            If a coefficient array is not of shape ``grid.shape``.
        """
        de, dn = d_face
        _check_shapes(self.grid, d_east=de, d_north=dn)
        hx, hy = self._spacing()

        def apply(p: CellArray) -> CellArray:
            ex = (de * (_east(p) - p) - _west(de) * (p - _west(p))) / (hx * hx)
            ey = (dn * (_north(p) - p) - _south(dn) * (p - _south(p))) / (hy * hy)
            return ex + ey

        structure = jax.ShapeDtypeStruct(self.grid.shape, de.dtype)
        tags = frozenset({lx.symmetric_tag, lx.negative_semidefinite_tag})
        return lx.FunctionLinearOperator(apply, structure, tags=tags)

    def explicit_rhs(self, s: CollocatedState, t: ScalarLike, params: Params) -> CollocatedState:
        """Return the semi-discrete tendency ``(-A(F) u - g_x, -A(F) v - g_y, 0, 0, 0)``.

        Parameters
        ----------
        s : CollocatedState
            ``(u, v, p, F_east, F_north)``, each of shape ``grid.shape``.
        t : ScalarLike
            Time (unused: the model is autonomous).
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        CollocatedState
            Tendency; pressure and flux slots are zero.
        """
        u, v, p, fe, fn = s
        _check_shapes(self.grid, u=u, v=v, p=p, F_east=fe, F_north=fn)
        hx, hy = self._spacing()
        nu = _nu(params, u)
        gx, gy = _gradient(p, hx, hy)
        du = -_momentum_apply(fe, fn, u, nu, hx, hy) - gx
        dv = -_momentum_apply(fe, fn, v, nu, hx, hy) - gy
        return (du, dv, jnp.zeros_like(p), jnp.zeros_like(fe), jnp.zeros_like(fn))

    def implicit_rhs(self, s: CollocatedState, t: ScalarLike, params: Params) -> CollocatedState:
        """Return zeros: the model is fully explicit (PISO uses the assembly hooks instead).

        Parameters
        ----------
        s : CollocatedState
            Model state.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        CollocatedState
            Zeros with the structure of ``s``.
        """
        u, v, p, fe, fn = s
        return (jnp.zeros_like(u), jnp.zeros_like(v), jnp.zeros_like(p), jnp.zeros_like(fe), jnp.zeros_like(fn))

    def max_stable_dt(self, s: CollocatedState, params: Params) -> Scalar:
        """Return ``min(advective_dt(F, cfl=1), diffusive_dt(nu, number=1))`` on the stored fluxes.

        Parameters
        ----------
        s : CollocatedState
            Model state; the convecting speeds are ``(F_east, F_north)``.
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        Scalar
            Time-step bound in the dtype of the state.
        """
        _, _, _, fe, fn = s
        spacing = self._spacing()
        adv = advective_dt(jnp.stack([fe, fn], axis=-1), spacing, cfl=1.0)
        diff = diffusive_dt(jnp.full(self.grid.shape, _nu(params, fe)), spacing, number=1.0)
        return jnp.minimum(adv, diff)

    def conserved_totals(self, s: CollocatedState) -> Float[Array, " n_cons"]:
        """Return the momentum totals ``(sum_P u V, sum_P v V)``.

        Parameters
        ----------
        s : CollocatedState
            Model state.

        Returns
        -------
        Array of shape (2,)
            Volume-weighted momentum per component.
        """
        u, v, _, _, _ = s
        vol = math.prod(self._spacing())
        return vol * jnp.stack([jnp.sum(u), jnp.sum(v)])

    def ops_per_step(self) -> int:
        """Return ``4 x 40``: the dependent chain of one tendency times the four stages of the smoke RK4 step.

        Returns
        -------
        int
            Operation count used for round-off tolerances.
        """
        return 4 * _OPS_PER_RHS


def make_collocated(
    *,
    shape: tuple[int, int] = (16, 16),
    lower: tuple[float, float] = (0.0, 0.0),
    upper: tuple[float, float] = (2.0 * math.pi, 2.0 * math.pi),
) -> CollocatedNavierStokes:
    """Return the periodic collocated model on ``shape`` cells of ``[lower, upper]`` (registry factory).

    Parameters
    ----------
    shape : tuple of int, optional
        Cells per axis (default 16 x 16).
    lower, upper : tuple of float, optional
        Domain bounds (default ``[0, 2 pi]^2``).

    Returns
    -------
    CollocatedNavierStokes
        Model with a halo-1 ``UniformGrid`` and order-2 periodic ``GhostBC``.

    Examples
    --------
    >>> make_collocated(shape=(4, 6)).grid.shape
    (4, 6)
    """
    grid = UniformGrid(shape=shape, lower=lower, upper=upper, halo=1)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=2)
    return CollocatedNavierStokes(grid=grid, bc=bc)


def _kinetic(s: CollocatedState) -> Scalar:
    """Objective ``sum (u^2 + v^2)`` of a state (used by AD tests)."""
    return jnp.sum(s[0] ** 2 + s[1] ** 2)


def _smoke_case() -> Case:
    """Periodic 16 x 16 Taylor-Green, RK4, ``nu = 0.1``, ``dt = h/16``, 8 steps (contract section 9).

    The cell values are Taylor-Green at ``t = 0`` and the face fluxes are the exact face-normal velocities,
    which are discretely solenoidal on square cells.
    """
    model = make_collocated()
    params = {"nu": 0.1}
    xy = model.grid.coordinates("cell").astype(jnp.float64)
    x, y = xy[..., 0], xy[..., 1]
    hx, hy = model.grid.spacing
    u, v, p = taylor_green(x, y, 0.0, params)
    fe = taylor_green(x + 0.5 * hx, y, 0.0, params)[0]
    fn = taylor_green(x, y + 0.5 * hy, 0.0, params)[1]
    state0: CollocatedState = (u, v, p, fe, fn)
    return Case(model, RK4(), state0, params, hx / 16.0, 8, _kinetic)


COLLOCATED_ROW = SolverEntry(metadata=CollocatedNavierStokes.metadata, factory=make_collocated, smoke_case=_smoke_case)
"""Registry row ``fv2d.ins.collocated.rhiechow`` (metadata is the class ``ClassVar`` itself, section 9)."""
