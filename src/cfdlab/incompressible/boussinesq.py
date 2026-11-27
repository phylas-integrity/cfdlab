"""Boussinesq natural convection on a 2D MAC grid with projection (nondimensional, thermal diffusion time).

Discretization: face velocities ``(u_0, u_1)`` and the cell temperature ``T`` on a 2D ``StaggeredGrid``.
In units of the thermal diffusion time (Spiegel and Veronis 1960),

``u_t + C(u) = -grad p + Pr L u + Ra Pr T e_g``, ``T_t + div(u T) = L T``,

with ``C`` the second-order Morinishi et al. (1998) convection form, ``L`` the three-point (velocity) and
five-point (temperature) Laplacians, ``e_g`` the unit vector of ``gravity_axis`` (buoyancy along ``+e_g``,
so the heated wall is the low one) and the injected MAC projection ``P`` (Chorin 1968). The buoyancy at the
``face{g}`` unknowns is the two-point average of ``T``; the temperature flux through every face is the face
velocity times the two-point average of ``T`` (ghosts from ``StaggeredScalarBC``), so ``sum T h_x h_y``
changes only through boundary fluxes. Velocity boundary data and ghosts come from ``StaggeredVelocityBC``;
the boundary-face slabs of the normal component on wall axes have zero tendency. The velocity tendency
is ``P(explicit_part + implicit_linear + implicit_affine)`` and the temperature tendency the plain sum.

Design order: 2 in space; time order from the injected stepper (``time_order = None``).

AD modes: polynomial in the state followed by the linear projection; forward and reverse mode are exact
through the injected solver. ``rb_growth_rate`` uses ``jax.jacfwd`` and NumPy eigensolvers (forward-only
diagnostic). The registry row declares ``ad_modes = {"jvp", "vjp_unrolled", "vjp_checkpointed"}`` (step 29d,
measured in tests/ad/test_incompressible_ad.py about a perturbed conduction state, amendment 19).

Invariants: the conduction state (``u = 0``, ``T`` linear between Dirichlet walls along ``gravity_axis``)
is an exact steady state (registry claim ``steady_state``): buoyancy depending on the gravity coordinate
only is a discrete gradient on the ``face{g}`` unknowns and is removed by ``P``, and the order-2 Dirichlet
closure is exact for a linear profile. Heat content is conserved with periodic and adiabatic boundaries.

Limitations: 2D only; uniform spacing; ``conduction_state`` needs ``Dirichlet`` temperature rules on both
sides of ``gravity_axis`` with values constant along the wall; ``solenoidal_basis`` materializes ``P``
(dense, small grids); compatibility of nonzero boundary data is the caller's responsibility.

References
----------
- Spiegel, E. A. and Veronis, G. (1960). On the Boussinesq approximation for a compressible fluid.
  Astrophys. J. 131, 442-447. doi:10.1086/146849
- Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
- Chorin, A. J. (1968). doi:10.1090/S0025-5718-1968-0242392-2
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962
- Chandrasekhar, S. (1961). Hydrodynamic and Hydromagnetic Stability. Oxford, Clarendon Press, chapter II
  (Rayleigh-Benard onset; no DOI).
"""

import math
from typing import ClassVar, TypeAlias, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.bc.ghost import ConvectiveOutflow, Dirichlet, Neumann, NoSlip, Periodic
from cfdlab.bc.staggered import FreeSlip, StaggeredScalarBC, StaggeredVelocityBC
from cfdlab.core.field import point_shape
from cfdlab.core.interfaces import Case, Field, Params, SolverEntry, SolverMetadata
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import AbstractProjectionModel
from cfdlab.incompressible.convection import ConvectionForm, mac_convection, mac_viscous
from cfdlab.incompressible.projection import MACProjection, MACState, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.time.cfl import advective_dt, diffusive_dt
from cfdlab.time.explicit import RK4

__all__ = [
    "BOUSSINESQ_ROW",
    "BoussinesqMAC",
    "BoussinesqState",
    "conduction_state",
    "make_boussinesq",
    "rb_growth_rate",
    "solenoidal_basis",
]

BoussinesqState: TypeAlias = tuple[Float[Array, "*f0"], Float[Array, "*f1"], Float[Array, "nx ny"]]
"""``(u_0, u_1, T)``: face velocities and the cell temperature."""

_OPS_PER_RHS = 60  # dependent chain of one tendency before the projection (velocity and temperature terms)
_OPS_SOLVE = 8  # contract section 2.2: a transform-based solve counts 4 ceil(log2 N_cells) + 8


def _face_shape(grid: StaggeredGrid, d: int) -> tuple[int, ...]:
    return point_shape(grid, ("face0", "face1")[d])


def _zero_boundary(u: MACState, grid: StaggeredGrid) -> MACState:
    """Zero the two boundary-face slabs of the normal component on every wall axis."""
    out: list[Float[Array, ...]] = []
    for d, ud in enumerate(u):
        if grid.periodic[d]:
            out.append(ud)
        else:
            out.append(ud.at[(slice(None),) * d + (0,)].set(0.0).at[(slice(None),) * d + (-1,)].set(0.0))
    return tuple(out)


def _add(*terms: MACState) -> MACState:
    return tuple(cast(Float[Array, "..."], sum(parts[1:], parts[0])) for parts in zip(*terms, strict=True))


def _param(params: Params, name: str, like: Float[Array, "..."]) -> Float[Array, ""]:
    return jnp.asarray(params[name]).astype(like.dtype)


def _interior_slices(grid: StaggeredGrid) -> tuple[slice, ...]:
    h = grid.halo
    return tuple(slice(h, h + n) for n in grid.shape)


def _face_average(tp: Float[Array, "..."], grid: StaggeredGrid, d: int) -> Float[Array, "..."]:
    """Two-point average of the padded cell scalar ``tp`` on the ``face{d}`` points."""
    h, nf = grid.halo, _face_shape(grid, d)
    lo = list(_interior_slices(grid))
    hi = list(_interior_slices(grid))
    lo[d] = slice(h - 1, h - 1 + nf[d])
    hi[d] = slice(h, h + nf[d])
    return 0.5 * (tp[tuple(lo)] + tp[tuple(hi)])


def _cell_laplacian(tp: Float[Array, "..."], grid: StaggeredGrid) -> Float[Array, "nx ny"]:
    """Five-point Laplacian of the padded cell scalar ``tp`` at the cells."""
    h = grid.halo
    inner = _interior_slices(grid)
    c = tp[inner]
    total = jnp.zeros_like(c)
    for k, hk in enumerate(grid.spacing):
        up = list(inner)
        dn = list(inner)
        up[k] = slice(h + 1, h + 1 + grid.shape[k])
        dn[k] = slice(h - 1, h - 1 + grid.shape[k])
        total = total + (tp[tuple(up)] - 2.0 * c + tp[tuple(dn)]) / (hk * hk)
    return total


def _flux_divergence(flux: MACState, grid: StaggeredGrid) -> Float[Array, "nx ny"]:
    """``sum_d (F_d[i + 1] - F_d[i]) / h_d`` of face fluxes (periodic axes wrap)."""
    total: Float[Array, "nx ny"] | None = None
    for d, f in enumerate(flux):
        upper = jnp.roll(f, -1, axis=d) if grid.periodic[d] else jax.lax.slice_in_dim(f, 1, f.shape[d], axis=d)
        lower = f if grid.periodic[d] else jax.lax.slice_in_dim(f, 0, f.shape[d] - 1, axis=d)
        term = (upper - lower) / grid.spacing[d]
        total = term if total is None else total + term
    assert total is not None
    return total


_METADATA = SolverMetadata(
    key="fd2d.boussinesq.mac.projection",
    family="fd",
    equations="boussinesq2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=2,
    time_order=None,
    invariants=frozenset({"steady_state"}),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1086/146849", "10.1063/1.1761178", "10.1090/S0025-5718-1968-0242392-2", "10.1006/jcph.1998.5962"),
)


class BoussinesqMAC(AbstractProjectionModel[BoussinesqState]):
    r"""Final. Projected Boussinesq model on a 2D MAC grid, nondimensional in the thermal diffusion time.

    Parameters
    ----------
    grid : StaggeredGrid
        2D grid of the face velocities and the cell temperature.
    bc : StaggeredVelocityBC
        Velocity boundary condition, ``Periodic`` exactly on the periodic grid axes.
    temperature_bc : StaggeredScalarBC
        Temperature boundary condition (Phase 01 rules), ``Periodic`` exactly on the periodic axes.
    projection : MACProjection
        Injected projection on ``grid``.
    form : {"divergence", "advective", "skew"}
        Convection form (static).
    gravity_axis : int
        Axis ``g`` of the buoyancy ``+Ra Pr T e_g`` (static), 0 or 1.

    Raises
    ------
    ValueError
        At construction if ``grid.ndim != 2``, a BC has not one rule pair per axis, the velocity or
        temperature rules are inconsistent with ``grid.periodic``, ``gravity_axis`` is not 0 or 1, or
        ``projection.grid != grid``.

    Notes
    -----
    .. math::

        \frac{du}{dt} = P\big[-C(u) + Pr\, L u + Ra\, Pr\, \overline{T}^{g} e_g\big], \qquad
        \frac{dT}{dt} = -\nabla_h \cdot (u\, \overline{T}) + L T,

    with ``Ra = params["Ra"]`` and ``Pr = params["Pr"]``; the overline is the two-point average of ``T``
    onto the face points.

    References
    ----------
    - Spiegel, E. A. and Veronis, G. (1960). doi:10.1086/146849
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962

    Examples
    --------
    >>> m = make_boussinesq(shape=(8, 8))
    >>> m.metadata.key, m.gravity_axis
    ('fd2d.boussinesq.mac.projection', 1)
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    grid: StaggeredGrid
    bc: StaggeredVelocityBC
    temperature_bc: StaggeredScalarBC
    projection: MACProjection
    form: ConvectionForm = eqx.field(static=True)
    gravity_axis: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (section 2.2)."""
        g = self.grid
        if g.ndim != 2:
            raise ValueError(f"the Boussinesq model is 2D only, got a grid with ndim={g.ndim}")
        for name, rules in (("bc", self.bc.rules), ("temperature_bc", self.temperature_bc.rules)):
            if len(rules) != g.ndim:
                raise ValueError(f"{name} has {len(rules)} rule pairs but the grid has {g.ndim} axes")
            for d, pair in enumerate(rules):
                if isinstance(pair[0], Periodic) != g.periodic[d]:
                    raise ValueError(f"{name} axis {d}: rules {pair!r} are inconsistent with grid.periodic[{d}]")
        if self.gravity_axis not in (0, 1):
            raise ValueError(f"gravity_axis must be 0 or 1, got {self.gravity_axis}")
        if self.projection.grid != g:
            raise ValueError("projection.grid must be the model grid")

    # ---------------------------------------------------------------- internal pieces

    def _pad_t(self, temp: Float[Array, "nx ny"], t: ScalarLike, params: Params) -> Float[Array, "..."]:
        f = Field(temp[..., None], self.grid, "cell", ("T",))
        return self.temperature_bc.pad(f, t, params)[..., 0]

    def _pad_u(self, u: MACState, t: ScalarLike, params: Params) -> tuple[Float[Array, "..."], ...]:
        return self.bc.pad_velocity(u, self.grid, t, params)

    def _zeros(self, s: BoussinesqState) -> BoussinesqState:
        return (jnp.zeros_like(s[0]), jnp.zeros_like(s[1]), jnp.zeros_like(s[2]))

    def _parts(self, s: BoussinesqState, t: ScalarLike, params: Params) -> BoussinesqState:
        """Unprojected total tendency ``explicit_part + implicit_linear + implicit_affine``."""
        e = self.explicit_part(s, t, params)
        lin = self.implicit_linear(s, params)
        aff = self._affine(self._zeros(s), t, params)
        return (e[0] + lin[0] + aff[0], e[1] + lin[1] + aff[1], e[2] + lin[2] + aff[2])

    def _affine(self, zeros: BoussinesqState, t: ScalarLike, params: Params) -> BoussinesqState:
        pr = _param(params, "Pr", zeros[2])
        lift = _zero_boundary(mac_viscous(self._pad_u(zeros[:2], t, params), self.grid), self.grid)
        lt = _cell_laplacian(self._pad_t(zeros[2], t, params), self.grid)
        return (pr * lift[0], pr * lift[1], lt)

    # ---------------------------------------------------------------- AbstractProjectionModel hooks

    def velocity(self, s: BoussinesqState) -> MACState:
        """Return the face velocity ``(u_0, u_1)`` of a state.

        Parameters
        ----------
        s : BoussinesqState
            ``(u_0, u_1, T)``.

        Returns
        -------
        tuple of Array
            The velocity components.
        """
        return (s[0], s[1])

    def with_velocity(self, s: BoussinesqState, u: MACState) -> BoussinesqState:
        """Return ``(u_0, u_1, T)`` with the velocity of ``u`` and the temperature of ``s``.

        Parameters
        ----------
        s : BoussinesqState
            Current state.
        u : tuple of Array
            New face velocity.

        Returns
        -------
        BoussinesqState
            Updated state.
        """
        return (u[0], u[1], s[2])

    def explicit_part(self, s: BoussinesqState, t: ScalarLike, params: Params) -> BoussinesqState:
        """Return ``(-C(u) + Ra Pr avg(T) e_g, -div(u avg(T)))``, zero on boundary-data faces (unprojected).

        Parameters
        ----------
        s : BoussinesqState
            ``(u_0, u_1, T)``; velocity boundary faces are overwritten from ``bc`` before use.
        t : ScalarLike
            Time of the boundary data.
        params : PyTree
            ``params["Ra"]``, ``params["Pr"]`` and boundary-data parameters.

        Returns
        -------
        BoussinesqState
            Explicit tendency, dtype of ``s``.
        """
        u = self.bc.apply_normal((s[0], s[1]), self.grid, t, params)
        conv = mac_convection(self._pad_u(u, t, params), self.grid, self.form)
        tp = self._pad_t(s[2], t, params)
        rapr = _param(params, "Ra", s[2]) * _param(params, "Pr", s[2])
        g = self.gravity_axis
        mom = [-c for c in conv]
        mom[g] = mom[g] + rapr * _face_average(tp, self.grid, g)
        mom_t = _zero_boundary(tuple(mom), self.grid)
        flux = tuple(u[d] * _face_average(tp, self.grid, d) for d in range(2))
        return (mom_t[0], mom_t[1], -_flux_divergence(flux, self.grid))

    def implicit_linear(self, s: BoussinesqState, params: Params) -> BoussinesqState:
        """Return ``(Pr L_0 u, L_0 T)`` with homogeneous boundary data.

        Parameters
        ----------
        s : BoussinesqState
            ``(u_0, u_1, T)`` (velocity boundary-data faces are ignored).
        params : PyTree
            ``params["Pr"]``.

        Returns
        -------
        BoussinesqState
            Linear tendency, dtype of ``s``.

        Notes
        -----
        ``L_0 q = L(pad(q)) - L(pad(0))`` for both fields: the ghost fills are affine, so the boundary data
        cancel exactly.
        """
        z = self._zeros(s)
        pr = _param(params, "Pr", s[2])
        lu = mac_viscous(self._pad_u(s[:2], 0.0, params), self.grid)
        l0 = mac_viscous(self._pad_u(z[:2], 0.0, params), self.grid)
        lin = _zero_boundary((lu[0] - l0[0], lu[1] - l0[1]), self.grid)
        lt = _cell_laplacian(self._pad_t(s[2], 0.0, params), self.grid)
        lt0 = _cell_laplacian(self._pad_t(z[2], 0.0, params), self.grid)
        return (pr * lin[0], pr * lin[1], lt - lt0)

    def implicit_affine(self, t: ScalarLike, params: Params) -> BoussinesqState:
        """Return the boundary lifts ``(Pr L(pad(0, t)), L(pad_T(0, t)))`` in the default float dtype.

        Parameters
        ----------
        t : ScalarLike
            Time of the boundary data.
        params : PyTree
            ``params["Pr"]`` and boundary-data parameters.

        Returns
        -------
        BoussinesqState
            Affine tendency, zero on velocity boundary-data faces.
        """
        z = (jnp.zeros(_face_shape(self.grid, 0)), jnp.zeros(_face_shape(self.grid, 1)), jnp.zeros(self.grid.shape))
        return self._affine(z, t, params)

    def implicit_is_symmetric(self) -> bool:
        """Return True iff the implicit operators are W-symmetric: order-2 closures and no outflow side.

        Returns
        -------
        bool
            Whether CG applies to the implicit solves.
        """
        outflow = any(isinstance(r, ConvectiveOutflow) for pair in self.bc.rules for r in pair)
        return self.bc.order == 2 and self.temperature_bc.order == 2 and not outflow

    # ---------------------------------------------------------------- AbstractModel

    def explicit_rhs(self, s: BoussinesqState, t: ScalarLike, params: Params) -> BoussinesqState:
        """Return ``(P r_u, r_T)``: projected velocity tendency and temperature tendency.

        Parameters
        ----------
        s : BoussinesqState
            ``(u_0, u_1, T)``.
        t : ScalarLike
            Time of the boundary data.
        params : PyTree
            ``params["Ra"]``, ``params["Pr"]``.

        Returns
        -------
        BoussinesqState
            Tendency, dtype of ``s``; zero on velocity boundary-data faces (Orlanski on outflow faces).

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        r = self._parts(s, t, params)
        out = self.bc.outflow_tendency((s[0], s[1]), self.grid, t, params)
        pu = self.projection(_add((r[0], r[1]), out)).velocity
        return (pu[0], pu[1], r[2])

    def implicit_rhs(self, s: BoussinesqState, t: ScalarLike, params: Params) -> BoussinesqState:
        """Return zeros: the method-of-lines model is explicit (fractional-step steppers use the hooks).

        Parameters
        ----------
        s : BoussinesqState
            Model state.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        BoussinesqState
            Zeros shaped like ``s``.
        """
        return self._zeros(s)

    def max_stable_dt(self, s: BoussinesqState, params: Params) -> Scalar:
        """Return ``min(advective_dt(cfl=1), diffusive_dt(max(Pr, 1), number=1))``.

        Parameters
        ----------
        s : BoussinesqState
            Model state; the advective bound uses ``max |u_d|`` per component.
        params : PyTree
            ``params["Pr"]``.

        Returns
        -------
        Scalar
            Time-step bound in the dtype of ``s``.
        """
        speed = jnp.stack([jnp.max(jnp.abs(s[0])), jnp.max(jnp.abs(s[1]))])[None, :]
        adv = advective_dt(speed, self.grid.spacing, cfl=1.0)
        kappa = jnp.maximum(_param(params, "Pr", s[2]), 1.0)
        return jnp.minimum(adv, diffusive_dt(jnp.full(self.grid.shape, kappa), self.grid.spacing, number=1.0))

    def conserved_totals(self, s: BoussinesqState) -> Float[Array, " n_cons"]:
        """Return the heat content ``sum T h_x h_y`` (conserved with periodic and adiabatic boundaries).

        Parameters
        ----------
        s : BoussinesqState
            Model state.

        Returns
        -------
        Array of shape (1,)
            Heat content in the dtype of ``s``.
        """
        return (math.prod(self.grid.spacing) * jnp.sum(s[2]))[None]

    def ops_per_step(self) -> int:
        """Return ``4 x (60 + 4 ceil(log2 N_cells) + 8)``: a four-stage step of the dependent chain.

        Returns
        -------
        int
            Operation count used for round-off tolerances.
        """
        return 4 * (_OPS_PER_RHS + 4 * math.ceil(math.log2(math.prod(self.grid.shape))) + _OPS_SOLVE)


def conduction_state(model: BoussinesqMAC, params: Params) -> BoussinesqState:
    """Return the conduction state: ``u = 0`` and ``T`` linear between the Dirichlet walls along ``gravity_axis``.

    Parameters
    ----------
    model : BoussinesqMAC
        Model whose temperature rules on ``gravity_axis`` are ``Dirichlet`` on both sides.
    params : PyTree
        Parameters passed to the boundary-data callables.

    Returns
    -------
    BoussinesqState
        ``(u_0, u_1, T)`` in the default float dtype; ``T = T_low + (T_high - T_low) (x_g - lower) / L_g`` at
        the cell centres, with the wall values read at each wall face.

    Raises
    ------
    ValueError
        If a temperature rule on ``gravity_axis`` is not ``Dirichlet``.
    """
    g, grid = model.gravity_axis, model.grid
    low, high = model.temperature_bc.rules[g]
    if not (isinstance(low, Dirichlet) and isinstance(high, Dirichlet)):
        raise ValueError(f"conduction_state needs Dirichlet temperature rules on gravity axis {g}, got {(low, high)!r}")
    cells = grid.coordinates("cell")
    wall = jnp.take(cells, jnp.array([0]), axis=g)
    t_low = low.value(wall.at[..., g].set(grid.lower[g]), 0.0, params)[..., 0]
    t_high = high.value(wall.at[..., g].set(grid.upper[g]), 0.0, params)[..., 0]
    xi = (cells[..., g] - grid.lower[g]) / (grid.upper[g] - grid.lower[g])
    temp = t_low + (t_high - t_low) * xi
    zero = (jnp.zeros(_face_shape(grid, 0)), jnp.zeros(_face_shape(grid, 1)))
    u = model.bc.apply_normal(zero, grid, 0.0, params)
    return (u[0], u[1], temp)


def _unknown_index(model: BoussinesqMAC) -> tuple[np.ndarray, ...]:
    """Flat indices of the velocity unknowns (boundary-data faces excluded) per component (``face_weights > 0``)."""
    grid = model.grid
    out: list[np.ndarray] = []
    for d in range(grid.ndim):
        mask = np.ones(_face_shape(grid, d), dtype=bool)
        if not grid.periodic[d]:
            mask[(slice(None),) * d + (0,)] = False
            mask[(slice(None),) * d + (-1,)] = False
        out.append(np.flatnonzero(mask))
    return tuple(out)


def _scatter(model: BoussinesqMAC, z: Float[Array, " n"], base: MACState) -> MACState:
    """Write the unknown vector ``z`` into a copy of the face fields ``base``."""
    idx = _unknown_index(model)
    out: list[Float[Array, ...]] = []
    start = 0
    for d, ix in enumerate(idx):
        flat = base[d].ravel().at[ix].set(z[start : start + ix.size])
        out.append(flat.reshape(base[d].shape))
        start += ix.size
    return tuple(out)


def _gather(model: BoussinesqMAC, u: MACState) -> Float[Array, " n"]:
    idx = _unknown_index(model)
    return jnp.concatenate([u[d].ravel()[ix] for d, ix in enumerate(idx)])


def solenoidal_basis(model: BoussinesqMAC, remove_mean_flow: bool) -> Float[Array, "n_vel n_sol"]:
    """Return an orthonormal basis of the discretely solenoidal velocity unknowns (dense, small grids).

    Parameters
    ----------
    model : BoussinesqMAC
        Model whose projection is materialized.
    remove_mean_flow : bool
        Project out the uniform flow along every periodic axis (an exact neutral mode between free-slip
        walls) and re-orthonormalize by SVD.

    Returns
    -------
    Array of shape ``(n_vel, n_sol)``
        Columns spanning the range of ``P`` on the velocity unknowns (component 0 then 1, row-major,
        boundary-data faces excluded).

    Raises
    ------
    ValueError
        If ``remove_mean_flow`` is set and no axis is periodic.

    Notes
    -----
    ``P`` restricted to the unknowns is symmetric because the weight ``prod h`` is constant; its eigenvalues
    are 0 and 1 (``numpy.linalg.eigh``), and the eigenvectors with eigenvalue above 1/2 are returned.
    """
    if remove_mean_flow and not any(model.grid.periodic):
        raise ValueError("remove_mean_flow needs a periodic axis")
    zero = (jnp.zeros(_face_shape(model.grid, 0)), jnp.zeros(_face_shape(model.grid, 1)))
    n = int(sum(ix.size for ix in _unknown_index(model)))

    @jax.jit
    def apply(z: Float[Array, " n"]) -> Float[Array, " n"]:
        return _gather(model, model.projection(_scatter(model, z, zero)).velocity)

    eye = np.eye(n)
    cols = [np.asarray(jax.vmap(apply)(jnp.asarray(eye[k : k + 256]))) for k in range(0, n, 256)]
    p = np.concatenate(cols, axis=0).T
    lam, vec = np.linalg.eigh(0.5 * (p + p.T))
    q = vec[:, lam > 0.5]
    if remove_mean_flow:
        idx = _unknown_index(model)
        start = 0
        for d, ix in enumerate(idx):
            if model.grid.periodic[d]:
                m = np.zeros(n)
                m[start : start + ix.size] = 1.0 / math.sqrt(ix.size)
                q = q - np.outer(m, m @ q)
            start += ix.size
        uu, sv, _ = np.linalg.svd(q, full_matrices=False)
        q = uu[:, sv > 0.5]
    return jnp.asarray(q)


def rb_growth_rate(
    model: BoussinesqMAC, base: BoussinesqState, params: Params, basis: Float[Array, "n_vel n_sol"]
) -> Scalar:
    """Return ``max Re eig`` of the Jacobian of ``explicit_rhs`` at ``base`` on the solenoidal subspace.

    Parameters
    ----------
    model : BoussinesqMAC
        The model.
    base : BoussinesqState
        Base state (the conduction state for Rayleigh-Benard onset).
    params : PyTree
        ``params["Ra"]``, ``params["Pr"]``.
    basis : Array of shape ``(n_vel, n_sol)``
        Orthonormal solenoidal basis from ``solenoidal_basis``.

    Returns
    -------
    Scalar
        Largest real part of the eigenvalues of ``R = [[Q^T J_uu Q, Q^T J_uT], [J_Tu Q, J_TT]]``.

    Notes
    -----
    ``J`` is formed by ``jax.jacfwd`` over the velocity unknowns and the cell temperatures; the full Jacobian
    is rank deficient (``P`` maps gradients to zero), which the restriction to ``range P`` removes. Forward
    only (NumPy ``eigvals``).
    """
    vel0 = (base[0], base[1])
    zu0 = _gather(model, vel0)
    zt0 = base[2].ravel()

    def f(zu: Float[Array, " n"], zt: Float[Array, " m"]) -> tuple[Float[Array, " n"], Float[Array, " m"]]:
        u = _scatter(model, zu, vel0)
        r = model.explicit_rhs((u[0], u[1], zt.reshape(base[2].shape)), 0.0, params)
        return _gather(model, (r[0], r[1])), r[2].ravel()

    (juu, jut), (jtu, jtt) = (
        tuple(np.asarray(b) for b in row) for row in jax.jit(jax.jacfwd(f, argnums=(0, 1)))(zu0, zt0)
    )
    q = np.asarray(basis)
    r = np.block([[q.T @ juu @ q, q.T @ jut], [jtu @ q, jtt]])
    return jnp.asarray(float(np.max(np.real(np.linalg.eigvals(r)))))


def _one(x: Float[Array, "*face ndim"], t: ScalarLike, params: Params) -> Float[Array, "*face 1"]:
    """Wall temperature 1 (the heated low wall)."""
    return jnp.ones((*x.shape[:-1], 1), x.dtype)


def _zero(x: Float[Array, "*face ndim"], t: ScalarLike, params: Params) -> Float[Array, "*face 1"]:
    """Wall temperature 0, or zero heat flux (adiabatic wall)."""
    return jnp.zeros((*x.shape[:-1], 1), x.dtype)


def make_boussinesq(
    *,
    shape: tuple[int, int] = (16, 16),
    lower: tuple[float, float] = (0.0, 0.0),
    upper: tuple[float, float] = (1.0, 1.0),
    periodic_x: bool = False,
    free_slip: bool = False,
    form: ConvectionForm = "skew",
) -> BoussinesqMAC:
    """Return a Rayleigh-Benard configuration: gravity axis 1, ``T = 1`` low and ``T = 0`` high (registry factory).

    Parameters
    ----------
    shape : tuple of int, optional
        Cells per axis (default 16 x 16).
    lower, upper : tuple of float, optional
        Domain bounds (default the unit square).
    periodic_x : bool, optional
        Periodic axis 0; otherwise walls of the same velocity kind with adiabatic temperature (default).
    free_slip : bool, optional
        ``FreeSlip`` walls instead of fixed ``NoSlip`` walls (default no-slip).
    form : {"divergence", "advective", "skew"}, optional
        Convection form (default ``"skew"``).

    Returns
    -------
    BoussinesqMAC
        Order-2 closures, halo 1, ``FFTPoissonSolver`` projection.

    Examples
    --------
    >>> make_boussinesq(shape=(4, 6), periodic_x=True).grid.periodic
    (True, False)
    """
    grid = StaggeredGrid(shape=shape, lower=lower, upper=upper, periodic=(periodic_x, False), halo=1)
    wall = FreeSlip() if free_slip else NoSlip((0.0, 0.0))
    side_u = (Periodic(), Periodic()) if periodic_x else (wall, wall)
    side_t = (Periodic(), Periodic()) if periodic_x else (Neumann(flux=_zero), Neumann(flux=_zero))
    bc = StaggeredVelocityBC(rules=(side_u, (wall, wall)), order=2)
    tbc = StaggeredScalarBC(rules=(side_t, (Dirichlet(value=_one), Dirichlet(value=_zero))), order=2)
    problem = poisson_problem_for(grid)
    projection = MACProjection(grid=grid, problem=problem, solver=FFTPoissonSolver(problem))
    return BoussinesqMAC(grid=grid, bc=bc, temperature_bc=tbc, projection=projection, form=form, gravity_axis=1)


def _heat_objective(s: BoussinesqState) -> Scalar:
    """Objective ``sum T^2 + sum u_d^2`` of a state (used by AD tests)."""
    return jnp.sum(s[2] * s[2]) + jnp.sum(s[0] * s[0]) + jnp.sum(s[1] * s[1])


def _smoke_case() -> Case:
    """16 x 16 no-slip box, ``Ra = 1e5``, ``Pr = 0.71``, conduction state, RK4, ``dt = 1e-5``, 50 steps."""
    model = make_boussinesq()
    params = {"Ra": 1.0e5, "Pr": 0.71}
    return Case(model, RK4(), conduction_state(model, params), params, 1.0e-5, 50, _heat_objective)


BOUSSINESQ_ROW = SolverEntry(metadata=BoussinesqMAC.metadata, factory=make_boussinesq, smoke_case=_smoke_case)
"""Registry row ``fd2d.boussinesq.mac.projection`` (metadata is the class ``ClassVar`` itself, section 9)."""
