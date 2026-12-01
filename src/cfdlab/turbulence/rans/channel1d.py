"""Fully developed turbulent channel in one dimension: RANS closures on a stretched wall-normal grid.

Discretization: the full channel ``y in [0, 2]`` in wall units of the half height ``h`` and the friction velocity
``u_tau`` (``nu = 1 / Re_tau``, unit driving pressure gradient), ``n`` cells of
``StretchedGrid((n,), (0,), (2,), ("tanh",), (beta,))`` with ``n`` odd, so no node sits on ``y = 1``. Unknowns
live on the ``m = n - 1`` interior nodes; walls are Dirichlet (``U = 0``; ``nu~ = 0``; SST ``k = 0`` and
``omega_wall = 10 * 6 nu / (beta_1 d_1^2)``, the NASA TMR SST wall value). The momentum
equation is ``dU/dt = D(nu + nu_t, U) + 1`` and each closure variable obeys
``dq/dt = D(Gamma, q) + sources + cross_terms`` with the closure's pointwise terms (``AbstractRANSClosure``).
``D(mu, f)_i = (F_{i+1/2} - F_{i-1/2}) / (y_{i+1/2} - y_{i-1/2})`` with the conservative flux
``F_{i+1/2} = (mu_i + mu_{i+1}) / 2 (f_{i+1} - f_i) / (y_{i+1} - y_i)`` at the physical midpoints, and ``d/dy``
is the three-point formula on the non-uniform grid (docs/design/phase-10.md section 2.2). All terms are implicit
(``explicit_rhs`` is zero); steady states come from pseudo-time backward Euler continuation (Kelley and Keyes
1998) followed by ``adjoint.steady_ift.steady_state`` with a dense Newton solve.

Design order: 2 in space on smooth stretched grids; both operators are exact for quadratics on any grid (the
discrete Poiseuille profile ``U = Re_tau y (2 - y) / 2`` is an exact discrete steady state).

AD modes: ``jvp`` and ``vjp_implicit`` (the laminar row declares both; the SA and SST rows declare ``jvp`` only,
Phase 10 amendments 13 and 16: their registry Taylor cases miss the R1 positivity margin). Backward Euler stages and
the steady solve use optimistix Newton with ``ImplicitAdjoint`` (one dense adjoint solve per stage or root, no
unrolled Newton loop); ``solve_channel`` is differentiable in ``params`` (viscosity and closure coefficients) by the
implicit function theorem. No derivative is claimed on the model-defining switches of the closure (the
Spalart-Allmaras ``min(r, 10)`` tie, the ``S~`` guard, the ``chi > 0`` switch; the SST ``F1``, ``F2`` arguments, the
``CD_kw`` floor and the stress limiter, section 6) nor at ``dU/dy = 0`` (no node on ``y = 1``).

Invariants: the laminar row keeps its discrete Poiseuille state steady (``steady_state``); the SA row claims
``positivity`` (``nu~ > 0`` at every interior node) and ``limits`` (``nu~ = 0`` reduces it to the laminar row
exactly, every turbulence term carries a factor ``nu~``); the SST row claims ``positivity`` (``k, omega > 0``)
only (amendment 16: its ``k = 0`` limit holds pointwise but the Newton step leaves ``k`` at about ``-5e-14``,
whose Jacobian is NaN); the converged state satisfies the
total-stress line
``F_{i+1/2} = 1 - y_{i+1/2}`` on ``y < 1`` at round-off (flux telescoping with the unit forcing).

Limitations: the laminar guess diverged at ``Re_tau = 4000`` (contract section 9); the gated range is
``Re_tau <= 590``. Only wall-integrated closures (SA, SST) fit this geometry: the standard
k-epsilon model needs wall functions or damping, so no k-epsilon channel exists (contract Q2). ``limits`` specs
are built at the registry smoke parameters (``Re_tau = 180``; SST 178.12). SST (amendment 14, spike S-SST): the
default guess diverges on ``PSEUDO_DTS``, so SST solves use ``SST_PSEUDO_DTS`` (from ``1e-5``), converged at
``Re_tau`` 178 (``n`` 65) and 587 (``n`` 65, 129) but not at (178, 129); SST is not part of P10-C04.

References
----------
- Spalart, P. R. and Allmaras, S. R. (1992). A one-equation turbulence model for aerodynamic flows. AIAA paper
  92-0439. doi:10.2514/6.1992-439
- Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering applications. AIAA J.
  32(8), 1598-1605. doi:10.2514/3.12149
- Kelley, C. T. and Keyes, D. E. (1998). Convergence analysis of pseudo-transient continuation. SIAM Journal on
  Numerical Analysis 35(2), 508-523. doi:10.1137/S0036142996304796
- Moser, R. D., Kim, J. and Mansour, N. N. (1999). Direct numerical simulation of turbulent channel flow up to
  Re_tau = 590. Physics of Fluids 11, 943-945. doi:10.1063/1.869966
"""

import abc
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from jaxtyping import Array, Float, ScalarLike

from cfdlab.adjoint.steady_ift import steady_state
from cfdlab.core.interfaces import AbstractModel, AbstractNonlinearSolver, Case, Params, SolverEntry, SolverMetadata
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.invariants import LimitSpec
from cfdlab.time.implicit import BackwardEuler
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.k_omega_sst import KOmegaSST, SSTCoefficients
from cfdlab.turbulence.rans.spalart_allmaras import SpalartAllmaras

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations (section 2.1).

__all__ = [
    "CHANNEL_ROWS",
    "N_NEWTON",
    "PSEUDO_DTS",
    "SST_PSEUDO_DTS",
    "AbstractChannel1D",
    "ChannelGrid",
    "ChannelState",
    "LaminarChannel1D",
    "SAChannel1D",
    "SSTChannel1D",
    "channel_params",
    "default_guess",
    "make_channel",
    "newton_atol",
    "solve_channel",
]

# PHASE2: k-epsilon channel (wall functions or low-Re damping); no criterion uses it (contract Q2).

PSEUDO_DTS: tuple[float, ...] = tuple(float(x) for x in np.geomspace(1e-3, 1e3, 40))
"""Pre-registered pseudo-time ladder of ``solve_channel`` (contract section 3.4)."""
SST_PSEUDO_DTS: tuple[float, ...] = tuple(float(x) for x in np.geomspace(1e-5, 1e3, 40))
"""SST ladder, starting at ``1e-5`` (spike S-SST fallback (b), Phase 10 amendment 14)."""
N_NEWTON = 8  # max_steps of every Newton solve (section 3.4); also the n_newton of the LimitSpec op count
_C_ATOL = 10.0  # atol = 10 gamma(n_ops) max |terms| (section 3.4)
_OPS_POINT = 100  # flops of one residual entry (pointwise closure terms plus the two stencils), generous
_SMOKE_N, _SMOKE_BETA, _SMOKE_RE = 33, 3.0, 180.0
_SST_SMOKE_N, _SST_SMOKE_RE, _SST_SMOKE_DT = 65, 178.12, 1.0e-5  # amendment 14: the spike's converged case
_SST_GUESS_K = 1.0e-2  # section 3.4 SST guess k = 1e-2, omega = k / nu
_OMEGA_WALL = 10.0 * 6.0  # section 2.2: omega_wall = 10 * 6 nu / (beta_1 d_1^2) (NASA TMR SST wall value)
_DOI_SA = "10.2514/6.1992-439"
_DOI_SST = "10.2514/3.12149"
_DOI_PTC = "10.1137/S0036142996304796"


class ChannelGrid(eqx.Module):
    """Final. Wall-normal channel grid: ``n`` tanh-stretched cells on ``[0, 2]``, nodes, midpoints, wall distance.

    Parameters
    ----------
    n : int
        Number of cells, odd and ``>= 3`` (static); ``n + 1`` nodes, ``m = n - 1`` interior nodes.
    beta : float
        ``tanh`` stretching strength, ``0 < beta <= 10`` (static), clustering at both walls.

    Raises
    ------
    ValueError
        If ``n`` is even or below 3, or ``beta`` is outside ``(0, 10]``.

    Notes
    -----
    Nodes ``y_j = 1 + tanh(beta (2 j / n - 1)) / tanh(beta)`` (``StretchedGrid`` node map), physical midpoints
    ``y_{j+1/2} = (y_j + y_{j+1}) / 2`` and wall distance ``d_j = min(y_j, 2 - y_j)``. Geometry is computed from
    the static configuration at every call (no array leaves), in the dtype of the operand.
    """

    n: int = eqx.field(static=True)
    beta: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if self.n < 3 or self.n % 2 == 0:
            raise ValueError(f"n must be odd and >= 3 (no node on y = 1), got n={self.n}")
        if not 0.0 < self.beta <= 10.0:
            raise ValueError(f"beta must satisfy 0 < beta <= 10, got beta={self.beta}")

    @classmethod
    def make(cls, n: int, beta: float | int) -> "ChannelGrid":
        """Return the channel grid of ``n`` cells and stretching ``beta``.

        Parameters
        ----------
        n : int
            Number of cells, odd and ``>= 3``.
        beta : float or int
            ``tanh`` stretching strength in ``(0, 10]`` (coerced with ``float``).

        Returns
        -------
        ChannelGrid
            The grid.

        Raises
        ------
        ValueError
            If the configuration rules of the class are violated.

        Examples
        --------
        >>> ChannelGrid.make(5, 2).y.shape
        (6,)
        """
        return cls(n=int(n), beta=float(beta))

    @property
    def stretched(self) -> StretchedGrid:
        """The underlying ``StretchedGrid((n,), (0,), (2,), ("tanh",), (beta,), halo=0)``."""
        return StretchedGrid((self.n,), (0.0,), (2.0,), ("tanh",), (self.beta,), halo=0)

    @property
    def y(self) -> Float[Array, " n1"]:
        """All ``n + 1`` node coordinates, walls included."""
        return self.stretched.coordinates("node")[:, 0]

    @property
    def y_mid(self) -> Float[Array, " n"]:
        """The ``n`` physical midpoints ``(y_j + y_{j+1}) / 2``."""
        y = self.y
        return 0.5 * (y[1:] + y[:-1])

    @property
    def wall_distance(self) -> Float[Array, " n1"]:
        """Wall distance ``min(y, 2 - y)`` at all ``n + 1`` nodes (0 at both walls)."""
        y = self.y
        return jnp.minimum(y, 2.0 - y)

    def flux(self, mu: Float[Array, " n1"], f: Float[Array, " n1"]) -> Float[Array, " n"]:
        """Return the conservative face flux ``F_{j+1/2} = (mu_j + mu_{j+1}) / 2 (f_{j+1} - f_j) / (y_{j+1} - y_j)``.

        Parameters
        ----------
        mu : Array of shape ``(n + 1,)``
            Diffusivity at the nodes.
        f : Array of shape ``(n + 1,)``
            Nodal field, walls included.

        Returns
        -------
        Array of shape ``(n,)``
            Flux at the ``n`` midpoints, dtype of ``f``.
        """
        y = self.y.astype(f.dtype)
        return 0.5 * (mu[1:] + mu[:-1]) * (f[1:] - f[:-1]) / (y[1:] - y[:-1])

    def div_flux(self, mu: Float[Array, " n1"], f: Float[Array, " n1"]) -> Float[Array, " m"]:
        """Return ``D(mu, f)_i = (F_{i+1/2} - F_{i-1/2}) / (y_{i+1/2} - y_{i-1/2})`` at the interior nodes.

        Parameters
        ----------
        mu : Array of shape ``(n + 1,)``
            Diffusivity at the nodes.
        f : Array of shape ``(n + 1,)``
            Nodal field, walls included.

        Returns
        -------
        Array of shape ``(n - 1,)``
            Conservative second-order divergence; exact for quadratic ``f`` and constant ``mu``.
        """
        fl = self.flux(mu, f)
        ym = self.y_mid.astype(f.dtype)
        return (fl[1:] - fl[:-1]) / (ym[1:] - ym[:-1])

    def ddy(self, f: Float[Array, " n1"]) -> Float[Array, " m"]:
        """Return the three-point first derivative at the interior nodes.

        Parameters
        ----------
        f : Array of shape ``(n + 1,)``
            Nodal field, walls included.

        Returns
        -------
        Array of shape ``(n - 1,)``
            ``(h_-^2 f_{i+1} - h_+^2 f_{i-1} + (h_+^2 - h_-^2) f_i) / (h_- h_+ (h_- + h_+))``, exact for
            quadratics.
        """
        y = self.y.astype(f.dtype)
        hm = y[1:-1] - y[:-2]
        hp = y[2:] - y[1:-1]
        num = hm * hm * f[2:] - hp * hp * f[:-2] + (hp * hp - hm * hm) * f[1:-1]
        return num / (hm * hp * (hm + hp))


class ChannelState(eqx.Module):
    """Final. Interior-node channel state (walls are boundary conditions, not unknowns).

    Parameters
    ----------
    U : Array of shape ``(m,)``
        Mean velocity at the ``m = n - 1`` interior nodes.
    q : Array of shape ``(nvar, m)`` or None
        Turbulence variables; ``None`` for the laminar model (no closure variable, Phase 10 amendment 13).
    """

    U: Float[Array, " m"]
    q: Float[Array, "nvar m"] | None


def _pad(v: Float[Array, "*lead m"]) -> Float[Array, "*lead n1"]:
    """Append the Dirichlet wall value 0 at both ends of the last axis."""
    z = jnp.zeros((*v.shape[:-1], 1), v.dtype)
    return jnp.concatenate([z, v, z], axis=-1)


def _nu(params: Params, dtype: Any) -> Float[Array, ""]:
    return jnp.asarray(params["nu"], dtype)


_Terms = tuple[
    Float[Array, "nvar n1"], Float[Array, "nvar n"], Float[Array, " m"], Float[Array, "nvar m"], Float[Array, "nvar m"]
]


class AbstractChannel1D(AbstractModel[ChannelState]):
    """Fully developed channel ``dU/dt = D(nu + nu_t, U) + 1`` with an optional RANS closure (abstract).

    Fields ``grid`` (a ``ChannelGrid``) and ``closure`` (an ``AbstractRANSClosure`` or ``None``) are declared by
    the final classes. ``params`` holds ``"nu"`` (``1 / Re_tau``) and, with a closure, ``"coeffs"`` (default
    ``closure.default_coefficients()`` when absent).

    Notes
    -----
    Residual ``F(s) = (D(nu + nu_t, U) + 1, D(Gamma, q) + P - D + C)`` on the ``m`` interior nodes, with
    ``nu_t``, ``Gamma``, ``P - D`` and ``C`` the closure's eddy viscosity, diffusivities, sources and cross terms
    (``_closure_rhs`` of the final class). All of it is ``implicit_rhs``; ``explicit_rhs`` is zero.
    """

    grid: AbstractVar[ChannelGrid]
    closure: AbstractVar[AbstractRANSClosure | None]
    pseudo_dts: ClassVar[tuple[float, ...]] = PSEUDO_DTS
    """Default pseudo-time ladder of ``solve_channel`` for this model (``SST_PSEUDO_DTS`` for SST, amendment 14)."""

    @property
    def nvar(self) -> int:
        """Number of turbulence variables (0 without a closure)."""
        return 0 if self.closure is None else len(self.closure.names)

    @property
    def n_unknowns(self) -> int:
        """Unknowns of the dense Newton system, ``M = (1 + nvar) m``."""
        return (1 + self.nvar) * (self.grid.n - 1)

    def residual_ops(self) -> int:
        """Return the flop count of one residual evaluation, ``100 M`` (pointwise terms plus two stencils)."""
        return _OPS_POINT * self.n_unknowns

    def coefficients(self, params: Params) -> eqx.Module | None:
        """Return ``params["coeffs"]``, else the closure defaults (``None`` without a closure).

        Parameters
        ----------
        params : dict
            Model parameters.

        Returns
        -------
        eqx.Module or None
            Coefficient set of the closure.
        """
        if self.closure is None:
            return None
        if "coeffs" in params:
            return params["coeffs"]
        return self.closure.default_coefficients()

    def explicit_rhs(self, s: ChannelState, t: ScalarLike, params: Params) -> ChannelState:
        """Return zeros: every term is treated implicitly.

        Parameters
        ----------
        s : ChannelState
            State.
        t : ScalarLike
            Time (unused; the model is autonomous).
        params : dict
            Model parameters.

        Returns
        -------
        ChannelState
            Zeros with the structure of ``s``.
        """
        return jax.tree.map(jnp.zeros_like, s)

    def implicit_rhs(self, s: ChannelState, t: ScalarLike, params: Params) -> ChannelState:
        """Return ``(D(nu + nu_t, U) + 1, closure tendency)`` at the interior nodes.

        Parameters
        ----------
        s : ChannelState
            State.
        t : ScalarLike
            Time (unused).
        params : dict
            ``"nu"`` and optionally ``"coeffs"``.

        Returns
        -------
        ChannelState
            Tendency with the structure of ``s``.
        """
        nu = _nu(params, s.U.dtype)
        mu = nu + self.eddy_viscosity(s, params)
        r_u = self.grid.div_flux(mu, _pad(s.U)) + 1.0
        return ChannelState(U=r_u, q=self._closure_rhs(s, nu, params))

    def eddy_viscosity(self, s: ChannelState, params: Params) -> Float[Array, " n1"]:
        """Return ``nu_t`` at all ``n + 1`` nodes; the wall values are exactly 0.

        Parameters
        ----------
        s : ChannelState
            State.
        params : dict
            Model parameters.

        Returns
        -------
        Array of shape ``(n + 1,)``
            Eddy viscosity, zeros without a closure.
        """
        if self.closure is None:
            return jnp.zeros((self.grid.n + 1,), s.U.dtype)
        du = self.grid.ddy(_pad(s.U))
        d = self.grid.wall_distance.astype(s.U.dtype)[1:-1]
        c = self.coefficients(params)
        assert c is not None
        assert s.q is not None
        nut = self.closure.eddy_viscosity(s.q, du * du, d, _nu(params, s.U.dtype), c)
        return _pad(nut)

    @abc.abstractmethod
    def _terms(self, s: ChannelState, nu: Float[Array, ""], c: eqx.Module) -> _Terms:
        """Return the closure's nodal diffusivities, face fluxes, midpoint spacings, sources and cross terms."""

    def positive_parts(self, s: ChannelState) -> Float[Array, "m nvar"]:
        """Return the interior turbulence variables ``q^T`` (``PositivityModel``; walls are boundary values).

        Parameters
        ----------
        s : ChannelState
            State.

        Returns
        -------
        Array of shape ``(m, nvar)``
            Parts that must stay strictly positive.
        """
        if s.q is None:
            return jnp.zeros((s.U.shape[0], 0), s.U.dtype)
        return s.q.T

    @abc.abstractmethod
    def _closure_rhs(self, s: ChannelState, nu: Float[Array, ""], params: Params) -> Float[Array, "nvar m"] | None:
        """Closure tendency ``D(Gamma, q) + sources + cross_terms`` with the closure's wall values."""

    @abc.abstractmethod
    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the model's limit specifications (``LimitModel``, contract section 7.1)."""

    def max_stable_dt(self, s: ChannelState, params: Params) -> Float[Array, ""]:
        """Return the explicit diffusion limit ``min_j (y_{j+1} - y_j)^2 / (2 max Gamma)``.

        Parameters
        ----------
        s : ChannelState
            State.
        params : dict
            Model parameters.

        Returns
        -------
        Array of shape ``()``
            Bound for an explicit step; ``Gamma`` ranges over ``nu + nu_t`` and the closure diffusivities.
        """
        nu = _nu(params, s.U.dtype)
        gmax = jnp.max(nu + self.eddy_viscosity(s, params))
        c = self.coefficients(params)
        if self.closure is not None and c is not None and s.q is not None:
            gmax = jnp.maximum(gmax, jnp.max(self._terms(s, nu, c)[0]))
        dy = jnp.diff(self.grid.y.astype(s.U.dtype))
        return jnp.min(dy * dy) / (2.0 * gmax)

    def conserved_totals(self, s: ChannelState) -> Float[Array, " 0"]:
        """Return an empty array: the forced channel conserves nothing.

        Parameters
        ----------
        s : ChannelState
            State.

        Returns
        -------
        Array of shape ``(0,)``
            No conservation claim.
        """
        return jnp.zeros((0,), s.U.dtype)

    def ops_per_step(self) -> int:
        """Return ``N_NEWTON (residual_ops + M^3)``: one backward Euler step with a dense LU per Newton iteration.

        Returns
        -------
        int
            Operation count (contract section 7.1, amendment A2).
        """
        return N_NEWTON * (self.residual_ops() + self.n_unknowns**3)


_LAMINAR_METADATA = SolverMetadata(
    key="rans1d.channel.laminar.be",
    family="rans",
    equations="rans1d_channel",
    ad_modes=frozenset({"jvp", "vjp_implicit"}),
    space_order=2,
    time_order=1,
    invariants=frozenset({"steady_state"}),
    dtypes_verified=frozenset({"float64"}),
    references=(_DOI_PTC,),
)
_SA_METADATA = SolverMetadata(
    key="rans1d.channel.sa.be",
    family="rans",
    equations="rans1d_channel",
    ad_modes=frozenset({"jvp"}),  # human ruling, Phase 10 amendment 13 (R1 margin)
    space_order=2,
    time_order=1,
    invariants=frozenset({"positivity", "limits"}),
    dtypes_verified=frozenset({"float64"}),
    references=(_DOI_SA, _DOI_PTC),
)


class LaminarChannel1D(AbstractChannel1D):
    """Final. Laminar channel (no closure, ``q = None``), row ``rans1d.channel.laminar.be``.

    Parameters
    ----------
    grid : ChannelGrid
        Wall-normal grid (static).
    closure : None
        Must be ``None`` (static, default).

    Raises
    ------
    ValueError
        If ``closure`` is not ``None``.

    Notes
    -----
    ``dU/dt = nu D(1, U) + 1``; the steady state is the discrete Poiseuille profile ``U = y (2 - y) / (2 nu)``,
    exact on any grid because both operators are exact for quadratics. No limits (it is the reduced model).
    """

    metadata: ClassVar[SolverMetadata] = _LAMINAR_METADATA
    grid: ChannelGrid = eqx.field(static=True)
    closure: AbstractRANSClosure | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if self.closure is not None:
            raise ValueError(f"closure must be None for LaminarChannel1D, got {type(self.closure).__name__}")

    def _closure_rhs(self, s: ChannelState, nu: Float[Array, ""], params: Params) -> None:
        return None

    def _terms(self, s: ChannelState, nu: Float[Array, ""], c: eqx.Module) -> _Terms:
        """Raise ValueError: the laminar channel has no closure, so no closure terms (callers skip it)."""
        raise ValueError("LaminarChannel1D has no closure terms")

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return ``()``: the laminar channel is the reduced model of the closures' limits.

        Returns
        -------
        tuple
            Empty.
        """
        return ()


class SAChannel1D(AbstractChannel1D):
    """Final. Spalart-Allmaras channel, row ``rans1d.channel.sa.be``.

    Parameters
    ----------
    grid : ChannelGrid
        Wall-normal grid (static).
    closure : SpalartAllmaras
        The standard SA closure (static, default ``SpalartAllmaras()``).

    Raises
    ------
    ValueError
        If ``closure`` is not a ``SpalartAllmaras``.

    Notes
    -----
    ``q = (nu~,)`` with wall value 0 (TMR SA wall condition), ``Gamma = (nu + nu~) / sigma``, sources
    ``c_b1 S~ nu~ - c_w1 f_w (nu~ / d)^2`` with ``S = |dU/dy|`` and the cross term ``c_b2 / sigma (dnu~/dy)^2``;
    ``nu_t = nu~ f_v1``. Limit (section 7.1): ``nu~ = 0`` makes every turbulence term and ``nu_t`` exactly 0, so the
    model reduces to ``LaminarChannel1D`` on the same grid.
    """

    metadata: ClassVar[SolverMetadata] = _SA_METADATA
    grid: ChannelGrid = eqx.field(static=True)
    closure: AbstractRANSClosure | None = eqx.field(static=True, default_factory=SpalartAllmaras)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if not isinstance(self.closure, SpalartAllmaras):
            raise ValueError(f"closure must be SpalartAllmaras for SAChannel1D, got {type(self.closure).__name__}")

    def _terms(self, s: ChannelState, nu: Float[Array, ""], c: eqx.Module) -> _Terms:
        """Return the closure's nodal diffusivities, face fluxes, midpoint spacings, sources and cross terms.

        SA: the wall value of ``nu_tilde`` is 0; ``Gamma`` comes from the closure at all ``n + 1`` nodes.
        """
        assert self.closure is not None
        assert s.q is not None
        dtype = s.U.dtype
        du = self.grid.ddy(_pad(s.U))
        d_all = self.grid.wall_distance.astype(dtype)
        d = d_all[1:-1]
        qf = _pad(s.q)
        gamma = self.closure.diffusivities(qf, d_all, nu, c)
        fl = jax.vmap(self.grid.flux)(gamma, qf)
        dq = jax.vmap(self.grid.ddy)(qf)
        ym = self.grid.y_mid.astype(dtype)
        src = self.closure.sources(s.q, du * du, d, nu, c)
        return gamma, fl, ym[1:] - ym[:-1], src, self.closure.cross_terms(s.q, dq, d, nu, c)

    def _closure_rhs(self, s: ChannelState, nu: Float[Array, ""], params: Params) -> Float[Array, "nvar m"]:
        assert self.closure is not None
        c = self.coefficients(params)
        assert c is not None
        _, fl, dym, src, cross = self._terms(s, nu, c)
        return (fl[:, 1:] - fl[:, :-1]) / dym + src + cross

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the laminar limit ``nu~ = 0`` at the registry smoke parameters (``Re_tau = 180``).

        Returns
        -------
        tuple of LimitSpec
            One spec: ``state0`` the smoke guess with ``nu~ = 0``, reduced ``LaminarChannel1D`` on the same grid
            with the smoke stepper, ``project(s) = ChannelState(s.U, None)``, ``n_ops = ops_per_step()``.
        """
        full = _smoke_case(self)
        s0 = full.state0
        assert s0.q is not None
        limit0 = ChannelState(U=s0.U, q=jnp.zeros_like(s0.q))
        lam = LaminarChannel1D(grid=self.grid)
        reduced = Case(lam, full.stepper, _project(limit0), {"nu": full.params["nu"]}, full.dt, full.n_steps, _mean_u)
        return (LimitSpec("nu_tilde -> 0 (laminar)", limit0, reduced, _project, self.ops_per_step()),)


_SST_METADATA = SolverMetadata(
    key="rans1d.channel.sst.be",
    family="rans",
    equations="rans1d_channel",
    ad_modes=frozenset({"jvp"}),  # human ruling, Phase 10 amendment 16 (R1 margin)
    space_order=2,
    time_order=1,
    invariants=frozenset({"positivity"}),  # limits dropped, amendment 16
    dtypes_verified=frozenset({"float64"}),
    references=(_DOI_SST, _DOI_PTC),
)


class SSTChannel1D(AbstractChannel1D):
    """Final. Menter SST channel (``KOmegaSST("wall")``), row ``rans1d.channel.sst.be``.

    Parameters
    ----------
    grid : ChannelGrid
        Wall-normal grid (static).
    closure : KOmegaSST
        The SST closure with wall-distance blending (static, default ``KOmegaSST("wall")``).

    Raises
    ------
    ValueError
        If ``closure`` is not a ``KOmegaSST`` with ``blend = "wall"``.

    Notes
    -----
    ``q = (k, omega)``. Wall values (section 2.2): ``k = 0`` and ``omega_wall = 10 * 6 nu / (beta_1 d_1^2)``
    (NASA TMR SST wall value, ``d_1`` the first-node wall distance). ``F1``, ``F2`` and the limited ``nu_t`` need
    ``dq = (dk/dy, domega/dy)`` and ``(dU/dy)^2`` (Phase 10 amendments 2 and 3), formed with the three-point
    ``d/dy`` from the wall values; the closure's diffusivities ``nu + sigma nu_t`` are evaluated at the interior
    nodes and equal ``nu`` at the walls (``k = 0`` gives ``nu_t = 0``). ``k = 0`` with any ``omega`` gives
    ``nu_t = 0`` and a zero ``k`` tendency, but the ``limits`` claim is dropped (amendment 16). Steady solves
    use ``SST_PSEUDO_DTS`` (from ``1e-5``; amendment 14: the default guess diverges at ``1e-3``). Limitation
    (amendment 14, spike S-SST): converged at ``Re_tau`` 178 (``n`` 65) and 587 (``n`` 65, 129) but not at
    (178, 129), so SST is not part of P10-C04.
    """

    metadata: ClassVar[SolverMetadata] = _SST_METADATA
    pseudo_dts: ClassVar[tuple[float, ...]] = SST_PSEUDO_DTS
    grid: ChannelGrid = eqx.field(static=True)
    closure: AbstractRANSClosure | None = eqx.field(static=True, default_factory=lambda: KOmegaSST("wall"))

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if not isinstance(self.closure, KOmegaSST) or self.closure.blend != "wall":
            raise ValueError(f"closure must be KOmegaSST('wall') for SSTChannel1D, got {self.closure!r}")

    def omega_wall(self, nu: Float[Array, ""], c: eqx.Module) -> Float[Array, ""]:
        """Return the wall value ``omega_wall = 10 * 6 nu / (beta_1 d_1^2)`` (section 2.2, NASA TMR SST).

        Parameters
        ----------
        nu : Array of shape ``()``
            Kinematic viscosity.
        c : SSTCoefficients
            Coefficient set (``beta_1``).

        Returns
        -------
        Array of shape ``()``
            Wall ``omega`` in the dtype of ``nu``.
        """
        assert isinstance(c, SSTCoefficients)
        d1 = self.grid.y.astype(nu.dtype)[1]
        return _OMEGA_WALL * nu / (c.beta_1 * d1 * d1)

    def _terms(self, s: ChannelState, nu: Float[Array, ""], c: eqx.Module) -> _Terms:
        assert isinstance(self.closure, KOmegaSST)
        assert s.q is not None
        dtype = s.U.dtype
        du = self.grid.ddy(_pad(s.U))
        gus = du * du
        d = self.grid.wall_distance.astype(dtype)[1:-1]
        ones = jnp.ones((1,), dtype)
        ow = ones * self.omega_wall(nu, c)
        k = _pad(s.q[0])
        om = jnp.concatenate([ow, s.q[1], ow])
        qf = jnp.stack([k, om])
        dq = jax.vmap(self.grid.ddy)(qf)
        gam_in = self.closure.diffusivities(s.q, d, nu, c, dq=dq, grad_u_sq=gus)
        wall = jnp.stack([ones, ones]) * nu  # k = 0 at the wall: nu_t = 0, Gamma = nu
        gamma = jnp.concatenate([wall, gam_in, wall], axis=1)
        fl = jax.vmap(self.grid.flux)(gamma, qf)
        ym = self.grid.y_mid.astype(dtype)
        src = self.closure.sources(s.q, gus, d, nu, c, dq=dq)
        return gamma, fl, ym[1:] - ym[:-1], src, self.closure.cross_terms(s.q, dq, d, nu, c)

    def _closure_rhs(self, s: ChannelState, nu: Float[Array, ""], params: Params) -> Float[Array, "nvar m"]:
        c = self.coefficients(params)
        assert c is not None
        _, fl, dym, src, cross = self._terms(s, nu, c)
        return (fl[:, 1:] - fl[:, :-1]) / dym + src + cross

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return ``()``: the ``k = 0`` limit is not claimed (Phase 10 amendment 16, measured limitation).

        Returns
        -------
        tuple
            Empty. The pointwise limit holds (``k = 0`` gives ``nu_t = 0`` and a zero ``k`` tendency), but the dense
            LU Newton step leaves ``k`` at about ``-5e-14`` and the next Jacobian is NaN, so the stepped check fails.
        """
        return ()


def _project(s: ChannelState) -> ChannelState:
    """Full state to laminar state: keep ``U``, drop the turbulence variables."""
    return ChannelState(U=s.U, q=None)


def _mean_u(s: ChannelState) -> Float[Array, ""]:
    """Objective of the channel rows: ``mean(U)`` over the interior nodes (contract section 4)."""
    return jnp.mean(s.U)


def newton_atol(model: AbstractChannel1D, s: ChannelState, params: Params) -> float:
    """Return the Newton ``atol = 10 gamma(n_ops) max |terms of the residual|`` at ``s``, floored to a power of 2.

    Parameters
    ----------
    model : AbstractChannel1D
        Channel model.
    s : ChannelState
        State at which the residual terms are measured (concrete values; not callable under ``jit``).
    params : dict
        Model parameters.

    Returns
    -------
    float
        Absolute tolerance of every Newton solve of ``solve_channel`` and of the registry smoke steppers.

    Notes
    -----
    The terms are the two face-flux quotients ``|F_{i+1/2}| / dy_i``, ``|F_{i-1/2}| / dy_i`` of each equation, the
    unit forcing and the closure's ``|P - D|`` and ``|C|``; ``n_ops = residual_ops()`` and
    ``gamma(n) = n u / (1 - n u)`` (Higham 2002) in the dtype of ``s``. The floor to a power of 2 lowers the value by
    at most a factor 2 and lets nearby parameters share one compiled program.
    """
    s = jax.lax.stop_gradient(s)
    params = jax.lax.stop_gradient(params)
    dtype = s.U.dtype
    nu = _nu(params, dtype)
    fl = model.grid.flux(nu + model.eddy_viscosity(s, params), _pad(s.U))
    ym = model.grid.y_mid.astype(dtype)
    dym = ym[1:] - ym[:-1]
    scale = max(float(jnp.max((jnp.abs(fl[1:]) + jnp.abs(fl[:-1])) / dym)), 1.0)
    c = model.coefficients(params)
    if model.closure is not None and c is not None:
        _, flq, dymq, src, cross = model._terms(s, nu, c)
        div = (jnp.abs(flq[:, 1:]) + jnp.abs(flq[:, :-1])) / dymq
        scale = max(scale, float(jnp.max(div)), float(jnp.max(jnp.abs(src))), float(jnp.max(jnp.abs(cross))))
    n_ops = model.residual_ops()
    u = float(jnp.finfo(dtype).eps) / 2.0
    raw = _C_ATOL * (n_ops * u / (1.0 - n_ops * u)) * scale
    return float(2.0 ** np.floor(np.log2(raw)))


def _newton(atol: float) -> NewtonSolver:
    """Dense Newton of section 3.4: ``rtol = 0``, ``max_steps = N_NEWTON``, ``DenseLU`` forward and adjoint."""
    return NewtonSolver(
        rtol=0.0,
        atol=atol,
        max_steps=N_NEWTON,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=False,
    )


def channel_params(model: AbstractChannel1D, re_tau: float | int) -> dict[str, Any]:
    """Return the parameters ``{"nu": 1 / Re_tau}`` plus ``{"coeffs": defaults}`` with a closure.

    Parameters
    ----------
    model : AbstractChannel1D
        Channel model.
    re_tau : float or int
        Friction Reynolds number, ``> 0``.

    Returns
    -------
    dict
        Parameters in float64 (the default float dtype under x64).

    Raises
    ------
    ValueError
        If ``re_tau <= 0``.
    """
    re = float(re_tau)
    if not re > 0.0:
        raise ValueError(f"re_tau must be > 0, got {re_tau}")
    p: dict[str, Any] = {"nu": jnp.asarray(1.0 / re)}
    if model.closure is not None:
        p["coeffs"] = model.closure.default_coefficients()
    return p


def default_guess(model: AbstractChannel1D, params: Params) -> ChannelState:
    """Return the guess ``U = 0.1 Re_tau y (2 - y) / 2``, SA ``nu~ = 3 nu``, SST ``k = 1e-2``, ``omega = k / nu``.

    Parameters
    ----------
    model : AbstractChannel1D
        Channel model.
    params : dict
        Parameters (``"nu"`` sets ``Re_tau = 1 / nu``; no derivative flows through the guess).

    Returns
    -------
    ChannelState
        Guess on the interior nodes, dtype of ``params["nu"]``.
    """
    nu = jax.lax.stop_gradient(jnp.asarray(params["nu"]))
    y = model.grid.y.astype(nu.dtype)[1:-1]
    u = 0.1 * y * (2.0 - y) / (2.0 * nu)
    if model.closure is None:
        return ChannelState(U=u, q=None)
    if isinstance(model.closure, KOmegaSST):
        k = jnp.full(y.shape, _SST_GUESS_K, nu.dtype)
        return ChannelState(U=u, q=jnp.stack([k, k / nu]))
    return ChannelState(U=u, q=jnp.full((model.nvar, y.shape[0]), 3.0, nu.dtype) * nu)


def make_channel(kind: str = "sa", n: int = 33, beta: float | int = 3.0) -> AbstractChannel1D:
    """Return a channel model on ``ChannelGrid.make(n, beta)`` (registry factory).

    Parameters
    ----------
    kind : {"laminar", "sa", "sst"}
        Closure: none, Spalart-Allmaras or Menter SST (``KOmegaSST("wall")``).
    n : int
        Number of cells, odd and ``>= 3``.
    beta : float or int
        ``tanh`` stretching strength.

    Returns
    -------
    AbstractChannel1D
        ``LaminarChannel1D``, ``SAChannel1D`` or ``SSTChannel1D``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown or the grid configuration is invalid.

    Examples
    --------
    >>> make_channel("laminar", 5, 2).grid.n
    5
    """
    grid = ChannelGrid.make(n, beta)
    if kind == "laminar":
        return LaminarChannel1D(grid=grid)
    if kind == "sa":
        return SAChannel1D(grid=grid)
    if kind == "sst":
        return SSTChannel1D(grid=grid)
    raise ValueError(f"kind must be 'laminar', 'sa' or 'sst', got {kind!r}")


def _ladder_body(
    model: AbstractChannel1D, s0: ChannelState, params: Params, dts: Float[Array, " k"], solver: AbstractNonlinearSolver
) -> ChannelState:
    stepper = BackwardEuler(solver)

    def body(s: ChannelState, dt: Float[Array, ""]) -> tuple[ChannelState, None]:
        return stepper.step(model, s, None, 0.0, dt, params)[0], None

    return jax.lax.scan(body, s0, dts)[0]


_ladder = eqx.filter_jit(_ladder_body)
_steady = eqx.filter_jit(steady_state)


def solve_channel(
    model: AbstractChannel1D,
    params: Params,
    *,
    guess: ChannelState | None = None,
    pseudo_dts: tuple[float, ...] | None = None,
) -> ChannelState:
    """Return the steady channel state: pseudo-time backward Euler continuation, then a Newton root with IFT gradients.

    Parameters
    ----------
    model : AbstractChannel1D
        Channel model.
    params : dict
        ``"nu"`` and optionally ``"coeffs"``; derivatives flow through them (``jvp`` and ``vjp_implicit``).
    guess : ChannelState, optional
        Initial state; default ``default_guess(model, params)``.
    pseudo_dts : tuple of float, optional
        Pseudo-time steps, each ``> 0``; default ``model.pseudo_dts`` (``PSEUDO_DTS``, the pre-registered ladder,
        or ``SST_PSEUDO_DTS`` for the SST channel, Phase 10 amendment 14).

    Returns
    -------
    ChannelState
        ``steady_state(model, s_ladder, params, NewtonSolver(rtol = 0, atol, max_steps = 8, DenseLU))``.

    Raises
    ------
    ValueError
        If ``pseudo_dts`` is empty or holds a step ``<= 0``.

    Notes
    -----
    The ladder ``s_{k+1} = s_k + dt_k F(s_{k+1})`` (Kelley and Keyes 1998) runs with the parameters under
    ``stop_gradient``; the root ``F(s*, p) = 0`` is then found from it, and its derivative is
    ``ds*/dp = -F_s^{-1} F_p`` (implicit function theorem, optimistix ``ImplicitAdjoint``), independent of the
    guess. ``atol = newton_atol(model, guess, params)``. The function computes ``atol`` from concrete values, so it
    runs eagerly (inside ``jax.grad`` or ``jax.jvp`` but not under an outer ``jit``); the ladder and the root solve
    are each compiled. Convergence is not asserted here: callers check ``F(s*)`` (the tests do).
    """
    if pseudo_dts is None:
        pseudo_dts = model.pseudo_dts
    if len(pseudo_dts) == 0 or not all(float(dt) > 0.0 for dt in pseudo_dts):
        raise ValueError(f"pseudo_dts must be a non-empty tuple of steps > 0, got {pseudo_dts}")
    s0 = default_guess(model, params) if guess is None else guess
    solver = _newton(newton_atol(model, s0, params))
    dts = jnp.asarray(pseudo_dts, s0.U.dtype)
    s = jax.lax.stop_gradient(_ladder(model, s0, jax.lax.stop_gradient(params), dts, solver))
    return _steady(model, s, params, solver)


def _poiseuille(model: AbstractChannel1D, re_tau: float) -> ChannelState:
    """Discrete Poiseuille state ``U = Re_tau y (2 - y) / 2``, no turbulence variables."""
    y = model.grid.y[1:-1]
    q = None if model.closure is None else jnp.zeros((model.nvar, y.shape[0]), y.dtype)
    return ChannelState(U=re_tau * y * (2.0 - y) / 2.0, q=q)


def _smoke_case(model: AbstractChannel1D) -> Case:
    """Smoke case of section 4 on ``model``'s grid: backward Euler, ``Re_tau = 180``, ``dt = 1e-2``.

    Laminar: the discrete Poiseuille state, 4 steps. With a closure: ``default_guess``, 8 steps. SST (amendment
    14): ``Re_tau = 178.12`` and ``dt = 1e-5``, the first rung of ``SST_PSEUDO_DTS`` (the default guess diverges
    at ``dt = 1e-3``). The stepper's Newton ``atol`` is ``newton_atol`` at the initial state.
    """
    sst = isinstance(model.closure, KOmegaSST)
    re, dt = (_SST_SMOKE_RE, _SST_SMOKE_DT) if sst else (_SMOKE_RE, 1.0e-2)
    params = channel_params(model, re)
    if model.closure is None:
        s0, n_steps = _poiseuille(model, re), 4
    else:
        s0, n_steps = default_guess(model, params), 8
    stepper = BackwardEuler(_newton(newton_atol(model, s0, params)))
    return Case(model, stepper, s0, params, dt, n_steps, _mean_u)


def _laminar_smoke() -> Case:
    """``rans1d.channel.laminar.be`` smoke: ``n = 33``, ``beta = 3``, ``Re_tau = 180``, Poiseuille, 4 BE steps."""
    return _smoke_case(make_channel("laminar", _SMOKE_N, _SMOKE_BETA))


def _sa_smoke() -> Case:
    """``rans1d.channel.sa.be`` smoke: ``n = 33``, ``beta = 3``, ``Re_tau = 180``, default guess, 8 BE steps."""
    return _smoke_case(make_channel("sa", _SMOKE_N, _SMOKE_BETA))


def _sst_smoke() -> Case:
    """``rans1d.channel.sst.be`` smoke (amendment 14): ``n = 65``, ``beta = 3``, ``Re_tau = 178.12``, 8 x 1e-5."""
    return _smoke_case(make_channel("sst", _SST_SMOKE_N, _SMOKE_BETA))


def _laminar_factory(n: int = _SMOKE_N, beta: float | int = _SMOKE_BETA) -> AbstractChannel1D:
    return make_channel("laminar", n, beta)


def _sa_factory(n: int = _SMOKE_N, beta: float | int = _SMOKE_BETA) -> AbstractChannel1D:
    return make_channel("sa", n, beta)


def _sst_factory(n: int = _SST_SMOKE_N, beta: float | int = _SMOKE_BETA) -> AbstractChannel1D:
    return make_channel("sst", n, beta)


CHANNEL_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=LaminarChannel1D.metadata, factory=_laminar_factory, smoke_case=_laminar_smoke),
    SolverEntry(metadata=SAChannel1D.metadata, factory=_sa_factory, smoke_case=_sa_smoke),
    SolverEntry(metadata=SSTChannel1D.metadata, factory=_sst_factory, smoke_case=_sst_smoke),
)
"""Registry rows ``rans1d.channel.{laminar,sa,sst}.be`` (metadata is the class ``ClassVar``)."""
