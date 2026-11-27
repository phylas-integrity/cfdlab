# why: partially Unknown jax.numpy signatures, see docs/decisions/tooling.md
# pyright: reportUnknownMemberType=false
"""Shared model problems for the Phase 02 tier tests (time steppers, CFL, ETD, Verlet, Bratu).

These are test fixtures, not solvers: every model is a final ``AbstractModel`` with toy metadata,
none is in ``cfdlab.registry`` or ``HARNESS_ENTRIES``, and the class hierarchy test exempts
``cfdlab.testing`` from the "registered exactly once" rule (docs/decisions/solvers.md (vi)).

Discretization
    Ordinary differential equations given in closed form (``ForcedRiccati``, ``LinearTest``,
    ``StiffRelaxation``, ``HarmonicOscillator``); the Kuramoto-Sivashinsky equation
    ``u_t = -u u_x - u_xx - u_xxxx`` on ``[0, 32 pi)`` by a Fourier pseudo-spectral method on the
    ``N/2 + 1`` rfft coefficients (Kassam and Trefethen 2005, section 6; no dealiasing); periodic
    linear advection ``u_t + a u_x = 0`` by the first-order upwind difference of
    ``cfdlab.fd.upwind`` on ``n`` cells of ``[0, 1]``; the Bratu residual ``-Lap_h u - lam e^u``
    on a ``PoissonProblem``.

Design order
    Not applicable to the ODE models (exact right-hand sides); spectral in space for
    Kuramoto-Sivashinsky; first order in space for ``UpwindAdvection1D``; second order for the
    Bratu residual (that of ``PoissonProblem``).

AD modes
    Every right-hand side, observable and the Bratu residual is pure ``jax.numpy``: ``jvp``,
    ``vjp`` and ``vmap`` hold (metadata ``ad_modes = {jvp, vjp_unrolled, vjp_checkpointed}``).
    ``bratu_residual_scale`` returns a Python float and is not traceable.

Invariants
    Exact or limit solutions (``exact_solution``, ``limit_solution``) solve their equations;
    ``HarmonicEnergy`` is constant on the exact oscillator solution and ``VerletModifiedEnergy`` is
    exactly conserved by velocity Verlet; first-order upwind at CFL 1 is an exact one-cell shift;
    the Kuramoto-Sivashinsky mean mode has zero tendency. No ``conserved_totals`` are claimed.

Limitations
    Fixtures with fixed coefficients (``ForcedRiccati``: ``lam = (-1, -3)``, ``omega = 2``;
    Kuramoto-Sivashinsky on ``[0, 32 pi)``); ``UpwindAdvection1D`` needs ``a > 0`` because the
    stencil is biased for wind toward ``+x``. ``max_stable_dt`` values are forward-Euler style
    bounds documented per model, not method-specific stability limits.

References
----------
- Dahlquist, G. (1963). A special stability problem for linear multistep methods. BIT 3, 27-43.
  doi:10.1007/BF01963532
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J. (1997). Implicit-explicit Runge-Kutta methods for
  time-dependent partial differential equations. Appl. Numer. Math. 25, 151-167.
  doi:10.1016/S0168-9274(97)00056-1
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982). J. Chem. Phys. 76,
  637-649. doi:10.1063/1.442716
- Hairer, E., Lubich, C. and Wanner, G. (2006). Geometric Numerical Integration, 2nd ed.
  doi:10.1007/3-540-30666-8
- Cox, S. M. and Matthews, P. C. (2002). Exponential time differencing for stiff systems.
  J. Comput. Phys. 176, 430-455. doi:10.1006/jcph.2002.6995
- Kassam, A.-K. and Trefethen, L. N. (2005). Fourth-order time-stepping for stiff PDEs. SIAM J. Sci.
  Comput. 26, 1214-1233. doi:10.1137/S1064827502410633
- Courant, R., Isaacson, E. and Rees, M. (1952). On the solution of nonlinear hyperbolic
  differential equations by finite differences. Comm. Pure Appl. Math. 5, 243-255.
  doi:10.1002/cpa.3160050303
- Harten, A. (1983). High resolution schemes for hyperbolic conservation laws. J. Comput. Phys. 49,
  357-393. doi:10.1016/0021-9991(83)90136-5
- Hairer, E. and Wanner, G. (1996). Solving Ordinary Differential Equations II, 2nd ed.
  doi:10.1007/978-3-642-05221-7
"""

import math
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractObservable, Params, SolverMetadata
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.time.exponential import DiagonalLinearOperator

__all__ = [
    "ForcedRiccati",
    "HarmonicEnergy",
    "HarmonicOscillator",
    "KuramotoSivashinsky",
    "LinearTest",
    "StiffRelaxation",
    "UpwindAdvection1D",
    "VerletModifiedEnergy",
    "bratu_residual",
    "bratu_residual_scale",
]

_AD_MODES: frozenset[Any] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
KS_LENGTH = 32.0 * math.pi
"""Kuramoto-Sivashinsky period ``32 pi`` (Kassam and Trefethen 2005, section 6)."""


def _meta(key: str, equations: str, references: tuple[str, ...], space_order: int | None = None) -> SolverMetadata:
    """Return the toy metadata shared by every problem (contract section 6.1)."""
    return SolverMetadata(
        key=key,
        family="toy",
        equations=equations,
        ad_modes=_AD_MODES,
        space_order=space_order,
        time_order=None,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=references,
    )


def _empty(dtype: Any) -> Float[Array, " 0"]:
    """Return the empty conserved-totals array of real ``dtype``."""
    return jnp.real(jnp.zeros((0,), dtype))


def _float_dtype(t: ScalarLike) -> Any:
    """Return the floating dtype of ``t``, or the default float for integer or Python input."""
    tt = jnp.asarray(t)
    return tt.dtype if jnp.issubdtype(tt.dtype, jnp.floating) else jnp.asarray(0.0).dtype


class ForcedRiccati(AbstractModel[Float[Array, " 2"]]):
    """Final. Forced Riccati system ``y' = (y^2 + g(t)) + lam y`` with a manufactured exact solution.

    Parameters
    ----------
    lam : tuple of float
        Linear (implicit) coefficients, default ``(-1, -3)`` (static).
    omega : float
        Angular frequency of the manufactured solution, default 2 (static).

    Notes
    -----
    ``explicit_rhs = y^2 + g(t)`` and ``implicit_rhs = lam y`` componentwise, with
    ``phi(t) = 1/2 + (1/4) sin(omega t + c)``, ``c = (0, 1)`` and ``g = phi' - lam phi - phi^2``, so
    ``y = phi`` solves the system exactly. ``max_stable_dt`` is ``2 / max(|lam| + 2 |y|)``, the
    forward-Euler bound for the Jacobian ``lam + 2 y``. The ETD tests use
    ``DiagonalLinearOperator(lam)`` as the linear part.
    """

    metadata: ClassVar[SolverMetadata] = _meta("toy.forced_riccati", "y'=y^2+g(t)+lam*y", ())
    lam: tuple[float, float] = eqx.field(static=True, default=(-1.0, -3.0))
    omega: float = eqx.field(static=True, default=2.0)

    def _phi(self, t: ScalarLike, dtype: Any) -> tuple[Float[Array, " 2"], Float[Array, " 2"]]:
        """Return ``(phi(t), dphi/dt(t))`` in ``dtype``."""
        arg = self.omega * jnp.asarray(t, dtype) + jnp.asarray((0.0, 1.0), dtype)
        return 0.5 + 0.25 * jnp.sin(arg), (0.25 * self.omega) * jnp.cos(arg)

    def exact_solution(self, t: ScalarLike) -> Float[Array, " 2"]:
        """Return the exact solution ``phi(t) = 1/2 + (1/4) sin(omega t + (0, 1))``.

        Parameters
        ----------
        t : ScalarLike
            Time; its floating dtype sets the output dtype.

        Returns
        -------
        Array of shape (2,)
            ``phi(t)``.
        """
        return self._phi(t, _float_dtype(t))[0]

    def explicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``y^2 + g(t)`` with ``g = phi' - lam phi - phi^2``."""
        phi, dphi = self._phi(t, s.dtype)
        lam = jnp.asarray(self.lam, s.dtype)
        return s * s + (dphi - lam * phi - phi * phi)

    def implicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``lam y``."""
        return jnp.asarray(self.lam, s.dtype) * s

    def max_stable_dt(self, s: Float[Array, " 2"], params: Params) -> Scalar:
        """Return ``2 / max(|lam| + 2 |y|)`` (forward Euler on the Jacobian ``lam + 2 y``)."""
        return 2.0 / jnp.max(jnp.abs(jnp.asarray(self.lam, s.dtype)) + 2.0 * jnp.abs(s))

    def conserved_totals(self, s: Float[Array, " 2"]) -> Float[Array, " n_cons"]:
        """Return an empty array: nothing is conserved."""
        return _empty(s.dtype)

    def ops_per_step(self) -> int:
        """Return 16: one right-hand-side evaluation including ``sin`` and ``cos``, rounded up."""
        return 16


class LinearTest(AbstractModel[Float[Array, " 2"]]):
    """Final. Dahlquist test equation ``y' = z y`` in real form, on the explicit or the implicit part.

    Parameters
    ----------
    part : {"explicit", "implicit"}
        Which right-hand side carries ``M y``; the other returns zeros (static).

    Notes
    -----
    The state ``(Re y, Im y)`` evolves by ``M = [[x, -y], [y, x]]`` with ``(x, y) = params["z"]``, the
    real form of multiplication by ``z = x + i y``. One step of a Runge-Kutta method with ``dt = 1``
    from ``(1, 0)`` returns ``(Re R(z), Im R(z))`` (Dahlquist 1963). ``max_stable_dt`` returns the
    time scale ``1 / |z|``.
    """

    metadata: ClassVar[SolverMetadata] = _meta("toy.linear_test", "y'=z*y", ("10.1007/BF01963532",))
    part: Literal["explicit", "implicit"] = eqx.field(static=True)

    @staticmethod
    def _z(params: Params, dtype: Any) -> tuple[Float[Array, ""], Float[Array, ""]]:
        z = params["z"]
        return jnp.asarray(z[0], dtype), jnp.asarray(z[1], dtype)

    def _apply(self, s: Float[Array, " 2"], params: Params) -> Float[Array, " 2"]:
        x, y = self._z(params, s.dtype)
        return jnp.stack([x * s[0] - y * s[1], y * s[0] + x * s[1]])

    def explicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``M y`` if ``part == "explicit"``, else zeros."""
        return self._apply(s, params) if self.part == "explicit" else jnp.zeros_like(s)

    def implicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``M y`` if ``part == "implicit"``, else zeros."""
        return self._apply(s, params) if self.part == "implicit" else jnp.zeros_like(s)

    def exact_solution(self, s0: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``exp(z t) y0`` in real form.

        Parameters
        ----------
        s0 : Array of shape (2,)
            Initial state ``(Re y0, Im y0)``.
        t : ScalarLike
            Time.
        params : PyTree
            Holds ``"z" = (x, y)``.

        Returns
        -------
        Array of shape (2,)
            ``e^{x t} (cos(y t) s0_0 - sin(y t) s0_1, sin(y t) s0_0 + cos(y t) s0_1)``.
        """
        x, y = self._z(params, s0.dtype)
        tt = jnp.asarray(t, s0.dtype)
        e, c, sn = jnp.exp(x * tt), jnp.cos(y * tt), jnp.sin(y * tt)
        return e * jnp.stack([c * s0[0] - sn * s0[1], sn * s0[0] + c * s0[1]])

    def max_stable_dt(self, s: Float[Array, " 2"], params: Params) -> Scalar:
        """Return the time scale ``1 / |z|`` (infinite for ``z = 0``)."""
        x, y = self._z(params, s.dtype)
        return 1.0 / jnp.sqrt(x * x + y * y)

    def conserved_totals(self, s: Float[Array, " 2"]) -> Float[Array, " n_cons"]:
        """Return an empty array: nothing is conserved."""
        return _empty(s.dtype)

    def ops_per_step(self) -> int:
        """Return 8: a 2 x 2 real matrix-vector product with rounding margin."""
        return 8


class StiffRelaxation(AbstractModel[Float[Array, " 2"]]):
    """Final. Stiff relaxation ``x' = -y``, ``y' = x + (sin x - y)/eps`` (IMEX asymptotic-preservation case).

    Notes
    -----
    ``explicit_rhs = (-y, x)`` and ``implicit_rhs = (0, (sin x - y)/eps)`` with ``eps = params["eps"]``.
    The slow manifold is ``y = sin x + eps (x + sin x cos x) + O(eps^2)``; as ``eps -> 0`` the solution
    tends to the reduced equation ``x' = -sin x``, solved by
    ``x(t) = 2 arctan(tan(x0/2) e^{-t})`` (``limit_solution``). ``max_stable_dt`` returns ``2 eps``,
    the forward-Euler bound of the relaxation eigenvalue ``-1/eps``. The IMEX setting follows
    Ascher, Ruuth and Spiteri (1997).
    """

    metadata: ClassVar[SolverMetadata] = _meta(
        "toy.stiff_relaxation", "x'=-y,y'=x+(sin(x)-y)/eps", ("10.1016/S0168-9274(97)00056-1",)
    )

    def explicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``(-y, x)``."""
        return jnp.stack([-s[1], s[0]])

    def implicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``(0, (sin x - y)/eps)``."""
        eps = jnp.asarray(params["eps"], s.dtype)
        return jnp.stack([jnp.zeros_like(s[0]), (jnp.sin(s[0]) - s[1]) / eps])

    def limit_solution(self, x0: ScalarLike, t: ScalarLike) -> Float[Array, ""]:
        """Return the reduced (``eps -> 0``) solution ``x(t) = 2 arctan(tan(x0/2) e^{-t})``.

        Parameters
        ----------
        x0 : ScalarLike
            Initial value, ``|x0| < pi``.
        t : ScalarLike
            Time.

        Returns
        -------
        Array of shape ()
            ``x(t)`` of ``x' = -sin x``.
        """
        return 2.0 * jnp.arctan(jnp.tan(0.5 * jnp.asarray(x0)) * jnp.exp(-jnp.asarray(t)))

    def max_stable_dt(self, s: Float[Array, " 2"], params: Params) -> Scalar:
        """Return ``2 eps`` (forward Euler on the relaxation eigenvalue ``-1/eps``)."""
        return 2.0 * jnp.asarray(params["eps"], s.dtype)

    def conserved_totals(self, s: Float[Array, " 2"]) -> Float[Array, " n_cons"]:
        """Return an empty array: nothing is conserved."""
        return _empty(s.dtype)

    def ops_per_step(self) -> int:
        """Return 16: one evaluation including ``sin``, rounded up."""
        return 16


HarmonicState = tuple[Float[Array, " n"], Float[Array, " n"]]


class HarmonicOscillator(AbstractModel[HarmonicState]):
    """Final. Harmonic oscillator ``q' = p``, ``p' = -omega^2 q`` on the separable state ``(q, p)``.

    Parameters
    ----------
    omega : float
        Angular frequency, ``> 0``, default 1 (static).

    Raises
    ------
    ValueError
        If ``omega <= 0``.

    Notes
    -----
    Exact solution ``q = q0 cos(omega t) + (p0/omega) sin(omega t)``,
    ``p = -q0 omega sin(omega t) + p0 cos(omega t)``; from ``(1, 0)`` this is
    ``(cos(omega t), -omega sin(omega t))``. ``implicit_rhs`` is zero. ``max_stable_dt`` is
    ``2 / omega``, the velocity Verlet stability limit ``omega h < 2`` (Hairer, Lubich and Wanner
    2006).
    """

    metadata: ClassVar[SolverMetadata] = _meta(
        "toy.harmonic_oscillator", "q'=p,p'=-omega^2*q", ("10.1063/1.442716", "10.1007/3-540-30666-8")
    )
    omega: float = eqx.field(static=True, default=1.0)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.omega > 0.0:
            raise ValueError(f"omega must be > 0, got {self.omega}")

    def explicit_rhs(self, s: HarmonicState, t: ScalarLike, params: Params) -> HarmonicState:
        """Return ``(p, -omega^2 q)``."""
        q, p = s
        return (p, -(self.omega**2) * q)

    def implicit_rhs(self, s: HarmonicState, t: ScalarLike, params: Params) -> HarmonicState:
        """Return zeros (fully explicit model)."""
        q, p = s
        return (jnp.zeros_like(q), jnp.zeros_like(p))

    def exact_solution(self, s0: HarmonicState, t: ScalarLike) -> HarmonicState:
        """Return the exact state at time ``t`` from ``s0``.

        Parameters
        ----------
        s0 : tuple of Array
            Initial ``(q0, p0)``.
        t : ScalarLike
            Time.

        Returns
        -------
        tuple of Array
            ``(q(t), p(t))`` (class Notes).
        """
        q0, p0 = s0
        w = self.omega
        tt = jnp.asarray(t, q0.dtype)
        c, sn = jnp.cos(w * tt), jnp.sin(w * tt)
        return (q0 * c + (p0 / w) * sn, -(q0 * w) * sn + p0 * c)

    def max_stable_dt(self, s: HarmonicState, params: Params) -> Scalar:
        """Return ``2 / omega`` (velocity Verlet stability limit)."""
        return jnp.asarray(2.0 / self.omega, s[0].dtype)

    def conserved_totals(self, s: HarmonicState) -> Float[Array, " n_cons"]:
        """Return an empty array: no conserved total is claimed (energy is an observable)."""
        return _empty(s[0].dtype)

    def ops_per_step(self) -> int:
        """Return 8."""
        return 8


class HarmonicEnergy(AbstractObservable):
    """Final. Oscillator energy ``E = (p^2 + omega^2 q^2)/2`` summed over components.

    Parameters
    ----------
    omega : float
        Angular frequency, default 1 (static).
    """

    name: ClassVar[str] = "harmonic_energy"
    units: ClassVar[str] = "1"
    omega: float = eqx.field(static=True, default=1.0)

    def __call__(self, s: HarmonicState, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``sum (p^2 + omega^2 q^2)/2``."""
        q, p = s
        return jnp.sum(0.5 * (p * p + (self.omega**2) * (q * q)))


class VerletModifiedEnergy(AbstractObservable):
    """Final. Modified energy ``p^2/2 + (1 - omega^2 h^2/4) omega^2 q^2/2`` conserved by velocity Verlet.

    Parameters
    ----------
    h : float
        Time step of the Verlet run (static).
    omega : float
        Angular frequency, default 1 (static).

    Notes
    -----
    Velocity Verlet on the harmonic oscillator conserves this quadratic form exactly, so the true
    energy error is ``E_n - E_0 = (h^2 omega^4/8)(q_n^2 - q_0^2)`` and stays bounded (Hairer, Lubich and
    Wanner 2006, chapter IX).
    """

    name: ClassVar[str] = "verlet_modified_energy"
    units: ClassVar[str] = "1"
    h: float = eqx.field(static=True)
    omega: float = eqx.field(static=True, default=1.0)

    def __call__(self, s: HarmonicState, t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``sum p^2/2 + (1 - omega^2 h^2/4) omega^2 q^2/2``."""
        q, p = s
        coef = (1.0 - self.omega**2 * self.h**2 / 4.0) * self.omega**2
        return jnp.sum(0.5 * (p * p) + (0.5 * coef) * (q * q))


class KuramotoSivashinsky(AbstractModel[Complex[Array, " m"]]):
    """Final. Kuramoto-Sivashinsky ``u_t = -u u_x - u_xx - u_xxxx`` on ``[0, 32 pi)``, Fourier pseudo-spectral.

    Parameters
    ----------
    n : int
        Number of physical grid points ``N`` (even, ``>= 4``); the state holds ``N/2 + 1`` rfft
        coefficients (static).

    Raises
    ------
    ValueError
        If ``n`` is odd or below 4.

    Notes
    -----
    With ``k = (0, 1, ..., N/2 - 1, 0)/16`` (Nyquist mode zeroed) for both terms,
    ``explicit_rhs = -(i k/2) rfft(irfft(v)^2)`` and ``implicit_rhs = (k^2 - k^4) v``; no dealiasing
    (Kassam and Trefethen 2005, section 6). ``linear_part()`` returns the diagonal operator
    ``k^2 - k^4`` for the ETD steppers (Cox and Matthews 2002). ``initial_state()`` is the rfft of
    ``u0 = cos(x/16)(1 + sin(x/16))`` at ``x_j = 32 pi j / N``. ``max_stable_dt`` is
    ``2 / max |k^2 - k^4|``, the forward-Euler bound of the linear part.
    """

    metadata: ClassVar[SolverMetadata] = _meta(
        "toy.kuramoto_sivashinsky", "u_t=-u*u_x-u_xx-u_xxxx", ("10.1137/S1064827502410633", "10.1006/jcph.2002.6995")
    )
    n: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.n < 4 or self.n % 2 != 0:
            raise ValueError(f"n must be even and >= 4, got {self.n}")

    def _k(self, dtype: Any) -> Float[Array, " m"]:
        k = jnp.concatenate([jnp.arange(self.n // 2, dtype=dtype), jnp.zeros((1,), dtype)])
        return k / 16.0

    def _symbol(self, dtype: Any) -> Float[Array, " m"]:
        k = self._k(dtype)
        k2 = k * k
        return k2 - k2 * k2

    def coordinates(self) -> Float[Array, " n"]:
        """Return the grid points ``x_j = 32 pi j / N``, ``j = 0..N-1`` (default float dtype)."""
        return jnp.arange(self.n, dtype=jnp.asarray(0.0).dtype) * (KS_LENGTH / self.n)

    def initial_state(self) -> Complex[Array, " m"]:
        """Return the rfft coefficients of ``u0 = cos(x/16)(1 + sin(x/16))``."""
        x = self.coordinates()
        return jnp.fft.rfft(jnp.cos(x / 16.0) * (1.0 + jnp.sin(x / 16.0)))

    def to_physical(self, v: Complex[Array, " m"]) -> Float[Array, " n"]:
        """Return ``irfft(v)`` on the ``N`` grid points."""
        return jnp.fft.irfft(v, n=self.n)

    def linear_part(self) -> DiagonalLinearOperator:
        """Return the diagonal linear part ``L = k^2 - k^4`` (default float dtype)."""
        return DiagonalLinearOperator(eigenvalues=self._symbol(jnp.asarray(0.0).dtype))

    def explicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``-(i k/2) rfft(irfft(v)^2)``."""
        u = jnp.fft.irfft(s, n=self.n)
        return (-0.5j * self._k(jnp.finfo(s.dtype).dtype)) * jnp.fft.rfft(u * u)

    def implicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]:
        """Return ``(k^2 - k^4) v``."""
        return self._symbol(jnp.finfo(s.dtype).dtype) * s

    def max_stable_dt(self, s: Complex[Array, " m"], params: Params) -> Scalar:
        """Return ``2 / max |k^2 - k^4|`` (forward Euler on the linear part)."""
        return 2.0 / jnp.max(jnp.abs(self._symbol(jnp.finfo(s.dtype).dtype)))

    def conserved_totals(self, s: Complex[Array, " m"]) -> Float[Array, " n_cons"]:
        """Return an empty array: no conserved total is claimed."""
        return _empty(s.dtype)

    def ops_per_step(self) -> int:
        """Return ``4 ceil(log2 N) + 10``: forward and inverse FFT chains, product and combination."""
        return 4 * math.ceil(math.log2(self.n)) + 10


class UpwindAdvection1D(AbstractModel[Float[Array, " n"]]):
    """Final. Periodic advection ``u_t + a u_x = 0`` by first-order upwind on ``n`` cells of ``[0, 1]``.

    Parameters
    ----------
    n : int
        Number of cells, ``>= 1``.
    a : float
        Wind speed, ``> 0`` (the stencil is biased for wind toward ``+x``), default 1 (static).

    Raises
    ------
    ValueError
        If ``n < 1`` or ``a <= 0``.

    Notes
    -----
    ``explicit_rhs = -a UpwindDifference(1, 0, +1).apply_periodic(u, grid) = -a (u_i - u_{i-1})/h`` on a
    ``UniformGrid`` with ``halo = 1``; ``implicit_rhs`` is zero. The exact solution is the translation
    ``u(x, t) = u0(x - a t)``. ``max_stable_dt = h / a`` is the forward-Euler CFL limit, at which one
    step is the exact one-cell shift (Courant, Isaacson and Rees 1952); forward Euler is total-variation
    diminishing up to it (Harten 1983).
    """

    metadata: ClassVar[SolverMetadata] = _meta(
        "toy.upwind_advection1d",
        "u_t+a*u_x=0",
        ("10.1002/cpa.3160050303", "10.1016/0021-9991(83)90136-5"),
        space_order=1,
    )
    grid: UniformGrid
    a: float = eqx.field(static=True)

    def __init__(self, n: int, a: float | int = 1.0) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.grid = UniformGrid(shape=(int(n),), lower=(0.0,), upper=(1.0,), halo=1)
        self.a = float(a)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.a > 0.0:
            raise ValueError(f"a must be > 0, got {self.a}")

    def explicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return ``-a (u_i - u_{i-1})/h`` with periodic wrap."""
        stencil = UpwindDifference(order=1, axis=0, direction=1)
        return -self.a * stencil.apply_periodic(s, self.grid)

    def implicit_rhs(self, s: Float[Array, " n"], t: ScalarLike, params: Params) -> Float[Array, " n"]:
        """Return zeros (fully explicit model)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " n"], params: Params) -> Scalar:
        """Return ``h / a`` (forward-Euler CFL limit)."""
        return jnp.asarray(self.grid.spacing[0] / self.a, s.dtype)

    def conserved_totals(self, s: Float[Array, " n"]) -> Float[Array, " n_cons"]:
        """Return an empty array: no conserved total is claimed."""
        return _empty(s.dtype)

    def ops_per_step(self) -> int:
        """Return 4."""
        return 4


def bratu_residual(
    u: Float[Array, "*shape"], lam: Float[Array, ""] | float, problem: PoissonProblem
) -> Float[Array, "*shape"]:
    """Return the Bratu residual ``F(u) = A u - lam e^u`` with ``A = -Lap_h`` of ``problem``.

    Parameters
    ----------
    u : Array of shape ``problem.grid.shape``
        Cell-centered iterate.
    lam : Array of shape () or float
        Bratu parameter; cast to the dtype of ``u``.
    problem : PoissonProblem
        Discrete operator and boundary kinds (homogeneous Dirichlet for the classical problem).

    Returns
    -------
    Array of shape ``problem.grid.shape``
        ``problem.apply(u) - lam exp(u)``, dtype of ``u``.

    Notes
    -----
    Discrete form of ``-Lap u = lam e^u`` (Bratu's problem), second order through ``PoissonProblem``.
    """
    return problem.apply(u) - jnp.asarray(lam, u.dtype) * jnp.exp(u)


def bratu_residual_scale(u: Float[Array, "*shape"], lam: float, problem: PoissonProblem) -> float:
    """Return the summed term magnitudes ``max(problem.apply_abs(u) + |lam| e^u)`` of the Bratu residual.

    Parameters
    ----------
    u : Array of shape ``problem.grid.shape``
        Cell-centered iterate.
    lam : float
        Bratu parameter.
    problem : PoissonProblem
        Discrete operator.

    Returns
    -------
    float
        Round-off scale of ``bratu_residual`` (``|F(u)| <= scale`` entrywise); not traceable.
    """
    return float(jnp.max(problem.apply_abs(u) + abs(lam) * jnp.exp(u)))
