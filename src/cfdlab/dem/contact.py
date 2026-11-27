r"""DEM contact mechanics for spheres: normal laws, tangential and rolling springs with caps, plane walls.

Discretization: soft-sphere contacts evaluated densely over all ordered slot pairs ``(i, j)`` (``cap^2`` pairs)
and all (slot, wall) pairs. Pair geometry: ``n_ij = (x_j - x_i) / |x_j - x_i|``, overlap
``delta = R_i + R_j - |x_j - x_i|`` (contact where ``delta > 0``), lever arms ``a_i = R_i - delta/2``,
``a_j = R_j - delta/2`` (so ``a_i + a_j = |x_j - x_i|``), contact velocity
``v_c = v_i - v_j + (a_i omega_i + a_j omega_j) x n``, normal rate ``delta_dot = v_c . n`` and tangential velocity
``v_t = v_c - delta_dot n``; ``R* = R_i R_j / (R_i + R_j)``, ``m* = m_i m_j / (m_i + m_j)``. A wall with point ``p``
and inward unit normal ``n_w`` has ``delta = R_i - (x_i - p) . n_w``, contact normal ``n = -n_w``, the same arm
``a_i = R_i - delta/2``, ``R* = R_i`` and ``m* = m_i``. The normal force on ``i`` is ``-F_n n`` with the signed law
value ``F_n`` (linear spring-dashpot or Hertz-Mindlin with Tsuji damping; never clipped at zero). The tangential
spring follows Cundall and Strack (1979) with the Luding (2008) cap update:

.. math::

    \xi \leftarrow \xi - (\xi \cdot n) n + v_t \Delta t, \qquad F_t = -k_t \xi - \gamma_t v_t, \qquad
    |F_t| > \mu \max(F_n, 0) \Rightarrow F_t \leftarrow \mu \max(F_n, 0) \frac{F_t}{|F_t|},\
    \xi \leftarrow -\frac{F_t + \gamma_t v_t}{k_t}.

Rolling resistance is the elastic-plastic spring of Ai, Chen, Rotter and Ooi (2011), model type C without its
damper: ``omega_r`` is the tangential part of ``omega_i - omega_j``, ``theta_r <- theta_r + omega_r dt``,
``M_r = -k_r theta_r`` with ``k_r = k_t R*^2``, capped at ``mu_r R* max(F_n, 0)`` in the same way (``theta_r <-
-M_r / k_r`` on the cap). Torques are ``a_i n x F_t + M_r`` on ``i``. Outside contact both springs are reset to 0.
Dense history: ``xi`` and ``theta_r`` are ``(cap, cap, 3)`` (antisymmetric), wall history ``(cap, n_walls, 3)``.

Design order: not applicable (a force law; the time order belongs to the stepper, ``cfdlab.dem.integrators``).
One evaluation costs ``c_pair = 240`` flops per ordered pair (counted from ``contact_forces``: geometry 30, contact
velocity 35, normal law 15, tangential spring and cap 60, rolling spring and cap 55, accumulation 45), so
``ops_per_step = 240 cap^2`` plus ``240 cap n_walls`` for the walls.

AD modes: pure ``jnp``. Inside one contact regime (``delta > 0``, below or above the cap, no change of contact set)
``contact_forces`` is smooth and forward and reverse mode are exact; contact onset and the caps are switches, so no
AD mode is declared for DEM rows. Every ``sqrt``, ``delta^{1/4}``, ``delta^{3/2}`` and division is evaluated on an
argument guarded by ``jnp.where`` so no NaN enters a gradient outside the active branch.

Invariants: every pair term enters ``i`` and ``j`` with opposite signs, exactly (the pair arrays are computed
elementwise antisymmetric: ``xi_ji = -xi_ij``, ``theta_ji = -theta_ij``, ``F_t,ji = -F_t,ij``), and the torques sum
to ``(a_i + a_j) n x F_t = -(x_i - x_j) x F_t``, so without walls the sum of forces and the sum of
``x x F + T`` vanish to round-off; ``total_momentum`` and ``total_angular_momentum`` are therefore conserved to
round-off by a conservative stepper. Without friction and motion the force is ``-grad potential_energy``.
``|F_t| <= mu max(F_n, 0)`` and ``|M_r| <= mu_r R* max(F_n, 0)`` hold at every contact (equality on the cap).

Limitations: spheres in 3D only; equal materials (one ``E``, ``nu_p``); dense ``O(cap^2)`` contact detection
(``# PHASE2:`` neighbour-list contact detection with history remapping); walls are static infinite planes; the
rolling spring is not projected on the tangent plane (only its rate is); ``potential_energy`` holds the normal
elastic energy only (not the tangential and rolling spring energies). The restitution of the Hertz law with Tsuji
damping is not closed-form (``alpha_T`` is a required field).

References
----------
- Cundall, P. A. and Strack, O. D. L. (1979). A discrete numerical model for granular assemblies.
  Geotechnique 29, 47-65. doi:10.1680/geot.1979.29.1.47
- Hertz, H. (1882). Ueber die Beruehrung fester elastischer Koerper. J. reine angew. Math. 92, 156-171.
  doi:10.1515/crll.1882.92.156
- Mindlin, R. D. (1949). Compliance of elastic bodies in contact. J. Appl. Mech. 16, 259-268.
  doi:10.1115/1.4009973
- Johnson, K. L. (1985). Contact Mechanics. Cambridge University Press. doi:10.1017/CBO9781139171731
- Tsuji, Y., Tanaka, T. and Ishida, T. (1992). Lagrangian numerical simulation of plug flow of cohesionless
  particles in a horizontal pipe. Powder Technol. 71, 239-250. doi:10.1016/0032-5910(92)88030-L
- Ai, J., Chen, J.-F., Rotter, J. M. and Ooi, J. Y. (2011). Assessment of rolling resistance models in discrete
  element simulations. Powder Technol. 206, 269-282. doi:10.1016/j.powtec.2010.09.030
- Luding, S. (2008). Cohesive, frictional powders: contact models for tension. Granular Matter 10, 235-246.
  doi:10.1007/s10035-008-0099-x
"""

import abc
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, ScalarLike

from cfdlab.particles.container import ParticleContainer

__all__ = [
    "AbstractNormalLaw",
    "ContactModel",
    "ContactResult",
    "DEMSpheres",
    "HertzMindlin",
    "LinearSpringDashpot",
    "PlaneWall",
    "check_spheres",
    "contact_forces",
    "damping_from_restitution",
    "potential_energy",
    "total_angular_momentum",
    "total_momentum",
]


class DEMSpheres(eqx.Module):
    """Final. DEM state: spheres in a ``ParticleContainer`` plus spin, radii, masses and dense contact history.

    Parameters
    ----------
    particles : ParticleContainer
        Positions, velocities, volumes ``pi d^3 / 6`` and the active mask; ``ndim`` must be 3.
    omega : Array of shape ``(cap, 3)``
        Angular velocities.
    radius, mass, inertia : Arrays of shape ``(cap,)``
        Radii, masses and moments of inertia ``I = 2/5 m R^2``.
    xi : Array of shape ``(cap, cap, 3)``
        Tangential spring of each pair (antisymmetric, ``xi_ji = -xi_ij``).
    xi_wall : Array of shape ``(cap, n_walls, 3)``
        Tangential spring of each sphere-wall pair.
    theta_r : Array of shape ``(cap, cap, 3)``
        Rolling spring angle of each pair (antisymmetric).
    theta_r_wall : Array of shape ``(cap, n_walls, 3)``
        Rolling spring angle of each sphere-wall pair.

    Raises
    ------
    ValueError
        If ``particles.ndim != 3``. Radii and densities of active slots are checked outside ``jit`` by
        ``check_spheres``.
    """

    particles: ParticleContainer
    omega: Float[Array, "cap 3"]
    radius: Float[Array, " cap"]
    mass: Float[Array, " cap"]
    inertia: Float[Array, " cap"]
    xi: Float[Array, "cap cap 3"]
    xi_wall: Float[Array, "cap n_walls 3"]
    theta_r: Float[Array, "cap cap 3"]
    theta_r_wall: Float[Array, "cap n_walls 3"]

    def __check_init__(self) -> None:
        """Validate the spatial dimension."""
        if self.particles.ndim != 3:
            raise ValueError(f"DEMSpheres needs ndim = 3 (spheres in 3D), got ndim = {self.particles.ndim}")


def check_spheres(s: DEMSpheres) -> None:
    """Check radii and densities of the active slots; call outside ``jit``.

    Parameters
    ----------
    s : DEMSpheres
        State with concrete leaves.

    Raises
    ------
    ValueError
        If an active slot has ``radius <= 0`` or density ``m / (pi d^3 / 6) <= 0``.
    """
    active = np.asarray(s.particles.active)
    radius = np.asarray(s.radius)[active]
    mass = np.asarray(s.mass)[active]
    if np.any(radius <= 0):
        raise ValueError(f"radius must be > 0 on active slots, got min {radius.min()}")
    density = mass / (np.pi * (2 * radius) ** 3 / 6)
    if np.any(density <= 0):
        raise ValueError(f"density must be > 0 on active slots, got min {density.min()}")


def _float_tuple(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(v) for v in t)


class PlaneWall(eqx.Module):
    """Final. Static infinite plane through ``point`` with unit ``normal`` pointing into the domain.

    Parameters
    ----------
    point : tuple of 3 floats
        A point on the plane.
    normal : tuple of 3 floats
        Unit normal pointing into the domain (spheres live on the side ``(x - point) . normal > 0``).

    Raises
    ------
    ValueError
        If ``point`` or ``normal`` does not have 3 entries, or ``abs(norm(normal) - 1) > 1e-12``.
    """

    point: tuple[float | int, ...] = eqx.field(static=True, converter=_float_tuple)
    normal: tuple[float | int, ...] = eqx.field(static=True, converter=_float_tuple)

    def __check_init__(self) -> None:
        """Validate the dimension and the unit normal."""
        if len(self.point) != 3 or len(self.normal) != 3:
            raise ValueError(f"point and normal need 3 entries, got {len(self.point)} and {len(self.normal)}")
        norm = math.sqrt(sum(v * v for v in self.normal))
        if abs(norm - 1.0) > 1e-12:
            raise ValueError(f"wall normal must be a unit vector, |normal| = {norm!r}")


def damping_from_restitution(e: float | int, k_n: float | int, m_eff: float | int) -> float:
    r"""Return the linear dashpot coefficient that gives the restitution coefficient ``e``.

    Parameters
    ----------
    e : float
        Normal restitution coefficient in ``(0, 1]``.
    k_n : float
        Normal spring stiffness, ``> 0``.
    m_eff : float
        Effective mass ``m*``, ``> 0``.

    Returns
    -------
    float
        ``eta_n = -2 ln(e) sqrt(m* k_n) / sqrt(pi^2 + ln^2 e)`` (0 for ``e = 1``).

    Raises
    ------
    ValueError
        If ``e`` is outside ``(0, 1]``, ``k_n <= 0`` or ``m_eff <= 0``.

    Notes
    -----
    The unclipped linear law ``m* delta'' + eta_n delta' + k_n delta = 0`` with contact ending at ``delta = 0``
    gives ``e = exp(-pi zeta / sqrt(1 - zeta^2))`` with ``zeta = eta_n / (2 sqrt(m* k_n))``; this inverts it:

    .. math::

        \eta_n = \frac{-2 \ln e \sqrt{m^* k_n}}{\sqrt{\pi^2 + \ln^2 e}}.

    References
    ----------
    - Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47

    Examples
    --------
    >>> damping_from_restitution(1.0, 1.0, 1.0)
    0.0
    """
    if not 0.0 < e <= 1.0:
        raise ValueError(f"restitution e must be in (0, 1], got {e}")
    if k_n <= 0:
        raise ValueError(f"k_n must be > 0, got {k_n}")
    if m_eff <= 0:
        raise ValueError(f"m_eff must be > 0, got {m_eff}")
    ln_e = math.log(float(e))
    return -2.0 * ln_e * math.sqrt(float(m_eff) * float(k_n)) / math.sqrt(math.pi**2 + ln_e**2) + 0.0


def _guard(x: Float[Array, "*s"], ok: Bool[Array, "*s"]) -> Float[Array, "*s"]:
    """Return ``x`` where ``ok`` and 1 elsewhere (argument guard for sqrt, powers and divisions)."""
    return jnp.where(ok, x, jnp.ones_like(x))


class AbstractNormalLaw(eqx.Module):
    """Normal contact law ``F_n(delta, delta_dot; R*, m*)``, its elastic energy and the tangential stiffness."""

    @abc.abstractmethod
    def force(
        self,
        delta: Float[Array, "*s"],
        delta_dot: Float[Array, "*s"],
        r_eff: Float[Array, "*s"],
        m_eff: Float[Array, "*s"],
    ) -> Float[Array, "*s"]:
        """Return the signed normal force (positive repulsive; not clipped at zero).

        Parameters
        ----------
        delta, delta_dot : Arrays of shape ``(*s,)``
            Overlap and overlap rate.
        r_eff, m_eff : Arrays of shape ``(*s,)``
            Effective radius ``R*`` and mass ``m*`` (positive).

        Returns
        -------
        Array of shape ``(*s,)``
            ``F_n``, same dtype as ``delta``.
        """

    @abc.abstractmethod
    def potential(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return the elastic energy whose ``delta`` derivative is the elastic part of ``force``.

        Parameters
        ----------
        delta, r_eff : Arrays of shape ``(*s,)``
            Overlap and effective radius.

        Returns
        -------
        Array of shape ``(*s,)``
            Elastic energy of the contact.
        """

    @abc.abstractmethod
    def tangential_stiffness(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return the tangential spring stiffness ``k_t`` of the law.

        Parameters
        ----------
        delta, r_eff : Arrays of shape ``(*s,)``
            Overlap and effective radius.

        Returns
        -------
        Array of shape ``(*s,)``
            ``k_t``.
        """


class LinearSpringDashpot(AbstractNormalLaw):
    r"""Final. Linear spring-dashpot ``F_n = k_n delta + eta_n delta_dot`` with ``eta_n`` from the restitution ``e``.

    Parameters
    ----------
    k_n : float
        Normal stiffness, ``> 0``.
    e : float
        Normal restitution coefficient in ``(0, 1]``.

    Raises
    ------
    ValueError
        If ``k_n <= 0`` or ``e`` is outside ``(0, 1]``.

    Notes
    -----
    .. math::

        F_n = k_n \delta + \eta_n \dot\delta, \quad
        \eta_n = \frac{-2 \ln e \sqrt{m^* k_n}}{\sqrt{\pi^2 + \ln^2 e}}, \quad U = \tfrac12 k_n \delta^2.

    The law has no Mindlin tangential stiffness: ``tangential_stiffness`` returns ``k_n``, and ``ContactModel``
    requires an explicit ``k_t_linear`` with this law (that value is the one used by ``contact_forces``).

    References
    ----------
    - Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47

    Examples
    --------
    >>> law = LinearSpringDashpot(k_n=2.0, e=1.0)
    >>> float(law.force(jnp.asarray(0.5), jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(1.0)))
    1.0
    """

    k_n: float | int = eqx.field(static=True, converter=float)
    e: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the stiffness and the restitution coefficient."""
        if self.k_n <= 0:
            raise ValueError(f"k_n must be > 0, got {self.k_n}")
        if not 0.0 < self.e <= 1.0:
            raise ValueError(f"restitution e must be in (0, 1], got {self.e}")

    def force(
        self,
        delta: Float[Array, "*s"],
        delta_dot: Float[Array, "*s"],
        r_eff: Float[Array, "*s"],
        m_eff: Float[Array, "*s"],
    ) -> Float[Array, "*s"]:
        """Return ``k_n delta + eta_n(m*) delta_dot``; see the class Notes."""
        ln_e = math.log(self.e)
        c = -2.0 * ln_e * math.sqrt(self.k_n) / math.sqrt(math.pi**2 + ln_e**2) + 0.0
        ok = m_eff > 0
        eta = jnp.where(ok, c * jnp.sqrt(_guard(m_eff, ok)), jnp.zeros_like(m_eff))
        return self.k_n * delta + eta * delta_dot

    def potential(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return ``k_n delta^2 / 2``."""
        return 0.5 * self.k_n * delta * delta

    def tangential_stiffness(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return ``k_n`` (unused by ``contact_forces``, which takes ``ContactModel.k_t_linear``)."""
        return jnp.full_like(delta, self.k_n)


class HertzMindlin(AbstractNormalLaw):
    r"""Final. Hertz normal force with Tsuji damping and the Mindlin tangential stiffness (equal materials).

    Parameters
    ----------
    E : float
        Young's modulus, ``> 0``.
    nu_p : float
        Poisson ratio in ``(-1, 0.5)``.
    alpha_T : float
        Tsuji damping coefficient, ``>= 0`` (its restitution is not closed-form).

    Raises
    ------
    ValueError
        If ``E <= 0``, ``nu_p`` is outside ``(-1, 0.5)`` or ``alpha_T < 0``.

    Notes
    -----
    With ``E* = E / (2 (1 - nu_p^2))``, ``G* = E / (4 (2 - nu_p)(1 + nu_p))`` and ``k_H = (4/3) E* sqrt(R*)``:

    .. math::

        F_n = k_H \delta^{3/2} + \alpha_T \sqrt{m^* k_H}\, \delta^{1/4} \dot\delta, \quad
        U = \tfrac25 k_H \delta^{5/2}, \quad k_t = 8 G^* \sqrt{R^* \delta}.

    For ``delta <= 0`` the force, energy and stiffness are 0 (powers of ``delta`` are evaluated on a guarded
    argument, so gradients stay finite).

    References
    ----------
    - Hertz, H. (1882). doi:10.1515/crll.1882.92.156
    - Mindlin, R. D. (1949). doi:10.1115/1.4009973
    - Tsuji, Y., Tanaka, T. and Ishida, T. (1992). doi:10.1016/0032-5910(92)88030-L

    Examples
    --------
    >>> law = HertzMindlin(E=1.5, nu_p=0.0, alpha_T=0.0)
    >>> float(law.force(jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1.0)))
    1.0
    """

    E: float | int = eqx.field(static=True, converter=float)
    nu_p: float | int = eqx.field(static=True, converter=float)
    alpha_T: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the elastic constants and the damping coefficient."""
        if self.E <= 0:
            raise ValueError(f"E must be > 0, got {self.E}")
        if not -1.0 < self.nu_p < 0.5:
            raise ValueError(f"nu_p must be in (-1, 0.5), got {self.nu_p}")
        if self.alpha_T < 0:
            raise ValueError(f"alpha_T must be >= 0, got {self.alpha_T}")

    @property
    def e_star(self) -> float:
        """Effective modulus ``E* = E / (2 (1 - nu_p^2))``."""
        return self.E / (2.0 * (1.0 - self.nu_p**2))

    @property
    def g_star(self) -> float:
        """Effective shear modulus ``G* = E / (4 (2 - nu_p)(1 + nu_p))``."""
        return self.E / (4.0 * (2.0 - self.nu_p) * (1.0 + self.nu_p))

    def force(
        self,
        delta: Float[Array, "*s"],
        delta_dot: Float[Array, "*s"],
        r_eff: Float[Array, "*s"],
        m_eff: Float[Array, "*s"],
    ) -> Float[Array, "*s"]:
        """Return ``k_H delta^{3/2} + alpha_T sqrt(m* k_H) delta^{1/4} delta_dot``; see the class Notes."""
        ok = (delta > 0) & (r_eff > 0) & (m_eff > 0)
        d, r, m = _guard(delta, ok), _guard(r_eff, ok), _guard(m_eff, ok)
        k_h = 4.0 / 3.0 * self.e_star * jnp.sqrt(r)
        sd = jnp.sqrt(d)
        f = k_h * d * sd + self.alpha_T * jnp.sqrt(m * k_h) * jnp.sqrt(sd) * delta_dot
        return jnp.where(ok, f, jnp.zeros_like(f))

    def potential(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return ``(8/15) E* sqrt(R*) delta^{5/2}``."""
        ok = (delta > 0) & (r_eff > 0)
        d, r = _guard(delta, ok), _guard(r_eff, ok)
        u = 8.0 / 15.0 * self.e_star * jnp.sqrt(r) * d * d * jnp.sqrt(d)
        return jnp.where(ok, u, jnp.zeros_like(u))

    def tangential_stiffness(self, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
        """Return the Mindlin stiffness ``8 G* sqrt(R* delta)``."""
        ok = (delta > 0) & (r_eff > 0)
        kt = 8.0 * self.g_star * jnp.sqrt(_guard(r_eff * delta, ok))
        return jnp.where(ok, kt, jnp.zeros_like(kt))


def _optional_float(v: float | int | None) -> float | None:
    return None if v is None else float(v)


class ContactModel(eqx.Module):
    """Final. Contact configuration: normal law, friction, rolling resistance, tangential stiffness and walls.

    Parameters
    ----------
    normal : AbstractNormalLaw
        Normal force law.
    mu : float
        Sliding friction coefficient, ``>= 0``.
    gamma_t : float
        Tangential damping coefficient, ``>= 0``.
    mu_r : float
        Rolling resistance coefficient, ``>= 0`` (0 disables rolling resistance).
    k_t_linear : float or None
        Constant tangential stiffness ``> 0``; required with ``LinearSpringDashpot``. ``None`` uses
        ``normal.tangential_stiffness`` (the Mindlin stiffness of ``HertzMindlin``).
    walls : tuple of PlaneWall
        Static plane walls (may be empty).

    Raises
    ------
    ValueError
        If ``mu < 0``, ``gamma_t < 0``, ``mu_r < 0``, ``k_t_linear <= 0``, or ``k_t_linear`` is ``None`` with a
        ``LinearSpringDashpot`` law.
    """

    normal: AbstractNormalLaw
    mu: float | int = eqx.field(static=True, converter=float)
    gamma_t: float | int = eqx.field(static=True, converter=float)
    mu_r: float | int = eqx.field(static=True, converter=float)
    k_t_linear: float | int | None = eqx.field(static=True, converter=_optional_float)
    walls: tuple[PlaneWall, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the friction, damping and stiffness parameters."""
        if self.mu < 0:
            raise ValueError(f"mu must be >= 0, got {self.mu}")
        if self.gamma_t < 0:
            raise ValueError(f"gamma_t must be >= 0, got {self.gamma_t}")
        if self.mu_r < 0:
            raise ValueError(f"mu_r must be >= 0, got {self.mu_r}")
        if self.k_t_linear is None:
            if isinstance(self.normal, LinearSpringDashpot):
                raise ValueError("k_t_linear (> 0) is required with LinearSpringDashpot")
        elif self.k_t_linear <= 0:
            raise ValueError(f"k_t_linear must be > 0, got {self.k_t_linear}")


class ContactResult(eqx.Module):
    """Final. Forces, torques, updated history and per-contact diagnostics of one ``contact_forces`` call.

    Parameters
    ----------
    force, torque : Arrays of shape ``(cap, 3)``
        Total contact force and torque on each sphere.
    xi, theta_r : Arrays of shape ``(cap, cap, 3)``
        Updated tangential and rolling springs (antisymmetric; 0 outside contact).
    xi_wall, theta_r_wall : Arrays of shape ``(cap, n_walls, 3)``
        Updated wall springs.
    normal_force : Array of shape ``(cap, cap)``
        Signed ``F_n`` of each pair (symmetric; 0 outside contact).
    tangential_force : Array of shape ``(cap, cap, 3)``
        ``F_t`` on ``i`` from ``j`` (antisymmetric).
    sliding : Array of shape ``(cap, cap)``, bool
        Pairs in contact whose trial tangential force exceeded the Coulomb cap.
    wall_normal_force : Array of shape ``(cap, n_walls)``
        Signed ``F_n`` of each sphere-wall pair.
    wall_tangential_force : Array of shape ``(cap, n_walls, 3)``
        ``F_t`` on the sphere from each wall.
    """

    force: Float[Array, "cap 3"]
    torque: Float[Array, "cap 3"]
    xi: Float[Array, "cap cap 3"]
    xi_wall: Float[Array, "cap n_walls 3"]
    theta_r: Float[Array, "cap cap 3"]
    theta_r_wall: Float[Array, "cap n_walls 3"]
    normal_force: Float[Array, "cap cap"]
    tangential_force: Float[Array, "cap cap 3"]
    sliding: Bool[Array, "cap cap"]
    wall_normal_force: Float[Array, "cap n_walls"]
    wall_tangential_force: Float[Array, "cap n_walls 3"]


def _dot(a: Float[Array, "*s 3"], b: Float[Array, "*s 3"]) -> Float[Array, "*s"]:
    return jnp.sum(a * b, axis=-1)


def _norm(a: Float[Array, "*s 3"]) -> Float[Array, "*s"]:
    """Euclidean norm with a guarded square root (zero vector -> 0 with finite gradient)."""
    ss = _dot(a, a)
    ok = ss > 0
    return jnp.where(ok, jnp.sqrt(_guard(ss, ok)), jnp.zeros_like(ss))


def _tangent(a: Float[Array, "*s 3"], n: Float[Array, "*s 3"]) -> Float[Array, "*s 3"]:
    """Project ``a`` on the plane normal to the unit vector ``n``."""
    return a - _dot(a, n)[..., None] * n


def _capped_spring(
    spring: Float[Array, "*s 3"],
    rate: Float[Array, "*s 3"],
    k: Float[Array, "*s"],
    damping: float,
    limit: Float[Array, "*s"],
    contact: Bool[Array, "*s"],
    dt: Float[Array, ""],
) -> tuple[Float[Array, "*s 3"], Float[Array, "*s 3"], Bool[Array, "*s"]]:
    """Advance ``spring += rate dt``, load ``-k spring - damping rate``, cap at ``limit`` (Luding 2008 update).

    Returns the new spring (0 outside contact), the load (0 outside contact) and the capped flag.
    """
    spring = spring + rate * dt
    load = -k[..., None] * spring - damping * rate
    mag = _norm(load)
    capped = contact & (mag > limit)
    on_cap = load * (limit / _guard(mag, mag > 0))[..., None]
    load = jnp.where(capped[..., None], on_cap, load)
    k_safe = _guard(k, contact & (k > 0))
    spring = jnp.where(capped[..., None], -(load + damping * rate) / k_safe[..., None], spring)
    zero = jnp.zeros_like(load)
    return jnp.where(contact[..., None], spring, zero), jnp.where(contact[..., None], load, zero), capped


def _tangential_stiffness(cm: ContactModel, delta: Float[Array, "*s"], r_eff: Float[Array, "*s"]) -> Float[Array, "*s"]:
    if cm.k_t_linear is None:
        return cm.normal.tangential_stiffness(delta, r_eff)
    return jnp.full_like(delta, cm.k_t_linear)


def _contact_terms(
    cm: ContactModel,
    n: Float[Array, "*s 3"],
    delta: Float[Array, "*s"],
    contact: Bool[Array, "*s"],
    v_rel: Float[Array, "*s 3"],
    arm_omega: Float[Array, "*s 3"],
    omega_rel: Float[Array, "*s 3"],
    a_i: Float[Array, "*s"],
    r_eff: Float[Array, "*s"],
    m_eff: Float[Array, "*s"],
    xi: Float[Array, "*s 3"],
    theta: Float[Array, "*s 3"],
    dt: Float[Array, ""],
) -> tuple[
    Float[Array, "*s"],
    Float[Array, "*s 3"],
    Float[Array, "*s 3"],
    Float[Array, "*s 3"],
    Float[Array, "*s 3"],
    Bool[Array, "*s"],
]:
    """``F_n``, ``F_t``, ``M_r`` and the updated springs of one contact family (pairs or walls).

    ``arm_omega`` is ``a_i omega_i + a_j omega_j`` (pairs) or ``a_i omega_i`` (walls); ``omega_rel`` is
    ``omega_i - omega_j`` or ``omega_i``.
    """
    v_c = v_rel + jnp.cross(arm_omega, n)
    delta_dot = _dot(v_c, n)
    v_t = v_c - delta_dot[..., None] * n
    f_n = jnp.where(contact, cm.normal.force(delta, delta_dot, r_eff, m_eff), jnp.zeros_like(delta))
    f_pos = jnp.where(f_n > 0, f_n, jnp.zeros_like(f_n))
    k_t = _tangential_stiffness(cm, delta, r_eff)
    xi, f_t, sliding = _capped_spring(_tangent(xi, n), v_t, k_t, cm.gamma_t, cm.mu * f_pos, contact, dt)
    omega_r = _tangent(omega_rel, n)
    theta, m_r, _ = _capped_spring(theta, omega_r, k_t * r_eff * r_eff, 0.0, cm.mu_r * r_eff * f_pos, contact, dt)
    return f_n, f_t, m_r, xi, theta, sliding


def _assemble(
    n: Float[Array, "*s 3"],
    a_i: Float[Array, "*s"],
    f_n: Float[Array, "*s"],
    f_t: Float[Array, "*s 3"],
    m_r: Float[Array, "*s 3"],
) -> tuple[Float[Array, "*s 3"], Float[Array, "*s 3"]]:
    """Force ``-F_n n + F_t`` and torque ``a_i n x F_t + M_r`` on ``i`` from each contact."""
    return f_t - f_n[..., None] * n, a_i[..., None] * jnp.cross(n, f_t) + m_r


def _antisymmetric(a: Float[Array, "cap cap 3"]) -> Float[Array, "cap cap 3"]:
    """Upper triangle of ``a`` and its negated transpose below the diagonal (exact pair antisymmetry)."""
    upper = jnp.triu(jnp.ones(a.shape[:2], dtype=bool), k=1)[..., None]
    return jnp.where(upper, a, -jnp.swapaxes(a, 0, 1))


def _symmetric(a: Bool[Array, "cap cap"] | Float[Array, "cap cap"]) -> Bool[Array, "cap cap"] | Float[Array, "cap cap"]:
    """Upper triangle of ``a`` mirrored below the diagonal."""
    upper = jnp.triu(jnp.ones(a.shape, dtype=bool), k=1)
    return jnp.where(upper, a, a.T)


class _Geometry(eqx.Module):
    n: Float[Array, "*s 3"]
    delta: Float[Array, "*s"]
    contact: Bool[Array, "*s"]
    a_i: Float[Array, "*s"]
    a_j: Float[Array, "*s"]
    r_eff: Float[Array, "*s"]
    m_eff: Float[Array, "*s"]


def _safe_slots(s: DEMSpheres) -> tuple[Float[Array, " cap"], Float[Array, " cap"]]:
    """Radii and masses with inactive slots replaced by 1 (their data is unspecified)."""
    active = s.particles.active
    return _guard(s.radius, active), _guard(s.mass, active)


def _pair_geometry(s: DEMSpheres) -> _Geometry:
    x = s.particles.positions
    active = s.particles.active
    radius, mass = _safe_slots(s)
    d = x[None, :, :] - x[:, None, :]  # d[i, j] = x_j - x_i
    dist = _norm(d)
    n = d / _guard(dist, dist > 0)[..., None]
    r_i, r_j = radius[:, None], radius[None, :]
    m_i, m_j = mass[:, None], mass[None, :]
    delta = r_i + r_j - dist
    cap = x.shape[0]
    pair = active[:, None] & active[None, :] & ~jnp.eye(cap, dtype=bool)
    return _Geometry(
        n=n,
        delta=delta,
        contact=pair & (delta > 0),
        a_i=r_i - 0.5 * delta,
        a_j=r_j - 0.5 * delta,
        r_eff=r_i * r_j / (r_i + r_j),
        m_eff=m_i * m_j / (m_i + m_j),
    )


def _wall_geometry(s: DEMSpheres, cm: ContactModel) -> _Geometry:
    x = s.particles.positions
    radius, mass = _safe_slots(s)
    n_walls = len(cm.walls)
    shape = (n_walls, 3)
    point = jnp.asarray(np.asarray([w.point for w in cm.walls], float).reshape(shape), dtype=x.dtype)
    normal = jnp.asarray(np.asarray([w.normal for w in cm.walls], float).reshape(shape), dtype=x.dtype)
    height = jnp.einsum("iwk,wk->iw", x[:, None, :] - point[None, :, :], normal)
    r_i = jnp.broadcast_to(radius[:, None], height.shape)
    delta = r_i - height
    n = jnp.broadcast_to(-normal[None, :, :], (*height.shape, 3))
    return _Geometry(
        n=n,
        delta=delta,
        contact=s.particles.active[:, None] & (delta > 0),
        a_i=r_i - 0.5 * delta,
        a_j=jnp.zeros_like(delta),
        r_eff=r_i,
        m_eff=jnp.broadcast_to(mass[:, None], height.shape),
    )


def contact_forces(
    s: DEMSpheres,
    v: Float[Array, "cap 3"],
    omega: Float[Array, "cap 3"],
    cm: ContactModel,
    dt: ScalarLike,
) -> ContactResult:
    """Return contact forces and torques on every sphere and the history advanced by ``dt``.

    Parameters
    ----------
    s : DEMSpheres
        State: positions, radii, masses, active mask and the contact history before the update.
    v, omega : Arrays of shape ``(cap, 3)``
        Velocities and angular velocities at which the contacts are evaluated (the stepper's predictors).
    cm : ContactModel
        Contact configuration; ``len(cm.walls)`` must equal ``n_walls`` of the wall history.
    dt : scalar
        Time step of the history update (``0`` evaluates the forces without advancing the springs).

    Returns
    -------
    ContactResult
        Forces, torques, the updated springs and the per-contact diagnostics.

    Notes
    -----
    See the module docstring for the pair and wall geometry, the Cundall-Strack spring with the Luding cap update
    and the rolling spring. The force on ``i`` from ``j`` is ``-F_n n_ij + F_t``, its torque ``a_i n_ij x F_t +
    M_r``; the pair arrays are elementwise antisymmetric, so the totals cancel to round-off. ``c_pair = 240``.

    References
    ----------
    - Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47
    - Luding, S. (2008). doi:10.1007/s10035-008-0099-x
    - Ai, J., Chen, J.-F., Rotter, J. M. and Ooi, J. Y. (2011). doi:10.1016/j.powtec.2010.09.030
    """
    dt_arr = jnp.asarray(dt, dtype=s.radius.dtype)
    g = _pair_geometry(s)
    v_rel = v[:, None, :] - v[None, :, :]
    arm_omega = g.a_i[..., None] * omega[:, None, :] + g.a_j[..., None] * omega[None, :, :]
    omega_rel = omega[:, None, :] - omega[None, :, :]
    f_n, f_t, m_r, xi, theta, sliding = _contact_terms(
        cm, g.n, g.delta, g.contact, v_rel, arm_omega, omega_rel, g.a_i, g.r_eff, g.m_eff, s.xi, s.theta_r, dt_arr
    )
    # The pair formulas are antisymmetric in exact arithmetic; compiled code may contract a_i omega_i + a_j omega_j
    # into a fused multiply-add differently for (i, j) and (j, i), so the lower triangle is copied from the upper one.
    f_n, sliding = _symmetric(f_n), _symmetric(sliding)
    f_t, m_r, xi, theta = (_antisymmetric(a) for a in (f_t, m_r, xi, theta))
    pf, pt = _assemble(g.n, g.a_i, f_n, f_t, m_r)
    w = _wall_geometry(s, cm)
    shape = (*w.delta.shape, 3)
    wf_n, wf_t, wm_r, xi_w, theta_w, _ = _contact_terms(
        cm,
        w.n,
        w.delta,
        w.contact,
        jnp.broadcast_to(v[:, None, :], shape),
        w.a_i[..., None] * omega[:, None, :],
        jnp.broadcast_to(omega[:, None, :], shape),
        w.a_i,
        w.r_eff,
        w.m_eff,
        s.xi_wall,
        s.theta_r_wall,
        dt_arr,
    )
    wf, wt = _assemble(w.n, w.a_i, wf_n, wf_t, wm_r)
    return ContactResult(
        force=jnp.sum(pf, axis=1) + jnp.sum(wf, axis=1),
        torque=jnp.sum(pt, axis=1) + jnp.sum(wt, axis=1),
        xi=xi,
        xi_wall=xi_w,
        theta_r=theta,
        theta_r_wall=theta_w,
        normal_force=f_n,
        tangential_force=f_t,
        sliding=sliding,
        wall_normal_force=wf_n,
        wall_tangential_force=wf_t,
    )


def potential_energy(s: DEMSpheres, cm: ContactModel) -> Float[Array, ""]:
    """Return the normal elastic energy of all contacts (each pair counted once, plus the walls).

    Parameters
    ----------
    s : DEMSpheres
        State.
    cm : ContactModel
        Contact configuration (normal law and walls).

    Returns
    -------
    Array of shape ``()``
        ``sum_{i<j} U(delta_ij, R*_ij) + sum_{i, w} U(delta_iw, R_i)`` over contacts with ``delta > 0``.
    """
    g = _pair_geometry(s)
    u_pair = jnp.where(g.contact, cm.normal.potential(g.delta, g.r_eff), jnp.zeros_like(g.delta))
    w = _wall_geometry(s, cm)
    u_wall = jnp.where(w.contact, cm.normal.potential(w.delta, w.r_eff), jnp.zeros_like(w.delta))
    return 0.5 * jnp.sum(u_pair) + jnp.sum(u_wall)


def total_momentum(s: DEMSpheres) -> Float[Array, " 3"]:
    """Return the total linear momentum ``sum m v`` over active slots.

    Parameters
    ----------
    s : DEMSpheres
        State.

    Returns
    -------
    Array of shape ``(3,)``
        ``sum_i m_i v_i``.
    """
    p = s.mass[:, None] * s.particles.velocities
    return jnp.sum(jnp.where(s.particles.active[:, None], p, jnp.zeros_like(p)), axis=0)


def total_angular_momentum(s: DEMSpheres) -> Float[Array, " 3"]:
    """Return the total angular momentum about the origin ``sum (m x x v + I omega)`` over active slots.

    Parameters
    ----------
    s : DEMSpheres
        State.

    Returns
    -------
    Array of shape ``(3,)``
        ``sum_i (m_i x_i x v_i + I_i omega_i)``.
    """
    ang = s.mass[:, None] * jnp.cross(s.particles.positions, s.particles.velocities) + s.inertia[:, None] * s.omega
    return jnp.sum(jnp.where(s.particles.active[:, None], ang, jnp.zeros_like(ang)), axis=0)
