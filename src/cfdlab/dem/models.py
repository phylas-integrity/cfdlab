r"""DEM models for spheres: contact plus gravity forces, the explicit tendency, totals and step-size bounds.

Discretization: soft-sphere DEM on a ``DEMSpheres`` state (``cfdlab.dem.contact``). The force on sphere ``i`` is the
contact force of ``contact_forces`` plus ``m_i g`` (``g = params["g"]``, a 3-vector, default 0); the torque is the
contact torque. Accelerations are ``a_i = F_i / m_i`` and ``alpha_i = T_i / I_i`` on active slots (0 elsewhere).
``explicit_rhs`` returns the tendency ``(dx/dt, dv/dt, domega/dt) = (v, a, alpha)`` from forces evaluated at the
current history with ``dt = 0`` (a diagnostic: radii, masses, volumes and the history get zero tendencies, because
the history update needs ``dt``, which only ``cfdlab.dem.integrators.DEMKDK`` provides); ``implicit_rhs = 0``.

Design order: no spatial order (meshless, ``space_order = None``); the time order is the stepper's (``DEMKDK``,
order 2 for conservative contacts). ``ops_per_step = c_pair cap (cap + n_walls)`` with ``c_pair = 240`` (one
contact evaluation per step, counted in ``cfdlab.dem.contact``).

AD modes: pure ``jnp``; smooth inside one contact regime, but contact onset and the Coulomb and rolling caps are
switches, so the rows declare no AD mode (contract section 6).

Invariants: without walls and gravity the pair forces and torques are antisymmetric, so ``conserved_totals`` =
(``total_momentum``, ``total_angular_momentum``), 6 entries, is conserved to round-off by ``DEMKDK``. Walls and
gravity break both totals (the smoke rows have neither).

Step-size bound (contract section 3.11): ``max_stable_dt = 0.1 min pi sqrt(m* / k_n)`` over active pairs and
sphere-wall pairs for the linear law; for Hertz, ``t_c(R*, m*, v_max) / 20`` minimised over the same pairs, where
``v_max`` is the largest relative speed (``|v_i - v_j|``, or ``|v_i|`` against a wall) and ``t_c`` the Hertz contact
time (``hertz_contact_time``). ``inf`` when no pair exists or nothing moves (Hertz).

Limitations: spheres in 3D; dense ``O(cap^2)`` contacts; ``g`` is uniform; no orientation is tracked (spheres).

References
----------
- Cundall, P. A. and Strack, O. D. L. (1979). A discrete numerical model for granular assemblies.
  Geotechnique 29, 47-65. doi:10.1680/geot.1979.29.1.47
- Hertz, H. (1882). Ueber die Beruehrung fester elastischer Koerper. J. reine angew. Math. 92, 156-171.
  doi:10.1515/crll.1882.92.156
- Mindlin, R. D. (1949). Compliance of elastic bodies in contact. J. Appl. Mech. 16, 259-268.
  doi:10.1115/1.4009973
- Tsuji, Y., Tanaka, T. and Ishida, T. (1992). Lagrangian numerical simulation of plug flow of cohesionless
  particles in a horizontal pipe. Powder Technol. 71, 239-250. doi:10.1016/0032-5910(92)88030-L
- Luding, S. (2008). Cohesive, frictional powders: contact models for tension. Granular Matter 10, 235-246.
  doi:10.1007/s10035-008-0099-x
- Ai, J., Chen, J.-F., Rotter, J. M. and Ooi, J. Y. (2011). Assessment of rolling resistance models in discrete
  element simulations. Powder Technol. 206, 269-282. doi:10.1016/j.powtec.2010.09.030
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982). A computer simulation method for the
  calculation of equilibrium constants for the formation of physical clusters of molecules. J. Chem. Phys. 76,
  637-649. doi:10.1063/1.442716
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Params, SolverMetadata
from cfdlab.dem.contact import (
    ContactModel,
    ContactResult,
    DEMSpheres,
    HertzMindlin,
    LinearSpringDashpot,
    contact_forces,
    damping_from_restitution,
    total_angular_momentum,
    total_momentum,
)

__all__ = [
    "AbstractDEMModel",
    "HertzMindlinDEM",
    "LinearDEM",
    "accelerations",
    "dem_metadata",
    "hertz_contact_time",
    "linear_contact_time",
]

C_PAIR = 240  # flops per contact pair (cfdlab.dem.contact module docstring)
# int_0^1 (1 - s^{5/2})^{-1/2} ds = Gamma(2/5) Gamma(1/2) / ((5/2) Gamma(9/10)) = 1.471638...
HERTZ_INTEGRAL = math.gamma(0.4) * math.gamma(0.5) / (2.5 * math.gamma(0.9))
_BASE_REFS = (
    "10.1680/geot.1979.29.1.47",
    "10.1007/s10035-008-0099-x",
    "10.1016/j.powtec.2010.09.030",
    "10.1063/1.442716",
)
_HERTZ_REFS = (*_BASE_REFS, "10.1515/crll.1882.92.156", "10.1115/1.4009973", "10.1016/0032-5910(92)88030-L")


def dem_metadata(key: str, references: tuple[str, ...]) -> SolverMetadata:
    """Registry metadata shared by the DEM rows (contract section 4).

    Parameters
    ----------
    key : str
        Registry key.
    references : tuple of str
        DOIs of the algorithm sources.

    Returns
    -------
    SolverMetadata
        Family ``dem``, equations ``dem3d``, no AD mode, ``time_order = 2``, ``space_order = None``, the
        ``conservation`` claim, ``dtypes_verified = {"float64"}`` and no GPL oracle.
    """
    return SolverMetadata(
        key=key,
        family="dem",
        equations="dem3d",
        ad_modes=frozenset({"none"}),
        space_order=None,
        time_order=2,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=references,
        gpl_oracles=(),
    )


def linear_contact_time(k_n: float | int, e: float | int, m_eff: float | int) -> float:
    r"""Return the duration of a linear spring-dashpot contact, ``t_c = pi / sqrt(k_n / m* - (eta_n / (2 m*))^2)``.

    Parameters
    ----------
    k_n : float
        Normal stiffness, ``> 0``.
    e : float
        Restitution coefficient in ``(0, 1]``.
    m_eff : float
        Effective mass ``m*``, ``> 0``.

    Returns
    -------
    float
        ``t_c``, with ``eta_n = damping_from_restitution(e, k_n, m*)``.

    Raises
    ------
    ValueError
        If an argument is out of range (from ``damping_from_restitution``).

    Notes
    -----
    The unclipped law ``m* y'' + eta_n y' + k_n y = 0`` started at ``y = 0`` returns to ``y = 0`` after half a damped
    period, ``t_c = pi / omega_d``; with the ``eta_n`` of ``e`` this is ``sqrt(m* / k_n) sqrt(pi^2 + ln^2 e)``.

    References
    ----------
    - Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47
    """
    eta = damping_from_restitution(e, k_n, m_eff)
    m = float(m_eff)
    return math.pi / math.sqrt(float(k_n) / m - (eta / (2.0 * m)) ** 2)


def hertz_contact_time(
    e_star: Float[Array, "..."] | float,
    r_eff: Float[Array, "..."] | float,
    m_eff: Float[Array, "..."] | float,
    v0: Float[Array, "..."] | float,
) -> Float[Array, "..."]:
    r"""Return the elastic Hertz contact time at approach speed ``v0`` (``inf`` where ``v0 <= 0``).

    Parameters
    ----------
    e_star : float or Array
        Effective modulus ``E*``, ``> 0``.
    r_eff, m_eff : float or Array
        Effective radius ``R*`` and mass ``m*`` (``> 0``; other entries give ``inf``).
    v0 : float or Array
        Normal approach speed.

    Returns
    -------
    Array
        ``t_c = 2 (delta_max / v0) int_0^1 (1 - s^{5/2})^{-1/2} ds`` (broadcast shape, weakly typed for floats).

    Notes
    -----
    With ``k_H = (4/3) E* sqrt(R*)``, energy conservation ``m* v^2 / 2 + (2/5) k_H delta^{5/2} = m* v0^2 / 2`` gives

    .. math::

        \delta_{max} = \left(\frac{15 m^* v_0^2}{16 E^* \sqrt{R^*}}\right)^{2/5}, \qquad
        t_c = \frac{2 \delta_{max}}{v_0} \frac{\Gamma(2/5) \Gamma(1/2)}{\tfrac52 \Gamma(9/10)}.

    Arguments are guarded by ``jnp.where`` before the powers, so gradients stay finite.

    References
    ----------
    - Hertz, H. (1882). doi:10.1515/crll.1882.92.156
    - Johnson, K. L. (1985). Contact Mechanics. doi:10.1017/CBO9781139171731
    """
    ok = (jnp.asarray(v0) > 0) & (jnp.asarray(r_eff) > 0) & (jnp.asarray(m_eff) > 0)
    v = jnp.where(ok, v0, 1.0)
    r = jnp.where(ok, r_eff, 1.0)
    m = jnp.where(ok, m_eff, 1.0)
    d_max = (15.0 * m * v * v / (16.0 * e_star * jnp.sqrt(r))) ** 0.4
    tc = 2.0 * HERTZ_INTEGRAL * d_max / v
    return jnp.where(ok, tc, jnp.inf)


def accelerations(s: DEMSpheres, res: ContactResult) -> tuple[Float[Array, "cap 3"], Float[Array, "cap 3"]]:
    """Return ``F / m`` and ``T / I`` on active slots (0 on inactive slots).

    Parameters
    ----------
    s : DEMSpheres
        State (masses, moments of inertia, active mask).
    res : ContactResult
        Forces and torques (``AbstractDEMModel.forces``).

    Returns
    -------
    tuple of Arrays of shape ``(cap, 3)``
        Linear and angular accelerations.
    """
    act = s.particles.active
    m = jnp.where(act, s.mass, jnp.ones_like(s.mass))
    inertia = jnp.where(act, s.inertia, jnp.ones_like(s.inertia))
    a = jnp.where(act[:, None], res.force / m[:, None], jnp.zeros_like(res.force))
    alpha = jnp.where(act[:, None], res.torque / inertia[:, None], jnp.zeros_like(res.torque))
    return a, alpha


def _gravity(params: Params) -> Any:
    """``params["g"]`` when ``params`` is a dict holding it, else ``None`` (a static Python check on the keys)."""
    if isinstance(params, dict) and "g" in params:
        return params["g"]
    return None


def _zero_tendency(s: DEMSpheres) -> DEMSpheres:
    def zero(x: Any) -> Any:
        return jnp.zeros_like(x) if jnp.issubdtype(x.dtype, jnp.inexact) else x

    return jax.tree.map(zero, s)


def _norm(a: Float[Array, "*s 3"]) -> Float[Array, "*s"]:
    ss = jnp.sum(a * a, axis=-1)
    ok = ss > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, ss, jnp.ones_like(ss))), jnp.zeros_like(ss))


def _check_cap(cap: int) -> None:
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")


def _check_law(cls: type, contact: ContactModel, law: type) -> None:
    if not isinstance(contact.normal, law):
        raise ValueError(
            f"{cls.__name__} needs contact.normal to be {law.__name__}, got {type(contact.normal).__name__}"
        )


class AbstractDEMModel(AbstractModel[DEMSpheres]):
    """Abstract DEM model on a ``DEMSpheres`` state; every method is concrete and shared (never overridden).

    Concrete members: ``forces`` (contact plus gravity), ``explicit_rhs`` (``(v, F/m, T/I)`` at ``dt = 0``),
    ``implicit_rhs = 0``, ``max_stable_dt`` (linear or Hertz bound, by the type of ``contact.normal``),
    ``conserved_totals`` (momentum and angular momentum) and ``ops_per_step``.
    """

    contact: AbstractVar[ContactModel]
    cap: AbstractVar[int]

    def forces(
        self,
        s: DEMSpheres,
        v: Float[Array, "cap 3"],
        omega: Float[Array, "cap 3"],
        dt: ScalarLike,
        params: Params,
    ) -> ContactResult:
        """Return ``contact_forces(s, v, omega, contact, dt)`` with ``m g`` added to the force of active slots.

        Parameters
        ----------
        s : DEMSpheres
            State (positions, radii, masses and the history before the update).
        v, omega : Arrays of shape ``(cap, 3)``
            Velocities and angular velocities at which contacts are evaluated.
        dt : ScalarLike
            Time step of the history update (0: no update).
        params : PyTree
            ``{"g": Array of shape (3,)}`` for gravity; any other PyTree (or a dict without ``"g"``) means ``g = 0``.

        Returns
        -------
        ContactResult
            Forces (contact plus gravity), torques, updated history and diagnostics.
        """
        res = contact_forces(s, v, omega, self.contact, dt)
        g = _gravity(params)
        if g is None:  # static check on the params structure
            return res
        w = s.mass[:, None] * jnp.asarray(g, dtype=s.mass.dtype)
        w = jnp.where(s.particles.active[:, None], w, jnp.zeros_like(w))
        return eqx.tree_at(lambda r: r.force, res, res.force + w)

    def explicit_rhs(self, s: DEMSpheres, t: ScalarLike, params: Params) -> DEMSpheres:
        """Return the tendency ``(v, F/m, T/I)`` on active slots with forces at the current history (``dt = 0``).

        Parameters
        ----------
        s : DEMSpheres
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (``"g"``).

        Returns
        -------
        DEMSpheres
            Positions carry ``v``, velocities ``F/m``, ``omega`` ``T/I``; every other inexact leaf is 0, bool leaves
            are copied.
        """
        p = s.particles
        res = self.forces(s, p.velocities, s.omega, 0.0, params)
        a, alpha = accelerations(s, res)
        z = _zero_tendency(s)
        x_dot = jnp.where(p.active[:, None], p.velocities, jnp.zeros_like(p.velocities))
        pt = eqx.tree_at(lambda c: (c.positions, c.velocities), z.particles, (x_dot, a))
        return eqx.tree_at(lambda q: (q.particles, q.omega), z, (pt, alpha))

    def implicit_rhs(self, s: DEMSpheres, t: ScalarLike, params: Params) -> DEMSpheres:
        """Return zero on every inexact leaf (fully explicit model); bool leaves are copied.

        Parameters
        ----------
        s : DEMSpheres
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        DEMSpheres
            The zero tendency.
        """
        return _zero_tendency(s)

    def max_stable_dt(self, s: DEMSpheres, params: Params) -> Scalar:
        """Return the contact-time bound of the module docstring (``inf`` without pairs).

        Parameters
        ----------
        s : DEMSpheres
            State.
        params : PyTree
            Parameters (unused).

        Returns
        -------
        Scalar
            ``0.1 min pi sqrt(m* / k_n)`` (linear) or ``min t_c(R*, m*, v_max) / 20`` (Hertz).
        """
        act = s.particles.active
        cap = act.shape[0]
        m = jnp.where(act, s.mass, jnp.ones_like(s.mass))
        r = jnp.where(act, s.radius, jnp.ones_like(s.radius))
        pair = act[:, None] & act[None, :] & ~jnp.eye(cap, dtype=bool)
        m_eff = m[:, None] * m[None, :] / (m[:, None] + m[None, :])
        r_eff = r[:, None] * r[None, :] / (r[:, None] + r[None, :])
        n_walls = len(self.contact.walls)
        wall = jnp.broadcast_to(act[:, None], (cap, n_walls))
        m_all = jnp.concatenate([m_eff.ravel(), jnp.broadcast_to(m[:, None], (cap, n_walls)).ravel()])
        r_all = jnp.concatenate([r_eff.ravel(), jnp.broadcast_to(r[:, None], (cap, n_walls)).ravel()])
        ok = jnp.concatenate([pair.ravel(), wall.ravel()])
        law = self.contact.normal
        if isinstance(law, LinearSpringDashpot):  # static dispatch on the law type
            t = 0.1 * math.pi * jnp.sqrt(m_all / law.k_n)
        elif isinstance(law, HertzMindlin):
            v = s.particles.velocities
            speed = jnp.concatenate([_norm(v[:, None, :] - v[None, :, :]).ravel(), jnp.repeat(_norm(v), n_walls)])
            v_max = jnp.max(jnp.where(ok, speed, jnp.zeros_like(speed)))
            t = hertz_contact_time(law.e_star, r_all, m_all, v_max) / 20.0
        else:  # unreachable for LinearDEM and HertzMindlinDEM (their __check_init__ fixes the law)
            raise TypeError(f"no step-size bound for the normal law {type(law).__name__}")
        return jnp.min(jnp.where(ok, t, jnp.inf))

    def conserved_totals(self, s: DEMSpheres) -> Float[Array, " n_cons"]:
        """Return ``(total_momentum, total_angular_momentum)``, 6 entries.

        Parameters
        ----------
        s : DEMSpheres
            State.

        Returns
        -------
        Array of shape ``(6,)``
            ``sum m v`` and ``sum (m x x v + I omega)`` over active slots.
        """
        return jnp.concatenate([total_momentum(s), total_angular_momentum(s)])

    def ops_per_step(self) -> int:
        """Return ``c_pair cap (cap + n_walls)`` with ``c_pair = 240`` (one contact evaluation per step).

        Returns
        -------
        int
            Flop count per step.
        """
        return C_PAIR * self.cap * (self.cap + len(self.contact.walls))


class LinearDEM(AbstractDEMModel):
    """Final. DEM with the linear spring-dashpot normal law (``dem.linear.kdk``).

    Parameters
    ----------
    contact : ContactModel
        Contact configuration; ``contact.normal`` must be a ``LinearSpringDashpot``.
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).

    Raises
    ------
    ValueError
        If ``contact.normal`` is not a ``LinearSpringDashpot`` (section 2.2) or ``cap < 1`` (stricter).

    Notes
    -----
    ``max_stable_dt = 0.1 min pi sqrt(m* / k_n)``; see the module docstring for the forces and totals.

    References
    ----------
    - Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47
    """

    metadata: ClassVar[SolverMetadata] = dem_metadata("dem.linear.kdk", _BASE_REFS)

    contact: ContactModel
    cap: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the normal law and the capacity."""
        _check_law(type(self), self.contact, LinearSpringDashpot)
        _check_cap(self.cap)


class HertzMindlinDEM(AbstractDEMModel):
    """Final. DEM with the Hertz-Mindlin normal law and Tsuji damping (``dem.hertz_mindlin.kdk``).

    Parameters
    ----------
    contact : ContactModel
        Contact configuration; ``contact.normal`` must be a ``HertzMindlin``.
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).

    Raises
    ------
    ValueError
        If ``contact.normal`` is not a ``HertzMindlin`` (section 2.2) or ``cap < 1`` (stricter).

    Notes
    -----
    ``max_stable_dt = min t_c(R*, m*, v_max) / 20`` with the Hertz contact time ``hertz_contact_time``.

    References
    ----------
    - Hertz, H. (1882). doi:10.1515/crll.1882.92.156
    - Mindlin, R. D. (1949). doi:10.1115/1.4009973
    - Tsuji, Y., Tanaka, T. and Ishida, T. (1992). doi:10.1016/0032-5910(92)88030-L
    """

    metadata: ClassVar[SolverMetadata] = dem_metadata("dem.hertz_mindlin.kdk", _HERTZ_REFS)

    contact: ContactModel
    cap: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the normal law and the capacity."""
        _check_law(type(self), self.contact, HertzMindlin)
        _check_cap(self.cap)
