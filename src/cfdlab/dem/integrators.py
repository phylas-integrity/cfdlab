"""Predictor kick-drift-kick stepper for DEM spheres: translation and rotation with the contact history update.

Discretization: with ``a_n = F_n / m`` and ``alpha_n = T_n / I`` cached from the previous step, one step from ``t``
to ``t + dt`` is

``v_half = v_n + (dt/2) a_n``, ``omega_half = omega_n + (dt/2) alpha_n``, ``x_{n+1} = x_n + dt v_half``,
predictors ``v* = v_n + dt a_n``, ``omega* = omega_n + dt alpha_n``,
``(F, T, history_{n+1}) = model.forces(s(x_{n+1}, history_n), v*, omega*, dt, params)``,
``v_{n+1} = v_half + (dt/2) F / m``, ``omega_{n+1} = omega_half + (dt/2) T / I``,

the ``cfdlab.particles.kdk.PredictorKDK`` step (Groot and Warren 1997 velocity predictor) applied to translation
and rotation together. The contact history (tangential and rolling springs) is advanced inside the force call,
which needs ``dt``; that is why the stepper calls ``AbstractDEMModel.forces`` instead of ``explicit_rhs``. One
contact evaluation per step; ``init`` evaluates the forces at the initial history with ``dt = 0``.

Design order: 2 for positions and velocities with conservative contacts (velocity Verlet, Swope et al. 1982, for
position-only forces) and with smooth velocity-dependent forces (the predictor error ``v* - v(t + dt) = O(dt^2)``
enters the force, local error ``O(dt^3)``). The spring histories are advanced with the predicted rates (a first
order update of the springs), and contact onset, release and the friction caps are non-smooth events, so measured
orders across them are the gate tests' business (contract section 8, P09-C07 to C09).

AD modes: pure ``jnp``; smooth inside one contact regime; no mode is declared for the DEM rows (switches).

Invariants: the kicks apply antisymmetric pair forces and torques that sum to ``-(x_i - x_j) x F_t``, and the drift
adds ``dt v_half x v_half = 0`` to ``sum m x x v``, so total momentum and angular momentum
(``sum m x x v + I omega``) are conserved to round-off without walls and gravity. Coefficients are weakly typed
Python floats, so float32 states stay float32.

Limitations: the model must be an ``AbstractDEMModel`` (``TypeError`` otherwise); fixed step size (the cache
belongs to the current state); no orientation is integrated (spheres).

References
----------
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982). A computer simulation method for the
  calculation of equilibrium constants for the formation of physical clusters of molecules. J. Chem. Phys. 76,
  637-649. doi:10.1063/1.442716
- Groot, R. D. and Warren, P. B. (1997). Dissipative particle dynamics: Bridging the gap between atomistic and
  mesoscopic simulation. J. Chem. Phys. 107, 4423-4435. doi:10.1063/1.474784
- Cundall, P. A. and Strack, O. D. L. (1979). A discrete numerical model for granular assemblies.
  Geotechnique 29, 47-65. doi:10.1680/geot.1979.29.1.47
"""

from typing import Any, ClassVar

import equinox as eqx
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.dem.contact import DEMSpheres
from cfdlab.dem.models import AbstractDEMModel, accelerations

__all__ = ["DEMKDK", "DEMKDKState"]


class DEMKDKState(eqx.Module):
    """Final. Stepper state of ``DEMKDK``: the cached linear and angular accelerations.

    Parameters
    ----------
    a : Array of shape ``(cap, 3)``
        ``F / m`` at the current state (0 on inactive slots).
    alpha : Array of shape ``(cap, 3)``
        ``T / I`` at the current state.
    """

    a: Float[Array, "cap 3"]
    alpha: Float[Array, "cap 3"]


def _dem_model(model: object) -> AbstractDEMModel:
    if not isinstance(model, AbstractDEMModel):
        raise TypeError(f"DEMKDK needs an AbstractDEMModel (history update with dt); got {type(model).__name__}")
    return model


class DEMKDK(AbstractTimeStepper[DEMSpheres, DEMKDKState]):
    """Final. Predictor kick-drift-kick for DEM translation and rotation, order 2 (conservative contacts).

    Notes
    -----
    See the module docstring for the step. ``DEMKDK`` has no fields, so it has no ValueError rule; a model that is
    not an ``AbstractDEMModel`` raises ``TypeError``.

    References
    ----------
    - Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982). doi:10.1063/1.442716
    - Groot, R. D. and Warren, P. B. (1997). doi:10.1063/1.474784

    Examples
    --------
    >>> DEMKDK.order
    2
    """

    order: ClassVar[int] = 2

    def init(
        self, model: AbstractModel[DEMSpheres], s: DEMSpheres, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> DEMKDKState:
        """Return the accelerations at the initial state and history (forces with ``dt = 0``).

        Parameters
        ----------
        model : AbstractModel
            An ``AbstractDEMModel``.
        s : DEMSpheres
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Physical parameters (``"g"``).

        Returns
        -------
        DEMKDKState
            ``F / m`` and ``T / I`` at ``s``.

        Raises
        ------
        TypeError
            If ``model`` is not an ``AbstractDEMModel``.
        """
        m = _dem_model(model)
        a, alpha = accelerations(s, m.forces(s, s.particles.velocities, s.omega, 0.0, params))
        return DEMKDKState(a=a, alpha=alpha)

    def step(
        self,
        model: AbstractModel[DEMSpheres],
        s: DEMSpheres,
        ss: DEMKDKState,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[DEMSpheres, DEMKDKState]:
        """Advance one predictor kick-drift-kick step from ``t`` to ``t + dt``, history included.

        Parameters
        ----------
        model : AbstractModel
            An ``AbstractDEMModel``.
        s : DEMSpheres
            State at ``t``.
        ss : DEMKDKState
            Accelerations at ``s``, from ``init`` or the previous step.
        t, dt : ScalarLike
            Current time (unused: forces are autonomous) and time step (may be traced).
        params : PyTree
            Physical parameters (``"g"``).

        Returns
        -------
        tuple of (DEMSpheres, DEMKDKState)
            The state at ``t + dt`` (positions, velocities, spins and springs) and its accelerations.

        Raises
        ------
        TypeError
            If ``model`` is not an ``AbstractDEMModel``.
        """
        m = _dem_model(model)
        x, v, w = s.particles.positions, s.particles.velocities, s.omega
        half: Any = 0.5 * dt
        v_half = v + half * ss.a
        w_half = w + half * ss.alpha
        x_new = x + dt * v_half
        v_star = v + dt * ss.a
        w_star = w + dt * ss.alpha
        moved = eqx.tree_at(lambda q: q.particles.positions, s, x_new)
        res = m.forces(moved, v_star, w_star, dt, params)
        a_new, alpha_new = accelerations(moved, res)
        v_new = v_half + half * a_new
        w_new = w_half + half * alpha_new
        s_new = eqx.tree_at(
            lambda q: (q.particles.velocities, q.omega, q.xi, q.xi_wall, q.theta_r, q.theta_r_wall),
            moved,
            (v_new, w_new, res.xi, res.xi_wall, res.theta_r, res.theta_r_wall),
        )
        return s_new, DEMKDKState(a=a_new, alpha=alpha_new)
