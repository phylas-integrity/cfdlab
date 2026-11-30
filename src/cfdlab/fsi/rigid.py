"""Spring-mounted rigid body, a structure partition advanced by the implicit midpoint rule (Phase 7F).

Discretization: each translational dof obeys ``m X'' + c X' + k X = L``. The implicit midpoint rule

``X^{n+1} - X^n = dt V^{n+1/2}``, ``m (V^{n+1} - V^n) = dt (-k X^{n+1/2} - c V^{n+1/2} + L^{n+1/2})``

with ``(.)^{n+1/2}`` the average of the end values is linear and solved in closed form. Eliminating ``X^{n+1}``
with ``h = dt / 2``:

``(m + h (c + h k)) (V^{n+1} - V^n) = dt (L - k X^n - (c + h k) V^n)``,
``X^{n+1} = X^n + h (V^n + V^{n+1})``.

The increment form keeps the cancellation of ``V^{n+1} - V^n`` out of the update.

Design order: 2 in ``dt`` (implicit midpoint).

AD modes: the step is linear in the state and the load and smooth in ``dt``; forward and reverse mode through
plain array operations.

Invariants: the structure energy ``E = m |V|^2 / 2 + k |X|^2 / 2`` satisfies the exact discrete identity
``E^{n+1} - E^n = dt (L^{n+1/2} - c V^{n+1/2}) . V^{n+1/2}`` up to round-off (unconditional stability; energy
conservation for ``c = 0``, ``L = 0``).

Limitations: translation only (no rotation); isotropic mass, stiffness and damping; ``params`` is unused (the
properties are static configuration).

References
----------
- Hairer, E., Lubich, C. and Wanner, G. (2006). Geometric Numerical Integration, 2nd ed. Springer.
  doi:10.1007/3-540-30666-8
- Piperno, S., Farhat, C. and Larrouturou, B. (1995). Partitioned procedures for the transient solution of
  coupled aeroelastic problems Part I. Comput. Methods Appl. Mech. Engrg. 124.
  doi:10.1016/0045-7825(95)92707-9
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Scalar, ScalarLike

from cfdlab.core.interfaces import Params, PyTree
from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load

__all__ = ["SpringMountedRigidBody"]


class SpringMountedRigidBody(AbstractStructurePartition):
    """Final. A rigid body on linear springs and dampers, one per translational dof.

    The state is the tuple ``(X, V)`` of displacement and velocity, each of shape ``(ndim,)``; the interface
    vector is ``X``.

    Parameters
    ----------
    mass : float
        Body mass ``m > 0``.
    stiffness : float
        Spring stiffness ``k >= 0`` per dof.
    damping : float
        Damping coefficient ``c >= 0`` per dof.
    ndim : int
        Number of translational dofs, 1 (piston) or 2 (cylinder).

    Raises
    ------
    ValueError
        If ``mass <= 0``, ``stiffness < 0``, ``damping < 0`` or ``ndim`` is not 1 or 2.
    """

    mass: float = eqx.field(static=True, converter=float)
    stiffness: float = eqx.field(static=True, converter=float)
    damping: float = eqx.field(static=True, converter=float)
    ndim: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise ValueError on out-of-range configuration."""
        if not self.mass > 0.0:
            raise ValueError(f"SpringMountedRigidBody.mass must be > 0, got {self.mass}")
        if not self.stiffness >= 0.0:
            raise ValueError(f"SpringMountedRigidBody.stiffness must be >= 0, got {self.stiffness}")
        if not self.damping >= 0.0:
            raise ValueError(f"SpringMountedRigidBody.damping must be >= 0, got {self.damping}")
        if self.ndim not in (1, 2):
            raise ValueError(f"SpringMountedRigidBody.ndim must be 1 or 2, got {self.ndim}")

    def _check_state(self, ss: PyTree) -> None:
        x, v = ss
        if x.shape != (self.ndim,) or v.shape != (self.ndim,):
            raise ValueError(
                f"SpringMountedRigidBody state must have shape ({self.ndim},) = (ndim,), got {x.shape}, {v.shape}"
            )

    def solve(self, ss: PyTree, load: Load, dt: ScalarLike, params: Params) -> PyTree:
        """Advance one implicit midpoint step under the midpoint load.

        Parameters
        ----------
        ss : tuple of (Array of shape (ndim,), Array of shape (ndim,))
            ``(X^n, V^n)``.
        load : Array of shape (ndim,)
            Midpoint load ``L^{n+1/2}`` the fluid exerts on the body.
        dt : Scalar
            Time step.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        tuple of (Array of shape (ndim,), Array of shape (ndim,))
            ``(X^{n+1}, V^{n+1})``.

        Raises
        ------
        ValueError
            If the state components do not have shape ``(ndim,)``.

        Notes
        -----
        With ``h = dt / 2``: ``V^{n+1} = V^n + dt (L - k X^n - (c + h k) V^n) / (m + h (c + h k))`` and
        ``X^{n+1} = X^n + h (V^n + V^{n+1})``.
        """
        self._check_state(ss)
        x0, v0 = ss
        dt = jnp.asarray(dt, dtype=x0.dtype)
        h = dt / 2
        eff = self.damping + h * self.stiffness
        dv = dt * (load - self.stiffness * x0 - eff * v0) / (self.mass + h * eff)
        v1 = v0 + dv
        x1 = x0 + h * (v0 + v1)
        return (x1, v1)

    def interface_displacement(self, ss: PyTree) -> InterfaceVector:
        """Return the interface displacement ``X``.

        Parameters
        ----------
        ss : tuple of (Array of shape (ndim,), Array of shape (ndim,))
            ``(X, V)``.

        Returns
        -------
        Array of shape (ndim,)
            ``X``.
        """
        return ss[0]

    def predict(self, ss: PyTree, dt: ScalarLike) -> InterfaceVector:
        """Return the first coupling iterate ``X^n + dt V^n``.

        Parameters
        ----------
        ss : tuple of (Array of shape (ndim,), Array of shape (ndim,))
            ``(X^n, V^n)``.
        dt : Scalar
            Time step.

        Returns
        -------
        Array of shape (ndim,)
            Predicted displacement at ``t^{n+1}``.
        """
        x, v = ss
        return x + jnp.asarray(dt, dtype=x.dtype) * v

    def energy(self, ss: PyTree, params: Params) -> Scalar:
        """Return the kinetic plus spring energy.

        Parameters
        ----------
        ss : tuple of (Array of shape (ndim,), Array of shape (ndim,))
            ``(X, V)``.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        Scalar
            ``E = m |V|^2 / 2 + k |X|^2 / 2``.
        """
        x, v = ss
        return self.mass * jnp.vdot(v, v) / 2 + self.stiffness * jnp.vdot(x, x) / 2

    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``: 5 shared scalar operations plus 10 per dof.

        Returns
        -------
        int
            ``10 ndim + 5``.
        """
        return 10 * self.ndim + 5
