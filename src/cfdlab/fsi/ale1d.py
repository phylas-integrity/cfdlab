"""One-dimensional ALE finite-volume linear acoustics, the fluid partition of the piston problem (Phase 7F).

Discretization: cells ``K_i = [X_{i-1}, X_i]`` of a moving node set, state ``q_i = (p_i, u_i)`` the cell averages
of linear acoustics ``p_t + rho c^2 u_x = 0``, ``rho u_t + p_x = 0``. The semi-discrete ALE form is

``d/dt (|K_i| q_i) + G_{i+1/2} - G_{i-1/2} = 0``, ``G = (A - w I) q_f``, ``A = [[0, rho c^2], [1/rho, 0]]``,

with the central face state ``q_f = (q_i + q_{i+1}) / 2`` at interior faces, the wall face state
``q_b = (p_1, 0)`` at ``x = 0`` and the piston face state ``q_b = (p_N, w_b)`` at ``x = L_0 + d``. Time stepping is
the implicit midpoint rule

``|K|^{n+1} q^{n+1} - |K|^n q^n + dt (G_R - G_L)(q^{n+1/2}) = 0``, ``q^{n+1/2} = (q^n + q^{n+1}) / 2``,

with the node velocity ``w = (X^{n+1} - X^n) / dt``, exactly the midpoint mesh velocity, so that
``|K|^{n+1} - |K|^n = dt (w_R - w_L)`` holds to round-off (the discrete geometric conservation law). The step is
affine in ``q^{n+1}``; the ``2n x 2n`` system is solved by the injected lineax solver (dense LU by default, meant
for ``n <= 256``). The interface is ``x = (d,)``, the nodes are ``linear_nodes(L_0 + d)`` (the 1D harmonic
extension) and the load on the piston is ``L^{n+1/2} = p_b^{n+1/2}`` (piston area 1, outward normal ``+1``).

Design order: 2 in space and time.

AD modes: the step is linear in the state for given nodes and smooth in the node positions, the interface
displacement and ``dt``; forward and reverse mode through plain array operations and ``lineax.linear_solve``.

Invariants: free-stream preservation on moving meshes (DGCL); on a fixed mesh the energy
``E_f = sum |K_i| (p_i^2 / (2 rho c^2) + rho u_i^2 / 2)`` obeys ``E_f^{n+1} - E_f^n = -dt p_b^{n+1/2} w_b`` exactly
up to round-off (``H A`` symmetric with ``H = diag(1 / (rho c^2), rho)``, telescoping central fluxes).

Limitations: linear acoustics (no convective nonlinearity); one moving end (the piston at the right) and a rigid
wall at ``x = 0``; the central scheme has no dissipation, so unresolved waves are not damped; ``params`` is unused
(the properties are static configuration).

References
----------
- Farhat, C., Geuzaine, P. and Grandmont, C. (2001). The discrete geometric conservation law and the nonlinear
  stability of ALE schemes for the solution of flow problems on moving grids. J. Comput. Phys. 174.
  doi:10.1006/jcph.2001.6932
- Thomas, P. D. and Lombard, C. K. (1979). Geometric conservation law and its application to flow computations
  on moving grids. AIAA J. 17. doi:10.2514/3.61273
- Piperno, S., Farhat, C. and Larrouturou, B. (1995). Partitioned procedures for the transient solution of
  coupled aeroelastic problems Part I. Comput. Methods Appl. Mech. Engrg. 124. doi:10.1016/0045-7825(95)92707-9
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import Params, PyTree
from cfdlab.fsi.base import AbstractFluidPartition, InterfaceVector, Load

__all__ = ["ALEAcoustics1D", "linear_nodes"]


def linear_nodes(length: ScalarLike, n_cells: int) -> Float[Array, " n_nodes"]:
    """Return the uniform node set of ``[0, length]``, the harmonic extension of the end displacement in 1D.

    Parameters
    ----------
    length : Scalar
        Domain length ``L_0 + d``.
    n_cells : int
        Number of cells ``n >= 1``.

    Returns
    -------
    Array of shape (n_cells + 1,)
        ``X_j = length (j / n)``, in the dtype of ``length``; the last node is ``length`` exactly.

    Raises
    ------
    ValueError
        If ``n_cells < 1``.

    Notes
    -----
    In 1D the Laplace equation ``X'' = 0`` with ``X(0) = 0``, ``X(1) = length`` has the linear solution, so the
    harmonic mesh extension of the piston displacement is the uniform node set.
    """
    if n_cells < 1:
        raise ValueError(f"linear_nodes: n_cells must be >= 1, got {n_cells}")
    length = jnp.asarray(length)
    frac = jnp.arange(n_cells + 1, dtype=length.dtype) / n_cells
    return length * frac


class ALEAcoustics1D(AbstractFluidPartition):
    """Final. ALE finite-volume linear acoustics on ``[0, L_0 + d]``, rigid wall at 0, piston at ``L_0 + d``.

    The fluid state is ``q`` of shape ``(n_cells, 2)`` (cell averages of ``(p, u)``); the interface vector is
    ``x = (d,)``.

    Parameters
    ----------
    n_cells : int
        Number of cells ``n >= 1``.
    length0 : float
        Reference length ``L_0 > 0`` (piston at ``x = L_0 + d``).
    rho : float
        Density ``rho > 0``.
    c : float
        Sound speed ``c > 0``.
    linear_solver : lineax.AbstractLinearSolver
        Solver of the ``2n x 2n`` midpoint system; default dense LU.

    Raises
    ------
    ValueError
        If ``n_cells < 1`` or ``length0``, ``rho`` or ``c`` is not positive.
    """

    n_cells: int = eqx.field(static=True)
    length0: float = eqx.field(static=True, converter=float)
    rho: float = eqx.field(static=True, converter=float)
    c: float = eqx.field(static=True, converter=float)
    linear_solver: lx.AbstractLinearSolver = eqx.field(default_factory=lx.LU)

    def __check_init__(self) -> None:
        """Raise ValueError on out-of-range configuration."""
        if self.n_cells < 1:
            raise ValueError(f"ALEAcoustics1D.n_cells must be >= 1, got {self.n_cells}")
        for name in ("length0", "rho", "c"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"ALEAcoustics1D.{name} must be > 0, got {getattr(self, name)}")

    def _check_state(self, q: Float[Array, "n 2"]) -> None:
        if q.shape != (self.n_cells, 2):
            raise ValueError(f"ALEAcoustics1D state must have shape ({self.n_cells}, 2) = (n_cells, 2), got {q.shape}")

    def _flux_divergence(
        self, q: Float[Array, "n 2"], w: Float[Array, " n+1"], w_b: Float[Array, ""]
    ) -> Float[Array, "n 2"]:
        """Return ``G_{i+1/2} - G_{i-1/2}`` per cell, ``G = (A - w I) q_f`` (affine in ``q`` through ``w_b``)."""
        zero = jnp.zeros_like(q[:1, 0])
        wall = jnp.stack([q[:1, 0], zero], axis=1)
        piston = jnp.stack([q[-1:, 0], w_b[None]], axis=1)
        qf = jnp.concatenate([wall, 0.5 * (q[:-1] + q[1:]), piston], axis=0)
        aq = jnp.stack([(self.rho * self.c**2) * qf[:, 1], qf[:, 0] / self.rho], axis=1)
        g = aq - w[:, None] * qf
        return g[1:] - g[:-1]

    def solve_nodes(
        self,
        q: Float[Array, "n 2"],
        nodes0: Float[Array, " n+1"],
        nodes1: Float[Array, " n+1"],
        w_b: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[Float[Array, "n 2"], Scalar]:
        """Advance one implicit midpoint ALE step on given node sets.

        Parameters
        ----------
        q : Array of shape (n_cells, 2)
            Cell averages ``q^n`` of ``(p, u)`` on ``nodes0``.
        nodes0, nodes1 : Array of shape (n_cells + 1,)
            Node positions at ``t^n`` and ``t^{n+1}``.
        w_b : Scalar
            Piston-face fluid velocity (the ``u`` of the piston face state).
        dt : Scalar
            Time step.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        tuple of (Array of shape (n_cells, 2), Scalar)
            ``q^{n+1}`` on ``nodes1`` and the midpoint piston-face pressure ``p_b^{n+1/2} = (p_N^n + p_N^{n+1}) / 2``.

        Raises
        ------
        ValueError
            If ``q`` is not ``(n_cells, 2)`` (the node shapes ``(n_cells + 1,)`` are enforced by the annotations).

        Notes
        -----
        With ``w = (X^{n+1} - X^n) / dt`` and the linear part ``D`` of the flux divergence (``w_b = 0``) the step
        solves ``(|K|^{n+1} + dt/2 D) q^{n+1} = (|K|^n - dt/2 D) q^n - dt D_b(w_b)``, ``D_b`` the constant
        contribution of the piston face state ``(0, w_b)``.
        """
        self._check_state(q)
        dt = jnp.asarray(dt, dtype=q.dtype)
        w_b = jnp.asarray(w_b, dtype=q.dtype)
        w = (nodes1 - nodes0) / dt
        k0, k1 = (nodes0[1:] - nodes0[:-1])[:, None], (nodes1[1:] - nodes1[:-1])[:, None]
        h = dt / 2
        zero_b = jnp.zeros_like(w_b)

        def matvec(y: Float[Array, "n 2"]) -> Float[Array, "n 2"]:
            return k1 * y + h * self._flux_divergence(y, w, zero_b)

        const = self._flux_divergence(jnp.zeros_like(q), w, w_b)
        rhs = k0 * q - h * self._flux_divergence(q, w, zero_b) - dt * const
        op = lx.FunctionLinearOperator(matvec, jax.ShapeDtypeStruct(q.shape, q.dtype))
        q1 = lx.linear_solve(op, rhs, solver=self.linear_solver).value
        return q1, 0.5 * (q[-1, 0] + q1[-1, 0])

    def _check_interface(self, x: InterfaceVector) -> None:
        if x.shape != (1,):
            raise ValueError(f"ALEAcoustics1D interface vector must have shape (1,), got {x.shape}")

    def solve(
        self, fs: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Load]:
        """Solve the fluid Dirichlet problem with the piston moving from ``L_0 + x0`` to ``L_0 + x1``.

        Parameters
        ----------
        fs : Array of shape (n_cells, 2)
            ``q^n`` on ``linear_nodes(L_0 + x0)``.
        x0, x1 : Array of shape (1,)
            Piston displacement at ``t^n`` and ``t^{n+1}``.
        dt : Scalar
            Time step.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        tuple of (Array of shape (n_cells, 2), Array of shape (1,))
            ``q^{n+1}`` and the load ``L^{n+1/2} = p_b^{n+1/2}`` on the piston.

        Raises
        ------
        ValueError
            If ``fs`` is not ``(n_cells, 2)`` or ``x0``, ``x1`` are not ``(1,)``.

        Notes
        -----
        Calls ``solve_nodes`` with ``linear_nodes(L_0 + x0)``, ``linear_nodes(L_0 + x1)`` and
        ``w_b = (x1 - x0) / dt``.
        """
        self._check_state(fs)
        self._check_interface(x0)
        self._check_interface(x1)
        dt = jnp.asarray(dt, dtype=fs.dtype)
        nodes0 = linear_nodes(self.length0 + x0[0], self.n_cells)
        nodes1 = linear_nodes(self.length0 + x1[0], self.n_cells)
        q1, pb = self.solve_nodes(fs, nodes0, nodes1, (x1[0] - x0[0]) / dt, dt, params)
        return q1, pb[None]

    def interface_work(
        self, fs: PyTree, fs1: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> Scalar:
        """Return the work of the fluid on the piston over the step, ``dt p_b^{n+1/2} w_b``.

        Parameters
        ----------
        fs, fs1 : Array of shape (n_cells, 2)
            ``q^n`` and ``q^{n+1}``.
        x0, x1 : Array of shape (1,)
            Piston displacement at ``t^n`` and ``t^{n+1}``.
        dt : Scalar
            Time step (cancels: ``dt w_b = x1 - x0``).
        params : PyTree
            Unused (static properties).

        Returns
        -------
        Scalar
            ``W = p_b^{n+1/2} (x1 - x0)``, ``p_b^{n+1/2} = (p_N^n + p_N^{n+1}) / 2``.

        Raises
        ------
        ValueError
            If the states or interface vectors have the wrong shape.
        """
        self._check_state(fs)
        self._check_state(fs1)
        self._check_interface(x0)
        self._check_interface(x1)
        pb = 0.5 * (fs[-1, 0] + fs1[-1, 0])
        return pb * (x1[0] - x0[0])

    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``, the ``n_ops`` of round-off bounds.

        Returns
        -------
        int
            ``40 n``: fluxes, the midpoint assembly and the per-row work of the solve (section 8 C06 convention).
        """
        return 40 * self.n_cells
