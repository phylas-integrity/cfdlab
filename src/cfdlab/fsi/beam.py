"""Euler-Bernoulli beam, Hermite cubic finite elements and the implicit midpoint rule (Phase 7F).

Discretization: ``rho_s h_s w_tt + EI w_xxxx = p`` on ``[0, length]`` with ``n_elements`` equal Hermite cubic
elements (deflection ``w`` and rotation ``theta = w_x`` per node). The consistent mass and stiffness matrices

``M_e = rho_s h_s int N N^T dx``, ``K_e = EI int N'' N''^T dx``

are integrated by 4-point Gauss quadrature (exact for the degree-6 integrands) and assembled once per call on the
free dofs; clamped nodes carry ``w = theta = 0`` (node 0, and node ``n_elements`` for ``"clamped-clamped"``). The
state is ``(u, v)``, free nodal displacements and velocities interleaved ``(w_1, theta_1, w_2, theta_2, ...)``.

Interface: the wetted nodes are the nodes with a free deflection; ``x`` is their deflections. The interface load
``L`` is a nodal pressure (force per unit length) at the wetted nodes, zero at clamped nodes, interpolated
linearly; its consistent load vector ``int N_w phi_j dx`` is lumped to the deflection dofs (the rotation moments,
``O(h^2)`` per node, are dropped), ``f = B L`` with ``B`` the ``(n_dof, n_if)`` load matrix.

Time stepping: implicit midpoint, ``u^{n+1} - u^n = dt v^{n+1/2}``, ``M (v^{n+1} - v^n) = dt (B L^{n+1/2} - K
u^{n+1/2})``. With ``h = dt / 2`` and ``dv = v^{n+1} - v^n``:

``(M + dt^2 K / 4) dv = dt (B L - K (u^n + h v^n))``, ``u^{n+1} = u^n + h (v^n + v^{n+1})``,

one dense LU solve per step.

Design order: 4 in ``h`` for the eigenvalues (``h^{2(p + 1 - m)}``, p = 3, m = 2), 2 in ``dt``.

AD modes: the step is linear in the state and the load and smooth in ``dt``; forward and reverse mode through
plain array operations and ``jnp.linalg.solve``.

Invariants: ``E = v^T M v / 2 + u^T K u / 2`` satisfies the exact discrete identity ``E^{n+1} - E^n = dt (B
L^{n+1/2}) . v^{n+1/2}`` up to round-off (unconditional stability, conservation for ``L = 0``).

Limitations: small deflection, no axial or shear deformation, no damping; uniform elements; the load moments are
lumped away (the energy identity is with the lumped force ``B L``); ``params`` is unused (the properties are
static configuration).

References
----------
- Przemieniecki, J. S. (1968). Theory of Matrix Structural Analysis. McGraw-Hill (Hermite beam element
  matrices).
- Strang, G. and Fix, G. J. (1973). An Analysis of the Finite Element Method. Prentice-Hall (eigenvalue error
  ``h^{2(p + 1 - m)}``).
- Hairer, E., Lubich, C. and Wanner, G. (2006). Geometric Numerical Integration, 2nd ed. Springer.
  doi:10.1007/3-540-30666-8
- Causin, P., Gerbeau, J.-F. and Nobile, F. (2005). Added-mass effect in the design of partitioned algorithms
  for fluid-structure problems. doi:10.1016/j.cma.2004.12.005
"""

from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float, Scalar, ScalarLike

from cfdlab.core.interfaces import Params, PyTree
from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load

__all__ = ["EulerBernoulliBeam"]

_SUPPORTS = ("clamped-clamped", "clamped-free")


def _hermite(xi: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Hermite cubic shape functions and their second x-derivatives at reference points ``xi`` in [0, 1]."""
    n = np.stack([1 - 3 * xi**2 + 2 * xi**3, h * (xi - 2 * xi**2 + xi**3), 3 * xi**2 - 2 * xi**3, h * (xi**3 - xi**2)])
    d2 = np.stack([-6 + 12 * xi, h * (-4 + 6 * xi), 6 - 12 * xi, h * (-2 + 6 * xi)]) / h**2
    return n, d2


def _element_matrices(h: float, rho: float, ei: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Element mass, stiffness and (4 x 2) linear-hat load matrices by 4-point Gauss on ``[0, 1]``, float64."""
    g, w = np.polynomial.legendre.leggauss(4)
    xi, wq = (g + 1) / 2, w / 2
    n, d2 = _hermite(xi, h)
    hat = np.stack([1 - xi, xi])
    me = rho * h * np.einsum("q,iq,jq->ij", wq, n, n)
    ke = ei * h * np.einsum("q,iq,jq->ij", wq, d2, d2)
    be = h * np.einsum("q,iq,jq->ij", wq, n, hat)
    return me, ke, be


class EulerBernoulliBeam(AbstractStructurePartition):
    """Final. A clamped Euler-Bernoulli beam of Hermite cubic elements, implicit midpoint in time.

    The state is the tuple ``(u, v)`` of free nodal displacements and velocities, each of shape ``(n_dof,)``; the
    interface vector is the deflection of the ``n_interface`` wetted nodes (the nodes with a free deflection), and
    the interface load is the nodal pressure there.

    Parameters
    ----------
    n_elements : int
        Number of equal elements (at least 2 for ``"clamped-clamped"``, 1 for ``"clamped-free"``).
    length : float
        Beam length ``> 0``.
    rho_s_h : float
        Mass per unit length ``rho_s h_s > 0``.
    ei : float
        Bending stiffness ``EI > 0``.
    supports : {"clamped-clamped", "clamped-free"}
        Node 0 is clamped; node ``n_elements`` is clamped or free.

    Raises
    ------
    ValueError
        If ``n_elements`` is too small, a property is not positive or ``supports`` is unknown.
    """

    n_elements: int = eqx.field(static=True)
    length: float = eqx.field(static=True, converter=float)
    rho_s_h: float = eqx.field(static=True, converter=float)
    ei: float = eqx.field(static=True, converter=float)
    supports: Literal["clamped-clamped", "clamped-free"] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise ValueError on out-of-range configuration."""
        if self.supports not in _SUPPORTS:
            raise ValueError(f"EulerBernoulliBeam.supports must be one of {_SUPPORTS}, got {self.supports!r}")
        n_min = 2 if self.supports == "clamped-clamped" else 1
        if self.n_elements < n_min:
            raise ValueError(
                f"EulerBernoulliBeam.n_elements must be >= {n_min} for {self.supports}, got {self.n_elements}"
            )
        for name in ("length", "rho_s_h", "ei"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"EulerBernoulliBeam.{name} must be > 0, got {getattr(self, name)}")

    @property
    def n_interface(self) -> int:
        """Number of wetted nodes (free deflections): ``n_elements - 1`` clamped-clamped, ``n_elements`` free tip."""
        return self.n_elements - 1 if self.supports == "clamped-clamped" else self.n_elements

    @property
    def n_dof(self) -> int:
        """Number of free dofs, ``2 n_interface``."""
        return 2 * self.n_interface

    def _assemble(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, h = self.n_elements, self.length / self.n_elements
        me, ke, be = _element_matrices(h, self.rho_s_h, self.ei)
        m = np.zeros((2 * n + 2, 2 * n + 2))
        k = np.zeros_like(m)
        b = np.zeros((2 * n + 2, n + 1))
        for e in range(n):
            d = slice(2 * e, 2 * e + 4)
            m[d, d] += me
            k[d, d] += ke
            b[2 * e : 2 * e + 4 : 2, e : e + 2] += be[0::2]
        free = slice(2, 2 + self.n_dof)
        wet = slice(1, 1 + self.n_interface)
        return m[free, free], k[free, free], b[free, wet]

    def mass_matrix(self) -> Float[np.ndarray, "n_dof n_dof"]:
        """Return the consistent mass matrix ``M`` on the free dofs (float64 NumPy).

        Returns
        -------
        ndarray of shape (n_dof, n_dof)
            ``M``, assembled from ``rho_s h_s int N N^T dx``.
        """
        return self._assemble()[0]

    def stiffness_matrix(self) -> Float[np.ndarray, "n_dof n_dof"]:
        """Return the stiffness matrix ``K`` on the free dofs (float64 NumPy).

        Returns
        -------
        ndarray of shape (n_dof, n_dof)
            ``K``, assembled from ``EI int N'' N''^T dx``.
        """
        return self._assemble()[1]

    def load_matrix(self) -> Float[np.ndarray, "n_dof n_if"]:
        """Return the load matrix ``B`` mapping wetted nodal pressures to free-dof forces (float64 NumPy).

        Returns
        -------
        ndarray of shape (n_dof, n_interface)
            ``B_{ij} = int N_i phi_j dx`` on the deflection rows (linear hats ``phi_j``), zero rotation rows.
        """
        return self._assemble()[2]

    def wet_coordinates(self) -> Float[np.ndarray, " n_if"]:
        """Return the coordinates ``i h`` of the wetted nodes (float64 NumPy), in interface order.

        Returns
        -------
        ndarray of shape (n_interface,)
            Positions along the beam.
        """
        return np.arange(1, self.n_interface + 1) * (self.length / self.n_elements)

    def _check(self, ss: PyTree, load: Any) -> None:
        u, v = ss
        if u.shape != (self.n_dof,) or v.shape != (self.n_dof,):
            raise ValueError(
                f"EulerBernoulliBeam state must have shape ({self.n_dof},) = (n_dof,), got {u.shape}, {v.shape}"
            )
        if load is not None and load.shape != (self.n_interface,):
            raise ValueError(
                f"EulerBernoulliBeam load must have shape ({self.n_interface},) = (n_interface,), got {load.shape}"
            )

    def solve(self, ss: PyTree, load: Load, dt: ScalarLike, params: Params) -> PyTree:
        """Advance one implicit midpoint step under the midpoint load.

        Parameters
        ----------
        ss : tuple of (Array of shape (n_dof,), Array of shape (n_dof,))
            ``(u^n, v^n)``.
        load : Array of shape (n_interface,)
            Midpoint nodal pressure ``L^{n+1/2}`` the fluid exerts on the wetted nodes.
        dt : Scalar
            Time step.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        tuple of (Array of shape (n_dof,), Array of shape (n_dof,))
            ``(u^{n+1}, v^{n+1})``.

        Raises
        ------
        ValueError
            If the state or the load has the wrong shape.

        Notes
        -----
        With ``h = dt / 2``: ``(M + h^2 K) dv = dt (B L - K (u^n + h v^n))``, ``v^{n+1} = v^n + dv``,
        ``u^{n+1} = u^n + h (v^n + v^{n+1})``; ``h^2 K = dt^2 K / 4``.
        """
        self._check(ss, load)
        u0, v0 = ss
        m_np, k_np, b_np = self._assemble()
        m, k, b = (jnp.asarray(a, dtype=u0.dtype) for a in (m_np, k_np, b_np))
        dt = jnp.asarray(dt, dtype=u0.dtype)
        h = dt / 2
        rhs = dt * (b @ load - k @ (u0 + h * v0))
        dv = jnp.linalg.solve(m + (h * h) * k, rhs)
        v1 = v0 + dv
        u1 = u0 + h * (v0 + v1)
        return (u1, v1)

    def interface_displacement(self, ss: PyTree) -> InterfaceVector:
        """Return the deflections of the wetted nodes.

        Parameters
        ----------
        ss : tuple of (Array of shape (n_dof,), Array of shape (n_dof,))
            ``(u, v)``.

        Returns
        -------
        Array of shape (n_interface,)
            ``x = (w_1, w_2, ...)``, the even entries of ``u``.
        """
        return ss[0][0::2]

    def predict(self, ss: PyTree, dt: ScalarLike) -> InterfaceVector:
        """Return the first coupling iterate ``x^n + dt x_t^n`` from the wetted deflections and velocities.

        Parameters
        ----------
        ss : tuple of (Array of shape (n_dof,), Array of shape (n_dof,))
            ``(u^n, v^n)``.
        dt : Scalar
            Time step.

        Returns
        -------
        Array of shape (n_interface,)
            Predicted wetted deflections at ``t^{n+1}``.
        """
        u, v = ss
        return u[0::2] + jnp.asarray(dt, dtype=u.dtype) * v[0::2]

    def energy(self, ss: PyTree, params: Params) -> Scalar:
        """Return the kinetic plus bending energy.

        Parameters
        ----------
        ss : tuple of (Array of shape (n_dof,), Array of shape (n_dof,))
            ``(u, v)``.
        params : PyTree
            Unused (static properties).

        Returns
        -------
        Scalar
            ``E = v^T M v / 2 + u^T K u / 2``.
        """
        u, v = ss
        m_np, k_np, _ = self._assemble()
        m, k = jnp.asarray(m_np, dtype=v.dtype), jnp.asarray(k_np, dtype=u.dtype)
        return jnp.vdot(v, m @ v) / 2 + jnp.vdot(u, k @ u) / 2

    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``: dense LU plus the matrix-vector products.

        Returns
        -------
        int
            ``2 n_dof^3 / 3 + 5 n_dof^2 + 10 n_dof`` (integer division).
        """
        nd = self.n_dof
        return (2 * nd**3) // 3 + 5 * nd**2 + 10 * nd
