"""Dirichlet constraints by elimination, and the wall dof sets of free-slip and no-slip boxes.

Discretization
    A constrained dof is eliminated (contract section 2.2): with ``C`` the constrained and ``F`` the free flat
    (interleaved) indices and ``g`` the prescribed values, ``A u = b`` becomes ``A_FF u_F = b_F - A_FC g`` and
    ``u = E_F u_F + E_C g``. Both blocks are applied matrix-free through the full operator: ``A_FF v =
    (A E_F v)_F`` and ``A_FC g = (A E_C g)_F``. The reaction ``r_C = (A u - b)_C`` is the consistent boundary
    load (for elasticity and Stokes, the interface traction as nodal forces). Free slip on a box constrains the
    normal velocity component (``u_x`` on ``x = const`` walls, ``u_y`` on ``y = const`` walls, corners both);
    no slip constrains both components of every boundary dof.
Design order
    Not applicable (exact elimination; the Galerkin solution on the free space is unchanged).
AD modes
    ``restrict``, ``extend`` and ``reaction`` are linear ``jnp`` maps of ``(v, g, b, u)`` and of everything the
    operator closes over: ``jvp``, reverse mode and ``vmap``. Scatters into the free set use
    ``unique_indices=True`` (needed by the transpose of a nonsymmetric scatter). Index sets are setup-time
    NumPy constants.
Invariants
    ``free()`` and ``dofs`` partition ``range(n)``; ``extend`` reproduces ``g`` on ``C`` and ``u_F`` on ``F``;
    for a symmetric ``A`` the restricted operator is symmetric; dtypes follow the inputs (float32 stays float32).
Limitations
    Index sets are built outside ``jit`` from concrete arrays. Wall detection compares dof coordinates with the
    box bounds within ``64 eps max(1, |bound|)`` (exact for Phase 01 box meshes, whose wall coordinates are
    exact); curved or rotated walls are not supported (``# PHASE2:``).

References
----------
- A. Ern, J.-L. Guermond, Theory and Practice of Finite Elements, Springer, 2004 (essential boundary conditions),
  doi:10.1007/978-1-4757-4355-5.
- H. C. Elman, D. J. Silvester, A. J. Wathen, Finite Elements and Fast Iterative Solvers, 2nd ed., Oxford
  University Press, 2014, ch. 3 (Stokes, enclosed flow), doi:10.1093/acprof:oso/9780199678792.001.0001.
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.fem.space import FunctionSpace

__all__ = ["DirichletConstraint", "free_slip_dofs", "no_slip_dofs"]


def _concrete(a: Int[Array, " nc"]) -> np.ndarray:
    try:
        return np.asarray(a, dtype=np.int64)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError("DirichletConstraint dofs must be concrete (build the constraint outside jit)") from err


class DirichletConstraint(eqx.Module):
    """Final, plain. Elimination of the flat dofs ``dofs`` from a system of size ``n``.

    Parameters
    ----------
    dofs : Array of shape ``(nc,)``
        Constrained flat (interleaved) indices, unique, in ``[0, n)``; concrete. Their order is the order of
        ``values`` in ``restrict``, ``extend`` and ``reaction``.
    n : int
        Size of the unconstrained system (static).

    Raises
    ------
    ValueError
        If a dof is out of range, a dof is repeated, or ``dofs`` is traced.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> con = DirichletConstraint(jnp.asarray([2]), 3)
    >>> con.free().tolist(), con.extend(jnp.asarray([3.0, 4.0]), jnp.asarray([5.0])).tolist()
    ([0, 1], [3.0, 4.0, 5.0])
    """

    dofs: Int[Array, " nc"]
    _free: Int[Array, " nf"]
    n: int = eqx.field(static=True)

    def __init__(self, dofs: Int[Array, " nc"], n: int) -> None:
        n = int(n)
        d = _concrete(dofs).reshape(-1)
        if d.size and (d.min() < 0 or d.max() >= n):
            raise ValueError(f"dof index out of range [0, {n}): min {d.min()}, max {d.max()}")
        if np.unique(d).size != d.size:
            raise ValueError(f"dofs contain duplicate entries ({d.size - np.unique(d).size} repeated)")
        dtype = jnp.asarray(dofs).dtype
        self.dofs = jnp.asarray(d, dtype=dtype)
        self._free = jnp.asarray(np.setdiff1d(np.arange(n), d), dtype=dtype)
        self.n = n

    def free(self) -> Int[Array, " nf"]:
        """Return the sorted free indices ``F = range(n) minus dofs``.

        Returns
        -------
        Array of shape ``(n - nc,)``
            Free flat indices (the dtype of ``dofs``).
        """
        return self._free

    def _check_values(self, values: Float[Array, " nc"]) -> None:
        if tuple(values.shape) != tuple(self.dofs.shape):
            raise ValueError(f"values shape {tuple(values.shape)} differs from dofs shape {tuple(self.dofs.shape)}")

    def _scatter_free(self, v: Float[Array, " nf"]) -> Float[Array, " n"]:
        return jnp.zeros(self.n, dtype=v.dtype).at[self._free].set(v, unique_indices=True)

    def restrict(
        self, op: Callable[[Float[Array, " n"]], Float[Array, " n"]], values: Float[Array, " nc"]
    ) -> tuple[lx.FunctionLinearOperator, Callable[[Float[Array, " n"]], Float[Array, " nf"]]]:
        """Return the free-free operator and the load map ``b -> b_F - A_FC g``.

        Parameters
        ----------
        op : callable
            The full linear operator ``u -> A u`` on vectors of length ``n``.
        values : Array of shape ``(nc,)``
            Prescribed values ``g`` (the dtype of the operator's vectors).

        Returns
        -------
        A_FF : lineax.FunctionLinearOperator
            ``v -> (A E_F v)_F`` on vectors of length ``nf`` and the dtype of ``values``.
        load : callable
            ``b -> b_F - (A E_C g)_F``.

        Raises
        ------
        ValueError
            If ``values`` does not have the shape of ``dofs``.
        """
        self._check_values(values)
        free = self._free

        def mv(v: Float[Array, " nf"]) -> Float[Array, " nf"]:
            return op(self._scatter_free(v))[free]

        lift = jnp.zeros(self.n, dtype=values.dtype).at[self.dofs].set(values, unique_indices=True)

        def load(b: Float[Array, " n"]) -> Float[Array, " nf"]:
            return b[free] - op(lift.astype(b.dtype))[free]

        operator = lx.FunctionLinearOperator(mv, jax.ShapeDtypeStruct((int(free.shape[0]),), values.dtype))
        return operator, load

    def extend(self, u_free: Float[Array, " nf"], values: Float[Array, " nc"]) -> Float[Array, " n"]:
        """Return ``u = E_F u_F + E_C g``.

        Parameters
        ----------
        u_free : Array of shape ``(nf,)``
            Free values.
        values : Array of shape ``(nc,)``
            Prescribed values ``g``.

        Returns
        -------
        Array of shape ``(n,)``
            Full vector in the dtype of ``u_free``.

        Raises
        ------
        ValueError
            If ``values`` does not have the shape of ``dofs``.
        """
        self._check_values(values)
        return self._scatter_free(u_free).at[self.dofs].set(values.astype(u_free.dtype), unique_indices=True)

    def reaction(self, op: Callable[..., Any], u: Float[Array, " n"], b: Float[Array, " n"]) -> Float[Array, " nc"]:
        """Return the reaction ``(A u - b)_C`` at the constrained dofs (in the order of ``dofs``).

        Parameters
        ----------
        op : callable
            The full linear operator ``u -> A u``.
        u, b : Array of shape ``(n,)``
            Full solution and load.

        Returns
        -------
        Array of shape ``(nc,)``
            Consistent boundary loads (zero at the free dofs of an exact solve, by construction).
        """
        return (op(u) - b)[self.dofs]


def _on(coord: np.ndarray, bound: float) -> np.ndarray:
    tol = 64.0 * float(np.finfo(coord.dtype).eps) * max(1.0, abs(bound))
    return np.abs(coord - bound) <= tol


def free_slip_dofs(
    space: FunctionSpace, lower: tuple[float | int, float | int], upper: tuple[float | int, float | int]
) -> Int[Array, " nc"]:
    """Return the flat dofs that free slip on the box ``[lower, upper]`` constrains (normal component only).

    Parameters
    ----------
    space : FunctionSpace
        Velocity space with ``components = 2`` on a mesh of the box.
    lower, upper : tuple of float or int
        Box corners.

    Returns
    -------
    Array of shape ``(nc,)``
        Sorted flat indices ``2 a`` for boundary dofs ``a`` on ``x = lower[0]`` or ``x = upper[0]`` and
        ``2 a + 1`` on ``y = lower[1]`` or ``y = upper[1]`` (corner dofs carry both), dtype of the dof map.

    Raises
    ------
    ValueError
        If ``space.components != 2``.

    Notes
    -----
    The tangential traction is natural (zero) for the ``2 eps : eps`` viscous form, so constraining the normal
    component is the whole free-slip condition ``u . n = 0``, ``t . (sigma n) = 0``.
    """
    if space.components != 2:
        raise ValueError(f"free_slip_dofs needs a velocity space with components = 2, got {space.components}")
    lo, hi = tuple(float(v) for v in lower), tuple(float(v) for v in upper)
    bnd = np.asarray(space.dofmap.boundary_dofs, dtype=np.int64)
    x = np.asarray(space.dofmap.dof_coordinates)[bnd]
    on_x = _on(x[:, 0], lo[0]) | _on(x[:, 0], hi[0])
    on_y = _on(x[:, 1], lo[1]) | _on(x[:, 1], hi[1])
    flat = np.sort(np.concatenate([2 * bnd[on_x], 2 * bnd[on_y] + 1]))
    return jnp.asarray(flat, dtype=space.dofmap.boundary_dofs.dtype)


def no_slip_dofs(space: FunctionSpace) -> Int[Array, " nc"]:
    """Return every component of every boundary dof (no slip, ``u = g`` on the whole boundary).

    Parameters
    ----------
    space : FunctionSpace
        Space with ``components = d >= 1``.

    Returns
    -------
    Array of shape ``(d n_bnd,)``
        Sorted flat indices ``d a + i`` for boundary dofs ``a`` and ``i < d``.
    """
    d = space.components
    bnd = np.asarray(space.dofmap.boundary_dofs, dtype=np.int64)
    flat = (bnd[:, None] * d + np.arange(d)).reshape(-1)
    return jnp.asarray(np.sort(flat), dtype=space.dofmap.boundary_dofs.dtype)
