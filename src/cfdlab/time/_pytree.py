"""Private PyTree linear-combination helpers shared by the Phase 02 time steppers.

Discretization: none. Design order: exact (leafwise multiply-add in the order given, no
reassociation). AD modes: forward and reverse (built from ``jax.tree.map`` and arithmetic).
Invariants: leaf shapes and dtypes follow ordinary JAX promotion with the coefficients, so
weakly typed Python float coefficients keep float32 leaves float32. Limitations: all trees must
share one structure; no coefficient is skipped, so a zero coefficient times a non-finite leaf
gives NaN.

References
----------
- Hairer, E., Norsett, S. P. and Wanner, G., 1993, Solving Ordinary Differential Equations I,
  Springer, doi:10.1007/978-3-540-78862-1 (stage combinations of Runge-Kutta methods).
"""

from typing import TYPE_CHECKING, Any, TypeAlias

import jax
from jaxtyping import ScalarLike

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["lincomb", "tree_add"]


def lincomb(coeffs: tuple[ScalarLike, ...], trees: tuple[PyTree, ...]) -> PyTree:
    """Return ``sum_i coeffs[i] * trees[i]`` leaf by leaf.

    Parameters
    ----------
    coeffs : tuple of ScalarLike
        Scalar coefficients (Python floats or scalar arrays, possibly traced).
    trees : tuple of PyTree
        PyTrees of identical structure.

    Returns
    -------
    PyTree
        The linear combination, with the common structure of ``trees``.

    Raises
    ------
    ValueError
        If ``coeffs`` is empty or ``len(coeffs) != len(trees)``.
    """
    if len(coeffs) == 0 or len(coeffs) != len(trees):
        raise ValueError(f"coeffs and trees must be non-empty and of equal length; got {len(coeffs)} and {len(trees)}")

    def combine(*leaves: Any) -> Any:
        acc = coeffs[0] * leaves[0]
        for c, leaf in zip(coeffs[1:], leaves[1:], strict=True):
            acc = acc + c * leaf
        return acc

    return jax.tree.map(combine, *trees)


def tree_add(x: PyTree, y: PyTree) -> PyTree:
    """Return ``x + y`` leaf by leaf.

    Parameters
    ----------
    x, y : PyTree
        PyTrees of identical structure.

    Returns
    -------
    PyTree
        The leafwise sum.
    """

    def add(u: Any, v: Any) -> Any:
        return u + v

    return jax.tree.map(add, x, y)
