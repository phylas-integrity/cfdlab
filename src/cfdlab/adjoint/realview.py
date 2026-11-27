"""Real view of a state PyTree: complex leaves split into real and imaginary parts (Phase 11 section 2.2).

Discretization: none (a fixed linear isometry between a state PyTree and one real vector). Design order: exact.
Layout: leaves in ``jax.tree.leaves`` order; a real leaf contributes ``ravel(a)``, a complex leaf ``ravel(real(a))``
then ``ravel(imag(a))`` (C order). The vector has the promoted real dtype of all leaves.

AD modes: forward (jvp) and reverse (vjp, grad, ``jax.linear_transpose``). Both maps are linear and built from
slices, reshapes, dtype casts and ``lax.complex``, so every derivative is exact.

Invariants: ``unflatten(flatten_real(s)[0])`` equals ``s`` bitwise (leaf shapes and dtypes restored);
``vdot(flatten_real(a)[0], flatten_real(b)[0]) = Re sum conj(a) b``, so every Taylor, dot-product and spectrum
test of Phase 11 differentiates a map between real vectors and never meets a complex conjugation convention.

Limitations: integer and boolean leaves are rejected (they have no tangent space); mixed-precision trees are
promoted to the widest real dtype, which is exact for the round trip. ``jax.linear_transpose`` of ``unflatten``
uses JAX's bilinear pairing ``Re sum(c y)``, so on complex trees it returns ``flatten_real(conj(c))``; under the
Hermitian pairing ``Re sum(conj(c) y)`` the adjoint of ``unflatten`` is ``flatten_real`` itself.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

__all__ = ["flatten_real"]


def flatten_real(tree: PyTree) -> tuple[Float[Array, " n"], Callable[[Float[Array, " n"]], PyTree]]:
    r"""Return the real view of a PyTree with inexact leaves and the inverse map.

    Parameters
    ----------
    tree : PyTree
        State with real or complex floating leaves (arrays or Python floats).

    Returns
    -------
    x : Float[Array, " n"]
        Concatenation, leaf by leaf, of ``ravel(a)`` (real leaf) or ``ravel(real(a))`` then ``ravel(imag(a))``
        (complex leaf), in the promoted real dtype of the leaves.
    unflatten : Callable[[Float[Array, " n"]], PyTree]
        Pure, traceable inverse: rebuilds the tree structure with the original leaf shapes and dtypes.

    Raises
    ------
    ValueError
        If ``tree`` has no leaves or a leaf is not inexact (integer, boolean); ``unflatten`` raises if its
        argument does not have shape ``(n,)``.

    Notes
    -----
    With :math:`R(z) = (\operatorname{Re} z, \operatorname{Im} z)` applied leafwise,

    .. math:: \langle R(a), R(b) \rangle_{\mathbb{R}^n} = \operatorname{Re} \sum_i \overline{a_i}\, b_i ,

    so ``R`` is an isometry and ``unflatten`` = :math:`R^{-1} = R^{*}` under the Hermitian inner product.

    References
    ----------
    - Griewank, A. and Walther, A. (2008). Evaluating Derivatives: Principles and Techniques of Algorithmic
      Differentiation, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898717761
    """
    leaves, treedef = jax.tree.flatten(tree)
    if not leaves:
        raise ValueError("tree: the real view needs at least one leaf, got an empty tree")
    arrays = [jnp.asarray(leaf) for leaf in leaves]
    for k, a in enumerate(arrays):
        if not jnp.issubdtype(a.dtype, jnp.inexact):
            raise ValueError(f"tree: leaf {k} has dtype {a.dtype}; every leaf must be real or complex floating")
    shapes = tuple(a.shape for a in arrays)
    dtypes = tuple(np.dtype(a.dtype) for a in arrays)
    complex_flags = tuple(bool(jnp.issubdtype(dt, jnp.complexfloating)) for dt in dtypes)
    real_dtypes = tuple(np.dtype(jnp.finfo(dt).dtype) for dt in dtypes)
    view_dtype = np.result_type(*real_dtypes)
    sizes = tuple(int(np.prod(s, dtype=np.int64)) for s in shapes)
    n = sum(2 * size if c else size for size, c in zip(sizes, complex_flags, strict=True))

    pieces: list[Array] = []
    for a, c in zip(arrays, complex_flags, strict=True):
        if c:
            pieces.extend((jnp.real(a).ravel().astype(view_dtype), jnp.imag(a).ravel().astype(view_dtype)))
        else:
            pieces.append(a.ravel().astype(view_dtype))
    x = jnp.concatenate(pieces)

    def unflatten(y: Float[Array, " n"]) -> PyTree:
        """Rebuild the tree from its real view (inverse of ``flatten_real``)."""
        if tuple(y.shape) != (n,):
            raise ValueError(f"x: expected a real view of shape ({n},), got {tuple(y.shape)}")
        out: list[Array] = []
        offset = 0
        for shape, size, c, rdt in zip(shapes, sizes, complex_flags, real_dtypes, strict=True):
            re = y[offset : offset + size].reshape(shape).astype(rdt)
            offset += size
            if c:
                im = y[offset : offset + size].reshape(shape).astype(rdt)
                offset += size
                out.append(jax.lax.complex(re, im))
            else:
                out.append(re)
        return jax.tree.unflatten(treedef, out)

    return x, unflatten
