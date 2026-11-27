"""Jaxpr inspection helpers for the "no unrolled iteration in the backward pass" checks.

Discretization: none. Design order: n/a. AD modes: ``backward_jaxpr`` traces reverse mode
(``jax.vjp``) of a scalar function. Used by P02-C11 (tests/ad/test_implicit_solves.py): count the
solve primitives (``linear_solve`` for lineax, ``custom_linear_solve`` for multigrid), assert no
``scan`` appears, and assert ``eqn_count`` is identical for two iteration limits. Lineax hides its
loop inside a single ``linear_solve`` primitive, so a backward pass built by implicit differentiation
has an equation count independent of the iteration limit, while a Python-unrolled solver does not.

Types: the public ``jax.extend.core.Jaxpr`` is used. In jax 0.12.0.1 ``ClosedJaxpr`` is the same class as
``Jaxpr`` (``jaxpr.jaxpr is jaxpr``, ``.eqns`` available directly), so one type covers both the
contract's ``Jaxpr`` and older closed jaxprs, which are unwrapped through ``.jaxpr``.

Invariants: counts are recursive over every sub-jaxpr held in equation parameters (scan, while,
cond, pjit, custom_vjp, custom_linear_solve, ...), including lists and tuples of them.
Limitations: a primitive that hides its loop (lineax) is counted as one equation; an unrolled loop
is only detected through its growing equation count.
"""

# why: jax.vjp / make_jaxpr stubs are partially unknown
# pyright: reportUnknownMemberType=false
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.extend.core import Jaxpr

__all__ = ["backward_jaxpr", "eqn_count", "primitive_counts"]


def _open(jaxpr: Any) -> Jaxpr:
    """Unwrap a closed jaxpr (``.jaxpr``) if the jax version distinguishes the two types."""
    inner = getattr(jaxpr, "jaxpr", jaxpr)
    return inner  # pyright: ignore[reportUnknownVariableType]  # why: duck typing across jax versions


def _sub_jaxprs(value: Any) -> Iterator[Jaxpr]:
    """Yield every Jaxpr held in an equation parameter value (recursing into lists and tuples)."""
    if hasattr(value, "eqns") or hasattr(value, "jaxpr"):
        yield _open(value)
    elif isinstance(value, (list, tuple)):
        for item in value:  # pyright: ignore[reportUnknownVariableType]  # why: heterogeneous param containers
            yield from _sub_jaxprs(item)


def _walk(jaxpr: Jaxpr) -> Iterator[Any]:
    """Yield every equation of ``jaxpr`` and of all nested sub-jaxprs."""
    for eqn in jaxpr.eqns:
        yield eqn
        for value in eqn.params.values():
            for sub in _sub_jaxprs(value):
                yield from _walk(sub)


def primitive_counts(jaxpr: Jaxpr) -> Counter[str]:
    """Count primitives by name, recursing into all sub-jaxprs.

    Parameters
    ----------
    jaxpr : Jaxpr
        The jaxpr to inspect.

    Returns
    -------
    collections.Counter of str to int
        Primitive name to number of equations using it, over the jaxpr and every nested
        sub-jaxpr found in equation parameters (also inside lists and tuples of jaxprs).

    Notes
    -----
    A missing primitive reads as 0 (Counter semantics), so ``counts["scan"] == 0`` is a valid
    absence check.
    """
    return Counter(str(eqn.primitive.name) for eqn in _walk(_open(jaxpr)))


def eqn_count(jaxpr: Jaxpr) -> int:
    """Total number of equations, recursing into all sub-jaxprs.

    Parameters
    ----------
    jaxpr : Jaxpr
        The jaxpr to inspect.

    Returns
    -------
    int
        Number of equations including those nested in sub-jaxprs (the enclosing equation of a
        sub-jaxpr counts as one as well).
    """
    return sum(1 for _ in _walk(_open(jaxpr)))


def backward_jaxpr(fn: Callable[[Any], Any], x: Any) -> Jaxpr:
    """Jaxpr of the reverse-mode pullback of ``fn`` at ``x`` applied to a unit cotangent.

    Parameters
    ----------
    fn : callable
        Scalar-valued function of one (pytree) argument.
    x : pytree of arrays
        Primal point; shapes and dtypes are used for tracing.

    Returns
    -------
    Jaxpr
        ``jax.make_jaxpr`` of ``x -> jax.vjp(fn, x)[1](1)``; it includes the forward pass that
        ``jax.vjp`` linearizes around, so the forward solve count is part of the result.

    Raises
    ------
    ValueError
        If ``fn(x)`` is not a scalar.
    """

    def grad_fn(p: Any) -> Any:
        res = cast("tuple[Any, Callable[[Any], Any]]", jax.vjp(fn, p))
        out, pullback = res
        if jnp.ndim(out) != 0:
            raise ValueError("backward_jaxpr requires a scalar-valued function")
        grads: Any = pullback(jnp.ones_like(out))
        return grads

    return jax.make_jaxpr(grad_fn)(x)
