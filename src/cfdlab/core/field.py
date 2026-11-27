# why: jax.eval_shape is only partially typed in the installed JAX
# pyright: reportUnknownMemberType=false
"""Field operations: validated construction, compatibility checks and linear-algebra helpers.

``Field`` itself (data, domain, static location, static names) lives in
``cfdlab.core.interfaces`` and has no methods; this module holds the free functions that
construct and combine fields.

Discretization: none. A field is a point-wise sample set on a domain at a staggering location;
the only discrete quantities used are the domain's ``measure`` weights (cell volumes, face areas,
node weights or particle volumes) in ``inner`` and the ``"l2"`` norm.

Design order: not applicable (no differential operator is applied here).

AD modes: every function is a composition of ``jnp`` primitives on ``Field.data`` and is
differentiable with ``jax.grad``, ``jax.jvp`` and ``jax.vjp``. A field on a grid flattens to
exactly one leaf; fields on meshes or particle sets also carry the domain's array leaves, so
integer leaves require ``eqx.filter_grad`` or ``eqx.filter_vmap``. ``norm(f, "l2")`` uses a
safe square root (double ``where``), so its gradient at ``f = 0`` is the finite subgradient 0
instead of NaN; ``norm(f, "linf")`` is not differentiable at ties.

Invariants: ``inner`` is symmetric and bilinear; ``norm(f, "l2") ** 2 == inner(f, f)``;
``add``, ``sub``, ``scale`` and ``axpy`` preserve location, names, domain and dtype; compatibility
checks are static and raise ``ValueError`` at trace time, inside or outside ``jit``.

Limitations: domains are compared by tree structure (which includes every static field), leaf
shapes and dtypes, never by leaf values (they may be tracers), so two meshes with equal shapes
but different node positions are treated as compatible. ``norm(f, "linf")`` and
``uniform_like`` include every point slot, so inactive particle slots are not masked there
(``inner`` and the ``"l2"`` norm are masked through the zero particle measure).
"""

from collections.abc import Callable
from typing import Literal, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractDomain, Field, Location

__all__ = [
    "add",
    "axpy",
    "check_compatible",
    "check_location",
    "component",
    "from_function",
    "inner",
    "make_field",
    "norm",
    "point_shape",
    "scale",
    "sub",
    "uniform_like",
    "with_data",
]


def point_shape(domain: AbstractDomain, location: Location) -> tuple[int, ...]:
    """Return the point-array shape of a domain at a location without evaluating coordinates.

    Parameters
    ----------
    domain : AbstractDomain
        Grid, mesh or particle set.
    location : Location
        Staggering location.

    Returns
    -------
    tuple of int
        ``coordinates(location).shape[:-1]``, obtained through ``jax.eval_shape``.

    Raises
    ------
    ValueError
        If the domain does not support the location (raised by ``domain.coordinates``).
    """
    shape = jax.eval_shape(lambda: domain.coordinates(location)).shape
    return tuple(int(n) for n in shape[:-1])


def make_field(
    data: Float[Array, "*pts ncomp"],
    domain: AbstractDomain,
    location: Location,
    names: tuple[str, ...],
) -> Field:
    """Construct a ``Field`` after validating shapes and names.

    Parameters
    ----------
    data : Array of shape ``(*pts, ncomp)``
        Field values.
    domain : AbstractDomain
        Domain the points belong to.
    location : Location
        Staggering location of the points.
    names : tuple of str
        One non-empty, unique name per component.

    Returns
    -------
    Field
        The validated field.

    Raises
    ------
    ValueError
        If ``data.shape[:-1]`` differs from ``point_shape(domain, location)``, if
        ``data.shape[-1] != len(names)``, or if names are empty, blank or repeated.
    """
    if len(names) == 0 or any(n == "" for n in names):
        raise ValueError(f"names must be a non-empty tuple of non-empty strings, got {names!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"names must be unique, got {names!r}")
    expected = point_shape(domain, location)
    if tuple(data.shape[:-1]) != expected:
        raise ValueError(f"data point shape {tuple(data.shape[:-1])} != {expected} for location {location!r}")
    if data.shape[-1] != len(names):
        raise ValueError(f"data has {data.shape[-1]} components but {len(names)} names {names!r}")
    return Field(data, domain, location, tuple(names))


def from_function(
    domain: AbstractDomain,
    location: Location,
    fn: Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts ncomp"]],
    names: tuple[str, ...],
) -> Field:
    """Sample a function at the coordinates of a domain.

    Parameters
    ----------
    domain : AbstractDomain
        Domain to sample on.
    location : Location
        Staggering location.
    fn : callable
        Maps coordinates of shape ``(*pts, ndim)`` to values of shape ``(*pts, ncomp)``.
    names : tuple of str
        Component names.

    Returns
    -------
    Field
        ``fn(domain.coordinates(location))`` as a validated field.

    Raises
    ------
    ValueError
        As for ``make_field`` (shape or name violations).
    """
    return make_field(fn(domain.coordinates(location)), domain, location, names)


def check_location(f: Field, location: Location) -> None:
    """Raise unless a field lives at the given location.

    Parameters
    ----------
    f : Field
        Field to check.
    location : Location
        Required location.

    Raises
    ------
    ValueError
        If ``f.location != location``.
    """
    if f.location != location:
        raise ValueError(f"field is at location {f.location!r}, expected {location!r}")


def _domain_signature(domain: AbstractDomain) -> tuple[object, tuple[tuple[tuple[int, ...], str], ...]]:
    treedef = cast(object, jax.tree_util.tree_structure(domain))
    leaves = jax.tree_util.tree_leaves(domain)
    return treedef, tuple((tuple(jnp.shape(x)), str(jnp.result_type(x))) for x in leaves)


def check_compatible(a: Field, b: Field) -> None:
    """Raise unless two fields can be combined point-wise.

    Parameters
    ----------
    a, b : Field
        Fields to compare.

    Raises
    ------
    ValueError
        If the locations or names differ, or the domains differ in tree structure (including
        static fields), leaf shapes or leaf dtypes. Leaf values are never compared.
    """
    if a.location != b.location:
        raise ValueError(f"location mismatch: {a.location!r} vs {b.location!r}")
    if a.names != b.names:
        raise ValueError(f"names mismatch: {a.names!r} vs {b.names!r}")
    if _domain_signature(a.domain) != _domain_signature(b.domain):
        raise ValueError("domain mismatch: different tree structure, static configuration, leaf shapes or dtypes")


def with_data(f: Field, data: Float[Array, "*pts ncomp"]) -> Field:
    """Return a field on the same domain, location and names with new data.

    Parameters
    ----------
    f : Field
        Template field.
    data : Array of shape ``(*pts, ncomp)``
        New values.

    Returns
    -------
    Field
        Validated field.

    Raises
    ------
    ValueError
        As for ``make_field``.
    """
    return make_field(data, f.domain, f.location, f.names)


def add(a: Field, b: Field) -> Field:
    """Return ``a + b``; see ``check_compatible`` for the failure modes."""
    check_compatible(a, b)
    return Field(a.data + b.data, a.domain, a.location, a.names)


def sub(a: Field, b: Field) -> Field:
    """Return ``a - b``; see ``check_compatible`` for the failure modes."""
    check_compatible(a, b)
    return Field(a.data - b.data, a.domain, a.location, a.names)


def scale(alpha: ScalarLike, f: Field) -> Field:
    """Return ``alpha * f`` (Python scalars keep the field dtype)."""
    return Field(jnp.multiply(alpha, f.data), f.domain, f.location, f.names)


def axpy(alpha: ScalarLike, x: Field, y: Field) -> Field:
    """Return ``alpha * x + y``; see ``check_compatible`` for the failure modes."""
    check_compatible(x, y)
    return Field(jnp.add(jnp.multiply(alpha, x.data), y.data), y.domain, y.location, y.names)


def inner(a: Field, b: Field) -> Scalar:
    r"""Measure-weighted inner product.

    Parameters
    ----------
    a, b : Field
        Compatible fields.

    Returns
    -------
    Scalar
        ``sum_p m_p sum_c a_pc b_pc`` with ``m = domain.measure(location)``, in the data dtype.

    Raises
    ------
    ValueError
        If the fields are not compatible.

    Notes
    -----
    .. math:: \\langle a, b \\rangle = \\sum_p m_p \\sum_c a_{pc} b_{pc}
    """
    check_compatible(a, b)
    m = a.domain.measure(a.location).astype(a.data.dtype)
    return jnp.sum(m * jnp.sum(a.data * b.data, axis=-1))


def norm(f: Field, kind: Literal["l2", "linf"]) -> Scalar:
    """Field norm.

    Parameters
    ----------
    f : Field
        Field to measure.
    kind : {"l2", "linf"}
        ``"l2"`` is ``sqrt(inner(f, f))`` (measure weighted, with the subgradient 0 at the zero
        field so ``jax.grad`` stays finite there); ``"linf"`` is ``max |f|`` over all
        points and components.

    Returns
    -------
    Scalar
        The norm, in the data dtype.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"l2"`` or ``"linf"``.

    Notes
    -----
    ``d ||f|| / df = f / ||f||`` away from ``f = 0``; at ``f = 0`` the norm is not differentiable
    and the implementation returns the subgradient 0 (value unchanged elsewhere).
    """
    if kind == "l2":
        s = inner(f, f)
        positive = s > 0
        # double where: the inner where keeps sqrt away from 0, so the gradient at s = 0 is 0, not inf * 0
        return jnp.where(positive, jnp.sqrt(jnp.where(positive, s, jnp.ones_like(s))), jnp.zeros_like(s))
    # kind is a Literal checked by the typing hook; this raise covers calls made without the hook
    if kind == "linf":
        return jnp.max(jnp.abs(f.data))
    raise ValueError(f"kind must be 'l2' or 'linf', got {kind!r}")


def component(f: Field, name: str) -> Float[Array, "*pts"]:
    """Return one named component as an array of shape ``(*pts,)``.

    Raises
    ------
    ValueError
        If ``name`` is not one of ``f.names``.
    """
    if name not in f.names:
        raise ValueError(f"unknown component {name!r}, available {f.names!r}")
    return f.data[..., f.names.index(name)]


def uniform_like(f: Field) -> Field:
    """Return a field whose every point holds the per-component mean of ``f`` over points."""
    axes = tuple(range(f.data.ndim - 1))
    mean = jnp.mean(f.data, axis=axes, keepdims=True)
    return Field(jnp.broadcast_to(mean, f.data.shape), f.domain, f.location, f.names)
