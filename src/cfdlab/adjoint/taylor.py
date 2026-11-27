"""Taylor remainders, the pre-registered ``h0`` ladder, the dot-product defect and the generic case rollout.

Phase 11 contract section 3.2; docs/decisions/adjoint.md decisions 1 and 2.

Discretization: none (test utilities around a user map). ``taylor_remainders`` evaluates the zeroth- and
first-order Taylor remainders ``r0(h) = |J(x0 + h d) - J(x0)|`` and ``r1(h) = |J(x0 + h d) - J(x0) - h dJ|`` on a
step sequence ``hs = h0 2^-k``; ``select_h0`` picks the first rung of ``H0_LADDER`` that meets the start condition
``h0 |dJ| / r1(h0) >= MIN_STEP_RATIO``; ``dot_product_defect`` returns both sides of the adjoint identity
``<w, J v> = <J^T w, v>``; ``case_rollout`` is the real-view rollout of a registry case (contract section 2.2).

Design order: for the true directional derivative, ``r0 = O(h)`` and ``r1 = O(h^2)`` (Taylor's theorem); the
dot-product defect is zero in exact arithmetic for any consistent tangent/adjoint pair.

AD modes: ``case_rollout`` returns a map that supports jvp and reverse mode (``vjp_checkpointed`` with
``checkpoint_inner=True``, ``vjp_unrolled`` with ``False``) through ``cfdlab.time.integrate``.
``dot_product_defect`` uses ``jax.jvp`` and ``jax.vjp``, each under ``jax.jit``. The remainder and ladder
functions return Python floats and are not differentiable.

Invariants: ``case_rollout(case, flag)[0](x0)`` equals ``flatten_real`` of the final state of ``integrate`` with
``n_snapshots = gcd(n_steps, 4)`` and ``every = n_steps // n_snapshots``, bitwise. ``select_h0`` never retries a
failed slope at another rung (decision 2); it only chooses the start rung.

Limitations: the remainder and ladder functions run outside ``jit`` (they convert to Python floats); pass a
jitted ``J`` for speed. Assertions stay in the tests (``assert_taylor_slopes``, ``assert_positive``,
``assert_roundoff``): this module imports neither ``cfdlab.testing`` nor ``cfdlab.registry``. ``case_rollout``
covers ``n_steps`` not divisible by 4 through the gcd schedule, so every row takes ``n_steps`` steps in total.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.adjoint.realview import flatten_real
from cfdlab.core.interfaces import Case, SnapshotRecorder
from cfdlab.time.integrate import integrate

__all__ = [
    "H0_LADDER",
    "MIN_STEP_RATIO",
    "DotProductRecord",
    "TaylorRecord",
    "case_rollout",
    "dot_product_defect",
    "select_h0",
    "step_sequence",
    "taylor_remainders",
]

H0_LADDER: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5)
MIN_STEP_RATIO: float = 10.0  # start condition h0 |dJ| / r1(h0) >= 10 (Phase 06 amendment 9)
_MIN_LEVELS = 3  # equals cfdlab.testing.tolerances.MIN_LEVELS (not imported: no testing dependency)
_SNAPSHOT_DIVISOR = 4  # g = gcd(n_steps, 4), the Phase 05 schedule (contract section 2.2)


class TaylorRecord(eqx.Module):
    """Final. Taylor remainders of a scalar map along one direction.

    Parameters
    ----------
    hs : tuple of float
        Steps, largest first.
    j0 : float
        ``J(x0)``.
    dj : float
        Directional derivative under test.
    r0 : tuple of float
        ``|J(x0 + h d) - J(x0)|`` per step.
    r1 : tuple of float
        ``|J(x0 + h d) - J(x0) - h dj|`` per step.
    start_ratio : float
        ``h0 |dj| / r1(h0)`` at ``h0 = hs[0]`` (``inf`` if ``r1(h0) == 0``).
    """

    hs: tuple[float, ...] = eqx.field(static=True)
    j0: float = eqx.field(static=True)
    dj: float = eqx.field(static=True)
    r0: tuple[float, ...] = eqx.field(static=True)
    r1: tuple[float, ...] = eqx.field(static=True)
    start_ratio: float = eqx.field(static=True)


class DotProductRecord(eqx.Module):
    """Final. Both sides of the adjoint identity and the summed magnitude of their terms.

    Parameters
    ----------
    lhs : float
        ``<w, J v>``.
    rhs : float
        ``<J^T w, v>``.
    scale : float
        ``sum_i |w_i (J v)_i| + sum_i |(J^T w)_i v_i|``.
    """

    lhs: float
    rhs: float
    scale: float


def step_sequence(h0: float | int, n: int = 5) -> tuple[float, ...]:
    r"""Return the Taylor step sequence ``h0 2^-k``, ``k = 0..n-1``.

    Parameters
    ----------
    h0 : float or int
        Largest step, ``> 0``.
    n : int, optional
        Number of steps, ``>= 3`` (the minimum number of levels of an order fit).

    Returns
    -------
    tuple of float
        :math:`h_k = h_0 2^{-k}` (exact: halving is exact in binary floating point).

    Raises
    ------
    ValueError
        If ``h0 <= 0`` or ``n < 3``.

    Notes
    -----
    docs/decisions/adjoint.md decision 2: slopes are asserted on :math:`h_k = h_0 2^{-k}`, :math:`k = 0, \dots, 4`.

    References
    ----------
    - Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013). Automated derivation of the adjoint of
      high-level transient finite element programs. SIAM J. Sci. Comput. 35(4), C369-C393.
      https://doi.org/10.1137/120873558
    """
    h = float(h0)
    if not h > 0.0:
        raise ValueError(f"h0: the largest Taylor step must be > 0, got {h0}")
    if n < _MIN_LEVELS:
        raise ValueError(f"n: a slope fit needs at least {_MIN_LEVELS} steps, got {n}")
    return tuple(h * 0.5**k for k in range(n))


def _remainders(
    j: Callable[[Float[Array, " n"]], Scalar],
    x0: Float[Array, " n"],
    d: Float[Array, " n"],
    dj: float,
    hs: tuple[float, ...],
    j0: float,
) -> TaylorRecord:
    """Build the record from a precomputed ``J(x0)`` (one evaluation of ``J`` per step)."""
    r0: list[float] = []
    r1: list[float] = []
    for h in hs:
        diff = float(j(x0 + h * d)) - j0
        r0.append(abs(diff))
        r1.append(abs(diff - h * dj))
    first = hs[0] * abs(dj)
    start_ratio = first / r1[0] if r1[0] > 0.0 else math.inf
    return TaylorRecord(hs=hs, j0=j0, dj=dj, r0=tuple(r0), r1=tuple(r1), start_ratio=start_ratio)


def taylor_remainders(
    j: Callable[[Float[Array, " n"]], Scalar],
    x0: Float[Array, " n"],
    d: Float[Array, " n"],
    dj: float | int,
    hs: tuple[float, ...],
) -> TaylorRecord:
    r"""Evaluate the zeroth- and first-order Taylor remainders of ``j`` at ``x0`` along ``d``.

    Parameters
    ----------
    j : callable
        Scalar map of a real vector (pass a jitted map; this function runs eagerly).
    x0 : Float[Array, " n"]
        Base point.
    d : Float[Array, " n"]
        Direction.
    dj : float or int
        Directional derivative under test (for example ``vdot(grad J(x0), d)``).
    hs : tuple of float
        Steps, largest first (``step_sequence``).

    Returns
    -------
    TaylorRecord
        ``J(x0)``, the remainders as Python floats and ``start_ratio = hs[0] |dj| / r1(hs[0])``.

    Raises
    ------
    ValueError
        If ``hs`` is empty.

    Notes
    -----
    .. math::

        r_0(h) = |J(x_0 + h d) - J(x_0)| = O(h), \qquad r_1(h) = |J(x_0 + h d) - J(x_0) - h\, dJ| = O(h^2)

    if and only if ``dj`` is the directional derivative :math:`\nabla J(x_0) \cdot d` (Taylor's theorem). ``J`` is
    evaluated once at ``x0`` and once per step, in the dtype of ``x0`` and ``d``; differences are formed in Python
    float64.

    References
    ----------
    - Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013). Automated derivation of the adjoint of
      high-level transient finite element programs. SIAM J. Sci. Comput. 35(4), C369-C393.
      https://doi.org/10.1137/120873558
    """
    if len(hs) == 0:
        raise ValueError("hs: need at least one Taylor step, got an empty tuple")
    steps = tuple(float(h) for h in hs)
    return _remainders(j, x0, d, float(dj), steps, float(j(x0)))


def select_h0(
    j: Callable[[Float[Array, " n"]], Scalar],
    x0: Float[Array, " n"],
    d: Float[Array, " n"],
    dj: float | int,
    ladder: tuple[float, ...] = H0_LADDER,
    min_ratio: float | int = MIN_STEP_RATIO,
) -> float:
    r"""Return the first ladder step meeting the Taylor start condition ``h0 |dJ| / r1(h0) >= min_ratio``.

    Parameters
    ----------
    j : callable
        Scalar map of a real vector (jitted for speed).
    x0 : Float[Array, " n"]
        Base point.
    d : Float[Array, " n"]
        Direction.
    dj : float or int
        Directional derivative under test.
    ladder : tuple of float, optional
        Candidate steps in the pre-registered order (default ``H0_LADDER``).
    min_ratio : float or int, optional
        Start threshold, ``> 0`` (default ``MIN_STEP_RATIO = 10``).

    Returns
    -------
    float
        The first rung ``h`` with ``h |dj| / r1(h) >= min_ratio``.

    Raises
    ------
    ValueError
        If ``ladder`` is empty, ``min_ratio <= 0``, or no rung is admissible (the message lists the measured
        ratios).

    Notes
    -----
    The condition :math:`h_0 |dJ| / r_1(h_0) \ge 10` says the linear term dominates the second-order remainder at
    the start, so the first-order remainder decays as :math:`h^2` from the first step (Phase 06 amendment 9). The
    first admissible rung is taken, not the smallest, so the five remainders stay above the round-off floor
    (docs/decisions/adjoint.md decision 2). ``J(x0)`` is evaluated once and the ladder stops at the first admissible
    rung.

    References
    ----------
    - Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013). Automated derivation of the adjoint of
      high-level transient finite element programs. SIAM J. Sci. Comput. 35(4), C369-C393.
      https://doi.org/10.1137/120873558
    """
    if len(ladder) == 0:
        raise ValueError("ladder: need at least one candidate step, got an empty tuple")
    threshold = float(min_ratio)
    if not threshold > 0.0:
        raise ValueError(f"min_ratio: the start threshold must be > 0, got {min_ratio}")
    dj_f = float(dj)
    j0 = float(j(x0))
    ratios: list[float] = []
    for h in ladder:
        ratio = _remainders(j, x0, d, dj_f, (float(h),), j0).start_ratio
        ratios.append(ratio)
        if ratio >= threshold:
            return float(h)
    measured = ", ".join(f"{float(h):g}: {r:.4g}" for h, r in zip(ladder, ratios, strict=True))
    raise ValueError(f"no admissible h0: h0 |dJ| / r1(h0) >= {threshold:g} fails on every rung; ratios {measured}")


def dot_product_defect(
    f: Callable[[Float[Array, " n"]], Float[Array, " m"]],
    x0: Float[Array, " n"],
    v: Float[Array, " n"],
    w: Float[Array, " m"],
) -> DotProductRecord:
    r"""Return both sides of the adjoint identity ``<w, J v> = <J^T w, v>`` of ``f`` at ``x0``.

    Parameters
    ----------
    f : callable
        Map between real vectors.
    x0 : Float[Array, " n"]
        Linearization point.
    v : Float[Array, " n"]
        Tangent direction.
    w : Float[Array, " m"]
        Cotangent, of the shape of ``f(x0)``.

    Returns
    -------
    DotProductRecord
        ``lhs = <w, J v>``, ``rhs = <J^T w, v>`` and the summed term magnitude ``scale`` (Python floats).

    Notes
    -----
    ``J v`` is ``jax.jvp(f, (x0,), (v,))`` and ``J^T w`` is ``jax.vjp(f, x0)[1](w)``, each under ``jax.jit``, so the
    tangent and the adjoint models are the ones a caller differentiates with. For a consistent pair

    .. math:: \langle w, J v \rangle - \langle J^{T} w, v \rangle = 0

    in exact arithmetic; the round-off scale is
    :math:`\sum_i |w_i (Jv)_i| + \sum_i |(J^T w)_i v_i|` (Higham 2002, the summation bound). The inner products
    are formed in the dtype of the inputs.

    References
    ----------
    - Griewank, A. and Walther, A. (2008). Evaluating Derivatives: Principles and Techniques of Algorithmic
      Differentiation, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898717761
    """

    def tangent(x: Float[Array, " n"], t: Float[Array, " n"]) -> Float[Array, " m"]:
        return jax.jvp(f, (x,), (t,))[1]

    def adjoint(x: Float[Array, " n"], c: Float[Array, " m"]) -> Float[Array, " n"]:
        return jax.vjp(f, x)[1](c)[0]

    jv = jax.jit(tangent)(x0, v)
    jtw = jax.jit(adjoint)(x0, w)
    lhs = jnp.vdot(w, jv)
    rhs = jnp.vdot(jtw, v)
    scale = jnp.sum(jnp.abs(w * jv)) + jnp.sum(jnp.abs(jtw * v))
    return DotProductRecord(lhs=float(lhs), rhs=float(rhs), scale=float(scale))


def _is_inexact_leaf(leaf: object) -> bool:
    """Return True for a real or complex floating leaf (JAX or NumPy array, tracer, Python float or complex).

    ``eqx.is_inexact_array_like`` calls ``__jax_array__`` on tracers, which fails under ``jit``; the dtype test is
    the same filter without that call.
    """
    if isinstance(leaf, bool | int):
        return False
    if isinstance(leaf, float | complex):
        return True
    dtype = getattr(leaf, "dtype", None)
    return dtype is not None and bool(jnp.issubdtype(dtype, jnp.inexact))


def case_rollout(
    case: Case, checkpoint_inner: bool
) -> tuple[Callable[[Float[Array, " n"]], Float[Array, " m"]], Float[Array, " n"]]:
    r"""Return the real-view rollout of a registry case and the real view of its initial state.

    Parameters
    ----------
    case : Case
        Runnable configuration (``model``, ``stepper``, ``state0``, ``params``, ``dt``, ``n_steps``).
    checkpoint_inner : bool
        ``True`` for ``vjp_checkpointed``; ``False`` for ``vjp_unrolled`` and ``vjp_implicit``.

    Returns
    -------
    rollout : callable
        :math:`x \mapsto R(\mathrm{integrate}(R^{-1}(x)))`, ``R`` the real view, over ``case.n_steps`` steps.
    x0 : Float[Array, " n"]
        ``flatten_real(dynamic)[0]`` with ``dynamic, static = eqx.partition(case.state0, _is_inexact_leaf)``.

    Raises
    ------
    ValueError
        If ``case.n_steps < 1``.

    Notes
    -----
    Contract section 2.2: ``integrate(model, stepper, unflatten(x), t0 = 0, dt = case.dt, n_snapshots = g,
    recorder = SnapshotRecorder((), n_steps // g), params = case.params, checkpoint_inner)`` with
    :math:`g = \gcd(n_\mathrm{steps}, 4)`, so :math:`g \cdot (n_\mathrm{steps} / g) = n_\mathrm{steps}` steps. The
    rollout is not jitted; callers wrap it in ``jax.jit``. Non-inexact leaves (boolean masks, overflow flags,
    integers) are not differentiable: ``R`` acts on the inexact part only, the initial static part is recombined
    unchanged (``eqx.combine``) and the output is the real view of the final state's inexact part. A state whose
    leaves are all inexact gives the same ``x0`` and rollout as ``flatten_real`` of the whole state.

    References
    ----------
    - Griewank, A. and Walther, A. (2008). Evaluating Derivatives: Principles and Techniques of Algorithmic
      Differentiation, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898717761
    """
    if case.n_steps < 1:
        raise ValueError(f"n_steps: case_rollout needs case.n_steps >= 1, got {case.n_steps}")
    n_snapshots = math.gcd(case.n_steps, _SNAPSHOT_DIVISOR)
    recorder = SnapshotRecorder((), case.n_steps // n_snapshots)
    dynamic0, static0 = eqx.partition(case.state0, _is_inexact_leaf)
    x0, unflatten = flatten_real(dynamic0)

    def rollout(x: Float[Array, " n"]) -> Float[Array, " m"]:
        final, _ = integrate(
            case.model,
            case.stepper,
            eqx.combine(unflatten(x), static0),
            t0=0.0,
            dt=case.dt,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params=case.params,
            checkpoint_inner=checkpoint_inner,
        )
        return flatten_real(eqx.filter(final, _is_inexact_leaf))[0]

    return rollout, x0
