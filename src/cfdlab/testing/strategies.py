"""Hypothesis strategies shared by tests (KICKOFF Appendix C8).

Every strategy draws float64 NumPy arrays and states its constraints in its docstring;
``tests/unit/testing/test_strategies.py`` checks each constraint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import strategies as st
from numpy.typing import NDArray

__all__ = [
    "admissible_euler_states",
    "admissible_gas_states",
    "gas_face_triples",
    "gas_riemann_problems",
    "min_spacing",
    "particle_configurations",
    "periodic_step_fields",
    "riemann_problems",
    "smooth_periodic_fields",
    "spd_matrices",
]

F64 = NDArray[np.float64]
# `.map` callbacks take Any: the jaxtyping/beartype hook spot-checks list[...] arguments by
# sampling with the global `random` module, which Hypothesis forbids inside strategies.
_COEF = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False, width=64)


def smooth_periodic_fields(n: int, ncomp: int, max_mode: int) -> st.SearchStrategy[F64]:
    """Random low-mode Fourier sums on ``n`` uniform points of ``[0, 2 pi)``.

    Each component is ``sum_{k=0}^{max_mode} a_k cos(k x) + b_k sin(k x)`` with
    coefficients in ``[-1, 1]``; the result has shape ``(n, ncomp)`` and no Fourier
    content above ``max_mode``.

    Parameters
    ----------
    n : int
        Number of grid points.
    ncomp : int
        Number of components.
    max_mode : int
        Highest wavenumber; must satisfy ``0 <= max_mode < n / 2``.

    Returns
    -------
    SearchStrategy
        Arrays of shape ``(n, ncomp)``.

    Raises
    ------
    ValueError
        If ``max_mode`` is not resolvable on ``n`` points or ``ncomp < 1``.
    """
    if not 0 <= max_mode < n / 2:
        raise ValueError(f"max_mode={max_mode} must satisfy 0 <= max_mode < n/2 = {n / 2}")
    if ncomp < 1:
        raise ValueError(f"ncomp={ncomp} must be >= 1")
    x = 2.0 * np.pi * np.arange(n) / n
    k = np.arange(max_mode + 1)
    basis_c, basis_s = np.cos(np.outer(x, k)), np.sin(np.outer(x, k))
    size = 2 * (max_mode + 1) * ncomp

    def build(coefs: Any) -> F64:
        c = np.asarray(coefs, np.float64).reshape(2, max_mode + 1, ncomp)
        return np.asarray(basis_c @ c[0] + basis_s @ c[1], np.float64)

    return st.lists(_COEF, min_size=size, max_size=size).map(build)


def admissible_euler_states(gamma: float = 1.4) -> st.SearchStrategy[F64]:
    """Primitive 1D Euler states ``[rho, u, p]`` with ``rho > 0`` and ``p > 0``.

    Ranges: ``rho`` and ``p`` in ``[1e-2, 1e2]``, ``u`` in ``[-10, 10]``.

    Parameters
    ----------
    gamma : float, optional
        Ratio of specific heats; must exceed 1 (it bounds nothing here but is validated
        so callers cannot build inadmissible gases).

    Returns
    -------
    SearchStrategy
        Arrays of shape ``(3,)``.

    Raises
    ------
    ValueError
        If ``gamma <= 1``.
    """
    if not gamma > 1.0:
        raise ValueError(f"gamma={gamma} must be > 1")
    pos = st.floats(min_value=1e-2, max_value=1e2, allow_nan=False, width=64)
    vel = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, width=64)
    return st.tuples(pos, vel, pos).map(lambda t: np.asarray(t, np.float64))


def riemann_problems(gamma: float = 1.4) -> st.SearchStrategy[tuple[F64, F64]]:
    """Pairs ``(left, right)`` of admissible primitive Euler states.

    Parameters
    ----------
    gamma : float, optional
        Ratio of specific heats, passed to ``admissible_euler_states``.

    Returns
    -------
    SearchStrategy
        Tuples of two arrays of shape ``(3,)``.
    """
    s = admissible_euler_states(gamma)
    return st.tuples(s, s)


def periodic_step_fields(n: int, max_steps: int) -> st.SearchStrategy[F64]:
    """Piecewise-constant periodic data on ``n`` cells with 1 to ``max_steps`` jumps at interior faces.

    ``k`` distinct cut faces are drawn in ``1..n-1`` (``1 <= k <= max_steps``); the ``k + 1`` pieces
    take levels on the lattice ``j / 1000``, ``j`` in ``[-1000, 1000]`` (no subnormal values), and
    adjacent pieces always differ, so ``u_{i+1} != u_i`` at exactly the ``k`` cut faces. The periodic
    wrap face (between cells ``n - 1`` and ``0``) is a further jump when the first and last levels
    differ. Used as initial data of the TVD tests (contract P03-C03).

    Parameters
    ----------
    n : int
        Number of cells, ``>= 2``.
    max_steps : int
        Largest number of interior jumps, ``1 <= max_steps <= n - 1``.

    Returns
    -------
    SearchStrategy
        Arrays of shape ``(n, 1)`` (one conserved component) with values in ``[-1, 1]``.

    Raises
    ------
    ValueError
        If ``n < 2`` or ``max_steps`` is out of range.
    """
    if n < 2:
        raise ValueError(f"n={n} must be >= 2")
    if not 1 <= max_steps <= n - 1:
        raise ValueError(f"max_steps={max_steps} must satisfy 1 <= max_steps <= n - 1 = {n - 1}")
    cuts = st.lists(st.integers(1, n - 1), min_size=1, max_size=max_steps, unique=True)
    levels = st.lists(st.integers(-1000, 1000), min_size=max_steps + 1, max_size=max_steps + 1)

    def build(args: Any) -> F64:
        faces = sorted(int(c) for c in args[0])
        lev = [int(v) for v in args[1][: len(faces) + 1]]
        for i in range(1, len(lev)):
            if lev[i] == lev[i - 1]:  # force a real jump at every cut, staying inside [-1000, 1000]
                lev[i] = lev[i - 1] + 1 if lev[i - 1] < 1000 else lev[i - 1] - 1
        u = np.empty(n, np.float64)
        bounds = [0, *faces, n]
        for i, v in enumerate(lev):
            u[bounds[i] : bounds[i + 1]] = v / 1000.0
        return u[:, None]

    return st.tuples(cuts, levels).map(build)


def spd_matrices(n: int, max_cond: float = 1e3) -> st.SearchStrategy[F64]:
    """Symmetric positive definite ``n x n`` matrices with condition number <= ``max_cond``.

    Built as ``Q diag(lam) Q^T`` with ``Q`` from the QR factorization of a random matrix
    and eigenvalues ``lam`` in ``[1, max_cond]``, then symmetrized exactly.

    Parameters
    ----------
    n : int
        Matrix size, >= 1.
    max_cond : float, optional
        Upper bound on the 2-norm condition number, >= 1.

    Returns
    -------
    SearchStrategy
        Arrays of shape ``(n, n)``.

    Raises
    ------
    ValueError
        If ``n < 1`` or ``max_cond < 1``.
    """
    if n < 1 or max_cond < 1.0:
        raise ValueError(f"need n >= 1 and max_cond >= 1, got n={n}, max_cond={max_cond}")
    lam = st.lists(st.floats(min_value=1.0, max_value=max_cond, width=64), min_size=n, max_size=n)
    entries = st.lists(_COEF, min_size=n * n, max_size=n * n)

    def build(args: Any) -> F64:
        ev, m = np.asarray(args[0], np.float64), np.asarray(args[1], np.float64).reshape(n, n)
        q, _ = np.linalg.qr(m + 3.0 * np.eye(n))
        a = (q * ev) @ q.T
        return np.asarray(0.5 * (a + a.T), np.float64)

    return st.tuples(lam, entries).map(build)


def _particles(cap: int, ndim: int, box: float) -> st.SearchStrategy[tuple[F64, NDArray[np.bool_]]]:
    # No st.composite: the jaxtyping/beartype hook cannot check hypothesis' DrawFn protocol.
    m = int(np.ceil(cap ** (1.0 / ndim) - 1e-12))
    h = box / m
    cells = np.stack(np.meshgrid(*[np.arange(m)] * ndim, indexing="ij"), axis=-1).reshape(-1, ndim)[:cap]
    jit = st.lists(st.floats(min_value=-0.25, max_value=0.25, width=64), min_size=cap * ndim, max_size=cap * ndim)
    act = st.lists(st.booleans(), min_size=cap, max_size=cap)

    def build(args: Any) -> tuple[F64, NDArray[np.bool_]]:
        pos = (cells + 0.5 + np.asarray(args[0], np.float64).reshape(cap, ndim)) * h
        return np.asarray(pos, np.float64), np.asarray(args[1], np.bool_)

    return st.tuples(jit, act).map(build)


def particle_configurations(cap: int, ndim: int, box: float = 1.0) -> st.SearchStrategy[tuple[F64, NDArray[np.bool_]]]:
    """Particle positions in ``[0, box]^ndim`` with a minimum spacing, plus an active mask.

    Particles sit on a jittered lattice of spacing ``h = box / ceil(cap**(1/ndim))`` with
    jitter at most ``h / 4`` per coordinate, so any two particles are at least ``h / 2``
    apart (see ``min_spacing``).

    Parameters
    ----------
    cap : int
        Container capacity, >= 1.
    ndim : int
        Spatial dimension, 1 to 3.
    box : float, optional
        Box edge length, > 0.

    Returns
    -------
    SearchStrategy
        Tuples ``(positions of shape (cap, ndim), active of shape (cap,))``.

    Raises
    ------
    ValueError
        If an argument is out of range.
    """
    if cap < 1 or ndim not in (1, 2, 3) or not box > 0:
        raise ValueError(f"need cap >= 1, ndim in 1..3, box > 0; got {cap}, {ndim}, {box}")
    return _particles(cap, ndim, box)


def min_spacing(cap: int, ndim: int, box: float = 1.0) -> float:
    """Return the guaranteed minimum pairwise distance of ``particle_configurations``.

    Parameters
    ----------
    cap, ndim, box
        As in ``particle_configurations``.

    Returns
    -------
    float
        ``h / 2`` with ``h = box / ceil(cap**(1/ndim))``.
    """
    m = int(np.ceil(cap ** (1.0 / ndim) - 1e-12))
    return 0.5 * box / m


def _check_gas(ndim: int, gamma: float) -> None:
    if ndim not in (1, 2, 3):
        raise ValueError(f"ndim={ndim} must be 1, 2 or 3")
    if not gamma > 1.0:
        raise ValueError(f"gamma={gamma} must be > 1")


def _floor(x: Any) -> float:
    """Map ``|x| < 1e-150`` to exactly 0.0 so products of drawn floats stay normal (Phase 04 amendment 9)."""
    return 0.0 if abs(x) < 1e-150 else float(x)


def admissible_gas_states(ndim: int, gamma: float = 1.4) -> st.SearchStrategy[F64]:
    """Primitive ideal-gas states ``[rho, v_1, ..., v_ndim, p]`` with ``rho > 0`` and ``p > 0``.

    Ranges (the Phase 0 ranges of ``admissible_euler_states``): ``rho`` and ``p`` in ``[1e-2, 1e2]``,
    every ``v_d`` in ``[-10, 10]``. No float is subnormal (``allow_subnormal=False``, Phase 04 amendment 6):
    XLA on CPU flushes subnormals to zero, so a subnormal draw is not the value the compiled program sees.
    Velocities with ``|v_d| < 1e-150`` are mapped to exactly 0 (amendment 9), so the derived ``rho v_d >= 1e-152``
    and ``rho |v|^2 >= 1e-302`` are normal too.

    Parameters
    ----------
    ndim : int
        Number of space dimensions, 1, 2 or 3.
    gamma : float, optional
        Ratio of specific heats; must exceed 1 (validated so callers cannot build inadmissible gases).

    Returns
    -------
    SearchStrategy
        Arrays of shape ``(ndim + 2,)``.

    Raises
    ------
    ValueError
        If ``ndim`` is not 1, 2 or 3 or ``gamma <= 1``.
    """
    _check_gas(ndim, gamma)
    pos = st.floats(min_value=1e-2, max_value=1e2, allow_nan=False, allow_subnormal=False, width=64)
    vel = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_subnormal=False, width=64).map(_floor)
    return st.tuples(pos, *([vel] * ndim), pos).map(lambda t: np.asarray(t, np.float64))


def gas_riemann_problems(ndim: int, gamma: float = 1.4) -> st.SearchStrategy[tuple[F64, F64]]:
    """Pairs ``(left, right)`` of admissible primitive ideal-gas states.

    Parameters
    ----------
    ndim : int
        Number of space dimensions, 1, 2 or 3.
    gamma : float, optional
        Ratio of specific heats, passed to ``admissible_gas_states``.

    Returns
    -------
    SearchStrategy
        Tuples of two arrays of shape ``(ndim + 2,)``.

    Raises
    ------
    ValueError
        If ``ndim`` is not 1, 2 or 3 or ``gamma <= 1``.
    """
    s = admissible_gas_states(ndim, gamma)
    return st.tuples(s, s)


def gas_face_triples(ndim: int, gamma: float = 1.4) -> st.SearchStrategy[tuple[F64, F64, F64]]:
    """Triples ``(u_bar, u_minus, u_plus)`` of conserved ideal-gas vectors ``[rho, m_1, ..., m_ndim, E]``.

    ``u_bar`` is the conserved image (``m = rho v``, ``E = p/(gamma - 1) + rho |v|^2 / 2``) of an
    ``admissible_gas_states`` draw; the face values are ``u_bar - s`` and ``u_bar + s`` with an arbitrary
    offset ``s_c = a_c (|u_bar_c| + u_bar_0)``, ``a_c`` in ``[-2, 2]``, so ``(u_minus + u_plus)/2 = u_bar``
    to round-off while either face may have negative density or pressure (input of the Zhang-Shu
    positivity limiter, contract docs/design/phase-04.md section 7). Offsets with ``|a_c| < 1e-150`` are mapped
    to exactly 0 and no draw is subnormal (Phase 04 amendments 6 and 9).

    Parameters
    ----------
    ndim : int
        Number of space dimensions, 1, 2 or 3.
    gamma : float, optional
        Ratio of specific heats, ``> 1``.

    Returns
    -------
    SearchStrategy
        Tuples of three arrays of shape ``(ndim + 2,)``.

    Raises
    ------
    ValueError
        If ``ndim`` is not 1, 2 or 3 or ``gamma <= 1``.

    References
    ----------
    - Zhang, X. and Shu, C.-W. (2010). On positivity-preserving high order discontinuous Galerkin schemes
      for compressible Euler equations on rectangular meshes. doi:10.1016/j.jcp.2010.08.016
    """
    _check_gas(ndim, gamma)
    offs = st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_subnormal=False, width=64).map(_floor)
    ncomp = ndim + 2

    def build(t: Any) -> tuple[F64, F64, F64]:
        w = np.asarray(t[0], np.float64)
        a = np.asarray(t[1], np.float64)
        rho, v, p = w[0], w[1:-1], w[-1]
        e = p / (gamma - 1.0) + 0.5 * rho * float(np.sum(v * v))
        u_bar = np.concatenate([[rho], rho * v, [e]]).astype(np.float64)
        s = a * (np.abs(u_bar) + u_bar[0])
        return u_bar, np.asarray(u_bar - s, np.float64), np.asarray(u_bar + s, np.float64)

    return st.tuples(admissible_gas_states(ndim, gamma), st.tuples(*([offs] * ncomp))).map(build)
