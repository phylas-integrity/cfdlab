"""Optimizers for training: Adam over PyTrees and BFGS refinement through Optimistix.

Discretization
    Not a discretization: first-order stochastic optimization (Adam, Kingma and Ba, Algorithm 1) with the
    bias-corrected moment estimates ``m_hat = m / (1 - b1^t)``, ``v_hat = v / (1 - b2^t)``, and quasi-Newton
    refinement (BFGS inverse-Hessian update with a backtracking line search, Nocedal and Wright, Algorithm 6.1)
    delegated to ``optimistix.minimise`` with ``optimistix.BFGS``.
Design order
    Adam has no order (no learning-rate schedule; contract section 2.2 fixes ``(lr, b1, b2, eps) = (1e-3, 0.9,
    0.999, 1e-8)``). BFGS converges superlinearly near a minimizer with a positive definite Hessian.
AD modes
    ``adam_update`` is a smooth elementwise map of ``(grads, params)`` wherever the second moment is positive
    (``jvp`` and reverse through ``jnp``); ``train_adam`` and ``refine_bfgs`` are training drivers, no derivative
    is claimed through them.
Invariants
    Parameters are partitioned with ``eqx.is_inexact_array``: integer arrays, static fields and other non-float
    leaves pass through unchanged and carry ``None`` moments. Dtype-generic: a float32 parameter stays float32.
    ``train_adam`` traces the loss once (one ``lax.scan``, one compile).
Limitations
    No learning-rate schedule, weight decay or gradient clipping (optax is not installed, contract section 12).
    ``refine_bfgs`` returns a Python ``int`` step count, so it runs outside ``jit``; it ravels every inexact leaf
    into one vector (``jax.flatten_util.ravel_pytree``) and keeps a dense inverse Hessian, so it suits small
    parameter counts. It calls Optimistix with ``throw=False``: a solve that reaches ``max_steps`` returns its last
    iterate with ``steps == max_steps``.

References
----------
- D. P. Kingma, J. Ba, Adam: a method for stochastic optimization, ICLR 2015, arXiv:1412.6980,
  doi:10.48550/arXiv.1412.6980.
- J. Nocedal, S. J. Wright, Numerical Optimization, 2nd ed., Springer, 2006, doi:10.1007/978-0-387-40065-5.
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, Int, Scalar

from cfdlab.core.interfaces import PyTree

__all__ = ["AdamState", "adam_init", "adam_update", "refine_bfgs", "train_adam"]


class AdamState(eqx.Module):
    """Final, plain. Adam moment estimates and step count.

    Parameters
    ----------
    m : PyTree
        First-moment estimate, same structure as the inexact part of the parameters (``None`` elsewhere).
    v : PyTree
        Second-moment estimate, same structure as ``m``.
    count : Int[Array, ""]
        Number of updates taken so far (``t - 1`` in Kingma and Ba's notation before the next step).

    Examples
    --------
    >>> st = adam_init({"w": jnp.zeros(3)})
    >>> int(st.count), st.m["w"].shape
    (0, (3,))
    """

    m: PyTree
    v: PyTree
    count: Int[Array, ""]


def _check_lr(lr: float) -> None:
    if not lr > 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")


def _check_beta(name: str, b: float) -> None:
    if not 0.0 <= b < 1.0:
        raise ValueError(f"{name} must lie in [0, 1), got {b}")


def adam_init(params: PyTree) -> AdamState:
    """Return the Adam state ``m_0 = v_0 = 0``, ``count = 0`` for ``params``.

    Parameters
    ----------
    params : PyTree
        Parameters; only leaves with ``eqx.is_inexact_array`` get moments, every other leaf maps to ``None``.

    Returns
    -------
    AdamState
        Zero moments in the dtype of each leaf and an integer zero count.

    Examples
    --------
    >>> int(adam_init({"w": jnp.ones(2)}).count)
    0
    """
    diff = eqx.filter(params, eqx.is_inexact_array)
    zeros = jax.tree.map(jnp.zeros_like, diff)
    return AdamState(m=zeros, v=zeros, count=jnp.zeros((), jnp.int32))


def adam_update(
    grads: PyTree,
    state: AdamState,
    params: PyTree,
    *,
    lr: float | int = 1e-3,
    b1: float | int = 0.9,
    b2: float | int = 0.999,
    eps: float | int = 1e-8,
) -> tuple[PyTree, AdamState]:
    """Take one bias-corrected Adam step (Kingma and Ba, Algorithm 1).

    Parameters
    ----------
    grads : PyTree
        Gradient of the loss with the structure of ``params`` (non-inexact leaves are ignored, ``None`` allowed).
    state : AdamState
        Moments and step count from ``adam_init`` or a previous update.
    params : PyTree
        Current parameters.
    lr, b1, b2, eps : float or int, keyword-only
        Step size ``alpha``, moment decay rates ``beta_1``, ``beta_2`` and the denominator offset ``epsilon``.

    Returns
    -------
    tuple of (PyTree, AdamState)
        Updated parameters (non-inexact leaves unchanged) and the new state with ``count + 1``.

    Raises
    ------
    ValueError
        If ``lr <= 0`` or ``b1`` or ``b2`` lies outside ``[0, 1)``.

    Notes
    -----
    With ``t = count + 1``: ``m <- b1 m + (1 - b1) g``, ``v <- b2 v + (1 - b2) g^2`` and
    ``p <- p - lr (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)``. The bias corrections are evaluated in the
    dtype of each leaf.

    Examples
    --------
    >>> p, st = adam_update({"w": jnp.asarray([2.0])}, adam_init({"w": jnp.zeros(1)}), {"w": jnp.zeros(1)})
    >>> bool(p["w"][0] < 0.0), int(st.count)
    (True, 1)
    """
    lr_f, b1_f, b2_f, eps_f = float(lr), float(b1), float(b2), float(eps)
    _check_lr(lr_f)
    _check_beta("b1", b1_f)
    _check_beta("b2", b2_f)
    diff, static = eqx.partition(params, eqx.is_inexact_array)
    diff = jax.tree.map(jnp.asarray, diff)  # NumPy leaves (e.g. from check_grads) become jax arrays
    g = eqx.filter(grads, eqx.is_inexact_array)
    t = state.count + 1
    m = jax.tree.map(lambda mi, gi: b1_f * mi + (1.0 - b1_f) * gi, state.m, g)
    v = jax.tree.map(lambda vi, gi: b2_f * vi + (1.0 - b2_f) * gi * gi, state.v, g)

    def step(pi: Array, mi: Array, vi: Array) -> Array:
        tt = t.astype(pi.dtype)
        m_hat = mi / (1.0 - jnp.asarray(b1_f, pi.dtype) ** tt)
        v_hat = vi / (1.0 - jnp.asarray(b2_f, pi.dtype) ** tt)
        return pi - lr_f * (m_hat / (jnp.sqrt(v_hat) + eps_f))

    new_diff = jax.tree.map(step, diff, m, v)
    return eqx.combine(new_diff, static), AdamState(m=m, v=v, count=t)


def train_adam(
    loss: Callable[[PyTree], Scalar], params: PyTree, n_steps: int, *, lr: float | int = 1e-3
) -> tuple[PyTree, Float[Array, " n_steps"]]:
    """Run ``n_steps`` Adam steps on ``loss`` inside one ``lax.scan``.

    Parameters
    ----------
    loss : callable
        Scalar loss of the parameters; differentiated with ``eqx.filter_value_and_grad``.
    params : PyTree
        Initial parameters (non-inexact leaves are held fixed).
    n_steps : int
        Number of updates.
    lr : float or int, keyword-only
        Adam step size; ``b1, b2, eps`` take the contract defaults.

    Returns
    -------
    tuple of (PyTree, Array of shape ``(n_steps,)``)
        Trained parameters and the loss evaluated before each update.

    Raises
    ------
    ValueError
        If ``n_steps < 1`` or ``lr <= 0``.

    Notes
    -----
    The loss is traced once: the scan body is compiled a single time for all steps.

    Examples
    --------
    >>> p, hist = train_adam(lambda q: jnp.sum(q["w"] ** 2), {"w": jnp.ones(2)}, 5, lr=0.1)
    >>> hist.shape, bool(hist[-1] < hist[0])
    ((5,), True)
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    lr_f = float(lr)
    _check_lr(lr_f)
    diff0, static = eqx.partition(params, eqx.is_inexact_array)

    def body(carry: tuple[PyTree, AdamState], _: None) -> tuple[tuple[PyTree, AdamState], Scalar]:
        diff, st = carry
        p = eqx.combine(diff, static)
        val, grads = eqx.filter_value_and_grad(loss)(p)
        new_p, new_st = adam_update(grads, st, p, lr=lr_f)
        return (eqx.filter(new_p, eqx.is_inexact_array), new_st), val

    (diff_n, _), losses = jax.lax.scan(body, (diff0, adam_init(params)), None, length=n_steps)
    return eqx.combine(diff_n, static), losses


def refine_bfgs(
    loss: Callable[[PyTree], Scalar],
    params: PyTree,
    *,
    max_steps: int,
    rtol: float | int = 1e-10,
    atol: float | int = 1e-10,
) -> tuple[PyTree, int]:
    """Refine ``params`` with BFGS (``optimistix.minimise``) on the raveled inexact leaves.

    Parameters
    ----------
    loss : callable
        Scalar loss of the parameters.
    params : PyTree
        Starting point (non-inexact leaves are held fixed).
    max_steps : int, keyword-only
        Step cap; the solve does not raise when it is reached (``throw=False``).
    rtol, atol : float or int, keyword-only
        Optimistix Cauchy termination tolerances (step and loss change).

    Returns
    -------
    tuple of (PyTree, int)
        Refined parameters and the number of BFGS steps taken.

    Raises
    ------
    ValueError
        If ``max_steps < 1``.

    Notes
    -----
    Optimistix stops when ``|y_k - y_{k-1}| < atol + rtol |y_k|`` and ``|f_k - f_{k-1}| < atol + rtol |f_{k-1}|``
    in the max norm; the inverse Hessian follows the BFGS update (Nocedal and Wright, eq. 6.17).

    Examples
    --------
    >>> p, n = refine_bfgs(lambda q: jnp.sum((q["w"] - 1.0) ** 2), {"w": jnp.zeros(2)}, max_steps=50)
    >>> bool(jnp.all(jnp.abs(p["w"] - 1.0) < 1e-6)), n < 50
    (True, True)
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    diff, static = eqx.partition(params, eqx.is_inexact_array)
    flat, unravel = ravel_pytree(diff)

    def fn(y: Float[Array, " d"], args: Any) -> Scalar:
        del args
        return loss(eqx.combine(unravel(y), static))

    sol = optx.minimise(fn, optx.BFGS(rtol=float(rtol), atol=float(atol)), flat, max_steps=max_steps, throw=False)
    return eqx.combine(unravel(sol.value), static), int(sol.stats["num_steps"])
