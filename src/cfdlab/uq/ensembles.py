"""Ensembles of time integrations over perturbed initial states or parameters, batched by ``vmap``.

Discretization
    None of its own: every member is ``policy.rollout(model, stepper, s_m, t0 = 0, dt, n_steps, params = p_m)``
    of an ``adjoint.checkpoint`` policy, and ``ensemble_rollout`` is one ``eqx.filter_vmap`` of that member map
    over the leading axis of the initial states (and of the parameters when ``batch_params``). Initial-state
    ensembles are multiplicative perturbations ``s_m = s_0 (1 + scale xi_m)`` with ``xi_m ~ N(0, I)`` drawn from
    an explicit PRNG key.
Design order
    Not applicable: ``vmap`` is a program transformation, so each member has the accuracy of the single rollout.
AD modes
    Those of the policy (``jvp`` for all three, ``vjp_unrolled`` for ``Unrolled``, ``vjp_checkpointed`` for
    ``TwoLevel`` and ``Recursive``): ``vmap`` commutes with ``jvp`` and ``vjp``. ``perturbed_states`` is linear
    in ``state0`` at a fixed key.
Invariants
    Members are independent (member ``m`` of the output depends only on member ``m`` of the inputs); each member
    equals the single-member rollout up to round-off (bitwise equality between separately compiled programs is
    not claimed, Phase 04 R7); one compiled program serves the whole ensemble; leaf dtypes are kept.
Limitations
    Fixed step size and step count shared by all members; the whole ensemble is held in memory at once
    (memory grows like ``M`` times one rollout); perturbations are multiplicative, so a zero entry of
    ``state0`` is never perturbed; integer or boolean state leaves are rejected.

References
----------
- M. Leutbecher, T. N. Palmer, Ensemble forecasting, J. Comput. Phys. 227 (7), 3515-3539, 2008,
  doi:10.1016/j.jcp.2007.02.014.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray, PyTree

from cfdlab.adjoint.checkpoint import AbstractCheckpointPolicy
from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params

__all__ = ["ensemble_rollout", "perturbed_states"]


def perturbed_states(key: PRNGKeyArray, state0: PyTree, n_members: int, scale: float | int) -> PyTree:
    r"""Return ``n_members`` multiplicatively perturbed copies of ``state0`` stacked on a new leading axis.

    Parameters
    ----------
    key : PRNGKeyArray
        Explicit PRNG key; ``jax.random.split(key, n_leaves)`` gives one key per leaf in ``jax.tree.leaves``
        order.
    state0 : PyTree
        Unperturbed state with inexact (real or complex) array leaves.
    n_members : int
        Ensemble size ``M >= 1`` (static).
    scale : float or int
        Relative perturbation amplitude (static, coerced with ``float``).

    Returns
    -------
    PyTree
        Same structure as ``state0``; each leaf has shape ``(M, *leaf.shape)`` and the leaf's dtype.

    Raises
    ------
    ValueError
        If ``n_members < 1`` or a leaf of ``state0`` is not inexact.

    Notes
    -----
    Leaf ``i`` of member ``m`` is

    .. math:: s_{i,m} = s_{0,i} \odot (1 + \sigma \xi_{i,m}), \qquad \xi_{i,m} \sim N(0, I),

    with ``xi`` real (``jax.random.normal`` in the real dtype of the leaf), so a complex leaf is scaled by a
    real factor. ``scale = 0`` gives exact copies; for ``scale > 0`` no member equals ``state0`` where ``state0``
    is nonzero (almost surely).
    """
    if n_members < 1:
        raise ValueError(f"n_members must be >= 1, got {n_members}")
    sigma = float(scale)
    leaves, treedef = jax.tree.flatten(state0)
    for leaf in leaves:
        if not jnp.issubdtype(jnp.result_type(leaf), jnp.inexact):
            raise ValueError(f"state0 leaves must be inexact (real or complex), got dtype {jnp.result_type(leaf)}")
    keys = jax.random.split(key, len(leaves))
    out: list[Any] = []
    for i, leaf in enumerate(leaves):
        a = jnp.asarray(leaf)
        real_dtype = jnp.finfo(a.dtype).dtype
        xi = jax.random.normal(keys[i], (n_members, *a.shape), real_dtype)
        out.append(a * (1.0 + sigma * xi))
    return jax.tree.unflatten(treedef, out)


def _leading_length(tree: PyTree, name: str) -> int | None:
    """Return the common leading length of the array leaves of ``tree`` (None if it has none)."""
    lengths: set[int] = set()
    for leaf in jax.tree.leaves(tree):
        if not eqx.is_array(leaf):
            continue
        if jnp.ndim(leaf) < 1:
            raise ValueError(f"{name} leaves need a leading ensemble axis, got a leaf of shape {jnp.shape(leaf)}")
        lengths.add(int(jnp.shape(leaf)[0]))
    if len(lengths) > 1:
        raise ValueError(f"{name} leaves have different leading lengths {sorted(lengths)}")
    return lengths.pop() if lengths else None


def ensemble_rollout(
    policy: AbstractCheckpointPolicy,
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    states0: PyTree,
    params: Params,
    *,
    dt: float | int,
    n_steps: int,
    batch_params: bool = False,
) -> PyTree:
    r"""Return the final states of an ensemble of rollouts, one per entry of the leading axis of ``states0``.

    Parameters
    ----------
    policy : AbstractCheckpointPolicy
        Checkpoint policy of every member (it fixes the reverse-mode memory, not the values).
    model : AbstractModel
        Semi-discrete model shared by all members.
    stepper : AbstractTimeStepper
        Time integrator shared by all members.
    states0 : PyTree
        Initial states, every array leaf with the same leading length ``M >= 1`` (e.g. from
        ``perturbed_states``).
    params : PyTree
        Physical parameters: shared by all members, or batched on the leading axis when ``batch_params``.
    dt : float or int
        Fixed time step (coerced with ``float``).
    n_steps : int
        Number of steps of every member (static).
    batch_params : bool, optional
        If True, every array leaf of ``params`` carries the ensemble axis (length ``M``); default False.

    Returns
    -------
    PyTree
        Final states, same structure as ``states0``, each leaf of shape ``(M, *member_shape)``.

    Raises
    ------
    ValueError
        If a batched leaf has no leading axis, batched leaves have different leading lengths, ``M < 1``, or
        ``n_steps`` does not fit the policy.

    Notes
    -----
    ``eqx.filter_vmap(member, in_axes = (0, 0 if batch_params else None))(states0, params)`` with

    .. math:: \mathrm{member}(s, p) = \mathrm{rollout}(s, t_0 = 0, \Delta t, n, p),

    so under ``jit`` the ensemble is one compiled program and member ``m`` depends only on ``(s_m, p_m)``.
    """
    n_members = _leading_length(states0, "states0")
    if n_members is None or n_members < 1:
        raise ValueError(f"n_members (leading length of states0) must be >= 1, got {n_members}")
    if batch_params:
        n_params = _leading_length(params, "params")
        if n_params is not None and n_params != n_members:
            raise ValueError(f"params leading length {n_params} differs from the states0 leading length {n_members}")
    step = float(dt)

    def member(s: PyTree, p: Params) -> PyTree:
        return policy.rollout(model, stepper, s, t0=0, dt=step, n_steps=n_steps, params=p)

    batched = eqx.filter_vmap(member, in_axes=(0, 0 if batch_params else None))
    return batched(states0, params)
