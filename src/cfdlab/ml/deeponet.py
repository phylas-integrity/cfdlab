"""Deep operator network (DeepONet): a branch net of sensor values times a trunk net of query points.

Discretization
    The input function ``u`` is represented by its values at ``m`` fixed sensors, ``u = (u(x_1), ..., u(x_m))``.
    The unstacked DeepONet of Lu et al. approximates an operator ``G`` by
    ``G(u)(y) = sum_{k=1}^{p} b_k(u) t_k(y) + b0``, with the branch ``b = MLP(m -> p)`` of the sensor values
    (linear output), the trunk ``t = sigma(MLP(d_y -> p))`` of one query point ``y`` (activated output, Phase 12
    amendment 6) and a scalar bias ``b0``. A call evaluates the trunk at ``q`` query points at once
    (``jax.vmap`` over the rows of ``y``) and returns ``t(Y) b(u) + b0``.
Design order
    Not a discretization of a differential operator; no order in ``h``. The operator universal approximation
    theorem of Chen and Chen guarantees density, not a rate.
Initialization
    ``jax.random.split(key)`` gives the branch and trunk keys; each net is a ``cfdlab.ml.layers.MLP`` (Glorot
    normal weights, zero biases, linear output layer). ``b0 = 0``.
AD modes
    Smooth (``tanh`` or GELU) in ``jnp``: ``jvp`` and reverse mode in ``u``, ``y`` and every parameter.
Invariants
    For a fixed trunk the output is affine in the branch output ``b(u)``; each query point is evaluated
    independently, so ``G(u)(Y)[i] = G(u)(Y[i:i+1])``. No batch axis (batch over functions by ``jax.vmap``).
    Dtype-generic: the parameters are cast to the dtype of ``u`` at call, so float32 inputs give float32 output.
Limitations
    Scalar output (one operator component); fixed sensor locations; unit-tested only (no Phase 12 criterion).
    Parameter initialization uses the default floating dtype.

References
----------
- L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis, Learning nonlinear operators via DeepONet based on the
  universal approximation theorem of operators, Nat. Mach. Intell. 3 (2021) 218-229,
  doi:10.1038/s42256-021-00302-5.
- T. Chen, H. Chen, Universal approximation to nonlinear operators by neural networks with arbitrary activation
  functions and its application to dynamical systems, IEEE Trans. Neural Netw. 6 (1995) 911-917,
  doi:10.1109/72.392253.
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, Scalar

from cfdlab.ml.layers import MLP

__all__ = ["DeepONet"]


class DeepONet(eqx.Module):
    """Final, plain. Unstacked DeepONet ``G(u)(y) = sum_k b_k(u) t_k(y) + b0``.

    Parameters
    ----------
    branch_sizes : tuple[int, ...]
        Branch widths ``(m, h_1, ..., p)``: ``m`` sensors in, latent width ``p`` out (``layers.MLP`` rules).
    trunk_sizes : tuple[int, ...]
        Trunk widths ``(d_y, h_1, ..., p)``: query dimension in, the same latent width ``p`` out.
    activation : {"tanh", "gelu"}
        Hidden activation of both nets.
    key : PRNGKeyArray
        Split into the branch and trunk keys.

    Raises
    ------
    ValueError
        If the branch and trunk latent widths (last sizes) differ, or either size tuple breaks the ``MLP`` rules
        (fewer than two entries, an entry below 1); at call, if ``u`` does not have ``m`` sensor values or the
        rows of ``y`` do not have ``d_y`` entries.

    Notes
    -----
    ``G(u)(y_i) = sum_{k=1}^{p} b_k(u) t_k(y_i) + b0`` for each row ``y_i`` of ``y`` (Lu et al. 2021, eq. 2, with
    the output bias ``b0``), evaluated as the matrix-vector product ``t(Y) b(u)``. The trunk features are
    ``t(y) = sigma(MLP_t(y))``: the hidden activation is also applied to the trunk output layer, as in Lu et al.
    (Phase 12 amendment 6); the branch output ``b(u) = MLP_b(u)`` stays linear.

    References
    ----------
    - L. Lu, P. Jin, G. Pang, Z. Zhang, G. E. Karniadakis, Nat. Mach. Intell. 3 (2021) 218-229,
      doi:10.1038/s42256-021-00302-5.

    Examples
    --------
    >>> net = DeepONet((8, 16, 4), (1, 16, 4), "tanh", key=jax.random.key(0))
    >>> net(jnp.zeros(8), jnp.zeros((5, 1))).shape
    (5,)
    """

    branch: MLP
    trunk: MLP
    b0: Float[Array, ""]

    def __init__(
        self,
        branch_sizes: tuple[int, ...],
        trunk_sizes: tuple[int, ...],
        activation: Literal["tanh", "gelu"],
        *,
        key: PRNGKeyArray,
    ) -> None:
        if len(branch_sizes) >= 1 and len(trunk_sizes) >= 1 and branch_sizes[-1] != trunk_sizes[-1]:
            raise ValueError(
                f"branch and trunk latent widths p must agree, got {branch_sizes[-1]} and {trunk_sizes[-1]}"
            )
        kb, kt = jax.random.split(key)
        self.branch = MLP(branch_sizes, activation, key=kb)
        self.trunk = MLP(trunk_sizes, activation, key=kt)
        self.b0 = jnp.zeros(())

    def __call__(self, u: Float[Array, " m"], y: Float[Array, "q d_y"]) -> Float[Array, " q"]:
        """Evaluate ``G(u)`` at the query points ``y``.

        Parameters
        ----------
        u : Float[Array, " m"]
            Input function at the ``m`` sensors; its dtype sets the computation dtype.
        y : Float[Array, "q d_y"]
            ``q`` query points of dimension ``d_y``.

        Returns
        -------
        Float[Array, " q"]
            ``G(u)(y_i)``, same dtype as ``u``.

        Raises
        ------
        ValueError
            If ``len(u) != m`` or ``y.shape[1] != d_y`` (static shapes).
        """
        if u.shape[0] != self.branch.sizes[0]:
            raise ValueError(f"u must hold one value per sensor (m = {self.branch.sizes[0]} sensors), got {u.shape[0]}")
        if y.shape[1] != self.trunk.sizes[0]:
            raise ValueError(f"query points must have d_y = {self.trunk.sizes[0]} entries, got {y.shape[1]}")
        b = self.branch(u)
        z = jax.vmap(self.trunk)(y.astype(u.dtype))
        # Trunk output activated, branch output linear (Lu et al. 2021; Phase 12 amendment 6).
        t = jnp.tanh(z) if self.trunk.activation == "tanh" else jax.nn.gelu(z, approximate=False)
        bias: Scalar = self.b0.astype(u.dtype)
        return t @ b + bias
