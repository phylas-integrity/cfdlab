"""MeshGraphNet: an encode-process-decode graph network on a fixed graph (Pfaff et al. 2021).

Discretization
    Not a discretization of a differential operator. The graph is given by edge lists ``senders`` and
    ``receivers`` (edge ``k`` points from node ``senders[k]`` to node ``receivers[k]``) with caller-supplied edge
    features. Encoders map node and edge features to latents of size ``width``,
    ``h_i = eps_V(x_i)``, ``g_k = eps_E(e_k)``. Each of ``n_message`` processor blocks applies the residual updates
    ``g_k <- g_k + f_E(g_k, h_{s_k}, h_{r_k})`` and ``h_i <- h_i + f_V(h_i, sum_{k: r_k = i} g_k)`` (sum
    aggregation over the incoming edges by ``jax.ops.segment_sum``, with the edge latents already updated in that
    block), and a decoder gives ``y_i = delta_V(h_i)``. Every function is an ``MLP`` with two hidden layers of
    width ``width``.
Design order
    None (a learned model).
AD modes
    Smooth (``tanh`` or exact GELU) ``jnp`` maps and a linear gather/scatter: ``jvp`` and reverse mode in node
    features, edge features and parameters. Not differentiable in the integer edge lists.
Invariants
    The sum aggregation is symmetric and the edge features are supplied by the caller (relative coordinates,
    never absolute positions), so the model is equivariant under any node relabelling that maps the edge set onto
    itself, and under any reordering of the edge list (equal up to the summation order). After ``n_message``
    blocks the output at node ``i`` depends only on the nodes within ``n_message`` hops (receptive field).
    Shapes: nodes ``(v, f)``, edges ``(e, g)``, output ``(v, out)``; no batch axis (batch by ``jax.vmap``).
    Dtype-generic: the parameters are cast to the input dtype at call (``MLP``), so float32 stays float32.
Limitations
    Fixed graph per call; no mesh-space versus world-space edge sets, no LayerNorm and no feature normalization
    (Pfaff et al. use both; the contract fixes a plain ``MLP``). Edge indices are not range-checked (traced
    values); out-of-range receivers are dropped by ``segment_sum``.

References
----------
- T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez, P. W. Battaglia, Learning mesh-based simulation with graph
  networks, ICLR 2021, doi:10.48550/arXiv.2010.03409.
- P. W. Battaglia et al., Relational inductive biases, deep learning, and graph networks, 2018,
  doi:10.48550/arXiv.1806.01261.
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from cfdlab.ml.layers import MLP

__all__ = ["MeshGraphNet"]


class MeshGraphNet(eqx.Module):
    """Final, plain. Encode-process-decode graph network with residual edge and node updates.

    Parameters
    ----------
    node_in : int
        Node feature size ``f``, ``>= 1``.
    edge_in : int
        Edge feature size ``g``, ``>= 1``.
    width : int
        Latent size and hidden width of every MLP, ``>= 1``.
    n_message : int
        Number of processor (message-passing) blocks, ``>= 1``.
    out : int
        Output size per node, ``>= 1``.
    key : PRNGKeyArray
        Split into ``2 n_message + 3`` keys: node encoder, edge encoder, then ``(f_E, f_V)`` per block, then the
        decoder.
    activation : {"tanh", "gelu"}, optional
        Hidden activation of every MLP (default ``"gelu"``).

    Raises
    ------
    ValueError
        If any of ``node_in``, ``edge_in``, ``width``, ``n_message``, ``out`` is below 1.

    Notes
    -----
    With ``s_k`` and ``r_k`` the sender and receiver of edge ``k``, one processor block is

    ``g_k' = g_k + f_E([g_k, h_{s_k}, h_{r_k}])``, ``h_i' = h_i + f_V([h_i, sum_{k: r_k = i} g_k'])``,

    with MLP sizes ``eps_V: (f, w, w, w)``, ``eps_E: (g, w, w, w)``, ``f_E: (3 w, w, w, w)``,
    ``f_V: (2 w, w, w, w)`` and ``delta_V: (w, w, w, out)``.

    References
    ----------
    - T. Pfaff et al., ICLR 2021, doi:10.48550/arXiv.2010.03409.

    Examples
    --------
    >>> net = MeshGraphNet(1, 1, 4, 1, 1, key=jax.random.key(0))
    >>> s = jnp.asarray([0, 1], dtype=jnp.int32); r = jnp.asarray([1, 0], dtype=jnp.int32)
    >>> net(jnp.ones((2, 1)), s, r, jnp.ones((2, 1))).shape
    (2, 1)
    """

    node_encoder: MLP
    edge_encoder: MLP
    edge_mlps: tuple[MLP, ...]
    node_mlps: tuple[MLP, ...]
    decoder: MLP

    def __init__(
        self,
        node_in: int,
        edge_in: int,
        width: int,
        n_message: int,
        out: int,
        *,
        key: PRNGKeyArray,
        activation: Literal["tanh", "gelu"] = "gelu",
    ) -> None:
        for name, value in (
            ("node_in", node_in),
            ("edge_in", edge_in),
            ("width", width),
            ("n_message", n_message),
            ("out", out),
        ):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        w = width
        keys = jax.random.split(key, 2 * n_message + 3)
        self.node_encoder = MLP((node_in, w, w, w), activation, key=keys[0])
        self.edge_encoder = MLP((edge_in, w, w, w), activation, key=keys[1])
        self.edge_mlps = tuple(MLP((3 * w, w, w, w), activation, key=keys[2 + 2 * b]) for b in range(n_message))
        self.node_mlps = tuple(MLP((2 * w, w, w, w), activation, key=keys[3 + 2 * b]) for b in range(n_message))
        self.decoder = MLP((w, w, w, out), activation, key=keys[2 * n_message + 2])

    def __call__(
        self,
        nodes: Float[Array, "v f"],
        senders: Int[Array, " e"],
        receivers: Int[Array, " e"],
        edges: Float[Array, "e g"],
    ) -> Float[Array, "v out"]:
        """Evaluate the network on one graph.

        Parameters
        ----------
        nodes : Float[Array, "v f"]
            Node features; their dtype sets the computation dtype.
        senders, receivers : Int[Array, " e"]
            Edge endpoints, indices in ``[0, v)``.
        edges : Float[Array, "e g"]
            Edge features (relative quantities for equivariance).

        Returns
        -------
        Float[Array, "v out"]
            Decoded node outputs, same dtype as ``nodes``.
        """
        v = nodes.shape[0]
        h = jax.vmap(self.node_encoder)(nodes)
        g = jax.vmap(self.edge_encoder)(edges.astype(nodes.dtype))
        for edge_mlp, node_mlp in zip(self.edge_mlps, self.node_mlps, strict=True):
            g = g + jax.vmap(edge_mlp)(jnp.concatenate([g, h[senders], h[receivers]], axis=1))
            agg = jax.ops.segment_sum(g, receivers, num_segments=v)
            h = h + jax.vmap(node_mlp)(jnp.concatenate([h, agg], axis=1))
        return jax.vmap(self.decoder)(h)
