"""Convolutional autoencoder ROM: periodic 1D convolutions with a dense bottleneck (Lee and Carlberg 2020).

Discretization
    Encoder ``g``: ``h_1 = pool(tanh(C_1 u))`` with ``C_1`` a ``PeriodicConv1d`` from 1 to 8 channels, then
    ``h_2 = pool(tanh(C_2 h_1))`` with ``C_2`` from 8 to 8 channels (kernel 5, circular padding), and the latent
    ``z = A flat(h_2) + a`` with ``flat`` the channel-major ravel of the ``(8, n / 4)`` field. ``pool`` is
    stride-2 average pooling, ``pool(h)[c, i] = (h[c, 2 i] + h[c, 2 i + 1]) / 2``. Decoder ``f`` is the mirror:
    ``h = reshape(tanh(B z + b), (8, n / 4))``, ``h = tanh(D_1 up(h))`` with ``D_1`` from 8 to 8 channels and
    ``u_hat = D_2 up(h)`` with ``D_2`` from 8 to 1 channel, where ``up`` is nearest upsampling,
    ``up(h)[c, i] = h[c, i // 2]``. The model is ``u_hat = f(g(u))``; the dense maps are linear
    (two-entry ``MLP``) and the output layer has no activation.
Design order
    Not a discretization of a differential operator; no order in ``h``. The ROM approximates the solution
    manifold by the image of ``f`` (a nonlinear trial manifold of dimension ``p``) instead of a linear subspace.
AD modes
    Smooth (``tanh``) or linear maps in ``jnp``: ``jvp`` and reverse mode in the input, the latent and all
    parameters.
Invariants
    Shapes: ``encode`` maps ``(n,)`` to ``(p,)`` and ``decode`` maps ``(p,)`` to ``(n,)``, no batch axis (batch by
    ``jax.vmap``). The convolution and pooling stages commute with cyclic shifts by multiples of 4 cells; the
    dense bottleneck does not, so the autoencoder as a whole is not shift equivariant. Dtype-generic: parameters
    are cast to the input dtype at call (inherited from ``cfdlab.ml.layers``).
Limitations
    One spatial dimension, one input channel, fixed architecture (channels ``(1, 8, 8)``, kernel 5, two pooling
    levels), so ``n`` must be divisible by 4. No time-stepping on the manifold (the manifold Galerkin and LSPG
    projections of Lee and Carlberg are not implemented); unit-tested only, no gate criterion.

References
----------
- K. Lee, K. T. Carlberg, Model reduction of dynamical systems on nonlinear manifolds using deep convolutional
  autoencoders, J. Comput. Phys. 404 (2020) 108973, doi:10.1016/j.jcp.2019.108973.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from cfdlab.ml.layers import MLP, PeriodicConv1d

__all__ = ["ConvAutoencoder"]

_CHANNELS = 8
_KERNEL = 5


def _pool(h: Float[Array, "c m"]) -> Float[Array, "c m2"]:
    """Stride-2 average pooling along the grid axis."""
    return 0.5 * (h[:, 0::2] + h[:, 1::2])


def _up(h: Float[Array, "c m"]) -> Float[Array, "c m2"]:
    """Nearest (repeat) upsampling by 2 along the grid axis."""
    return jnp.repeat(h, 2, axis=-1)


class ConvAutoencoder(eqx.Module):
    """Final, plain. Periodic convolutional autoencoder with a dense latent bottleneck of dimension ``p``.

    Parameters
    ----------
    n : int
        Grid size of the state, positive and divisible by 4.
    latent : int
        Latent dimension ``p >= 1``.
    key : PRNGKeyArray
        Split into six keys, in order: encoder convolutions 1 and 2, encoder dense, decoder dense, decoder
        convolutions 1 and 2.

    Raises
    ------
    ValueError
        If ``n < 4`` or ``n`` is not divisible by 4, or ``latent < 1``.

    Notes
    -----
    ``g(u) = A flat(pool(tanh(C_2 pool(tanh(C_1 u))))) + a`` and
    ``f(z) = D_2 up(tanh(D_1 up(reshape(tanh(B z + b), (8, n / 4)))))``; ``__call__(u) = f(g(u))``. The
    convolution weights are ``N(0, 1) / sqrt(c_in k)`` and the dense weights Glorot normal, all biases zero
    (``cfdlab.ml.layers``).

    References
    ----------
    - K. Lee, K. T. Carlberg, J. Comput. Phys. 404 (2020) 108973, doi:10.1016/j.jcp.2019.108973.

    Examples
    --------
    >>> ae = ConvAutoencoder(16, 3, key=jax.random.key(0))
    >>> ae.encode(jnp.zeros(16)).shape, ae(jnp.zeros(16)).shape
    ((3,), (16,))
    """

    encoder_convs: tuple[PeriodicConv1d, PeriodicConv1d]
    encoder_dense: MLP
    decoder_dense: MLP
    decoder_convs: tuple[PeriodicConv1d, PeriodicConv1d]
    n: int = eqx.field(static=True)
    latent: int = eqx.field(static=True)

    def __init__(self, n: int, latent: int, key: PRNGKeyArray) -> None:
        if n < 4 or n % 4 != 0:
            raise ValueError(f"n must be a positive multiple of 4 (two stride-2 poolings), got {n}")
        if latent < 1:
            raise ValueError(f"latent must be >= 1, got {latent}")
        k = jax.random.split(key, 6)
        flat = _CHANNELS * (n // 4)
        self.encoder_convs = (
            PeriodicConv1d(1, _CHANNELS, _KERNEL, key=k[0]),
            PeriodicConv1d(_CHANNELS, _CHANNELS, _KERNEL, key=k[1]),
        )
        self.encoder_dense = MLP((flat, int(latent)), "tanh", key=k[2])
        self.decoder_dense = MLP((int(latent), flat), "tanh", key=k[3])
        self.decoder_convs = (
            PeriodicConv1d(_CHANNELS, _CHANNELS, _KERNEL, key=k[4]),
            PeriodicConv1d(_CHANNELS, 1, _KERNEL, key=k[5]),
        )
        self.n = int(n)
        self.latent = int(latent)

    def encode(self, u: Float[Array, " n"]) -> Float[Array, " p"]:
        """Map a state to its latent coordinates.

        Parameters
        ----------
        u : Float[Array, " n"]
            State on the periodic grid; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, " p"]
            Latent coordinates ``g(u)``, same dtype as ``u``.

        Raises
        ------
        ValueError
            If ``u`` does not have shape ``(n,)`` (static shape).
        """
        if u.shape != (self.n,):
            raise ValueError(f"u must have shape (n,) = ({self.n},), got {u.shape}")
        h = u[None, :]
        for conv in self.encoder_convs:
            h = _pool(jnp.tanh(conv(h)))
        return self.encoder_dense(h.reshape(-1))

    def decode(self, z: Float[Array, " p"]) -> Float[Array, " n"]:
        """Map latent coordinates to a state on the nonlinear trial manifold.

        Parameters
        ----------
        z : Float[Array, " p"]
            Latent coordinates; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, " n"]
            Decoded state ``f(z)``, same dtype as ``z``.

        Raises
        ------
        ValueError
            If ``z`` does not have shape ``(p,)`` (static shape).
        """
        if z.shape != (self.latent,):
            raise ValueError(f"z must have shape (latent,) = ({self.latent},), got {z.shape}")
        h = jnp.tanh(self.decoder_dense(z)).reshape(_CHANNELS, self.n // 4)
        h = jnp.tanh(self.decoder_convs[0](_up(h)))
        return self.decoder_convs[1](_up(h))[0]

    def __call__(self, u: Float[Array, " n"]) -> Float[Array, " n"]:
        """Reconstruct a state, ``decode(encode(u))``.

        Parameters
        ----------
        u : Float[Array, " n"]
            State on the periodic grid.

        Returns
        -------
        Float[Array, " n"]
            Reconstruction ``f(g(u))``, same dtype as ``u``.
        """
        return self.decode(self.encode(u))
