"""Fourier neural operator in one periodic dimension (``FNO1d``, Li et al.).

Discretization
    The network acts on a field sampled on ``n`` uniform points of a periodic grid, features first,
    ``u`` of shape ``(c_in, n)``. Lifting ``v_0 = P u + p`` (pointwise dense map ``c_in (+1) -> width``), ``depth``
    Fourier layers ``v_l = gelu(W_l v_{l-1} + b_l + K_l v_{l-1})`` with ``W_l`` a pointwise dense map
    ``width -> width`` and ``K_l`` a ``cfdlab.ml.layers.SpectralConv1d`` (``modes`` retained rfft modes), and the
    projection ``y = Q v_depth + q`` (pointwise ``width -> c_out``). GELU is the exact erf form (Hendrycks and
    Gimpel). With ``positional=True`` the channel ``sin(2 pi i / n)``, ``i = 0, ..., n - 1``, is appended to the
    input before the lifting (the grid feature of Li et al.).
Design order
    Not a discretization of a differential operator; no order in ``h``. Every pointwise map commutes with
    sampling and the spectral convolution is exact for an input band-limited below ``modes``, so one Fourier layer
    is resolution invariant at round-off on any grid with ``n >= 2 modes``. Several layers are invariant only once
    ``n`` resolves the harmonics GELU creates (aliasing otherwise; phase-12.md section 9 finding 4).
Initialization
    ``jax.random.split(key, 2 depth + 2)`` gives, in order, the key of ``P``, the keys of ``(W_l, K_l)`` for
    ``l = 1, ..., depth`` and the key of ``Q``. Every dense weight is ``N(0, 1) / sqrt(fan_in)``, every bias zero;
    ``K_l`` uses the ``SpectralConv1d`` initialization.
AD modes
    Smooth (GELU) composition of linear maps in ``jnp``: ``jvp`` and reverse mode in the input and the parameters.
Invariants
    With ``positional=False`` the network commutes with cyclic shifts of the grid axis, ``f(roll(u, s)) =
    roll(f(u), s)``: pointwise maps and circular (spectral) convolutions are shift equivariant. The positional
    channel breaks this (the P12-C06 negative control). Shapes are features first with no batch axis (batch by
    ``jax.vmap``). Dtype-generic: parameters are cast to the input's precision at call.
Limitations
    One spatial dimension, uniform periodic grid, even ``n >= 2 modes`` (checked at call; ``n`` is a static shape).
    The projection is one pointwise linear map (Li et al. use a two-layer MLP) and every Fourier layer, the last
    included, applies GELU, as fixed by phase-12.md section 3.8. Parameter initialization uses the default floating
    dtype.

References
----------
- Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar, Fourier neural
  operator for parametric partial differential equations, ICLR 2021, doi:10.48550/arXiv.2010.08895.
- D. Hendrycks, K. Gimpel, Gaussian error linear units (GELUs), 2016, doi:10.48550/arXiv.1606.08415.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from cfdlab.ml.layers import SpectralConv1d

__all__ = ["FNO1d"]


def _check_size(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _dense_weight(key: PRNGKeyArray, fan_out: int, fan_in: int) -> Array:
    return jax.random.normal(key, (fan_out, fan_in)) / math.sqrt(fan_in)


def _pointwise(w: Array, b: Array, v: Array) -> Array:
    """Pointwise dense map ``(w v)[o, i] + b_o`` over the grid axis, in the dtype of ``v``."""
    return w.astype(v.dtype) @ v + b.astype(v.dtype)[:, None]


class FNO1d(eqx.Module):
    """Final, plain. One-dimensional Fourier neural operator: lifting, ``depth`` Fourier layers, projection.

    Parameters
    ----------
    c_in : int
        Input channel count, ``>= 1``.
    width : int
        Channel count of the hidden Fourier layers, ``>= 1``.
    modes : int
        Retained rfft modes of every spectral convolution, ``>= 1``; at call ``n >= 2 modes``.
    depth : int
        Number of Fourier layers, ``>= 1``.
    c_out : int
        Output channel count, ``>= 1``.
    key : PRNGKeyArray
        Split into ``2 depth + 2`` keys (lifting, then ``(W_l, K_l)`` per layer, then projection).
    positional : bool, optional
        Append the grid channel ``sin(2 pi i / n)`` to the input (default False). Breaks shift equivariance.

    Raises
    ------
    ValueError
        If any of ``c_in``, ``width``, ``modes``, ``depth``, ``c_out`` is below 1.

    Notes
    -----
    ``v_0 = P [u; s] + p`` with ``s_i = sin(2 pi i / n)`` only if ``positional``, ``v_l = gelu(W_l v_{l-1} + b_l +
    K_l v_{l-1})`` for ``l = 1, ..., depth``, ``y = Q v_depth + q``. Dense weights ``N(0, 1) / sqrt(fan_in)``, zero
    biases. ``K_l v = irfft(n * Rhat_l (.) (rfft(v) / n)[:, :modes], n)`` (``SpectralConv1d``).

    References
    ----------
    - Z. Li et al., Fourier neural operator for parametric partial differential equations, ICLR 2021,
      doi:10.48550/arXiv.2010.08895.

    Examples
    --------
    >>> fno = FNO1d(1, 4, 3, 2, 1, key=jax.random.key(0))
    >>> fno(jnp.zeros((1, 16))).shape
    (1, 16)
    """

    lift_weight: Float[Array, "width c_lift"]
    lift_bias: Float[Array, " width"]
    weights: tuple[Float[Array, "width width"], ...]
    biases: tuple[Float[Array, " width"], ...]
    spectral: tuple[SpectralConv1d, ...]
    proj_weight: Float[Array, "c_out width"]
    proj_bias: Float[Array, " c_out"]
    modes: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    positional: bool = eqx.field(static=True)

    def __init__(
        self,
        c_in: int,
        width: int,
        modes: int,
        depth: int,
        c_out: int,
        *,
        key: PRNGKeyArray,
        positional: bool = False,
    ) -> None:
        for name, value in (("c_in", c_in), ("width", width), ("modes", modes), ("depth", depth), ("c_out", c_out)):
            _check_size(name, value)
        keys = jax.random.split(key, 2 * depth + 2)
        c_lift = c_in + 1 if positional else c_in
        self.lift_weight = _dense_weight(keys[0], width, c_lift)
        self.lift_bias = jnp.zeros((width,))
        self.weights = tuple(_dense_weight(keys[1 + 2 * layer], width, width) for layer in range(depth))
        self.biases = tuple(jnp.zeros((width,)) for _ in range(depth))
        self.spectral = tuple(SpectralConv1d(width, width, modes, key=keys[2 + 2 * layer]) for layer in range(depth))
        self.proj_weight = _dense_weight(keys[-1], c_out, width)
        self.proj_bias = jnp.zeros((c_out,))
        self.modes = int(modes)
        self.depth = int(depth)
        self.positional = bool(positional)

    def __call__(self, u: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]:
        """Evaluate the operator on one sampled input field (batch by ``jax.vmap``).

        Parameters
        ----------
        u : Float[Array, "c_in n"]
            Input channels on a uniform periodic grid of even size ``n >= 2 modes``; its dtype sets the
            computation dtype.

        Returns
        -------
        Float[Array, "c_out n"]
            Output channels, same dtype as ``u``.

        Raises
        ------
        ValueError
            If ``n`` is odd or ``n < 2 modes``.
        """
        n = u.shape[-1]
        if n % 2 != 0 or n < 2 * self.modes:
            raise ValueError(f"grid size n must be even and >= 2 modes = {2 * self.modes}, got n = {n}")
        x = u
        if self.positional:
            grid = jnp.arange(n, dtype=u.dtype) / n
            x = jnp.concatenate([u, jnp.sin(2 * jnp.pi * grid)[None, :]], axis=0)
        v = _pointwise(self.lift_weight, self.lift_bias, x)
        for w, b, spec in zip(self.weights, self.biases, self.spectral, strict=True):
            v = jax.nn.gelu(_pointwise(w, b, v) + spec(v), approximate=False)
        return _pointwise(self.proj_weight, self.proj_bias, v)
