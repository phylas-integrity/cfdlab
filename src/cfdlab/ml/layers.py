"""Neural network layers: a dense MLP, a periodic 1D convolution and a 1D spectral (Fourier) convolution.

Discretization
    ``MLP``: ``h_0 = x``, ``h_l = sigma(W_l h_{l-1} + b_l)`` for the hidden layers and a linear output layer,
    with ``sigma`` either ``tanh`` or the exact GELU ``z Phi(z) = z (1 + erf(z / sqrt 2)) / 2`` (Hendrycks and
    Gimpel). ``PeriodicConv1d``: the circular cross-correlation with a centred stencil of odd width ``k``,
    ``y[o, i] = b_o + sum_{c, j} W[o, c, j] x[c, (i + j - k // 2) mod n]``. ``SpectralConv1d``: the Fourier layer
    of Li et al., ``y = irfft(n * Rhat (.) (rfft(x) / n)[:, :modes], n)`` where ``(.)`` is the per-mode matrix
    product ``sum_c R[k, o, c] xhat[c, k]`` and the modes ``k >= modes`` are set to zero.
Design order
    Not a discretization of a differential operator; no order in ``h``. Normalizing ``rfft(x)`` by ``n`` makes
    the retained coefficients of a band-limited input (highest wavenumber below ``modes``) independent of ``n``,
    so ``SpectralConv1d`` is exactly resolution invariant on any grid with ``n >= 2 modes``.
Initialization
    ``MLP`` weights are Glorot normal, ``N(0, 1) sqrt(2 / (fan_in + fan_out))`` (Glorot and Bengio), one key of
    ``jax.random.split(key, L)`` per layer, zero biases. ``PeriodicConv1d`` weights are
    ``scale N(0, 1) / sqrt(c_in k)``, zero bias. ``SpectralConv1d`` weights are ``(N(0, 1) + i N(0, 1)) / c_in``
    from the two keys of ``jax.random.split(key)``.
AD modes
    All three layers are smooth (``tanh``, GELU) or linear maps in ``jnp``: ``jvp`` and reverse mode in both the
    input and the parameters.
Invariants
    ``PeriodicConv1d`` and ``SpectralConv1d`` commute with cyclic shifts of the grid axis (circular convolutions
    are diagonalized by the DFT). Shapes are features first, ``(channels, n)``, with no batch axis (batch by
    ``jax.vmap``). Dtype-generic: the parameters are cast to the input's precision at call (real weights to the
    input dtype, complex weights to the dtype of ``rfft`` of the input), so a float32 input gives a float32
    output.
Limitations
    One spatial dimension only. ``SpectralConv1d`` checks ``modes <= n // 2`` at call time (the grid size is a
    static shape); with ``modes == n // 2`` on an even grid the Nyquist coefficient's imaginary part is dropped by
    ``irfft``. Parameter initialization uses the default floating dtype.

References
----------
- X. Glorot, Y. Bengio, Understanding the difficulty of training deep feedforward neural networks, AISTATS 2010,
  PMLR 9:249-256, https://proceedings.mlr.press/v9/glorot10a.html.
- D. Hendrycks, K. Gimpel, Gaussian error linear units (GELUs), 2016, doi:10.48550/arXiv.1606.08415.
- Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar, Fourier neural
  operator for parametric partial differential equations, ICLR 2021, doi:10.48550/arXiv.2010.08895.
"""

import math
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, PRNGKeyArray

__all__ = ["MLP", "PeriodicConv1d", "SpectralConv1d"]

_ACTIVATIONS = ("tanh", "gelu")


def _check_size(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


class MLP(eqx.Module):
    """Final, plain. Fully connected network with Glorot-normal weights and a linear output layer.

    Parameters
    ----------
    sizes : tuple[int, ...]
        Layer widths ``(d_in, h_1, ..., d_out)``, at least two entries, each ``>= 1``.
    activation : {"tanh", "gelu"}
        Hidden activation; ``"gelu"`` is the exact (erf) form.
    key : PRNGKeyArray
        Split into one key per layer.

    Raises
    ------
    ValueError
        If ``sizes`` has fewer than two entries, any size is below 1, or ``activation`` is unknown.

    Notes
    -----
    ``h_l = sigma(W_l h_{l-1} + b_l)`` for ``l < L`` and ``y = W_L h_{L-1} + b_L``, with
    ``W_l ~ N(0, 1) sqrt(2 / (fan_in + fan_out))`` (variance ``2 / (fan_in + fan_out)``) and ``b_l = 0``.

    References
    ----------
    - X. Glorot, Y. Bengio, AISTATS 2010, PMLR 9:249-256, https://proceedings.mlr.press/v9/glorot10a.html.

    Examples
    --------
    >>> mlp = MLP((2, 8, 1), "tanh", key=jax.random.key(0))
    >>> mlp(jnp.zeros(2)).shape
    (1,)
    """

    weights: tuple[Float[Array, "_ _"], ...]
    biases: tuple[Float[Array, " _"], ...]
    sizes: tuple[int, ...] = eqx.field(static=True)
    activation: str = eqx.field(static=True)

    def __init__(self, sizes: tuple[int, ...], activation: Literal["tanh", "gelu"], *, key: PRNGKeyArray) -> None:
        if len(sizes) < 2:
            raise ValueError(f"sizes must have at least two entries (d_in, d_out), got {sizes}")
        for s in sizes:
            _check_size("every entry of sizes", s)
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {_ACTIVATIONS}, got {activation!r}")
        keys = jax.random.split(key, len(sizes) - 1)
        ws: list[Array] = []
        bs: list[Array] = []
        for k, fan_in, fan_out in zip(keys, sizes[:-1], sizes[1:], strict=True):
            ws.append(jax.random.normal(k, (fan_out, fan_in)) * math.sqrt(2.0 / (fan_in + fan_out)))
            bs.append(jnp.zeros((fan_out,)))
        self.weights = tuple(ws)
        self.biases = tuple(bs)
        self.sizes = tuple(int(s) for s in sizes)
        self.activation = activation

    def __call__(self, x: Float[Array, " d_in"]) -> Float[Array, " d_out"]:
        """Evaluate the network at one input vector (batch by ``jax.vmap``).

        Parameters
        ----------
        x : Float[Array, " d_in"]
            Input; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, " d_out"]
            Network output, same dtype as ``x``.
        """
        h = x
        last = len(self.weights) - 1
        for layer, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            h = w.astype(x.dtype) @ h + b.astype(x.dtype)
            if layer < last:
                h = jnp.tanh(h) if self.activation == "tanh" else jax.nn.gelu(h, approximate=False)
        return h


class PeriodicConv1d(eqx.Module):
    """Final, plain. Circular 1D cross-correlation with a centred odd stencil.

    Parameters
    ----------
    c_in, c_out : int
        Input and output channel counts, each ``>= 1``.
    kernel : int
        Stencil width ``k``, odd and ``>= 1``.
    key : PRNGKeyArray
        Key of the weight draw.
    scale : float | int, optional
        Multiplier of the weight standard deviation (default 1).

    Raises
    ------
    ValueError
        If a channel count is below 1 or ``kernel`` is below 1 or even.

    Notes
    -----
    ``y[o, i] = b_o + sum_{c, j} W[o, c, j] x[c, (i + j - k // 2) mod n]``, evaluated as the einsum of ``W`` with
    the stack of ``jnp.roll(x, -(j - k // 2))`` over ``j``. ``W ~ scale N(0, 1) / sqrt(c_in k)``, ``b = 0``.
    The map commutes with cyclic shifts: ``f(roll(x, s)) = roll(f(x), s)``.

    Examples
    --------
    >>> conv = PeriodicConv1d(1, 2, 3, key=jax.random.key(0))
    >>> conv(jnp.zeros((1, 8))).shape
    (2, 8)
    """

    weight: Float[Array, "c_out c_in k"]
    bias: Float[Array, " c_out"]
    kernel: int = eqx.field(static=True)

    def __init__(self, c_in: int, c_out: int, kernel: int, *, key: PRNGKeyArray, scale: float | int = 1.0) -> None:
        _check_size("c_in", c_in)
        _check_size("c_out", c_out)
        _check_size("kernel", kernel)
        if kernel % 2 == 0:
            raise ValueError(f"kernel must be odd (centred stencil), got {kernel}")
        std = float(scale) / math.sqrt(c_in * kernel)
        self.weight = jax.random.normal(key, (c_out, c_in, kernel)) * std
        self.bias = jnp.zeros((c_out,))
        self.kernel = int(kernel)

    def __call__(self, x: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]:
        """Apply the circular convolution along the last (grid) axis.

        Parameters
        ----------
        x : Float[Array, "c_in n"]
            Input channels on a periodic grid; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, "c_out n"]
            Output channels, same dtype as ``x``.
        """
        half = self.kernel // 2
        stack = jnp.stack([jnp.roll(x, -(j - half), axis=-1) for j in range(self.kernel)])
        y = jnp.einsum("ocj,jcn->on", self.weight.astype(x.dtype), stack)
        return y + self.bias.astype(x.dtype)[:, None]


class SpectralConv1d(eqx.Module):
    """Final, plain. Fourier layer: a learned complex matrix per retained mode, higher modes truncated.

    Parameters
    ----------
    c_in, c_out : int
        Input and output channel counts, each ``>= 1``.
    modes : int
        Number of retained rfft modes ``k = 0, ..., modes - 1``, ``>= 1``; at call ``modes <= n // 2``.
    key : PRNGKeyArray
        Split into the keys of the real and imaginary parts.

    Raises
    ------
    ValueError
        If a size is below 1, or at call if ``modes > n // 2``.

    Notes
    -----
    ``y = irfft(n * Rhat (.) (rfft(x) / n)[:, :modes], n)`` with ``(Rhat (.) z)[o, k] = sum_c R[k, o, c] z[c, k]``
    and zero coefficients for ``k >= modes``. ``R ~ (N(0, 1) + i N(0, 1)) / c_in``. The normalized coefficients
    ``rfft(x) / n`` of a band-limited input do not depend on ``n``, so the layer is resolution invariant for
    ``n >= 2 modes``.

    References
    ----------
    - Z. Li et al., Fourier neural operator for parametric partial differential equations, ICLR 2021,
      doi:10.48550/arXiv.2010.08895.

    Examples
    --------
    >>> spec = SpectralConv1d(1, 1, 4, key=jax.random.key(0))
    >>> spec(jnp.zeros((1, 16))).shape
    (1, 16)
    """

    weights: Complex[Array, "modes c_out c_in"]
    modes: int = eqx.field(static=True)

    def __init__(self, c_in: int, c_out: int, modes: int, *, key: PRNGKeyArray) -> None:
        _check_size("c_in", c_in)
        _check_size("c_out", c_out)
        _check_size("modes", modes)
        kr, ki = jax.random.split(key)
        shape = (modes, c_out, c_in)
        self.weights = (jax.random.normal(kr, shape) + 1j * jax.random.normal(ki, shape)) / c_in
        self.modes = int(modes)

    def __call__(self, x: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]:
        """Apply the spectral convolution along the last (grid) axis.

        Parameters
        ----------
        x : Float[Array, "c_in n"]
            Input channels on a uniform periodic grid; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, "c_out n"]
            Output channels, same dtype as ``x``.

        Raises
        ------
        ValueError
            If ``modes > n // 2``.
        """
        n = x.shape[-1]
        if self.modes > n // 2:
            raise ValueError(f"modes must be <= n // 2 = {n // 2} for n = {n}, got {self.modes}")
        coef = jnp.fft.rfft(x, axis=-1)[:, : self.modes] / n
        mixed = jnp.einsum("koc,ck->ok", self.weights.astype(coef.dtype), coef)
        return jnp.fft.irfft(n * mixed, n=n, axis=-1)
