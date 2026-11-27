"""Lattice Boltzmann analysis: Newton steady states of the step map, Prony acoustic frequencies, Fourier coefficients.

Discretization: none of its own. ``steady_state`` solves ``G(f) - f = 0`` for the lattice step ``G =
model.lattice_step`` by Newton's method with the dense Jacobian ``J = jax.jacfwd(G)``; ``I - J`` is singular (total
mass is conserved by the step), so each update is the minimum-norm least-squares solution of the bordered system

``A dx = b``, ``A = [J - I; 1^T]``, ``b = [f - G(f); m_0 - 1^T f]``,

which fixes the total mass to the initial mass ``m_0``. ``acoustic_frequency`` fits a two-mode linear prediction
(Prony) ``a_{t+2} = p_1 a_{t+1} + p_0 a_t`` to a real damped standing-wave series and returns the mean angle of the
roots of ``z^2 - p_1 z - p_0``. ``fourier_coefficient`` is the discrete Fourier coefficient ``(2/n) sum_x v(x)
exp(-i k x)``, ``k = 2 pi m / n``.

Design order: Newton converges quadratically (the step map is smooth for BGK, TRT and MRT; measured 3 iterations to
round-off on the channels of contract P08-C04); the Prony fit is exact for a series that is a sum of two complex
exponentials (a damped cosine) and the Fourier coefficient is exact for a sampled single mode.

AD modes: none claimed. All three are forward-only float64 NumPy diagnostics (``numpy.linalg.lstsq``, ``pinv``,
``roots``); they return concrete values and are not traced through ``jit``, ``vmap`` or ``grad`` (contract
docs/design/phase-08.md section 6). Inside ``steady_state`` the step and its Jacobian are compiled once per call.

Invariants: the steady state keeps the initial total mass at round-off; ``residual = max |G(f) - f|`` and the
forward-error scale ``forward_scale = ||pinv(A)||_inf max_i (|J| |f| + |f|)_i`` with ``max_row_nnz(J)`` feed the
round-off assertions of the callers (contract section 2.2, Higham 2002 forward error of a least-squares solve).

Limitations: the Jacobian is dense, so ``steady_state`` refuses more than 4096 unknowns; it runs exactly
``max_iter`` iterations (no early exit) at time ``t = 0`` (time-independent boundaries only), in float64 when
``jax_enable_x64`` is on, and returns the populations in the dtype of ``f0``. ``acoustic_frequency`` assumes one
oscillating mode pair dominates the series (the non-hydrodynamic modes have decayed); its relative prediction
residual is a returned diagnostic, not a tolerance.

References
----------
- Higham, N. J. (2002). Accuracy and Stability of Numerical Algorithms, 2nd ed. SIAM. doi:10.1137/1.9780898718027
- Hauer, J. F., Demeure, C. J. and Scharf, L. L. (1990). Initial results in Prony analysis of power system response
  signals. IEEE Trans. Power Syst. 5, 80-89. doi:10.1109/59.49090
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008). Study of simple hydrodynamic solutions with the
  two-relaxation-times lattice Boltzmann scheme. Commun. Comput. Phys. 3, 519-581. doi:10.4208/cicp.2008.v3.p519
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import Params
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel

__all__ = ["SteadyState", "acoustic_frequency", "fourier_coefficient", "steady_state"]

Pop = Float[Array, "*grid q"]

MAX_UNKNOWNS = 4096


class SteadyState(eqx.Module):
    """Result of ``steady_state``: the fixed point and its round-off diagnostics (final, plain).

    Attributes
    ----------
    f : Array of shape ``(*shape, q)``
        Steady populations, in the dtype of ``f0``.
    residual : Array of shape ``()``
        ``max |G(f) - f|`` at the returned iterate, evaluated in float64.
    forward_scale : float
        ``s_fwd = ||pinv(A)||_inf max_i (|J| |f| + |f|)_i`` at the returned iterate (round-off scale of a solve).
    max_row_nnz : int
        Largest number of nonzero entries in a row of ``J`` (``n_ops = 2 max_row_nnz``).
    iterations : int
        Number of Newton iterations run (``max_iter``).
    """

    f: Pop
    residual: Float[Array, ""]
    forward_scale: float = eqx.field(static=True)
    max_row_nnz: int = eqx.field(static=True)
    iterations: int = eqx.field(static=True)


@eqx.filter_jit
def _step_and_jacobian(
    model: AbstractLatticeBoltzmannModel, x: Float[Array, " n"], params: Params
) -> tuple[Float[Array, " n"], Float[Array, "n n"]]:
    """Return the flat step ``G(x)`` and its dense Jacobian ``dG/dx`` (forward mode)."""
    shape = (*model.shape, model.lattice.q)

    def g(y: Float[Array, " n"]) -> Float[Array, " n"]:
        return model.lattice_step(y.reshape(shape), 0.0, params).ravel()

    return g(x), jax.jacfwd(g)(x)


def steady_state(model: AbstractLatticeBoltzmannModel, f0: Pop, params: Params, *, max_iter: int = 6) -> SteadyState:
    """Newton fixed point of the lattice step with the total mass fixed to that of ``f0``.

    Parameters
    ----------
    model : AbstractLatticeBoltzmannModel
        Model whose ``lattice_step`` is ``G`` (evaluated at ``t = 0``).
    f0 : Array of shape ``(*model.shape, q)``
        Initial iterate; its total mass ``m_0 = 1^T f0`` is kept.
    params : PyTree
        Parameters of the step (for example ``{"force": F}``).
    max_iter : int
        Number of Newton iterations (exactly this many are run).

    Returns
    -------
    SteadyState
        The iterate after ``max_iter`` updates, ``residual``, ``forward_scale``, ``max_row_nnz`` and ``iterations``.

    Raises
    ------
    ValueError
        If ``max_iter < 1``, ``f0`` is not shaped ``(*model.shape, q)``, it has more than 4096 unknowns or its total
        mass is zero.

    Notes
    -----
    Each iteration solves, in the least-squares minimum-norm sense (``numpy.linalg.lstsq``),

    ``[J - I; 1^T] delta = [f - G(f); m_0 - 1^T f]``, then ``f <- f + delta``,

    with ``J = dG/df`` from ``jax.jacfwd``. At the returned iterate ``forward_scale = ||A^+||_inf max_i (|J| |f| +
    |f|)_i`` bounds the forward error of the fixed point as ``C gamma_{2 nnz} forward_scale`` (Higham 2002, chapter
    20), the round-off scale of contract section 2.2.
    """
    if max_iter < 1:
        raise ValueError(f"steady_state: max_iter must be >= 1, got {max_iter}")
    shape = (*model.shape, model.lattice.q)
    if tuple(f0.shape) != shape:
        raise ValueError(f"steady_state: f0 must have shape {shape}, got {tuple(f0.shape)}")
    n = int(np.prod(shape))
    if n > MAX_UNKNOWNS:
        raise ValueError(f"steady_state: {n} unknowns exceed the dense-Jacobian limit of {MAX_UNKNOWNS}")
    f = np.asarray(f0, dtype=np.float64).ravel()
    m0 = float(np.sum(f))
    if m0 == 0.0:
        raise ValueError("steady_state: f0 has zero total mass; the mass border needs m_0 != 0")
    ones = np.ones((1, n))
    eye = np.eye(n)

    def linearize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx, jx = _step_and_jacobian(model, jnp.asarray(x, dtype=jnp.float64), params)
        return np.asarray(gx, dtype=np.float64), np.asarray(jx, dtype=np.float64)

    for _ in range(max_iter):
        g, jac = linearize(f)
        a = np.vstack([jac - eye, ones])
        b = np.concatenate([f - g, [m0 - float(np.sum(f))]])
        f = f + np.linalg.lstsq(a, b, rcond=None)[0]
    g, jac = linearize(f)
    a = np.vstack([jac - eye, ones])
    residual = float(np.max(np.abs(g - f)))
    pinv_norm = float(np.max(np.sum(np.abs(np.linalg.pinv(a)), axis=1)))
    forward_scale = pinv_norm * float(np.max(np.abs(jac) @ np.abs(f) + np.abs(f)))
    max_row_nnz = int(np.max(np.count_nonzero(jac, axis=1)))
    return SteadyState(
        f=jnp.asarray(f.reshape(shape), dtype=f0.dtype),
        residual=jnp.asarray(residual, dtype=jnp.float64),
        forward_scale=forward_scale,
        max_row_nnz=max_row_nnz,
        iterations=max_iter,
    )


def acoustic_frequency(series: Float[Array, " n_t"]) -> tuple[float, float]:
    """Angular frequency of a real damped standing-wave series by two-mode linear prediction (Prony).

    Parameters
    ----------
    series : Array of shape ``(n_t,)``
        Real samples ``a_t`` at unit time spacing, ``n_t >= 4``.

    Returns
    -------
    omega : float
        ``mean |arg z|`` over the two roots ``z`` of ``z^2 - p_1 z - p_0`` (radians per step).
    residual : float
        Relative prediction residual ``max |A p - a| / max |a|`` (a diagnostic, not a tolerance).

    Raises
    ------
    ValueError
        If the series has fewer than 4 samples or is identically zero.

    Notes
    -----
    ``(p_1, p_0)`` is the least-squares solution of ``a_{t+2} = p_1 a_{t+1} + p_0 a_t``, ``t = 0 .. n_t - 3``. For
    ``a_t = r^t cos(omega t + phi)`` the recurrence holds exactly with ``p_1 = 2 r cos(omega)``, ``p_0 = -r^2`` and
    roots ``z = r exp(+- i omega)`` (Hauer, Demeure and Scharf 1990). Computed in float64 NumPy; no AD.
    """
    a = np.asarray(series, dtype=np.float64)
    if a.size < 4:
        raise ValueError(f"acoustic_frequency: series needs at least 4 samples, got {a.size}")
    peak = float(np.max(np.abs(a)))
    if peak == 0.0:
        raise ValueError("acoustic_frequency: series is identically zero")
    design = np.stack([a[1:-1], a[:-2]], axis=1)
    target = a[2:]
    p = np.linalg.lstsq(design, target, rcond=None)[0]
    roots = np.roots([1.0, -p[0], -p[1]])
    omega = float(np.mean(np.abs(np.angle(roots))))
    residual = float(np.max(np.abs(design @ p - target))) / peak
    return omega, residual


def fourier_coefficient(values: Float[Array, " n"], wavenumber_index: int = 1) -> complex:
    """Discrete Fourier coefficient ``(2/n) sum_x v(x) exp(-i k x)`` with ``k = 2 pi m / n``.

    Parameters
    ----------
    values : Array of shape ``(n,)``
        Samples ``v(x)`` at the nodes ``x = 0 .. n - 1`` of a periodic axis.
    wavenumber_index : int
        Mode index ``m`` in ``0 .. n // 2``.

    Returns
    -------
    complex
        The coefficient; ``v = cos(k x)`` gives 1 and ``v = sin(k x)`` gives ``-i`` for ``0 < m < n / 2``.

    Raises
    ------
    ValueError
        If ``wavenumber_index`` is outside ``0 .. n // 2`` (higher indices alias lower ones).

    Notes
    -----
    Computed in float64 NumPy (forward-only diagnostic, no AD). For ``m = 0`` and ``m = n / 2`` the coefficient is
    twice the mean, respectively twice the alternating mean.
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    if not 0 <= wavenumber_index <= n // 2:
        raise ValueError(f"fourier_coefficient: wavenumber_index must be in 0..{n // 2}, got {wavenumber_index}")
    x = np.arange(n, dtype=np.float64)
    k = 2.0 * np.pi * wavenumber_index / n
    return complex(2.0 / n * np.sum(v * np.exp(-1j * k * x)))
