r"""Operator inference: linear and compact quadratic reduced operators from data (Phase 12 section 3.4).

Discretization: none; operator inference fits the polynomial reduced model
``da/dt = c + A a + H_c (a (x) a)_c`` to reduced states ``a_k`` and their time derivatives ``r_k`` by linear least
squares (Peherstorfer and Willcox 2016). ``(a (x) a)_c`` is the compact Kronecker square: the ``s = r (r + 1) / 2``
products ``a_i a_j`` with ``i <= j`` in row-major upper-triangular order, which removes the redundant columns of the
full Kronecker product so that the data matrix can have full column rank.

Design order: not applicable. With exact derivatives of a quadratic right-hand side and a data matrix
``D = [1, a, (a (x) a)_c]`` of full column rank the operators are recovered up to round-off scaled by
``kappa_2(D)`` (Peherstorfer and Willcox 2016, section 3; unit tests, P12-C03).

AD modes: ``operator_inference`` is not differentiable (section 6): it is forward-only float64 NumPy setup
(``lstsq`` or the Tikhonov normal equations). ``QuadraticOperators.__call__``, ``QuadraticOperators.full_tensor``,
``compact_square`` and ``compact_from_tensor`` are ``jnp`` maps (jvp and vjp, dtype-generic, jit and vmap
compatible).

Invariants: none claimed. ``full_tensor`` is symmetric in its last two indices and ``compact_from_tensor`` inverts it
exactly; for any cubic tensor ``T``, ``sum_jk T_ijk a_j a_k = compact_from_tensor(T) (a (x) a)_c``.

Limitations: the least squares is only as accurate as ``kappa_2(D)`` allows and a rank-deficient ``D`` (too few or
too similar states) raises instead of returning a minimum-norm solution; the rank rules apply with and without
regularization (contract section 3.4). The Tikhonov term penalizes every coefficient (the constant included)
with one scalar ``lambda``. Derivatives must be supplied by the caller (no finite differencing here). Results are
float64 whatever the input dtype (float64 NumPy setup, section 2.2).
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = ["QuadraticOperators", "compact_from_tensor", "compact_square", "operator_inference"]


def _n_compact(r: int) -> int:
    """Return the number ``s = r (r + 1) / 2`` of compact quadratic terms."""
    return r * (r + 1) // 2


def compact_square(a: Float[Array, " r"]) -> Float[Array, " s"]:
    r"""Compact Kronecker square ``(a (x) a)_c``: the products ``a_i a_j``, ``i <= j``, row-major triu order.

    Parameters
    ----------
    a : Float[Array, " r"]
        Reduced state.

    Returns
    -------
    Float[Array, " s"]
        ``s = r (r + 1) / 2`` products ordered ``(0, 0), (0, 1), ..., (0, r - 1), (1, 1), ...``; dtype of ``a``.

    Notes
    -----
    .. math::

        (a \otimes a)_c = (a_i a_j)_{0 \le i \le j < r},

    the unique entries of the symmetric matrix ``a a^T`` (``numpy.triu_indices`` order).

    References
    ----------
    - Peherstorfer, B. and Willcox, K. (2016). Data-driven operator inference for nonintrusive projection-based
      model reduction. Comput. Methods Appl. Mech. Eng. 306, 196-215. https://doi.org/10.1016/j.cma.2016.03.025
    """
    iu, ju = np.triu_indices(a.shape[0])
    return a[iu] * a[ju]


def compact_from_tensor(h: Float[Array, "r r r"]) -> Float[Array, "r s"]:
    r"""Compact quadratic operator of a cubic tensor: diagonal ``H_ijj``, off-diagonal ``H_ijk + H_ikj`` (``j < k``).

    Parameters
    ----------
    h : Float[Array, "r r r"]
        Tensor of the bilinear form ``q_i = sum_jk H_ijk a_j a_k`` (need not be symmetric).

    Returns
    -------
    Float[Array, "r s"]
        ``H_c`` with ``H_c (a (x) a)_c = sum_jk H_ijk a_j a_k`` for every ``a``; dtype of ``h``.

    Raises
    ------
    ValueError
        If ``h`` is not a cubic ``(r, r, r)`` array.

    Notes
    -----
    .. math::

        (H_c)_{i,(j,k)} = \begin{cases} H_{ijj}, & j = k, \\ H_{ijk} + H_{ikj}, & j < k, \end{cases}

    since the products ``a_j a_k`` and ``a_k a_j`` share one compact column.

    References
    ----------
    - Peherstorfer, B. and Willcox, K. (2016). Data-driven operator inference for nonintrusive projection-based
      model reduction. Comput. Methods Appl. Mech. Eng. 306, 196-215. https://doi.org/10.1016/j.cma.2016.03.025
    """
    if h.ndim != 3 or not (h.shape[0] == h.shape[1] == h.shape[2]):
        raise ValueError(f"h must be a cubic (r, r, r) tensor, got shape {h.shape}")
    iu, ju = np.triu_indices(h.shape[0])
    off = jnp.asarray(iu != ju, h.dtype)
    return h[:, iu, ju] + off[None, :] * h[:, ju, iu]


class QuadraticOperators(eqx.Module):
    r"""Reduced quadratic right-hand side ``da/dt = c + A a + H_c (a (x) a)_c`` (final record).

    Parameters
    ----------
    c : Float[Array, " r"]
        Constant term.
    a : Float[Array, "r r"]
        Linear operator ``A``.
    h : Float[Array, "r s"]
        Compact quadratic operator ``H_c``, ``s = r (r + 1) / 2`` (columns in ``compact_square`` order).

    Raises
    ------
    ValueError
        If ``a`` is not ``(r, r)``, ``h`` is not ``(r, r (r + 1) / 2)`` with ``r = len(c)``, or ``c`` is not 1-D.

    Notes
    -----
    .. math::

        f(a) = c + A a + H_c (a \otimes a)_c, \qquad
        H_{ijk} = H_{ikj} = \tfrac12 (H_c)_{i,(j,k)} \ (j < k), \quad H_{ijj} = (H_c)_{i,(j,j)},

    so the symmetric full tensor gives ``sum_jk H_ijk a_j a_k = H_c (a (x) a)_c``.

    References
    ----------
    - Peherstorfer, B. and Willcox, K. (2016). Data-driven operator inference for nonintrusive projection-based
      model reduction. Comput. Methods Appl. Mech. Eng. 306, 196-215. https://doi.org/10.1016/j.cma.2016.03.025
    """

    c: Float[Array, " r"]
    a: Float[Array, "r r"]
    h: Float[Array, "r s"]

    def __check_init__(self) -> None:
        """Validate the operator shapes (static)."""
        if self.c.ndim != 1:
            raise ValueError(f"c must be 1-D (r,), got shape {self.c.shape}")
        r = self.c.shape[0]
        if self.a.shape != (r, r):
            raise ValueError(f"a must have shape (r, r) = {(r, r)}, got {self.a.shape}")
        if self.h.shape != (r, _n_compact(r)):
            raise ValueError(f"h must have shape (r, r (r + 1) / 2) = {(r, _n_compact(r))}, got {self.h.shape}")

    def __call__(self, a: Float[Array, " r"]) -> Float[Array, " r"]:
        """Evaluate ``c + A a + H_c (a (x) a)_c``.

        Parameters
        ----------
        a : Float[Array, " r"]
            Reduced state.

        Returns
        -------
        Float[Array, " r"]
            Time derivative of the reduced state.
        """
        return self.c + self.a @ a + self.h @ compact_square(a)

    def full_tensor(self) -> Float[Array, "r r r"]:
        """Symmetric full tensor ``H`` with ``H_ijk = H_ikj`` and ``sum_jk H_ijk a_j a_k = H_c (a (x) a)_c``.

        Returns
        -------
        Float[Array, "r r r"]
            Diagonal entries ``(H_c)_{i,(j,j)}``, off-diagonal entries ``(H_c)_{i,(j,k)} / 2``.
        """
        r = self.c.shape[0]
        iu, ju = np.triu_indices(r)
        half = jnp.asarray(np.where(iu == ju, 1.0, 0.5), self.h.dtype)
        vals = self.h * half[None, :]
        t = jnp.zeros((r, r, r), self.h.dtype).at[:, iu, ju].set(vals)
        return t.at[:, ju, iu].set(vals)


def operator_inference(
    states: Float[Array, "K r"],
    derivatives: Float[Array, "K r"],
    *,
    constant: bool = True,
    regularization: float | int = 0.0,
) -> QuadraticOperators:
    r"""Infer ``(c, A, H_c)`` from reduced states and derivatives by least squares (Peherstorfer and Willcox 2016).

    Parameters
    ----------
    states : Float[Array, "K r"]
        Reduced states ``a_k`` as rows.
    derivatives : Float[Array, "K r"]
        Their time derivatives ``r_k`` as rows.
    constant : bool, optional
        Fit the constant term ``c`` (default True); with False, ``c = 0`` and the data matrix has no ones column.
    regularization : float or int, optional
        Tikhonov parameter ``lambda >= 0`` (default 0: plain ``lstsq``).

    Returns
    -------
    QuadraticOperators
        The inferred operators, float64.

    Raises
    ------
    ValueError
        If ``states`` is not 2-D, ``derivatives.shape != states.shape``, the data are not finite, ``K`` is below the
        column count ``p = [1] + r + s`` of ``D``, ``D`` is rank deficient (numerical rank
        ``#{sigma_k > max(K, p) eps sigma_1} < p`` from its SVD) or ``regularization < 0``.

    Notes
    -----
    With the data matrix :math:`D = [\mathbf 1, a, (a \otimes a)_c] \in \mathbb R^{K \times p}` and
    :math:`O = [c, A, H_c]^T`,

    .. math::

        \min_O \lVert D O - R \rVert_F^2 + \lambda \lVert O \rVert_F^2, \qquad
        O = \begin{cases} \operatorname{lstsq}(D, R), & \lambda = 0, \
        (D^T D + \lambda I)^{-1} D^T R, & \lambda > 0, \end{cases}

    solved in float64 NumPy. Exact derivatives of a quadratic system and full-rank ``D`` determine ``O`` uniquely
    (Peherstorfer and Willcox 2016, section 3).

    References
    ----------
    - Peherstorfer, B. and Willcox, K. (2016). Data-driven operator inference for nonintrusive projection-based
      model reduction. Comput. Methods Appl. Mech. Eng. 306, 196-215. https://doi.org/10.1016/j.cma.2016.03.025
    """
    if states.ndim != 2:
        raise ValueError(f"states must be 2-D (K, r), got shape {states.shape}")
    if derivatives.shape != states.shape:
        raise ValueError(f"derivatives must have the shape of states {states.shape}, got {derivatives.shape}")
    lam = float(regularization)
    if not lam >= 0.0:
        raise ValueError(f"regularization must be >= 0, got {regularization}")
    x = np.asarray(states, dtype=np.float64)
    rhs = np.asarray(derivatives, dtype=np.float64)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(rhs))):
        raise ValueError("states and derivatives must be finite")
    k_rows, r = x.shape
    iu, ju = np.triu_indices(r)
    blocks = [x, x[:, iu] * x[:, ju]]
    if constant:
        blocks.insert(0, np.ones((k_rows, 1)))
    dmat = np.concatenate(blocks, axis=1)
    p = dmat.shape[1]
    if k_rows < p:
        raise ValueError(f"states has K = {k_rows} rows, below the data-matrix column count {p}")
    sv = np.linalg.svd(dmat, compute_uv=False)
    rank = int(np.count_nonzero(sv > max(k_rows, p) * np.finfo(np.float64).eps * sv[0])) if sv[0] > 0.0 else 0
    if rank < p:
        raise ValueError(f"states give a rank-deficient data matrix: numerical rank {rank} < {p} columns")
    if lam > 0.0:
        o = np.linalg.solve(dmat.T @ dmat + lam * np.eye(p), dmat.T @ rhs)
    else:
        o = np.linalg.lstsq(dmat, rhs, rcond=None)[0]
    off = 1 if constant else 0
    c = o[0] if constant else np.zeros(r)
    return QuadraticOperators(
        c=jnp.asarray(c, jnp.float64),
        a=jnp.asarray(o[off : off + r].T, jnp.float64),
        h=jnp.asarray(o[off + r :].T, jnp.float64),
    )
