r"""Galerkin projection of a full-order model onto a ``W``-orthonormal basis (Phase 12 section 3.2).

Discretization: for a full-order model (FOM) ``du/dt = f(u)`` with a single real array state of shape ``shape``
(``n = prod(shape)`` entries) and a basis ``V`` (``n x r``) with ``V^T W V = I``, ``W = diag(w)`` the FOM cell
measure, the Galerkin reduced-order model is

``da/dt = V^T W f(V a)``,

advanced by any ``cfdlab`` time stepper through ``cfdlab.time.integrate``. ``reduced_linear`` and
``reduced_quadratic`` give the reduced operators ``A[i, j] = <phi_i, L phi_j>_W`` and ``H[i, j, k] = <phi_i,
B(phi_j, phi_k)>_W`` of a linear and a bilinear operator; ``GalerkinStepMap`` projects a FOM step map,
``a_{k+1} = V^T W F(V a_k)`` (the discrete-time ROM of the P12-C02 bound).

Design order: not applicable (a ROM has no order in ``h``); the error is controlled by the discarded POD energy
(Kunisch and Volkwein 2001). A square basis reproduces the FOM exactly (``V V^T W = I``).

AD modes: the projected right-hand side is the FOM right-hand side composed with two linear maps, so forward and
reverse mode are those of the FOM. The registry row ``rom.galerkin.vorticity2d`` declares ``{"jvp",
"vjp_unrolled", "vjp_checkpointed"}`` (through ``integrate``, as the vorticity row). Building the row's basis
(``pod_svd``) is forward-only NumPy setup.

Invariants: none claimed (``frozenset()``): the only conserved total of the vorticity FOM, the circulation, is
identically zero for zero-mean POD modes. Skew-symmetry ``H[i, j, k] = -H[k, j, i]`` of the reduced Arakawa tensor
is gated by P12-C04.

Limitations: the FOM state must be one real array (no PyTree or complex states); ``max_stable_dt`` is the FOM bound
at the lifted state, not a reduced spectral bound; the orthonormality check runs only on a concrete basis.
"""

import functools
import math
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Case, Params, SolverEntry, SolverMetadata
from cfdlab.incompressible.vorticity import _smoke_state, make_vorticity  # pyright: ignore[reportPrivateUsage]  # why: the contract builds the row snapshots from the vorticity row smoke state
from cfdlab.rom.pod import pod_svd
from cfdlab.time.explicit import RK4

__all__ = [
    "ORTHONORMALITY_TOL",
    "ROM_ROW",
    "GalerkinROM",
    "GalerkinStepMap",
    "galerkin_row",
    "make_galerkin_vorticity",
    "reduced_linear",
    "reduced_quadratic",
]

ORTHONORMALITY_TOL = 1e-10
"""Largest accepted ``max |V^T W V - I|`` of a concrete basis at construction (contract section 3.2)."""

_REFERENCES = (
    "10.1090/qam/910462",
    "10.1017/CBO9780511919701",
    "10.1007/s002110100282",
    "10.1016/0021-9991(66)90015-5",
)

_METADATA = SolverMetadata(
    key="rom.galerkin.vorticity2d",
    family="rom",
    equations="ins2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=_REFERENCES,
)


class _ProbeParams(dict[str, Any]):
    """Parameter mapping for the construction-time shape probe: any missing key reads as a zero scalar."""

    def __missing__(self, key: str) -> Any:
        return 0.0


def _check_rows(basis: Any, weights: Any, shape: tuple[int, ...]) -> int:
    """Check ``basis.shape[0] == len(weights) == prod(shape)``; return ``n``."""
    n = math.prod(shape)
    if basis.ndim != 2 or basis.shape[0] != n:
        raise ValueError(f"basis rows ({basis.shape[0]}) must equal prod(shape) = {n} for shape {shape}")
    if weights.shape != (n,):
        raise ValueError(f"weights must have shape ({n},) matching the basis rows, got {tuple(weights.shape)}")
    return n


def _project(basis: Float[Array, "n r"], weights: Float[Array, " n"], u: Array) -> Array:
    """Return ``V^T (w * ravel(u))`` in the dtype of ``u``."""
    return basis.astype(u.dtype).T @ (weights.astype(u.dtype) * jnp.ravel(u))


def _lift(basis: Float[Array, "n r"], a: Array, shape: tuple[int, ...]) -> Array:
    """Return ``V a`` reshaped to ``shape`` in the dtype of ``a``."""
    if a.shape != (basis.shape[1],):
        raise ValueError(f"coefficient vector a must have shape ({basis.shape[1]},), got {tuple(a.shape)}")
    return jnp.reshape(basis.astype(a.dtype) @ a, shape)


class GalerkinROM(AbstractModel[Float[Array, " r"]]):
    r"""Final. Galerkin ROM ``da/dt = V^T W f(V a)`` of a real-array full-order model.

    Parameters
    ----------
    model : AbstractModel
        Full-order model; its state is one real array of shape ``shape``.
    basis : Float[Array, "n r"]
        ``W``-orthonormal basis ``V`` (``V^T W V = I``), ``n = prod(shape)``.
    weights : Float[Array, " n"]
        Positive weights ``w`` of the inner product (FOM cell measure, raveled state order).
    shape : tuple of int
        FOM state shape (static).

    Raises
    ------
    ValueError
        At construction if the basis rows differ from ``prod(shape)`` or from ``len(weights)``; if the FOM
        right-hand side, evaluated by ``jax.eval_shape`` on a real array of shape ``shape``, is not a single real
        array of that shape (complex or multi-leaf state); or, for a concrete basis, if ``max |V^T W V - I| >
        ORTHONORMALITY_TOL``. From the methods if ``a`` is not of shape ``(r,)``.

    Notes
    -----
    .. math::

        \frac{da}{dt} = V^T W f_e(V a) + V^T W f_i(V a), \qquad u \approx V a,

    with ``f_e``, ``f_i`` the FOM explicit and implicit parts, so IMEX steppers keep the FOM splitting. Per step
    the projection and the lift add ``4 n r`` operations to ``model.ops_per_step()``. The construction probe calls
    the FOM right-hand side abstractly with a parameter mapping whose missing keys read as zero scalars (the
    ROM stores no parameters).

    References
    ----------
    - Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
      Systems and Symmetry, 2nd ed., ch. 3. https://doi.org/10.1017/CBO9780511919701
    - Kunisch, K. and Volkwein, S. (2001). Galerkin proper orthogonal decomposition methods for parabolic problems.
      Numer. Math. 90, 117-148. https://doi.org/10.1007/s002110100282

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.testing.fixtures import LinearDecay
    >>> rom = GalerkinROM(model=LinearDecay(), basis=jnp.eye(2), weights=jnp.ones(2), shape=(2,))
    >>> [float(x) for x in rom.explicit_rhs(jnp.asarray([1.0, 2.0]), 0.0, {"k": 3.0})]
    [-3.0, -6.0]
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    model: AbstractModel[Any]
    basis: Float[Array, "n r"]
    weights: Float[Array, " n"]
    shape: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate rows, the FOM state structure and ``W``-orthonormality (contract section 3.2)."""
        _check_rows(self.basis, self.weights, self.shape)
        struct = jax.ShapeDtypeStruct(self.shape, self.basis.dtype)
        try:
            out = jax.eval_shape(lambda s: self.model.explicit_rhs(s, 0.0, _ProbeParams()), struct)
        except Exception as err:  # why: any failure means the FOM does not take a single real array state
            raise ValueError(f"the FOM right-hand side fails on a single real array of shape {self.shape}") from err
        leaves = jax.tree.leaves(out)
        if len(leaves) != 1:
            raise ValueError(f"the FOM state must be a single real array (one leaf), got {len(leaves)} leaves")
        leaf = leaves[0]
        if not jnp.issubdtype(leaf.dtype, jnp.floating) or tuple(leaf.shape) != self.shape:
            raise ValueError(f"the FOM state must be a real array of shape {self.shape}, got {leaf.dtype}{leaf.shape}")
        try:
            v = np.asarray(self.basis, np.float64)
            ww = np.asarray(self.weights, np.float64)
        except jax.errors.TracerArrayConversionError:
            return  # traced basis: the orthonormality check applies to a concrete basis only
        defect = float(np.max(np.abs(v.T @ (ww[:, None] * v) - np.eye(v.shape[1])), initial=0.0))
        if defect > ORTHONORMALITY_TOL:
            raise ValueError(f"basis is not W-orthonormal: max |V^T W V - I| = {defect:.3e}")

    def lift(self, a: Float[Array, " r"]) -> PyTree:
        """Return the FOM state ``V a`` reshaped to ``shape``.

        Parameters
        ----------
        a : Float[Array, " r"]
            Reduced coefficients.

        Returns
        -------
        Array of shape ``shape``
            Lifted state in the dtype of ``a``.

        Raises
        ------
        ValueError
            If ``a`` is not of shape ``(r,)``.
        """
        return _lift(self.basis, a, self.shape)

    def explicit_rhs(self, s: Float[Array, " r"], t: ScalarLike, params: Params) -> Float[Array, " r"]:
        """Return ``V^T W f_e(V a)``.

        Parameters
        ----------
        s : Float[Array, " r"]
            Reduced coefficients ``a``.
        t : ScalarLike
            Time, passed to the FOM.
        params : PyTree
            FOM parameters.

        Returns
        -------
        Float[Array, " r"]
            Reduced explicit tendency in the dtype of ``s``.

        Raises
        ------
        ValueError
            If ``s`` is not of shape ``(r,)``.
        """
        return _project(self.basis, self.weights, self.model.explicit_rhs(self.lift(s), t, params))

    def implicit_rhs(self, s: Float[Array, " r"], t: ScalarLike, params: Params) -> Float[Array, " r"]:
        """Return ``V^T W f_i(V a)``.

        Parameters
        ----------
        s : Float[Array, " r"]
            Reduced coefficients ``a``.
        t : ScalarLike
            Time, passed to the FOM.
        params : PyTree
            FOM parameters.

        Returns
        -------
        Float[Array, " r"]
            Reduced implicit tendency in the dtype of ``s``.

        Raises
        ------
        ValueError
            If ``s`` is not of shape ``(r,)``.
        """
        return _project(self.basis, self.weights, self.model.implicit_rhs(self.lift(s), t, params))

    def max_stable_dt(self, s: Float[Array, " r"], params: Params) -> Scalar:
        """Return the FOM bound at the lifted state, ``model.max_stable_dt(V a)``.

        Parameters
        ----------
        s : Float[Array, " r"]
            Reduced coefficients ``a``.
        params : PyTree
            FOM parameters.

        Returns
        -------
        Scalar
            Time-step bound.
        """
        return self.model.max_stable_dt(self.lift(s), params)

    def conserved_totals(self, s: Float[Array, " r"]) -> Float[Array, " n_cons"]:
        """Return an empty array: the ROM claims no conserved total (contract decision 1).

        Parameters
        ----------
        s : Float[Array, " r"]
            Reduced coefficients ``a``.

        Returns
        -------
        Array of shape (0,)
            Empty, dtype of ``s``.
        """
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return ``model.ops_per_step() + 4 n r`` (projection and lift per step).

        Returns
        -------
        int
            Operation count used for round-off tolerances.
        """
        n, r = self.basis.shape
        return self.model.ops_per_step() + 4 * n * r


def _modes(basis: Float[Array, "n r"], shape: tuple[int, ...]) -> Array:
    """Return the basis columns as states, shape ``(r, *shape)``."""
    return jnp.reshape(basis.T, (basis.shape[1], *shape))


def reduced_quadratic(
    bilinear: Callable[[Array, Array], Array],
    basis: Float[Array, "n r"],
    weights: Float[Array, " n"],
    shape: tuple[int, ...],
) -> Float[Array, "r r r"]:
    r"""Return the reduced tensor ``H[i, j, k] = <phi_i, B(phi_j, phi_k)>_W`` of a bilinear operator.

    Parameters
    ----------
    bilinear : callable
        ``B(u, v)`` on FOM states of shape ``shape``, returning a state of that shape; bilinear in ``(u, v)``.
    basis : Float[Array, "n r"]
        ``W``-orthonormal basis ``V``, columns ``phi_i``.
    weights : Float[Array, " n"]
        Weights ``w`` of the inner product.
    shape : tuple of int
        FOM state shape, ``prod(shape) = n``.

    Returns
    -------
    Float[Array, "r r r"]
        ``H`` in the dtype of ``basis``; for ``f(u) = B(u, u)``, ``V^T W f(V a) = sum_jk H[:, j, k] a_j a_k``.

    Raises
    ------
    ValueError
        If the basis rows differ from ``prod(shape)`` or from ``len(weights)``.

    Notes
    -----
    .. math::

        H_{ijk} = \sum_l w_l \phi_{il} B(\phi_j, \phi_k)_l,

    with ``B(phi_j, phi_k)`` for all ``(j, k)`` built by two nested ``jax.vmap``. Differentiable in ``basis``
    wherever ``B`` is.

    References
    ----------
    - Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
      Systems and Symmetry, 2nd ed., ch. 3. https://doi.org/10.1017/CBO9780511919701

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> h = reduced_quadratic(lambda p, q: p * q, jnp.eye(2), jnp.ones(2), (2,))
    >>> [float(h[0, 0, 0]), float(h[0, 1, 1])]
    [1.0, 0.0]
    """
    n = _check_rows(basis, weights, shape)
    phis = _modes(basis, shape)
    pairs = jax.vmap(lambda p: jax.vmap(lambda q: bilinear(p, q))(phis))(phis)
    b = jnp.reshape(pairs, (*pairs.shape[:2], n))
    return jnp.einsum("li,jkl->ijk", basis, weights.astype(basis.dtype) * b)


def reduced_linear(
    linear: Callable[[Array], Array],
    basis: Float[Array, "n r"],
    weights: Float[Array, " n"],
    shape: tuple[int, ...],
) -> Float[Array, "r r"]:
    r"""Return the reduced matrix ``A[i, j] = <phi_i, L phi_j>_W`` of a linear operator.

    Parameters
    ----------
    linear : callable
        ``L(u)`` on FOM states of shape ``shape``, returning a state of that shape; linear in ``u``.
    basis : Float[Array, "n r"]
        ``W``-orthonormal basis ``V``, columns ``phi_i``.
    weights : Float[Array, " n"]
        Weights ``w`` of the inner product.
    shape : tuple of int
        FOM state shape, ``prod(shape) = n``.

    Returns
    -------
    Float[Array, "r r"]
        ``A = V^T W L V`` in the dtype of ``basis``.

    Raises
    ------
    ValueError
        If the basis rows differ from ``prod(shape)`` or from ``len(weights)``.

    Notes
    -----
    .. math::

        A_{ij} = \sum_l w_l \phi_{il} (L \phi_j)_l,

    with ``L phi_j`` for all ``j`` built by ``jax.vmap``.

    References
    ----------
    - Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
      Systems and Symmetry, 2nd ed., ch. 3. https://doi.org/10.1017/CBO9780511919701

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> [float(x) for x in jnp.diag(reduced_linear(lambda u: 2.0 * u, jnp.eye(2), jnp.ones(2), (2,)))]
    [2.0, 2.0]
    """
    n = _check_rows(basis, weights, shape)
    lphi = jnp.reshape(jax.vmap(linear)(_modes(basis, shape)), (basis.shape[1], n))
    return basis.T @ (weights.astype(basis.dtype)[:, None] * lphi.T)


class GalerkinStepMap(eqx.Module):
    r"""Final. Galerkin projection of a FOM step map: ``a_{k+1} = V^T W F(V a_k)``.

    Parameters
    ----------
    step : callable
        FOM step map ``F`` on states of shape ``shape`` (for example one SSPRK3 step of a fixed ``dt``).
    basis : Float[Array, "n r"]
        ``W``-orthonormal basis ``V``.
    weights : Float[Array, " n"]
        Weights ``w`` of the inner product.
    shape : tuple of int
        FOM state shape (static).

    Raises
    ------
    ValueError
        At construction if the basis rows differ from ``prod(shape)`` or from ``len(weights)``; from ``__call__``
        if ``a`` is not of shape ``(r,)``.

    Notes
    -----
    The discrete-time ROM of contract section 8 P12-C02 (b): for a linear ``F = M`` it is ``V^T W M V``, which
    differs from the RK-integrated continuous ROM (``R(dt V^T W A V) != V^T W R(dt A) V``). For a square basis
    ``V G(a) = F(V a)``. Differentiable wherever ``F`` is.

    References
    ----------
    - Kunisch, K. and Volkwein, S. (2001). Galerkin proper orthogonal decomposition methods for parabolic problems.
      Numer. Math. 90, 117-148. https://doi.org/10.1007/s002110100282

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> g = GalerkinStepMap(step=lambda u: 0.5 * u, basis=jnp.eye(2), weights=jnp.ones(2), shape=(2,))
    >>> [float(x) for x in g(jnp.asarray([2.0, 4.0]))]
    [1.0, 2.0]
    """

    step: Callable[[PyTree], PyTree]
    basis: Float[Array, "n r"]
    weights: Float[Array, " n"]
    shape: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the basis rows against ``shape`` and ``weights``."""
        _check_rows(self.basis, self.weights, self.shape)

    def __call__(self, a: Float[Array, " r"]) -> Float[Array, " r"]:
        """Return ``V^T W F(V a)``.

        Parameters
        ----------
        a : Float[Array, " r"]
            Reduced coefficients.

        Returns
        -------
        Float[Array, " r"]
            Reduced coefficients after one FOM step, dtype of ``a``.

        Raises
        ------
        ValueError
            If ``a`` is not of shape ``(r,)``.
        """
        return _project(self.basis, self.weights, self.step(_lift(self.basis, a, self.shape)))


@functools.cache
def _vorticity_pod(
    shape: tuple[int, int], rank: int, n_snapshots: int, dt: float, nu: float
) -> tuple[Array, Array, Array]:
    """Return ``(V, w, omega0)``: POD (rank ``rank``) of ``n_snapshots + 1`` RK4 snapshots of the vorticity FOM."""
    fom = make_vorticity(shape=shape)
    omega0 = _smoke_state(fom)
    params = {"nu": jnp.asarray(nu, omega0.dtype)}
    stepper = RK4()

    @jax.jit
    def run(s0: Array) -> Array:
        def body(s: Array, _: None) -> tuple[Array, Array]:
            s1, _ss = stepper.step(fom, s, None, 0.0, dt, params)
            return s1, s1

        _, traj = jax.lax.scan(body, s0, None, length=n_snapshots)
        return jnp.concatenate([s0[None], traj], axis=0)

    n = math.prod(shape)
    x = jnp.reshape(run(omega0), (n_snapshots + 1, n)).T
    w = jnp.full((n,), math.prod(fom.grid.spacing), omega0.dtype)
    pod = pod_svd(x, w, rank)
    return pod.modes, pod.weights, omega0


def make_galerkin_vorticity(
    *,
    shape: tuple[int, int] = (16, 16),
    rank: int = 8,
    n_snapshots: int = 32,
    dt: float | int = 0.02,
    nu: float | int = 0.05,
) -> GalerkinROM:
    r"""Return the POD-Galerkin ROM of the doubly periodic vorticity model (registry factory).

    Parameters
    ----------
    shape : tuple of int, optional
        FOM grid (default 16 x 16 on ``[0, 2 pi]^2``).
    rank : int, optional
        Number of POD modes, ``1 <= rank <= min(prod(shape), n_snapshots + 1)`` (default 8).
    n_snapshots : int, optional
        RK4 steps of the snapshot run, ``>= 1``; ``n_snapshots + 1`` snapshots including the initial state
        (default 32).
    dt : float, optional
        Snapshot-run time step, ``> 0`` (default 0.02).
    nu : float, optional
        Snapshot-run viscosity, ``>= 0`` (default 0.05).

    Returns
    -------
    GalerkinROM
        ROM of ``make_vorticity(shape=shape)`` on the ``pod_svd`` basis, ``w = h_x h_y``.

    Raises
    ------
    ValueError
        If ``n_snapshots < 1``, ``dt <= 0``, ``nu < 0`` or ``rank`` is out of range.

    Notes
    -----
    Snapshots: the vorticity row's smoke state (normal key 3, filter ``exp(-|k|^2 / 16)``, zero mean, ``max |omega0|
    = 1``) advanced by ``RK4().step`` in a ``lax.scan`` (contract section 4). The basis is cached per
    configuration (one FOM compile per configuration and process).

    References
    ----------
    - Sirovich, L. (1987). Turbulence and the dynamics of coherent structures, part I. Q. Appl. Math. 45(3),
      561-571. https://doi.org/10.1090/qam/910462
    - Arakawa, A. (1966). Computational design for long-term numerical integration of the equations of fluid
      motion. J. Comput. Phys. 1, 119-143. https://doi.org/10.1016/0021-9991(66)90015-5
    """
    if n_snapshots < 1:
        raise ValueError(f"n_snapshots must be >= 1, got {n_snapshots}")
    if not float(dt) > 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if not float(nu) >= 0.0:
        raise ValueError(f"nu must be >= 0, got {nu}")
    shp = (int(shape[0]), int(shape[1]))
    rmax = min(math.prod(shp), int(n_snapshots) + 1)
    if rank < 1 or rank > rmax:
        raise ValueError(f"rank must satisfy 1 <= rank <= {rmax}, got rank = {rank}")
    v, w, _ = _vorticity_pod(shp, int(rank), int(n_snapshots), float(dt), float(nu))
    return GalerkinROM(model=make_vorticity(shape=shp), basis=v, weights=w, shape=shp)


def _energy_objective(a: Float[Array, " r"]) -> Scalar:
    """Objective ``sum(a^2)`` of a reduced state (used by AD tests)."""
    return jnp.sum(a * a)


def _smoke_case() -> Case:
    """Contract section 4: rank-8 ROM of the 16 x 16 vorticity model, ``a0 = V^T W omega0``, RK4, 8 steps."""
    rom = make_galerkin_vorticity()
    _, _, omega0 = _vorticity_pod((16, 16), 8, 32, 0.02, 0.05)
    a0 = _project(rom.basis, rom.weights, omega0)
    return Case(rom, RK4(), a0, {"nu": 0.05}, 0.02, 8, _energy_objective)


def galerkin_row() -> SolverEntry:
    """Return the registry row ``rom.galerkin.vorticity2d`` (contract section 4).

    Returns
    -------
    SolverEntry
        Metadata ``GalerkinROM.metadata``, factory ``make_galerkin_vorticity`` and the smoke case of section 4.
    """
    return SolverEntry(metadata=GalerkinROM.metadata, factory=make_galerkin_vorticity, smoke_case=_smoke_case)


ROM_ROW = galerkin_row()
"""Registry row ``rom.galerkin.vorticity2d`` (appended to ``cfdlab.registry.entries.ALL``)."""
