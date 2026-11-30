"""cfdlab.rom.dmd: exact DMD, optimized DMD and continuous eigenvalues (Phase 12 section 3.3, build step 3).

Sections: hand values, linear-map identities (Tu et al. 2014, Theorem 1), the optimized-DMD build-time check
(section 16: optimized DMD on noise-free data equals exact DMD's continuous eigenvalues), validation, dtype and
tracing. ``exact_dmd`` and ``optimized_dmd`` are forward-only NumPy float64 setup (section 6: AD not claimed), so
they have no ``check_grads`` or jit case; ``dmd_continuous_eigenvalues`` is a ``jnp`` map and gets the jit, vmap,
dtype and trace checks.

Noise-free data (derived here, rule 1): ``x(t) = Re sum_k phi_k b_k exp(alpha_k t)`` with two conjugate pairs
``alpha = (-0.1 +- 2i, -0.3 +- 0.7i)`` and complex modes in conjugate pairs, so ``x(t) = sum_k phi_k b_k
exp(alpha_k t)`` exactly (the sum is real), the data span is 4-dimensional and consecutive samples obey ``x_{j+1} =
M x_j`` on that span with the eigenvalues ``exp(alpha_k dt)``.

Round-off scale (section 8 P12-C03 convention): ``kappa_2(X_r) max |lambda|`` with ``X_r`` the rank-``r`` part of
the data, ``n_ops = n m``.

Measured runtime (loaded laptop, 2026-11-28): 32 cases in 48 to 65 s wall (most of it session start-up and
collection); the first optimized-DMD case, which compiles the Levenberg-Marquardt solve, took 9.96 s and 12.46 s on
two runs and is marked slow by measurement (section 14); every other case is under 5.1 s.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from cfdlab.rom.dmd import DMDResult, dmd_continuous_eigenvalues, exact_dmd, optimized_dmd
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_ALPHA = np.array([-0.1 + 2.0j, -0.1 - 2.0j, -0.3 + 0.7j, -0.3 - 0.7j])
_N, _M, _DT = 6, 40, 0.1


def _modes_amps() -> tuple[np.ndarray, np.ndarray]:
    """Conjugate-pair modes (6 x 4) and amplitudes of the noise-free data."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal((_N, 2)) + 1j * rng.standard_normal((_N, 2))
    modes = np.stack([v[:, 0], v[:, 0].conj(), v[:, 1], v[:, 1].conj()], axis=1)
    amps = np.array([1.0 + 0.5j, 1.0 - 0.5j, 0.7 - 0.2j, 0.7 + 0.2j])
    return modes, amps


def _signal(times: np.ndarray) -> np.ndarray:
    """Real snapshots ``x(t_j) = sum_k phi_k b_k exp(alpha_k (t_j - t_0))`` (columns)."""
    modes, amps = _modes_amps()
    tau = times - times[0]
    return np.real(modes @ (amps[:, None] * np.exp(_ALPHA[:, None] * tau[None, :])))


def _set_distance(a: Any, b: Any) -> float:
    """Two-sided nearest-neighbour (Hausdorff) distance between two finite sets of complex numbers."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    dist = np.abs(a[:, None] - b[None, :])
    return float(max(dist.min(axis=1).max(), dist.min(axis=0).max()))


def _kappa_r(x: np.ndarray, r: int) -> float:
    """2-norm condition number of the rank-``r`` truncation of ``x``."""
    s = np.linalg.svd(x, compute_uv=False)
    return float(s[0] / s[r - 1])


def _unchecked(fn: Any) -> Any:
    """Return the body without the jaxtyping/beartype wrapper of the pytest hook (reaches the ValueError checks).

    Shape rules (``x`` not 2-D, ``y.shape != x.shape``, ``times`` not ``(m,)``) are also enforced by the shape
    annotations, so the hooked call raises TypeCheckError first (Phase 11 amendment 10 precedent).
    """
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _uniform() -> tuple[np.ndarray, np.ndarray]:
    """Uniform times ``dt * j`` and the noise-free snapshots."""
    times = _DT * np.arange(_M)
    return times, _signal(times)


# ---------------------------------------------------------------- hand values


def test_exact_dmd_hand_diagonal():
    """X = I, Y = diag(0.5, 2): A~ = Y, eigenvalues (2, 0.5) by descending modulus, modes Y w / lambda = e_2, e_1.

    The first snapshot e_1 has amplitudes (0, 1) in that mode basis; every operation is exact in binary.
    """
    res = exact_dmd(jnp.eye(2), jnp.diag(jnp.asarray([0.5, 2.0])))
    assert isinstance(res, DMDResult)
    assert res.eigenvalues.shape == (2,)
    assert res.modes.shape == (2, 2)
    assert res.amplitudes.shape == (2,)
    assert res.eigenvalues.dtype == jnp.complex128
    assert_array_roundoff(res.eigenvalues, np.array([2.0, 0.5]), n_ops=8, dtype=np.float64, label="hand eig")
    assert_array_roundoff(res.modes, np.array([[0.0, 1.0], [1.0, 0.0]]), n_ops=8, dtype=np.float64, label="hand modes")
    assert_array_roundoff(res.amplitudes, np.array([0.0, 1.0]), n_ops=8, dtype=np.float64, label="hand amps")


def test_continuous_eigenvalues_hand():
    """log(lambda) / dt on the principal branch: (e, 1, i) with dt = 0.5 gives (2, 0, i pi)."""
    res = DMDResult(
        eigenvalues=jnp.asarray([np.e, 1.0, 1.0j]),
        modes=jnp.eye(3, dtype=jnp.complex128),
        amplitudes=jnp.ones(3, jnp.complex128),
    )
    alpha = dmd_continuous_eigenvalues(res, 0.5)
    assert alpha.shape == (3,)
    assert alpha.dtype == jnp.complex128
    assert_array_roundoff(alpha, np.array([2.0, 0.0, 1j * np.pi]), n_ops=4, dtype=np.float64, label="log hand")


# ---------------------------------------------------------------- linear-map identities


def _linear_map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``M = P D P^{-1}`` with known real eigenvalues D, its eigenvalues, and full-rank data ``X`` (6 x 20)."""
    rng = np.random.default_rng(1)
    lam = np.array([1.0, 0.9, -0.8, 0.5, 0.3, -0.1])
    p = rng.standard_normal((6, 6)) + 3.0 * np.eye(6)
    m_mat = p @ np.diag(lam) @ np.linalg.inv(p)
    return m_mat, lam, rng.standard_normal((6, 20))


def test_exact_dmd_recovers_map_eigenpairs():
    """Tu et al. (2014) Theorem 1: Y = M X with rank X = n gives the eigenvalues and eigenvectors of M.

    The residual ||M phi - lambda phi|| of unit-norm modes is at round-off with scale ||M||_2 kappa_2(X).
    """
    m_mat, lam, x = _linear_map()
    res = exact_dmd(jnp.asarray(x), jnp.asarray(m_mat @ x))
    kappa = _kappa_r(x, 6)
    d = _set_distance(res.eigenvalues, lam)
    assert_roundoff(d, scale=kappa * float(np.max(np.abs(lam))), n_ops=6 * 20, dtype=np.float64, label="map eig")
    phi = np.asarray(res.modes)
    phi = phi / np.linalg.norm(phi, axis=0)
    resid = float(np.max(np.abs(m_mat @ phi - phi * np.asarray(res.eigenvalues)[None, :])))
    scale = kappa * float(np.linalg.norm(m_mat, 2))
    assert_roundoff(resid, scale=scale, n_ops=6 * 20, dtype=np.float64, label="map eigvec")


def test_exact_dmd_several_trajectories():
    """Paired columns may come from several trajectories: two 10-step runs of M concatenated give the same set."""
    m_mat, lam, x = _linear_map()
    traj = []
    for start in (x[:, 0], x[:, 1]):
        cols = [start]
        for _ in range(10):
            cols.append(m_mat @ cols[-1])
        traj.append(np.stack(cols, axis=1))
    xx = np.concatenate([t[:, :-1] for t in traj], axis=1)
    yy = np.concatenate([t[:, 1:] for t in traj], axis=1)
    res = exact_dmd(jnp.asarray(xx), jnp.asarray(yy))
    d = _set_distance(res.eigenvalues, lam)
    kappa = _kappa_r(xx, 6)
    assert_roundoff(d, scale=kappa * float(np.max(np.abs(lam))), n_ops=6 * 20, dtype=np.float64, label="two traj")


def test_exact_dmd_rank_truncation_and_reconstruction():
    """Rank-4 noise-free data: rank=4 and rank=None (numerical rank) give exp(alpha dt).

    x_j = Phi diag(b) lambda^j reproduces every snapshot (the data lie in the span of the 4 modes).
    """
    times, x = _uniform()
    lam_true = np.exp(_ALPHA * _DT)
    scale = _kappa_r(x, 4) * float(np.max(np.abs(lam_true)))
    for rank in (4, None):
        res = exact_dmd(jnp.asarray(x[:, :-1]), jnp.asarray(x[:, 1:]), rank=rank)
        assert res.eigenvalues.shape == (4,)
        d = _set_distance(res.eigenvalues, lam_true)
        assert_roundoff(d, scale=scale, n_ops=_N * _M, dtype=np.float64, label=f"rank {rank} eig")
    res = exact_dmd(jnp.asarray(x[:, :-1]), jnp.asarray(x[:, 1:]), rank=4)
    powers = np.asarray(res.eigenvalues)[:, None] ** np.arange(_M)[None, :]
    recon = np.asarray(res.modes) @ (np.asarray(res.amplitudes)[:, None] * powers)
    assert_array_roundoff(recon, x, n_ops=_N * _M * 4, dtype=np.float64, label="exact recon")
    assert times.shape == (_M,)


def test_eigenvalues_sorted_by_modulus():
    """Output order is deterministic: non-increasing modulus (a stable sort of the computed moduli)."""
    _, x = _uniform()
    lam = np.asarray(exact_dmd(jnp.asarray(x[:, :-1]), jnp.asarray(x[:, 1:]), rank=4).eigenvalues)
    assert bool(np.all(np.diff(np.abs(lam)) <= 0.0))
    assert float(np.abs(lam[0])) > float(np.abs(lam[3]))


# ---------------------------------------------------------------- optimized DMD


@pytest.mark.slow
def test_optimized_equals_exact_continuous_eigenvalues():
    """Build-time check (section 16): optimized DMD equals exact DMD's continuous eigenvalues on noise-free data.

    Optimized DMD: Askham and Kutz (2018), variable projection, Levenberg-Marquardt at the section 3.3 tolerances
    initialized from exact DMD of the consecutive pairs.

    Both are exact for this data (zero residual at the true alpha), so the difference is round-off; the scale is
    ``kappa_2(X_4) max |alpha|`` (C03 convention) with ``n_ops = n m``.
    """
    times, x = _uniform()
    exact = exact_dmd(jnp.asarray(x[:, :-1]), jnp.asarray(x[:, 1:]), rank=4)
    opt = optimized_dmd(jnp.asarray(x), jnp.asarray(times), 4)
    a_exact = dmd_continuous_eigenvalues(exact, _DT)
    a_opt = dmd_continuous_eigenvalues(opt, _DT)
    scale = _kappa_r(x, 4) * float(np.max(np.abs(_ALPHA)))
    d = _set_distance(a_opt, a_exact)
    assert_roundoff(d, scale=scale, n_ops=_N * _M, dtype=np.float64, label="optdmd vs exact")
    assert_roundoff(_set_distance(a_opt, _ALPHA), scale=scale, n_ops=_N * _M, dtype=np.float64, label="optdmd true")


def test_optimized_reconstruction():
    """The fitted model x(t_j) = Phi diag(b) exp(alpha (t_j - t_0)) reproduces the noise-free snapshots.

    Zero residual of the separable least-squares problem (Golub and Pereyra 2003); modes have unit 2-norm.
    """
    times, x = _uniform()
    opt = optimized_dmd(jnp.asarray(x), jnp.asarray(times), 4)
    alpha = np.asarray(dmd_continuous_eigenvalues(opt, _DT))
    phi_t = np.exp(alpha[:, None] * (times - times[0])[None, :])
    recon = np.asarray(opt.modes) @ (np.asarray(opt.amplitudes)[:, None] * phi_t)
    assert_array_roundoff(recon, x, n_ops=_N * _M * 4, dtype=np.float64, label="optdmd recon")
    assert_array_roundoff(
        np.linalg.norm(np.asarray(opt.modes), axis=0), np.ones(4), n_ops=_N, dtype=np.float64, label="unit modes"
    )


def test_optimized_nonuniform_times_with_init():
    """Variable projection needs no uniform sampling: jittered times, ``init`` = alpha + 0.05 (1 + i), returns alpha.

    Eigenvalues are exp(alpha (t_1 - t_0)), so dmd_continuous_eigenvalues(res, t_1 - t_0) = alpha.
    """
    rng = np.random.default_rng(7)
    times = np.sort(_DT * (np.arange(_M) + 0.3 * rng.uniform(-1.0, 1.0, _M)))
    x = _signal(times)
    init = jnp.asarray(_ALPHA + 0.05 * (1.0 + 1.0j))
    opt = optimized_dmd(jnp.asarray(x), jnp.asarray(times), 4, init=init)
    alpha = dmd_continuous_eigenvalues(opt, float(times[1] - times[0]))
    scale = _kappa_r(x, 4) * float(np.max(np.abs(_ALPHA)))
    assert_roundoff(_set_distance(alpha, _ALPHA), scale=scale, n_ops=_N * _M, dtype=np.float64, label="nonuniform")


def test_optimized_not_converged_raises():
    """One Levenberg-Marquardt step from a far initial guess cannot meet the section 3.3 LM tolerances: RuntimeError."""
    times, x = _uniform()
    with pytest.raises(RuntimeError, match="did not converge"):
        optimized_dmd(jnp.asarray(x), jnp.asarray(times), 4, init=jnp.asarray(_ALPHA + 0.5), max_steps=1)


# ---------------------------------------------------------------- validation

_X23 = jnp.asarray(np.arange(6.0).reshape(2, 3) + np.eye(2, 3))


@pytest.mark.parametrize(
    ("rule", "field", "kwargs"),
    [
        ("x_not_2d", "x", {"x": jnp.ones(3), "y": jnp.ones(3)}),
        ("shape_mismatch", "y", {"x": _X23, "y": jnp.ones((2, 4))}),
        ("rank_below_1", "rank", {"x": _X23, "y": _X23, "rank": 0}),
        ("rank_above_min_dim", "rank", {"x": _X23, "y": _X23, "rank": 3}),
        ("zero_data", "x", {"x": jnp.zeros((2, 3)), "y": jnp.zeros((2, 3))}),
    ],
)
def test_invalid_config_raises_exact(rule: str, field: str, kwargs: dict[str, Any]):
    """Section 3.3 exact_dmd rules: 2-D x, y.shape == x.shape, 1 <= rank <= min(n, m), nonzero data."""
    del rule
    with pytest.raises((ValueError, TypeCheckError)):
        exact_dmd(**kwargs)
    with pytest.raises(ValueError, match=rf"^{field}\b"):
        _unchecked(exact_dmd)(**kwargs)


_T5 = jnp.asarray(0.1 * np.arange(5.0))
_S35 = jnp.asarray(np.random.default_rng(3).standard_normal((3, 5)))


@pytest.mark.parametrize(
    ("rule", "field", "kwargs"),
    [
        ("snapshots_not_2d", "snapshots", {"snapshots": jnp.ones(5), "times": _T5, "rank": 1}),
        ("times_shape", "times", {"snapshots": _S35, "times": _T5[:4], "rank": 1}),
        ("too_few_snapshots", "snapshots", {"snapshots": _S35[:, :1], "times": _T5[:1], "rank": 1}),
        ("times_not_increasing", "times", {"snapshots": _S35, "times": _T5[::-1], "rank": 1}),
        ("rank_below_1", "rank", {"snapshots": _S35, "times": _T5, "rank": 0}),
        ("rank_above_min_dim", "rank", {"snapshots": _S35, "times": _T5, "rank": 4}),
        ("init_shape", "init", {"snapshots": _S35, "times": _T5, "rank": 2, "init": jnp.ones(3, jnp.complex128)}),
        ("max_steps_below_1", "max_steps", {"snapshots": _S35, "times": _T5, "rank": 1, "max_steps": 0}),
    ],
)
def test_invalid_config_raises_optimized(rule: str, field: str, kwargs: dict[str, Any]):
    """Section 3.3 optimized_dmd ValueError rules.

    2-D snapshots, times shape (m,), m >= 2, strictly increasing times, 1 <= rank <= min(n, m - 1), init shape
    (rank,), max_steps >= 1.
    """
    del rule
    with pytest.raises((ValueError, TypeCheckError)):
        optimized_dmd(**kwargs)
    with pytest.raises(ValueError, match=rf"^{field}\b"):
        _unchecked(optimized_dmd)(**kwargs)


@pytest.mark.parametrize("dt", [0.0, -0.1, 0])
def test_invalid_config_raises_dt(dt: float | int):
    """dmd_continuous_eigenvalues rule: dt > 0 (log(lambda) / dt)."""
    res = DMDResult(
        eigenvalues=jnp.ones(1, jnp.complex128),
        modes=jnp.ones((1, 1), jnp.complex128),
        amplitudes=jnp.ones(1, jnp.complex128),
    )
    with pytest.raises(ValueError, match=r"^dt\b"):
        dmd_continuous_eigenvalues(res, dt)


def test_int_config_accepted():
    """Integer rank, max_steps and dt are the declared types: dt = 1 gives log(lambda) exactly as with dt = 1.0."""
    _, x = _uniform()
    res = exact_dmd(jnp.asarray(x[:, :-1]), jnp.asarray(x[:, 1:]), rank=4)
    a_int = dmd_continuous_eigenvalues(res, 1)
    a_flt = dmd_continuous_eigenvalues(res, 1.0)
    assert bool(jnp.all(a_int == a_flt))
    times = jnp.asarray(_DT * np.arange(_M))
    opt = optimized_dmd(jnp.asarray(x), times, 4, max_steps=50)
    assert opt.eigenvalues.shape == (4,)


# ---------------------------------------------------------------- dtype, jit, vmap, tracing


def test_float32_input_gives_complex128():
    """float32 data are decomposed in float64 NumPy (section 2.2): complex128 results, float32-accurate values."""
    res = exact_dmd(jnp.eye(2, dtype=jnp.float32), jnp.diag(jnp.asarray([0.5, 2.0], jnp.float32)))
    assert res.eigenvalues.dtype == jnp.complex128
    assert res.modes.dtype == jnp.complex128
    assert_array_roundoff(res.eigenvalues, np.array([2.0, 0.5]), n_ops=8, dtype=np.float32, label="f32 eig")


@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
def test_continuous_eigenvalues_dtype_and_jit(dtype: Any):
    """dmd_continuous_eigenvalues keeps complex64 / complex128 and jit equals eager (same jnp.log)."""
    lam = jnp.asarray([0.9 + 0.1j, -0.5 + 0.0j, 1.0j], dtype)
    res = DMDResult(eigenvalues=lam, modes=jnp.eye(3, dtype=dtype), amplitudes=jnp.ones(3, dtype))
    eager = dmd_continuous_eigenvalues(res, 0.25)
    jitted = jax.jit(lambda r: dmd_continuous_eigenvalues(r, 0.25))(res)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=4, dtype=dtype, label=f"jit {jnp.dtype(dtype).name}")


def test_continuous_eigenvalues_vmap():
    """Vmap over a batch of results (leaves stacked by jax.tree.map) equals the per-result elementwise log."""
    lam = jnp.asarray([[0.9 + 0.1j, 0.5], [2.0, -1.0 + 0.5j]])
    singles = [
        DMDResult(eigenvalues=e, modes=jnp.ones((1, 2), jnp.complex128), amplitudes=jnp.ones_like(e)) for e in lam
    ]
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *singles)
    out = jax.vmap(lambda r: dmd_continuous_eigenvalues(r, 0.5))(batch)
    assert out.shape == (2, 2)
    ref = np.log(np.asarray(lam)) / 0.5
    assert_array_roundoff(out, ref, n_ops=4, dtype=np.float64, label="vmap log")


def test_continuous_eigenvalues_no_retrace():
    """Repeated jitted calls with the same shapes compile once (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(r: DMDResult) -> Any:
        return dmd_continuous_eigenvalues(r, 0.5)

    for k in range(3):
        lam = jnp.asarray([1.0 + 0.1j * k, 0.5])
        f(DMDResult(eigenvalues=lam, modes=jnp.ones((1, 2), jnp.complex128), amplitudes=jnp.ones_like(lam)))
