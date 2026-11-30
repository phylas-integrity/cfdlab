"""cfdlab.rom.pod: proper orthogonal decomposition in a weighted inner product (P12-C01 gate file).

Laws (Sirovich 1987, https://doi.org/10.1090/qam/910462; Holmes, Lumley, Berkooz and Rowley 2012, ch. 3,
https://doi.org/10.1017/CBO9780511919701): the SVD of ``W^{1/2} X`` gives ``W``-orthonormal POD modes
``V^T W V = I``; the Frobenius identity ``sum_k sigma_k^2 = ||X||_W^2``; ``V V^T W x = x`` for every column when
``V`` spans the column space; the method of snapshots (``eigh`` of ``K = X^T W X``) has eigenvalues
``lambda_k = sigma_k^2``.

Trajectory T1 (contract section 8): ``make_vorticity(shape=(16, 16))``, ``nu = 0.05``, ``omega0 = real(ifft2(
fft2(normal(key(3), (16, 16))) * 0.3)) + 0.2``, 63 RK4 steps of ``dt = 0.02``, 64 snapshots (``n = 256``,
``m = 64``), ``w = h^2 = (2 pi / 16)^2``. Round-off scales are the summed magnitudes of the cancelling terms,
computed here; ``n_ops = n m = 16384`` (contract section 8 P12-C01 table).

Measured runtime (loaded laptop): see the commit message of step 1.
"""

import functools
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.incompressible.vorticity import make_vorticity
from cfdlab.rom.pod import (
    POD,
    discarded_energy,
    energy_fraction,
    pod_snapshots,
    pod_svd,
    project,
    reconstruct,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.explicit import RK4

pytestmark = pytest.mark.unit

N_OPS = 16384  # n m on T1 (contract section 8 P12-C01)


@functools.cache
def _t1() -> tuple[jax.Array, jax.Array]:
    """Snapshot matrix ``X`` (256 x 64) of trajectory T1 and the weights ``w = h^2`` (contract section 8)."""
    model = make_vorticity(shape=(16, 16))
    params = {"nu": jnp.asarray(0.05)}
    raw = jax.random.normal(jax.random.key(3), (16, 16), jnp.float64)
    omega0 = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(raw) * 0.3)) + 0.2
    stepper = RK4()
    dt = 0.02

    @jax.jit
    def run(s0: jax.Array) -> jax.Array:
        def body(s: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            s1, _ss = stepper.step(model, s, None, 0.0, dt, params)
            return s1, s1

        _, traj = jax.lax.scan(body, s0, None, length=63)
        return jnp.concatenate([s0[None], traj], axis=0)

    traj = run(omega0)
    x = traj.reshape(64, 256).T
    h = 2.0 * math.pi / 16.0
    return x, jnp.full((256,), h * h, jnp.float64)


def _hand() -> tuple[jax.Array, jax.Array]:
    """Return the hand case ``X = I_2``, ``w = (1, 4)``.

    ``W^{1/2} X = diag(1, 2)``, so ``sigma = (2, 1)`` and ``|V| = [[0, 1], [1/2, 0]]`` (``V = U / sqrt(w)`` with
    ``U`` a signed permutation).
    """
    return jnp.eye(2, dtype=jnp.float64), jnp.asarray([1.0, 4.0])


def _wgram(v: Any, w: Any) -> np.ndarray:
    """Return ``V^T W V`` in float64 NumPy."""
    vv, ww = np.asarray(v, np.float64), np.asarray(w, np.float64)
    return vv.T @ (ww[:, None] * vv)


# ---------------------------------------------------------------- hand case


@pytest.mark.parametrize("method", [pod_svd, pod_snapshots], ids=["svd", "snapshots"])
def test_hand_case(method):
    """Hand-computable POD of ``X = I_2`` in ``W = diag(1, 4)``: ``sigma = (2, 1)``, ``|V| = [[0, 1], [1/2, 0]]``."""
    x, w = _hand()
    pod = method(x, w)
    assert isinstance(pod, POD)
    assert_array_roundoff(pod.singular_values, jnp.asarray([2.0, 1.0]), n_ops=8, dtype="float64", label="hand sigma")
    assert_array_roundoff(
        jnp.abs(pod.modes), jnp.asarray([[0.0, 1.0], [0.5, 0.0]]), n_ops=8, dtype="float64", label="hand |V|"
    )
    assert_array_roundoff(_wgram(pod.modes, w), np.eye(2), n_ops=8, dtype="float64", label="hand V^T W V")
    assert bool(jnp.array_equal(pod.weights, w))


def test_hand_project_reconstruct():
    """Full-basis projection of ``u = (1, 1)``: ``|a| = |V^T W u| = (2, 1)`` and ``V a = u`` (hand case)."""
    x, w = _hand()
    pod = pod_svd(x, w)
    u = jnp.asarray([1.0, 1.0])
    a = project(pod, u)
    assert_array_roundoff(jnp.abs(a), jnp.asarray([2.0, 1.0]), n_ops=8, dtype="float64", label="hand |a|")
    assert_array_roundoff(reconstruct(pod, a, (2,)), u, n_ops=8, dtype="float64", label="hand V a")
    assert project(pod, u, r=1).shape == (1,)
    assert project(pod, u, r=0).shape == (0,)


def test_hand_energies():
    """Discarded energy ``sum_{k > r} sigma_k^2`` = 5, 1, 0 and cumulative fraction (4/5, 1) for ``sigma = (2, 1)``."""
    x, w = _hand()
    pod = pod_svd(x, w)
    got = [float(discarded_energy(pod, r)) for r in (0, 1, 2)]
    assert_array_roundoff(np.asarray(got), np.asarray([5.0, 1.0, 0.0]), n_ops=8, dtype="float64", label="hand E_r")
    assert float(discarded_energy(pod, 2)) == 0.0
    assert_array_roundoff(energy_fraction(pod), jnp.asarray([0.8, 1.0]), n_ops=8, dtype="float64", label="hand frac")


def test_discarded_energy_index_arithmetic():
    """``discarded_energy(pod, r) == sum(sigma[r:]^2)`` exactly for every ``r`` (index arithmetic, k > r 1-based)."""
    x, w = _t1()
    pod = pod_svd(x, w)
    s = pod.singular_values
    for r in range(s.shape[0] + 1):
        assert float(discarded_energy(pod, r)) == float(jnp.sum(jnp.square(s[r:])))
    frac = energy_fraction(pod)
    assert frac.shape == s.shape
    assert bool(jnp.all(jnp.diff(frac) >= 0.0))
    assert_roundoff(float(frac[-1]) - 1.0, scale=1.0, n_ops=N_OPS, dtype="float64", label="energy_fraction[-1]")


# ---------------------------------------------------------------- P12-C01 on T1


def test_t1_svd_orthonormality():
    """``V^T W V = I`` for the 64 SVD POD modes of T1 (scale 1: Cauchy-Schwarz bound of ``sum w |v_i v_j|``)."""
    x, w = _t1()
    pod = pod_svd(x, w)
    assert pod.modes.shape == (256, 64)
    defect = float(np.max(np.abs(_wgram(pod.modes, w) - np.eye(64))))
    assert_roundoff(defect, scale=1.0, n_ops=N_OPS, dtype="float64", label="C01 pod_svd V^T W V - I")


def test_t1_energy_identity():
    """Frobenius identity ``sum_k sigma_k^2 = ||X||_W^2 = sum_ij w_i X_ij^2`` on T1 (scale ``||X||_W^2``)."""
    x, w = _t1()
    pod = pod_svd(x, w)
    xx, ww = np.asarray(x), np.asarray(w)
    norm2 = float(np.sum(ww[:, None] * xx * xx))
    defect = float(np.sum(np.asarray(pod.singular_values) ** 2)) - norm2
    assert_roundoff(defect, scale=norm2, n_ops=N_OPS, dtype="float64", label="C01 energy sum sigma^2 - ||X||_W^2")


def test_t1_full_basis_reconstruction():
    """``V (V^T W X) = X`` for every snapshot (V spans the column space); scale ``max_ij sum_k |V_ik| |c_kj|``."""
    x, w = _t1()
    pod = pod_svd(x, w)
    c = jax.vmap(lambda col: project(pod, col), in_axes=1, out_axes=1)(x)
    xr = jax.vmap(lambda a: reconstruct(pod, a, (256,)), in_axes=1, out_axes=1)(c)
    scale = float(np.max(np.abs(np.asarray(pod.modes)) @ np.abs(np.asarray(c))))
    defect = float(np.max(np.abs(np.asarray(xr) - np.asarray(x))))
    assert_roundoff(defect, scale=scale, n_ops=N_OPS, dtype="float64", label="C01 full-basis V V^T W X - X")


def test_t1_snapshots_eigenvalues_match_svd():
    """Method of snapshots: ``lambda_k(X^T W X) = sigma_k^2(W^{1/2} X)`` over its numerical rank (scale sigma_1^2)."""
    x, w = _t1()
    ps, pv = pod_snapshots(x, w), pod_svd(x, w)
    r_s = ps.singular_values.shape[0]
    assert 1 <= r_s <= 64
    lam = np.asarray(ps.singular_values) ** 2
    sig2 = np.asarray(pv.singular_values[:r_s]) ** 2
    defect = float(np.max(np.abs(lam - sig2)))
    assert_roundoff(defect, scale=float(sig2[0]), n_ops=N_OPS, dtype="float64", label="C01 lambda_k - sigma_k^2")
    # the retained eigenvalues are above rank_tol * lambda_max (section 2.2) and the cut is at the first one below
    assert float(lam[-1]) > 1e-10 * float(lam[0])
    if r_s < 64:
        assert float(np.asarray(pv.singular_values[r_s]) ** 2) <= 1e-10 * float(sig2[0])


def test_t1_snapshots_orthonormality():
    """``V^T W V = I`` for the snapshot modes, with the amplified scale ``lambda_1 / lambda_{r_s}``.

    The scale is the round-off amplification of ``Lambda^{-1/2}`` (build-time check of contract section 16).
    """
    x, w = _t1()
    ps = pod_snapshots(x, w)
    r_s = ps.singular_values.shape[0]
    lam = np.asarray(ps.singular_values) ** 2
    scale = float(lam[0] / lam[-1])
    defect = float(np.max(np.abs(_wgram(ps.modes, w) - np.eye(r_s))))
    assert_roundoff(defect, scale=scale, n_ops=N_OPS, dtype="float64", label=f"C01 pod_snapshots V^T W V - I r={r_s}")


# ---------------------------------------------------------------- unit checklist


def _small() -> tuple[POD, jax.Array]:
    """Return a rank-3 POD of 3 random snapshots on a 4 x 2 state (key 0) and a test state."""
    x = jax.random.normal(jax.random.key(0), (8, 3), jnp.float64)
    w = jnp.linspace(0.5, 2.0, 8)
    return pod_svd(x, w), jax.random.normal(jax.random.key(1), (4, 2), jnp.float64)


def test_shapes_dtypes_and_rank():
    """Shape contract: ``pod_svd`` keeps ``min(n, m)`` or ``rank`` columns; outputs are float64 jax arrays."""
    x = jax.random.normal(jax.random.key(0), (8, 3), jnp.float64)
    w = jnp.ones((8,))
    for method in (pod_svd, pod_snapshots):
        pod = method(x, w)
        assert pod.modes.shape == (8, 3)
        assert pod.singular_values.shape == (3,)
        assert pod.weights.shape == (8,)
        assert pod.modes.dtype == pod.singular_values.dtype == jnp.float64
        assert bool(jnp.all(jnp.diff(pod.singular_values) <= 0.0))
        assert bool(jnp.all(pod.singular_values >= 0.0))
        low = method(x, w, rank=2)
        assert low.modes.shape == (8, 2)
        assert low.singular_values.shape == (2,)
        assert bool(jnp.array_equal(low.singular_values, pod.singular_values[:2]))
    pod, u = _small()
    assert project(pod, u).shape == (3,)
    assert project(pod, u, r=2).shape == (2,)
    assert reconstruct(pod, project(pod, u, r=2), (4, 2)).shape == (4, 2)


def test_vmap_project():
    """Linearity under ``jax.vmap``: ``project`` over a batch equals ``V^T W U`` column by column (linear map)."""
    pod, _ = _small()
    batch = jax.random.normal(jax.random.key(2), (5, 4, 2), jnp.float64)
    got = jax.vmap(lambda u: project(pod, u))(batch)
    ref = (np.asarray(pod.modes).T @ (np.asarray(pod.weights)[:, None] * np.asarray(batch).reshape(5, 8).T)).T
    assert got.shape == (5, 3)
    assert_array_roundoff(got, ref, n_ops=16, dtype="float64", label="vmap project")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract and jit/eager agreement of ``project`` and ``reconstruct``.

    float32 stays float32 and float64 stays float64; jitted equals eager to round-off (XLA may fuse the weighted
    sum differently).
    """
    pod, u = _small()
    u = u.astype(dtype)
    a = project(pod, u)
    assert a.dtype == dtype
    v = reconstruct(pod, a, (4, 2))
    assert v.dtype == dtype
    aj = eqx.filter_jit(project)(pod, u)
    vj = eqx.filter_jit(reconstruct)(pod, a, (4, 2))
    assert aj.dtype == vj.dtype == dtype
    assert_array_roundoff(aj, a, n_ops=16, dtype=dtype, label=f"jit project {jnp.dtype(dtype).name}")
    assert_array_roundoff(vj, v, n_ops=16, dtype=dtype, label=f"jit reconstruct {jnp.dtype(dtype).name}")


def test_check_grads():
    """``project`` and ``reconstruct`` are linear maps: forward and reverse derivatives match differences (order 1)."""
    pod, u = _small()
    a = project(pod, u)
    check_grads(lambda z: project(pod, jnp.asarray(z)), (u,), order=1, modes=("fwd", "rev"))
    check_grads(lambda z: reconstruct(pod, jnp.asarray(z), (4, 2)), (a,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""
    pod, u = _small()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def roundtrip(p: POD, z: jax.Array) -> jax.Array:
        return reconstruct(p, project(p, z), (4, 2))

    first = roundtrip(pod, u)
    second = roundtrip(pod, 2.0 * u)
    assert first.shape == second.shape == (4, 2)


def test_int_config_accepted():
    """Python int ``rank`` and ``r`` are accepted.

    ``rank = min(n, m)`` equals the default bitwise and ``r = rank`` equals ``r = None``.
    """
    x = jax.random.normal(jax.random.key(0), (8, 3), jnp.float64)
    w = jnp.ones((8,))
    for method in (pod_svd, pod_snapshots):
        assert bool(jnp.array_equal(method(x, w, rank=3).modes, method(x, w).modes))
    pod, u = _small()
    assert bool(jnp.array_equal(project(pod, u, r=3), project(pod, u)))
    assert float(discarded_energy(pod, 3)) == 0.0


def _unchecked(fn: Any) -> Any:
    """Return the body without the jaxtyping/beartype wrapper of the pytest hook (reaches the ValueError checks)."""
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _x83() -> jax.Array:
    return jax.random.normal(jax.random.key(0), (8, 3), jnp.float64)


_W8 = jnp.ones((8,))
_DUP = jnp.concatenate([_x83()[:, :1], 2.0 * _x83()[:, :1], _x83()[:, 1:2]], axis=1)  # numerical rank 2

INVALID: dict[str, tuple[Any, str]] = {
    "weights_zero_svd": (lambda: pod_svd(_x83(), _W8.at[3].set(0.0)), "weights"),
    "weights_negative_snapshots": (lambda: pod_snapshots(_x83(), _W8.at[0].set(-1.0)), "weights"),
    "rows_mismatch_svd": (lambda: _unchecked(pod_svd)(_x83(), jnp.ones((7,))), "rows"),
    "rows_mismatch_snapshots": (lambda: _unchecked(pod_snapshots)(_x83(), jnp.ones((9,))), "rows"),
    "rank_zero": (lambda: pod_svd(_x83(), _W8, rank=0), "rank"),
    "rank_above_min_nm": (lambda: pod_svd(_x83(), _W8, rank=4), "rank"),
    "rank_above_numerical_snapshots": (lambda: pod_snapshots(_DUP, _W8, rank=3), "numerical rank"),
    "project_r_negative": (lambda: project(_small()[0], _small()[1], r=-1), "r"),
    "project_r_above_rank": (lambda: project(_small()[0], _small()[1], r=4), "r"),
    "project_state_size": (lambda: project(_small()[0], jnp.ones((3, 2))), "size"),
    "reconstruct_r_above_rank": (lambda: reconstruct(_small()[0], jnp.ones((4,)), (4, 2)), "r"),
    "reconstruct_shape_size": (lambda: reconstruct(_small()[0], jnp.ones((3,)), (3, 2)), "shape"),
    "discarded_r_above_rank": (lambda: discarded_energy(_small()[0], 4), "r"),
    "discarded_r_negative": (lambda: discarded_energy(_small()[0], -1), "r"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of contract section 3.1 raise ValueError naming the offending field."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


@pytest.mark.parametrize("method", [pod_svd, pod_snapshots], ids=["svd", "snapshots"])
def test_rows_mismatch_hooked_call_raises(method):
    """Under the jaxtyping hook the shared axis ``n`` rejects mismatched rows first (TypeCheckError or ValueError)."""
    with pytest.raises((ValueError, TypeCheckError)):
        method(_x83(), jnp.ones((7,)))
