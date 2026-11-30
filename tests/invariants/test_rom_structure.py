"""Galerkin ROM keeps the skew-symmetry of the reduced convective operator (P12-C04).

Law (Arakawa 1966): the Arakawa Jacobian satisfies ``sum_l omega_l J_l(psi, omega) = 0`` for all ``psi, omega``
and is linear in ``omega``, so polarization gives ``<b', J(psi, b)>_W = -<b, J(psi, b')>_W``; with a
``W``-orthonormal basis the reduced tensor ``H[i, j, k] = <phi_i, B(phi_j, phi_k)>_W``, ``B(p, q) = J(psi(p), q)``,
obeys ``H[i, j, k] = -H[k, j, i]`` and ``a^T H(a, a) = 0`` (energy-neutral reduced convection; Holmes, Lumley,
Berkooz and Rowley 2012, ch. 3). The plain central Jacobian ``J++`` conserves neither quadratic, so its reduced
tensor is not skew (negative control).

Trajectory T1 (contract section 8): ``make_vorticity(shape=(16, 16))``, ``nu = 0.05``, ``omega0 = real(ifft2(
fft2(normal(key(3), (16, 16))) * 0.3)) + 0.2``, 63 RK4 steps of ``dt = 0.02``, 64 snapshots, ``w = h^2``;
``pod_svd`` rank 8. Round-off scales are the summed magnitudes of the cancelling terms, computed here; ``n_ops =
n + 40 + (4 ceil(log2 n) + 8) = 336`` for one reduced entry (one Jacobian evaluation, Poisson solve, inner product).

Contract: docs/design/phase-12.md section 8 P12-C04. No reference key. Measured runtime (loaded laptop): 146 s for the
file (4 tests), 43 s in the first test (T1 and tensor build), so the file is in the slow tier.

References
----------
- Arakawa, A. (1966). Computational design for long-term numerical integration of the equations of fluid motion.
  J. Comput. Phys. 1, 119-143. https://doi.org/10.1016/0021-9991(66)90015-5
- Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
  Systems and Symmetry, 2nd ed., ch. 3. https://doi.org/10.1017/CBO9780511919701
"""

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.incompressible.vorticity import arakawa_jacobian, make_vorticity
from cfdlab.rom.galerkin import GalerkinROM, reduced_quadratic
from cfdlab.rom.pod import pod_svd
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff
from cfdlab.time.explicit import RK4

pytestmark = [pytest.mark.invariants, pytest.mark.slow]  # file measured 146 s loaded (T1 build in first test, 43 s)

N, R = 256, 8
SHAPE = (16, 16)
H_GRID = 2.0 * math.pi / 16.0
N_OPS = N + 40 + (4 * math.ceil(math.log2(N)) + 8)  # 336 (contract section 8 P12-C04)


@functools.cache
def _t1() -> tuple[Any, jax.Array, jax.Array]:
    """FOM, rank-8 ``pod_svd`` basis of trajectory T1 and the weights ``w = h^2`` (contract section 8)."""
    model = make_vorticity(shape=SHAPE)
    params = {"nu": jnp.asarray(0.05)}
    raw = jax.random.normal(jax.random.key(3), SHAPE, jnp.float64)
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

    x = run(omega0).reshape(64, N).T
    w = jnp.full((N,), H_GRID * H_GRID, jnp.float64)
    pod = pod_svd(x, w, R)
    return model, pod.modes, pod.weights


def _arakawa_b(p: jax.Array, q: jax.Array) -> jax.Array:
    """``B(p, q) = J(psi(p), q)`` with the Arakawa Jacobian and the FOM streamfunction."""
    model, _, _ = _t1()
    return arakawa_jacobian(model.streamfunction(p), q, H_GRID)


def _central_b(p: jax.Array, q: jax.Array) -> jax.Array:
    """``B(p, q) = J++(psi(p), q)``: ``d_x psi d_y q - d_y psi d_x q`` with periodic centred differences."""
    model, _, _ = _t1()
    psi = model.streamfunction(p)

    def dx(f: jax.Array) -> jax.Array:
        return (jnp.roll(f, -1, axis=0) - jnp.roll(f, 1, axis=0)) / (2.0 * H_GRID)

    def dy(f: jax.Array) -> jax.Array:
        return (jnp.roll(f, -1, axis=1) - jnp.roll(f, 1, axis=1)) / (2.0 * H_GRID)

    return dx(psi) * dy(q) - dy(psi) * dx(q)


@functools.cache
def _tensor(kind: str) -> tuple[np.ndarray, float]:
    """Reduced tensor ``H`` of ``B`` (Arakawa or central) and the skew-symmetry scale ``S`` (computed).

    ``S = max_ijk (sum_l w |phi_il| |B(phi_j, phi_k)_l| + sum_l w |phi_kl| |B(phi_j, phi_i)_l|)``.
    """
    bil = {"arakawa": _arakawa_b, "central": _central_b}[kind]
    _, v, w = _t1()
    h_t = np.asarray(jax.jit(lambda vv: reduced_quadratic(bil, vv, w, SHAPE))(v))
    modes = jnp.reshape(v.T, (R, *SHAPE))
    pairs = jax.jit(jax.vmap(jax.vmap(bil, in_axes=(None, 0)), in_axes=(0, None)))(modes, modes)
    bjk = np.abs(np.asarray(pairs).reshape(R, R, N))  # [j, k, l] = |B(phi_j, phi_k)_l|
    t = np.einsum("li,jkl->ijk", np.abs(np.asarray(v)) * np.asarray(w)[:, None], bjk)
    return h_t, float(np.max(t + t.transpose(2, 1, 0)))


def test_reduced_arakawa_tensor_is_skew():
    """Arakawa (1966) skew-symmetry: ``H[i, j, k] = -H[k, j, i]`` at round-off for the rank-8 T1 basis."""
    h_t, scale = _tensor("arakawa")
    assert h_t.shape == (R, R, R)
    defect = float(np.max(np.abs(h_t + h_t.transpose(2, 1, 0))))
    assert_roundoff(defect, scale=scale, n_ops=N_OPS, dtype="float64", label="C04 max |H + H^T(2,1,0)| Arakawa")


def test_central_jacobian_is_not_skew():
    """Negative control: the plain central Jacobian ``J++`` breaks ``H[i, j, k] = -H[k, j, i]`` (raises)."""
    h_t, scale = _tensor("central")
    defect = float(np.max(np.abs(h_t + h_t.transpose(2, 1, 0))))
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=N_OPS, dtype="float64", label="C04 control J++ (must fail)")


def test_reduced_convection_is_energy_neutral():
    """Energy-neutral reduced convection: ``a^T H(a, a) = sum_ijk a_i H_ijk a_j a_k = 0`` for ``a = normal(key(6))``.

    Scale ``sum_ijk |a_i H_ijk a_j a_k|``, ``n_ops = r^3 + 336``.
    """
    h_t, _ = _tensor("arakawa")
    a = np.asarray(jax.random.normal(jax.random.key(6), (R,), jnp.float64))
    terms = np.einsum("i,ijk,j,k->ijk", a, h_t, a, a)
    assert_roundoff(
        abs(float(np.sum(terms))),
        scale=float(np.sum(np.abs(terms))),
        n_ops=R**3 + N_OPS,
        dtype="float64",
        label="C04 a^T H(a, a)",
    )


def test_rom_rhs_equals_tensor_at_zero_viscosity():
    """Galerkin projection of ``J(psi(u), u)``: ``GalerkinROM.explicit_rhs(a)`` at ``nu = 0`` equals ``H(a, a)``.

    Bilinearity of ``B``; round-off with ``n_ops = 336 + 4 n r`` (projection and lift), scale ``max |H(a, a)|``.
    """
    model, v, w = _t1()
    h_t, _ = _tensor("arakawa")
    rom = GalerkinROM(model=model, basis=v, weights=w, shape=SHAPE)
    a = jax.random.normal(jax.random.key(6), (R,), jnp.float64)
    got = jax.jit(lambda b: rom.explicit_rhs(b, 0.0, {"nu": jnp.asarray(0.0)}))(a)
    ref = np.einsum("ijk,j,k->i", h_t, np.asarray(a), np.asarray(a))
    assert_array_roundoff(got, ref, n_ops=N_OPS + 4 * N * R, dtype="float64", label="C04 ROM rhs - H(a, a) nu=0")
