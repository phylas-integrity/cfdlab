"""cfdlab.rom.galerkin: Galerkin projection of a full-order model onto a ``W``-orthonormal basis (Phase 12 step 6).

Laws. Galerkin projection (Holmes, Lumley, Berkooz and Rowley 2012, ch. 3, https://doi.org/10.1017/CBO9780511919701;
Kunisch and Volkwein 2001, https://doi.org/10.1007/s002110100282): with ``V^T W V = I`` the reduced right-hand side
is ``f_r(a) = V^T W f(V a)``; for a square basis ``V V^T W = I``, so ``V f_r(a) = f(V a)`` (full basis reproduces
the full-order model). A bilinear ``B`` reduces to ``H[i, j, k] = <phi_i, B(phi_j, phi_k)>_W`` with
``f_r(a) = H(a, a)`` for ``f(u) = B(u, u)``; a linear ``L`` reduces to ``A[i, j] = <phi_i, L phi_j>_W``. The
vorticity tendency ``J(psi(u), u) + nu L u`` (Arakawa 1966, https://doi.org/10.1016/0021-9991(66)90015-5) is the
sum of such a bilinear and a linear term. Taylor's theorem and the adjoint identity check the row's derivatives
(contract section 6).

Round-off scales are the summed magnitudes of the cancelling terms, computed here; ``n_ops`` is stated per
assertion. Measured runtime (loaded laptop): see the commit message of step 6.
"""

import functools
import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import Array, Float, Scalar, ScalarLike, TypeCheckError

from cfdlab import registry
from cfdlab.adjoint.taylor import case_rollout, select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import AbstractModel, Params, SolverMetadata
from cfdlab.incompressible.vorticity import arakawa_jacobian, make_vorticity
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.rom.galerkin import (
    ROM_ROW,
    GalerkinROM,
    GalerkinStepMap,
    galerkin_row,
    make_galerkin_vorticity,
    reduced_linear,
    reduced_quadratic,
)
from cfdlab.testing.fixtures import LinearDecay
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
    observed_order,
)
from cfdlab.time.explicit import RK4

pytestmark = pytest.mark.unit

KEY = "rom.galerkin.vorticity2d"
REVERSE_MODES = ("vjp_unrolled", "vjp_checkpointed")
_CHECKPOINT = {"vjp_unrolled": False, "vjp_checkpointed": True}


def _orthonormal(n: int, r: int, w: Any, key: int) -> jax.Array:
    """Return a ``W``-orthonormal ``(n, r)`` basis: ``Q / sqrt(w)`` with ``Q`` from the QR of ``normal(key(key))``."""
    g = np.asarray(jax.random.normal(jax.random.key(key), (n, r), jnp.float64))
    q, _ = np.linalg.qr(np.sqrt(np.asarray(w))[:, None] * g)
    return jnp.asarray(q / np.sqrt(np.asarray(w))[:, None])


def _wgram(v: Any, w: Any) -> np.ndarray:
    vv, ww = np.asarray(v, np.float64), np.asarray(w, np.float64)
    return vv.T @ (ww[:, None] * vv)


@functools.cache
def _vort(r: int) -> tuple[Any, jax.Array, jax.Array, float]:
    """8 x 8 vorticity FOM, its weights ``h^2``, a random ``W``-orthonormal basis of rank ``r`` (key 7), ``h``."""
    fom = make_vorticity(shape=(8, 8))
    h = 2.0 * math.pi / 8.0
    w = jnp.full((64,), h * h, jnp.float64)
    return fom, w, _orthonormal(64, r, w, 7), h


def _vrom(r: int) -> GalerkinROM:
    fom, w, v, _ = _vort(r)
    return GalerkinROM(model=fom, basis=v, weights=w, shape=(8, 8))


def _a(r: int, key: int = 8) -> jax.Array:
    return jax.random.normal(jax.random.key(key), (r,), jnp.float64)


def _decay_rom() -> GalerkinROM:
    """``LinearDecay`` (``f(u) = -k u``) on 6 cells with weights ``(1, 2, ..., 6)`` and a rank-2 basis (key 0)."""
    w = jnp.arange(1.0, 7.0)
    return GalerkinROM(model=LinearDecay(), basis=_orthonormal(6, 2, w, 0), weights=w, shape=(6,))


NU = {"nu": jnp.asarray(0.05)}


def _jrhs(rom: GalerkinROM) -> Any:
    """Jitted ``a -> rom.explicit_rhs(a, 0, NU)``."""
    return jax.jit(lambda b: rom.explicit_rhs(b, 0.0, NU))


# ---------------------------------------------------------------- hand cases


def test_hand_linear_decay():
    """Hand case: ``f(u) = -k u`` reduces to ``f_r(a) = V^T W (-k V a) = -k a`` (``V^T W V = I``), ``k = 3``."""
    rom = _decay_rom()
    a = jnp.asarray([1.0, -2.0])
    p = {"k": jnp.asarray(3.0)}
    assert_array_roundoff(rom.explicit_rhs(a, 0.0, p), -3.0 * a, n_ops=40, dtype="float64", label="hand -k a")
    assert bool(jnp.array_equal(rom.implicit_rhs(a, 0.0, p), jnp.zeros(2)))
    assert rom.conserved_totals(a).shape == (0,)
    assert rom.ops_per_step() == 16 + 4 * 6 * 2
    assert float(rom.max_stable_dt(a, p)) == float(LinearDecay().max_stable_dt(rom.lift(a), p))
    assert_array_roundoff(rom.lift(a), rom.basis @ a, n_ops=4, dtype="float64", label="hand lift")


def test_hand_reduced_quadratic():
    """Hand case: ``B(u, v) = u v`` pointwise, ``phi_i = e_i / sqrt(w_i)`` give ``H[i, j, k] = delta_ijk / sqrt(w_i)``.

    ``H[i, j, k] = sum_l w_l phi_il phi_jl phi_kl``; weights ``(1, 4, 9)``, so the diagonal is ``(1, 1/2, 1/3)``.
    """
    w = jnp.asarray([1.0, 4.0, 9.0])
    v = jnp.diag(1.0 / jnp.sqrt(w))
    h = reduced_quadratic(lambda p, q: p * q, v, w, (3,))
    ref = np.zeros((3, 3, 3))
    for i, d in enumerate((1.0, 0.5, 1.0 / 3.0)):
        ref[i, i, i] = d
    assert h.shape == (3, 3, 3)
    assert_array_roundoff(h, ref, n_ops=8, dtype="float64", label="hand H")


def test_hand_reduced_linear():
    """Hand case: ``L u = diag(c) u`` with ``phi_i = e_i / sqrt(w_i)`` gives ``A = diag(c)``; ``c = (2, -1, 5)``."""
    w = jnp.asarray([1.0, 4.0, 9.0])
    v = jnp.diag(1.0 / jnp.sqrt(w))
    c = jnp.asarray([2.0, -1.0, 5.0])
    a = reduced_linear(lambda u: c * u, v, w, (3,))
    assert a.shape == (3, 3)
    assert_array_roundoff(a, jnp.diag(c), n_ops=8, dtype="float64", label="hand A")


def test_hand_step_map():
    """Hand case: ``F(u) = u / 2`` reduces to ``a / 2`` (``V^T W V = I``)."""
    w = jnp.arange(1.0, 7.0)
    sm = GalerkinStepMap(step=lambda u: 0.5 * u, basis=_orthonormal(6, 3, w, 1), weights=w, shape=(6,))
    a = jnp.asarray([1.0, 2.0, -4.0])
    assert_array_roundoff(sm(a), 0.5 * a, n_ops=40, dtype="float64", label="hand step map")


# ---------------------------------------------------------------- projection identities


def test_full_basis_reproduces_fom_rhs():
    """Square ``W``-orthonormal basis: ``V V^T W = I``, so ``V f_r(a) = f(V a)`` (8 x 8 vorticity, 64 modes).

    Scale ``max_l sum_i |V_li| |c_i|`` with ``c = V^T W f(V a)``; ``n_ops = ops_per_step() + 4 n r``.
    """
    rom = _vrom(64)
    fom = rom.model
    a = _a(64)
    f = jax.jit(lambda u: fom.explicit_rhs(u, 0.0, NU))(rom.lift(a))
    c = _jrhs(rom)(a)
    scale = float(np.max(np.abs(np.asarray(rom.basis)) @ np.abs(np.asarray(c))))
    defect = float(jnp.max(jnp.abs(rom.lift(c) - f)))
    assert_roundoff(defect, scale=scale, n_ops=rom.ops_per_step(), dtype="float64", label="full basis V f_r - f")


def _arakawa_operators(r: int) -> tuple[jax.Array, jax.Array]:
    """``H = reduced_quadratic(B)``, ``B(p, q) = J(psi(p), q)``, and ``A = reduced_linear(L)`` on the 8 x 8 FOM."""
    fom, w, v, h = _vort(r)

    def bilinear(p: jax.Array, q: jax.Array) -> jax.Array:
        return arakawa_jacobian(fom.streamfunction(p), q, h)

    def linear(u: jax.Array) -> jax.Array:  # nu L u at nu = 1, from the FOM tendency (linear in nu)
        return fom.explicit_rhs(u, 0.0, {"nu": 1.0}) - fom.explicit_rhs(u, 0.0, {"nu": 0.0})

    h_t = jax.jit(lambda vv: reduced_quadratic(bilinear, vv, w, (8, 8)))(v)
    return h_t, jax.jit(lambda vv: reduced_linear(linear, vv, w, (8, 8)))(v)


@pytest.mark.slow  # measured 13.0 s loaded (over 10 s)
def test_rom_rhs_equals_reduced_operators():
    """``f_r(a) = nu A a + H(a, a)`` for the vorticity tendency ``J(psi(u), u) + nu L u`` (rank 4, ``nu = 0.05``).

    Bilinearity of ``J(psi(.), .)`` and linearity of ``L``; scale ``max_i (sum_jk |H_ijk a_j a_k| + nu sum_j |A_ij
    a_j|)`` plus ``max |f_r|``; ``n_ops = ops_per_step() + 4 n r + r^3``.
    """
    rom = _vrom(4)
    h_t, a_t = _arakawa_operators(4)
    a = _a(4)
    nu = 0.05
    got = _jrhs(rom)(a)
    ref = jnp.einsum("ijk,j,k->i", h_t, a, a) + nu * a_t @ a
    hn, an = np.abs(np.asarray(h_t)), np.abs(np.asarray(a_t))
    aa = np.abs(np.asarray(a))
    scale = float(np.max(np.einsum("ijk,j,k->i", hn, aa, aa) + nu * an @ aa) + np.max(np.abs(np.asarray(got))))
    assert h_t.shape == (4, 4, 4)
    assert a_t.shape == (4, 4)
    defect = float(jnp.max(jnp.abs(got - ref)))
    n_ops = rom.ops_per_step() + 64
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label="f_r = nu A a + H(a, a)")


@pytest.mark.slow  # measured 11.7 s loaded (over 10 s)
def test_full_basis_step_map_reproduces_fom_step():
    """Square basis: ``V G(a) = F(V a)`` for the step map ``G(a) = V^T W F(V a)`` (one RK4 step of the 8 x 8 FOM)."""
    fom, w, v, _ = _vort(64)

    def step(u: jax.Array) -> jax.Array:
        return RK4().step(fom, u, None, 0.0, 0.02, NU)[0]

    sm = GalerkinStepMap(step=step, basis=v, weights=w, shape=(8, 8))
    a = _a(64)
    u1 = jax.jit(step)(jnp.reshape(v @ a, (8, 8)))
    c = eqx.filter_jit(sm)(a)
    scale = float(np.max(np.abs(np.asarray(v)) @ np.abs(np.asarray(c))))
    defect = float(jnp.max(jnp.abs(jnp.reshape(v @ c, (8, 8)) - u1)))
    n_ops = fom.ops_per_step() + 4 * 64 * 64
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label="full basis V G(a) - F(V a)")


# ---------------------------------------------------------------- unit checklist


@pytest.mark.slow  # measured 31.3 s loaded (over 10 s)
def test_shapes_and_vmap():
    """Shape contract and batching by ``jax.vmap`` (linear maps and the rhs act column by column)."""
    rom = _vrom(4)
    a = _a(4)
    assert rom.explicit_rhs(a, 0.0, NU).shape == (4,)
    assert rom.implicit_rhs(a, 0.0, NU).shape == (4,)
    assert rom.lift(a).shape == (8, 8)
    assert rom.max_stable_dt(a, NU).shape == ()
    batch = jax.random.normal(jax.random.key(9), (3, 4), jnp.float64)
    got = jax.jit(jax.vmap(_jrhs(rom)))(batch)
    ref = jnp.stack([_jrhs(rom)(b) for b in batch])
    assert got.shape == (3, 4)
    assert_array_roundoff(got, ref, n_ops=rom.ops_per_step(), dtype="float64", label="vmap explicit_rhs")
    lifts = jax.vmap(rom.lift)(batch)
    assert lifts.shape == (3, 8, 8)
    fom, w, v, _ = _vort(4)
    sm = GalerkinStepMap(step=lambda u: RK4().step(fom, u, None, 0.0, 0.02, NU)[0], basis=v, weights=w, shape=(8, 8))
    assert eqx.filter_jit(jax.vmap(sm))(batch).shape == (3, 4)


@pytest.mark.parametrize(
    "dtype", [pytest.param(jnp.float32, marks=pytest.mark.slow), jnp.float64]
)  # float32 measured 13.6 s loaded
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract and jit/eager agreement of ``explicit_rhs`` and ``lift`` (dtype-generic projection).

    float32 stays float32, float64 stays float64; jitted equals eager to round-off (XLA may fuse differently).
    """
    rom = _vrom(4)
    a = _a(4).astype(dtype)
    p = {"nu": jnp.asarray(0.05, dtype)}
    f = rom.explicit_rhs(a, 0.0, p)
    assert f.dtype == dtype
    assert rom.lift(a).dtype == dtype
    assert rom.implicit_rhs(a, 0.0, p).dtype == dtype
    assert rom.conserved_totals(a).dtype == dtype
    fj = eqx.filter_jit(lambda m, b: m.explicit_rhs(b, 0.0, p))(rom, a)
    assert fj.dtype == dtype
    name = jnp.dtype(dtype).name
    assert_array_roundoff(fj, f, n_ops=rom.ops_per_step(), dtype=dtype, label=f"jit explicit_rhs {name}")
    lj = eqx.filter_jit(lambda m, b: m.lift(b))(rom, a)
    assert_array_roundoff(lj, rom.lift(a), n_ops=16, dtype=dtype, label=f"jit lift {name}")


@pytest.mark.slow  # measured 42.0 s loaded (over 10 s)
def test_check_grads():
    """``explicit_rhs`` (quadratic), ``lift`` and ``GalerkinStepMap`` (polynomial): fwd and rev match differences."""
    rom = _vrom(4)
    a = _a(4)
    check_grads(lambda b: rom.explicit_rhs(jnp.asarray(b), 0.0, NU), (a,), order=1, modes=("fwd", "rev"))
    check_grads(lambda b: rom.lift(jnp.asarray(b)), (a,), order=1, modes=("fwd", "rev"))
    fom, w, v, _ = _vort(4)
    sm = GalerkinStepMap(step=lambda u: RK4().step(fom, u, None, 0.0, 0.02, NU)[0], basis=v, weights=w, shape=(8, 8))
    check_grads(lambda b: sm(jnp.asarray(b)), (a,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""
    rom = _vrom(4)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(m: GalerkinROM, b: jax.Array) -> jax.Array:
        return m.explicit_rhs(b, 0.0, NU)

    first = rhs(rom, _a(4))
    second = rhs(rom, _a(4, 10))
    assert first.shape == second.shape == (4,)


@pytest.mark.slow  # measured 12.3 s loaded (over 10 s)
def test_int_config_accepted():
    """Python ``int`` factory configuration (``rank``, ``n_snapshots``, ``nu = 0``) is accepted.

    ``nu`` is coerced with ``float()``; ``nu = 0`` equals ``nu = 0.0`` bitwise.
    """
    m1 = make_galerkin_vorticity(shape=(8, 8), rank=3, n_snapshots=4, dt=0.02, nu=0)
    m2 = make_galerkin_vorticity(shape=(8, 8), rank=3, n_snapshots=4, dt=0.02, nu=0.0)
    assert m1.basis.shape == (64, 3)
    assert bool(jnp.array_equal(m1.basis, m2.basis))


_TOY_META = SolverMetadata(
    key="toy.galerkin.bad",
    family="toy",
    equations="none",
    ad_modes=frozenset(),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


class _ComplexRHS(AbstractModel[Any]):
    """Test-only FOM whose tendency is complex (a complex state): ``f(u) = i u``."""

    metadata: ClassVar[SolverMetadata] = _TOY_META

    def explicit_rhs(self, s: Any, t: ScalarLike, params: Params) -> Any:
        return 1j * s

    def implicit_rhs(self, s: Any, t: ScalarLike, params: Params) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Params) -> Scalar:
        return jnp.asarray(1.0)

    def conserved_totals(self, s: Any) -> Float[Array, " n_cons"]:
        return jnp.zeros((0,))

    def ops_per_step(self) -> int:
        return 1


class _TupleRHS(AbstractModel[Any]):
    """Test-only FOM with a two-leaf state: ``f(u) = (u, u)``."""

    metadata: ClassVar[SolverMetadata] = _TOY_META

    def explicit_rhs(self, s: Any, t: ScalarLike, params: Params) -> Any:
        return (s, s)

    def implicit_rhs(self, s: Any, t: ScalarLike, params: Params) -> Any:
        return (s, s)

    def max_stable_dt(self, s: Any, params: Params) -> Scalar:
        return jnp.asarray(1.0)

    def conserved_totals(self, s: Any) -> Float[Array, " n_cons"]:
        return jnp.zeros((0,))

    def ops_per_step(self) -> int:
        return 1


_W6 = jnp.arange(1.0, 7.0)


def _v62() -> jax.Array:
    return _orthonormal(6, 2, _W6, 0)


INVALID: dict[str, tuple[Any, str]] = {
    "rom_basis_rows": (lambda: GalerkinROM(model=LinearDecay(), basis=_v62(), weights=_W6, shape=(5,)), "rows"),
    "rom_not_orthonormal": (
        lambda: GalerkinROM(model=LinearDecay(), basis=2.0 * _v62(), weights=_W6, shape=(6,)),
        "orthonormal",
    ),
    "rom_complex_state": (lambda: GalerkinROM(model=_ComplexRHS(), basis=_v62(), weights=_W6, shape=(6,)), "real"),
    "rom_multi_leaf_state": (lambda: GalerkinROM(model=_TupleRHS(), basis=_v62(), weights=_W6, shape=(6,)), "leaf"),
    "rom_lift_size": (lambda: _decay_rom().lift(jnp.ones((3,))), "coefficient"),
    "rom_rhs_size": (lambda: _decay_rom().explicit_rhs(jnp.ones((3,)), 0.0, {"k": 1.0}), "coefficient"),
    "quadratic_rows": (lambda: reduced_quadratic(lambda p, q: p * q, _v62(), _W6, (5,)), "rows"),
    "linear_rows": (lambda: reduced_linear(lambda u: u, _v62(), _W6, (7,)), "rows"),
    "step_map_rows": (lambda: GalerkinStepMap(step=lambda u: u, basis=_v62(), weights=_W6, shape=(2, 2)), "rows"),
    "factory_rank": (lambda: make_galerkin_vorticity(shape=(8, 8), rank=6, n_snapshots=4), "rank"),
    "factory_n_snapshots": (lambda: make_galerkin_vorticity(shape=(8, 8), rank=1, n_snapshots=0), "n_snapshots"),
    "factory_dt": (lambda: make_galerkin_vorticity(shape=(8, 8), rank=2, n_snapshots=4, dt=0.0), "dt"),
    "factory_nu": (lambda: make_galerkin_vorticity(shape=(8, 8), rank=2, n_snapshots=4, nu=-1.0), "nu"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of contract section 3.2 raise ValueError naming the offending field."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_weights_length_mismatch_raises():
    """Weights of length other than the basis rows are rejected (jaxtyping axis ``n`` first, or ValueError)."""
    with pytest.raises((ValueError, TypeCheckError)):
        GalerkinROM(model=LinearDecay(), basis=_v62(), weights=jnp.ones((5,)), shape=(6,))


# ---------------------------------------------------------------- registry row


@functools.cache
def _smoke() -> Any:
    return require_ad_mode(registry.get(KEY), "jvp")


def test_row_registered_once():
    """Hierarchy rule (c): the row key appears once; family-scoped count ``select(family="rom") == 1``."""
    assert registry.keys().count(KEY) == 1
    assert len(registry.select(family="rom")) == 1
    assert registry.get(KEY) is ROM_ROW
    assert galerkin_row().metadata == ROM_ROW.metadata
    md = ROM_ROW.metadata
    assert md is GalerkinROM.metadata
    assert (md.family, md.equations, md.space_order, md.time_order) == ("rom", "ins2d", None, None)
    assert md.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
    assert md.invariants == frozenset()
    assert md.dtypes_verified == frozenset({"float64"})
    assert len(md.references) == 4


def test_undeclared_mode_raises():
    """KICKOFF rule: the undeclared ``vjp_implicit`` mode raises a ValueError naming the key."""
    with pytest.raises(ValueError, match=rf"{KEY}.*not declared"):
        require_ad_mode(ROM_ROW, "vjp_implicit")


@pytest.mark.slow  # measured 18 to 57 s loaded (smoke-case FOM compile plus reverse passes)
def test_smoke_case_and_factory():
    """Smoke case of contract section 4: rank-8 ``W``-orthonormal POD basis of 33 FOM snapshots, RK4, 8 steps.

    ``V^T W V = I`` at round-off (scale 1, ``n_ops = n m = 256 x 33``); ``a0 = V^T W omega0`` has ``V a0`` within the
    basis; the objective is ``sum(a^2)``.
    """
    case = _smoke()
    rom = case.model
    assert isinstance(rom, GalerkinROM)
    assert isinstance(case.stepper, RK4)
    assert rom.basis.shape == (256, 8)
    assert rom.shape == (16, 16)
    assert case.state0.shape == (8,)
    assert (case.dt, case.n_steps) == (0.02, 8)
    assert float(case.params["nu"]) == 0.05
    defect = float(np.max(np.abs(_wgram(rom.basis, rom.weights) - np.eye(8))))
    assert_roundoff(defect, scale=1.0, n_ops=256 * 33, dtype="float64", label="row basis V^T W V - I")
    a0 = case.state0
    assert_roundoff(
        float(case.objective(a0)) - float(jnp.sum(a0 * a0)),
        scale=float(jnp.sum(a0 * a0)),
        n_ops=8,
        dtype="float64",
        label="row objective sum a^2",
    )
    assert rom.ops_per_step() == rom.model.ops_per_step() + 4 * 256 * 8
    assert float(rom.max_stable_dt(a0, case.params)) > case.dt
    built = ROM_ROW.factory()
    assert bool(jnp.array_equal(built.basis, rom.basis))


@pytest.mark.slow  # measured 18 to 57 s loaded (smoke-case FOM compile plus reverse passes)
@pytest.mark.parametrize("mode", REVERSE_MODES)
def test_row_taylor(mode):
    """Taylor's theorem for the reverse gradient of the row (``r0 = O(h)``, ``r1 = O(h^2)``), contract section 6.

    ``(Phi, x0) = case_rollout(case, flag)``, ``J(x) = mean(Phi(x)^2) + <c, Phi(x)>``, ``c = normal(key(5)) /
    sqrt(M)``, ``d = normal(key(0))``; ``h0 = select_h0`` with start ratio ``>= 10``; ``assert_taylor_slopes``.
    """
    case = require_ad_mode(ROM_ROW, mode)
    phi, x0 = case_rollout(case, _CHECKPOINT[mode])
    m = int(jax.eval_shape(phi, x0).size)
    c = jax.random.normal(jax.random.key(5), (m,), dtype=x0.dtype) / float(np.sqrt(m))

    def objective(x: jax.Array) -> jax.Array:
        y = phi(x)
        return jnp.mean(y**2) + jnp.vdot(c, y)

    j = jax.jit(objective)
    d = jax.random.normal(jax.random.key(0), x0.shape, dtype=x0.dtype)
    dj = float(jnp.vdot(jax.jit(jax.grad(objective))(x0), d))
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    p0, p1 = observed_order(rec.hs, rec.r0)[0], observed_order(rec.hs, rec.r1)[0]
    print(f"{KEY}-{mode}: J0 {rec.j0:.5g} dJ {dj:.5g} h0 {h0:g} ratio {rec.start_ratio:.4g} p0 {p0:.4f} p1 {p1:.4f}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label=f"{KEY}-{mode}:start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label=f"{KEY}-{mode} taylor")


@pytest.mark.slow  # measured 18 to 57 s loaded (smoke-case FOM compile plus reverse passes)
def test_row_jvp_equals_reverse():
    """Forward and reverse mode agree on one direction: ``jvp(J)(a0; d) = <grad J(a0), d>`` (adjoint identity).

    ``J = case.objective`` of the final state of the unrolled and the checkpointed rollouts, ``d = normal(key(1))``;
    ``assert_roundoff(scale = sum |g_i d_i|, n_ops = n_steps ops_per_step)``.
    """
    case = require_ad_mode(ROM_ROW, "jvp")
    for mode in REVERSE_MODES:
        require_ad_mode(ROM_ROW, mode)
        phi, x0 = case_rollout(case, _CHECKPOINT[mode])

        def j(x: jax.Array, phi: Any = phi) -> jax.Array:
            return case.objective(phi(x))

        d = jax.random.normal(jax.random.key(1), x0.shape, dtype=x0.dtype)
        fwd = float(jax.jit(lambda x, v, j=j: jax.jvp(j, (x,), (v,))[1])(x0, d))
        gd = np.asarray(jax.jit(jax.grad(j))(x0) * d)
        assert_roundoff(
            fwd - float(np.sum(gd)),
            scale=float(np.sum(np.abs(gd))),
            n_ops=case.n_steps * case.model.ops_per_step(),
            dtype="float64",
            label=f"{KEY}-{mode} jvp vs vjp",
        )
