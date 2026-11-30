"""cfdlab.rom.opinf: operator inference with linear and compact quadratic terms (Phase 12 section 3.4, step 4).

Sections: hand values, compact/full tensor identities, recovery of known operators (Peherstorfer and Willcox 2016,
section 3), Tikhonov regularization, validation, dtype, jit, vmap, gradients and tracing. ``operator_inference`` is
forward-only NumPy float64 setup (section 6: AD not claimed), so it has value tests only; ``QuadraticOperators``,
``compact_square`` and ``compact_from_tensor`` are ``jnp`` maps and get the jit, vmap, dtype, gradient and trace
checks.

Round-off scale (section 8 P12-C03 convention): ``kappa_2(D) max |O|`` with ``D`` the data matrix and ``O`` the
true operators, ``n_ops = K (columns)``.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.rom.opinf import QuadraticOperators, compact_from_tensor, compact_square, operator_inference
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _unchecked(fn: Any) -> Any:
    """Return the body without the jaxtyping/beartype wrapper of the pytest hook (reaches the ValueError checks)."""
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _random_ops(r: int, seed: int) -> QuadraticOperators:
    """Random operators ``(c, A, H_c)`` of reduced dimension ``r`` (float64)."""
    rng = np.random.default_rng(seed)
    s = r * (r + 1) // 2
    return QuadraticOperators(
        c=jnp.asarray(rng.standard_normal(r)),
        a=jnp.asarray(rng.standard_normal((r, r))),
        h=jnp.asarray(rng.standard_normal((r, s))),
    )


def _data_matrix(states: np.ndarray, constant: bool) -> np.ndarray:
    """``D = [1, a, a (x) a compact]`` built in NumPy, independently of the library."""
    r = states.shape[1]
    iu, ju = np.triu_indices(r)
    quad = states[:, iu] * states[:, ju]
    cols = [states, quad] if not constant else [np.ones((states.shape[0], 1)), states, quad]
    return np.concatenate(cols, axis=1)


# ---------------------------------------------------------------- hand values


def test_compact_square_hand():
    """Compact Kronecker square of (2, 3, 5): a_i a_j for i <= j in row-major triu order."""
    out = compact_square(jnp.asarray([2.0, 3.0, 5.0]))
    assert out.shape == (6,)
    assert out.dtype == jnp.float64
    assert bool(jnp.all(out == jnp.asarray([4.0, 6.0, 10.0, 9.0, 15.0, 25.0])))


def test_call_hand():
    """Hand case, r = 2: da/dt = c + A a + H_c (a (x) a)_c evaluated by hand at a = (1, 2) (exact in binary).

    c = (1, 0), A = [[0, 1], [-1, 0]], H_c = [[1, 0, 0], [0, 2, 1]]: compact square (1, 2, 4), so
    f = (1 + 2 + 1, 0 - 1 + 4 + 4) = (4, 7).
    """
    ops = QuadraticOperators(
        c=jnp.asarray([1.0, 0.0]),
        a=jnp.asarray([[0.0, 1.0], [-1.0, 0.0]]),
        h=jnp.asarray([[1.0, 0.0, 0.0], [0.0, 2.0, 1.0]]),
    )
    assert bool(jnp.all(ops(jnp.asarray([1.0, 2.0])) == jnp.asarray([4.0, 7.0])))


def test_full_tensor_hand():
    """Symmetric full tensor of the hand case: H[i, j, j] = h_c[i, (j, j)], H[i, j, k] = h_c[i, (j, k)] / 2."""
    ops = QuadraticOperators(c=jnp.zeros(2), a=jnp.zeros((2, 2)), h=jnp.asarray([[1.0, 0.0, 0.0], [0.0, 2.0, 1.0]]))
    expect = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 1.0]]])
    assert bool(jnp.all(ops.full_tensor() == jnp.asarray(expect)))


def test_operator_inference_hand_scalar():
    """Hand case, r = 1: da/dt = 1 + 2 a + 3 a^2 at a = (0, 1, 2) gives a square invertible D.

    D = [[1, 0, 0], [1, 1, 1], [1, 2, 4]].

    The unique solution is (c, A, H) = (1, 2, 3) (Peherstorfer and Willcox 2016, section 3), at round-off with
    scale kappa_2(D) max |O|.
    """
    states = np.array([[0.0], [1.0], [2.0]])
    derivs = 1.0 + 2.0 * states + 3.0 * states**2
    ops = operator_inference(jnp.asarray(states), jnp.asarray(derivs))
    assert ops.c.shape == (1,)
    assert ops.a.shape == (1, 1)
    assert ops.h.shape == (1, 1)
    got = np.concatenate([np.asarray(ops.c), np.asarray(ops.a).ravel(), np.asarray(ops.h).ravel()])
    kappa = float(np.linalg.cond(_data_matrix(states, True)))
    d = float(np.max(np.abs(got - np.array([1.0, 2.0, 3.0]))))
    assert_roundoff(d, scale=kappa * 3.0, n_ops=3 * 3, dtype=np.float64, label="opinf hand")


# ---------------------------------------------------------------- compact / full tensor identities


def test_full_tensor_symmetric_and_consistent():
    """full_tensor is symmetric in its last two indices and H(a, a) = H_c (a (x) a)_c for every a."""
    ops = _random_ops(4, 0)
    t = np.asarray(ops.full_tensor())
    assert t.shape == (4, 4, 4)
    assert bool(np.all(t == t.transpose(0, 2, 1)))
    a = np.random.default_rng(1).standard_normal(4)
    quad = np.einsum("ijk,j,k->i", t, a, a)
    ref = np.asarray(ops.h) @ np.asarray(compact_square(jnp.asarray(a)))
    scale = float(np.einsum("ijk,j,k->i", np.abs(t), np.abs(a), np.abs(a)).max())
    assert_roundoff(float(np.max(np.abs(quad - ref))), scale=scale, n_ops=16, dtype=np.float64, label="H(a,a)")


def test_compact_from_tensor_roundtrip_and_contraction():
    """compact_from_tensor(full_tensor()) == h_c exactly (halves summed), and for any (non-symmetric) T.

    sum_jk T_ijk a_j a_k = compact_from_tensor(T) (a (x) a)_c, since off-diagonal pairs add as T_ijk + T_ikj.
    """
    ops = _random_ops(3, 2)
    assert bool(jnp.all(compact_from_tensor(ops.full_tensor()) == ops.h))
    rng = np.random.default_rng(3)
    t = rng.standard_normal((3, 3, 3))
    a = rng.standard_normal(3)
    hc = np.asarray(compact_from_tensor(jnp.asarray(t)))
    assert hc.shape == (3, 6)
    lhs = np.einsum("ijk,j,k->i", t, a, a)
    rhs = hc @ np.asarray(compact_square(jnp.asarray(a)))
    scale = float(np.einsum("ijk,j,k->i", np.abs(t), np.abs(a), np.abs(a)).max())
    assert_roundoff(float(np.max(np.abs(lhs - rhs))), scale=scale, n_ops=9, dtype=np.float64, label="contraction")


# ---------------------------------------------------------------- recovery of known operators


@pytest.mark.parametrize("constant", [True, False])
def test_operator_inference_recovers_operators(constant: bool):
    """Peherstorfer and Willcox (2016), section 3: exact derivatives of a quadratic rhs and full-rank D give O.

    r = 4 (s = 10), K = 60 random states; the derivatives are ``QuadraticOperators.__call__`` (vmap). With
    ``constant=False`` the data are generated with c = 0 and the result has c identically zero.
    """
    true = _random_ops(4, 4)
    if not constant:
        true = QuadraticOperators(c=jnp.zeros(4), a=true.a, h=true.h)
    states = np.random.default_rng(5).standard_normal((60, 4))
    derivs = np.asarray(jax.vmap(true)(jnp.asarray(states)))
    ops = operator_inference(jnp.asarray(states), jnp.asarray(derivs), constant=constant)
    dmat = _data_matrix(states, constant)
    o_true = np.concatenate([np.asarray(true.c)[None, :], np.asarray(true.a).T, np.asarray(true.h).T])
    o_got = np.concatenate([np.asarray(ops.c)[None, :], np.asarray(ops.a).T, np.asarray(ops.h).T])
    scale = float(np.linalg.cond(dmat)) * float(np.max(np.abs(o_true)))
    n_ops = 60 * dmat.shape[1]
    assert_roundoff(float(np.max(np.abs(o_got - o_true))), scale=scale, n_ops=n_ops, dtype=np.float64, label="recover")
    if not constant:
        assert bool(jnp.all(ops.c == 0.0))


# ---------------------------------------------------------------- Tikhonov regularization


def test_regularization_hand():
    """Tikhonov normal equations (D^T D + lambda I) o = D^T R by hand: r = 1, no constant, a = (1, -1).

    D = [[1, 1], [-1, 1]] gives D^T D = 2 I, so o_lambda = 2 / (2 + lambda) o_true; lambda = 2 halves (A, H) =
    (2, 3) to (1, 1.5).
    """
    states = np.array([[1.0], [-1.0]])
    derivs = 2.0 * states + 3.0 * states**2
    ops = operator_inference(jnp.asarray(states), jnp.asarray(derivs), constant=False, regularization=2.0)
    got = np.array([float(ops.a[0, 0]), float(ops.h[0, 0])])
    assert_array_roundoff(got, np.array([1.0, 1.5]), n_ops=8, dtype=np.float64, label="ridge hand")


def test_regularization_normal_equations_residual():
    """The regularized solution satisfies (D^T D + lambda I) O = D^T R at round-off (scale |D^T D| |O| + |D^T R|)."""
    true = _random_ops(3, 6)
    states = np.random.default_rng(7).standard_normal((40, 3))
    derivs = np.asarray(jax.vmap(true)(jnp.asarray(states))) + 0.01 * np.random.default_rng(8).standard_normal((40, 3))
    lam = 0.5
    ops = operator_inference(jnp.asarray(states), jnp.asarray(derivs), regularization=lam)
    dmat = _data_matrix(states, True)
    o_got = np.concatenate([np.asarray(ops.c)[None, :], np.asarray(ops.a).T, np.asarray(ops.h).T])
    g = dmat.T @ dmat + lam * np.eye(dmat.shape[1])
    resid = g @ o_got - dmat.T @ derivs
    scale = float(np.max(np.abs(g) @ np.abs(o_got) + np.abs(dmat.T) @ np.abs(derivs)))
    n_ops = 40 * dmat.shape[1]
    assert_roundoff(float(np.max(np.abs(resid))), scale=scale, n_ops=n_ops, dtype=np.float64, label="ridge normal")
    o_plain = np.linalg.lstsq(dmat, derivs, rcond=None)[0]
    assert float(np.linalg.norm(o_got)) < float(np.linalg.norm(o_plain))


# ---------------------------------------------------------------- validation

_S1 = jnp.asarray([[0.0], [1.0], [2.0], [3.0]])


@pytest.mark.parametrize(
    ("rule", "field", "kwargs"),
    [
        ("states_not_2d", "states", {"states": jnp.ones(4), "derivatives": jnp.ones(4)}),
        ("shape_mismatch", "derivatives", {"states": _S1, "derivatives": jnp.ones((4, 2))}),
        ("too_few_rows", "states", {"states": _S1[:2], "derivatives": _S1[:2]}),
        ("rank_deficient", "states", {"states": jnp.asarray([[1.0], [1.0], [2.0], [2.0]]), "derivatives": _S1}),
        ("negative_regularization", "regularization", {"states": _S1, "derivatives": _S1, "regularization": -1.0}),
        ("nonfinite_data", "states", {"states": _S1.at[0, 0].set(jnp.nan), "derivatives": _S1}),
    ],
)
def test_invalid_config_raises(rule: str, field: str, kwargs: dict[str, Any]):
    """Section 3.4 rules: 2-D data of equal shape, K >= 1 + r + s columns, full numerical rank, lambda >= 0, finite."""
    del rule
    with pytest.raises((ValueError, TypeCheckError)):
        operator_inference(**kwargs)
    with pytest.raises(ValueError, match=rf"^{field}\b"):
        _unchecked(operator_inference)(**kwargs)


def test_invalid_config_raises_operators():
    """QuadraticOperators rule: h has s = r (r + 1) / 2 columns, a is (r, r), c is (r,)."""
    with pytest.raises((ValueError, TypeCheckError)):
        QuadraticOperators(c=jnp.zeros(2), a=jnp.zeros((2, 2)), h=jnp.zeros((2, 4)))
    with pytest.raises((ValueError, TypeCheckError)):
        QuadraticOperators(c=jnp.zeros(3), a=jnp.zeros((2, 2)), h=jnp.zeros((2, 3)))


def test_invalid_config_raises_compact_from_tensor():
    """compact_from_tensor rule: a cubic (r, r, r) tensor."""
    with pytest.raises((ValueError, TypeCheckError)):
        compact_from_tensor(jnp.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match=r"^h\b"):
        _unchecked(compact_from_tensor)(jnp.zeros((2, 2, 3)))


def test_int_config_accepted():
    """Integer regularization is a declared type: regularization = 0 equals regularization = 0.0 exactly."""
    states = np.random.default_rng(9).standard_normal((20, 2))
    derivs = np.asarray(jax.vmap(_random_ops(2, 9))(jnp.asarray(states)))
    o_int = operator_inference(jnp.asarray(states), jnp.asarray(derivs), regularization=0)
    o_flt = operator_inference(jnp.asarray(states), jnp.asarray(derivs), regularization=0.0)
    assert bool(jnp.all(o_int.h == o_flt.h))
    o_ridge = operator_inference(jnp.asarray(states), jnp.asarray(derivs), regularization=1)
    assert o_ridge.h.shape == (2, 3)


# ---------------------------------------------------------------- dtype, jit, vmap, gradients, tracing


def test_operator_inference_float32_input_gives_float64():
    """Least squares run in float64 NumPy (section 2.2): float32 data give float64 operators, float32-accurate."""
    states = np.array([[0.0], [1.0], [2.0]], np.float32)
    derivs = (1.0 + 2.0 * states + 3.0 * states**2).astype(np.float32)
    ops = operator_inference(jnp.asarray(states), jnp.asarray(derivs))
    assert ops.a.dtype == jnp.float64
    assert ops.h.dtype == jnp.float64
    got = np.array([float(ops.c[0]), float(ops.a[0, 0]), float(ops.h[0, 0])])
    assert_array_roundoff(got, np.array([1.0, 2.0, 3.0]), n_ops=9 * 30, dtype=np.float32, label="f32 opinf")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved_and_jit_equals_eager(dtype: Any):
    """__call__, full_tensor, compact_square and compact_from_tensor keep the input dtype; jit equals eager."""
    ops64 = _random_ops(3, 10)
    ops = jax.tree.map(lambda x: x.astype(dtype), ops64)
    a = jnp.asarray([0.3, -1.2, 0.7], dtype)
    for name, fn in [
        ("call", lambda o, v: o(v)),
        ("full", lambda o, v: o.full_tensor()),
        ("square", lambda o, v: compact_square(v)),
        ("compact", lambda o, v: compact_from_tensor(o.full_tensor())),
    ]:
        eager = fn(ops, a)
        jitted = jax.jit(fn)(ops, a)
        assert eager.dtype == dtype, name
        assert jitted.dtype == dtype, name
        assert_array_roundoff(jitted, eager, n_ops=30, dtype=dtype, label=f"jit {name} {jnp.dtype(dtype).name}")


def test_vmap_over_states():
    """Batching: vmap of __call__ and compact_square over a batch of states equals the per-state results."""
    ops = _random_ops(3, 11)
    batch = jnp.asarray(np.random.default_rng(12).standard_normal((5, 3)))
    out = jax.vmap(ops)(batch)
    sq = jax.vmap(compact_square)(batch)
    assert out.shape == (5, 3)
    assert sq.shape == (5, 6)
    for k in range(5):
        assert_array_roundoff(out[k], ops(batch[k]), n_ops=30, dtype=np.float64, label="vmap call")
        assert_array_roundoff(sq[k], compact_square(batch[k]), n_ops=1, dtype=np.float64, label="vmap square")


def test_check_grads():
    """Forward and reverse derivatives of the quadratic rhs (in the state and in the operators) match differences.

    Section 6: ``QuadraticOperators`` is a ``jnp`` map, ``check_grads`` order 1 in float64; ``compact_square`` and
    ``compact_from_tensor`` likewise.
    """
    ops = _random_ops(3, 13)
    a = jnp.asarray([0.4, -0.9, 1.1])
    j = jnp.asarray  # check_grads perturbs with NumPy arrays; the beartype hook needs jax arrays
    check_grads(lambda v: ops(j(v)), (a,), order=1, modes=("fwd", "rev"))
    check_grads(lambda c, m, h: QuadraticOperators(c=j(c), a=j(m), h=j(h))(a), (ops.c, ops.a, ops.h), order=1)
    check_grads(lambda v: compact_square(j(v)), (a,), order=1, modes=("fwd", "rev"))
    check_grads(lambda t: compact_from_tensor(j(t)), (ops.full_tensor(),), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with the same shapes compile once (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(o: QuadraticOperators, v: Any) -> Any:
        return o(v) + compact_square(v)[:3] + compact_from_tensor(o.full_tensor())[:, 0]

    for k in range(3):
        f(_random_ops(3, 20 + k), jnp.asarray([0.1 * k, 1.0, -1.0]))
