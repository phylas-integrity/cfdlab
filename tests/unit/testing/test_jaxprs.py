"""Jaxpr inspection helpers (P02-C11 backward-jaxpr checks): counts, recursion, controls."""

from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from cfdlab.testing.jaxprs import backward_jaxpr, eqn_count, primitive_counts

pytestmark = pytest.mark.unit

N = 6
SOLVER_TOL = 10.0**-8  # solver stopping tolerance of the toy problem, not a test tolerance
A = jnp.eye(N) * 4.0 + jnp.diag(jnp.ones(N - 1), 1) + jnp.diag(jnp.ones(N - 1), -1)
B = jnp.arange(1.0, N + 1.0)


def _scan_loop(x: Any, n: int) -> Any:
    return jax.lax.scan(lambda c, _: (jnp.sin(c) * 2.0, None), x, None, length=n)[0]


def _lineax_loss(theta: Any, max_steps: int) -> Any:
    op = lx.MatrixLinearOperator(A + theta * jnp.eye(N), lx.positive_semidefinite_tag)
    sol = lx.linear_solve(op, B, lx.CG(rtol=SOLVER_TOL, atol=SOLVER_TOL, max_steps=max_steps))
    return jnp.sum(sol.value**2)


def _custom_solve_loss(theta: Any, n_iter: int) -> Any:
    """Jacobi solve of (A + theta I) u = B inside a while_loop, wrapped in custom_linear_solve."""
    mat = A + theta * jnp.eye(N)

    def matvec(u: Any) -> Any:
        return mat @ u

    def solve(_mv: Any, b: Any) -> Any:
        d = jnp.diag(mat)

        def body(carry: Any) -> Any:
            i, u = carry
            return i + 1, u + (b - mat @ u) / d

        return jax.lax.while_loop(lambda c: c[0] < n_iter, body, (0, jnp.zeros_like(b)))[1]

    u = jax.lax.custom_linear_solve(matvec, B, solve, symmetric=True)
    return jnp.sum(u**2)


def _unrolled_loss(theta: Any, n_iter: int) -> Any:
    """Python-unrolled damped Jacobi: the negative control (no solve primitive)."""
    mat = A + theta * jnp.eye(N)
    d = jnp.diag(mat)
    u = jnp.zeros_like(B)
    for _ in range(n_iter):
        u = u + 0.8 * (B - mat @ u) / d
    return jnp.sum(u**2)


def test_primitive_counts_hand_value():
    """sin(x) * 2 + x has exactly one each of sin, mul, add (hand count of the jaxpr)."""
    jp = jax.make_jaxpr(lambda x: jnp.sin(x) * 2.0 + x)(1.0)
    counts = primitive_counts(jp)
    assert counts["sin"] == 1
    assert counts["mul"] == 1
    assert counts["add"] == 1
    assert eqn_count(jp) == 3
    assert sum(counts.values()) == 3


def test_accepts_closed_and_open_jaxpr():
    """Closed and open jaxprs of one function give the same counts."""
    closed = jax.make_jaxpr(lambda x: jnp.sin(x) * 2.0)(1.0)
    inner = closed.jaxpr
    assert primitive_counts(closed) == primitive_counts(inner)
    assert eqn_count(closed) == eqn_count(inner)


def test_recurses_into_scan_body():
    """A scan body's primitives (sin) are counted, and the scan itself appears once."""
    jp = jax.make_jaxpr(lambda x: _scan_loop(x, 5))(1.0)
    counts = primitive_counts(jp)
    assert counts["scan"] == 1
    assert counts["sin"] == 1
    assert eqn_count(jp) > counts["scan"] + 1


def test_recurses_into_cond_branches_tuple():
    """The cond branches are a tuple of jaxprs; both branches are visited."""

    def f(p: Any, x: Any) -> Any:
        return jax.lax.cond(p, jnp.sin, jnp.cos, x)

    counts = primitive_counts(jax.make_jaxpr(f)(True, 1.0))
    assert counts["cond"] == 1
    assert counts["sin"] == 1
    assert counts["cos"] == 1


def test_recurses_into_while():
    """while_loop cond and body jaxprs are both visited."""
    f = lambda x: jax.lax.while_loop(lambda c: c < 10.0, lambda c: c * 2.0, x)  # noqa: E731
    counts = primitive_counts(jax.make_jaxpr(f)(1.0))
    assert counts["while"] == 1
    assert counts["lt"] == 1
    assert counts["mul"] == 1


def test_backward_jaxpr_is_traced_vjp():
    """backward_jaxpr of x**2 at x contains a mul (the cotangent product 2x * 1)."""
    jp = backward_jaxpr(lambda x: x**2, jnp.asarray(3.0))
    counts = primitive_counts(jp)
    assert counts["mul"] >= 1
    assert eqn_count(jp) >= 1


def test_backward_jaxpr_pytree_input():
    """Pytree primal input is supported."""
    jp = backward_jaxpr(lambda t: jnp.sum(t["a"] * t["b"]), {"a": jnp.ones(3), "b": jnp.ones(3)})
    assert eqn_count(jp) >= 1


def test_backward_jaxpr_float32_input_traces():
    """float32 primal gives a jaxpr whose outputs stay float32."""
    jp = backward_jaxpr(lambda x: jnp.sum(x**2), jnp.ones(3, dtype=jnp.float32))
    assert all(v.aval.dtype == jnp.float32 for v in jp.jaxpr.outvars)


def test_backward_jaxpr_rejects_non_scalar():
    """``backward_jaxpr`` raises ValueError for a non-scalar fn(x) (documented Raises; a pullback needs a scalar)."""
    with pytest.raises(ValueError, match="scalar"):
        backward_jaxpr(lambda x: x, jnp.ones(3))


def test_scan_backward_has_scan():
    """Reverse-mode of a scan keeps a scan primitive (the control for 'no scan' checks)."""
    jp = backward_jaxpr(lambda x: _scan_loop(x, 8), jnp.asarray(0.3))
    assert primitive_counts(jp)["scan"] >= 1


def test_lineax_positive_control():
    """Positive control: lineax CG backward has forward plus adjoint linear_solve, no scan, fixed eqn count."""
    theta = jnp.asarray(0.5)
    jps = [backward_jaxpr(lambda t, m=m: _lineax_loss(t, m), theta) for m in (100, 1000)]
    for jp in jps:
        counts = primitive_counts(jp)
        assert counts["linear_solve"] == 2  # forward solve plus its adjoint solve
        assert counts["scan"] == 0
    assert eqn_count(jps[0]) == eqn_count(jps[1])


def test_custom_linear_solve_positive_control():
    """Positive control: custom_linear_solve around a while solver; count independent of iterations."""
    theta = jnp.asarray(0.5)
    jps = [backward_jaxpr(lambda t, m=m: _custom_solve_loss(t, m), theta) for m in (10, 100)]
    for jp in jps:
        counts = primitive_counts(jp)
        assert counts["custom_linear_solve"] == 2  # forward plus adjoint
        assert counts["scan"] == 0
    assert eqn_count(jps[0]) == eqn_count(jps[1])


def test_unrolled_iteration_detected():
    """Negative control: a Python-unrolled solve has no solve primitive and its count grows with iterations."""
    theta = jnp.asarray(0.5)
    jps = [backward_jaxpr(lambda t, m=m: _unrolled_loss(t, m), theta) for m in (5, 10)]
    for jp in jps:
        counts = primitive_counts(jp)
        assert counts["linear_solve"] == 0
        assert counts["custom_linear_solve"] == 0
    assert eqn_count(jps[1]) > eqn_count(jps[0])
