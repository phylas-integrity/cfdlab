"""The pytest jaxtyping hook type-checks every call into cfdlab (criterion P00-C03).

pyproject.toml passes --jaxtyping-packages=cfdlab,beartype.beartype, so shape and dtype
annotations are enforced at runtime in the test session only.
"""

import subprocess
import sys

import jax.numpy as jnp
import jaxtyping
import pytest

from cfdlab.core.interfaces import LinearSolution
from cfdlab.testing.fixtures import LinearDecay

pytestmark = pytest.mark.unit


def test_wrong_rank_function_call_raises():
    """LinearDecay.explicit_rhs takes Float[Array, " n"]; a rank-2 state is rejected."""
    with pytest.raises(jaxtyping.TypeCheckError, match="explicit_rhs"):
        LinearDecay().explicit_rhs(jnp.ones((2, 2)), 0.0, {"k": 1.0})


def test_wrong_shape_module_field_raises():
    """LinearSolution.num_steps is Int[Array, ""]; a vector is rejected at construction."""
    with pytest.raises(jaxtyping.TypeCheckError):
        LinearSolution(
            value=jnp.ones(3), num_steps=jnp.zeros(3, int), residual_norm=jnp.asarray(0.0), converged=jnp.asarray(True)
        )


def test_wrong_dtype_raises():
    """Float annotations reject integer arrays."""
    with pytest.raises(jaxtyping.TypeCheckError):
        LinearDecay().explicit_rhs(jnp.ones(3, int), 0.0, {"k": 1.0})


def test_correct_call_passes():
    """A conforming call is unaffected by the hook."""
    out = LinearDecay().explicit_rhs(jnp.ones(3), 0.0, {"k": 2.0})
    assert jnp.array_equal(out, -2.0 * jnp.ones(3))


def test_hook_is_what_raises():
    """Outside pytest (no import hook) the same wrong-rank call does not raise: the check comes from the hook."""
    code = (
        "import jax.numpy as jnp\n"
        "from cfdlab.testing.fixtures import LinearDecay\n"
        "print(LinearDecay().explicit_rhs(jnp.ones((2, 2)), 0.0, {'k': 1.0}).shape)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "(2, 2)"
