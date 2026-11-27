# Testing standards

## Tiers
| Tier | Marker | Content | Runs |
| --- | --- | --- | --- |
| Unit | unit | every public function: shapes, dtypes, edge cases, invalid input raises, jit/eager/vmap agreement, no retracing (eqx.debug.assert_max_traces), no tracer leaks (jax.checking_leaks) | every commit |
| Verification | verification | MMS (SymPy codegen), exact solutions, observed order, GCI | every commit (smoke), nightly (full) |
| Invariants | invariants | generated from the registry x CATALOG | every commit |
| Validation | validation | published benchmarks within registry bands | nightly |
| Differentiability | ad | Taylor slopes, dot-product adjoint tests, closed-form gradients, declared modes only, undeclared modes raise | every commit (smoke), nightly |
| Regression | regression | pytest-regressions num_regression goldens with policy tolerances | nightly |
| Performance | perf | trace counts, compile vs run time, memory scaling, GPU variants | nightly, Vast.ai |

## Tolerance policy (cfdlab.testing.tolerances is the only source)
- Round-off: atol = C * gamma(n_ops) * scale, gamma(n) = n u / (1 - n u), u = eps/2 (Higham 2002), C = 10.
- Convergence: >= 3 asymptotic levels, |p_obs - p| <= 0.15, monotone errors; levels below 100 x the round-off floor are excluded and logged.
- Spectral convergence: log-linear decay in N with R^2 >= 0.95 above the floor.
- Validation: registry value and band; band_kind "published" or "proposed" (proposed bands need a decision entry).
- Statistical: |mean - target| <= 5 SE with fixed seeds; n, mean and SE logged.
- Every helper logs absolute magnitudes to artifacts/test_metrics.jsonl.

## Unit-test checklist for every public function
1. Correct value on a hand-computable case.
2. Shape and dtype contract (jaxtyping hook) including batch via vmap.
3. jit and eager agree; float32 input stays float32, float64 stays float64.
4. Invalid static config raises ValueError with a useful message.
5. If differentiable: check_grads in float64 at order 1 (and 2 where declared), plus a Taylor test for solvers (check_grads tests one random direction only).
6. No retracing on repeated calls with same shapes.

## Class hierarchy test (tests/unit/core/test_class_hierarchy.py)
Walk all subclasses of the abstract interfaces in cfdlab. Assert: (a) a class with no abstract members has no subclasses (final); (b) no subclass redefines a method that is concrete in a parent; (c) every final model has metadata whose invariants exist in CATALOG and whose key is in the registry exactly once.

## Example: convergence test
```python
import jax.numpy as jnp
import pytest
from cfdlab.fd.central import CentralDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order


@pytest.mark.verification
@pytest.mark.parametrize("order", [2, 4, 6])
def test_central_derivative_order(order):
    """Taylor-series truncation error of central differences is O(h^order) on smooth periodic data."""
    hs, errs = [], []
    for n in (32, 64, 128, 256):
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * jnp.pi,), halo=order // 2)
        x = g.coordinates("cell")[..., 0]
        du = CentralDifference(order=order, axis=0).apply_periodic(jnp.sin(x), g)
        hs.append(float(g.spacing[0]))
        errs.append(float(jnp.max(jnp.abs(du - jnp.cos(x)))))
    assert_convergence_order(hs, errs, expected=order, reference_abs=1.0, label=f"central{order}")
```

## Example: Taylor test over the registry
```python
import jax
import jax.numpy as jnp
import pytest
from cfdlab.registry import select
from cfdlab.testing.tolerances import assert_taylor_slopes


@pytest.mark.ad
@pytest.mark.parametrize("entry", select(ad_mode="vjp_checkpointed"), ids=lambda e: e.metadata.key)
def test_taylor_remainder(entry):
    """Reverse-mode gradient is consistent: remainder slopes 1 and 2."""
    case = entry.smoke_case()
    J, u0 = case.objective, case.state0
    leaves, tdef = jax.tree.flatten(u0)
    keys = jax.random.split(jax.random.key(0), len(leaves))
    du = jax.tree.unflatten(tdef, [jax.random.normal(k, a.shape, a.dtype) for k, a in zip(keys, leaves)])
    dJ = sum(jnp.vdot(g, d) for g, d in zip(jax.tree.leaves(jax.grad(J)(u0)), jax.tree.leaves(du)))
    hs = [1e-2 / 2**k for k in range(5)]
    J0 = J(u0)
    r0, r1 = [], []
    for h in hs:
        Jh = J(jax.tree.map(lambda a, b: a + h * b, u0, du))
        r0.append(float(jnp.abs(Jh - J0)))
        r1.append(float(jnp.abs(Jh - J0 - h * dJ)))
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.abs(J0)), label=entry.metadata.key)
```

## Example: validation against the registry
```python
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band


@pytest.mark.validation
def test_toro_test1_star_pressure():
    """Exact Riemann solver star pressure, Toro (2009) Table 4.2, test 1."""
    ref = reference("toro2009_table4_2.test1.p_star")
    p_star, _ = exact_star_state(**TORO_TEST1_STATES)
    assert_within_band(p_star, ref=ref.value, band=ref.band, label=ref.key, band_kind=ref.band_kind)
```

The initial states of Toro test 1 also come from the registry (key `toro2009_table4_1`), not from literals.

## Rules
- No skip/xfail; environment tests use markers (gpu, openfoam, network, slow).
- Hypothesis "ci" profile; max_examples never below 200.
- Coverage: branch coverage >= 85% overall, >= 95% for core, testing, linalg, time.
- Mutation testing weekly (mutmut) on stencils, limiters, Riemann solvers and tolerance helpers; surviving mutants become new tests.
