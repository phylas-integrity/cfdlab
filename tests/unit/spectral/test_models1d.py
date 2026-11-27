"""cfdlab.spectral.models1d: Burgers1D, KuramotoSivashinsky1D, conservative_convection (D4 checklist, section 9).

Hand values on trigonometric data, the ETD consistency ``implicit_rhs == L s`` (check_linear_part), the
exact zero mean mode of the conservative convection, shapes and dtypes (vmap, jit, complex64), invalid
configuration, gradients of the registered models (through ``require_ad_mode``) and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, to_physical, to_spectral
from cfdlab.spectral.models1d import Burgers1D, KuramotoSivashinsky1D, conservative_convection
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import check_linear_part

pytestmark = pytest.mark.unit

KEYS = {"burgers": "spectral.burgers1d", "ks": "spectral.ks1d"}


def _grid(n: int = 8, length: float = 2 * math.pi) -> FourierGrid:
    return FourierGrid(shape=(n,), lower=(0.0,), upper=(length,))


def _x(g: FourierGrid) -> jnp.ndarray:
    return g.coordinates("node")[:, 0]


def _models(g: FourierGrid) -> dict[str, Burgers1D | KuramotoSivashinsky1D]:
    return {
        "burgers": Burgers1D(g, Dealiasing("two_thirds"), nu=0.1),
        "ks": KuramotoSivashinsky1D(g, Dealiasing("two_thirds")),
    }


def _state(g: FourierGrid, seed: int, dtype=jnp.float64) -> jnp.ndarray:
    u = np.random.default_rng(seed).standard_normal(g.shape) + 0.5
    return to_spectral(jnp.asarray(u, dtype=dtype), g)


def test_convection_hand_value():
    """(u^2/2)_x = u u_x: for u = sin x, -b u u_x = -(b/2) sin 2x (mode 2 <= K = 2 kept at N = 8)."""
    g = _grid()
    x = _x(g)
    for b in (1.0, 2.5):
        got = to_physical(conservative_convection(to_spectral(jnp.sin(x), g), g, Dealiasing("two_thirds"), b), g)
        assert_array_roundoff(got, -0.5 * b * jnp.sin(2 * x), n_ops=3 * 3 + 4, dtype="float64", label=f"conv_b{b}")


def test_burgers_hand_values():
    """Burgers: implicit_rhs(sin x) = -nu sin x; mean of 0.5 + sin x is [0.5]; advective dt = 1/(1.5 K), K = 2."""
    g = _grid()
    x = _x(g)
    m = Burgers1D(g, Dealiasing("two_thirds"), nu=0.1)
    s = to_spectral(jnp.sin(x) + 0.5, g)
    got = to_physical(m.implicit_rhs(s, 0.0, {}), g)
    assert_array_roundoff(got, -0.1 * jnp.sin(x), n_ops=4, dtype="float64", label="burgers_implicit")
    assert_array_roundoff(m.conserved_totals(s), jnp.array([0.5]), n_ops=4, dtype="float64", label="burgers_mean")
    assert_roundoff(
        abs(float(m.max_stable_dt(s, {})) - 1.0 / 3.0), scale=1.0 / 3.0, n_ops=8, dtype="float64", label="burgers_dt"
    )
    assert m.ops_per_step() == 4 * 3 + 10
    assert Burgers1D(_grid(64), Dealiasing("two_thirds"), nu=0.02).ops_per_step() == 34


def test_ks_hand_values():
    """KS symbol psi1 k^2 - psi2 k^4: cos 2x maps to -12 cos 2x; the forward-Euler bound at N = 4 is 2/12."""
    g = _grid()
    x = _x(g)
    m = KuramotoSivashinsky1D(g, Dealiasing("two_thirds"))
    got = to_physical(m.implicit_rhs(to_spectral(jnp.cos(2 * x), g), 0.0, {}), g)
    assert_array_roundoff(got, -12.0 * jnp.cos(2 * x), n_ops=4, dtype="float64", label="ks_implicit")
    m4 = KuramotoSivashinsky1D(_grid(4), Dealiasing("none"))
    s4 = jnp.zeros(3, dtype=complex)
    assert_roundoff(
        abs(float(m4.max_stable_dt(s4, {})) - 2.0 / 12.0), scale=2.0 / 12.0, n_ops=2, dtype="float64", label="ks_dt"
    )
    ev = np.asarray(KuramotoSivashinsky1D(_grid(8), Dealiasing("none"), psi1=2.0, psi2=0.5).linear_part().eigenvalues)
    assert np.array_equal(ev, (2.0 * np.arange(5.0) ** 2 - 0.5 * np.arange(5.0) ** 4).astype(complex))


@pytest.mark.parametrize("name", ["burgers", "ks"])
def test_check_linear_part(name):
    """ETD consistency (Cox and Matthews 2002): implicit_rhs(s) equals L s of linear_part at round-off."""
    g = _grid(16, 3.0)
    m = _models(g)[name]
    s = _state(g, 1)
    lin = m.linear_part()
    assert lin.eigenvalues.dtype == jnp.complex128
    defect = float(check_linear_part(m, lin, s, 0.0, {}))
    scale = float(jnp.max(jnp.abs(lin.eigenvalues * s)))
    assert_roundoff(defect, scale=scale, n_ops=1, dtype="float64", label=f"{name}_linear_part")


@pytest.mark.parametrize("rule", ["none", "two_thirds", "three_halves"])
@pytest.mark.parametrize("name", ["burgers", "ks"])
def test_mean_mode_exact(name, rule):
    """Conservative form: the k = 0 entry of explicit_rhs is exactly 0.0 (k_0 = 0), every rule."""
    g = _grid(16)
    m = Burgers1D(g, Dealiasing(rule), nu=0.1) if name == "burgers" else KuramotoSivashinsky1D(g, Dealiasing(rule))
    rhs = m.explicit_rhs(_state(g, 2), 0.0, {})
    assert jnp.array_equal(rhs[0], jnp.zeros((), rhs.dtype))
    assert bool(jnp.all(rhs[g.shape[0] // 2] == 0))  # Nyquist zeroed by the odd derivative


@pytest.mark.parametrize("name", ["burgers", "ks"])
def test_shapes_dtypes_jit_vmap(name):
    """Shape and dtype contract: complex64 stays complex64; jit equals eager; vmap equals the per-state loop."""
    g = _grid(16)
    m = _models(g)[name]
    for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        s = _state(g, 3, real)
        assert s.dtype == cplx
        assert m.explicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.implicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.conserved_totals(s).dtype == real
        assert m.conserved_totals(s).shape == (1,)
        assert m.max_stable_dt(s, {}).dtype == real
    s = _state(g, 4)
    eager = m.explicit_rhs(s, 0.0, {})
    jitted = eqx.filter_jit(m.explicit_rhs)(s, 0.0, {})
    n_ops = m.ops_per_step()
    assert_array_roundoff(jitted, eager, n_ops=n_ops, dtype="float64", label=f"{name}_jit")
    batch = jnp.stack([_state(g, 5), _state(g, 6)])
    vm = jax.vmap(lambda v: m.explicit_rhs(v, 0.0, {}))(batch)
    assert vm.shape == (2, 9)
    for i in range(2):
        assert_array_roundoff(
            vm[i], m.explicit_rhs(batch[i], 0.0, {}), n_ops=n_ops, dtype="float64", label=f"{name}_vmap"
        )


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: Burgers1D(FourierGrid((8, 8), (0, 0), (1, 1)), Dealiasing("none"), nu=0.1), "ndim"),
        (lambda: Burgers1D(_grid(), Dealiasing("none"), nu=-0.1), "nu"),
        (lambda: KuramotoSivashinsky1D(FourierGrid((8, 8), (0, 0), (1, 1)), Dealiasing("none")), "ndim"),
    ],
    ids=["burgers_ndim", "burgers_nu_negative", "ks_ndim"],
)
def test_invalid_config_raises(call, match):
    """Section 2.2 ValueError rules: grid.ndim != 1 (both models); nu < 0 (Burgers)."""
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize("name", ["burgers", "ks"])
def test_check_grads_registered_model(name):
    """explicit_rhs of the registered model is differentiable (check_grads order 1); modes via require_ad_mode."""
    entry = registry.get(KEYS[name])
    fwd = require_ad_mode(entry, "jvp").model
    rev = require_ad_mode(entry, "vjp_unrolled").model
    g = fwd.grid
    u = jnp.asarray(np.random.default_rng(7).standard_normal(g.shape))

    def make(model):
        return jax.jit(lambda v: to_physical(model.explicit_rhs(to_spectral(v, g), 0.0, {}), g))

    check_grads(make(fwd), (u,), order=1, modes=["fwd"])
    check_grads(make(rev), (u,), order=1, modes=["rev"])


@pytest.mark.parametrize("name", ["burgers", "ks"])
def test_no_retrace(name):
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid(16)
    m = _models(g)[name]

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return m.explicit_rhs(s, 0.0, {}) + m.implicit_rhs(s, 0.0, {})

    for seed in range(3):
        run(_state(g, seed))
