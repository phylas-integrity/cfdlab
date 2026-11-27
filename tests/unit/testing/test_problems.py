"""cfdlab.testing.problems: the shared model problems of the Phase 02 tier tests.

Laws checked: each exact or limit solution solves its model equation (the time derivative of the
closed form, computed by forward-mode AD, equals the model right-hand side at round-off):
the forced Riccati manufactured solution, the Dahlquist test equation ``y(t) = exp(z t) y0``, the
reduced (eps -> 0) relaxation equation ``x' = -sin x`` with ``x = 2 arctan(tan(x0/2) e^{-t})``, the
harmonic oscillator ``q = q0 cos(w t) + (p0/w) sin(w t)``. Discrete laws: the slow manifold
``y = sin x`` annuls the stiff term; velocity Verlet conserves the modified energy
``p^2/2 + (1 - w^2 h^2/4) w^2 q^2/2`` exactly on the oscillator while the true energy error is
``(h^2/8) w^4 (q_1^2 - q_0^2)`` (Hairer, Lubich and Wanner 2006); first-order upwind with forward
Euler at CFL 1 is the exact shift by one cell (translation); Kuramoto-Sivashinsky Fourier symbols
on single modes, mean-mode conservation and the linear part; the Bratu residual on a discrete
Dirichlet eigenvector. Plus the unit-test checklist (dtype, jit, vmap, check_grads, traces,
invalid configuration). No reference-registry key is used (all values are derived).
"""

import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing import fixtures
from cfdlab.testing.problems import (
    ForcedRiccati,
    HarmonicEnergy,
    HarmonicOscillator,
    KuramotoSivashinsky,
    LinearTest,
    StiffRelaxation,
    UpwindAdvection1D,
    VerletModifiedEnergy,
    bratu_residual,
    bratu_residual_scale,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import check_linear_part

pytestmark = pytest.mark.unit

MODEL_CLASSES = (
    ForcedRiccati,
    LinearTest,
    StiffRelaxation,
    HarmonicOscillator,
    KuramotoSivashinsky,
    UpwindAdvection1D,
)
TIMES = (0.0, 0.3, 1.0, 2.0)


def _ks_state(n: int, dtype: Any) -> Any:
    """Return the rfft of a smooth real field with a nonzero mean and three modes."""
    x = jnp.arange(n, dtype=dtype) * (32.0 * math.pi / n)
    u = 0.3 + jnp.cos(x / 16.0) + 0.5 * jnp.sin(3.0 * x / 16.0)
    return jnp.fft.rfft(u)


def _cases(dtype: Any) -> dict[str, tuple[AbstractModel[Any], Any, Any]]:
    """Return (model, state, params) per model problem in ``dtype``."""
    x = jnp.linspace(0.0, 1.0, 16, endpoint=False, dtype=dtype)
    return {
        "forced_riccati": (ForcedRiccati(), jnp.asarray([0.6, 0.4], dtype), {}),
        "linear_test_explicit": (
            LinearTest("explicit"),
            jnp.asarray([0.8, -0.3], dtype),
            {"z": jnp.asarray([-0.5, 2.0], dtype)},
        ),
        "linear_test_implicit": (
            LinearTest("implicit"),
            jnp.asarray([0.8, -0.3], dtype),
            {"z": jnp.asarray([-0.5, 2.0], dtype)},
        ),
        "stiff_relaxation": (StiffRelaxation(), jnp.asarray([1.2, 0.8], dtype), {"eps": jnp.asarray(1e-2, dtype)}),
        "harmonic_oscillator": (
            HarmonicOscillator(omega=1.5),
            (jnp.asarray([0.7], dtype), jnp.asarray([-0.3], dtype)),
            {},
        ),
        "kuramoto_sivashinsky": (KuramotoSivashinsky(n=16), _ks_state(16, dtype), {}),
        "upwind_advection": (UpwindAdvection1D(n=16), jnp.sin(2.0 * math.pi * x) + 0.5, {}),
    }


CASE_NAMES = tuple(_cases("float64"))


def _leaves_max(tree: Any) -> float:
    return max(float(jnp.max(jnp.abs(leaf))) for leaf in jax.tree.leaves(tree))


def _tree_defect(a: Any, b: Any) -> float:
    return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


# ---------------------------------------------------------------- metadata and contract constants


@pytest.mark.parametrize("cls", MODEL_CLASSES, ids=lambda c: c.__name__)
def test_metadata_contract(cls):
    """Contract section 6.1: toy family, no invariants, three AD modes, not a harness entry."""
    meta = cls.metadata
    assert meta.family == "toy"
    assert meta.invariants == frozenset()
    assert meta.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
    assert meta.key.startswith("toy.")
    assert all(e.metadata.key != meta.key for e in fixtures.HARNESS_ENTRIES)


def test_metadata_keys_unique():
    """Every problem has its own metadata key (distinct from the Phase 0 fixtures)."""
    keys = [c.metadata.key for c in MODEL_CLASSES]
    fixture_keys = {c.metadata.key for c in (fixtures.LinearDecay, fixtures.Identity, fixtures.StretchedAdvection)}
    assert len(set(keys)) == len(keys)
    assert not set(keys) & fixture_keys


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("forced_riccati", 16),
        ("linear_test_explicit", 8),
        ("linear_test_implicit", 8),
        ("stiff_relaxation", 16),
        ("harmonic_oscillator", 8),
        ("kuramoto_sivashinsky", 4 * 4 + 10),
        ("upwind_advection", 4),
    ],
)
def test_ops_per_step(name, expected):
    """Contract section 6.1 operation counts (KS: 4 log2 N + 10 with N = 16)."""
    model = _cases("float64")[name][0]
    assert model.ops_per_step() == expected


def test_ks_ops_per_step_n64():
    """KS ops_per_step at the gate size N = 64 is 4 * 6 + 10 = 34."""
    assert KuramotoSivashinsky(n=64).ops_per_step() == 34


@pytest.mark.parametrize("name", CASE_NAMES)
def test_conserved_totals_empty(name):
    """Contract section 6.1: no model claims a conserved total; real dtype of the state."""
    model, s, _ = _cases("float64")[name]
    tot = model.conserved_totals(s)
    assert tot.shape == (0,)
    assert tot.dtype == jnp.float64


@pytest.mark.parametrize("name", CASE_NAMES)
def test_max_stable_dt_positive(name):
    """max_stable_dt is a positive scalar of the state's real dtype."""
    model, s, params = _cases("float64")[name]
    dt = model.max_stable_dt(s, params)
    assert jnp.shape(dt) == ()
    assert float(dt) > 0.0


# ---------------------------------------------------------------- ForcedRiccati


def _riccati_terms(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (phi, dphi/dt, g) of the manufactured Riccati solution in NumPy float64."""
    lam, omega, c = np.array([-1.0, -3.0]), 2.0, np.array([0.0, 1.0])
    phi = 0.5 + 0.25 * np.sin(omega * t + c)
    dphi = 0.25 * omega * np.cos(omega * t + c)
    return phi, dphi, dphi - lam * phi - phi**2


def test_forced_riccati_hand_values():
    """Riccati: y' = y^2 + g(t) + lam y with g = phi' - lam phi - phi^2, lam = (-1, -3), omega = 2."""
    model = ForcedRiccati()
    t = 0.7
    phi, _, g = _riccati_terms(t)
    y = jnp.asarray([0.25, -0.5])
    exp_rhs = np.asarray(y) ** 2 + g
    imp_rhs = np.array([-1.0, -3.0]) * np.asarray(y)
    assert_array_roundoff(model.explicit_rhs(y, t, {}), exp_rhs, n_ops=16, dtype="float64", label="riccati.explicit")
    assert_array_roundoff(model.implicit_rhs(y, t, {}), imp_rhs, n_ops=2, dtype="float64", label="riccati.implicit")
    assert_array_roundoff(model.exact_solution(t), phi, n_ops=8, dtype="float64", label="riccati.phi")


@pytest.mark.parametrize("t", TIMES)
def test_forced_riccati_exact_solution(t):
    """The manufactured phi(t) solves y' = explicit_rhs + implicit_rhs (time derivative by jvp)."""
    model = ForcedRiccati()
    phi, dphi = jax.jvp(model.exact_solution, (jnp.asarray(t),), (jnp.asarray(1.0),))
    rhs = model.explicit_rhs(phi, t, {}) + model.implicit_rhs(phi, t, {})
    _, dphi_np, g = _riccati_terms(t)
    scale = float(np.max(np.asarray(phi) ** 2 + np.abs(g) + 3.0 * np.abs(np.asarray(phi)) + np.abs(dphi_np)))
    assert_roundoff(_tree_defect(dphi, rhs), scale=scale, n_ops=16, dtype="float64", label=f"riccati.exact.t{t}")


# ---------------------------------------------------------------- LinearTest


@pytest.mark.parametrize("part", ["explicit", "implicit"])
def test_linear_test_hand_values(part):
    """M y with M = [[x, -y], [y, x]] is complex multiplication: (-0.5 + 2i)(0.8 - 0.3i) = 0.2 + 1.75i."""
    model, s, params = _cases("float64")[f"linear_test_{part}"]
    exp_rhs, imp_rhs = model.explicit_rhs(s, 0.0, params), model.implicit_rhs(s, 0.0, params)
    active, idle = (exp_rhs, imp_rhs) if part == "explicit" else (imp_rhs, exp_rhs)
    assert_array_roundoff(active, np.array([0.2, 1.75]), n_ops=4, dtype="float64", label=f"lineartest.{part}")
    assert np.all(np.asarray(idle) == 0.0)
    assert idle.shape == s.shape


@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("t", TIMES)
def test_linear_test_exact_solution(part, t):
    """y(t) = exp(z t) y0 solves the Dahlquist test equation y' = z y (time derivative by jvp)."""
    model, s0, params = _cases("float64")[f"linear_test_{part}"]
    y, dy = jax.jvp(lambda tt: model.exact_solution(s0, tt, params), (jnp.asarray(t),), (jnp.asarray(1.0),))
    rhs = model.explicit_rhs(y, t, params) + model.implicit_rhs(y, t, params)
    scale = float(jnp.max(jnp.abs(y))) * float(jnp.sum(jnp.abs(params["z"])))
    assert_roundoff(
        _tree_defect(dy, rhs), scale=scale, n_ops=16, dtype="float64", label=f"lineartest.exact.{part}.t{t}"
    )
    assert_array_roundoff(model.exact_solution(s0, 0.0, params), s0, n_ops=4, dtype="float64", label="lineartest.t0")


# ---------------------------------------------------------------- StiffRelaxation


def test_stiff_relaxation_hand_values():
    """Relaxation parts: explicit (-y, x), implicit (0, (sin x - y)/eps) at (x, y) = (1.2, 0.8), eps = 1e-2."""
    model, s, params = _cases("float64")["stiff_relaxation"]
    exp_rhs = model.explicit_rhs(s, 0.0, params)
    assert_array_roundoff(exp_rhs, np.array([-0.8, 1.2]), n_ops=1, dtype="float64", label="relax.explicit")
    stiff = (math.sin(1.2) - 0.8) / 1e-2
    imp_rhs = model.implicit_rhs(s, 0.0, params)
    assert_array_roundoff(imp_rhs, np.array([0.0, stiff]), n_ops=4, dtype="float64", label="relax.implicit")


def test_stiff_relaxation_manifold_annuls_stiff_term():
    """On y = sin x the stiff term (sin x - y)/eps vanishes for every eps (slow manifold at order 0)."""
    model = StiffRelaxation()
    for x in (0.1, 0.7, math.pi / 2):
        s = jnp.asarray([x, math.sin(x)])
        imp = model.implicit_rhs(s, 0.0, {"eps": jnp.asarray(1e-12)})
        assert_roundoff(
            float(jnp.max(jnp.abs(imp))), scale=1e12, n_ops=4, dtype="float64", label=f"relax.manifold.x{x}"
        )
    off = model.implicit_rhs(jnp.asarray([0.7, math.sin(0.7) + 1e-3]), 0.0, {"eps": jnp.asarray(1e-2)})
    off_scale = (math.sin(0.7) + abs(math.sin(0.7) + 1e-3)) / 1e-2  # summed term magnitudes
    assert_roundoff(float(off[1]) + 0.1, scale=off_scale, n_ops=4, dtype="float64", label="relax.off_manifold")


@pytest.mark.parametrize("x0", [math.pi / 2, 0.3, 2.5])
@pytest.mark.parametrize("t", TIMES)
def test_stiff_relaxation_limit_solution(x0, t):
    """Limit solution x = 2 arctan(tan(x0/2) e^{-t}) solves the reduced equation x' = -sin x, with x(0) = x0."""
    model = StiffRelaxation()
    x, dx = jax.jvp(lambda tt: model.limit_solution(x0, tt), (jnp.asarray(t),), (jnp.asarray(1.0),))
    assert_roundoff(float(dx + jnp.sin(x)), scale=1.0, n_ops=16, dtype="float64", label=f"relax.limit.x{x0}.t{t}")
    x_start = float(model.limit_solution(x0, 0.0))
    assert_roundoff(x_start - x0, scale=x0, n_ops=8, dtype="float64", label="relax.limit.t0")


def test_stiff_relaxation_reduced_rhs_on_manifold():
    """On y = sin x the full x-equation x' = -y equals the reduced x' = -sin x (limit consistency)."""
    model = StiffRelaxation()
    x = 0.9
    rhs = model.explicit_rhs(jnp.asarray([x, math.sin(x)]), 0.0, {"eps": jnp.asarray(1e-4)})
    assert_roundoff(float(rhs[0]) + math.sin(x), scale=1.0, n_ops=1, dtype="float64", label="relax.reduced")


# ---------------------------------------------------------------- HarmonicOscillator and energies


def test_harmonic_hand_values():
    """(q, p)' = (p, -omega^2 q) at q = 0.7, p = -0.3, omega = 1.5; implicit part zero."""
    model, s, params = _cases("float64")["harmonic_oscillator"]
    dq, dp = model.explicit_rhs(s, 0.0, params)
    assert_array_roundoff(dq, np.array([-0.3]), n_ops=1, dtype="float64", label="harmonic.dq")
    assert_array_roundoff(dp, np.array([-2.25 * 0.7]), n_ops=2, dtype="float64", label="harmonic.dp")
    iq, ip = model.implicit_rhs(s, 0.0, params)
    assert np.all(np.asarray(iq) == 0.0)
    assert np.all(np.asarray(ip) == 0.0)
    assert float(model.max_stable_dt(s, params)) == 2.0 / 1.5


@pytest.mark.parametrize("t", TIMES)
def test_harmonic_exact_solution(t):
    """Exact q = q0 cos(w t) + (p0/w) sin(w t), p = dq/dt solve the oscillator; (1, 0) gives (cos, -w sin)."""
    model, s0, params = _cases("float64")["harmonic_oscillator"]
    y, dy = jax.jvp(lambda tt: model.exact_solution(s0, tt), (jnp.asarray(t),), (jnp.asarray(1.0),))
    rhs = model.explicit_rhs(y, t, params)
    assert_roundoff(_tree_defect(dy, rhs), scale=2.25, n_ops=16, dtype="float64", label=f"harmonic.exact.t{t}")
    unit = HarmonicOscillator(omega=2.0)
    q, p = unit.exact_solution((jnp.ones(1), jnp.zeros(1)), t)
    assert_array_roundoff(q, np.array([math.cos(2.0 * t)]), n_ops=8, dtype="float64", label="harmonic.cos")
    assert_roundoff(float(p[0]) + 2.0 * math.sin(2.0 * t), scale=2.0, n_ops=8, dtype="float64", label="harmonic.sin")


def test_harmonic_energy_hand_value_and_exact_conservation():
    """E = (p^2 + w^2 q^2)/2: 0.5 (0.09 + 2.25 * 0.49) at the case state, constant on the exact solution."""
    model, s0, params = _cases("float64")["harmonic_oscillator"]
    energy = HarmonicEnergy(omega=1.5)
    e0 = float(energy(s0, 0.0, params))
    assert_roundoff(e0 - 0.5 * (0.09 + 2.25 * 0.49), scale=e0, n_ops=4, dtype="float64", label="energy.hand")
    for t in TIMES:
        et = float(energy(model.exact_solution(s0, t), t, params))
        assert_roundoff(et - e0, scale=e0, n_ops=16, dtype="float64", label=f"energy.exact.t{t}")
    assert float(HarmonicEnergy()((jnp.ones(1), jnp.zeros(1)), 0.0, {})) == 0.5
    assert HarmonicEnergy.name != VerletModifiedEnergy.name


def _verlet(model: HarmonicOscillator, s: Any, h: float, n: int) -> list[Any]:
    """Velocity Verlet (Swope et al. 1982) on the model's explicit_rhs; returns the n + 1 states."""
    out = [s]
    for _ in range(n):
        q, p = s
        a = model.explicit_rhs(s, 0.0, {})[1]
        ph = p + 0.5 * h * a
        qn = q + h * model.explicit_rhs((q, ph), 0.0, {})[0]
        pn = ph + 0.5 * h * model.explicit_rhs((qn, ph), 0.0, {})[1]
        s = (qn, pn)
        out.append(s)
    return out


@pytest.mark.parametrize("h", [0.1, 0.05])
def test_verlet_modified_energy(h):
    """Verlet conserves Ht = p^2/2 + (1 - w^2 h^2/4) w^2 q^2/2, and E_n - E_0 = (h^2 w^4/8)(q_n^2 - q_0^2)."""
    omega, n = 1.5, 200
    model = HarmonicOscillator(omega=omega)
    states = _verlet(model, (jnp.asarray([0.7]), jnp.asarray([-0.3])), h, n)
    ht, e = VerletModifiedEnergy(h, omega=omega), HarmonicEnergy(omega=omega)
    ht0, e0, q0 = float(ht(states[0], 0.0, {})), float(e(states[0], 0.0, {})), float(states[0][0][0])
    hand = 0.09 / 2 + (1 - omega**2 * h**2 / 4) * omega**2 * 0.49 / 2
    assert_roundoff(ht0 - hand, scale=ht0, n_ops=8, dtype="float64", label="ht.hand")
    ht_dev = max(abs(float(ht(s, 0.0, {})) - ht0) for s in states)
    assert_roundoff(ht_dev, scale=ht0, n_ops=8 * n, dtype="float64", label=f"ht.conserved.h{h}")
    coef = h**2 * omega**4 / 8
    law = max(abs(float(e(s, 0.0, {})) - e0 - coef * (float(s[0][0]) ** 2 - q0**2)) for s in states)
    assert_roundoff(law, scale=e0, n_ops=8 * n, dtype="float64", label=f"energy.law.h{h}")
    drift = max(abs(float(e(s, 0.0, {})) - e0) for s in states)
    assert drift >= coef * q0**2 / 2  # the energy error is truncation-sized, not round-off (negative control)


# ---------------------------------------------------------------- KuramotoSivashinsky


def test_ks_wavenumbers_and_linear_part():
    """Wavenumbers k = (0, 1, ..., N/2 - 1, 0)/16 and L = k^2 - k^4 (Kassam and Trefethen 2005, section 6)."""
    model = KuramotoSivashinsky(n=16)
    ev = model.linear_part().eigenvalues
    k = np.array([*range(8), 0]) / 16.0
    assert ev.shape == (9,)
    assert_array_roundoff(ev, k**2 - k**4, n_ops=4, dtype="float64", label="ks.linear")
    assert float(ev[0]) == 0.0
    assert float(ev[-1]) == 0.0


def test_ks_coordinates_and_initial_state():
    """x_j = 32 pi j / N on [0, 32 pi) and u0 = cos(x/16)(1 + sin(x/16)), stored as rfft coefficients."""
    model = KuramotoSivashinsky(n=64)
    x = np.arange(64) * (32.0 * np.pi / 64)
    assert_array_roundoff(model.coordinates(), x, n_ops=2, dtype="float64", label="ks.x")
    v0 = model.initial_state()
    assert v0.shape == (33,)
    assert jnp.iscomplexobj(v0)
    u0 = np.cos(x / 16) * (1 + np.sin(x / 16))
    assert_array_roundoff(model.to_physical(v0), u0, n_ops=64, dtype="float64", label="ks.u0")


def test_ks_single_mode_symbols():
    """For u = cos(x/16): -u u_x = sin(x/8)/32 and -u_xx - u_xxxx = (1/256 - 1/65536) cos(x/16)."""
    model = KuramotoSivashinsky(n=32)
    x = np.asarray(model.coordinates())
    v = jnp.fft.rfft(jnp.cos(jnp.asarray(x) / 16.0))
    nonlin = model.to_physical(model.explicit_rhs(v, 0.0, {}))
    lin = model.to_physical(model.implicit_rhs(v, 0.0, {}))
    assert_array_roundoff(nonlin, np.sin(x / 8) / 32, n_ops=4 * 5 + 10, dtype="float64", label="ks.nonlinear")
    lin_ref = (1 / 256 - 1 / 65536) * np.cos(x / 16)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(lin) - lin_ref))),
        scale=1 / 256,
        n_ops=4 * 5 + 10,
        dtype="float64",
        label="ks.linear_mode",
    )


def test_ks_mean_mode_conserved_and_linear_part_consistent():
    """The k = 0 tendency vanishes (mean of u is conserved) and implicit_rhs equals linear_part() v."""
    model, v, params = _cases("float64")["kuramoto_sivashinsky"]
    assert complex(model.explicit_rhs(v, 0.0, params)[0]) == 0.0
    assert complex(model.implicit_rhs(v, 0.0, params)[0]) == 0.0
    linear = model.linear_part()
    defect = float(check_linear_part(model, linear, v, 0.0, params))
    scale = float(jnp.max(jnp.abs(linear.eigenvalues))) * float(jnp.max(jnp.abs(v)))
    assert_roundoff(defect, scale=scale, n_ops=2, dtype="float64", label="ks.check_linear_part")


# ---------------------------------------------------------------- UpwindAdvection1D


def test_upwind_hand_values_and_grid():
    """Upwind rhs = -a (u_i - u_{i-1})/h, periodic, on n cells of [0, 1] with halo 1; dt_max = h / a."""
    model = UpwindAdvection1D(n=4, a=2.0)
    assert model.grid.shape == (4,)
    assert model.grid.halo == 1
    assert model.grid.lower == (0.0,)
    assert model.grid.upper == (1.0,)
    u = jnp.asarray([1.0, 3.0, 2.0, 0.0])
    rhs = model.explicit_rhs(u, 0.0, {})
    assert_array_roundoff(
        rhs, -2.0 * np.array([1.0, 2.0, -1.0, -2.0]) / 0.25, n_ops=4, dtype="float64", label="upwind.hand"
    )
    assert float(model.max_stable_dt(u, {})) == 0.25 / 2.0
    assert np.all(np.asarray(model.implicit_rhs(u, 0.0, {})) == 0.0)


def test_upwind_cfl_one_is_exact_translation():
    """Forward Euler at dt = h/a (CFL 1) shifts the data by exactly one cell: u(x, t + dt) = u(x - a dt, t)."""
    model, u, params = _cases("float64")["upwind_advection"]
    dt = model.max_stable_dt(u, params)
    stepped = u + dt * model.explicit_rhs(u, 0.0, params)
    assert_array_roundoff(stepped, jnp.roll(u, 1), n_ops=4, dtype="float64", label="upwind.translation")
    total = float(jnp.sum(model.explicit_rhs(u, 0.0, params)))
    scale = float(jnp.sum(jnp.abs(u))) * 2.0 / model.grid.spacing[0]
    assert_roundoff(total, scale=scale, n_ops=16 + 4, dtype="float64", label="upwind.mass")


# ---------------------------------------------------------------- Bratu


def _dirichlet_problem(shape: tuple[int, ...]) -> PoissonProblem:
    grid = UniformGrid(shape=shape, lower=(0.0,) * len(shape), upper=(1.0,) * len(shape), halo=1)
    return PoissonProblem(grid=grid, kinds=(("dirichlet", "dirichlet"),) * len(shape), sigma=0.0)


def test_bratu_residual_at_zero():
    """F(0) = A 0 - lam e^0 = -lam everywhere; the summed term magnitude is lam."""
    problem = _dirichlet_problem((8, 8))
    u = jnp.zeros((8, 8))
    r = bratu_residual(u, 6.0, problem)
    assert r.shape == (8, 8)
    assert np.all(np.asarray(r) == -6.0)
    assert bratu_residual_scale(u, 6.0, problem) == 6.0


def test_bratu_residual_on_eigenvector():
    """On u = c sin(pi x) sin(pi y) (discrete Dirichlet eigenvector) F(u) = mu u - lam e^u, mu = eigenvalues()[0, 0]."""
    problem = _dirichlet_problem((8, 8))
    xy = problem.grid.coordinates("cell")
    u = 0.4 * jnp.sin(jnp.pi * xy[..., 0]) * jnp.sin(jnp.pi * xy[..., 1])
    lam = jnp.asarray(6.0)
    mu = problem.eigenvalues()[0, 0]
    ref = mu * u - lam * jnp.exp(u)
    scale = bratu_residual_scale(u, 6.0, problem)
    defect = float(jnp.max(jnp.abs(bratu_residual(u, lam, problem) - ref)))
    assert_roundoff(defect, scale=scale, n_ops=16, dtype="float64", label="bratu.eigvec")


def test_bratu_residual_scale_hand_value():
    """1D, n = 4, h = 1/4: scale = max_i (|u_{i-1}| + 2|u_i| + |u_{i+1}|)/h^2 + lam e^{u_i}, ghosts |u_g| = |u_0|."""
    problem = _dirichlet_problem((4,))
    u = np.array([0.1, -0.2, 0.3, 0.05])
    pad = np.abs(np.concatenate([[u[0]], u, [u[-1]]]))
    hand = np.max((pad[:-2] + 2 * pad[1:-1] + pad[2:]) * 16.0 + 2.0 * np.exp(u))
    got = bratu_residual_scale(jnp.asarray(u), 2.0, problem)
    assert isinstance(got, float)
    assert_roundoff(got - hand, scale=hand, n_ops=16, dtype="float64", label="bratu.scale")
    r = bratu_residual(jnp.asarray(u), 2.0, problem)
    assert float(jnp.max(jnp.abs(r))) <= got


# ---------------------------------------------------------------- checklist: dtype, jit, vmap, grads, traces


def _rhs(model: AbstractModel[Any], part: str) -> Callable[..., Any]:
    return model.explicit_rhs if part == "explicit" else model.implicit_rhs


def _state_dtypes(s: Any) -> list[Any]:
    return [leaf.dtype for leaf in jax.tree.leaves(s)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_dtype_and_structure(name, part, dtype):
    """Each right-hand side keeps the state structure, shapes and dtype (float32 stays float32)."""
    model, s, params = _cases(dtype)[name]
    out = _rhs(model, part)(s, jnp.asarray(0.3, dtype), params)
    assert jax.tree.structure(out) == jax.tree.structure(s)
    assert [x.shape for x in jax.tree.leaves(out)] == [x.shape for x in jax.tree.leaves(s)]
    assert _state_dtypes(out) == _state_dtypes(s)
    assert jnp.dtype(model.max_stable_dt(s, params).dtype) == jnp.dtype(dtype)


@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_jit_matches_eager(name, part):
    """Under jit and eager evaluation of each right-hand side agree at round-off."""
    model, s, params = _cases("float64")[name]
    eager = _rhs(model, part)(s, 0.3, params)
    jitted = eqx.filter_jit(_rhs(model, part))(s, 0.3, params)
    assert_roundoff(
        _tree_defect(jitted, eager),
        scale=max(_leaves_max(eager), 1.0),
        n_ops=model.ops_per_step(),
        dtype="float64",
        label=f"{name}.{part}.jit",
    )


@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_vmap_over_states(name, part):
    """A vmap over a batch of three initial states equals the per-state evaluation."""
    model, s, params = _cases("float64")[name]
    factors = (1.0, 0.5, -0.25)
    batch = jax.tree.map(lambda x: jnp.stack([f * x for f in factors]), s)
    out = jax.vmap(lambda b: _rhs(model, part)(b, 0.3, params))(batch)
    for i, f in enumerate(factors):
        single = _rhs(model, part)(jax.tree.map(lambda x, f=f: f * x, s), 0.3, params)
        got = jax.tree.map(lambda x, i=i: x[i], out)
        scale = max(_leaves_max(single), 1.0)
        assert_roundoff(
            _tree_defect(got, single),
            scale=scale,
            n_ops=model.ops_per_step(),
            dtype="float64",
            label=f"{name}.{part}.vmap{i}",
        )


def _real_wrapper(model: AbstractModel[Any], s: Any, part: str, params: Any) -> tuple[Callable[[Any], Any], Any]:
    """Return a real-vector function and point for check_grads (KS goes through rfft/irfft)."""
    if isinstance(model, KuramotoSivashinsky):
        u = model.to_physical(s)
        return (lambda w: model.to_physical(_rhs(model, part)(jnp.fft.rfft(w), 0.3, params))), u
    flat, unravel = ravel_pytree(s)
    return (lambda w: ravel_pytree(_rhs(model, part)(unravel(w), 0.3, params))[0]), flat


@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_check_grads_state(name, part):
    """check_grads (fwd and rev, order 1) with respect to the state, float64."""
    model, s, params = _cases("float64")[name]
    fn, x = _real_wrapper(model, s, part, params)
    check_grads(fn, (x,), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    ("name", "key", "part"),
    [
        ("linear_test_explicit", "z", "explicit"),
        ("linear_test_implicit", "z", "implicit"),
        ("stiff_relaxation", "eps", "implicit"),
    ],
)
def test_rhs_check_grads_params(name, key, part):
    """check_grads (fwd and rev, order 1) with respect to the physical parameters."""
    model, s, params = _cases("float64")[name]
    point = jnp.asarray(0.5) if key == "eps" else params[key]  # eps = 0.5 keeps 1/eps resolvable by the FD check

    def fn(v):
        return _rhs(model, part)(s, 0.3, {**params, key: jnp.asarray(v)})

    check_grads(fn, (point,), order=1, modes=["fwd", "rev"])


def test_riccati_check_grads_time():
    """check_grads of the forced Riccati right-hand side and exact solution with respect to t."""
    model, s, params = _cases("float64")["forced_riccati"]
    check_grads(lambda t: model.explicit_rhs(s, t, params), (jnp.asarray(0.3),), order=1, modes=["fwd", "rev"])
    check_grads(model.exact_solution, (jnp.asarray(0.3),), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", CASE_NAMES)
def test_rhs_no_retrace(name):
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    model, s, params = _cases("float64")[name]

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def both(state, t):
        return model.explicit_rhs(state, t, params), model.implicit_rhs(state, t, params)

    both(s, jnp.asarray(0.1))
    both(jax.tree.map(lambda x: 2.0 * x, s), jnp.asarray(0.2))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_observables_dtype_jit_grads(dtype):
    """Both energies return a scalar of the state dtype, agree under jit and pass check_grads."""
    s = (jnp.asarray([0.7], dtype), jnp.asarray([-0.3], dtype))
    for obs in (HarmonicEnergy(omega=1.5), VerletModifiedEnergy(0.1, omega=1.5)):
        val = obs(s, 0.0, {})
        assert val.shape == ()
        assert val.dtype == jnp.dtype(dtype)
        jitted = eqx.filter_jit(obs)(s, 0.0, {})
        assert_roundoff(float(jitted - val), scale=float(val), n_ops=8, dtype=dtype, label=f"{obs.name}.jit")
        if dtype == "float64":
            check_grads(
                lambda q, p, obs=obs: obs((jnp.asarray(q), jnp.asarray(p)), 0.0, {}), s, order=1, modes=["fwd", "rev"]
            )


@pytest.mark.slow  # measured 10-11 s under shared-CPU load
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bratu_dtype_jit_vmap(dtype):
    """bratu_residual keeps float32, agrees under jit, vmaps over a batch and traces once."""
    problem = _dirichlet_problem((8, 8))
    xy = problem.grid.coordinates("cell")
    u = (0.4 * jnp.sin(jnp.pi * xy[..., 0]) * jnp.sin(jnp.pi * xy[..., 1])).astype(dtype)
    lam = jnp.asarray(6.0, dtype)
    eager = bratu_residual(u, lam, problem)
    assert eager.dtype == jnp.dtype(dtype)
    assert eager.shape == (8, 8)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(w, lm):
        return bratu_residual(w, lm, problem)

    scale = bratu_residual_scale(u, 6.0, problem)
    assert_roundoff(float(jnp.max(jnp.abs(f(u, lam) - eager))), scale=scale, n_ops=16, dtype=dtype, label="bratu.jit")
    f(2.0 * u, lam)
    batch = jnp.stack([u, 0.5 * u])
    out = jax.vmap(lambda w: bratu_residual(w, lam, problem))(batch)
    for i in range(2):
        single = bratu_residual(batch[i], lam, problem)
        assert_roundoff(
            float(jnp.max(jnp.abs(out[i] - single))), scale=scale, n_ops=16, dtype=dtype, label=f"bratu.vmap{i}"
        )


@pytest.mark.slow  # measured 10-11 s under shared-CPU load
def test_bratu_check_grads():
    """check_grads of bratu_residual with respect to u and lam (fwd and rev, order 1)."""
    problem = _dirichlet_problem((6, 6))
    u = 0.1 * jnp.arange(36.0).reshape(6, 6) / 36.0
    check_grads(
        lambda w, lm: bratu_residual(jnp.asarray(w), jnp.asarray(lm), problem),
        (u, jnp.asarray(6.0)),
        order=1,
        modes=["fwd", "rev"],
    )


# ---------------------------------------------------------------- invalid configuration


INVALID = {
    "ks_n_odd": (lambda: KuramotoSivashinsky(n=15), "n"),
    "ks_n_small": (lambda: KuramotoSivashinsky(n=2), "n"),
    "upwind_a_nonpositive": (lambda: UpwindAdvection1D(n=16, a=0.0), "a"),
    "upwind_n_zero": (lambda: UpwindAdvection1D(n=0), "n"),
    "harmonic_omega_nonpositive": (lambda: HarmonicOscillator(omega=0.0), "omega"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static configuration raises ValueError naming the offending field."""
    build, field = INVALID[rule]
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        build()
