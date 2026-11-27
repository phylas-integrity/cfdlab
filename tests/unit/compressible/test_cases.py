"""Unit tests of `cfdlab.compressible.cases`, contract docs/design/phase-04.md sections 2.2, 2.3 and 9.3.

Laws checked: the a-priori time-step rule ``dt = cfl / max(sum_d (|v_d| + c)/dx_d + 2 nu_eff sum_d dx_d^-2)``,
``n = ceil(T/dt)``, ``dt = T/n`` of section 2.2 (hand values on uniform states); the generic smoke data formulas of
section 9.3 (an independent NumPy evaluation); free-stream preservation of SSPRK3 with the conservative update
(Shu and Osher 1988, doi:10.1016/0021-9991(88)90177-5), which gives the hand value ``J = rho^2 (1 + (N - 1)/(2N))``
of the objective on a uniform state; and equality of the checkpointed and unrolled objectives (Griewank and Walther
2000, doi:10.1145/347837.347846: checkpointing changes memory, not values).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import Periodic
from cfdlab.compressible import models as M
from cfdlab.compressible.cases import (
    COMPRESSIBLE_ROWS,
    compressible_objective,
    fixed_dt_case,
    make_model,
    smoke_case,
    unrolled_objective,
)
from cfdlab.compressible.eos import conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.fv.cases import smoke_case as fv1d_smoke_case
from cfdlab.fv.models import AdvectionRusanovPC
from cfdlab.fv.reconstruction.limiters import VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import HLLC
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

GAMMA = 1.4
P = Periodic()
CLASSES = list(M.COMPRESSIBLE_MODELS)
IDS = [c.__name__ for c in CLASSES]
E2 = M.Euler2DHLLCMUSCLVanLeer


def _build(cls, shape=None, mu=None, maps=None):
    d = cls.components.ndim
    shape = shape or ((6, 5) if d == 2 else (4, 4, 4))
    return make_model(
        cls,
        shape=shape,
        lower=(0.0,) * d,
        upper=(1.0,) * d,
        rules=tuple((P, P) for _ in range(len(shape))),
        maps=maps,
        betas=None if maps is None else (1.2,) * d,
        gamma=GAMMA,
        gas_constant=1.0,
        mu=(0.01 if cls.components.viscous else 0.0) if mu is None else mu,
        prandtl=0.72,
    )


def _uniform(model, w, dtype=jnp.float64):
    shape = model.scheme.grid.shape
    return primitive_to_conserved(model.scheme.law.eos, jnp.broadcast_to(jnp.asarray(w, dtype), (*shape, len(w))))


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_make_model_components(cls):
    """Section 9.3: law by dimension, MUSCL(VanLeer()), HLLC, UniformGrid halo 2, ViscousFlux and ZS(1e-13) by row."""
    m = _build(cls)
    s, c = m.scheme, cls.components
    assert type(m) is cls
    assert type(s.law) is (EulerSweep2D if c.ndim == 2 else EulerSweep3D)
    assert (s.law.eos.gamma, s.law.eos.gas_constant) == (GAMMA, 1.0)
    assert isinstance(s.reconstruction, MUSCL)
    assert isinstance(s.reconstruction.limiter, VanLeer)
    assert isinstance(s.flux, HLLC)
    assert isinstance(s.grid, UniformGrid)
    assert s.grid.halo == 2
    assert s.variables == c.variables
    assert isinstance(s.viscous, ViscousFlux) == c.viscous
    if c.viscous:
        assert (s.viscous.mu, s.viscous.prandtl) == (0.01, 0.72)
    assert isinstance(s.positivity, ZhangShuLimiter) == c.positivity
    if c.positivity:
        assert s.positivity.eps == 1e-13


def test_make_model_stretched_grid():
    """Section 9.3: maps given gives a StretchedGrid with those maps and betas (halo 2)."""
    m = _build(E2, maps=("tanh", "sinh"))
    assert isinstance(m.scheme.grid, StretchedGrid)
    assert m.scheme.grid.halo == 2
    assert m.scheme.grid.shape == (6, 5)


def _uniform_case_args(rule):
    m = _build(E2)
    t_end, cfl = {"t_end": (0.0, 0.4), "cfl_zero": (0.1, 0.0), "cfl_above_one": (0.1, 1.5)}[rule]
    return m, _uniform(m, (1.0, 0.1, 0.2, 1.0)), t_end, cfl


# rule -> (call raising ValueError, message pattern)
INVALID = {
    "n_lt_2g": (lambda: _build(E2, shape=(6, 3)), "n_d must be"),
    "mu_euler": (lambda: _build(E2, mu=0.01), "Euler row"),
    "mu_zero_ns": (lambda: _build(M.NS2DHLLCMUSCLVanLeer, mu=0.0), "Navier-Stokes row"),
    "t_end": (lambda: _fixed(*_uniform_case_args("t_end")), "t_end"),
    "cfl_zero": (lambda: _fixed(*_uniform_case_args("cfl_zero")), "cfl"),
    "cfl_above_one": (lambda: _fixed(*_uniform_case_args("cfl_above_one")), "cfl"),
    "n_steps": (lambda: compressible_objective(_build(E2), SSPRK3(), 0.01, 0, {}, checkpoint_inner=True), "n_steps"),
    "dt": (lambda: compressible_objective(_build(E2), SSPRK3(), 0.0, 1, {}, checkpoint_inner=True), "dt"),
    "unrolled": (lambda: unrolled_objective(fv1d_smoke_case(AdvectionRusanovPC)), "AbstractCompressibleModel"),
}


def _fixed(m, u, t_end, cfl):
    return fixed_dt_case(m, u, t_end=t_end, cfl=cfl)


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.3 case-builder rules: n_d < 2g, mu by row, t_end <= 0, cfl outside (0, 1], objective inputs."""
    call, pattern = INVALID[rule]
    with pytest.raises(ValueError, match=pattern):
        call()


def _smoke_primitives(shape):
    """Section 9.3 formulas evaluated independently in NumPy at x_d = (i_d + 1/2)/n_d."""
    d = len(shape)
    x = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n for n in shape], indexing="ij"), axis=-1)
    tau = 2.0 * np.pi
    rho = 1 + 0.2 * np.sin(tau * x[..., 0] + 0.3) + 0.1 * np.cos(tau * (x[..., d - 1] + 2 * x[..., 0]) + 1.1)
    v = [0.4 + 0.15 * np.sin(tau * (x[..., k] + 2 * x[..., (k + 1) % d]) + 0.7 * k + 0.2) for k in range(d)]
    p = 1 + 0.1 * np.cos(tau * (x[..., 0] - x[..., d - 1]) + 2.0) + 0.05 * np.sin(4 * np.pi * x[..., d // 2])
    return np.stack([rho, *v, p], axis=-1)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_smoke_case_data_and_step(cls):
    """Section 9.3: periodic (16, 16) or (4, 4, 4), the generic formulas, one SSPRK3 step, dt = 0.4 max_stable_dt."""
    case = smoke_case(cls)
    m = case.model
    d = cls.components.ndim
    shape = (16, 16) if d == 2 else (4, 4, 4)
    assert type(m) is cls
    assert m.scheme.grid.shape == shape
    assert all(type(a) is Periodic and type(b) is Periodic for a, b in m.scheme.bc.rules)
    assert isinstance(case.stepper, SSPRK3)
    assert case.n_steps == 1
    assert case.params == {}
    assert case.state0.shape == (*shape, d + 2)
    assert case.state0.dtype == jnp.float64
    w = conserved_to_primitive(m.scheme.law.eos, case.state0)
    assert_array_roundoff(w, _smoke_primitives(shape), n_ops=16, dtype="float64", label="smoke formulas")
    if cls.components.viscous:
        assert (m.scheme.viscous.mu, m.scheme.viscous.prandtl) == (0.01, 0.72)
    ref = 0.4 * float(m.max_stable_dt(case.state0, {}))
    assert isinstance(case.dt, float)
    assert_roundoff(case.dt - ref, scale=ref, n_ops=1, dtype="float64", label="smoke dt")
    for name, g in m.symmetry_actions():
        assert not bool(jnp.array_equal(g(case.state0), case.state0)), name
    assert bool(jnp.all(m.conserved_totals(case.state0) != 0.0))


@pytest.mark.parametrize("cls", [E2, M.NS2DHLLCMUSCLVanLeer], ids=["euler", "ns"])
def test_fixed_dt_case_rounding(cls):
    """Section 2.2 by hand: dt0 = cfl/(sum_d (|v_d| + c) n_d + 2 nu_eff sum_d n_d^2), n = ceil(T/dt0), dt = T/n."""
    m = _build(cls)
    u = _uniform(m, (1.0, 0.1, 0.2, 1.0))
    c = math.sqrt(GAMMA)
    nu = max(4.0 / 3.0, GAMMA / 0.72) * 0.01 if cls.components.viscous else 0.0
    rate = (0.1 + c) * 6 + (0.2 + c) * 5 + 2.0 * nu * (36 + 25)
    t_end = 0.1
    n = math.ceil(t_end / (0.4 / rate))
    case = fixed_dt_case(m, u, t_end=t_end, cfl=0.4)
    assert case.n_steps == n
    assert isinstance(case.n_steps, int)
    assert isinstance(case.dt, float)
    assert_roundoff(case.dt - t_end / n, scale=t_end / n, n_ops=16, dtype="float64", label="dt")
    assert_roundoff(case.dt * case.n_steps - t_end, scale=t_end, n_ops=4, dtype="float64", label="T")
    assert case.model is m
    assert case.state0 is u
    assert isinstance(case.stepper, SSPRK3)


def test_objective_hand_value_and_checkpoint_equality():
    """Uniform state is preserved, so J = rho^2 (1 + (N - 1)/(2N)); checkpointed equals unrolled (round-off)."""
    m = _build(E2)
    u = _uniform(m, (1.1, 0.3, -0.2, 0.9))
    case = fixed_dt_case(m, u, t_end=0.02, cfl=0.4)
    n_cells = 30
    hand = 1.1**2 * (1.0 + (n_cells - 1) / (2.0 * n_cells))
    n_ops = case.n_steps * m.ops_per_step()
    j_ck = float(case.objective(u))
    assert_roundoff(j_ck - hand, scale=hand, n_ops=n_ops, dtype="float64", label="J hand")
    j_un = float(unrolled_objective(case)(u))
    assert_roundoff(j_un - j_ck, scale=hand, n_ops=n_ops, dtype="float64", label="checkpoint vs unrolled")
    j_direct = compressible_objective(m, SSPRK3(), case.dt, case.n_steps, {}, checkpoint_inner=False)(u)
    assert_roundoff(float(j_direct) - j_un, scale=hand, n_ops=n_ops, dtype="float64", label="direct")


def test_smoke_objective_checkpoint_equality():
    """Section 9.3: the smoke objective with and without checkpointing returns the same value (round-off)."""
    case = smoke_case(E2)
    n_ops = case.model.ops_per_step()
    a = case.objective(case.state0)
    b = unrolled_objective(case)(case.state0)
    assert a.shape == ()
    assert bool(jnp.isfinite(a))
    assert_roundoff(float(a - b), scale=float(jnp.abs(a)), n_ops=n_ops, dtype="float64", label="smoke J")


def test_objective_float32_and_jit():
    """Dtype-generic: a float32 state gives a float32 objective; jit of the objective equals eager (round-off)."""
    m = _build(E2)
    u = _uniform(m, (1.1, 0.3, -0.2, 0.9), dtype=jnp.float32)
    case = fixed_dt_case(m, u, t_end=0.01, cfl=0.4)
    j = case.objective(u)
    assert j.dtype == jnp.float32
    jj = jax.jit(case.objective)(u)
    assert_roundoff(float(jj - j), scale=float(j), n_ops=case.n_steps * m.ops_per_step(), dtype="float32", label="jit")


def test_rows_identity():
    """COMPRESSIBLE_ROWS: five rows in COMPRESSIBLE_MODELS order; factory builds the class; metadata identical."""
    assert [e.metadata for e in COMPRESSIBLE_ROWS] == [c.metadata for c in CLASSES]
    assert all(e.metadata is c.metadata for e, c in zip(COMPRESSIBLE_ROWS, CLASSES, strict=True))
    for e, c in zip(COMPRESSIBLE_ROWS, CLASSES, strict=True):
        assert e.factory.func is make_model
        assert e.factory.args == (c,)
        assert e.smoke_case.func is smoke_case
        assert e.smoke_case.args == (c,)
