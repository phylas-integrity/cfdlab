"""AD tier for the Phase 05 incompressible rows and stepper configurations (contract section 8, build step 29).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``x0`` along ``dx``,
``r0(h) = |J(x0 + h dx) - J(x0)| = O(h)`` and ``r1(h) = |J(x0 + h dx) - J(x0) - h dJ| = O(h^2)``
(``assert_taylor_slopes``, ``hs = h0 2^-k``, ``k = 0..4``, ``h0 = 1e-2``), with the precondition
``h0 |dJ| / r1(h0) >= 10`` asserted per sequence (the first-order term dominates; Phase 06 amendment 9, conductor
rule for step 29). Rematerialization changes memory, not values (Griewank and Walther 2000): the checkpointed
gradient equals the unrolled one at round-off. Implicit solves are lineax primitives differentiated implicitly.
Undeclared modes raise ``ValueError`` (KICKOFF rule).

Per configuration: (1) ``jax.grad`` of ``J(s0, params) = sum(leaves(s_T)^2) + sum(snapshots)`` (snapshots of
``case.objective`` from ``integrate``, ``gcd(n_steps, 4)`` of them) with respect to ``s0`` and ``params`` with
``checkpoint_inner=True`` equals ``False`` (``assert_array_roundoff``, ``n_ops = n_steps ops_per_step``); (2) Taylor
slopes of ``J`` along a ``jax.random.key(2)`` direction in ``s0`` and along ``params["nu"]`` (direction 1) or
``params["Ra"]`` (direction ``Ra``), with ``dJ`` from the checkpointed gradient; (3) forward mode: Taylor slopes of
the one-step map ``J1(s) = sum(leaves(step(s))^2)`` with ``dJ1`` from ``jax.jvp`` along ``jax.random.key(3)``
(``scale = |J1(s)|``); (4) the undeclared mode ``vjp_implicit`` raises from ``require_ad_mode``.

Configurations: the registry rows with ``vjp_checkpointed`` among ``ins2d`` and ``boussinesq2d`` (their smoke
cases), and the stepper configurations of section 8 (scoped exception, section 9): ``ChorinProjection`` and
``IncrementalPressureCorrection`` (standard) on the MAC row's model, ``PISO(n_correctors=2)`` on the collocated row's
model. Every test obtains its case through ``require_ad_mode`` (``cfdlab.registry.admodes``) before differentiating;
a stepper configuration is gated by the row whose model it uses. No reference-registry key is used.

References
----------
- A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
- A. J. Chorin, Math. Comp. 22, 745-762, 1968, doi:10.1090/S0025-5718-1968-0242392-2.
- J. van Kan, SIAM J. Sci. Stat. Comput. 7, 870-891, 1986, doi:10.1137/0907059.
- R. I. Issa, J. Comput. Phys. 62, 40-65, 1986, doi:10.1016/0021-9991(86)90099-9.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import AbstractObservable, Case, SnapshotRecorder, SolverEntry
from cfdlab.incompressible.fractional_step import ChorinProjection, IncrementalPressureCorrection
from cfdlab.incompressible.piso import PISO
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_taylor_slopes
from cfdlab.time.integrate import integrate
from cfdlab.verification.exact.incompressible import on_faces, taylor_green

pytestmark = pytest.mark.ad

DTYPE = "float64"
H0 = 1.0e-2
BOUSSINESQ_KEY = "fd2d.boussinesq.mac.projection"
# h0 = 5e-4 where the h0 = 1e-2 sequence fails the step-ratio precondition (measured ratios at 1e-2: MAC state 0.94,
# Chorin and IPC one-step jvp 1.15, vorticity state 3.28 and one-step jvp 2.84, collocated state 3.56 and one-step
# jvp 2.33, PISO one-step jvp 1.13); the directions stay key(2) and key(3) (Phase 06 amendment 9 precedent)
H0_SMALL = {
    ("fd2d.ins.mac.projection", "state"),
    ("chorin", "jvp"),
    ("ipc_standard", "jvp"),
    ("fd2d.ins.vorticity.arakawa", "state"),
    ("fd2d.ins.vorticity.arakawa", "jvp"),
    ("fv2d.ins.collocated.rhiechow", "state"),
    ("fv2d.ins.collocated.rhiechow", "jvp"),
    ("piso", "jvp"),
    (BOUSSINESQ_KEY, "param"),
    (BOUSSINESQ_KEY, "jvp"),
}
# amendment 19(a): the Boussinesq state sequence starts at h0 = 1e-5 (ratio 0.01 at 1e-2, 10.21 at 1e-5)
H0_TINY = {(BOUSSINESQ_KEY, "state")}
BOUSSINESQ_OFFSET = 1.0e-2  # amendment 19(a): base state s0 + 1e-2 d, d from key(4) (conduction is Ra-independent)
# (test, configuration) pairs measured over 10 s on the development laptop
SLOW = {
    ("ckpt", "fd2d.ins.mac.projection"),
    ("ckpt", "chorin"),
    ("ckpt", "ipc_standard"),
    ("state", "fd2d.ins.mac.projection"),
    ("param", "fd2d.ins.mac.projection"),
    ("state", "chorin"),
    ("param", "chorin"),
    ("state", "ipc_standard"),
    ("param", "ipc_standard"),
    ("ckpt", "fd2d.ins.vorticity.arakawa"),
    ("state", "fd2d.ins.vorticity.arakawa"),
    ("param", "fd2d.ins.vorticity.arakawa"),
    ("jvp", "fd2d.ins.vorticity.arakawa"),
    ("ckpt", "fv2d.ins.collocated.rhiechow"),
    ("state", "fv2d.ins.collocated.rhiechow"),
    ("param", "fv2d.ins.collocated.rhiechow"),
    ("ckpt", "piso"),
    ("state", "piso"),
    ("param", "piso"),
    ("ckpt", BOUSSINESQ_KEY),
    ("state", BOUSSINESQ_KEY),
    ("param", BOUSSINESQ_KEY),
    ("jvp", BOUSSINESQ_KEY),
}
MIN_STEP_RATIO = 10.0  # precondition h0 |dJ| / r1(h0) >= 10: first-order term dominates (named threshold)
CG_RTOL = 1.0e-13  # implicit CG of the Chorin and IPC configurations (solver configuration, section 8 table)
CG_ATOL = 1.0e-13
MAC_KEY = "fd2d.ins.mac.projection"
COLLOCATED_KEY = "fv2d.ins.collocated.rhiechow"
REVERSE_MODES = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
EQUATIONS = ("ins2d", "boussinesq2d")
FAMILIES = ("fd", "fv")  # the Phase 05 rows; the spectral ins2d rows have their own AD file
# configurations measured clean and declared so far (29a: the MAC row and its stepper configurations; 29b vorticity;
# 29c collocated and PISO; 29d Boussinesq), in registry order then the stepper configurations
EXPECTED_CONFIGS = (
    COLLOCATED_KEY,
    MAC_KEY,
    "fd2d.ins.vorticity.arakawa",
    BOUSSINESQ_KEY,
    "chorin",
    "ipc_standard",
    "piso",
)


class _Qoi(AbstractObservable):
    """Snapshot observable ``case.objective(s)`` (dimensionless quantity of interest)."""

    name: ClassVar[str] = "qoi"
    units: ClassVar[str] = "1"
    f: Callable[[Any], Any] = eqx.field(static=True)

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return self.f(s)


@dataclasses.dataclass(frozen=True)
class Config:
    """An AD configuration: the gating row, how to build its case from the row's case, and the parameter."""

    name: str
    entry: SolverEntry
    build: Callable[[SolverEntry, Case], Case]
    param: str


def _smoke(entry: SolverEntry, case: Case) -> Case:
    return case


def _perturbed(entry: SolverEntry, case: Case) -> Case:
    """Boussinesq smoke case about ``s0 + 1e-2 d``, ``d`` from ``key(4)`` (amendment 19(a)): ``dJ/dRa != 0``."""
    leaves, treedef = jax.tree.flatten(case.state0)
    keys = jax.random.split(jax.random.key(4), len(leaves))
    d = [jax.random.normal(k, x.shape, x.dtype) for k, x in zip(keys, leaves, strict=True)]
    s0 = jax.tree.unflatten(treedef, [x + BOUSSINESQ_OFFSET * y for x, y in zip(leaves, d, strict=True)])
    return dataclasses.replace(case, state0=s0)


def _mac_tg_state(model: Any) -> Any:
    """Taylor-Green plus ``0.1 sin 2y`` in ``u`` at the MAC points (section 8 table)."""
    u, v = on_faces(taylor_green, model.grid, 0.0, {"nu": 0.05})
    y = model.grid.coordinates("face0")[..., 1]
    return (u + 0.1 * jnp.sin(2.0 * y), v)


def _chorin(entry: SolverEntry, case: Case) -> Case:
    """``ChorinProjection``, 16 x 16, ``nu = 0.05``, ``dt = 0.1``, 4 snapshots x 4 steps, CG and FFT."""
    model = entry.factory(shape=(16, 16))
    stepper = ChorinProjection(implicit_solver=CG(rtol=CG_RTOL, atol=CG_ATOL))
    return Case(model, stepper, _mac_tg_state(model), {"nu": 0.05}, 0.1, 16, case.objective)


def _ipc(entry: SolverEntry, case: Case) -> Case:
    """``IncrementalPressureCorrection`` (standard), same problem as the Chorin configuration."""
    model = entry.factory(shape=(16, 16))
    stepper = IncrementalPressureCorrection(implicit_solver=CG(rtol=CG_RTOL, atol=CG_ATOL), rotational=False)
    return Case(model, stepper, _mac_tg_state(model), {"nu": 0.05}, 0.1, 16, case.objective)


def _piso(entry: SolverEntry, case: Case) -> Case:
    """``PISO(n_correctors=2)``, collocated Taylor-Green 16 x 16, ``nu = 0.1``, ``dt = h/16``, 4 x 4, DenseLU."""
    stepper = PISO(momentum_solver=DenseLU(throw=False), pressure_solver=DenseLU(throw=False), n_correctors=2)
    return dataclasses.replace(case, stepper=stepper, n_steps=16)


def _param_name(entry: SolverEntry) -> str:
    return "Ra" if entry.metadata.equations == "boussinesq2d" else "nu"


ALL_ROWS = [e for e in registry.select() if e.metadata.equations in EQUATIONS and e.metadata.family in FAMILIES]


def _rows() -> list[SolverEntry]:
    return [e for e in ALL_ROWS if "vjp_checkpointed" in e.metadata.ad_modes]


def _configs() -> list[Config]:
    """Registry rows with reverse modes, then the stepper configurations whose gating row declares them."""
    out = [
        Config(e.metadata.key, e, _perturbed if e.metadata.key == BOUSSINESQ_KEY else _smoke, _param_name(e))
        for e in _rows()
    ]
    declared = {e.metadata.key: e for e in _rows()}
    for name, key, build in (
        ("chorin", MAC_KEY, _chorin),
        ("ipc_standard", MAC_KEY, _ipc),
        ("piso", COLLOCATED_KEY, _piso),
    ):
        if key in declared:
            out.append(Config(name, declared[key], build, "nu"))
    return out


CONFIGS = _configs()


def _case(cfg: Config, mode: Any) -> Case:
    """Return the configuration's case, obtained through ``require_ad_mode`` (raises for an undeclared mode)."""
    return cfg.build(cfg.entry, require_ad_mode(cfg.entry, mode))


def _params(case: Case) -> dict[str, Any]:
    return {k: jnp.asarray(v, DTYPE) for k, v in case.params.items()}


def _sumsq(tree: Any) -> Any:
    return sum(jnp.sum(x * x) for x in jax.tree.leaves(tree))


def _rollout(case: Case, flag: bool) -> Callable[[Any, Any], Any]:
    """``J(s0, params) = sum(leaves(s_T)^2) + sum(snapshots of case.objective)`` through ``integrate``."""
    n_snapshots = math.gcd(case.n_steps, 4)
    recorder = SnapshotRecorder(observables=(_Qoi(case.objective),), every=case.n_steps // n_snapshots)

    def j(s0: Any, params: Any) -> Any:
        s, (snaps,) = integrate(
            case.model,
            case.stepper,
            s0,
            t0=0.0,
            dt=case.dt,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params=params,
            checkpoint_inner=flag,
        )
        return _sumsq(s) + jnp.sum(snaps)

    return jax.jit(j)


def _direction(tree: Any, key: int) -> Any:
    leaves, treedef = jax.tree.flatten(tree)
    keys = jax.random.split(jax.random.key(key), len(leaves))
    return jax.tree.unflatten(
        treedef, [jax.random.normal(k, x.shape, x.dtype) for k, x in zip(keys, leaves, strict=True)]
    )


def _axpy(h: float, d: Any, x: Any) -> Any:
    return jax.tree.map(lambda a, b: a + h * b, x, d)


def _vdot(a: Any, b: Any) -> float:
    return float(sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)))


def _flat(tree: Any) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(tree)])


def _steps(cfg: Config, kind: str) -> list[float]:
    """``hs = h0 2^-k``, ``k = 0..4``; ``h0 = 1e-2``, ``5e-4`` in ``H0_SMALL``, ``1e-5`` in ``H0_TINY``."""
    h0 = 1.0e-5 if (cfg.name, kind) in H0_TINY else 5.0e-4 if (cfg.name, kind) in H0_SMALL else H0
    return [h0 * 2.0**-k for k in range(5)]


def _taylor(j: Callable[[Any], Any], x0: Any, dx: Any, dj: float, hs: list[float], label: str) -> None:
    j0 = float(j(x0))
    jh = [float(j(_axpy(h, dx, x0))) for h in hs]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, hs, strict=True)]
    ratio = hs[0] * abs(dj) / r1[0]
    print(f"{label}: J0 {j0:.6e} dJ {dj:.6e} r1 {r1[0]:.3e} .. {r1[-1]:.3e} h0|dJ|/r1(h0) {ratio:.2f}")
    assert_positive([ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label=f"{label}:step_ratio")
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=label)


def _cases(test: str) -> list[Any]:
    """``pytest.param`` per configuration, ``slow`` for the pairs in ``SLOW``."""
    return [pytest.param(c, id=c.name, marks=(pytest.mark.slow,) if (test, c.name) in SLOW else ()) for c in CONFIGS]


@pytest.mark.parametrize("cfg", _cases("ckpt"))
def test_checkpointed_equals_unrolled(cfg: Config) -> None:
    """Rematerialization changes memory, not values (Griewank and Walther 2000): equal gradients at round-off.

    ``jax.grad`` of ``J`` with respect to ``(s0, params)``, ``checkpoint_inner=True`` vs ``False``:
    ``assert_array_roundoff(n_ops = n_steps ops_per_step)``, state and parameter gradients separately.
    """
    case = _case(cfg, "vjp_unrolled")
    _case(cfg, "vjp_checkpointed")
    params = _params(case)
    g_c = jax.jit(jax.grad(_rollout(case, True), argnums=(0, 1)))(case.state0, params)
    g_u = jax.jit(jax.grad(_rollout(case, False), argnums=(0, 1)))(case.state0, params)
    n_ops = case.n_steps * case.model.ops_per_step()
    for part, name in ((0, "state"), (1, "params")):
        a, b = _flat(g_c[part]), _flat(g_u[part])
        assert np.all(np.isfinite(a))
        print(f"{cfg.name}:{name} max|g_c - g_u| {np.max(np.abs(a - b)):.3e} scale {np.max(np.abs(b)):.3e}")
        assert_array_roundoff(a, b, n_ops=n_ops, dtype=DTYPE, label=f"{cfg.name}:ckpt_vs_unrolled_{name}")


@pytest.mark.parametrize("cfg", _cases("state"))
def test_taylor_state(cfg: Config) -> None:
    """Taylor's theorem for the checkpointed reverse gradient in ``s0``: remainder slopes 1 and 2 (key(2) direction)."""
    case = _case(cfg, "vjp_checkpointed")
    params = _params(case)
    j = _rollout(case, True)
    g = jax.jit(jax.grad(j))(case.state0, params)
    d = _direction(case.state0, 2)
    _taylor(lambda s: j(s, params), case.state0, d, _vdot(g, d), _steps(cfg, "state"), f"{cfg.name}:taylor_state")


@pytest.mark.parametrize("cfg", _cases("param"))
def test_taylor_param(cfg: Config) -> None:
    """Taylor's theorem for the checkpointed reverse gradient in ``params[nu]`` (direction 1) or ``params[Ra]``."""
    case = _case(cfg, "vjp_checkpointed")
    params = _params(case)
    j = _rollout(case, True)
    g = jax.jit(jax.grad(j, argnums=1))(case.state0, params)
    p0 = params[cfg.param]
    dp = jnp.asarray(1.0 if cfg.param == "nu" else float(p0), DTYPE)
    _taylor(
        lambda p: j(case.state0, {**params, cfg.param: p}),
        p0,
        dp,
        float(g[cfg.param] * dp),
        _steps(cfg, "param"),
        f"{cfg.name}:taylor_{cfg.param}",
    )


@pytest.mark.parametrize("cfg", _cases("jvp"))
def test_jvp_one_step(cfg: Config) -> None:
    """Forward mode is the true derivative of one step: Taylor slopes of ``J1(s) = sum(leaves(step(s))^2)``."""
    case = _case(cfg, "jvp")
    params = _params(case)

    def j1(s: Any) -> Any:
        ss = case.stepper.init(case.model, s, 0.0, case.dt, params)
        return _sumsq(case.stepper.step(case.model, s, ss, 0.0, case.dt, params)[0])

    j1 = jax.jit(j1)
    d = _direction(case.state0, 3)
    dj = float(jax.jit(lambda s, v: jax.jvp(j1, (s,), (v,))[1])(case.state0, d))
    _taylor(j1, case.state0, d, dj, _steps(cfg, "jvp"), f"{cfg.name}:jvp_one_step")


@pytest.mark.parametrize("entry", ALL_ROWS, ids=lambda e: e.metadata.key)
def test_undeclared_mode_raises(entry: SolverEntry) -> None:
    """Undeclared AD mode ``vjp_implicit`` raises a clear ValueError naming the key (KICKOFF rule)."""
    with pytest.raises(ValueError, match=rf"{entry.metadata.key}: AD mode 'vjp_implicit' not declared"):
        require_ad_mode(entry, "vjp_implicit")


def test_declared_configurations() -> None:
    """Section 8 registration rule: exactly the configurations measured clean declare the three modes."""
    assert len(ALL_ROWS) == 4
    assert tuple(c.name for c in CONFIGS) == EXPECTED_CONFIGS
    assert all(c.entry.metadata.ad_modes == REVERSE_MODES for c in CONFIGS)
