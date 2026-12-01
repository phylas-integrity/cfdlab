"""cfdlab.dem.cfd_dem.voidage: void fraction eps = 1 - S(V_p) by kernel deposition (contract 3.12).

Sections: hand values of one sphere (Peskin4 weights phi(0) = 1/2, phi(1/2) = (2 + sqrt 2) / 8, phi(1) = 1/4),
volume consistency sum (1 - eps) h^3 = sum V_p (partition of unity) at cells and faces, eps <= 1, masking of
inactive slots, the underflow flag and check_void_fraction, ValueError rules, shape, dtype, jit, vmap, AD and
retracing.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.cfd_dem.voidage import VoidFraction, check_void_fraction
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4, Roma3
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

F64 = "float64"
N = 8
H = 1.0 / N
GRID = StaggeredGrid(shape=(N, N, N), lower=(0.0, 0.0, 0.0), upper=(1.0, 1.0, 1.0), periodic=(True,) * 3, halo=1)
KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}


@eqx.filter_jit
def _fields(vf: VoidFraction, p: ParticleContainer) -> tuple[Any, ...]:
    """Jitted (cells, face0, face1, face2) of one configuration (jit equals eager: test_shape_dtype_jit_vmap)."""
    return (vf.cells(p, GRID), *vf.faces(p, GRID))


def _spheres(x: Any, d: Any, active: Any = None, dtype: Any = jnp.float64) -> ParticleContainer:
    x = np.asarray(x, float)
    cap = x.shape[0]
    active = np.ones(cap, bool) if active is None else np.asarray(active, bool)
    return ParticleContainer(
        positions=jnp.asarray(x, dtype),
        velocities=jnp.zeros((cap, 3), dtype),
        volumes=jnp.asarray(math.pi * np.asarray(d, float) ** 3 / 6.0 * np.ones(cap), dtype),
        active=jnp.asarray(active),
        overflow=jnp.asarray(False),
        ndim=3,
    )


def _config_c(cap: int = 48, n: int = 40, seed: int = 0, dtype: Any = jnp.float64) -> ParticleContainer:
    """Contract P09-C10 configuration C: 40 spheres d = 0.08 at uniform random positions, capacity 48."""
    rng = np.random.default_rng(seed)
    x = np.zeros((cap, 3))
    x[:n] = rng.uniform(0.0, 1.0, (n, 3))
    x[n:] = 0.5  # inactive slots placed on top of the domain centre: must not contribute
    return _spheres(x, 0.08, active=np.arange(cap) < n, dtype=dtype)


def test_hand_values_one_sphere():
    """One sphere at cell centre (i+1/2) h: eps = 1 - V_p prod_d phi(r_d) / h^3 with Peskin4 phi values."""
    c = (3.5 * H, 4.5 * H, 2.5 * H)
    p = _spheres([c], 0.1)
    vp = math.pi * 0.1**3 / 6.0
    vf = VoidFraction(kernel=Peskin4(), eps_min=0.05)
    eps, f0, f1, f2 = _fields(vf, p)
    p0, ph, p1 = 0.5, (2.0 + math.sqrt(2.0)) / 8.0, 0.25
    got = [eps[3, 4, 2], eps[4, 4, 2], eps[4, 5, 2], eps[4, 5, 3], eps[0, 0, 0]]
    want = [1 - vp * p0**3 / H**3, 1 - vp * p1 * p0**2 / H**3, 1 - vp * p1**2 * p0 / H**3, 1 - vp * p1**3 / H**3, 1.0]
    assert_array_roundoff(jnp.stack(got), want, n_ops=40, dtype=F64, label="cells_hand")
    # face d point i sits at x_d = i h: the sphere at (i + 1/2) h is h/2 from faces i and i + 1
    got_f = [f0[3, 4, 2], f0[4, 4, 2], f1[3, 5, 2], f2[3, 4, 3], f2[3, 4, 4]]
    want_f = [
        1 - vp * ph * p0**2 / H**3,
        1 - vp * ph * p0**2 / H**3,
        1 - vp * ph * p0**2 / H**3,
        1 - vp * ph * p0**2 / H**3,
        1 - vp * (2.0 - math.sqrt(2.0)) / 8.0 * p0**2 / H**3,
    ]
    assert_array_roundoff(jnp.stack(got_f), want_f, n_ops=40, dtype=F64, label="faces_hand")


@pytest.mark.parametrize("kname", list(KERNELS))
def test_volume_consistency(kname):
    """Partition of unity: sum_cells (1 - eps) h^3 = sum_p V_p at cells and at each face set (contract 3.12)."""
    p = _config_c()
    vf = VoidFraction(kernel=KERNELS[kname], eps_min=0.05)
    total = float(jnp.sum(jnp.where(p.active, p.volumes, 0.0)))
    cap = p.active.shape[0]
    out = _fields(vf, p)
    sets = {"cells": out[0], **{f"face{d}": e for d, e in enumerate(out[1:])}}
    for name, eps in sets.items():
        assert eps.shape == (N, N, N)
        dev = float(jnp.sum(1.0 - eps)) * H**3 - total
        assert_roundoff(dev, scale=total, n_ops=64 * cap, dtype=F64, label=f"{kname}_{name}_volume")


@pytest.mark.parametrize("kname", list(KERNELS))
def test_void_fraction_bounds(kname):
    """Nonnegative kernels give eps <= 1 exactly; configuration C keeps eps > 0 (no underflow)."""
    p = _config_c()
    vf = VoidFraction(kernel=KERNELS[kname], eps_min=0.05)
    eps, *faces = _fields(vf, p)
    assert bool(jnp.all(eps <= 1.0))
    for e in faces:
        assert bool(jnp.all(e <= 1.0))
    assert_positive(eps, scale=1.0, label=f"{kname}_eps_positive")
    assert not bool(vf.underflow(eps))
    check_void_fraction(eps, vf.eps_min)


# Inactive-slot comparison (Phase 09 amendment 24): each eps value is 1 minus a sum of at most n = 40 stencil
# contributions (one per active sphere whose 4^3 Peskin4 stencil covers the point), each a product of 4 factors
# (three kernel values and V_p / h^3), then the subtraction from 1: n_ops = 40 + 4 + 1.
INACTIVE_N_OPS = 45
INACTIVE_LEAK = 1.0e-3  # negative control: an inactive slot leaking this fraction of its volume


def _inactive_defect(p: ParticleContainer, alone: ParticleContainer) -> tuple[float, float]:
    """``max |eps(p) - eps(alone)|`` and its round-off scale ``max (1 + S(V_p))``, the operands of ``1 - S``."""
    vf = VoidFraction(kernel=Peskin4(), eps_min=0.05)
    got, ref = np.asarray(_fields(vf, p)[0]), np.asarray(_fields(vf, alone)[0])
    return float(np.max(np.abs(got - ref))), float(np.max(1.0 + (1.0 - ref)))


def test_inactive_slots_ignored():
    """Inactive slots contribute nothing: the field equals that of the active spheres alone, to round-off.

    ``assert_roundoff(max |eps - eps_alone|, scale = max (1 + S(V_p)), n_ops = 45)`` (Phase 09 amendment 24, human
    ruling of 2026-11-30): the scatter-add order of the deposit sum may differ between capacities 48 and 40.
    """
    p = _config_c()
    n = int(jnp.sum(p.active))
    alone = _spheres(np.asarray(p.positions[:n]), 0.08)
    defect, scale = _inactive_defect(p, alone)
    assert_roundoff(defect, scale=scale, n_ops=INACTIVE_N_OPS, dtype=F64, label="voidage.inactive_slots")


def test_inactive_slots_leak_negative_control():
    """Negative control: an inactive slot that leaks 1e-3 of its volume into the deposit fails the comparison."""
    p = _config_c()
    n = int(jnp.sum(p.active))
    alone = _spheres(np.asarray(p.positions[:n]), 0.08)
    leaky = eqx.tree_at(
        lambda c: (c.volumes, c.active),
        p,
        (jnp.where(p.active, p.volumes, INACTIVE_LEAK * p.volumes), jnp.ones_like(p.active)),
    )
    defect, scale = _inactive_defect(leaky, alone)
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=INACTIVE_N_OPS, dtype=F64, label="voidage.inactive_leak")


def test_underflow_flag_and_check():
    """30 spheres d = 0.3 stacked in one cell drive eps below eps_min = 0.05: flag set, check raises naming the cell."""
    p = _spheres(np.tile([[0.5 * H, 0.5 * H, 0.5 * H]], (30, 1)), 0.3)
    vf = VoidFraction(kernel=Peskin4(), eps_min=0.05)
    eps = _fields(vf, p)[0]
    assert bool(vf.underflow(eps))
    assert vf.underflow(eps).shape == ()
    with pytest.raises(RuntimeError, match=r"\(0, 0, 0\)"):
        check_void_fraction(eps, vf.eps_min)


@pytest.mark.parametrize("rule", ["eps_min_zero", "eps_min_one"])
def test_invalid_config_raises(rule):
    """ValueError rule of contract section 2.2: eps_min outside (0, 1) raises with the field named."""
    value = {"eps_min_zero": 0.0, "eps_min_one": 1.0}[rule]
    with pytest.raises(ValueError, match="eps_min"):
        VoidFraction(kernel=Peskin4(), eps_min=value)


def test_eps_min_static_float():
    """eps_min is a static float field (no integer lies in (0, 1), so the int-coercion case is vacuous here)."""
    vf = VoidFraction(kernel=Roma3(), eps_min=0.25)
    assert isinstance(vf.eps_min, float)
    assert jax.tree_util.tree_leaves(vf) == []


@pytest.mark.slow  # measured 28.6 s (float32) and 19.6 s (float64) on the loaded laptop
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shape_dtype_jit_vmap(dtype):
    """The cell and face fields keep the grid shape and dtype (float32 stays float32); jit, vmap and eager agree."""
    vf = VoidFraction(kernel=Peskin4(), eps_min=0.05)
    states = [_config_c(seed=k, dtype=dtype) for k in range(3)]
    tag = str(np.dtype(dtype))

    def fn(p):
        return (vf.cells(p, GRID), *vf.faces(p, GRID))

    eager = fn(states[0])
    jitted = eqx.filter_jit(fn)(states[0])
    vm = jax.vmap(fn)(jax.tree.map(lambda *a: jnp.stack(a), *states))
    assert len(eager) == 4
    for k in range(4):
        assert eager[k].shape == (N, N, N)
        assert eager[k].dtype == dtype
        assert jitted[k].dtype == dtype
        assert vm[k].shape == (3, N, N, N)
        assert_array_roundoff(jitted[k], eager[k], n_ops=64 * 48, dtype=tag, label=f"jit_{k}_{tag}")
        for b in range(3):
            assert_array_roundoff(
                vm[k][b], _fields(vf, states[b])[k], n_ops=64 * 48, dtype=tag, label=f"vmap_{k}{b}_{tag}"
            )
    flag = vf.underflow(eager[0])
    assert flag.dtype == jnp.bool_
    assert flag.shape == ()


@pytest.mark.slow  # measured 12.7 s on the loaded laptop
def test_check_grads_positions():
    """The kernels are C^1, so eps is differentiable in the sphere positions: fwd and rev pass check_grads."""
    vf = VoidFraction(kernel=Peskin4(), eps_min=0.05)
    p = _config_c(cap=6, n=6, seed=3)

    def f(x):
        q = eqx.tree_at(lambda t: t.positions, p, jnp.asarray(x))
        return jnp.concatenate([vf.cells(q, GRID).ravel(), vf.faces(q, GRID)[1].ravel()])

    check_grads(jax.jit(f), (p.positions,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    vf = VoidFraction(kernel=Roma3(), eps_min=0.05)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(p):
        return vf.cells(p, GRID)

    for k in range(3):
        assert bool(jnp.all(run(_config_c(seed=k)) <= 1.0))
