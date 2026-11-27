"""Unit tests of cfdlab.ibm.brinkman (contract docs/design/phase-05.md sections 5.4, 8 and 2.2).

Brinkman penalization (Angot, Bruneau and Fabrie 1999, doi:10.1007/s002110050401): the term
``-chi (u - u_s) / eta`` on face velocities with ``eta = params["eta"]``, its split into the linear part
``-chi u / eta`` and the affine part ``chi u_s / eta`` (AbstractForcing contract), hand values of the face
mask of a level set, and the D4 checklist (dtype, jit, vmap, check_grads in ``u`` and ``eta``, retracing,
invalid configuration).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.brinkman import BrinkmanPenalization, mask_from_level_set
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

F64 = jnp.float64
ETA = 1.0e-2


def _channel_grid():
    """Periodic-in-x channel y in [-1.5, 1.5] with 6 cells across (h = 0.5): fluid |y| < 1, solid beyond."""
    return StaggeredGrid(shape=(2, 6), lower=(0.0, -1.5), upper=(1.0, 1.5), periodic=(True, False), halo=1)


def _channel_level_set(x):
    """Signed distance to the walls |y| = 1, negative in the solid (|y| > 1)."""
    return 1.0 - jnp.abs(x[..., 1])


def _random_faces(grid, seed, dtype=F64):
    shapes = [grid.measure(f"face{d}").shape for d in range(grid.ndim)]
    keys = jax.random.split(jax.random.key(seed), len(shapes))
    return tuple(jax.random.normal(k, s, dtype) for k, s in zip(keys, shapes, strict=True))


def _brinkman(grid, dtype=F64, seed=9):
    mask = mask_from_level_set(grid, _channel_level_set)
    mask = tuple(m.astype(dtype) for m in mask)
    return BrinkmanPenalization(mask=mask, solid_velocity=_random_faces(grid, seed, dtype))


def test_mask_from_level_set_hand_values():
    """Face mask of the channel: u faces at y = -1.25, -0.75, ..., 1.25 and v faces at y = -1.5, -1.0, ..., 1.5."""
    g = _channel_grid()
    chi_u, chi_v = mask_from_level_set(g, _channel_level_set)
    assert chi_u.shape == g.measure("face0").shape == (2, 6)
    assert chi_v.shape == g.measure("face1").shape == (2, 7)
    np.testing.assert_array_equal(np.asarray(chi_u[0]), [1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(np.asarray(chi_v[1]), [1, 0, 0, 0, 0, 0, 1])  # |y| = 1 is fluid (phi = 0)
    assert chi_u.dtype == g.coordinates("face0").dtype


def test_force_hand_value_and_split():
    """F = -chi (u - u_s)/eta equals linear_part(u) + affine_part(t), with linear -chi u/eta, affine chi u_s/eta."""
    g = _channel_grid()
    b = _brinkman(g)
    assert b.implicit is True
    u = _random_faces(g, 3)
    params = {"eta": ETA}
    f = b(u, 0.0, params)
    lin = b.linear_part(u, params)
    aff = b.affine_part(0.0, params)
    for d in range(2):
        chi, us = b.mask[d], b.solid_velocity[d]
        assert_array_roundoff(f[d], -chi * (u[d] - us) / ETA, n_ops=3, dtype=F64, label="brinkman_hand")
        assert_array_roundoff(lin[d], -chi * u[d] / ETA, n_ops=2, dtype=F64, label="brinkman_linear")
        assert_array_roundoff(aff[d], chi * us / ETA, n_ops=2, dtype=F64, label="brinkman_affine")
        assert_array_roundoff(lin[d] + aff[d], f[d], n_ops=4, dtype=F64, label="brinkman_split")
        fluid = np.asarray(chi) == 0
        assert float(np.max(np.abs(np.asarray(f[d])[fluid]))) == 0.0  # the fluid region is untouched


def test_linear_part_is_linear():
    """linear_part(a u + c w) = a linear_part(u) + c linear_part(w) (linearity in u, Angot et al. 1999)."""
    g = _channel_grid()
    b = _brinkman(g)
    u, w = _random_faces(g, 4), _random_faces(g, 5)
    params = {"eta": ETA}
    lhs = b.linear_part(tuple(2.0 * a - 0.5 * c for a, c in zip(u, w, strict=True)), params)
    lu, lw = b.linear_part(u, params), b.linear_part(w, params)
    for d in range(2):
        assert_array_roundoff(lhs[d], 2.0 * lu[d] - 0.5 * lw[d], n_ops=6, dtype=F64, label="brinkman_linearity")


BAD = {
    "mask_vs_solid_velocity": "solid_velocity",
    "component_count": "components",
    "velocity_shape": "mask",
}


def _bad_config(rule):
    g = _channel_grid()
    mask = mask_from_level_set(g, _channel_level_set)
    us = _random_faces(g, 1)
    if rule == "mask_vs_solid_velocity":
        return lambda: BrinkmanPenalization(mask=mask, solid_velocity=(us[0], us[1][:, :-1]))
    if rule == "component_count":
        return lambda: BrinkmanPenalization(mask=mask, solid_velocity=(us[0],))
    b = BrinkmanPenalization(mask=mask, solid_velocity=us)
    other = StaggeredGrid(shape=(2, 4), lower=(0.0, -1.5), upper=(1.0, 1.5), periodic=(True, False), halo=1)
    return lambda: b(_random_faces(other, 2), 0.0, {"eta": ETA})


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.2 rule: mask shapes must equal the face shapes (of the solid velocity and of the velocity)."""
    with pytest.raises(ValueError, match=BAD[rule]):
        _bad_config(rule)()


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 masks and velocities give float32 forces; jit and eager agree to round-off."""
    g = _channel_grid()
    b32 = _brinkman(g, jnp.float32)
    f32 = b32(_random_faces(g, 6, jnp.float32), 0.0, {"eta": ETA})
    assert all(a.dtype == jnp.float32 for a in f32)
    b = _brinkman(g)
    u = _random_faces(g, 7)
    eager = b(u, 0.0, {"eta": ETA})
    jitted = eqx.filter_jit(lambda bb, uu: bb(uu, 0.0, {"eta": ETA}))(b, u)
    for a, c in zip(jitted, eager, strict=True):
        assert_array_roundoff(a, c, n_ops=3, dtype=F64, label="brinkman_jit_eager")


def test_vmap_matches_loop():
    """Batching over eta with jax.vmap equals the per-eta loop (shape contract under vmap)."""
    g = _channel_grid()
    b = _brinkman(g)
    u = _random_faces(g, 8)
    etas = jnp.asarray([1.0e-1, 1.0e-2, 1.0e-3])
    out = jax.vmap(lambda e: b(u, 0.0, {"eta": e}))(etas)
    assert out[0].shape == (3, 2, 6)
    assert out[1].shape == (3, 2, 7)
    for k in range(3):
        ref = b(u, 0.0, {"eta": etas[k]})
        for d in range(2):
            assert_array_roundoff(out[d][k], ref[d], n_ops=3, dtype=F64, label="brinkman_vmap")


def test_check_grads():
    """The term is linear in u and smooth in eta > 0: forward and reverse derivatives (section 8)."""
    g = _channel_grid()
    b = _brinkman(g)
    u = _random_faces(g, 10)

    def force(u0, u1, eta):
        return b((jnp.asarray(u0), jnp.asarray(u1)), 0.0, {"eta": jnp.asarray(eta)})

    check_grads(force, (*u, 0.05), order=2, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted calls with the same shapes and dtypes trace once."""
    g = _channel_grid()
    b = _brinkman(g)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def force(uu, eta):
        return b(uu, 0.0, {"eta": eta})

    for k in range(3):
        force(_random_faces(g, 20 + k), jnp.asarray(ETA * (k + 1)))
    assert np.isfinite(float(force(_random_faces(g, 30), jnp.asarray(ETA))[0][0, 0]))
