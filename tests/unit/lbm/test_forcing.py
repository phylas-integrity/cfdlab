"""cfdlab.lbm.forcing: the Guo source term and the force field read from params (fast-tier unit tests).

Sections: moments of the Guo source (zeroth 0, first ``F``, second ``u F + F u``, with a naive-source negative
control on the second moment), hand values, ``force_field`` shapes and ValueError rules, then the unit checklist
(int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.lbm.forcing import force_field, guo_source
from cfdlab.lbm.lattices import d2q9, lattice
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

NAMES = ["d2q9", "d3q19", "d3q27"]


def _state(d, n=50, seed=0, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    u = jnp.asarray(0.1 * rng.standard_normal((n, d)), dtype=dtype)
    force = jnp.asarray(1e-3 * rng.standard_normal((n, d)), dtype=dtype)
    return u, force


def _naive_source(lat, force):
    return lat.w(force.dtype) * 3.0 * jnp.einsum("...d,qd->...q", force, lat.c(force.dtype))


# --------------------------------------------------------------------------------------------
# moments of the source
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_guo_source_moments(name):
    """Guo, Zheng and Shi 2002 source moments: sum_i S_i = 0 and sum_i S_i c_i = F (lattice isotropy, P08-C01).

    Round-off scales of the contract (section 9): ``sum_i |S_i|`` and ``sum_i |S_i| |c_ia|``, ``n_ops = 4 q``.
    """
    lat = lattice(name)
    u, force = _state(lat.d)
    s = np.asarray(guo_source(lat, u, force))
    c = np.asarray(lat.velocities, dtype=np.float64)
    f_np = np.asarray(force)
    n_ops = 4 * lat.q
    for node in range(s.shape[0]):
        assert_roundoff(
            float(np.sum(s[node])),
            scale=float(np.sum(np.abs(s[node]))),
            n_ops=n_ops,
            dtype="float64",
            label=f"{name}_S_m0",
        )
        for a in range(lat.d):
            assert_roundoff(
                float(np.sum(s[node] * c[:, a]) - f_np[node, a]),
                scale=float(np.sum(np.abs(s[node]) * np.abs(c[:, a]))),
                n_ops=n_ops,
                dtype="float64",
                label=f"{name}_S_m1_{a}",
            )


@pytest.mark.parametrize("name", NAMES)
def test_guo_source_second_moment(name):
    """Guo source second moment sum_i S_i c_ia c_ib = u_a F_b + F_a u_b (Guo, Zheng and Shi 2002, eq. 20).

    Negative control: the naive source ``w_i c_i.F / c_s^2`` has zero second moment, so it fails this check.
    """
    lat = lattice(name)
    u, force = _state(lat.d, seed=1)
    c = np.asarray(lat.velocities, dtype=np.float64)
    u_np, f_np = np.asarray(u), np.asarray(force)
    n_ops = 4 * lat.q
    for src, tag in ((guo_source(lat, u, force), "guo"), (_naive_source(lat, force), "naive")):
        s = np.asarray(src)
        m2 = np.einsum("nq,qa,qb->nab", s, c, c)
        ref = u_np[:, :, None] * f_np[:, None, :] + f_np[:, :, None] * u_np[:, None, :]
        scale = float(np.max(np.einsum("nq,qa,qb->nab", np.abs(s), np.abs(c), np.abs(c)) + np.abs(ref)))
        defect = float(np.max(np.abs(m2 - ref)))
        if tag == "guo":
            assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_S_m2")
        else:
            with pytest.raises(ToleranceError):
                assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_naive_m2_neg")


def test_guo_source_hand_values():
    """Guo source by hand on D2Q9: S_i = w_i [3 (c_i - u).F + 9 (c_i.u)(c_i.F)].

    At u = 0, F = (1, 0): S = 3 w_i c_ix, so S_3 = 1/3, S_4 = -1/3, S_5 = 1/12 and S_0 = S_1 = 0. At u = (0.1, 0):
    S_0 = (4/9)(-0.3) = -2/15, S_3 = (1/9)(2.7 + 0.9) = 0.4, S_4 = (1/9)(-3.3 + 0.9) = -4/15.
    """
    lat = d2q9()
    force = jnp.asarray([[1.0, 0.0]])
    s0 = guo_source(lat, jnp.zeros((1, 2)), force)[0]
    hand0 = jnp.asarray([0.0, 0.0, 0.0, 1 / 3, -1 / 3, 1 / 12, 1 / 12, -1 / 12, -1 / 12])
    assert_array_roundoff(s0, hand0, n_ops=8, dtype="float64", label="guo_hand_rest")
    s1 = guo_source(lat, jnp.asarray([[0.1, 0.0]]), force)[0]
    hand1 = jnp.asarray([-2 / 15, 0.4, -4 / 15])
    assert_array_roundoff(s1[jnp.asarray([0, 3, 4])], hand1, n_ops=8, dtype="float64", label="guo_hand_moving")


# --------------------------------------------------------------------------------------------
# force_field
# --------------------------------------------------------------------------------------------


def test_force_field_shapes():
    """force_field contract: None or absent key gives None; a (d,) vector is broadcast; a (*shape, d) field is kept."""
    shape, d = (4, 3), 2
    assert force_field({}, shape, d, jnp.float64) is None
    assert force_field({"force": None}, shape, d, jnp.float64) is None
    vec = jnp.asarray([1e-3, -2e-3])
    out = force_field({"force": vec}, shape, d, jnp.float64)
    assert out is not None
    assert out.shape == (*shape, d)
    assert np.array_equal(np.asarray(out), np.broadcast_to(np.asarray(vec), (*shape, d)))
    field = jnp.asarray(np.random.default_rng(3).standard_normal((*shape, d)))
    out2 = force_field({"force": field}, shape, d, jnp.float64)
    assert out2 is not None
    assert np.array_equal(np.asarray(out2), np.asarray(field))
    out3 = force_field({"force": field}, shape, d, jnp.float32)
    assert out3 is not None
    assert out3.dtype == jnp.float32


INVALID = {
    "force_scalar": lambda: force_field({"force": jnp.asarray(1.0)}, (4, 3), 2, jnp.float64),
    "force_vector_length": lambda: force_field({"force": jnp.ones(3)}, (4, 3), 2, jnp.float64),
    "force_field_grid": lambda: force_field({"force": jnp.ones((4, 4, 2))}, (4, 3), 2, jnp.float64),
    "force_field_components": lambda: force_field({"force": jnp.ones((4, 3, 3))}, (4, 3), 2, jnp.float64),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid force shapes raise ValueError: only (d,) or (*shape, d) are accepted (contract section 3.2)."""
    with pytest.raises(ValueError, match="force"):
        INVALID[rule]()


def test_int_config_accepted():
    """Integer configuration is accepted: an integer force vector and integer grid shape are cast to the dtype."""
    out = force_field({"force": jnp.asarray([1, 0])}, (2, 2), 2, jnp.float64)
    assert out is not None
    assert out.dtype == jnp.float64
    s = guo_source(d2q9(), jnp.zeros((2, 2, 2)), out)
    assert_array_roundoff(s[0, 0, 3], jnp.asarray(1 / 3), n_ops=8, dtype="float64", label="int_force_S3")


# --------------------------------------------------------------------------------------------
# unit checklist: shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", NAMES)
def test_shape_dtype_jit_vmap(name, dtype):
    """Shape and dtype contract: grid shape kept, float32 stays float32; jit, vmap and eager agree at round-off."""
    lat = lattice(name)
    tag = np.dtype(dtype).name
    shape = (4, 3) if lat.d == 2 else (3, 2, 2)
    u, force = _state(lat.d, n=int(np.prod(shape)), seed=2, dtype=dtype)
    u = u.reshape((*shape, lat.d))
    ff = force_field({"force": force.reshape((*shape, lat.d))}, shape, lat.d, dtype)
    assert ff is not None
    s = guo_source(lat, u, ff)
    assert s.shape == (*shape, lat.q)
    assert s.dtype == dtype
    n_ops = 4 * lat.q
    sj = jax.jit(guo_source, static_argnums=0)(lat, u, ff)
    assert sj.dtype == dtype
    assert_array_roundoff(sj, s, n_ops=n_ops, dtype=tag, label=f"{name}_S_jit_{tag}")
    sv = jax.vmap(lambda a, b: guo_source(lat, jnp.asarray(a), jnp.asarray(b)))(u, ff)
    assert_array_roundoff(sv, s, n_ops=n_ops, dtype=tag, label=f"{name}_S_vmap_{tag}")
    vec = jnp.ones(lat.d, dtype=dtype)
    fj = jax.jit(lambda p: force_field(p, shape, lat.d, dtype))({"force": vec})
    assert fj is not None
    assert fj.dtype == dtype
    assert fj.shape == (*shape, lat.d)


@pytest.mark.parametrize("name", NAMES)
def test_check_grads(name):
    """guo_source is bilinear in (u, F) and force_field is linear in the force: fwd and rev check_grads, order 1."""
    lat = lattice(name)
    u, force = _state(lat.d, n=3, seed=4)
    check_grads(lambda a, b: guo_source(lat, jnp.asarray(a), jnp.asarray(b)), (u, force), order=1, modes=("fwd", "rev"))
    check_grads(
        lambda v: force_field({"force": jnp.asarray(v)}, (3,), lat.d, jnp.float64),
        (force[0],),
        order=1,
        modes=("fwd", "rev"),
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    lat = d2q9()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(u, vec):
        ff = force_field({"force": vec}, (4, 3), 2, u.dtype)
        assert ff is not None  # why: narrows Optional for pyright; force is always given here
        return guo_source(lat, u, ff)

    jr = jax.jit(run)
    jr(jnp.zeros((4, 3, 2)), jnp.ones(2))
    jr(0.01 * jnp.ones((4, 3, 2)), 2.0 * jnp.ones(2))
