"""cfdlab.lbm.lattices: D2Q9, D3Q19 and D3Q27 velocity sets, equilibrium and moments (criterion P08-C01).

Sections: exact weights and their float copies, lattice isotropy to rank 5 in exact Fraction arithmetic with a
rank-6 negative control, velocity ordering and opposites, equilibrium moments of order 0 to 3 (the third moment
misses ``rho u u u``, Qian and Orszag 1993), the Guo half-force shift of ``macroscopic``, then the unit checklist
(hand values, invalid config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import itertools
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.lbm.lattices import (
    d2q9,
    d3q19,
    d3q27,
    equilibrium,
    isotropic_tensor,
    lattice,
    macroscopic,
    moment,
    weight_moment,
)
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

NAMES = ["d2q9", "d3q19", "d3q27"]
Q = {"d2q9": 9, "d3q19": 19, "d3q27": 27}
CS2 = Fraction(1, 3)


def _norm2(v):
    return sum(x * x for x in v)


def _random_state(d, n=50):
    """Contract data: 50 nodes, default_rng(0), rho = 1 + 0.1 N(0,1), u = 0.1 N(0,1) per component."""
    rng = np.random.default_rng(0)
    rho = 1.0 + 0.1 * rng.standard_normal(n)
    u = 0.1 * rng.standard_normal((n, d))
    return jnp.asarray(rho), jnp.asarray(u)


# --------------------------------------------------------------------------------------------
# weights and isotropy
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_weights_sum_to_one(name):
    """Normalization of the quadrature weights: sum_i w_i = 1 exactly (Qian, d'Humieres and Lallemand 1992)."""
    lat = lattice(name)
    assert sum(lat.weights_exact, Fraction(0)) == Fraction(1)
    w = np.asarray(lat.w())
    assert w.dtype == np.float64
    assert_roundoff(abs(float(np.sum(w)) - 1.0), scale=1.0, n_ops=lat.q, dtype="float64", label=f"{name}_wsum")
    for i, wi in enumerate(lat.weights_exact):
        assert w[i] == float(wi), f"{name}: w()[{i}] = {w[i]!r} != float({wi})"


@pytest.mark.parametrize("n", range(6))
@pytest.mark.parametrize("name", NAMES)
def test_isotropy_to_fourth_order(name, n):
    """Lattice isotropy: sum_i w_i c_i^(n) equals the isotropic tensor c_s^n (sum of delta pairings), n <= 5, exactly.

    Odd ranks vanish; rank 2 is ``c_s^2 delta``; rank 4 is ``c_s^4 (delta delta + delta delta + delta delta)``
    (Qian, d'Humieres and Lallemand 1992; Shan, Yuan and Chen 2006).
    """
    lat = lattice(name)
    bad = [a for a in itertools.product(range(lat.d), repeat=n) if weight_moment(lat, a) != isotropic_tensor(lat.d, a)]
    assert bad == [], f"{name} rank {n}: {len(bad)} non-isotropic tuples, first {bad[:3]}"


@pytest.mark.parametrize(("name", "n_bad"), [("d2q9", 2), ("d3q19", 93), ("d3q27", 3)])
def test_sixth_order_not_isotropic(name, n_bad):
    """Negative control: rank-6 lattice moments are not isotropic (the check above can fail); measured counts."""
    lat = lattice(name)
    bad = [a for a in itertools.product(range(lat.d), repeat=6) if weight_moment(lat, a) != isotropic_tensor(lat.d, a)]
    assert len(bad) == n_bad
    a0 = (0,) * 6
    assert weight_moment(lat, a0) == Fraction(1, 3)
    assert isotropic_tensor(lat.d, a0) == 15 * CS2**3 == Fraction(5, 9)


def test_isotropic_tensor_hand_values():
    """Isotropic tensor values by hand: rank 0 is 1, odd ranks 0, delta_ab c_s^2, c_s^4 pairing counts 3 and 1."""
    assert isotropic_tensor(2, ()) == 1
    assert isotropic_tensor(3, (0, 1, 2)) == 0
    assert isotropic_tensor(3, (1, 1)) == CS2
    assert isotropic_tensor(3, (0, 1)) == 0
    assert isotropic_tensor(2, (0, 0, 0, 0)) == 3 * CS2**2
    assert isotropic_tensor(2, (0, 1, 0, 1)) == CS2**2
    assert isotropic_tensor(3, (0, 0, 1, 1, 2, 2)) == CS2**3


# --------------------------------------------------------------------------------------------
# velocity set
# --------------------------------------------------------------------------------------------

D2Q9_ORDER = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


@pytest.mark.parametrize("name", NAMES)
def test_velocity_set(name):
    """Velocity ordering of contract section 2.2 (product order, stable-sorted by |c|^2), opposites and index."""
    lat = lattice(name)
    d = {"d2q9": 2, "d3q19": 3, "d3q27": 3}[name]
    keep = 2 if name == "d3q19" else d
    expected = tuple(sorted((v for v in itertools.product((0, 1, -1), repeat=d) if _norm2(v) <= keep), key=_norm2))
    assert lat.name == name
    assert lat.d == d
    assert lat.q == Q[name] == len(lat.velocities) == len(lat.weights_exact) == len(lat.opposite)
    assert lat.velocities == expected
    if name == "d2q9":
        assert lat.velocities == D2Q9_ORDER
    c = np.asarray(lat.c())
    assert c.shape == (lat.q, d)
    assert np.issubdtype(c.dtype, np.integer)
    for i, ci in enumerate(lat.velocities):
        assert np.array_equal(c[i], np.asarray(ci))
        assert np.array_equal(c[lat.opposite[i]], -c[i])
        assert lat.index(ci) == i
        assert lat.weights_exact[lat.opposite[i]] == lat.weights_exact[i]


def test_builders_match_lattice():
    """lattice(name) returns the builder's lattice (equal static data)."""
    assert lattice("d2q9") == d2q9()
    assert lattice("d3q19") == d3q19()
    assert lattice("d3q27") == d3q27()


def test_weight_hand_values():
    """Weights by hand: D2Q9 4/9, 1/9, 1/36; D3Q19 1/3, 1/18, 1/36; D3Q27 8/27, 2/27, 1/54, 1/216 by |c|^2."""
    tables = {
        "d2q9": {0: Fraction(4, 9), 1: Fraction(1, 9), 2: Fraction(1, 36)},
        "d3q19": {0: Fraction(1, 3), 1: Fraction(1, 18), 2: Fraction(1, 36)},
        "d3q27": {0: Fraction(8, 27), 1: Fraction(2, 27), 2: Fraction(1, 54), 3: Fraction(1, 216)},
    }
    for name, table in tables.items():
        lat = lattice(name)
        assert lat.cs2_exact == CS2
        for v, w in zip(lat.velocities, lat.weights_exact, strict=True):
            assert w == table[_norm2(v)]


# --------------------------------------------------------------------------------------------
# equilibrium moments and the Guo shift
# --------------------------------------------------------------------------------------------


def _moment_scale(c, f, alphas):
    """Return the max over nodes of sum_i |f_i| prod_k |c_{i, alpha_k}| (summed magnitudes of the cancelling terms)."""
    weight = np.prod(np.abs(c[:, list(alphas)]), axis=1) if alphas else np.ones(c.shape[0])
    return float(np.max(np.abs(f) @ weight))


def _expected_moment(rho, u, alphas):
    """rho, rho u_a, rho (c_s^2 delta_ab + u_a u_b) and the isotropic third moment rho c_s^2 (u delta + ...)."""
    cs2 = 1.0 / 3.0
    n = len(alphas)
    if n == 0:
        return rho
    if n == 1:
        return rho * u[:, alphas[0]]
    if n == 2:
        a, b = alphas
        return rho * (cs2 * (a == b) + u[:, a] * u[:, b])
    a, b, cc = alphas
    return rho * cs2 * (u[:, a] * (b == cc) + u[:, b] * (a == cc) + u[:, cc] * (a == b))


@pytest.mark.parametrize("name", NAMES)
def test_equilibrium_moments_exact(name):
    """Hermite equilibrium moments of order 0 to 3 at round-off; the third misses rho u u u.

    Moments rho, rho u, rho (c_s^2 I + u u) and the isotropic third moment hold at round-off; the full
    Maxwellian third moment adds rho u u u, which the second-order truncation misses (Qian and Orszag 1993).
    """
    lat = lattice(name)
    rho, u = _random_state(lat.d)
    f = equilibrium(lat, rho, u)
    assert f.shape == (50, lat.q)
    fn, rn, un, c = np.asarray(f), np.asarray(rho), np.asarray(u), np.asarray(lat.c())
    n_ops = 2 * lat.q + 8
    worst = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for n in range(4):
        for a in itertools.product(range(lat.d), repeat=n):
            m = np.asarray(moment(lat, f, a))
            defect = float(np.max(np.abs(m - _expected_moment(rn, un, a))))
            worst[n] = max(worst[n], defect)
            scale = _moment_scale(c, fn, a)
            assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_feq_m{n}_{a}")
    print(f"{name}: worst moment defects by order {worst}")
    # full Maxwellian third moment misses rho u_a u_b u_c
    full_defect, ruuu, scale3 = 0.0, 0.0, 0.0
    for a in itertools.product(range(lat.d), repeat=3):
        m = np.asarray(moment(lat, f, a))
        miss = rn * un[:, a[0]] * un[:, a[1]] * un[:, a[2]]
        full_defect = max(full_defect, float(np.max(np.abs(m - (_expected_moment(rn, un, a) + miss)))))
        ruuu = max(ruuu, float(np.max(np.abs(miss))))
        scale3 = max(scale3, _moment_scale(c, fn, a))
    print(f"{name}: full third-moment defect {full_defect:.4e}, max |rho u u u| {ruuu:.4e}")
    assert_roundoff(full_defect - ruuu, scale=scale3 + ruuu, n_ops=n_ops, dtype="float64", label=f"{name}_m3_miss")
    with pytest.raises(ToleranceError):
        assert_roundoff(full_defect, scale=scale3, n_ops=n_ops, dtype="float64", label=f"{name}_m3_full_neg")


@pytest.mark.parametrize("name", NAMES)
def test_macroscopic_guo_shift(name):
    """Guo, Zheng and Shi 2002 velocity: u = (sum_i f_i c_i + F/2) / rho, bitwise against the formula."""
    lat = lattice(name)
    rng = np.random.default_rng(1)
    f = jnp.asarray(0.05 + rng.random((6, lat.q)))
    force = jnp.asarray(1e-3 * rng.standard_normal((6, lat.d)))
    c = lat.c(f.dtype)
    rho_ref = jnp.sum(f, axis=-1)
    mom = jnp.einsum("...q,qd->...d", f, c)
    rho, u = macroscopic(lat, f, force)
    assert np.array_equal(np.asarray(rho), np.asarray(rho_ref))
    assert np.array_equal(np.asarray(u), np.asarray((mom + 0.5 * force) / rho_ref[..., None]))
    rho0, u0 = macroscopic(lat, f)
    assert np.array_equal(np.asarray(rho0), np.asarray(rho_ref))
    assert np.array_equal(np.asarray(u0), np.asarray(mom / rho_ref[..., None]))
    assert not np.array_equal(np.asarray(u0), np.asarray(u))


# --------------------------------------------------------------------------------------------
# unit checklist: hand values, config, shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def test_equilibrium_hand_values():
    """Second-order Hermite equilibrium by hand: f_i^eq = w_i rho at rest.

    D2Q9 at u = (0.1, 0): f_1 (c = (0,1)) = (1/9)(1 - 0.015), f_3 (c = (1,0)) = (1/9)(1 + 0.3 + 0.045 - 0.015).
    """
    lat = d2q9()
    rho = jnp.asarray([2.0])
    f0 = equilibrium(lat, rho, jnp.zeros((1, 2)))
    assert_array_roundoff(f0[0], 2.0 * lat.w(), n_ops=8, dtype="float64", label="feq_rest")
    f = equilibrium(lat, jnp.asarray([1.0]), jnp.asarray([[0.1, 0.0]]))
    hand = jnp.asarray([(1 - 0.015) / 9, (1 + 0.3 + 0.045 - 0.015) / 9])
    assert_array_roundoff(f[0, jnp.asarray([1, 3])], hand, n_ops=8, dtype="float64", label="feq_hand")


INVALID = {
    "index_not_in_set": lambda: d2q9().index((2, 0)),
    "index_wrong_length": lambda: d3q19().index((1, 0)),
    "index_d3q19_corner": lambda: d3q19().index((1, 1, 1)),
    "weight_moment_alpha_range": lambda: weight_moment(d2q9(), (0, 2)),
    "isotropic_tensor_alpha_range": lambda: isotropic_tensor(2, (-1,)),
    "moment_alpha_range": lambda: moment(d2q9(), jnp.ones((3, 9)), (3,)),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static arguments raise ValueError: velocities not in the set, direction indices outside 0 .. d-1."""
    match = "velocity" if rule.startswith("index") else "alpha"
    with pytest.raises(ValueError, match=match):
        INVALID[rule]()


def test_int_config_accepted():
    """Integer configuration is accepted: integer velocities in index, integer direction tuples, integer dtype c()."""
    lat = d3q27()
    assert lat.index((1, -1, 0)) == lat.velocities.index((1, -1, 0))
    assert weight_moment(lat, (2, 2)) == CS2
    assert isotropic_tensor(3, (2, 2)) == CS2
    c = lat.c(jnp.int32)
    assert c.dtype == jnp.int32
    f = jnp.ones((2, lat.q))
    assert_array_roundoff(moment(lat, f, (1, 1)), jnp.full((2,), 18.0), n_ops=lat.q, dtype="float64", label="int_m")


def _grid_state(lat, dtype):
    shape = (4, 3) if lat.d == 2 else (3, 2, 2)
    rng = np.random.default_rng(2)
    rho = jnp.asarray(1.0 + 0.1 * rng.standard_normal(shape), dtype=dtype)
    u = jnp.asarray(0.05 * rng.standard_normal((*shape, lat.d)), dtype=dtype)
    return rho, u


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", NAMES)
def test_shape_dtype_jit_vmap(name, dtype):
    """Shape and dtype contract: grid shape kept, float32 stays float32; jit, vmap and eager agree at round-off.

    Covers equilibrium, macroscopic and moment, and the c(dtype) and w(dtype) cast copies.
    """
    lat = lattice(name)
    tag = np.dtype(dtype).name
    rho, u = _grid_state(lat, dtype)
    assert lat.w(dtype).dtype == dtype
    assert lat.c(dtype).dtype == dtype
    f = equilibrium(lat, rho, u)
    assert f.shape == (*rho.shape, lat.q)
    assert f.dtype == dtype
    r2, u2 = macroscopic(lat, f, 1e-3 * u)
    assert r2.shape == rho.shape
    assert u2.shape == u.shape
    assert r2.dtype == dtype
    assert u2.dtype == dtype
    m = moment(lat, f, (0, 1))
    assert m.shape == rho.shape
    assert m.dtype == dtype
    n_ops = 2 * lat.q + 8
    fj = jax.jit(equilibrium, static_argnums=0)(lat, rho, u)
    assert fj.dtype == dtype
    assert_array_roundoff(fj, f, n_ops=n_ops, dtype=tag, label=f"{name}_feq_jit_{tag}")
    rj, uj = jax.jit(macroscopic, static_argnums=0)(lat, f, 1e-3 * u)
    assert_array_roundoff(rj, r2, n_ops=n_ops, dtype=tag, label=f"{name}_rho_jit_{tag}")
    assert_array_roundoff(uj, u2, n_ops=n_ops, dtype=tag, label=f"{name}_u_jit_{tag}")
    mj = jax.jit(moment, static_argnums=(0, 2))(lat, f, (0, 1))
    assert_array_roundoff(mj, m, n_ops=n_ops, dtype=tag, label=f"{name}_m_jit_{tag}")
    fv = jax.vmap(lambda r, v: equilibrium(lat, jnp.asarray(r), jnp.asarray(v)))(rho, u)
    assert_array_roundoff(fv, f, n_ops=n_ops, dtype=tag, label=f"{name}_feq_vmap_{tag}")
    rv, uv = jax.vmap(lambda g: macroscopic(lat, g))(f)
    r0, u0 = macroscopic(lat, f)
    assert_array_roundoff(rv, r0, n_ops=n_ops, dtype=tag, label=f"{name}_rho_vmap_{tag}")
    assert_array_roundoff(uv, u0, n_ops=n_ops, dtype=tag, label=f"{name}_u_vmap_{tag}")
    mv = jax.vmap(lambda g: moment(lat, g, (0, 1)))(f)
    assert_array_roundoff(mv, m, n_ops=n_ops, dtype=tag, label=f"{name}_m_vmap_{tag}")


@pytest.mark.slow  # measured 18.9 s to 28.4 s per case on the loaded laptop
@pytest.mark.parametrize("name", NAMES)
def test_check_grads(name):
    """equilibrium, macroscopic and moment are polynomial or rational in their inputs: fwd and rev check_grads."""
    lat = lattice(name)
    rho, u = _grid_state(lat, jnp.float64)
    f = equilibrium(lat, rho, u)
    check_grads(lambda r, v: equilibrium(lat, jnp.asarray(r), jnp.asarray(v)), (rho, u), order=2, modes=("fwd", "rev"))
    check_grads(
        lambda g, F: macroscopic(lat, jnp.asarray(g), jnp.asarray(F)), (f, 1e-3 * u), order=1, modes=("fwd", "rev")
    )
    check_grads(lambda g: moment(lat, jnp.asarray(g), (0, 0, 1)), (f,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    lat = d2q9()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(rho, u):
        f = equilibrium(lat, rho, u)
        return macroscopic(lat, f)

    jr = jax.jit(run)
    jr(jnp.ones((4, 3)), jnp.zeros((4, 3, 2)))
    jr(2.0 * jnp.ones((4, 3)), 0.01 * jnp.ones((4, 3, 2)))
