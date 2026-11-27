"""cfdlab.lbm.collision: BGK, TRT, MRT and KBC collisions and the KBC stabilizer (fast-tier unit tests).

Sections: hand values and formulas (viscosity, ``tau_minus``, ``ops_per_node``, MRT matrix, ``kbc_gamma``),
reductions (TRT with ``magic = (tau - 1/2)^2`` and MRT with every rate ``1/tau`` equal BGK, KBC unchanged at
equilibrium), the KBC NumPy transcription, node conservation, ValueError rules, then the unit checklist (int config,
shape/dtype/jit/vmap, check_grads, retracing). Contract: docs/design/phase-08.md sections 3.3 and 9.
"""

import itertools
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.lbm.collision import BGK, KBC, MRT, TRT, _kbc_basis, kbc_gamma
from cfdlab.lbm.lattices import d2q9, d3q19, equilibrium, lattice
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

NAMES: list[Literal["d2q9", "d3q19", "d3q27"]] = ["d2q9", "d3q19", "d3q27"]
KBC_NAMES: list[Literal["d2q9", "d3q19", "d3q27"]] = ["d2q9", "d3q27"]
TAU = 0.8


def _noneq(lat, n=12, seed=0, dtype=jnp.float64, amp=0.05):
    """Positive non-equilibrium populations: equilibrium(rho, u) times (1 + amp N(0, 1)) per population."""
    rng = np.random.default_rng(seed)
    rho = 1.0 + 0.1 * rng.standard_normal(n)
    u = 0.05 * rng.standard_normal((n, lat.d))
    e = np.asarray(equilibrium(lat, jnp.asarray(rho), jnp.asarray(u)))
    f = e * (1.0 + amp * rng.standard_normal(e.shape))
    return jnp.asarray(f, dtype=dtype)


def _force(lat, n=12, seed=1, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    return jnp.asarray(1e-3 * rng.standard_normal((n, lat.d)), dtype=dtype)


def _collisions(lat, tau=TAU):
    out = {"bgk": BGK(lat, tau), "trt": TRT(lat, tau)}
    if lat.name == "d2q9":
        out["mrt"] = MRT(lat, tau)
    if lat.name in KBC_NAMES:
        out["kbc"] = KBC(lat, tau)
    return out


def _all_cases():
    return [(name, kind) for name in NAMES for kind in _collisions(lattice(name))]


CASES = _all_cases()


# --------------------------------------------------------------------------------------------
# hand values and formulas
# --------------------------------------------------------------------------------------------


def test_bgk_hand_values():
    """BGK relaxation f* = f - (f - e)/tau (Bhatnagar, Gross and Krook 1954) by hand on D2Q9.

    For f = delta_{i0} (rho = 1, u = 0) the equilibrium is e = w; tau = 1 gives f* = w, tau = 2 gives
    f* = (f + w)/2, so f*_0 = 13/18 and f*_1 = 1/18.
    """
    lat = d2q9()
    f = jnp.zeros((1, 9)).at[0, 0].set(1.0)
    w = jnp.asarray([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
    out1 = BGK(lat, 1.0)(f)[0]
    assert_array_roundoff(out1, w, n_ops=BGK(lat, 1.0).ops_per_node(), dtype="float64", label="bgk_hand_tau1")
    out2 = BGK(lat, 2.0)(f)[0]
    hand2 = jnp.asarray([13 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 72, 1 / 72, 1 / 72, 1 / 72])
    assert_array_roundoff(out2, hand2, n_ops=BGK(lat, 2.0).ops_per_node(), dtype="float64", label="bgk_hand_tau2")


@pytest.mark.parametrize("kind", ["bgk", "trt", "mrt", "kbc"])
def test_viscosity_formula(kind):
    """Shear viscosity nu = c_s^2 (tau - 1/2) = (tau - 1/2)/3 (Chapman-Enskog; Kruger et al. 2017 eq. 4.55).

    At tau = 0.8 the hand value is 0.1 for every collision (KBC: whatever gamma, Dorschner et al. 2016 eq. 5).
    """
    coll = _collisions(d2q9())[kind]
    assert type(coll.viscosity()) is float
    assert_roundoff(coll.viscosity() - 0.1, scale=0.1, n_ops=3, dtype="float64", label=f"{kind}_viscosity")


def test_tau_minus_formula():
    """TRT odd rate tau^- = 1/2 + Lambda/(tau - 1/2) and Lambda_eo = (tau - 1/2)(tau^- - 1/2) (Ginzburg 2008b eq. 2.2).

    Hand value: tau = 0.8, Lambda = 3/16 gives tau^- = 1/2 + 0.1875/0.3 = 1.125.
    """
    trt = TRT(d2q9(), TAU)
    assert trt.magic == 3 / 16
    assert_roundoff(trt.tau_minus() - 1.125, scale=1.125, n_ops=3, dtype="float64", label="trt_tau_minus_hand")
    for tau, magic in ((0.55, 0.25), (1.3, 1 / 12), (2.0, 3 / 16)):
        t = TRT(d2q9(), tau, magic=magic)
        lam = (tau - 0.5) * (t.tau_minus() - 0.5)
        assert_roundoff(lam - magic, scale=magic, n_ops=4, dtype="float64", label=f"trt_lambda_eo_{tau}")


@pytest.mark.parametrize("name", NAMES)
def test_ops_per_node(name):
    """Flop counts of the formulas (contract section 3.3): BGK 12 q, TRT 16 q, MRT 12 q + 2 q^2, KBC 20 q + 4 q^2."""
    lat = lattice(name)
    q = lat.q
    expected = {"bgk": 12 * q, "trt": 16 * q, "mrt": 12 * q + 2 * q * q, "kbc": 20 * q + 4 * q * q}
    for kind, coll in _collisions(lat).items():
        assert coll.ops_per_node() == expected[kind]


def test_mrt_moment_matrix_orthogonal():
    """Lallemand and Luo 2000 D2Q9 basis: M is integer, M M^T is diagonal (orthogonal rows) and M is invertible.

    Hand values: row norms (9, 36, 36, 6, 12, 6, 12, 4, 4); the rest-population column is (1, -4, 4, 0, ..., 0).
    """
    m = np.asarray(MRT(d2q9(), TAU).moment_matrix())
    assert m.shape == (9, 9)
    mi = np.rint(m).astype(np.int64)
    assert np.array_equal(mi.astype(m.dtype), m)
    g = mi @ mi.T
    assert np.array_equal(g, np.diag([9, 36, 36, 6, 12, 6, 12, 4, 4]))
    assert np.array_equal(mi[:, 0], np.asarray([1, -4, 4, 0, 0, 0, 0, 0, 0]))
    assert np.linalg.matrix_rank(m) == 9


@pytest.mark.parametrize("name", KBC_NAMES)
def test_kbc_basis_full_rank(name):
    """KBC natural-moment basis (Bosch et al. 2015): q x q, rank q (measured 9 and 27); groups k, s, h partition it.

    Shear group sizes: 2 (D2Q9) and 5 (D3Q27); kinematic group 1 + d.
    """
    lat = lattice(name)
    b, shear, higher = _kbc_basis(lat.name)
    assert b.shape == (lat.q, lat.q)
    assert np.linalg.matrix_rank(b) == lat.q
    assert len(shear) == (2 if lat.d == 2 else 5)
    kin = set(range(lat.q)) - set(shear) - set(higher)
    assert kin == set(range(lat.d + 1))
    assert not set(shear) & set(higher)


def test_kbc_gamma_hand_value():
    """KBC stabilizer gamma = 1/beta - (2 - 1/beta) <ds|dh>/<dh|dh> (Dorschner et al. 2016 eq. 9) by hand.

    With ds = dh and e = 1 the ratio is 1, so gamma = 2/beta - 2: 2 at beta = 1/2 (tau = 1), 1.2 at tau = 0.8.
    """
    v = jnp.asarray([[0.1, -0.2, 0.05, 0.0, 0.3, -0.1, 0.02, 0.0, 0.01]])
    one = jnp.ones_like(v)
    g1 = kbc_gamma(v, v, one, 0.5)
    assert_roundoff(float(g1[0]) - 2.0, scale=2.0, n_ops=4 * 9, dtype="float64", label="kbc_gamma_hand_tau1")
    g2 = kbc_gamma(v, v, one, 1.0 / (2.0 * TAU))
    assert_roundoff(float(g2[0]) - 1.2, scale=1.6, n_ops=4 * 9, dtype="float64", label="kbc_gamma_hand_tau08")


def test_kbc_gamma_zero_dh_branch():
    """KBC gamma = 2 (the BGK limit) where <dh|dh> = 0 exactly: the jnp.where branch (contract review 1, gap 2).

    Constructed state: dh = 0 at nodes 0 and 2 (exactly zero entropic norm), random elsewhere; gamma equals 2.0
    bitwise there, and the safe denominator keeps the gradient finite at dh = 0.
    """
    rng = np.random.default_rng(5)
    ds = jnp.asarray(0.01 * rng.standard_normal((4, 9)))
    dh = jnp.asarray(0.01 * rng.standard_normal((4, 9))).at[jnp.asarray([0, 2])].set(0.0)
    e = jnp.asarray(0.1 + rng.random((4, 9)))
    beta = 1.0 / (2.0 * TAU)
    g = np.asarray(kbc_gamma(ds, dh, e, beta))
    assert g[0] == 2.0
    assert g[2] == 2.0
    assert np.all(g[[1, 3]] != 2.0)
    g_all = np.asarray(kbc_gamma(ds, jnp.zeros_like(dh), e, beta))
    assert np.array_equal(g_all, np.full(4, 2.0))
    grads = jax.grad(lambda a, b: jnp.sum(kbc_gamma(a, b, e, beta)), argnums=(0, 1))(ds, jnp.zeros_like(dh))
    assert all(bool(np.all(np.isfinite(np.asarray(x)))) for x in grads)


# --------------------------------------------------------------------------------------------
# reductions to BGK and equilibrium
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_trt_magic_bgk_limit_equals_bgk(name, forced):
    """TRT with Lambda = (tau - 1/2)^2 has tau^- = tau and equals BGK (Ginzburg, Verhaeghe and d'Humieres 2008a)."""
    lat = lattice(name)
    f = _noneq(lat)
    force = _force(lat) if forced else None
    for tau in (0.55, TAU, 1.7):
        trt = TRT(lat, tau, magic=(tau - 0.5) ** 2)
        ref = BGK(lat, tau)(f, force)
        n_ops = trt.ops_per_node() + (8 * lat.q if forced else 0)
        assert_array_roundoff(trt(f, force), ref, n_ops=n_ops, dtype="float64", label=f"{name}_trt_bgk_{tau}_{forced}")


@pytest.mark.parametrize("forced", [False, True])
def test_mrt_equal_rates_equals_bgk(forced):
    """MRT with every non-conserved rate 1/tau equals BGK (Lallemand and Luo 2000: M^-1 (I/tau) M = I/tau)."""
    lat = d2q9()
    f = _noneq(lat)
    force = _force(lat) if forced else None
    for tau in (0.55, TAU, 1.7):
        s = 1.0 / tau
        mrt = MRT(lat, tau, s_e=s, s_eps=s, s_q=s)
        ref = BGK(lat, tau)(f, force)
        n_ops = mrt.ops_per_node() + (8 * lat.q if forced else 0)
        assert_array_roundoff(mrt(f, force), ref, n_ops=n_ops, dtype="float64", label=f"mrt_bgk_{tau}_{forced}")


@pytest.mark.parametrize("name", KBC_NAMES)
def test_kbc_unchanged_at_equilibrium(name):
    """KBC leaves an equilibrium unchanged at round-off: df = f - e is round-off, so f* - f = -beta (2 ds + gamma dh).

    gamma itself is not asserted here: the round-off residual makes <dh|dh> positive and gamma arbitrary
    (contract review 1; measured 1.6 at equilibrium(1, 0)).
    """
    lat = lattice(name)
    rng = np.random.default_rng(7)
    rho = jnp.asarray(np.concatenate([[1.0], 1.0 + 0.1 * rng.standard_normal(7)]))
    u = jnp.asarray(np.concatenate([np.zeros((1, lat.d)), 0.05 * rng.standard_normal((7, lat.d))]))
    f = equilibrium(lat, rho, u)
    for tau in (0.5001, TAU, 1.7):
        kbc = KBC(lat, tau)
        assert_array_roundoff(kbc(f), f, n_ops=kbc.ops_per_node(), dtype="float64", label=f"{name}_kbc_eq_{tau}")


# --------------------------------------------------------------------------------------------
# KBC against a NumPy transcription
# --------------------------------------------------------------------------------------------


def _np_kbc_projectors(lat):
    """Independent NumPy transcription of the KBC groups (contract section 3.3): returns P_s, P_h (float64)."""
    d = lat.d
    c = np.asarray(lat.velocities, dtype=np.float64)

    def raw(exps):
        return np.prod(c ** np.asarray(exps, dtype=np.float64), axis=1)

    unit = [tuple(int(a == b) for b in range(d)) for a in range(d)]
    kin = [raw((0,) * d)] + [raw(e) for e in unit]
    diag2 = [raw(tuple(2 * int(a == b) for b in range(d))) for a in range(d)]
    off2 = [raw(tuple(int(b in (a1, a2)) for b in range(d))) for a1, a2 in itertools.combinations(range(d), 2)]
    shear = [diag2[0] - diag2[a] for a in range(1, d)] + off2
    high = [sum(diag2)] + [raw(e) for e in itertools.product((0, 1, 2), repeat=d) if sum(e) >= 3]
    b = np.vstack(kin + shear + high)
    binv = np.linalg.inv(b)
    ns, nk = len(shear), len(kin)
    es = np.diag([0.0] * nk + [1.0] * ns + [0.0] * len(high))
    eh = np.diag([0.0] * (nk + ns) + [1.0] * len(high))
    return binv @ es @ b, binv @ eh @ b


@pytest.mark.parametrize("name", KBC_NAMES)
def test_kbc_matches_numpy_transcription(name):
    """KBC (Karlin, Bosch and Chikatamarla 2014; Dorschner et al. 2016 eqs. 9-10) against a NumPy transcription.

    Random non-equilibrium states: gamma per node (``stabilizer`` and ``kbc_gamma``) and f* = f - beta (2 ds +
    gamma dh), each at round-off with scale max |f| and n_ops = ops_per_node.
    """
    lat = lattice(name)
    f = _noneq(lat, n=16, seed=11, amp=0.1)
    fn = np.asarray(f)
    c = np.asarray(lat.velocities, dtype=np.float64)
    w = np.asarray([float(x) for x in lat.weights_exact])
    rho = fn.sum(-1)
    u = (fn @ c) / rho[:, None]
    cu = u @ c.T
    e = w * rho[:, None] * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * np.sum(u * u, -1)[:, None])
    p_s, p_h = _np_kbc_projectors(lat)
    df = fn - e
    ds, dh = df @ p_s.T, df @ p_h.T
    scale = float(np.max(np.abs(fn)))
    for tau in (0.5001, TAU, 1.7):
        beta = 1.0 / (2.0 * tau)
        gam = 1.0 / beta - (2.0 - 1.0 / beta) * np.sum(ds * dh / e, -1) / np.sum(dh * dh / e, -1)
        ref = fn - beta * (2.0 * ds + gam[:, None] * dh)
        kbc = KBC(lat, tau)
        n_ops = kbc.ops_per_node()
        g_lib = np.asarray(kbc.stabilizer(f))
        g_fn = np.asarray(kbc_gamma(jnp.asarray(ds), jnp.asarray(dh), jnp.asarray(e), beta))
        assert_roundoff(
            float(np.max(np.abs(g_lib - gam))),
            scale=scale,
            n_ops=n_ops,
            dtype="float64",
            label=f"{name}_kbc_stab_{tau}",
        )
        assert_roundoff(
            float(np.max(np.abs(g_fn - gam))),
            scale=scale,
            n_ops=n_ops,
            dtype="float64",
            label=f"{name}_kbc_gamma_{tau}",
        )
        out = np.asarray(kbc(f))
        assert_roundoff(
            float(np.max(np.abs(out - ref))), scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_kbc_post_{tau}"
        )


# --------------------------------------------------------------------------------------------
# node conservation
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "kind"), CASES)
def test_node_conservation(name, kind):
    """Collision invariants: rho and rho u conserved at each node; with Guo forcing rho u changes by exactly F.

    Guo, Zheng and Shi 2002 with the half-force velocity; scale sum_i |f_i| (|c_ia|) at the node, n_ops = ops_per_node
    (plus 8 q with a force). KBC has no forcing (``# PHASE2:`` forced KBC).
    """
    lat = lattice(name)
    coll = _collisions(lat)[kind]
    f = _noneq(lat, n=8, seed=3)
    c = np.asarray(lat.velocities, dtype=np.float64)
    forces = [None] if kind == "kbc" else [None, _force(lat, n=8, seed=4)]
    fn = np.asarray(f)
    for force in forces:
        out = np.asarray(coll(f, force))
        n_ops = coll.ops_per_node() + (0 if force is None else 8 * lat.q)
        fnp = np.zeros((8, lat.d)) if force is None else np.asarray(force)
        tag = "free" if force is None else "forced"
        for node in range(8):
            mag = np.abs(fn[node]) + np.abs(out[node])
            assert_roundoff(
                float(out[node].sum() - fn[node].sum()),
                scale=float(mag.sum()),
                n_ops=n_ops,
                dtype="float64",
                label=f"{name}_{kind}_mass_{tag}",
            )
            for a in range(lat.d):
                assert_roundoff(
                    float(out[node] @ c[:, a] - fn[node] @ c[:, a] - fnp[node, a]),
                    scale=float(mag @ np.abs(c[:, a]) + abs(fnp[node, a])),
                    n_ops=n_ops,
                    dtype="float64",
                    label=f"{name}_{kind}_mom_{tag}",
                )


# --------------------------------------------------------------------------------------------
# ValueError rules (contract section 2.2 table)
# --------------------------------------------------------------------------------------------

INVALID = {
    "bgk_tau": ("tau", lambda: BGK(d2q9(), 0.5)),
    "trt_tau": ("tau", lambda: TRT(d2q9(), 0.4)),
    "trt_magic": ("magic", lambda: TRT(d2q9(), TAU, magic=0.0)),
    "mrt_tau": ("tau", lambda: MRT(d2q9(), 0.5)),
    "mrt_s_e": ("s_e", lambda: MRT(d2q9(), TAU, s_e=2.0)),
    "mrt_s_eps": ("s_eps", lambda: MRT(d2q9(), TAU, s_eps=0.0)),
    "mrt_s_q": ("s_q", lambda: MRT(d2q9(), TAU, s_q=-0.5)),
    "mrt_lattice": ("lattice", lambda: MRT(d3q19(), TAU)),
    "kbc_tau": ("tau", lambda: KBC(d2q9(), 0.3)),
    "kbc_lattice": ("lattice", lambda: KBC(d3q19(), TAU)),
    "kbc_force": ("force", lambda: KBC(d2q9(), TAU)(_noneq(d2q9(), n=2), _force(d2q9(), n=2))),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static configuration raises ValueError naming the field (contract section 2.2 ValueError table)."""
    field, build = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build()


def test_int_config_accepted():
    """Integer static configuration is coerced to float (the beartype hook rejects int for float); results are equal."""
    lat = d2q9()
    f = _noneq(lat, n=4)
    pairs = [
        (BGK(lat, 1), BGK(lat, 1.0)),
        (TRT(lat, 1, magic=1), TRT(lat, 1.0, magic=1.0)),
        (MRT(lat, 1, s_e=1, s_eps=1, s_q=1), MRT(lat, 1.0, s_e=1.0, s_eps=1.0, s_q=1.0)),
        (KBC(lat, 1), KBC(lat, 1.0)),
    ]
    for a, b in pairs:
        assert type(a.tau) is float
        assert np.array_equal(np.asarray(a(f)), np.asarray(b(f)))
    assert type(TRT(lat, 1, magic=1).magic) is float
    m = MRT(lat, 1, s_e=1, s_eps=1, s_q=1)
    assert all(type(v) is float for v in (m.s_e, m.s_eps, m.s_q))


# --------------------------------------------------------------------------------------------
# unit checklist: shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("name", "kind"), CASES)
def test_shape_dtype_jit_vmap(name, kind, dtype):
    """Shape and dtype contract: (*grid, q) kept, float32 stays float32; jit, vmap and eager agree at round-off."""
    lat = lattice(name)
    coll = _collisions(lat)[kind]
    tag = np.dtype(dtype).name
    shape = (4, 3) if lat.d == 2 else (3, 2, 2)
    n = int(np.prod(shape))
    f = _noneq(lat, n=n, seed=6, dtype=dtype).reshape((*shape, lat.q))
    forces = [None] if kind == "kbc" else [None, _force(lat, n=n, seed=8, dtype=dtype).reshape((*shape, lat.d))]
    for force in forces:
        out = coll(f, force)
        assert out.shape == f.shape
        assert out.dtype == dtype
        n_ops = coll.ops_per_node() + (0 if force is None else 8 * lat.q)
        oj = eqx.filter_jit(lambda m, g, F: m(g, F))(coll, f, force)
        assert oj.dtype == dtype
        assert_array_roundoff(oj, out, n_ops=n_ops, dtype=tag, label=f"{name}_{kind}_jit_{tag}")
        ov = jax.vmap(coll)(f) if force is None else jax.vmap(coll)(f, force)
        assert_array_roundoff(ov, out, n_ops=n_ops, dtype=tag, label=f"{name}_{kind}_vmap_{tag}")
    if kind == "kbc":
        g = coll.stabilizer(f)
        assert g.shape == shape
        assert g.dtype == dtype


@pytest.mark.parametrize(("name", "kind"), CASES)
def test_check_grads(name, kind):
    """Collisions are smooth in (f, F) away from <dh|dh> = 0: fwd and rev check_grads, order 1, off equilibrium."""
    lat = lattice(name)
    coll = _collisions(lat)[kind]
    f = _noneq(lat, n=3, seed=9, amp=0.1)
    # KBC: gamma has large curvature where <dh|dh> is small, so its finite-difference step is 1e-6 (contract section 6
    # measured the same for the KBC rows: Taylor slopes need h0 = 1e-5); the other collisions use the default step.
    eps = 1e-6 if kind == "kbc" else None
    check_grads(jax.jit(lambda g: coll(jnp.asarray(g))), (f,), order=1, modes=("fwd", "rev"), eps=eps)
    if kind != "kbc":
        force = _force(lat, n=3, seed=10)
        check_grads(
            jax.jit(lambda g, F: coll(jnp.asarray(g), jnp.asarray(F))), (f, force), order=1, modes=("fwd", "rev")
        )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    lat = d2q9()
    colls = _collisions(lat)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(f):
        return [c(f) for c in colls.values()]

    jr = jax.jit(run)
    jr(_noneq(lat, n=4, seed=1))
    jr(_noneq(lat, n=4, seed=2))
