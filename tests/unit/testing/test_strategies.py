"""Every shared Hypothesis strategy satisfies its stated constraints (KICKOFF Appendix C8)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

N, NCOMP, KMAX = 32, 2, 5


@given(S.smooth_periodic_fields(N, NCOMP, KMAX))
def test_smooth_periodic_fields_band_limited(u):
    """Fourier sums with modes <= max_mode: shape (n, ncomp), float64, no content above max_mode."""
    assert u.shape == (N, NCOMP)
    assert u.dtype == np.float64
    spec = np.fft.rfft(u, axis=0)
    assert_roundoff(
        float(np.max(np.abs(spec[KMAX + 1 :]))),
        scale=max(float(np.max(np.abs(spec))), 1.0),
        n_ops=N * N,
        dtype="float64",
        label="band_limit",
    )


def test_smooth_periodic_fields_validates():
    """max_mode must be resolvable (< n/2) and ncomp positive."""
    with pytest.raises(ValueError, match="max_mode"):
        S.smooth_periodic_fields(8, 1, 4)
    with pytest.raises(ValueError, match="ncomp"):
        S.smooth_periodic_fields(8, 0, 1)


@given(S.admissible_euler_states(1.4))
def test_admissible_euler_states(w):
    """Rho > 0 and p > 0 within the stated ranges; |u| <= 10."""
    rho, u, p = w
    assert w.shape == (3,)
    assert 1e-2 <= rho <= 1e2
    assert 1e-2 <= p <= 1e2
    assert -10.0 <= u <= 10.0


def test_admissible_euler_states_validates_gamma():
    """Gamma <= 1 is not an ideal gas."""
    with pytest.raises(ValueError, match="gamma"):
        S.admissible_euler_states(1.0)


@given(S.riemann_problems())
def test_riemann_problems(lr):
    """Both states of a Riemann problem are admissible."""
    left, right = lr
    for w in (left, right):
        assert w[0] > 0
        assert w[2] > 0


@given(S.spd_matrices(4, max_cond=100.0))
def test_spd_matrices(a):
    """Symmetric, positive definite, condition number <= max_cond (up to round-off)."""
    assert a.shape == (4, 4)
    assert_array_roundoff(a, a.T, n_ops=1, dtype="float64", label="symmetry")
    ev = np.linalg.eigvalsh(a)
    assert ev.min() > 0
    cond = ev.max() / ev.min()
    excess = max(cond - 100.0, 0.0)
    assert_roundoff(excess, scale=100.0, n_ops=4**3, dtype="float64", label="cond")


def test_spd_matrices_validates():
    """N >= 1 and max_cond >= 1."""
    with pytest.raises(ValueError, match="max_cond"):
        S.spd_matrices(0)


@pytest.mark.parametrize(("cap", "ndim"), [(5, 1), (9, 2), (10, 3)])
def test_particle_configurations(cap, ndim):
    """Positions in the box, pairwise distance >= min_spacing, boolean active mask of length cap."""

    @given(S.particle_configurations(cap, ndim))
    def check(pa):
        pos, active = pa
        assert pos.shape == (cap, ndim)
        assert active.shape == (cap,)
        assert active.dtype == np.bool_
        assert np.all(pos >= 0.0)
        assert np.all(pos <= 1.0)
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        d[np.diag_indices(cap)] = np.inf
        assert d.min() >= S.min_spacing(cap, ndim)

    check()


def test_particle_configurations_validates():
    """Cap >= 1, ndim in 1..3, box > 0."""
    with pytest.raises(ValueError, match="ndim"):
        S.particle_configurations(4, 4)


@pytest.mark.parametrize(("n", "max_steps"), [(64, 4), (8, 1), (5, 4)])
def test_periodic_step_fields(n, max_steps):
    """Piecewise-constant periodic data: shape (n, 1), levels in [-1, 1], 1..max_steps jumps at interior faces."""

    @given(S.periodic_step_fields(n, max_steps))
    def check(u):
        assert u.shape == (n, 1)
        assert u.dtype == np.float64
        assert np.all(np.abs(u) <= 1.0)
        jumps = np.count_nonzero(np.diff(u[:, 0]))
        assert 1 <= jumps <= max_steps
        np.testing.assert_array_equal(np.round(u * 1000.0), u * 1000.0)  # levels on the 1e-3 lattice
        tv = float(np.sum(np.abs(np.roll(u[:, 0], -1) - u[:, 0])))
        assert tv > 0.0

    check()


def test_periodic_step_fields_validates():
    """N >= 2 and 1 <= max_steps <= n - 1 (a jump needs an interior face)."""
    with pytest.raises(ValueError, match="max_steps"):
        S.periodic_step_fields(8, 0)
    with pytest.raises(ValueError, match="max_steps"):
        S.periodic_step_fields(4, 4)
    with pytest.raises(ValueError, match="n="):
        S.periodic_step_fields(1, 1)


# Phase 04 build step 5 (docs/design/phase-04.md sections 4.3 and 7): multi-D gas-dynamics strategies.
def _assert_admissible_primitive(w, ndim):
    assert w.shape == (ndim + 2,)
    assert w.dtype == np.float64
    assert 1e-2 <= w[0] <= 1e2
    assert 1e-2 <= w[-1] <= 1e2
    assert np.all(np.abs(w[1:-1]) <= 10.0)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@given(data=st.data())
def test_admissible_gas_states(ndim, data):
    """Ideal-gas admissibility (rho > 0, p > 0): shape (ndim + 2,), rho, p in [1e-2, 1e2], |v_d| <= 10."""
    w = data.draw(S.admissible_gas_states(ndim, gamma=1.4))
    _assert_admissible_primitive(w, ndim)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@given(data=st.data())
def test_gas_riemann_problems(ndim, data):
    """Both states of a multi-D Riemann problem are admissible primitive gas states of shape (ndim + 2,)."""
    left, right = data.draw(S.gas_riemann_problems(ndim))
    _assert_admissible_primitive(left, ndim)
    _assert_admissible_primitive(right, ndim)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@given(data=st.data())
def test_gas_face_triples(ndim, data):
    """Zhang-Shu two-point decomposition: (u_minus + u_plus)/2 = u_bar to round-off, u_bar admissible (conserved)."""
    u_bar, u_minus, u_plus = data.draw(S.gas_face_triples(ndim))
    for u in (u_bar, u_minus, u_plus):
        assert u.shape == (ndim + 2,)
        assert u.dtype == np.float64
        assert np.all(np.isfinite(u))
    rho, m, e = u_bar[0], u_bar[1:-1], u_bar[-1]
    v = m / rho
    p = 0.4 * (e - 0.5 * float(np.sum(m * v)))
    assert 1e-2 <= rho <= 1e2
    assert p > 0
    assert_array_roundoff(0.5 * (u_minus + u_plus), u_bar, n_ops=4, dtype="float64", label="face triple average")


def test_gas_face_triples_reach_inadmissible_faces():
    """Arbitrary offsets s: some face values have negative density or pressure (the limiter's work), some do not."""
    seen = {"bad": 0, "good": 0}

    @given(S.gas_face_triples(2))
    def probe(t):
        for u in t[1:]:
            ok = u[0] > 0 and 0.4 * (u[-1] - 0.5 * float(np.sum(u[1:-1] ** 2)) / u[0]) > 0
            seen["good" if ok else "bad"] += 1

    probe()
    assert seen["bad"] > 0
    assert seen["good"] > 0


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("states_ndim_0", lambda: S.admissible_gas_states(0)),
        ("states_ndim_4", lambda: S.admissible_gas_states(4)),
        ("states_gamma_1", lambda: S.admissible_gas_states(2, gamma=1.0)),
        ("riemann_ndim_4", lambda: S.gas_riemann_problems(4)),
        ("riemann_gamma_1", lambda: S.gas_riemann_problems(2, gamma=0.9)),
        ("faces_ndim_0", lambda: S.gas_face_triples(0)),
        ("faces_gamma_1", lambda: S.gas_face_triples(2, gamma=1.0)),
    ],
)
def test_gas_strategies_validate(rule, build):
    """The space dimension must be 1, 2 or 3 and gamma > 1 (an ideal gas)."""
    with pytest.raises(ValueError, match=r"ndim|gamma"):
        build()


# Phase 04 amendment 6: the gas strategies draw no subnormal floats (XLA on CPU flushes them to zero).
TINY64 = float(np.finfo(np.float64).tiny)


def _assert_no_subnormal(arrays, label):
    for arr in arrays:
        a = np.asarray(arr, np.float64)
        sub = (a != 0.0) & (np.abs(a) < TINY64)
        assert not np.any(sub), f"{label}: subnormal entries {a[sub]!r} in {a!r}"


@pytest.mark.parametrize("ndim", [1, 2, 3])
@given(data=st.data())
def test_gas_strategies_draw_no_subnormal(ndim, data):
    """IEEE 754 subnormals (0 < |x| < tiny) never occur in a gas-strategy draw (Phase 04 amendment 6).

    Checked for every array of ``admissible_gas_states``, ``gas_riemann_problems`` and ``gas_face_triples``.
    """
    _assert_no_subnormal([data.draw(S.admissible_gas_states(ndim))], f"states {ndim}D")
    _assert_no_subnormal(data.draw(S.gas_riemann_problems(ndim)), f"riemann {ndim}D")
    _assert_no_subnormal(data.draw(S.gas_face_triples(ndim)), f"faces {ndim}D")
