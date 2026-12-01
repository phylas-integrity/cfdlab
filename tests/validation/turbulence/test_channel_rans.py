"""Spalart-Allmaras channel against the Moser, Kim and Mansour 1999 DNS mean profiles (criterion P10-C04).

Laws and benchmark checked (contract docs/design/phase-10.md section 8 P10-C04; amendment 14 of
docs/decisions/phase10-contract-amendments.md removes SST from this criterion, so only the row
``rans1d.channel.sa.be`` is compared; SST keeps its row and its C02 and C03 claims):

1. Total-stress identity (derived, no key). Flux telescoping of the steady residual ``D(nu + nu_t, U) + 1 = 0``
   gives ``F_{i+1/2} = 1 - y_{i+1/2}`` at every midpoint and ``F = 0`` at ``y = 1`` by symmetry (odd ``n``), so the
   wall shear is ``u_tau = 1``, the normalisation of the law of the wall. Asserted at round-off, scale
   ``max_i (|F| + |1 - y_m|)``, ``n_ops = 8 m``.
2. Viscous sublayer (derived, no key). With ``nu_t = O(y^4)`` the stress line integrates to
   ``U+ = y+ - y+^2 / (2 Re_tau) + O(y+^5)``, so ``e_j = |U+_j - y+_j|`` on the first 4 interior nodes has slope 2
   in ``y+`` (``assert_convergence_order``). The log layer is not gated (contract Q4).
3. DNS comparison (key ``mkm1999``, split leaves ``.re180``, ``.re395``, ``.re590``, rule 2, read only through
   ``reference``). ``Re_tau`` is the leaf's centreline ``y+`` (the file header value), never a literal. Per DNS
   point ``0 < y_i <= 1`` (RANS nodes interpolated linearly): ``e_i^n = U+_n(y_i) - U+_DNS,i``, modeling gap
   ``g^n = max_i |e_i^n|``, numerical difference ``u_num,i = |U+_257 - U+_129|``, ``d_129 = max_i u_num,i``,
   ``d_65 = max_i |U+_129 - U+_65|``, reference uncertainty ``u_ref,i`` = half a unit in the last printed digit of
   ``Umean_i`` (5 significant digits, ``d.dddde+xx``), band ``b_i = sqrt(u_num,i^2 + u_ref,i^2)`` (ASME V&V 20
   without input uncertainty, the P08-C08 form). The band holds only numerical and reference uncertainty; the
   modeling gap is asserted as its own measured quantity: grid-converged (``|g_257 - g_129| < d_129``, and
   ``d_129 < d_65``), dominant (``d_129 < g_257``), and reproducing the D2 freeze (docs/decisions/references.md,
   entry "P10-C04 D2 freeze") per point within ``b_i``. The gap values are modeling gaps, never a pass margin.

Configuration: ``beta = 3`` tanh grid, ``n = 65, 129, 257`` cells, ``solve_channel`` from the default guess
(pre-registered pseudo-time ladder, then the dense Newton root); every solve first asserts its final residual is
below the Newton ``atol`` of contract section 3.4.

References
----------
- Moser, R. D., Kim, J. and Mansour, N. N. (1999). Direct numerical simulation of turbulent channel flow up to
  Re_tau = 590. Phys. Fluids 11, 943-945. doi:10.1063/1.869966
- Spalart, P. R. and Allmaras, S. R. (1992). A one-equation turbulence model for aerodynamic flows. AIAA Paper
  92-0439. doi:10.2514/6.1992-439
- Kelley, C. T. and Keyes, D. E. (1998). Convergence analysis of pseudo-transient continuation. SIAM J. Numer.
  Anal. 35, 508-523. doi:10.1137/S0036142996304796
- ASME V&V 20-2009, Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer
  (no DOI).
"""

import functools
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.steady_ift import model_residual
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import (
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    assert_within_band,
)
from cfdlab.turbulence.rans.channel1d import (
    AbstractChannel1D,
    ChannelState,
    channel_params,
    default_guess,
    newton_atol,
    solve_channel,
)

pytestmark = pytest.mark.validation

CHANNEL_KEYS = ("rans1d.channel.laminar.be", "rans1d.channel.sa.be", "rans1d.channel.sst.be")
C04_KEYS = ("rans1d.channel.sa.be",)  # amendment 14: SST leaves P10-C04 (spike S-SST fallback c)
LEAVES = ("mkm1999.re180", "mkm1999.re395", "mkm1999.re590")
BETA = 3.0
LEVELS = (65, 129, 257)
N_STRESS = 129
N_WALL = 4  # first interior nodes of the sublayer slope
PRINTED_SIG = 5  # MKM prints Umean as d.dddde+xx (5 significant digits)
CASES = [pytest.param(k, leaf, id=f"{k.split('.')[2]}-{leaf.split('.')[1]}") for k in C04_KEYS for leaf in LEAVES]

# D2 freeze: docs/decisions/references.md, entry "P10-C04 D2 freeze" (step 19). Per (row, leaf): the modeling gap
# g^257 and every e_i^257 = U+_257(y_i) - U+_DNS,i in leaf order over the points 0 < y_i/h <= 1.
FROZEN: dict[tuple[str, str], tuple[float, tuple[float, ...]]] = {
    ("rans1d.channel.sa.be", "mkm1999.re180"): (
        0.291799582398,
        (
            -1.94950913109e-06,
            -1.5315720682e-05,
            -1.0709154192e-05,
            7.43585188109e-05,
            0.000543641282008,
            0.00215159347275,
            0.00720087601538,
            0.0196001499424,
            0.0441641289103,
            0.0856711266939,
            0.142869807164,
            0.208109704812,
            0.262393613846,
            0.291799582398,
            0.289445149415,
            0.254211148645,
            0.2032987457,
            0.142073056887,
            0.0834583180028,
            0.0329775474955,
            -0.00837522391824,
            -0.0372291573956,
            -0.0523730188536,
            -0.0563120292407,
            -0.0506410476523,
            -0.0376802074873,
            -0.0175970248688,
            0.00579431722189,
            0.0301380008449,
            0.0573878420547,
            0.0821025410273,
            0.108419052562,
            0.131716759999,
            0.154420321351,
            0.174327375645,
            0.19166310504,
            0.20697784602,
            0.218998204248,
            0.22920578354,
            0.237714452225,
            0.245123802556,
            0.250245159003,
            0.253693952083,
            0.25552327503,
            0.256714801225,
            0.255963370936,
            0.254014362763,
            0.251272080643,
            0.247641100714,
            0.242131493288,
            0.235588295558,
            0.226925801388,
            0.218017141941,
            0.206759692981,
            0.195991204483,
            0.185295998032,
            0.174872118811,
            0.165562286246,
            0.157224185797,
            0.149699897131,
            0.143854844456,
            0.139524818859,
            0.137597229498,
            0.136965965394,
        ),
    ),
    ("rans1d.channel.sa.be", "mkm1999.re395"): (
        0.4694794575,
        (
            -6.61158662571e-06,
            4.73392177287e-06,
            7.70365041853e-05,
            0.000184497025878,
            0.000446455820897,
            0.000806326495177,
            0.00187669765478,
            0.00391253498818,
            0.0085060387884,
            0.0175792411136,
            0.0339185985315,
            0.0606239085311,
            0.101037742734,
            0.155221312097,
            0.222878004338,
            0.295663479141,
            0.364872512383,
            0.42107433487,
            0.45697297155,
            0.4694794575,
            0.457872273042,
            0.425731271295,
            0.381635671203,
            0.332479925853,
            0.276417733639,
            0.224396506789,
            0.174579921917,
            0.130422119275,
            0.0927914941217,
            0.0625547154669,
            0.0372806841859,
            0.018870763242,
            0.00777148545243,
            -0.000258644267575,
            -0.00361201589348,
            -0.00187588907662,
            0.0026087301121,
            0.00909973146229,
            0.0190313647331,
            0.0308609523938,
            0.0427003902016,
            0.056165509812,
            0.0697081435275,
            0.0831654818023,
            0.0959458051926,
            0.109404170651,
            0.122363103442,
            0.134845830354,
            0.14604386342,
            0.15829189541,
            0.169422835112,
            0.179855770216,
            0.190557504897,
            0.20063475412,
            0.21118576707,
            0.219769089942,
            0.227568980921,
            0.234075937728,
            0.240254146524,
            0.246288452004,
            0.25030978092,
            0.253905170735,
            0.256537044209,
            0.260067633179,
            0.260689795852,
            0.262210514825,
            0.263788086992,
            0.265095329791,
            0.265675457128,
            0.26653538751,
            0.26746324085,
            0.26641393284,
            0.265606302797,
            0.263092944992,
            0.258532701466,
            0.253323921291,
            0.247237687743,
            0.239337272607,
            0.230881434346,
            0.221164901366,
            0.210002483206,
            0.200368379734,
            0.188954624263,
            0.178710392409,
            0.167579273067,
            0.155709924642,
            0.144422646588,
            0.133378236522,
            0.122483644553,
            0.112662346794,
            0.102134915903,
            0.0932364592673,
            0.0833139180878,
            0.0748266393784,
            0.0649087970619,
            0.0547958873073,
            0.0458086571431,
            0.0350321652057,
            0.0259420594684,
            0.0155292505749,
            0.00674819448174,
            -0.00287764649608,
            -0.0123970666372,
            -0.0212832400554,
            -0.0315633483449,
            -0.0408200961349,
            -0.0509174100868,
            -0.0605948024353,
            -0.0705449563086,
            -0.0797700933529,
            -0.0895931507861,
            -0.0967546562999,
            -0.105208350111,
            -0.112353343398,
            -0.119517827351,
            -0.125716888687,
            -0.130654915063,
            -0.135979339882,
            -0.140769826535,
            -0.14528797586,
            -0.149005240215,
            -0.152765600403,
            -0.155477794601,
            -0.158562373805,
            -0.159324578704,
            -0.161777572389,
            -0.161643820493,
            -0.162506066288,
        ),
    ),
    ("rans1d.channel.sa.be", "mkm1999.re590"): (
        0.470053528248,
        (
            -2.20061224321e-05,
            -0.000170229605612,
            -0.000407171001176,
            -0.000664336974211,
            -0.000636997114693,
            5.8157860805e-05,
            0.00315383658531,
            0.0116954430884,
            0.0305069172617,
            0.0659930072526,
            0.1225030578,
            0.200827655314,
            0.291359520241,
            0.377340766174,
            0.442956895825,
            0.470053528248,
            0.457149500239,
            0.413228821527,
            0.347994497661,
            0.273039828207,
            0.196450518159,
            0.121354051392,
            0.0570352748565,
            0.00265515986538,
            -0.044192718637,
            -0.0797469037653,
            -0.106995345254,
            -0.125528806893,
            -0.137690674618,
            -0.143255009193,
            -0.144644392409,
            -0.140998499528,
            -0.133620304568,
            -0.12502621055,
            -0.114313423402,
            -0.102631154218,
            -0.0896304590475,
            -0.076296143429,
            -0.0634109839102,
            -0.0496854664654,
            -0.0371554829826,
            -0.0253691053978,
            -0.0129770103701,
            -0.00321438273454,
            0.00725329161831,
            0.0167211576121,
            0.0259693534568,
            0.0339877632618,
            0.0419345380036,
            0.0491028607147,
            0.0563038559867,
            0.0629328655501,
            0.0689405639976,
            0.0744188526721,
            0.0784534903583,
            0.0826048664553,
            0.0860396811274,
            0.089233082389,
            0.0921434730971,
            0.0939500957121,
            0.0957909181082,
            0.0972373465162,
            0.0977454981985,
            0.098175360926,
            0.0977259001432,
            0.0961928160602,
            0.0937311616898,
            0.0920149969428,
            0.0885880655755,
            0.0854501214624,
            0.0813891599469,
            0.0763637629081,
            0.07058581413,
            0.0641079545081,
            0.0565919077682,
            0.0494309788741,
            0.0423967819224,
            0.0345536384647,
            0.0281574357474,
            0.0215036807285,
            0.0144066764118,
            0.0078395646916,
            0.000495009372145,
            -0.00667891808979,
            -0.0137386960657,
            -0.0215357773215,
            -0.0287502035832,
            -0.0367214661824,
            -0.0455426876554,
            -0.0532904662405,
            -0.0627448301868,
            -0.0715700801624,
            -0.0814203132222,
            -0.0908354854062,
            -0.0996820402298,
            -0.108724483234,
            -0.117641829646,
            -0.127349963794,
            -0.137371861474,
            -0.147718747916,
            -0.156434202713,
            -0.166996410397,
            -0.177453204501,
            -0.188278294312,
            -0.198499052536,
            -0.209697627369,
            -0.220739210392,
            -0.232361597482,
            -0.245259936623,
            -0.256433615649,
            -0.269209053314,
            -0.281323448248,
            -0.293733579715,
            -0.304836120695,
            -0.316961424859,
            -0.327123048993,
            -0.338026576973,
            -0.347318941279,
            -0.357079945637,
            -0.365571769358,
            -0.373264897268,
            -0.380004984944,
            -0.38569870744,
            -0.390769452176,
            -0.39351914696,
            -0.396965004078,
            -0.397824940899,
            -0.398686909261,
        ),
    ),
}


class Dns(NamedTuple):
    """DNS points ``0 < y/h <= 1`` of one leaf: ``y/h``, ``U+`` and ``Re_tau`` (centreline ``y+``)."""

    y: np.ndarray
    u: np.ndarray
    re_tau: float


class Solve(NamedTuple):
    """Converged channel: model, parameters, steady state."""

    model: AbstractChannel1D
    params: dict[str, object]
    state: ChannelState


@functools.cache
def _dns(leaf: str) -> Dns:
    """Read the leaf through ``reference`` (UnverifiedReference unless VERIFIED): columns y/h, y+, Umean."""
    tab = np.asarray(reference(leaf).value, float)
    keep = tab[:, 0] > 0.0
    return Dns(y=tab[keep, 0], u=tab[keep, 2], re_tau=float(tab[-1, 1]))


@functools.cache
def _solve(key: str, leaf: str, n: int) -> Solve:
    """Steady channel of row ``key`` at the leaf's ``Re_tau`` on ``n`` cells; asserts residual below Newton atol."""
    model = registry.get(key).factory(n=n, beta=BETA)
    assert isinstance(model, AbstractChannel1D)
    p = channel_params(model, _dns(leaf).re_tau)
    s = solve_channel(model, p)
    r = model_residual(model)(s, p)
    res = float(jnp.max(jnp.abs(r.U)))
    if r.q is not None:
        res = max(res, float(jnp.max(jnp.abs(r.q))))
    atol = newton_atol(model, default_guess(model, p), p)
    print(f"{key} {leaf} n={n}: residual {res:.3e} atol {atol:.3e} U_c {_centre(model, s):.6f}")
    assert_positive([atol - res], scale=atol, label=f"c04_residual_below_atol[{key},{leaf},n={n}]")
    return Solve(model, p, s)


def _centre(model: AbstractChannel1D, s: ChannelState) -> float:
    """``U+`` at ``y = 1`` (mean of the two nodes adjacent to the centre midpoint)."""
    u = np.asarray(jnp.pad(s.U, 1))
    half = model.grid.n // 2
    return float(0.5 * (u[half] + u[half + 1]))


def _at_dns(key: str, leaf: str, n: int) -> np.ndarray:
    """RANS ``U+`` linearly interpolated from the nodes (walls included) to the DNS points."""
    sol = _solve(key, leaf, n)
    y = np.asarray(sol.model.grid.y, float)
    u = np.asarray(jnp.pad(sol.state.U, 1), float)
    return np.interp(_dns(leaf).y, y, u)


def _u_ref(u: np.ndarray) -> np.ndarray:
    """Half a unit in the last printed digit of ``Umean`` (5 significant digits, ``u != 0``)."""
    return 0.5 * 10.0 ** (np.floor(np.log10(np.abs(u))) - (PRINTED_SIG - 1))


class Gap(NamedTuple):
    """DNS comparison quantities of section 8 P10-C04 for one (row, leaf)."""

    e257: np.ndarray
    g129: float
    g257: float
    u_num: np.ndarray
    d65: float
    d129: float
    band: np.ndarray


@functools.cache
def _gap(key: str, leaf: str) -> Gap:
    """Modeling gap, numerical differences and the per-point V&V 20 band (nothing measured from the gap in it)."""
    dns = _dns(leaf)
    u65, u129, u257 = (_at_dns(key, leaf, n) for n in LEVELS)
    e129, e257 = u129 - dns.u, u257 - dns.u
    u_num = np.abs(u257 - u129)
    band = np.sqrt(u_num**2 + _u_ref(dns.u) ** 2)
    gap = Gap(
        e257=e257,
        g129=float(np.max(np.abs(e129))),
        g257=float(np.max(np.abs(e257))),
        u_num=u_num,
        d65=float(np.max(np.abs(u129 - u65))),
        d129=float(np.max(u_num)),
        band=band,
    )
    print(
        f"{key} {leaf}: g65 {float(np.max(np.abs(u65 - dns.u))):.4f} g129 {gap.g129:.4f} g257 {gap.g257:.4f} "
        f"|g257-g129| {abs(gap.g257 - gap.g129):.3e} d65 {gap.d65:.3e} d129 {gap.d129:.3e} "
        f"band [{float(np.min(band)):.2e}, {float(np.max(band)):.2e}]"
    )
    return gap


def test_channel_rows_are_the_expected_set():
    """Section 4 and amendment 14: family-rans channel rows are the three step 7/8 keys; C04 compares SA only."""
    rows = registry.select(family="rans")
    keys = sorted(e.metadata.key for e in rows if e.metadata.key.startswith("rans1d.channel."))
    assert keys == sorted(CHANNEL_KEYS)
    assert set(C04_KEYS) == set(CHANNEL_KEYS) - {"rans1d.channel.laminar.be", "rans1d.channel.sst.be"}


@pytest.mark.parametrize("leaf", LEAVES)
def test_mkm_leaf_reads_and_printed_digits(leaf):
    """Rule 2 leaf read through ``reference``: centreline y/h = 1, Re_tau = centreline y+, Umean as printed.

    Every Umean reproduces its 5-significant-digit printed string exactly (the premise of the half-digit ``u_ref``).
    """
    dns = _dns(leaf)
    assert dns.y[-1] == 1.0
    assert dns.re_tau == float(f"{dns.re_tau:.{PRINTED_SIG - 1}e}")
    assert np.all(dns.u > 0.0)
    assert [float(f"{v:.{PRINTED_SIG - 1}e}") for v in dns.u] == dns.u.tolist()
    print(f"{leaf}: Re_tau {dns.re_tau} points {dns.y.size} U_c+ {dns.u[-1]}")


@pytest.mark.slow
@pytest.mark.parametrize(("key", "leaf"), CASES)
def test_total_stress_identity(key, leaf):
    """Flux telescoping: F_{i+1/2} = 1 - y_{i+1/2} at every midpoint at round-off and F = 0 at y = 1 (u_tau = 1)."""
    sol = _solve(key, leaf, N_STRESS)
    m, p = sol.model, sol.params
    fl = np.asarray(m.grid.flux(p["nu"] + m.eddy_viscosity(sol.state, p), jnp.pad(sol.state.U, 1)))
    line = 1.0 - np.asarray(m.grid.y_mid)
    defect = float(np.max(np.abs(fl - line)))
    scale = float(np.max(np.abs(fl) + np.abs(line)))
    n_ops = 8 * (N_STRESS - 1)
    print(f"{key} {leaf}: stress defect {defect:.3e} scale {scale:.3g} F_mid {float(fl[N_STRESS // 2]):.3e}")
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"c04_total_stress[{key},{leaf}]")
    assert_roundoff(
        float(fl[N_STRESS // 2]), scale=scale, n_ops=n_ops, dtype="float64", label=f"c04_mid_flux[{key},{leaf}]"
    )


@pytest.mark.slow
@pytest.mark.parametrize(("key", "leaf"), CASES)
def test_viscous_sublayer(key, leaf):
    """Law of the wall, viscous sublayer: |U+ - y+| ~ y+^2 / (2 Re_tau) on the first 4 interior nodes (order 2)."""
    sol = _solve(key, leaf, N_STRESS)
    re_tau = _dns(leaf).re_tau
    yp = np.asarray(sol.model.grid.y[1 : 1 + N_WALL], float) * re_tau
    up = np.asarray(sol.state.U[:N_WALL], float)
    err = np.abs(up - yp)
    print(f"{key} {leaf}: y+ {yp.tolist()} |U+ - y+| {err.tolist()}")
    assert_convergence_order(
        yp,
        err,
        expected=2.0,
        reference_abs=float(np.max(np.abs(sol.state.U))),
        n_ops_hint=8 * (N_STRESS - 1),
        label=f"c04_sublayer[{key},{leaf}]",
    )


@pytest.mark.slow
@pytest.mark.parametrize(("key", "leaf"), CASES)
def test_modeling_gap_grid_converged(key, leaf):
    """Measured gap is grid-converged: |g_257 - g_129| < d_129, and the numerical difference falls, d_129 < d_65."""
    gp = _gap(key, leaf)
    assert_positive([gp.d129 - abs(gp.g257 - gp.g129)], scale=gp.d129, label=f"c04_gap_converged[{key},{leaf}]")
    assert_positive([gp.d65 - gp.d129], scale=gp.d65, label=f"c04_num_decreases[{key},{leaf}]")


@pytest.mark.slow
@pytest.mark.parametrize(("key", "leaf"), CASES)
def test_modeling_gap_dominates(key, leaf):
    """The modeling gap (RANS against DNS) exceeds the numerical difference: d_129 < g_257."""
    gp = _gap(key, leaf)
    assert_positive([gp.g257 - gp.d129], scale=gp.g257, label=f"c04_gap_dominates[{key},{leaf}]")


@pytest.mark.slow
@pytest.mark.parametrize(("key", "leaf"), CASES)
def test_mkm_reproduces_frozen_gap(key, leaf):
    """D2 freeze (references.md "P10-C04 D2 freeze"): each e_i^257 reproduces its frozen value within b_i.

    The V&V 20 band is b_i = sqrt(u_num,i^2 + u_ref,i^2); g^257 is reported as a modeling gap, not a margin.
    """
    gp = _gap(key, leaf)
    g_frozen, e_frozen = FROZEN[(key, leaf)]
    assert len(e_frozen) == gp.e257.size
    dns = _dns(leaf)
    print(f"{key} {leaf}: modeling gap g257 {gp.g257:.6f} (frozen {g_frozen:.6f})")
    for i, (val, ref, b) in enumerate(zip(gp.e257, e_frozen, gp.band, strict=True)):
        assert_within_band(
            float(val),
            ref=ref,
            band=float(b),
            band_kind=reference(leaf).band_kind,
            label=f"c04_frozen_gap[{key},{leaf},i={i},y/h={dns.y[i]:.4e}]",
        )
