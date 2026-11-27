"""Zou-He moment imposition, halfway bounce-back with moving walls and Guo forcing order (criterion P08-C05).

Zou-He faces (Zou and He 1997; Hecht and Harting 2010 for 3D): after ``apply`` the boundary layer carries the
prescribed moments, ``sum f = rho`` and ``sum f c = rho u``, at round-off on D2Q9, D3Q19 and D3Q27, every axis and
side, velocity and pressure kind; only the incoming populations change (bitwise); on D2Q9 the generic rule equals
the Zou and He closed form of a west velocity inlet. The per-node bound is linear in the node's scale, so each
moment is asserted at the node with the largest defect-to-scale ratio, which is equivalent to asserting every node.

Halfway bounce-back (Ladd 1994): the moving-wall term ``2 w_i rho_wall (c_i . u_w) / c_s^2`` is checked bitwise on
a uniform state, computed in the order of the class Notes (amendment 3): Python float64 ``2.0 * w_i * rho_wall *
cu_i / (1/3)`` with ``cu_i = sum_k c_{ik} u_{w,k}``, cast to the population dtype, then added to
``f*_{opposite(i)}``.

Guo forcing (Guo, Zheng and Shi 2002): Kolmogorov flow on the D2Q9 BGK, TRT and MRT rows (by registry key), steady
state by 3 Newton iterations, converges at order 2 in ``1/N`` against ``u_max sin(k i_0)`` with the Guo-shifted
velocity. The ``fast`` family is ``N = 16, 32, 64`` and the ``full`` family adds ``N = 128``; both are marked
``slow`` by measurement (loaded laptop: fast 11 to 18 s, full 91 to 121 s per case). Kolmogorov flow does not
discriminate Guo from the naive source (contract section 8 P08-C05). Open question Q5 is answered by a recorded
number, not an assertion: on the force-driven Poiseuille channel of P08-C04 (D2Q9 TRT, ``Lambda = 3/16``, halfway
bounce-back, ``u_max = 0.01``, ``H = 8, 16, 32``, ``tau = 0.6, 0.8``) the naive source ``w_i c_i . F / c_s^2``
without the prefactor, read without the half-step shift, has the uniform error ``F/2`` (6.250e-5 at ``tau = 0.8,
H = 8``; 1.302e-6 at ``tau = 0.6, H = 32``), while the Guo scheme is exact to 6.8e-14; the same naive steady state
read with the shift ``rho u = sum f c + F/2`` is also exact (6.1e-14), so this channel discriminates only the
velocity readout. Contract docs/design/phase-08.md section 8 P08-C05.

References
----------
- Zou, Q. and He, X. (1997). On pressure and velocity boundary conditions for the lattice Boltzmann BGK model. Phys.
  Fluids 9, 1591-1598. doi:10.1063/1.869307
- Hecht, M. and Harting, J. (2010). Implementation of on-site velocity boundary conditions for D3Q19 lattice
  Boltzmann simulations. J. Stat. Mech. P01018. doi:10.1088/1742-5468/2010/01/P01018
- Ladd, A. J. C. (1994). Numerical simulations of particulate suspensions via a discretized Boltzmann equation.
  Part 1. Theoretical foundation. J. Fluid Mech. 271, 285-309. doi:10.1017/S0022112094001771
- Guo, Z., Zheng, C. and Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann
  method. Phys. Rev. E 65, 046308. doi:10.1103/PhysRevE.65.046308
"""

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.lbm.analysis import steady_state
from cfdlab.lbm.boundaries import HalfwayBounceBack, ZouHePressure, ZouHeVelocity
from cfdlab.lbm.cases import ROW_CLASSES, kolmogorov_setup
from cfdlab.lbm.lattices import Lattice, LatticeName, equilibrium, lattice
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

NAMES = ("d2q9", "d3q19", "d3q27")
DIM = {"d2q9": 2, "d3q19": 3, "d3q27": 3}
KINDS = ("velocity", "pressure")
ZH_CASES = [(n, a, s, k) for n in NAMES for a in range(DIM[n]) for s in (0, 1) for k in KINDS]
ZH_IDS = [f"{n}-axis{a}-side{s}-{k}" for n, a, s, k in ZH_CASES]
BB_CASES = [(n, a, s) for n in NAMES for a in range(DIM[n]) for s in (0, 1)]
BB_IDS = [f"{n}-axis{a}-side{s}" for n, a, s in BB_CASES]
LAYER_2D = (50,)
LAYER_3D = (5, 10)
DEPTH = 3
U_TARGET = (0.05, -0.03, 0.02)
RHO_TARGET = 1.02
CS2 = 1.0 / 3.0
DTYPE = "float64"

GUO_KEYS = ("lbm.d2q9.bgk", "lbm.d2q9.trt", "lbm.d2q9.mrt")
GUO_TAUS = (0.6, 0.8)
FAST_N = (16, 32, 64)
FULL_N = (16, 32, 64, 128)
U_MAX = 0.01
NEWTON_ITER = 3
N_OPS_HINT = 18
ROWS = {C.metadata.key: C for C in ROW_CLASSES}


def _grid(lat: Lattice, axis: int) -> tuple[int, ...]:
    """Return a grid with ``DEPTH`` nodes along ``axis`` and a boundary layer of 50 nodes."""
    rest = list(LAYER_2D if lat.d == 2 else LAYER_3D)
    return tuple(DEPTH if k == axis else rest.pop(0) for k in range(lat.d))


def _pops(lat: Lattice, shape: tuple[int, ...]) -> np.ndarray:
    """Return populations ``w (1 + 0.1 N(0,1))`` from ``rng(2)``, float64, shape ``(*shape, q)``."""
    rng = np.random.default_rng(2)
    w = np.asarray([float(x) for x in lat.weights_exact])
    return w * (1.0 + 0.1 * rng.standard_normal((*shape, lat.q)))


def _layer(a: np.ndarray, axis: int, side: int) -> np.ndarray:
    """Return the boundary layer of a ``(*grid, q)`` array, flattened to ``(n_nodes, q)``."""
    sl = np.take(a, 0 if side == 0 else a.shape[axis] - 1, axis=axis)
    return sl.reshape(-1, a.shape[-1])


def _sign(side: int) -> int:
    return 1 if side == 0 else -1


def _known_sum(lat: Lattice, axis: int, side: int, layer: np.ndarray) -> np.ndarray:
    """Return ``sum_P f + 2 sum_O f`` per node, from the velocities (NumPy float64, independent of the module)."""
    s = _sign(side)
    wt = np.asarray([1.0 if v[axis] == 0 else (2.0 if s * v[axis] < 0 else 0.0) for v in lat.velocities])
    return layer @ wt


def _boundary(lat: Lattice, axis: int, side: int, kind: str) -> ZouHeVelocity | ZouHePressure:
    if kind == "velocity":
        return ZouHeVelocity(axis=axis, side=side, velocity=U_TARGET[: lat.d])
    return ZouHePressure(axis=axis, side=side, rho=RHO_TARGET)


def _targets(lat: Lattice, axis: int, side: int, kind: str, layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the target ``rho`` (n_nodes,) and ``rho u`` (n_nodes, d) from the known populations."""
    s = _sign(side)
    known = _known_sum(lat, axis, side, layer)
    if kind == "velocity":
        u = np.broadcast_to(np.asarray(U_TARGET[: lat.d]), (layer.shape[0], lat.d))
        rho = known / (1.0 - s * U_TARGET[axis])
    else:
        rho = np.full(layer.shape[0], RHO_TARGET)
        u = np.zeros((layer.shape[0], lat.d))
        u[:, axis] = s * (1.0 - known / RHO_TARGET)
    return rho, rho[:, None] * u


def _apply_zou_he(name: LatticeName, axis: int, side: int, kind: str) -> tuple[Lattice, np.ndarray, np.ndarray]:
    """Return ``(lat, f_in, f_out)`` for one Zou-He face on the 50-node layer (float64)."""
    lat = lattice(name)
    f_in = _pops(lat, _grid(lat, axis))
    f = jnp.asarray(f_in, dtype=DTYPE)
    out = _boundary(lat, axis, side, kind).apply(lat, f, f, 0.0, None)
    return lat, f_in, np.asarray(out)


def _worst_node(defect: np.ndarray, scale: np.ndarray) -> int:
    """Return the index of the node with the largest ``defect / scale`` (the bound is linear in the scale)."""
    return int(np.argmax(defect / scale))


# --------------------------------------------------------------------------------------------
# Zou-He faces
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "axis", "side", "kind"), ZH_CASES, ids=ZH_IDS)
def test_zou_he_imposes_moments(name, axis, side, kind):
    """Zou and He 1997 (Hecht and Harting 2010 in 3D): the face carries sum f = rho and sum f c = rho u at round-off.

    ``rho`` is the face's own density ``(sum_P f + 2 sum_O f) / (1 - s u_axis)`` (velocity kind) or the target 1.02
    (pressure kind, ``u_axis = s (1 - (sum_P f + 2 sum_O f) / rho)``, ``u_t = 0``); ``n_ops = 4 q``.
    """
    lat, f_in, f_out = _apply_zou_he(name, axis, side, kind)
    layer_in, layer = _layer(f_in, axis, side), _layer(f_out, axis, side)
    rho, mom = _targets(lat, axis, side, kind, layer_in)
    c = np.asarray(lat.velocities, dtype=np.float64)
    n_ops = 4 * lat.q
    abs_sum = np.sum(np.abs(layer), axis=1)
    defect = np.abs(np.sum(layer, axis=1) - rho)
    j = _worst_node(defect, abs_sum)
    tag = f"{name}_a{axis}_s{side}_{kind}"
    assert_roundoff(float(defect[j]), scale=float(abs_sum[j]), n_ops=n_ops, dtype=DTYPE, label=f"zh_mass_{tag}")
    for a in range(lat.d):
        scale = np.abs(layer) @ np.abs(c[:, a]) + np.abs(mom[:, a])
        defect = np.abs(layer @ c[:, a] - mom[:, a])
        j = _worst_node(defect, scale)
        assert_roundoff(float(defect[j]), scale=float(scale[j]), n_ops=n_ops, dtype=DTYPE, label=f"zh_mom{a}_{tag}")


@pytest.mark.parametrize(("name", "axis", "side", "kind"), ZH_CASES, ids=ZH_IDS)
def test_zou_he_changes_only_incoming(name, axis, side, kind):
    """Zou and He 1997: only the unknown (incoming) populations of the face layer are replaced; the rest is bitwise.

    The incoming set ``I = {i : s c_{i,axis} > 0}`` is built here from the velocities; every population outside
    ``L x I`` is bitwise equal to the input, and every population in ``L x I`` is rewritten.
    """
    lat, f_in, f_out = _apply_zou_he(name, axis, side, kind)
    s = _sign(side)
    inc = [i for i, v in enumerate(lat.velocities) if s * v[axis] > 0]
    assert tuple(inc) == _boundary(lat, axis, side, kind).incoming(lat)
    mask = np.zeros(f_in.shape, dtype=bool)
    index = [slice(None)] * lat.d
    index[axis] = 0 if side == 0 else f_in.shape[axis] - 1
    mask[(*index, inc)] = True
    np.testing.assert_array_equal(f_out[~mask], f_in[~mask])
    assert np.all(f_out[mask] != f_in[mask])


def test_zou_he_d2q9_closed_form():
    """Zou and He 1997 west velocity inlet on D2Q9: the generic rule equals the closed form at round-off.

    ``f_(1,0) = f_(-1,0) + (2/3) rho u_x``, ``f_(1,+-1) = f_(-1,-+1) -+ (1/2)(f_(0,1) - f_(0,-1)) + (1/6) rho u_x
    +- (1/2) rho u_y``, ``rho = (f_(0,0) + f_(0,1) + f_(0,-1) + 2 (f_(-1,0) + f_(-1,1) + f_(-1,-1))) / (1 - u_x)``,
    with populations found by velocity label; ``scale = sum |f|``, ``n_ops = 4 q``.
    """
    lat, f_in, f_out = _apply_zou_he("d2q9", 0, 0, "velocity")
    g, h = _layer(f_in, 0, 0), _layer(f_out, 0, 0)

    def f(v: tuple[int, int]) -> np.ndarray:
        return g[:, lat.index(v)]

    ux, uy = U_TARGET[0], U_TARGET[1]
    rho = (f((0, 0)) + f((0, 1)) + f((0, -1)) + 2.0 * (f((-1, 0)) + f((-1, 1)) + f((-1, -1)))) / (1.0 - ux)
    half_t = 0.5 * (f((0, 1)) - f((0, -1)))
    closed = {
        (1, 0): f((-1, 0)) + (2.0 / 3.0) * rho * ux,
        (1, 1): f((-1, -1)) - half_t + rho * ux / 6.0 + 0.5 * rho * uy,
        (1, -1): f((-1, 1)) + half_t + rho * ux / 6.0 - 0.5 * rho * uy,
    }
    abs_sum = np.sum(np.abs(h), axis=1)
    for v, expected in closed.items():
        defect = np.abs(h[:, lat.index(v)] - expected)
        j = _worst_node(defect, abs_sum)
        assert_roundoff(
            float(defect[j]), scale=float(abs_sum[j]), n_ops=4 * lat.q, dtype=DTYPE, label=f"zh_closed_form_{v}"
        )


# --------------------------------------------------------------------------------------------
# halfway bounce-back with a moving wall
# --------------------------------------------------------------------------------------------


def _wall_velocity(d: int, axis: int) -> tuple[float, ...]:
    return tuple(0.0 if k == axis else v for k, v in enumerate((0.07, -0.04, 0.03)[:d]))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(("name", "axis", "side"), BB_CASES, ids=BB_IDS)
def test_bounce_back_wall_velocity(name, axis, side, dtype):
    """Ladd 1994 moving wall: f_i = f*_{opposite(i)} + 2 w_i rho_wall (c_i . u_w) / c_s^2 on L x I, bitwise.

    Uniform state (an equilibrium with nonzero velocity, so ``f*_{opposite(i)} != f*_i``); the term is computed in
    the order of the class Notes (amendment 3): Python float64 ``2.0 * w_i * rho_wall * cu_i / (1/3)``, cast to the
    population dtype, then added. Populations outside ``L x I`` are unchanged; a normal wall velocity raises.
    """
    lat = lattice(name)
    shape = _grid(lat, axis)
    u0 = jnp.asarray((0.02, -0.01, 0.015)[: lat.d], dtype=dtype)
    f = equilibrium(lat, jnp.ones(shape, dtype=dtype), jnp.broadcast_to(u0, (*shape, lat.d)))
    u_w, rho_wall = _wall_velocity(lat.d, axis), 1.1
    out = np.asarray(
        HalfwayBounceBack(axis=axis, side=side, wall_velocity=u_w, rho_wall=rho_wall).apply(lat, f, f, 0.0, None)
    )
    s = _sign(side)
    inc = [i for i, v in enumerate(lat.velocities) if s * v[axis] > 0]
    m = np.zeros(lat.q)
    for i in inc:
        cu = sum(float(ck) * uk for ck, uk in zip(lat.velocities[i], u_w, strict=True))
        m[i] = 2.0 * float(lat.weights_exact[i]) * rho_wall * cu / CS2
    expected = np.asarray(f[..., jnp.asarray(lat.opposite)] + jnp.asarray(m, dtype=dtype))
    assert out.dtype == np.dtype(dtype)
    assert np.any(m != 0.0)
    mask = np.zeros(out.shape, dtype=bool)
    index = [slice(None)] * lat.d
    index[axis] = 0 if side == 0 else shape[axis] - 1
    mask[(*index, inc)] = True
    np.testing.assert_array_equal(out[mask], expected[mask])
    np.testing.assert_array_equal(out[~mask], np.asarray(f)[~mask])
    normal = tuple(0.05 if k == axis else 0.0 for k in range(lat.d))
    with pytest.raises(ValueError, match="wall_velocity"):
        HalfwayBounceBack(axis=axis, side=side, wall_velocity=normal)


# --------------------------------------------------------------------------------------------
# Guo forcing: Kolmogorov flow at order two
# --------------------------------------------------------------------------------------------


@functools.cache
def _kolmogorov_error(key: str, tau: float, n: int) -> tuple[float, float]:
    """Solve the steady Kolmogorov flow of one row; return ``(max |u_1 - u_max sin(k i_0)|, Newton residual)``."""
    model, params, u_exact = kolmogorov_setup(ROWS[key], n=n, tau=tau, u_max=U_MAX)
    shape, d = model.shape, model.lattice.d
    f0 = equilibrium(model.lattice, jnp.ones(shape), jnp.zeros((*shape, d)))
    ss = steady_state(model, f0, params, max_iter=NEWTON_ITER)
    u1 = np.asarray(model.velocity(ss.f, params))[..., 1]
    return float(np.max(np.abs(u1 - u_exact[:, None]))), float(ss.residual)


@pytest.mark.parametrize("levels", [pytest.param(FAST_N, id="fast"), pytest.param(FULL_N, id="full")])
@pytest.mark.slow  # measured 11 to 18 s (fast) and 91 to 121 s (full) per case on the loaded laptop
@pytest.mark.parametrize("tau", GUO_TAUS)
@pytest.mark.parametrize("key", GUO_KEYS)
def test_guo_forcing_order_two(key, tau, levels, record_property):
    """Guo, Zheng and Shi 2002 forcing: steady Kolmogorov flow converges at order 2 in 1/N (D2Q9 BGK, TRT, MRT).

    ``F_1 = u_max nu k^2 sin(k i_0)`` on a periodic box (no wall), velocity ``rho u = sum f c + F/2``; the exact
    steady profile is ``u_max sin(k i_0)``. ``assert_convergence_order(expected = 2, reference_abs = u_max,
    n_ops_hint = 18)``; the Newton residuals are recorded only.
    """
    solved = [_kolmogorov_error(key, tau, n) for n in levels]
    errs = [e for e, _ in solved]
    record_property("errors", errs)
    record_property("residuals", [r for _, r in solved])
    assert_convergence_order(
        [1.0 / n for n in levels],
        errs,
        expected=2.0,
        reference_abs=U_MAX,
        n_ops_hint=N_OPS_HINT,
        dtype=DTYPE,
        label=f"guo_kolmogorov_{key}_tau{tau}_{len(levels)}lv",
    )
