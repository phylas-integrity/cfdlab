"""cfdlab.turbulence.diagnostics: shell spectrum, energy, dissipation identities and the semi-discrete budget (P10-C07).

Design section 3.8 and the P10-C07 test spec of section 8: on ``random_velocity3d(N = 16, seed 7)`` and
``taylor_green_state(N = 16)`` the shell sums add up to the Parseval energy, the Taylor-Green energy is the SymPy
integral 1/8, the three dissipation forms agree on solenoidal fields, a gradient field is the nonzero control of the
identity ``2 <S:S> - <|omega|^2> = 2 <(div u)^2>``, and ``energy_rate`` of ``RotationalNS3D`` is ``-nu <|omega|^2>``
(Galerkin energy property). Plus the unit checklist: shapes, dtypes, jit, vmap, ValueError rules, gradients, traces.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import (
    FourierGrid,
    fourier_derivative,
    half_spectrum_weights,
    parseval_mean_square,
    to_spectral,
)
from cfdlab.spectral.ns3d import DissipationRate3D, RotationalNS3D, taylor_green_state
from cfdlab.testing.problems import ForcedRiccati
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.turbulence.diagnostics import (
    dissipation_from_modes,
    dissipation_strain,
    dissipation_vorticity,
    energy_rate,
    energy_spectrum,
    kinetic_energy,
)

pytestmark = pytest.mark.unit

NU = 0.05


def _grid(n: int = 16) -> FourierGrid:
    return FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)


def _random(g: FourierGrid, seed: int = 7) -> jax.Array:
    return random_velocity3d(g, seed=seed, k0=4, amp=1.0, mean=(0.1, -0.2, 0.3))


def _fields(g: FourierGrid) -> dict[str, jax.Array]:
    return {"random": _random(g), "taylor_green": taylor_green_state(g)}


def _fft_ops(g: FourierGrid) -> int:
    """Section 8 count 10 N^3 log2 N^3 (FFTs plus the grid sums)."""
    n3 = math.prod(g.shape)
    return 10 * n3 * math.ceil(math.log2(n3))


@pytest.mark.parametrize("name", ["random", "taylor_green"])
def test_spectrum_sums_to_energy(name):
    """Parseval theorem: sum_n E_n of the shell spectrum equals 0.5 <|u|^2> (Pope 2000, eq. 6.188)."""
    g = _grid()
    s = _fields(g)[name]
    k_n, e_n = energy_spectrum(s, g)
    e = float(kinetic_energy(s, g))
    assert k_n.shape == e_n.shape
    assert bool(jnp.all(k_n == jnp.arange(k_n.shape[0], dtype=k_n.dtype)))
    assert bool(jnp.all(e_n >= 0.0))
    assert_roundoff(float(jnp.sum(e_n)) - e, scale=e, n_ops=math.prod(g.shape), dtype="float64", label=f"spec_{name}")
    phys = float(0.5 * jnp.mean(jnp.sum(jnp.fft.irfftn(s, s=g.shape, axes=(-3, -2, -1)) ** 2, axis=0)))
    assert_roundoff(e - phys, scale=e, n_ops=_fft_ops(g), dtype="float64", label=f"ke_phys_{name}")


def test_taylor_green_energy_and_shell():
    """Taylor-Green (Brachet et al. 1983): E = 1/8 by SymPy integration; all energy in shell n = 2 (|k| = sqrt 3)."""
    x, y, z = sp.symbols("x y z", real=True)
    u = sp.sin(x) * sp.cos(y) * sp.cos(z)
    v = -sp.cos(x) * sp.sin(y) * sp.cos(z)
    box = ((x, 0, 2 * sp.pi), (y, 0, 2 * sp.pi), (z, 0, 2 * sp.pi))
    e_exact = sp.integrate(sp.Rational(1, 2) * (u**2 + v**2), *box) / (2 * sp.pi) ** 3
    assert sp.simplify(e_exact - sp.Rational(1, 8)) == 0
    eps_exact = (
        sp.integrate(sum(sp.diff(f, a) ** 2 for f in (u, v) for a in (x, y, z)), *box) / (2 * sp.pi) ** 3
    )  # <|grad u|^2> = <|omega|^2> for a solenoidal field
    g = _grid()
    s = taylor_green_state(g)
    e = float(kinetic_energy(s, g))
    assert_roundoff(e - float(e_exact), scale=float(e_exact), n_ops=_fft_ops(g), dtype="float64", label="tg_energy")
    _, e_n = energy_spectrum(s, g)
    assert_roundoff(float(e_n[2]) - 0.125, scale=0.125, n_ops=math.prod(g.shape), dtype="float64", label="tg_shell2")
    rest = float(jnp.sum(e_n) - e_n[2])
    assert_roundoff(rest, scale=0.125, n_ops=math.prod(g.shape), dtype="float64", label="tg_shell_rest")
    eps = float(dissipation_vorticity(s, g, NU))
    ref = NU * float(eps_exact)
    assert_roundoff(eps - ref, scale=ref, n_ops=_fft_ops(g), dtype="float64", label="tg_eps")


@pytest.mark.parametrize("name", ["random", "taylor_green"])
def test_dissipation_identities(name):
    """Solenoidal fields: 2 nu <S:S> = nu <|omega|^2> = 2 nu sum_k w_k |k|^2 E(k) (Pope 2000, eqs. 5.136, 6.191)."""
    g = _grid()
    s = _fields(g)[name]
    a, b, c = (float(f(s, g, NU)) for f in (dissipation_strain, dissipation_vorticity, dissipation_from_modes))
    n_ops = _fft_ops(g)
    assert_positive([a, b, c], scale=b, label=f"eps_positive_{name}")
    assert_roundoff(a - b, scale=a + b, n_ops=n_ops, dtype="float64", label=f"eps_strain_vort_{name}")
    assert_roundoff(b - c, scale=b + c, n_ops=n_ops, dtype="float64", label=f"eps_vort_modes_{name}")
    assert_roundoff(a - c, scale=a + c, n_ops=n_ops, dtype="float64", label=f"eps_strain_modes_{name}")
    obs = float(DissipationRate3D(grid=g, nu=NU)(s, 0.0, None))
    assert_roundoff(obs - b, scale=obs + b, n_ops=n_ops, dtype="float64", label=f"eps_observable_{name}")


def test_gradient_field_control():
    """Control: u = grad phi gives 2 <S:S> - <|omega|^2> = 2 <(div u)^2> != 0 (integration by parts, periodic box)."""
    g = _grid()
    rng = np.random.default_rng(7)
    phi = to_spectral(jnp.asarray(rng.standard_normal(g.shape)), g)
    keep = np.zeros(g.spectral_shape(), dtype=bool)
    keep[:5, :5, :5] = True
    keep[-4:, :5, :5] = True
    keep[:5, -4:, :5] = True
    keep[-4:, -4:, :5] = True  # |n_d| <= 4 on every axis: Nyquist-free
    phi = phi * jnp.asarray(keep)
    s = jnp.stack([fourier_derivative(phi, g, o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    orders = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    div = fourier_derivative(s[0], g, orders[0]) + fourier_derivative(s[1], g, orders[1])
    div = div + fourier_derivative(s[2], g, orders[2])
    ref = 2.0 * NU * float(parseval_mean_square(div, g))
    strain = float(dissipation_strain(s, g, NU))
    vort = float(dissipation_vorticity(s, g, NU))
    assert_positive([ref], scale=strain, label="grad_field_div")
    assert_roundoff(vort, scale=strain, n_ops=_fft_ops(g), dtype="float64", label="grad_field_curl")
    assert_roundoff(strain - vort - ref, scale=strain + vort + ref, n_ops=_fft_ops(g), dtype="float64", label="grad_id")


def test_energy_rate_galerkin_budget():
    """Semi-discrete energy budget: <u, F(u)> = -nu <|omega|^2> for RotationalNS3D two_thirds (u . (u x omega) = 0)."""
    g = _grid()
    s = _random(g)
    model = RotationalNS3D(g, Dealiasing("two_thirds"), nu=NU)
    rate = float(energy_rate(model, s, None))
    visc = float(dissipation_vorticity(s, g, NU))
    adv = model.explicit_rhs(s, 0.0, None)
    w = half_spectrum_weights(g, jnp.float64)
    adv_abs = float(jnp.sum(w * jnp.abs(jnp.real(jnp.conj(s) * adv)))) / float(math.prod(g.shape)) ** 2
    assert_positive([adv_abs], scale=visc, label="budget_adv_nonzero")
    n_ops = model.ops_per_step() + _fft_ops(g)
    assert_roundoff(rate + visc, scale=adv_abs + visc, n_ops=n_ops, dtype="float64", label="budget_rotational")
    inviscid = RotationalNS3D(g, Dealiasing("two_thirds"), nu=0.0)
    assert_roundoff(
        float(energy_rate(inviscid, s, None)), scale=adv_abs, n_ops=n_ops, dtype="float64", label="budget_inviscid"
    )


def test_int_config_accepted():
    """Integer viscosity is coerced with float() (section 2.1 int rule): same values as the float viscosity."""
    g = _grid(8)
    s = random_velocity3d(g, seed=1, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0))
    for f in (dissipation_strain, dissipation_vorticity, dissipation_from_modes):
        a, b = float(f(s, g, 2)), float(f(s, g, 2.0))
        assert_roundoff(a - b, scale=b, n_ops=1, dtype="float64", label=f"int_{f.__name__}")


@pytest.mark.slow  # measured above 10 s on the loaded laptop
def test_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: complex64 gives float32, complex128 float64; jit equals eager; vmap equals the loop."""
    g = _grid(8)
    base = random_velocity3d(g, seed=2, k0=2, amp=1.0, mean=(0.1, 0.0, -0.1))
    model = RotationalNS3D(g, Dealiasing("two_thirds"), nu=NU)
    scalars = (
        lambda v: kinetic_energy(v, g),
        lambda v: dissipation_strain(v, g, NU),
        lambda v: dissipation_vorticity(v, g, NU),
        lambda v: dissipation_from_modes(v, g, NU),
        lambda v: energy_rate(model, v, None),
    )
    for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        v = base.astype(cplx)
        k_n, e_n = energy_spectrum(v, g)
        assert k_n.dtype == real
        assert e_n.dtype == real
        assert k_n.shape == (8,)  # max |n| = sqrt(3) 4 = 6.93, shells 0..7
        for f in scalars:
            out = f(v)
            assert out.shape == ()
            assert out.dtype == real
    batch = jnp.stack([base, random_velocity3d(g, seed=3, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0))])
    for f in scalars:
        eager = f(base)
        assert_array_roundoff(eqx.filter_jit(f)(base), eager, n_ops=_fft_ops(g), dtype="float64", label="diag_jit")
        vm = jax.vmap(f)(batch)
        assert vm.shape == (2,)
        for i in range(2):
            assert_array_roundoff(vm[i], f(batch[i]), n_ops=_fft_ops(g), dtype="float64", label="diag_vmap")
    _, e_jit = eqx.filter_jit(energy_spectrum)(base, g)
    assert_array_roundoff(e_jit, energy_spectrum(base, g)[1], n_ops=_fft_ops(g), dtype="float64", label="spec_jit")
    _, e_vm = jax.vmap(lambda v: energy_spectrum(v, g))(batch)
    assert e_vm.shape == (2, 8)
    for i in range(2):
        ref = energy_spectrum(batch[i], g)[1]
        assert_array_roundoff(e_vm[i], ref, n_ops=_fft_ops(g), dtype="float64", label="spec_vmap")


_G2 = FourierGrid((8, 8), (0.0, 0.0), (1.0, 1.0))
_S2 = jnp.zeros((3, 8, 5), jnp.complex128)
_BAD = jnp.zeros((3, 4, 4, 3), jnp.complex128)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: energy_spectrum(_S2, _G2), "ndim"),
        (lambda: energy_spectrum(_BAD, _grid(8)), "s"),
        (lambda: kinetic_energy(_BAD, _grid(8)), "s"),
        (lambda: dissipation_strain(_BAD, _grid(8), NU), "s"),
        (lambda: dissipation_vorticity(_S2, _G2, NU), "ndim"),
        (lambda: dissipation_from_modes(_BAD, _grid(8), NU), "s"),
        (lambda: dissipation_strain(_random(_grid(8)), _grid(8), -1.0), "nu"),
        (lambda: dissipation_vorticity(_random(_grid(8)), _grid(8), -1.0), "nu"),
        (lambda: dissipation_from_modes(_random(_grid(8)), _grid(8), -1.0), "nu"),
        (lambda: energy_rate(ForcedRiccati(), _random(_grid(8)), None), "model"),
    ],
    ids=[
        "ndim",
        "spectral_shape",
        "ke_shape",
        "strain_shape",
        "vort_ndim",
        "modes_shape",
        "nu_strain",
        "nu_vort",
        "nu_modes",
        "model_grid",
    ],
)
def test_invalid_config_raises(call, match):
    """ValueError rules: grid.ndim != 3; trailing shape of s not (3, *spectral_shape); nu < 0; model without a grid."""
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.slow  # measured above 10 s on the loaded laptop
def test_check_grads():
    """All diagnostics are smooth quadratic forms of u (the budget is cubic): check_grads order 1 fwd/rev."""
    g = _grid(4)
    u = jnp.asarray(np.random.default_rng(10).standard_normal((3, 4, 4, 4)))
    model = RotationalNS3D(g, Dealiasing("none"), nu=NU)
    funcs = (
        lambda v: kinetic_energy(to_spectral(v, g), g),
        lambda v: dissipation_strain(to_spectral(v, g), g, NU),
        lambda v: dissipation_vorticity(to_spectral(v, g), g, NU),
        lambda v: dissipation_from_modes(to_spectral(v, g), g, NU),
        lambda v: energy_rate(model, to_spectral(v, g), None),
        lambda v: energy_spectrum(to_spectral(v, g), g)[1],
    )
    for f in funcs:
        check_grads(jax.jit(f), (u,), order=1, modes=["fwd", "rev"])


@pytest.mark.slow  # measured above 10 s on the loaded laptop
def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid(8)
    model = RotationalNS3D(g, Dealiasing("two_thirds"), nu=NU)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        e = energy_spectrum(s, g)[1]
        return (
            e,
            kinetic_energy(s, g),
            dissipation_strain(s, g, NU),
            dissipation_vorticity(s, g, NU),
            dissipation_from_modes(s, g, NU),
            energy_rate(model, s, None),
        )

    for seed in range(3):
        run(random_velocity3d(g, seed=seed, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0)))
