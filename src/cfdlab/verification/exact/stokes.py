"""Derived exact solutions of variable-viscosity Stokes flow: SolCx and SolKz.

Discretization
    None (exact solutions). On ``Omega = [0, 1]^2`` with free slip on every side, both solve
    ``-div(2 eta eps(u)) + grad p = F``, ``div u = 0`` (the sign convention of the Phase 07 solver). SolCx:
    ``F = (0, -sin(pi y) cos(pi x))``, ``eta = 1`` for ``x <= x_jump`` and ``eta_ratio`` for ``x > x_jump``. SolKz:
    ``F = (0, -sin(2 y) cos(3 pi x))``, ``eta = exp(2 B y)`` with ``exp(2 B) = contrast``. Single-mode forcing
    separates each problem into a fourth-order ODE in the direction of viscosity variation (Zhong 1996), solved
    in closed form with mpmath at 40 digits; the coefficients are cast to float64 once and the fields are
    evaluated with ``jax.numpy``.

    SolCx: ``u = (U(x) cos(pi y), -U'(x) sin(pi y) / pi)``, ``p = P(x) cos(pi y)``. On each constant-viscosity
    side ``eta (U'''' - 2 pi^2 U'' + pi^4 U) = pi^2 sin(pi x)``, so ``U = (a + b x) e^{pi x} + (c + d x)
    e^{-pi x} + sin(pi x) / (4 pi^2 eta)`` and ``P = eta (U''' - pi^2 U') / pi^2 + cos(pi x) / pi``. The eight
    coefficients follow from ``U = U'' = 0`` at ``x = 0, 1`` (free slip) and continuity of ``U``, ``U'``,
    ``eta (U'' + pi^2 U)`` (shear traction) and ``eta (U''' - 3 pi^2 U')`` (normal traction) at ``x_jump``.

    SolKz: ``u = (-V'(y) sin(k x) / k, V(y) cos(k x))``, ``k = 3 pi``, ``p = P(y) cos(k x)`` with
    ``P = (2 eta k^2 U - (eta (U' - k V))') / k``. The y-momentum divided by ``eta`` is a constant-coefficient ODE
    ``L(d/dy) V = -sin(2 y) e^{-2 B y}`` whose coefficients are derived here with SymPy from the momentum
    equations. ``V = sum_j c_j e^{lam_j y} + a_+ e^{mu_+ y} + a_- e^{mu_- y}``, ``lam_j`` the roots of ``L``
    (``mpmath.polyroots``), ``mu_pm = -2 B pm 2 i``, ``a_+ = -1 / (2 i L(mu_+))``, ``a_- = 1 / (2 i L(mu_-))``;
    ``V = V'' = 0`` at ``y = 0, 1`` fix the ``c_j`` (complex ``mpmath.lu_solve``), and the real part is taken.
Design order
    Not applicable (exact). The float64 fields carry the round-off of a sum of at most six exponential terms.
AD modes
    None claimed. The fields are ``jnp`` expressions of the coordinates (``jvp``, reverse mode, ``vmap``, ``jit``
    work, in the dtype of ``x``); ``grad u`` is returned in closed form.
Invariants
    Both pressures have zero mean (``int cos(pi y) dy = int cos(3 pi x) dx = 0``); the velocity is exactly
    solenoidal; normal velocity and shear traction vanish on the walls.
Limitations
    The SolCx pressure jumps at ``x_jump`` and the fields use the left branch at ``x = x_jump``; the 40-digit
    evaluation (``StokesExact.derivation``) is a NumPy-free mpmath reference for tests, not traceable.

References
----------
- Zhong, S. (1996), Analytic solutions for Stokes' flow with lateral variations in viscosity, Geophys. J. Int.
  124(1), 18-28. doi:10.1111/j.1365-246X.1996.tb06349.x
- Duretz, T., May, D. A., Gerya, T. V., Tackley, P. J. (2011), Discretization errors and free surface
  stabilization in the finite difference and marker-in-cell method for applied geodynamics: a numerical study,
  Geochem. Geophys. Geosyst. 12(7), section 4.1. doi:10.1029/2011GC003567
- Revenaugh, J., Parsons, B. (1987), Dynamic topography and gravity anomalies for fluid layers whose viscosity
  varies exponentially with depth, Geophys. J. Int. 90(2), 349-368. doi:10.1111/j.1365-246X.1987.tb00731.x
"""

from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import mpmath as mp
from jaxtyping import Array, Float

__all__ = ["StokesExact", "solcx_solution", "solkz_solution"]

_DPS = 40
_MP = Any  # mpmath numbers (mpf, mpc, constants); untyped library
_Term = tuple[_MP, _MP, _MP]  # (c0, c1, lam): (c0 + c1 t) e^{lam t}


def _deriv_mp(terms: list[_Term], t: _MP, n: int) -> tuple[_MP, _MP]:
    """Real part of the n-th derivative of sum (c0 + c1 t) e^{lam t}, and the sum of term magnitudes."""
    total, mag = mp.mpc(0), mp.mpf(0)
    for c0, c1, lam in terms:
        v = mp.exp(lam * t) * (lam**n * (c0 + c1 * t) + (n * lam ** (n - 1) * c1 if n else 0))
        total += v
        mag += abs(v)
    return total.real, mag


def _float_table(terms: list[_Term]) -> tuple[tuple[float, ...], ...]:
    """Per term and derivative n = 0..3: (alpha, beta, Re A_n, Im A_n, Re B_n, Im B_n), value Re(e^{lam t}(A + B t))."""
    rows: list[tuple[float, ...]] = []
    for c0, c1, lam in terms:
        for n in range(4):
            a = lam**n * c0 + (n * lam ** (n - 1) * c1 if n else 0)
            b = lam**n * c1
            rows.append((float(lam.real), float(lam.imag), float(a.real), float(a.imag), float(b.real), float(b.imag)))
    return tuple(rows)


def _deriv_jnp(table: tuple[tuple[float, ...], ...], t: Float[Array, "*pts"], n: int) -> Float[Array, "*pts"]:
    """Evaluate the n-th derivative from a float table (dtype of t)."""
    out = jnp.zeros_like(t)
    for row in table[n::4]:
        al, be, ar, ai, br, bi = row
        e = jnp.exp(al * t)
        out = out + e * ((ar + br * t) * jnp.cos(be * t) - (ai + bi * t) * jnp.sin(be * t))
    return out


def _functional(terms: list[_Term], t: _MP, weights: tuple[_MP, ...]) -> _MP:
    """Return sum_n weights[n] d^n/dt^n of the profile at t (real part)."""
    return mp.fsum(w * _deriv_mp(terms, t, n)[0] for n, w in enumerate(weights) if w != 0)


class _SolCx:
    """40-digit SolCx derivation: the two profiles U(x) left and right of x_jump (eight coefficients)."""

    ode: tuple[_MP, ...] = ()

    def __init__(self, eta_ratio: float, x_jump: float) -> None:
        with mp.workdps(_DPS):
            pi, xj = mp.pi, mp.mpf(x_jump)
            self.xj, self.etas = xj, (mp.mpf(1), mp.mpf(eta_ratio))
            one, zero = mp.mpc(1), mp.mpc(0)
            basis: list[_Term] = [(one, zero, pi), (zero, one, pi), (one, zero, -pi), (zero, one, -pi)]
            part = [[(mp.mpc(0, -1) / (4 * pi**2 * eta), zero, mp.mpc(0, pi))] for eta in self.etas]
            # (side, point, derivative weights, multiply by eta) for U = U'' = 0 at the walls and the 4 jump rows
            wall = [(0, mp.mpf(0), (1,)), (0, mp.mpf(0), (0, 0, 1)), (1, mp.mpf(1), (1,)), (1, mp.mpf(1), (0, 0, 1))]
            jump = [(1,), (0, 1), (pi**2, 0, 1), (0, -3 * pi**2, 0, 1)]
            mat, rhs = mp.zeros(8, 8), mp.zeros(8, 1)
            for i, (side, t, w) in enumerate(wall):
                for j, bterm in enumerate(basis):
                    mat[i, 4 * side + j] = _functional([bterm], t, w)
                rhs[i] = -_functional(part[side], t, w)
            for i, w in enumerate(jump, start=4):
                scaled = [tuple(e * c for c in w) if i >= 6 else w for e in self.etas]
                for side, sign in ((0, 1), (1, -1)):
                    for j, bterm in enumerate(basis):
                        mat[i, 4 * side + j] = sign * _functional([bterm], xj, scaled[side])
                rhs[i] = -(_functional(part[0], xj, scaled[0]) - _functional(part[1], xj, scaled[1]))
            coef = mp.lu_solve(mat, rhs)
            self.terms = [
                [(coef[4 * s + j] * b[0], coef[4 * s + j] * b[1], b[2]) for j, b in enumerate(basis)] + part[s]
                for s in range(2)
            ]
            self.tables = tuple(_float_table(t) for t in self.terms)

    def viscosity_mp(self, x: _MP, y: _MP) -> _MP:
        """Return eta(x, y): 1 for x <= x_jump, eta_ratio beyond."""
        del y
        return self.etas[0] if x <= self.xj else self.etas[1]

    def _profile(self, x: _MP) -> tuple[list[tuple[_MP, _MP]], _MP]:
        side = 0 if x <= self.xj else 1
        return [_deriv_mp(self.terms[side], x, n) for n in range(4)], self.etas[side]

    def fields_mp(self, x: _MP, y: _MP) -> tuple[_MP, _MP, _MP]:
        """Return (u_x, u_y, p) at one point with mpmath."""
        d, eta = self._profile(x)
        pi = mp.pi
        pres = eta * (d[3][0] - pi**2 * d[1][0]) / pi**2 + mp.cos(pi * x) / pi
        return d[0][0] * mp.cos(pi * y), -d[1][0] / pi * mp.sin(pi * y), pres * mp.cos(pi * y)

    def term_magnitudes_mp(self, x: _MP, y: _MP) -> tuple[_MP, _MP, _MP]:
        """Return the summed magnitudes of the terms of (u_x, u_y, p) (the round-off scale of their evaluation)."""
        d, eta = self._profile(x)
        pi = mp.pi
        pres = eta * (d[3][1] + pi**2 * d[1][1]) / pi**2 + abs(mp.cos(pi * x)) / pi
        c, s = abs(mp.cos(pi * y)), abs(mp.sin(pi * y))
        return d[0][1] * c, d[1][1] / pi * s, pres * c


def _solkz_ode(b: _MP, k: _MP) -> tuple[_MP, ...]:
    """Derive the SolKz ODE with SymPy: coefficients of V'''', V''', V'', V', V in (y-momentum) / eta."""
    import sympy as sp  # SymPy is only needed for this setup-time derivation

    y, bs, ks = sp.symbols("y B k", positive=True)
    v = sp.Function("V")(y)
    eta = sp.exp(2 * bs * y)
    u = -sp.diff(v, y) / ks  # continuity: k U + V' = 0
    f = sp.diff(u, y) - ks * v  # 2 eps_xy / sin(k x)
    p = (2 * eta * ks**2 * u - sp.diff(eta * f, y)) / ks  # x-momentum
    lhs = sp.expand(sp.simplify((-ks * eta * f - sp.diff(2 * eta * sp.diff(v, y), y) + sp.diff(p, y)) / eta))
    ds = sp.symbols("d0:5")
    for n in range(4, -1, -1):  # replace the highest derivatives first
        lhs = lhs.subs(sp.diff(v, y, n) if n else v, ds[n])
    coeffs = [sp.simplify(lhs.coeff(ds[n])) for n in range(4, -1, -1)]
    rest = sp.simplify(lhs - sum(c * ds[n] for c, n in zip(coeffs, range(4, -1, -1), strict=True)))
    if rest != 0 or any(c.has(y) for c in coeffs):
        raise RuntimeError(f"SolKz ODE is not constant-coefficient linear: remainder {rest}")
    return tuple(sp.lambdify((bs, ks), c, "mpmath")(b, k) for c in coeffs)


class _SolKz:
    """40-digit SolKz derivation: the profile V(y) (four homogeneous modes plus the forced pair)."""

    def __init__(self, contrast: float) -> None:
        with mp.workdps(_DPS):
            self.b, self.k = mp.log(mp.mpf(contrast)) / 2, 3 * mp.pi
            self.ode = tuple(mp.mpf(c) for c in _solkz_ode(self.b, self.k))
            roots = mp.polyroots(list(self.ode), maxsteps=200, extraprec=200)
            mu_p, mu_m = mp.mpc(-2 * self.b, 2), mp.mpc(-2 * self.b, -2)
            two_i = mp.mpc(0, 2)
            zero = mp.mpc(0)
            part: list[_Term] = [
                (-1 / (two_i * mp.polyval(list(self.ode), mu_p)), zero, mu_p),
                (1 / (two_i * mp.polyval(list(self.ode), mu_m)), zero, mu_m),
            ]
            modes: list[_Term] = [(mp.mpc(1), zero, mp.mpc(r)) for r in roots]
            rows = [(mp.mpf(0), 0), (mp.mpf(0), 2), (mp.mpf(1), 0), (mp.mpf(1), 2)]
            mat, rhs = mp.zeros(4, 4), mp.zeros(4, 1)
            for i, (t, n) in enumerate(rows):
                for j, (_, _, lam) in enumerate(modes):
                    mat[i, j] = lam**n * mp.exp(lam * t)
                rhs[i] = -mp.fsum(c0 * lam**n * mp.exp(lam * t) for c0, _, lam in part)
            coef = mp.lu_solve(mat, rhs)
            self.terms = [(coef[j] * m[0], zero, m[2]) for j, m in enumerate(modes)] + part
            self.table = _float_table(self.terms)

    def viscosity_mp(self, x: _MP, y: _MP) -> _MP:
        """Return eta(x, y) = exp(2 B y)."""
        del x
        return mp.exp(2 * self.b * y)

    def fields_mp(self, x: _MP, y: _MP) -> tuple[_MP, _MP, _MP]:
        """Return (u_x, u_y, p) at one point with mpmath."""
        v = [_deriv_mp(self.terms, y, n)[0] for n in range(4)]
        k, b = self.k, self.b
        f, fp = -v[2] / k - k * v[0], -v[3] / k - k * v[1]
        pres = self.viscosity_mp(x, y) * (-2 * k * v[1] - 2 * b * f - fp) / k
        return -v[1] / k * mp.sin(k * x), v[0] * mp.cos(k * x), pres * mp.cos(k * x)

    def term_magnitudes_mp(self, x: _MP, y: _MP) -> tuple[_MP, _MP, _MP]:
        """Return the summed magnitudes of the terms of (u_x, u_y, p) (the round-off scale of their evaluation)."""
        m = [_deriv_mp(self.terms, y, n)[1] for n in range(4)]
        k, b = self.k, self.b
        pres = self.viscosity_mp(x, y) * (2 * k * m[1] + 2 * b * (m[2] / k + k * m[0]) + m[3] / k + k * m[1]) / k
        c, s = abs(mp.cos(k * x)), abs(mp.sin(k * x))
        return m[1] / k * s, m[0] * c, pres * c


class StokesExact(eqx.Module):
    """Final. A derived SolCx or SolKz solution evaluated with ``jax.numpy``.

    Attributes
    ----------
    problem : {"solcx", "solkz"}
        Which solution (static).
    eta_ratio, x_jump : float
        SolCx viscosity ratio and jump position (static; 1.0 and 0.5 for SolKz).
    contrast : float
        SolKz viscosity contrast ``eta(y = 1) / eta(y = 0)`` (static; 1.0 for SolCx).
    derivation : object
        The 40-digit derivation (static): ``fields_mp(x, y)``, ``viscosity_mp(x, y)``,
        ``term_magnitudes_mp(x, y)`` and, for SolKz, the SymPy-derived ODE coefficients ``ode``.

    Notes
    -----
    ``__call__`` returns ``(u, p, grad u)`` with ``grad[..., i, j] = d u_i / d x_j``. See the module docstring for
    the equations and the derivation.
    """

    problem: Literal["solcx", "solkz"] = eqx.field(static=True)
    eta_ratio: float = eqx.field(static=True)
    x_jump: float = eqx.field(static=True)
    contrast: float = eqx.field(static=True)
    derivation: _SolCx | _SolKz = eqx.field(static=True)

    def _profiles(self, t: Float[Array, "*pts"]) -> list[Float[Array, "*pts"]]:
        d = self.derivation
        if isinstance(d, _SolCx):
            left, right = (tuple(_deriv_jnp(tab, t, n) for n in range(4)) for tab in d.tables)
            return [jnp.where(t <= self.x_jump, a, b) for a, b in zip(left, right, strict=True)]
        return [_deriv_jnp(d.table, t, n) for n in range(4)]

    def __call__(
        self, x: Float[Array, "*pts 2"]
    ) -> tuple[Float[Array, "*pts 2"], Float[Array, "*pts"], Float[Array, "*pts 2 2"]]:
        """Return velocity, pressure and velocity gradient at the points ``x``.

        Parameters
        ----------
        x : Array of shape ``(*pts, 2)``
            Points in the unit square.

        Returns
        -------
        tuple
            ``u`` of shape ``(*pts, 2)``, ``p`` of shape ``(*pts)`` (zero mean) and ``grad u`` of shape
            ``(*pts, 2, 2)``, all in the dtype of ``x``.
        """
        xs, ys = x[..., 0], x[..., 1]
        eta = self.viscosity(x)
        if self.problem == "solcx":
            pi = float(mp.pi)
            u0, u1, u2, u3 = self._profiles(xs)
            c, s = jnp.cos(pi * ys), jnp.sin(pi * ys)
            vel = jnp.stack([u0 * c, -u1 / pi * s], axis=-1)
            pres = (eta * (u3 - pi**2 * u1) / pi**2 + jnp.cos(pi * xs) / pi) * c
            grad = jnp.stack([jnp.stack([u1 * c, -pi * u0 * s], -1), jnp.stack([-u2 / pi * s, -u1 * c], -1)], -2)
            return vel, pres, grad
        d = self.derivation
        k, b = float(3 * mp.pi), float(d.b) if isinstance(d, _SolKz) else 0.0
        v0, v1, v2, v3 = self._profiles(ys)
        c, s = jnp.cos(k * xs), jnp.sin(k * xs)
        f, fp = -v2 / k - k * v0, -v3 / k - k * v1
        vel = jnp.stack([-v1 / k * s, v0 * c], axis=-1)
        pres = eta * (-2.0 * k * v1 - 2.0 * b * f - fp) / k * c
        grad = jnp.stack([jnp.stack([-v1 * c, -v2 / k * s], -1), jnp.stack([-k * v0 * s, v1 * c], -1)], -2)
        return vel, pres, grad

    def viscosity(self, x: Float[Array, "*pts 2"]) -> Float[Array, "*pts"]:
        """Return the viscosity ``eta(x)`` (SolCx: piecewise constant, ``eta = 1`` at the jump; SolKz: ``e^{2By}``).

        Parameters
        ----------
        x : Array of shape ``(*pts, 2)``
            Points.

        Returns
        -------
        Array of shape ``(*pts)``
            Viscosity in the dtype of ``x``.
        """
        if self.problem == "solcx":
            return jnp.where(
                x[..., 0] <= self.x_jump, jnp.ones_like(x[..., 0]), self.eta_ratio * jnp.ones_like(x[..., 0])
            )
        d = self.derivation
        b = float(d.b) if isinstance(d, _SolKz) else 0.0
        return jnp.exp(2.0 * b * x[..., 1])

    def forcing(self, x: Float[Array, "*pts 2"]) -> Float[Array, "*pts 2"]:
        """Return the body force ``F`` of the definitions (Duretz et al. 2011, eqs. 37 and 39).

        Parameters
        ----------
        x : Array of shape ``(*pts, 2)``
            Points.

        Returns
        -------
        Array of shape ``(*pts, 2)``
            SolCx ``(0, -sin(pi y) cos(pi x))``; SolKz ``(0, -sin(2 y) cos(3 pi x))``.
        """
        xs, ys = x[..., 0], x[..., 1]
        if self.problem == "solcx":
            fy = -jnp.sin(jnp.pi * ys) * jnp.cos(jnp.pi * xs)
        else:
            fy = -jnp.sin(2.0 * ys) * jnp.cos(3.0 * jnp.pi * xs)
        return jnp.stack([jnp.zeros_like(fy), fy], axis=-1)


def solcx_solution(eta_ratio: float | int = 1e6, x_jump: float | int = 0.5) -> StokesExact:
    """Return the derived SolCx solution (viscosity 1 | ``eta_ratio`` across ``x = x_jump``).

    Parameters
    ----------
    eta_ratio : float, optional
        Viscosity for ``x > x_jump`` (``> 0``); default 1e6.
    x_jump : float, optional
        Position of the viscosity jump, in ``(0, 1)``; default 0.5.

    Returns
    -------
    StokesExact
        The solution (coefficients from the 40-digit derivation).

    Raises
    ------
    ValueError
        If ``eta_ratio <= 0`` or ``x_jump`` is not in ``(0, 1)``.
    """
    eta_ratio, x_jump = float(eta_ratio), float(x_jump)
    if not eta_ratio > 0.0:
        raise ValueError(f"eta_ratio must be > 0, got {eta_ratio}")
    if not 0.0 < x_jump < 1.0:
        raise ValueError(f"x_jump must be in (0, 1), got {x_jump}")
    return StokesExact("solcx", eta_ratio, x_jump, 1.0, _SolCx(eta_ratio, x_jump))


def solkz_solution(contrast: float | int = 1e6) -> StokesExact:
    """Return the derived SolKz solution (viscosity ``exp(2 B y)``, ``exp(2 B) = contrast``).

    Parameters
    ----------
    contrast : float, optional
        Viscosity contrast ``eta(y = 1) / eta(y = 0)`` (``> 0``); default 1e6.

    Returns
    -------
    StokesExact
        The solution (coefficients from the 40-digit derivation, ODE from SymPy).

    Raises
    ------
    ValueError
        If ``contrast <= 0``.
    """
    contrast = float(contrast)
    if not contrast > 0.0:
        raise ValueError(f"contrast must be > 0, got {contrast}")
    return StokesExact("solkz", 1.0, 0.5, contrast, _SolKz(contrast))
