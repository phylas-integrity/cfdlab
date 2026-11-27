r"""Drag closures for unresolved CFD-DEM: the per-particle coefficient ``beta`` of ``F_p = beta (u_f@p - v_p)``.

Discretization: pointwise closures of the interstitial slip ``s = u_f@p - v_p`` (fluid velocity interpolated to
the particle minus the particle velocity), the local void fraction ``eps`` and the diameter ``d``; ``beta >= 0`` is
returned per particle slot and the force on the particle is ``beta s`` (model A force partition, Anderson and
Jackson 1967; the per-volume coefficients of the cited closures are converted to per-particle ones by
``beta = beta_vol V_p / (1 - eps)``, ``V_p = pi d^3 / 6``, as tabulated by Zhou, Kuang, Chu and Yu 2010):

- ``StokesDrag``: ``beta = 3 pi mu d``.
- ``VoidageStokes``: ``beta = 3 pi mu d eps^(-n)`` (the Stokes limit of a voidage-corrected law).
- ``SchillerNaumann``: ``beta = 3 pi mu d (1 + c1 Re^c2)``, ``Re = rho_f |s| d / mu``.
- ``DiFelice``: ``F = (1/2) C_D rho_f (pi d^2 / 4) eps^2 |s|^2 eps^(-chi)`` with ``C_D = (a + b / sqrt(Re))^2``,
  ``Re = eps rho_f |s| d / mu`` (superficial velocity ``eps |s|``) and
  ``chi = c - e exp(-(f - log10 Re)^2 / 2)``.
- ``ErgunWenYu``: Ergun for ``eps < eps_switch``, ``beta = V_p (k1 (1 - eps) mu / (eps d^2) + k2 rho_f |s| / d)``;
  Wen-Yu otherwise, ``beta = 3 pi mu d (1 + c1 Re^c2) eps^(-n_wy)`` with ``Re = eps rho_f |s| d / mu`` (the
  Gidaspow switch).

Every closure coefficient is a required static field with no default (contract decision 9): the published values
are tabulated in the cited sources (Schiller and Naumann 1933, Di Felice 1994, Ergun 1952, Wen and Yu 1966) and this
module states none of them; validation tests build the closures from registry values.

Design order: not applicable (algebraic closures). Each ``beta`` costs at most about 40 flops per particle.

AD modes: pure ``jnp``. Away from ``|s| = 0`` and from the Ergun/Wen-Yu switch every closure is smooth and forward
and reverse mode are exact. The ``1 / sqrt(Re)`` and ``1 / Re`` factors are multiplied out against ``|s|``, so
``beta`` is finite and continuous at zero slip (the Stokes limits ``3 pi mu d``, ``(pi/8) b^2 mu d eps^(1-c)``,
``3 pi mu d eps^(-n_wy)``); every ``sqrt``, power below one and logarithm is evaluated on an argument guarded by
``jnp.where`` so no NaN enters a gradient. The switch is a ``jnp.where`` on ``eps`` (no AD claim across it).

Invariants: ``beta >= 0`` (positive coefficients), so the drag dissipates the slip; ``beta`` does not depend on the
direction of ``s``.

Limitations: spheres; no lift, added mass or history force; ``eps`` must lie in ``(0, 1]`` (not checked inside
``jit``; ``cfdlab.dem.cfd_dem.voidage.check_void_fraction`` guards the deposited field).

References
----------
- Anderson, T. B. and Jackson, R. (1967). A fluid mechanical description of fluidized beds. Ind. Eng. Chem.
  Fundam. 6, 527-539. doi:10.1021/i160024a007
- Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). Discrete particle simulation of particle-fluid flow:
  model formulations and their applicability. J. Fluid Mech. 661, 482-510. doi:10.1017/S002211201000306X
- Di Felice, R. (1994). The voidage function for fluid-particle interaction systems. Int. J. Multiphase Flow 20,
  153-159. doi:10.1016/0301-9322(94)90011-6
- Schiller, L. and Naumann, A. (1933). Ueber die grundlegenden Berechnungen bei der Schwerkraftaufbereitung.
  Z. Ver. Dtsch. Ing. 77, 318-320 (no DOI).
- Ergun, S. (1952). Fluid flow through packed columns. Chem. Eng. Prog. 48, 89-94 (no DOI).
- Wen, C. Y. and Yu, Y. H. (1966). Mechanics of fluidization. Chem. Eng. Prog. Symp. Ser. 62, 100-111 (no DOI).
"""

import abc
import math

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

__all__ = ["AbstractDragLaw", "DiFelice", "ErgunWenYu", "SchillerNaumann", "StokesDrag", "VoidageStokes"]


def _positive(obj: object, *names: str) -> None:
    """Raise ValueError naming the first field of ``names`` that is not ``> 0``."""
    for name in names:
        value = getattr(obj, name)
        if not value > 0.0:
            raise ValueError(f"{name} must be > 0, got {value}")


def _guard(x: Float[Array, "*s"], ok: Bool[Array, "*s"]) -> Float[Array, "*s"]:
    """Replace ``x`` by 1 where ``ok`` is False (keeps sqrt, powers and logs NaN-free in both branches)."""
    return jnp.where(ok, x, jnp.ones_like(x))


def _speed(slip: Float[Array, "cap 3"]) -> Float[Array, " cap"]:
    """Return ``|slip|`` with a NaN-free derivative at zero slip."""
    sq = jnp.sum(slip * slip, axis=-1)
    ok = sq > 0
    return jnp.where(ok, jnp.sqrt(_guard(sq, ok)), jnp.zeros_like(sq))


def _power(x: Float[Array, "*s"], p: float) -> Float[Array, "*s"]:
    """Return ``x^p`` for ``x >= 0``, ``p > 0``, with the value 0 at ``x = 0`` and a NaN-free derivative."""
    ok = x > 0
    return jnp.where(ok, _guard(x, ok) ** p, jnp.zeros_like(x))


class AbstractDragLaw(eqx.Module):
    """Drag closure: per-particle coefficient ``beta >= 0`` with ``F_p = beta (u_f@p - v_p)``."""

    @abc.abstractmethod
    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return the drag coefficient of every particle slot.

        Parameters
        ----------
        slip : Array of shape ``(cap, 3)``
            Interstitial slip ``u_f@p - v_p``.
        eps : Array of shape ``(cap,)``
            Void fraction at the particle, in ``(0, 1]``.
        d : Array of shape ``(cap,)``
            Particle diameter, ``> 0``.

        Returns
        -------
        Array of shape ``(cap,)``
            ``beta >= 0`` in the dtype of ``slip``.
        """


class StokesDrag(AbstractDragLaw):
    r"""Final. Stokes drag ``beta = 3 pi mu d`` (no closure coefficient).

    Parameters
    ----------
    mu : float
        Dynamic viscosity of the fluid, ``> 0``.

    Raises
    ------
    ValueError
        If ``mu <= 0``.

    Notes
    -----
    .. math::

        \beta = 3 \pi \mu d.

    References
    ----------
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X

    Examples
    --------
    >>> law = StokesDrag(mu=1.0 / (3.0 * math.pi))
    >>> float(law.beta(jnp.zeros((1, 3)), jnp.ones(1), jnp.full(1, 2.0))[0])
    2.0
    """

    mu: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the viscosity."""
        _positive(self, "mu")

    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return ``3 pi mu d``; see the class Notes."""
        return 3.0 * math.pi * self.mu * d.astype(slip.dtype)


class VoidageStokes(AbstractDragLaw):
    r"""Final. Voidage-corrected Stokes drag ``beta = 3 pi mu d eps^(-n)``.

    Parameters
    ----------
    mu : float
        Dynamic viscosity of the fluid, ``> 0``.
    n : float
        Voidage exponent, ``> 0`` (required; no default).

    Raises
    ------
    ValueError
        If ``mu <= 0`` or ``n <= 0``.

    Notes
    -----
    .. math::

        \beta = 3 \pi \mu d \, \varepsilon^{-n}.

    References
    ----------
    - Di Felice, R. (1994). doi:10.1016/0301-9322(94)90011-6

    Examples
    --------
    >>> law = VoidageStokes(mu=1.0 / (3.0 * math.pi), n=2.0)
    >>> float(law.beta(jnp.zeros((1, 3)), jnp.full(1, 0.5), jnp.ones(1))[0])
    4.0
    """

    mu: float | int = eqx.field(static=True, converter=float)
    n: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the viscosity and the exponent."""
        _positive(self, "mu", "n")

    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return ``3 pi mu d eps^(-n)``; see the class Notes."""
        dt = slip.dtype
        return 3.0 * math.pi * self.mu * d.astype(dt) * eps.astype(dt) ** (-self.n)


class SchillerNaumann(AbstractDragLaw):
    r"""Final. Schiller-Naumann drag ``beta = 3 pi mu d (1 + c1 Re^c2)``, ``Re = rho_f |slip| d / mu``.

    Parameters
    ----------
    mu : float
        Dynamic viscosity, ``> 0``.
    rho_f : float
        Fluid density, ``> 0``.
    c1, c2 : float
        Closure coefficients, ``> 0`` (required; the published values are in Schiller and Naumann 1933).

    Raises
    ------
    ValueError
        If any field is ``<= 0``.

    Notes
    -----
    .. math::

        \beta = 3 \pi \mu d \,(1 + c_1 \mathrm{Re}^{c_2}), \qquad \mathrm{Re} = \rho_f |s| d / \mu,

    i.e. ``C_D = (24 / Re)(1 + c1 Re^c2)`` in ``F = (1/2) C_D rho_f (pi d^2 / 4) |s| s``. No voidage correction.

    References
    ----------
    - Schiller, L. and Naumann, A. (1933). Z. Ver. Dtsch. Ing. 77, 318-320 (no DOI).
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X

    Examples
    --------
    >>> law = SchillerNaumann(mu=0.5, rho_f=2.0, c1=0.5, c2=0.5)
    >>> b = law.beta(jnp.asarray([[0.0, 1.0, 0.0]]), jnp.ones(1), jnp.ones(1))
    >>> round(float(b[0] / math.pi), 12)
    3.0
    """

    mu: float | int = eqx.field(static=True, converter=float)
    rho_f: float | int = eqx.field(static=True, converter=float)
    c1: float | int = eqx.field(static=True, converter=float)
    c2: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the fluid properties and the coefficients."""
        _positive(self, "mu", "rho_f", "c1", "c2")

    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return ``3 pi mu d (1 + c1 Re^c2)``; see the class Notes."""
        d = d.astype(slip.dtype)
        re = self.rho_f * _speed(slip) * d / self.mu
        return 3.0 * math.pi * self.mu * d * (1.0 + self.c1 * _power(re, self.c2))


class DiFelice(AbstractDragLaw):
    r"""Final. Di Felice drag with the voidage function ``eps^(-chi)``.

    Parameters
    ----------
    mu : float
        Dynamic viscosity, ``> 0``.
    rho_f : float
        Fluid density, ``> 0``.
    a, b : float
        Drag-coefficient constants of ``C_D = (a + b / sqrt(Re))^2``, ``> 0`` (required).
    c, e, f : float
        Voidage-exponent constants of ``chi = c - e exp(-(f - log10 Re)^2 / 2)``, ``> 0`` (required; the published
        values are in Di Felice 1994).

    Raises
    ------
    ValueError
        If any field is ``<= 0``.

    Notes
    -----
    With the superficial slip ``eps |s|`` and ``Re = eps rho_f |s| d / mu``:

    .. math::

        F = \tfrac12 C_D \rho_f \tfrac{\pi d^2}{4} \varepsilon^2 |s|^2 \varepsilon^{-\chi}, \qquad
        \beta = \frac{\pi d^2}{8} \varepsilon^{2-\chi}
        \Big(a^2 \rho_f |s| + 2 a b \sqrt{\frac{\rho_f |s| \mu}{\varepsilon d}} + \frac{b^2 \mu}{\varepsilon d}\Big),

    the second form being the first divided by ``|s|`` with ``1 / sqrt(Re)`` and ``1 / Re`` multiplied out, finite at
    zero slip (limit ``(pi/8) b^2 mu d eps^(1-c)``; ``chi -> c`` as ``Re -> 0``).

    References
    ----------
    - Di Felice, R. (1994). doi:10.1016/0301-9322(94)90011-6
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X

    Examples
    --------
    >>> law = DiFelice(mu=1.0, rho_f=1.0, a=1.0, b=math.sqrt(24.0), c=1.0, e=1.0, f=1.0)
    >>> b = law.beta(jnp.zeros((1, 3)), jnp.ones(1), jnp.ones(1))
    >>> round(float(b[0] / math.pi), 12)
    3.0
    """

    mu: float | int = eqx.field(static=True, converter=float)
    rho_f: float | int = eqx.field(static=True, converter=float)
    a: float | int = eqx.field(static=True, converter=float)
    b: float | int = eqx.field(static=True, converter=float)
    c: float | int = eqx.field(static=True, converter=float)
    e: float | int = eqx.field(static=True, converter=float)
    f: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the fluid properties and the coefficients."""
        _positive(self, "mu", "rho_f", "a", "b", "c", "e", "f")

    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return the Di Felice coefficient; see the class Notes."""
        dt = slip.dtype
        d, eps = d.astype(dt), eps.astype(dt)
        w = _speed(slip)
        re = eps * self.rho_f * w * d / self.mu
        ok = re > 0
        bump = jnp.where(ok, jnp.exp(-((self.f - jnp.log10(_guard(re, ok))) ** 2) / 2.0), jnp.zeros_like(re))
        chi = self.c - self.e * bump
        visc = self.mu / (eps * d)
        bracket = (
            self.a**2 * self.rho_f * w + 2.0 * self.a * self.b * _power(self.rho_f * w * visc, 0.5) + self.b**2 * visc
        )
        return math.pi / 8.0 * d**2 * eps ** (2.0 - chi) * bracket


class ErgunWenYu(AbstractDragLaw):
    r"""Final. Ergun drag for dense beds and Wen-Yu drag for dilute suspensions (Gidaspow switch).

    Parameters
    ----------
    mu : float
        Dynamic viscosity, ``> 0``.
    rho_f : float
        Fluid density, ``> 0``.
    k1, k2 : float
        Ergun viscous and inertial constants, ``> 0`` (required; registry keys ``ergun1952.viscous`` and
        ``ergun1952.inertial``).
    n_wy : float
        Wen-Yu voidage exponent, ``> 0`` (required).
    c1, c2 : float
        Coefficients of the Wen-Yu single-particle drag ``C_D = (24 / Re)(1 + c1 Re^c2)``, ``> 0`` (required).
    eps_switch : float
        Void fraction in ``(0, 1)`` below which the Ergun branch applies.

    Raises
    ------
    ValueError
        If any coefficient is ``<= 0`` or ``eps_switch`` is outside ``(0, 1)``.

    Notes
    -----
    Per volume (Gidaspow form, interstitial slip ``s``) the Ergun coefficient is
    ``k1 (1 - eps)^2 mu / (eps d^2) + k2 (1 - eps) rho_f |s| / d`` and the Wen-Yu coefficient
    ``(3/4) C_D eps (1 - eps) rho_f |s| eps^(-n_wy) / d``; per particle (times ``V_p / (1 - eps)``):

    .. math::

        \beta = \begin{cases}
        V_p \Big(\dfrac{k_1 (1 - \varepsilon) \mu}{\varepsilon d^2} + \dfrac{k_2 \rho_f |s|}{d}\Big),
        & \varepsilon < \varepsilon_{switch}, \
        3 \pi \mu d \,(1 + c_1 \mathrm{Re}^{c_2}) \,\varepsilon^{-n_{wy}}, \quad
        \mathrm{Re} = \varepsilon \rho_f |s| d / \mu, & \text{otherwise},
        \end{cases}

    with ``V_p = pi d^3 / 6``. The switch is ``jnp.where`` on ``eps`` (discontinuous; no AD claim across it).

    References
    ----------
    - Ergun, S. (1952). Chem. Eng. Prog. 48, 89-94 (no DOI).
    - Wen, C. Y. and Yu, Y. H. (1966). Chem. Eng. Prog. Symp. Ser. 62, 100-111 (no DOI).
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X

    Examples
    --------
    >>> law = ErgunWenYu(mu=1.0, rho_f=1.0, k1=6.0, k2=1.0, n_wy=1.0, c1=1.0, c2=1.0, eps_switch=0.8)
    >>> b = law.beta(jnp.zeros((1, 3)), jnp.full(1, 0.5), jnp.ones(1))
    >>> round(float(b[0] / math.pi), 12)
    1.0
    """

    mu: float | int = eqx.field(static=True, converter=float)
    rho_f: float | int = eqx.field(static=True, converter=float)
    k1: float | int = eqx.field(static=True, converter=float)
    k2: float | int = eqx.field(static=True, converter=float)
    n_wy: float | int = eqx.field(static=True, converter=float)
    c1: float | int = eqx.field(static=True, converter=float)
    c2: float | int = eqx.field(static=True, converter=float)
    eps_switch: float | int = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the fluid properties, the coefficients and the switch."""
        _positive(self, "mu", "rho_f", "k1", "k2", "n_wy", "c1", "c2")
        if not 0.0 < self.eps_switch < 1.0:
            raise ValueError(f"eps_switch must be in (0, 1), got {self.eps_switch}")

    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]:
        """Return the Ergun or Wen-Yu coefficient; see the class Notes."""
        dt = slip.dtype
        d, eps = d.astype(dt), eps.astype(dt)
        w = _speed(slip)
        vp = math.pi / 6.0 * d**3
        ergun = vp * (self.k1 * (1.0 - eps) * self.mu / (eps * d**2) + self.k2 * self.rho_f * w / d)
        re = eps * self.rho_f * w * d / self.mu
        wen_yu = 3.0 * math.pi * self.mu * d * (1.0 + self.c1 * _power(re, self.c2)) * eps ** (-self.n_wy)
        return jnp.where(eps < self.eps_switch, ergun, wen_yu)
