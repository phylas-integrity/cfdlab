"""Lattice Boltzmann collision operators: BGK, TRT, MRT (D2Q9) and the entropic KBC model.

Discretization: a collision maps the populations ``f`` of every node to post-collision populations ``f*``, node by
node, in lattice units (``c_s^2 = 1/3``). With ``omega = 1/tau``, ``rho, u = macroscopic(lat, f, F)`` (Guo
half-force velocity), ``e = equilibrium(lat, rho, u)`` and ``S = guo_source(lat, u, F)`` (0 without force):

- BGK: ``f* = f - omega (f - e) + (1 - omega/2) S``.
- TRT: with even and odd parts ``g^{+/-}_i = (g_i +/- g_{opposite(i)}) / 2``, ``omega^+ = 1/tau``,
  ``omega^- = 1/tau^-``, ``tau^- = 1/2 + Lambda/(tau - 1/2)`` (``Lambda = magic``),
  ``f* = f - omega^+ (f^+ - e^+) - omega^- (f^- - e^-) + (1 - omega^+/2) S^+ + (1 - omega^-/2) S^-``.
- MRT (D2Q9): ``f* = f - M^{-1} S_d M (f - e) + M^{-1} (I - S_d/2) M S`` with the orthogonal Lallemand and Luo
  basis ``M`` and ``S_d = diag(0, s_e, s_eps, 0, s_q, 0, s_q, 1/tau, 1/tau)``.
- KBC (D2Q9, D3Q27): natural moments split ``f - e`` into kinematic, shear ``ds`` and higher ``dh`` parts; with
  ``beta = 1/(2 tau)`` and ``<X|Y> = sum_i X_i Y_i / e_i``,
  ``gamma = 1/beta - (2 - 1/beta) <ds|dh>/<dh|dh>`` (``gamma = 2`` where ``<dh|dh> = 0``) and
  ``f* = f - beta (2 ds + gamma dh)``.

Design order: every collision recovers the Navier-Stokes equations to second order with shear viscosity
``nu = c_s^2 (tau - 1/2)`` (Chapman-Enskog; for KBC whatever ``gamma``, Dorschner et al. 2016 eq. 5), and with Guo
forcing the body force enters at second order.

AD modes: pure ``jnp`` (gathers, small matmuls with static NumPy-built matrices, ``where``), differentiable in forward
and reverse mode. KBC's ``gamma`` divides by ``<dh|dh>`` through a safe denominator inside ``jnp.where``, so its
gradient stays finite where ``<dh|dh> = 0``; near such nodes ``gamma`` has large curvature.

Invariants: ``rho`` is conserved at every node, and ``rho u`` without force; with force the node momentum changes by
exactly ``F`` (the non-equilibrium part shares the zeroth and first moments of ``f`` up to ``-F/2``, and the TRT
splitting, ``M`` and the KBC basis keep ``1`` and ``c`` as basis directions). TRT with ``magic = (tau - 1/2)^2``
and MRT with every rate ``1/tau`` reduce to BGK; KBC returns an equilibrium unchanged and has ``gamma = 2`` (BGK)
where the higher-order part vanishes. Static matrices are built in NumPy float64 and cast to the dtype of ``f``,
so float32 in stays float32.

Limitations: MRT only on D2Q9 (``# PHASE2:`` D3Q19 MRT); KBC only on the tensor-product lattices D2Q9 and D3Q27
(``# PHASE2:`` D3Q19 KBC) and without forcing (``# PHASE2:`` forced KBC); no positivity or discrete H-theorem
guarantee (KBC's ``gamma`` is the quadratic estimate of the entropy maximiser). ``ops_per_node`` counts the
unforced formulas; a caller with a force adds ``8 q``.

References
----------
- Bhatnagar, P. L., Gross, E. P. and Krook, M. (1954). A model for collision processes in gases. Phys. Rev. 94,
  511-525. doi:10.1103/PhysRev.94.511
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008a). Two-relaxation-time lattice Boltzmann scheme: about
  parametrization, velocity, pressure and mixed boundary conditions. Commun. Comput. Phys. 3, 427-478.
  doi:10.4208/cicp.2008.v3.p427
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008b). Study of simple hydrodynamic solutions with the
  two-relaxation-times lattice Boltzmann scheme. Commun. Comput. Phys. 3, 519-581. doi:10.4208/cicp.2008.v3.p519
- Lallemand, P. and Luo, L.-S. (2000). Theory of the lattice Boltzmann method: dispersion, dissipation, isotropy,
  Galilean invariance, and stability. Phys. Rev. E 61, 6546-6562. doi:10.1103/PhysRevE.61.6546
- Karlin, I. V., Bosch, F. and Chikatamarla, S. S. (2014). Gibbs' principle for the lattice-kinetic theory of fluid
  dynamics. Phys. Rev. E 90, 031302(R). doi:10.1103/PhysRevE.90.031302
- Bosch, F., Chikatamarla, S. S. and Karlin, I. V. (2015). Entropic multirelaxation lattice Boltzmann models for
  turbulent flows. Phys. Rev. E 92, 043309. doi:10.1103/PhysRevE.92.043309
- Dorschner, B., Frapolli, N., Chikatamarla, S. S. and Karlin, I. V. (2016). Grid refinement for entropic lattice
  Boltzmann models. Phys. Rev. E 94, 053311. doi:10.1103/PhysRevE.94.053311
- Guo, Z., Zheng, C. and Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann
  method. Phys. Rev. E 65, 046308. doi:10.1103/PhysRevE.65.046308
"""

import abc
import functools
import itertools

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from jaxtyping import Array, Float
from numpy.typing import NDArray

from cfdlab.lbm.forcing import guo_source
from cfdlab.lbm.lattices import Lattice, d2q9, d3q27, equilibrium, macroscopic

__all__ = ["BGK", "KBC", "MRT", "TRT", "AbstractCollision", "kbc_gamma"]

Pop = Float[Array, "*grid q"]
Vec = Float[Array, "*grid d"]
Scal = Float[Array, "*grid"]

_KBC_LATTICES = ("d2q9", "d3q27")


def _check_tau(tau: float) -> None:
    if not tau > 0.5:
        raise ValueError(f"tau must be > 1/2 (positive viscosity), got {tau}")


def _apply(mat: NDArray[np.float64], g: Pop) -> Pop:
    """Return ``mat @ g`` per node, the static matrix cast to the dtype of ``g``."""
    return jnp.einsum("ij,...j->...i", jnp.asarray(mat, dtype=g.dtype), g)


def _moments(lat: Lattice, f: Pop, force: Vec | None) -> tuple[Pop, Pop]:
    """Return the equilibrium ``e`` of ``f`` and the Guo source ``S`` (zeros without force)."""
    rho, u = macroscopic(lat, f, force)
    e = equilibrium(lat, rho, u)
    s = jnp.zeros_like(f) if force is None else guo_source(lat, u, force)
    return e, s


class AbstractCollision(eqx.Module):
    """Abstract. A node-local collision ``f -> f*`` on a velocity set.

    Attributes
    ----------
    lattice : Lattice
        Velocity set.
    tau : float
        Relaxation time of the shear modes, ``> 1/2``.
    """

    lattice: AbstractVar[Lattice]
    tau: AbstractVar[float]

    def __check_init__(self) -> None:
        """Validate ``tau > 1/2``."""
        _check_tau(self.tau)

    @abc.abstractmethod
    def __call__(self, f: Pop, force: Vec | None = None) -> Pop:
        """Return the post-collision populations ``f*``.

        Parameters
        ----------
        f : Array of shape ``(*grid, q)``
            Populations.
        force : Array of shape ``(*grid, d)``, optional
            Body force density ``F`` (Guo forcing); ``None`` for no force.

        Returns
        -------
        Array of shape ``(*grid, q)``
            ``f*``, in the dtype of ``f``.
        """

    @abc.abstractmethod
    def ops_per_node(self) -> int:
        """Return the flop count per node of the unforced collision (round-off ``n_ops``; add ``8 q`` with a force).

        Returns
        -------
        int
            Operation count.
        """

    def viscosity(self) -> float:
        """Return the shear viscosity ``nu = c_s^2 (tau - 1/2) = (tau - 1/2)/3`` in lattice units.

        Returns
        -------
        float
            Kinematic viscosity.
        """
        return (self.tau - 0.5) / 3.0


class BGK(AbstractCollision):
    """Single-relaxation-time collision (Bhatnagar, Gross and Krook 1954; Qian, d'Humieres and Lallemand 1992).

    Attributes
    ----------
    lattice : Lattice
        Velocity set.
    tau : float
        Relaxation time, ``> 1/2``.

    Notes
    -----
    ``f* = f - omega (f - e) + (1 - omega/2) S`` with ``omega = 1/tau``.
    """

    lattice: Lattice
    tau: float = eqx.field(static=True, converter=float)

    def __call__(self, f: Pop, force: Vec | None = None) -> Pop:
        """Return ``f* = f - (f - e)/tau + (1 - 1/(2 tau)) S`` (see ``AbstractCollision.__call__``)."""
        e, s = _moments(self.lattice, f, force)
        omega = 1.0 / self.tau
        return f - omega * (f - e) + (1.0 - 0.5 * omega) * s

    def ops_per_node(self) -> int:
        """Return ``12 q``."""
        return 12 * self.lattice.q


class TRT(AbstractCollision):
    """Two-relaxation-time collision (Ginzburg, Verhaeghe and d'Humieres 2008a, 2008b).

    Attributes
    ----------
    lattice : Lattice
        Velocity set.
    tau : float
        Even (shear) relaxation time ``tau^+``, ``> 1/2``.
    magic : float
        ``Lambda = (tau^+ - 1/2)(tau^- - 1/2) > 0``; the default ``3/16`` makes halfway bounce-back exact for
        Poiseuille flow.

    Notes
    -----
    Even and odd parts ``g^{+/-}_i = (g_i +/- g_{opposite(i)})/2`` relax with ``omega^+ = 1/tau`` and
    ``omega^- = 1/tau^-``, ``tau^- = 1/2 + Lambda/(tau - 1/2)``; the Guo source parts get ``(1 - omega^{+/-}/2)``.
    ``Lambda = (tau - 1/2)^2`` gives ``tau^- = tau``, the BGK collision.
    """

    lattice: Lattice
    tau: float = eqx.field(static=True, converter=float)
    magic: float = eqx.field(static=True, converter=float, default=3 / 16)

    def __check_init__(self) -> None:
        """Validate ``magic > 0``."""
        if not self.magic > 0.0:
            raise ValueError(f"magic (Lambda) must be > 0, got {self.magic}")

    def tau_minus(self) -> float:
        """Return the odd relaxation time ``tau^- = 1/2 + magic/(tau - 1/2)``.

        Returns
        -------
        float
            ``tau^-``.
        """
        return 0.5 + self.magic / (self.tau - 0.5)

    def __call__(self, f: Pop, force: Vec | None = None) -> Pop:
        """Return the TRT post-collision populations (see ``AbstractCollision.__call__``)."""
        e, s = _moments(self.lattice, f, force)
        opp = jnp.asarray(self.lattice.opposite)
        wp, wm = 1.0 / self.tau, 1.0 / self.tau_minus()
        df = f - e
        df_p = 0.5 * (df + df[..., opp])
        df_m = 0.5 * (df - df[..., opp])
        s_p = 0.5 * (s + s[..., opp])
        s_m = 0.5 * (s - s[..., opp])
        return f - wp * df_p - wm * df_m + (1.0 - 0.5 * wp) * s_p + (1.0 - 0.5 * wm) * s_m

    def ops_per_node(self) -> int:
        """Return ``16 q``."""
        return 16 * self.lattice.q


def _mrt_matrix(lat: Lattice) -> NDArray[np.float64]:
    """Lallemand and Luo 2000 orthogonal D2Q9 moment matrix on the lattice ordering (float64, integer entries)."""
    rows = []
    for cx, cy in lat.velocities:
        c2 = cx * cx + cy * cy
        rows.append(
            [
                1,
                3 * c2 - 4,
                (9 * c2 * c2 - 21 * c2 + 8) // 2,
                cx,
                (3 * c2 - 5) * cx,
                cy,
                (3 * c2 - 5) * cy,
                cx * cx - cy * cy,
                cx * cy,
            ]
        )
    return np.asarray(rows, dtype=np.float64).T


class MRT(AbstractCollision):
    """Multiple-relaxation-time collision on D2Q9 (Lallemand and Luo 2000).

    Attributes
    ----------
    lattice : Lattice
        Velocity set; must be D2Q9 (``# PHASE2:`` D3Q19 MRT).
    tau : float
        Shear relaxation time, ``> 1/2`` (rates of ``p_xx`` and ``p_xy`` are ``1/tau``).
    s_e, s_eps, s_q : float
        Rates of the energy, energy-square and heat-flux moments, each in ``(0, 2)``. The defaults are
        configuration choices (measured stable, contract section 10), not reference values.

    Notes
    -----
    ``f* = f - M^{-1} S_d M (f - e) + M^{-1} (I - S_d/2) M S`` with ``S_d = diag(0, s_e, s_eps, 0, s_q, 0, s_q,
    1/tau, 1/tau)``. ``M M^T`` is diagonal, so ``M^{-1} = M^T (M M^T)^{-1}``.
    """

    lattice: Lattice
    tau: float = eqx.field(static=True, converter=float)
    s_e: float = eqx.field(static=True, converter=float, default=1.19)
    s_eps: float = eqx.field(static=True, converter=float, default=1.4)
    s_q: float = eqx.field(static=True, converter=float, default=1.2)

    def __check_init__(self) -> None:
        """Validate the lattice (D2Q9) and ``s_e, s_eps, s_q`` in ``(0, 2)``."""
        if self.lattice.name != "d2q9":
            raise ValueError(f"lattice must be d2q9 for MRT (PHASE2: D3Q19 MRT), got {self.lattice.name}")
        for name, v in (("s_e", self.s_e), ("s_eps", self.s_eps), ("s_q", self.s_q)):
            if not 0.0 < v < 2.0:
                raise ValueError(f"{name} must lie in (0, 2), got {v}")

    def moment_matrix(self) -> Float[Array, "9 9"]:
        """Return the orthogonal moment matrix ``M`` (rows: polynomials of ``c``, columns: populations).

        Returns
        -------
        Array of shape ``(9, 9)``
            ``M`` with integer entries, default float dtype.
        """
        return jnp.asarray(_mrt_matrix(self.lattice))

    def _operators(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        m = _mrt_matrix(self.lattice)
        minv = m.T / np.sum(m * m, axis=1)
        w = 1.0 / self.tau
        sd = np.asarray([0.0, self.s_e, self.s_eps, 0.0, self.s_q, 0.0, self.s_q, w, w])
        return (minv * sd) @ m, (minv * (1.0 - 0.5 * sd)) @ m

    def __call__(self, f: Pop, force: Vec | None = None) -> Pop:
        """Return the MRT post-collision populations (see ``AbstractCollision.__call__``)."""
        e, s = _moments(self.lattice, f, force)
        relax, src = self._operators()
        out = f - _apply(relax, f - e)
        return out if force is None else out + _apply(src, s)

    def ops_per_node(self) -> int:
        """Return ``12 q + 2 q^2``."""
        q = self.lattice.q
        return 12 * q + 2 * q * q


@functools.cache
def _kbc_basis(name: str) -> tuple[NDArray[np.float64], tuple[int, ...], tuple[int, ...]]:
    """KBC moment basis ``B`` (rows: moments, columns: populations) and its shear and higher row groups.

    Rows in order: kinematic (``M_0`` and the first moments), shear (``M_2e_0 - M_2e_a`` for ``a >= 1`` and the
    mixed second moments), higher (the trace of the second moments, then every natural moment of degree ``>= 3``
    with exponents in ``{0, 1, 2}``). Only D2Q9 and D3Q27 (tensor-product sets, where ``B`` is invertible).
    """
    lat = d2q9() if name == "d2q9" else d3q27()
    d = lat.d
    c = np.asarray(lat.velocities, dtype=np.float64)

    def raw(exps: tuple[int, ...]) -> NDArray[np.float64]:
        return np.prod(c ** np.asarray(exps, dtype=np.float64), axis=1)

    kin = [raw((0,) * d)] + [raw(tuple(int(a == b) for b in range(d))) for a in range(d)]
    diag2 = [raw(tuple(2 * int(a == b) for b in range(d))) for a in range(d)]
    mixed = [raw(tuple(int(b in pair) for b in range(d))) for pair in itertools.combinations(range(d), 2)]
    shear = [diag2[0] - diag2[a] for a in range(1, d)] + mixed
    higher = [np.sum(np.asarray(diag2), axis=0)]
    higher += [raw(e) for e in itertools.product((0, 1, 2), repeat=d) if sum(e) >= 3]
    b = np.vstack(kin + shear + higher)
    nk, ns = len(kin), len(shear)
    return b, tuple(range(nk, nk + ns)), tuple(range(nk + ns, lat.q))


@functools.cache
def _kbc_projectors(name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``P_s = B^{-1} E_s B`` and ``P_h = B^{-1} E_h B`` (float64)."""
    b, shear, higher = _kbc_basis(name)
    binv = np.linalg.inv(b)
    q = b.shape[0]
    es = np.zeros(q)
    es[list(shear)] = 1.0
    eh = np.zeros(q)
    eh[list(higher)] = 1.0
    return (binv * es) @ b, (binv * eh) @ b


def kbc_gamma(ds: Pop, dh: Pop, e: Pop, beta: float) -> Scal:
    """KBC stabilizer ``gamma = 1/beta - (2 - 1/beta) <ds|dh>/<dh|dh>`` per node (Dorschner et al. 2016 eq. 9).

    Parameters
    ----------
    ds : Array of shape ``(*grid, q)``
        Shear part of ``f - e``.
    dh : Array of shape ``(*grid, q)``
        Higher-order part of ``f - e``.
    e : Array of shape ``(*grid, q)``
        Equilibrium (the weights of the entropic scalar product, positive).
    beta : float
        ``1/(2 tau)``.

    Returns
    -------
    Array of shape ``(*grid,)``
        ``gamma``; exactly ``2`` (the BGK value) where ``<dh|dh> = 0``.

    Notes
    -----
    ``<X|Y> = sum_i X_i Y_i / e_i``. The zero-norm branch is a ``jnp.where`` with a safe denominator (1 there), so
    forward and reverse derivatives stay finite at ``dh = 0``.
    """
    sh = jnp.sum(ds * dh / e, axis=-1)
    hh = jnp.sum(dh * dh / e, axis=-1)
    zero = hh == 0
    safe = jnp.where(zero, jnp.ones_like(hh), hh)
    inv_beta = 1.0 / beta
    g = inv_beta - (2.0 - inv_beta) * sh / safe
    return jnp.where(zero, jnp.full_like(hh, 2.0), g)


class KBC(AbstractCollision):
    """Entropic multi-relaxation KBC collision (Karlin, Bosch and Chikatamarla 2014; Bosch et al. 2015).

    Attributes
    ----------
    lattice : Lattice
        Velocity set; D2Q9 or D3Q27 (``# PHASE2:`` D3Q19).
    tau : float
        Shear relaxation time, ``> 1/2``; ``beta = 1/(2 tau)``.

    Notes
    -----
    ``df = f - e``, ``ds = P_s df``, ``dh = P_h df``, ``f* = f - beta (2 ds + gamma dh)`` with ``gamma`` from
    ``kbc_gamma`` (Dorschner et al. 2016 eqs. 9-10). ``gamma = 2`` is BGK. Forcing is not supported
    (``# PHASE2:`` forced KBC): a force raises ValueError.
    """

    lattice: Lattice
    tau: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate the lattice (D2Q9 or D3Q27)."""
        if self.lattice.name not in _KBC_LATTICES:
            raise ValueError(f"lattice must be d2q9 or d3q27 for KBC (PHASE2: D3Q19), got {self.lattice.name}")

    def _parts(self, f: Pop) -> tuple[Pop, Pop, Pop]:
        e, _ = _moments(self.lattice, f, None)
        p_s, p_h = _kbc_projectors(self.lattice.name)
        df = f - e
        return _apply(p_s, df), _apply(p_h, df), e

    def stabilizer(self, f: Pop) -> Scal:
        """Return ``gamma`` per node for the populations ``f``.

        Parameters
        ----------
        f : Array of shape ``(*grid, q)``
            Populations.

        Returns
        -------
        Array of shape ``(*grid,)``
            ``kbc_gamma(ds, dh, e, 1/(2 tau))``.
        """
        ds, dh, e = self._parts(f)
        return kbc_gamma(ds, dh, e, 0.5 / self.tau)

    def __call__(self, f: Pop, force: Vec | None = None) -> Pop:
        """Return the KBC post-collision populations (see ``AbstractCollision.__call__``).

        Raises
        ------
        ValueError
            If ``force`` is given (``# PHASE2:`` forced KBC).
        """
        if force is not None:
            raise ValueError("force is not supported by KBC (PHASE2: forced KBC)")
        ds, dh, e = self._parts(f)
        beta = 0.5 / self.tau
        g = kbc_gamma(ds, dh, e, beta)
        return f - beta * (2.0 * ds + g[..., None] * dh)

    def ops_per_node(self) -> int:
        """Return ``20 q + 4 q^2``."""
        q = self.lattice.q
        return 20 * q + 4 * q * q
