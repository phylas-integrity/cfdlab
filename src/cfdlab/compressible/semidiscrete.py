"""Unsplit dimension-by-dimension semi-discrete finite-volume engine for gas dynamics in 2D and 3D.

Discretization
    Cell averages ``u`` of shape ``(n_0, ..., n_{D-1}, D + 2)`` (``rho, m_1..m_D, E``) on a ``UniformGrid`` or
    ``StretchedGrid``. ``rhs = -sum_d (G^d_{k+1} - G^d_k)/dx_d`` with ``G^d = P_d F(law, u^-, u^+) - F_v^d`` at the
    ``n_d + 1`` faces of every line along axis ``d``: the ``CompressibleBC`` pads all axes by ``g`` ghost layers, the
    sweep of axis ``d`` takes the padded array restricted to the interior along the other axes, moves axis ``d``
    first, applies the component involution ``P_d`` (swap of entries 1 and ``1 + d``), maps to primitive variables
    when ``variables == "primitive"``, reshapes to ``(m, L ncomp)`` for the injected Phase 03 reconstruction,
    reshapes back, maps back, optionally applies the Zhang-Shu limiter per line (conservative variables), evaluates
    the injected numerical flux with the sweep law and permutes back. The viscous flux is
    ``ViscousFlux.face_flux`` of the padded primitive state. Axis contributions are summed in the order 0, 1, 2 at
    the same stage state (no operator splitting); ``dx_d`` are node differences.

Design order
    Two on smooth data: one flux evaluation at each face midpoint approximates the face-averaged flux to ``O(h^2)``
    whatever the order of the 1D reconstruction (Zhang, Zhang and Shu 2011).

AD modes
    ``jvp`` and ``vjp`` through the composition (pure ``jax.numpy``), piecewise smooth where the reconstruction,
    the numerical flux or the limiter switches.

Invariants
    Conservation by construction: ``sum_cells vol rhs = 0`` on a periodic grid (telescoping, ``vol = prod_d dx_d``);
    with walls the mass and energy totals are conserved for ``SlipWall`` and adiabatic motionless ``NoSlipWall``
    sides. Free-stream preservation on any tensor-product grid (every face flux of a uniform state is the same
    ``f(u)`` and its viscous flux is zero). Equivariance under the grid symmetries that map the grid and boundary
    condition to themselves.

Limitations
    Tensor-product ``UniformGrid`` and ``StretchedGrid`` only (no curvilinear metric); periodic axes with non-uniform
    widths are not wrapped in the viscous ghost widths (``cfdlab.compressible.viscous``); the positivity limiter
    requires conservative ``PiecewiseConstant`` or ``MUSCL`` reconstruction; ``FiniteVolumeND`` is not an
    ``AbstractModel`` (the registered models of ``cfdlab.compressible.models`` delegate to it).

References
----------
- LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. Cambridge University Press, chapters 4
  and 19. doi:10.1017/CBO9780511791253
- Zhang, R., Zhang, M. and Shu, C.-W. (2011). On the order of accuracy and numerical performance of two classes
  of finite volume WENO schemes. doi:10.4208/cicp.291109.080410s
"""

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, ScalarLike

from cfdlab.compressible.bc import CompressibleBC
from cfdlab.compressible.eos import conserved_to_primitive
from cfdlab.compressible.laws import AbstractEulerSweep
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.core.interfaces import Field, Params
from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux
from cfdlab.fv.semidiscrete import OPS_PER_FACE
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["VISCOUS_OPS_PER_FACE", "FiniteVolumeND"]

VISCOUS_OPS_PER_FACE: int = 100
"""Flops per face and component of the viscous flux per right-hand-side evaluation (contract section 2.2)."""


def _names(dim: int) -> tuple[str, ...]:
    return ("rho", *(f"m_{k}" for k in range(dim)), "E")


def _along(vec: Float[Array, " n"], axis: int, ndim: int) -> Float[Array, "..."]:
    """Reshape a per-axis vector to broadcast along ``axis`` of a ``(*n, ncomp)`` array."""
    shape = [1] * (ndim + 1)
    shape[axis] = vec.shape[0]
    return vec.reshape(shape)


class FiniteVolumeND(eqx.Module):
    """Final. Unsplit semi-discrete finite-volume right-hand side for the 2D and 3D Euler and Navier-Stokes equations.

    Parameters
    ----------
    law : AbstractEulerSweep
        ``EulerSweep2D`` (``grid.ndim == 2``) or ``EulerSweep3D`` (``grid.ndim == 3``).
    reconstruction : AbstractReconstruction
        Any Phase 03 reconstruction; ``halo == grid.halo``.
    flux : AbstractNumericalFlux
        Any Phase 03 numerical flux.
    grid : UniformGrid or StretchedGrid
        Tensor-product grid of dimension 2 or 3.
    bc : CompressibleBC
        Ghost-cell boundary condition.
    variables : {"conservative", "primitive"}
        Reconstructed variables (static).
    viscous : ViscousFlux or None
        Viscous and heat flux (Navier-Stokes) or ``None`` (Euler).
    positivity : ZhangShuLimiter or None
        Zhang-Shu limiter of the face values or ``None``.

    Raises
    ------
    ValueError
        If ``grid.ndim not in (2, 3)``; the grid is neither ``UniformGrid`` nor ``StretchedGrid``; ``grid.halo !=
        reconstruction.halo``; ``law.ncomp != grid.ndim + 2``; ``bc`` is not a ``CompressibleBC``; ``positivity`` is
        set with ``variables == "primitive"`` or a reconstruction other than ``PiecewiseConstant`` or ``MUSCL``.

    Notes
    -----
    ``rhs = -sum_d (G^d_{k+1} - G^d_k)/dx_d``, ``G^d = P_d F(law, R(P_d W_d)) - F_v^d`` (module docstring); the
    time-step rate is ``max_cells(sum_d (|v_d| + c)/dx_d + 2 nu_eff sum_d dx_d^-2)``, ``nu_eff = max(4/3,
    gamma/Pr) mu/rho`` (0 without viscous flux).

    References
    ----------
    - LeVeque (2002), chapter 19. doi:10.1017/CBO9780511791253

    Examples
    --------
    >>> from cfdlab.bc.ghost import Periodic
    >>> from cfdlab.compressible.eos import IdealGas
    >>> from cfdlab.compressible.laws import EulerSweep2D
    >>> from cfdlab.fv.riemann.fluxes import HLLC
    >>> eos = IdealGas(1.4, 1.0)
    >>> bc = CompressibleBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), eos=eos)
    >>> g = UniformGrid((4, 2), (0.0, 0.0), (1.0, 1.0), halo=1)
    >>> fv = FiniteVolumeND(EulerSweep2D(eos=eos), PiecewiseConstant(), HLLC(), g, bc, "primitive", None, None)
    >>> fv.ops_per_step()
    26400
    >>> float(jnp.max(jnp.abs(fv.rhs(jnp.ones((4, 2, 4)), 0.0, None))))
    0.0
    """

    law: AbstractEulerSweep
    reconstruction: AbstractReconstruction
    flux: AbstractNumericalFlux
    grid: UniformGrid | StretchedGrid
    bc: CompressibleBC
    variables: Literal["conservative", "primitive"] = eqx.field(static=True)
    viscous: ViscousFlux | None
    positivity: ZhangShuLimiter | None

    def __check_init__(self) -> None:
        """Validate the static configuration (contract section 2.3)."""
        if not isinstance(self.grid, UniformGrid | StretchedGrid):
            raise ValueError(f"FiniteVolumeND needs a UniformGrid or StretchedGrid, got {type(self.grid).__name__}")
        if self.grid.ndim not in (2, 3):
            raise ValueError(f"FiniteVolumeND needs grid.ndim in (2, 3), got {self.grid.ndim}")
        if self.grid.halo != self.reconstruction.halo:
            raise ValueError(
                f"grid.halo={self.grid.halo} must equal reconstruction.halo={self.reconstruction.halo} "
                f"({type(self.reconstruction).__name__})"
            )
        if self.law.ncomp != self.grid.ndim + 2:
            raise ValueError(f"sweep law ncomp={self.law.ncomp} must equal grid.ndim + 2 = {self.grid.ndim + 2}")
        if not isinstance(self.bc, CompressibleBC):
            raise ValueError(f"FiniteVolumeND needs a CompressibleBC, got {type(self.bc).__name__}")
        if self.variables not in ("conservative", "primitive"):
            raise ValueError(f"variables must be 'conservative' or 'primitive', got {self.variables!r}")
        if self.positivity is not None:
            if self.variables != "conservative":
                raise ValueError("positivity (Zhang-Shu) needs variables='conservative' (two-point decomposition)")
            if not isinstance(self.reconstruction, PiecewiseConstant | MUSCL):
                raise ValueError(
                    "positivity (Zhang-Shu) needs a PiecewiseConstant or MUSCL reconstruction, got "
                    f"{type(self.reconstruction).__name__}"
                )

    def widths(self) -> tuple[Float[Array, " _"], ...]:
        """Return the interior cell widths per axis (node differences).

        Returns
        -------
        tuple of arrays of shape ``(n_d,)``
            ``spacing[d]`` repeated (``UniformGrid``) or the differences of ``grid.map(i/n_d, d)``, ``i = 0..n_d``
            (``StretchedGrid``).
        """
        grid = self.grid
        if isinstance(grid, UniformGrid):
            return tuple(jnp.full((n,), h) for n, h in zip(grid.shape, grid.spacing, strict=True))
        return tuple(jnp.diff(grid.map(jnp.arange(n + 1) / n, d)) for d, n in enumerate(grid.shape))

    def _widths(self, dtype: jnp.dtype) -> tuple[Float[Array, " _"], ...]:
        return tuple(x.astype(dtype) for x in self.widths())

    def volumes(self) -> Float[Array, "*n"]:
        """Return the cell volumes ``prod_d dx_d``, shape ``grid.shape``."""
        w = self.widths()
        dim = len(w)
        vol = _along(w[0], 0, dim - 1)
        for d in range(1, dim):
            vol = vol * _along(w[d], d, dim - 1)
        return vol

    def _perm(self, axis: int) -> list[int]:
        p = list(range(self.grid.ndim + 2))
        p[1], p[1 + axis] = p[1 + axis], p[1]
        return p

    def _inviscid(
        self, padded: Float[Array, "*m ncomp"], axis: int
    ) -> tuple[Float[Array, "*f ncomp"], Bool[Array, "*cells"]]:
        """Return ``P_d F(law, u^-, u^+)`` at the faces of ``axis`` and the limiter activity of the interior cells."""
        grid, g, dim = self.grid, self.grid.halo, self.grid.ndim
        n, ncomp = grid.shape[axis], dim + 2
        sel = tuple(slice(None) if e == axis else slice(g, g + grid.shape[e]) for e in range(dim))
        perm = self._perm(axis)
        wd = jnp.moveaxis(padded[sel], axis, 0)[..., perm]  # (n + 2g, *transverse, ncomp), sweep frame
        trans = wd.shape[1:-1]
        q = self.law.to_primitive(wd) if self.variables == "primitive" else wd
        wm, wp = self.reconstruction(q.reshape(q.shape[0], -1))
        wm, wp = wm.reshape((n + 1, *trans, ncomp)), wp.reshape((n + 1, *trans, ncomp))
        if self.variables == "primitive":
            wm, wp = self.law.from_primitive(wm), self.law.from_primitive(wp)
        active = jnp.zeros((n, *trans), dtype=bool)
        lim = self.positivity
        if lim is not None:
            law = self.law
            limiter = jax.vmap(lambda c, a, b: lim(law, c, a, b), in_axes=1, out_axes=1)
            lm, lp, act = limiter(
                wd[g - 1 : g + n + 1].reshape((n + 2, -1, ncomp)),
                wm.reshape((n + 1, -1, ncomp)),
                wp.reshape((n + 1, -1, ncomp)),
            )
            wm, wp = lm.reshape(wm.shape), lp.reshape(wp.shape)
            active = act[1:-1].reshape((n, *trans))
        f = self.flux(self.law, wm, wp)[..., perm]
        return jnp.moveaxis(f, 0, axis), jnp.moveaxis(active, 0, axis)

    def sweep_fluxes(self, padded: Float[Array, "*m ncomp"], axis: int) -> Float[Array, "*f ncomp"]:
        """Return ``G^d = P_d F(law, u^-, u^+) - F_v^d`` at the faces of ``axis``.

        Parameters
        ----------
        padded : array of shape ``(n_0 + 2 g, ..., n_{D-1} + 2 g, D + 2)``
            Conserved state padded by the boundary condition.
        axis : int
            Face-normal axis ``d``.

        Returns
        -------
        array of shape ``(n_0, ..., n_d + 1, ..., n_{D-1}, D + 2)``
            Face fluxes in the unpermuted layout, same dtype as ``padded``.
        """
        f, _ = self._inviscid(padded, axis)
        if self.viscous is None:
            return f
        prim = conserved_to_primitive(self.law.eos, padded)
        return f - self.viscous.face_flux(prim, self._widths(padded.dtype), axis, self.grid.halo)

    def _pad(self, u: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "*m ncomp"]:
        return self.bc.pad(Field(data=u, domain=self.grid, location="cell", names=_names(self.grid.ndim)), t, params)

    def rhs(self, u: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "*n ncomp"]:
        """Return ``-sum_d (G^d_{k+1} - G^d_k)/dx_d``, axis contributions summed in the order 0, 1, 2.

        Parameters
        ----------
        u : array of shape ``(n_0, ..., n_{D-1}, D + 2)``
            Conserved cell averages.
        t : Scalar
            Time passed to the boundary condition.
        params : PyTree
            Parameters passed to the boundary condition.

        Returns
        -------
        array of the shape and dtype of ``u``
            Semi-discrete time derivative.
        """
        w = self._pad(u, t, params)
        dim = self.grid.ndim
        widths = self._widths(u.dtype)
        out = jnp.zeros_like(u)
        for d in range(dim):
            gd = self.sweep_fluxes(w, d)
            out = out - jnp.diff(gd, axis=d) / _along(widths[d], d, dim)
        return out

    def rate(self, u: Float[Array, "*n ncomp"]) -> Float[Array, ""]:
        """Return ``max_cells(sum_d (|v_d| + c)/dx_d + 2 nu_eff sum_d dx_d^-2)``, the inverse ``cfl = 1`` step."""
        dim = self.grid.ndim
        eos = self.law.eos
        w = conserved_to_primitive(eos, u)
        rho, p = w[..., 0], w[..., -1]
        c = jnp.sqrt(eos.sound_speed_sq(rho, p))
        widths = self._widths(u.dtype)
        dx = [_along(widths[d], d, dim - 1) for d in range(dim)]
        r = sum(((jnp.abs(w[..., 1 + d]) + c) / dx[d] for d in range(1, dim)), (jnp.abs(w[..., 1]) + c) / dx[0])
        if self.viscous is not None:
            inv2 = sum((1.0 / (dx[d] * dx[d]) for d in range(1, dim)), 1.0 / (dx[0] * dx[0]))
            r = r + 2.0 * self.viscous.diffusivity(rho) * inv2
        return jnp.max(r)

    def totals(self, u: Float[Array, "*n ncomp"]) -> Float[Array, " ncomp"]:
        """Return the conserved totals ``sum_cells vol u`` per component."""
        vol = self.volumes().astype(u.dtype)
        return jnp.sum(vol[..., None] * u, axis=tuple(range(self.grid.ndim)))

    def ops_per_step(self) -> int:
        """Return ``3 n_faces (D + 2)(OPS_PER_FACE + VISCOUS_OPS_PER_FACE [viscous])`` (contract section 2.2)."""
        shape = self.grid.shape
        n_faces = 0
        for d in range(len(shape)):
            m = shape[d] + 1
            for e, k in enumerate(shape):
                m = m if e == d else m * k
            n_faces += m
        per = OPS_PER_FACE + (VISCOUS_OPS_PER_FACE if self.viscous is not None else 0)
        return 3 * n_faces * (len(shape) + 2) * per

    def positivity_activity(self, u: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Int[Array, ""]:
        """Return the number of ``(cell, axis)`` pairs whose Zhang-Shu limiter is active (0 without a limiter).

        A diagnostic for P04-C08; ``rhs`` does not use it.
        """
        if self.positivity is None:
            return jnp.zeros((), dtype=jnp.int32)
        w = self._pad(u, t, params)
        counts = [jnp.sum(self._inviscid(w, d)[1].astype(jnp.int32)) for d in range(self.grid.ndim)]
        return sum(counts[1:], counts[0])
