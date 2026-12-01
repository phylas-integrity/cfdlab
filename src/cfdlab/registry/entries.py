"""Explicit, immutable tuple of registered solvers.

Each phase appends its ``SolverEntry`` rows here as one splat line per family; there are no import-time
decorator side effects (docs/dev/CODING_STANDARDS.md, docs/decisions/interfaces.md "Shape of
``cfdlab.registry.entries.ALL``").

Phase 03: ``FV1D_ROWS``, the 12 rows of ``cfdlab.fv.models.FV1D_MODELS`` in registry order, each with
``factory = functools.partial(make_model, C)`` and ``smoke_case = functools.partial(smoke_case, C)``.
"""

import functools

from cfdlab.compressible.cases import COMPRESSIBLE_ROWS
from cfdlab.core.interfaces import SolverEntry
from cfdlab.dem.cases import DEM_ROWS
from cfdlab.dem.cfd_dem.cases import CFD_DEM_ROWS
from cfdlab.dg.cases import DG_ROWS
from cfdlab.fsi.stepping import FSI_ROWS
from cfdlab.fv.cases import make_model, smoke_case
from cfdlab.fv.models import FV1D_MODELS
from cfdlab.incompressible.boussinesq import BOUSSINESQ_ROW
from cfdlab.incompressible.collocated import COLLOCATED_ROW
from cfdlab.incompressible.mac_model import MAC_ROW
from cfdlab.incompressible.vorticity import VORTICITY_ROW
from cfdlab.lbm.cases import LBM_ROWS
from cfdlab.rom.galerkin import ROM_ROW
from cfdlab.spectral.cases import SPECTRAL_ENTRIES
from cfdlab.sph.cases import SPH_ROWS
from cfdlab.sph.isph import ISPH_ROW
from cfdlab.sph.tvf import TVF_ROW
from cfdlab.turbulence.les.cases import LES_ROWS
from cfdlab.turbulence.rans.channel1d import CHANNEL_ROWS
from cfdlab.turbulence.rans.decay import DECAY_ROWS
from cfdlab.vortex.cases import VORTEX_ROWS

__all__ = ["ALL", "FV1D_ROWS"]

FV1D_ROWS: tuple[SolverEntry, ...] = tuple(
    SolverEntry(
        metadata=C.metadata,
        factory=functools.partial(make_model, C),
        smoke_case=functools.partial(smoke_case, C),
    )
    for C in FV1D_MODELS
)

ALL: tuple[SolverEntry, ...] = (
    # one splat line per family; later phases append (docs/decisions/interfaces.md)
    *FV1D_ROWS,
    COLLOCATED_ROW,
    *SPECTRAL_ENTRIES,
    MAC_ROW,
    VORTICITY_ROW,
    BOUSSINESQ_ROW,
    *DG_ROWS,
    *COMPRESSIBLE_ROWS,
    *LBM_ROWS,
    *SPH_ROWS,
    TVF_ROW,
    ISPH_ROW,
    *VORTEX_ROWS,
    ROM_ROW,
    *FSI_ROWS,
    *DECAY_ROWS,
    *CHANNEL_ROWS,
    *DEM_ROWS,
    *LES_ROWS,
    *CFD_DEM_ROWS,
)
