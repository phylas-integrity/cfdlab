"""Conversion between meshes and plain NumPy arrays in the meshio layout (step 19c).

Discretization: not applicable. A mesh is mapped to ``{"points", "cells", "cell_type"}`` where
``points`` is the ``(n_nodes, ndim)`` coordinate array, ``cells`` the ``(n_cells, n_vert)`` integer
connectivity and ``cell_type`` the meshio name (``triangle``, ``tetra``, ``quad``,
``hexahedron``). Vertex orders already follow the VTK convention used by meshio, so no
permutation is applied.

This module performs no file access and imports no file library: CODING_STANDARDS confines file
formats to benchmarks/, deploy/ and packages/cfdlab-foam, which read and write real files and
exchange these dicts with the library.

Design order: not applicable (data conversion only).

AD modes: not differentiable (NumPy outside ``jit``); gradients with respect to node positions use
the mesh classes directly.

Invariants: ``from_arrays(to_arrays(m))`` has the same type, nodes (bitwise), connectivity and
floating dtype as ``m``.

Limitations: only the four cell types above, one cell type per mesh; no cell or point data;
inputs must be concrete (calling ``to_arrays`` on a traced mesh raises ``ValueError``).

References
----------
- Schloemer, N. et al., meshio: I/O for mesh files, https://github.com/nschloe/meshio,
  doi:10.5281/zenodo.1173115.
- Schroeder, W., Martin, K., Lorensen, B. (2006). The Visualization Toolkit, 4th ed., Kitware
  (cell types and vertex ordering).
"""

from typing import Any

import jax.numpy as jnp
import numpy as np

from cfdlab.meshes.quad import QuadMesh
from cfdlab.meshes.simplex import SimplexMesh

__all__ = ["from_arrays", "to_arrays"]

_TYPE_BY_NDIM_SIMPLEX = {2: "triangle", 3: "tetra"}
_TYPE_BY_NDIM_QUAD = {2: "quad", 3: "hexahedron"}
# cell_type -> (mesh class, ndim)
_BUILD: dict[str, tuple[type[SimplexMesh] | type[QuadMesh], int]] = {
    "triangle": (SimplexMesh, 2),
    "tetra": (SimplexMesh, 3),
    "quad": (QuadMesh, 2),
    "hexahedron": (QuadMesh, 3),
}


def to_arrays(mesh: SimplexMesh | QuadMesh) -> dict[str, Any]:
    """Return ``{"points", "cells", "cell_type"}`` NumPy arrays for a mesh in the meshio layout.

    Parameters
    ----------
    mesh : SimplexMesh or QuadMesh
        Concrete (non-traced) mesh.

    Returns
    -------
    dict
        ``points`` of shape ``(n_nodes, ndim)`` (dtype of ``mesh.nodes``), ``cells`` of shape
        ``(n_cells, n_vert)`` (integer) and ``cell_type`` one of ``triangle``, ``tetra``, ``quad``,
        ``hexahedron``.

    Raises
    ------
    ValueError
        If ``mesh`` holds traced arrays. A non-mesh argument also raises ``ValueError`` from the body;
        under the runtime type hook (tests) ``jaxtyping.TypeCheckError`` fires first.

    Notes
    -----
    The arrays are copies; mutating them does not affect the mesh.

    References
    ----------
    - Schloemer, N. et al., meshio, doi:10.5281/zenodo.1173115.
    """
    if isinstance(mesh, SimplexMesh):
        cell_type = _TYPE_BY_NDIM_SIMPLEX[mesh.ndim]
    elif isinstance(mesh, QuadMesh):
        cell_type = _TYPE_BY_NDIM_QUAD[mesh.ndim]
    else:
        raise ValueError(f"mesh must be a SimplexMesh or QuadMesh, got {type(mesh).__name__}")
    try:
        points = np.array(mesh.nodes)
        cells = np.array(mesh.cells)
    except Exception as exc:  # why: tracer conversion errors have several JAX-internal types
        raise ValueError("to_arrays needs concrete arrays, not traced values") from exc
    return {"points": points, "cells": cells, "cell_type": cell_type}


def from_arrays(arrays: dict[str, Any]) -> SimplexMesh | QuadMesh:
    """Build a mesh from ``{"points", "cells", "cell_type"}`` arrays in the meshio layout.

    Parameters
    ----------
    arrays : dict
        ``points`` (array-like, ``(n_nodes, ndim)``, floating), ``cells`` (array-like,
        ``(n_cells, n_vert)``, integer) and ``cell_type`` in ``triangle``, ``tetra``, ``quad``,
        ``hexahedron``.

    Returns
    -------
    SimplexMesh or QuadMesh
        ``SimplexMesh`` for ``triangle`` and ``tetra``, ``QuadMesh`` for ``quad`` and
        ``hexahedron``. Floating dtype of ``points`` is kept; integer cells keep their dtype.

    Raises
    ------
    ValueError
        On missing keys, unknown ``cell_type``, non-integer ``cells``, or ``points``/``cells``
        shapes inconsistent with ``cell_type`` (dimension or vertex count).

    Notes
    -----
    Geometry validity (orientation, index range) is not checked here; call ``check_simplex_mesh`` or
    ``check_quad_mesh`` on the result.

    References
    ----------
    - Schloemer, N. et al., meshio, doi:10.5281/zenodo.1173115.
    """
    for key in ("points", "cells", "cell_type"):
        if key not in arrays:
            raise ValueError(f"arrays is missing the key {key!r} (need points, cells, cell_type)")
    cell_type = arrays["cell_type"]
    if not isinstance(cell_type, str) or cell_type not in _BUILD:
        raise ValueError(f"cell_type must be one of {sorted(_BUILD)}, got {cell_type!r}")
    cls, ndim = _BUILD[cell_type]
    points = np.asarray(arrays["points"])
    cells = np.asarray(arrays["cells"])
    if not np.issubdtype(cells.dtype, np.integer):
        raise ValueError(f"cells must have an integer dtype, got {cells.dtype}")
    if points.ndim != 2 or points.shape[1] != ndim:
        raise ValueError(
            f"points must have shape (n, {ndim}) for cell_type {cell_type!r}, got dimension {points.shape}"
        )
    n_vert = ndim + 1 if cls is SimplexMesh else 2**ndim
    if cells.ndim != 2 or cells.shape[1] != n_vert:
        raise ValueError(f"cells must have shape (m, {n_vert}) for cell_type {cell_type!r}, got {cells.shape}")
    if not np.issubdtype(points.dtype, np.floating):
        points = points.astype(np.result_type(points.dtype, np.float32))
    return cls(jnp.asarray(points), jnp.asarray(cells))
