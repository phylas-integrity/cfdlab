"""Simplex and quad meshes with static connectivity (Phase 1)."""

from cfdlab.meshes.io import from_arrays, to_arrays
from cfdlab.meshes.quad import QuadMesh, check_quad_mesh, structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import SimplexMesh, check_simplex_mesh, structured_simplex_mesh

__all__ = [
    "QuadMesh",
    "SimplexMesh",
    "check_quad_mesh",
    "check_simplex_mesh",
    "delaunay_box_mesh",
    "from_arrays",
    "red_refine",
    "structured_quad_mesh",
    "structured_simplex_mesh",
    "to_arrays",
]
