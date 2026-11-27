"""cfdlab.meshes.io: mesh to meshio-layout arrays and back, no file access (step 19c)."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import TypeCheckError

from cfdlab.meshes.io import from_arrays, to_arrays
from cfdlab.meshes.quad import QuadMesh, structured_quad_mesh
from cfdlab.meshes.simplex import SimplexMesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

CASES = [
    pytest.param(lambda: structured_simplex_mesh((3, 2), (0.0, -1.0), (3.0, 1.0)), "triangle", id="triangle"),
    pytest.param(lambda: structured_simplex_mesh((2, 2, 1), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0)), "tetra", id="tetra"),
    pytest.param(lambda: structured_quad_mesh((3, 2), (0.0, -1.0), (3.0, 1.0)), "quad", id="quad"),
    pytest.param(lambda: structured_quad_mesh((2, 2, 1), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0)), "hexahedron", id="hex"),
]


@pytest.mark.parametrize(("build", "cell_type"), CASES)
def test_to_arrays_layout(build, cell_type):
    """Meshio layout: points (n, ndim) and cells (m, n_vert) NumPy arrays plus the meshio cell_type name."""
    mesh = build()
    out = to_arrays(mesh)
    assert set(out) == {"points", "cells", "cell_type"}
    assert out["cell_type"] == cell_type
    assert isinstance(out["points"], np.ndarray)
    assert isinstance(out["cells"], np.ndarray)
    assert out["points"].shape == tuple(mesh.nodes.shape)
    assert out["cells"].shape == tuple(mesh.cells.shape)
    assert out["points"].dtype == np.dtype(mesh.nodes.dtype)


def test_to_arrays_hand_values():
    """One unit triangle: points and connectivity are returned verbatim (meshio layout)."""
    mesh = SimplexMesh(jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), jnp.array([[0, 1, 2]], dtype=jnp.int32))
    out = to_arrays(mesh)
    np.testing.assert_array_equal(out["points"], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_array_equal(out["cells"], [[0, 1, 2]])
    assert out["cell_type"] == "triangle"


@pytest.mark.parametrize(("build", "cell_type"), CASES)
def test_round_trip(build, cell_type):
    """from_arrays(to_arrays(m)) reproduces type, nodes, cells and the derived cell measure exactly."""
    mesh = build()
    back = from_arrays(to_arrays(mesh))
    assert type(back) is type(mesh)
    assert back.ndim == mesh.ndim
    np.testing.assert_array_equal(np.asarray(back.nodes), np.asarray(mesh.nodes))
    np.testing.assert_array_equal(np.asarray(back.cells), np.asarray(mesh.cells))
    np.testing.assert_array_equal(np.asarray(back.facet_cells), np.asarray(mesh.facet_cells))
    assert_array_roundoff(
        back.measure("cell"), mesh.measure("cell"), n_ops=1, dtype="float64", label=f"io_roundtrip_{cell_type}"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved(dtype):
    """Floating dtype of the points survives the round trip (float32 stays float32)."""
    mesh = structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))
    out = to_arrays(mesh)
    assert out["points"].dtype == np.dtype(dtype)
    assert from_arrays(out).nodes.dtype == dtype


def test_accepts_python_lists_and_other_int_dtypes():
    """from_arrays accepts array-likes and any integer cell dtype (a file reader may deliver int64)."""
    arrays = {
        "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        "cells": np.array([[0, 1, 2, 3]], dtype=np.int64),
        "cell_type": "quad",
    }
    mesh = from_arrays(arrays)
    assert isinstance(mesh, QuadMesh)
    assert_array_roundoff(mesh.measure("cell"), [1.0], n_ops=8, dtype="float64", label="io_unit_quad")


def test_no_retracing_of_jitted_consumer():
    """A mesh rebuilt by from_arrays has the same pytree structure, so a filter_jit consumer traces once."""
    mesh = structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    back = from_arrays(to_arrays(mesh))

    @eqx.debug.assert_max_traces(max_traces=1)
    def body(m):
        return jnp.sum(m.measure("cell"))

    total = eqx.filter_jit(body)

    assert_array_roundoff(total(mesh), total(back), n_ops=1, dtype="float64", label="io_same_trace")
    assert jax.tree_util.tree_structure(mesh) == jax.tree_util.tree_structure(back)


def test_invalid_input_raises():
    """Bad cell_type, missing keys, dimension mismatch, float cells raise ValueError; non-mesh is a type error."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    cells = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="cell_type"):
        from_arrays({"points": pts, "cells": cells, "cell_type": "wedge"})
    with pytest.raises(ValueError, match="cell_type"):
        from_arrays({"points": pts, "cells": cells, "cell_type": 3})
    with pytest.raises(ValueError, match="cells"):
        from_arrays({"points": pts, "cell_type": "triangle"})
    with pytest.raises(ValueError, match="dimension"):
        from_arrays({"points": pts, "cells": cells, "cell_type": "tetra"})
    with pytest.raises(ValueError, match="integer"):
        from_arrays({"points": pts, "cells": cells.astype(float), "cell_type": "triangle"})
    with pytest.raises(TypeCheckError):  # runtime type hook rejects a non-mesh before the body runs
        to_arrays(object())  # type: ignore[arg-type]  # why: deliberately wrong type


def test_to_arrays_non_mesh_value_error_without_type_hook():
    """Without the runtime type hook, a non-mesh argument raises ValueError naming its type."""
    with pytest.raises(ValueError, match="object"):
        inspect.unwrap(to_arrays)(object())


def test_to_arrays_traced_mesh_raises():
    """A mesh whose arrays are traced (built inside jit via tree_map) cannot be exported: ValueError."""
    mesh = structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))

    @jax.jit
    def f(nodes):
        traced = eqx.tree_at(lambda m: m.nodes, mesh, nodes)
        to_arrays(traced)
        return nodes

    with pytest.raises(ValueError, match="concrete"):
        f(mesh.nodes)


def test_from_arrays_cells_vertex_count_mismatch_raises():
    """Cells with the wrong vertex count for the cell_type raise ValueError naming the expected shape."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match=r"\(m, 3\)"):
        from_arrays({"points": pts, "cells": np.array([[0, 1, 2, 0]]), "cell_type": "triangle"})
