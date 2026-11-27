# Phase 07: finite elements, discontinuous Galerkin, Stokes

Contract for criteria P07-C01 to P07-C08 (`phase_gates.json`, phase `07`, depends on `02`) and KICKOFF_FULL.md
Appendix F row 07. Status: revision 3, awaiting CONTRACT-OK. Every criterion has `env = "cpu"`; there is no gpu
or openfoam criterion in this phase.

Revision 3 closes contract review 2 (2 gaps): the DG test wrapper moves to tests/verification/dg/conftest.py as a
fixture (section 15), and the Newton tolerances, stopping rule and assertions of
`test_solve_exact_linear_solution` are specified (section 9).

Revision 2 closes contract review 1 (10 gaps), after merging main (the 2026-11-23 generated-invariants runtime
ruling): (1) build order: step 10 depends on step 12, waves E and F reordered, step 24 uses a test-local model
wrapper (section 15); (2) runtime: the ruling replaces the 60 s file arithmetic, the 7.02 s figure is marked as
measured under load, step 25 measures idle against a same-session baseline (section 4); (3) `SparseDirect` stores
`values` as a field with `stop_gradient` inside `solve`, the batched transforms raise (measured, tested), and the
reasons for the wrapper are stated (section 3.6); (4) 2D DG Taylor, `r1` and checkpointed gradient measured, SUPG
Taylor measured (section 6); (5) `reference_abs`, `n_ops_hint` and floor margins for the C06 and C07 order and
drift tests, 2D DG errors listed (section 8); (6) C04 nodal exactness on the forward-error scale (measured ratios at
most 0.0018); (7) static float fields `float | int` with `float()` converters (section 2.2); (8) 40-digit residual
threshold `C_ROUNDOFF gamma_n` with `u = 1e-40`, SolKz measured (section 9); (9) Revenaugh and Parsons 1987 read
(eqs. 4 to 7, section 11); (10) C03 JAX runtime and the over-60 s rule, Phase 02 BCOO helper reuse, the `cfdlab.sem`
import in question 10, P2 vertex measure set to 0, `cond(V)` measured to p = 8 with an order cap.

## 1. Scope and summary

Phase 07 builds continuous Lagrange finite elements on triangles and quadrilaterals, a Taylor-Hood Stokes solver
for variable viscosity, SUPG/PSPG stabilization, and nodal discontinuous Galerkin (DG) in 1D and on triangles:

- `cfdlab.fem.quadrature`: Gauss-Legendre (1D, tensor quad) and conical-product Gauss-Jacobi (triangle) rules by
  Golub-Welsch, each with its exact polynomial degree;
- `cfdlab.fem.elements`: reference P1, P2 (triangle) and Q1, Q2 (quadrilateral) Lagrange elements;
- `cfdlab.fem.dofmap`, `cfdlab.fem.space`: global numbering on a Phase 01 `SimplexMesh` or `QuadMesh` and
  `FunctionSpace` (implements `AbstractMesh`: `nodes` are dof coordinates, `cells` the cell-to-dof map, as Phase
  06 `SEMMesh`);
- `cfdlab.fem.forms`: matrix-free element kernels (gather, quadrature, scatter-add), element matrices, BCOO export
  and the static CSR pattern used by the sparse direct solver;
- `cfdlab.fem.constraints`, `cfdlab.fem.nitsche`: strong constraints by elimination (Dirichlet values, the pinned
  pressure dof) and the symmetric Nitsche weak Dirichlet condition (`AbstractBoundaryCondition`, kind `"weak"`);
- `cfdlab.fem.poisson`, `cfdlab.fem.supg`: Poisson / diffusion and SUPG advection-diffusion problems;
- `cfdlab.fem.stokes`: Taylor-Hood P2-P1 variable-viscosity Stokes, PSPG equal-order P1-P1 Stokes and the
  discrete inf-sup eigenvalue diagnostic; `cfdlab.fem.navier_stokes`: the SUPG/PSPG steady Navier-Stokes
  residual;
- `cfdlab.linalg.sparse_direct`: `SparseDirect`, an `AbstractLinearSolver` on a static CSR pattern, wrapping
  `jax.experimental.sparse.linalg.spsolve` in `jax.lax.custom_linear_solve` (implicit AD);
- `cfdlab.meshes.refine`: red (1 to 4) refinement of triangle meshes and the seeded Delaunay box mesh used as
  the unstructured family;
- `cfdlab.verification.exact.stokes`: the SolCx and SolKz exact solutions, derived in code (mpmath, 40 digits);
- `cfdlab.dg`: 1D nodal DG on GLL nodes (reuses `cfdlab.sem.gll`), nodal DG on triangles (orthonormal Dubiner
  basis, warp and blend nodes), a central flux, the TVB minmod limiter, a stage-limited SSPRK3 stepper, five
  final DG models and their registry rows.

Decisions that shape everything else:

1. Assembly is matrix-free by default: `AbstractForm.apply` gathers element dofs, evaluates the bilinear form at
   quadrature points and scatter-adds (`.at[].add`). Element matrices are the exact Jacobian of the element action
   (`jax.jacfwd` of a linear map), BCOO export stacks them with static `nse = n_cells n_loc^2` (duplicates summed),
   and the free-free CSR pattern is computed once in NumPy from the dof map. Measured: matrix-free equals assembled
   at 0.0084 (P1) and 0.0038 (P2) of the round-off tolerance (section 10, item 3).
2. Linear solves go through an injected `AbstractLinearSolver`. FEM systems use the new `SparseDirect`: the operator
   is applied matrix-free (`op.mv`), and the factorization is `spsolve` (SciPy SuperLU on CPU, cuSolver QR on GPU)
   on the values of the static pattern, called only inside `custom_linear_solve` (forward solve and transpose
   solve). Gradients flow through `op.mv`, so derivatives with respect to the load, the coefficients and the node
   coordinates are exact. Measured: `|jvp - vjp|` at most 2.2e-19 and Taylor slopes p1 = 2.000 for P1 and P2
   Poisson with respect to load, conductivity and node coordinates, and for a nonsymmetric operator through the
   transposed pattern (section 6). Phase 02's `DenseLU` and Krylov solvers remain valid injections.
3. Free-slip and no-slip conditions and the pressure gauge are strong constraints eliminated from the system; the
   pressure gauge pins one pressure dof and the mean is subtracted afterwards. Measured: pinning gives the same
   errors as a bordered zero-mean system to the printed digits and solves the N = 48 SolKz system in 2.87 s instead
   of 38.5 s (the bordered dense row ruins the sparse LU fill).
4. SolCx and SolKz exact solutions are derived, not tabulated (human standing rule 1): single-mode forcing
   separates the problem into a fourth-order ODE in the direction of viscosity variation, solved in closed form
   (section 3.11). The registry key `zhong1996_solcx` is split into two leaves, both `method = "derived"`
   (section 11). Measured: the derived fields satisfy momentum to 1e-10 (central differences, h = 1e-5) and the
   free-slip conditions to 1e-42; at 40 digits the momentum residual is at most 6.9e-41 (section 9).
5. Expected SolCx orders follow from its pressure jump: with continuous P1 pressure the L2 pressure error is
   O(h^{1/2}) (a jump approximated by continuous functions) while velocity converges at 3 (L2) and 2 (H1) on a
   mesh aligned with the viscosity jump. Measured: 3.008, 1.996, 0.505 over N = 16, 32, 64. SolKz is smooth:
   2.959, 1.977, 2.005 over N = 24, 32, 48, 64.
6. SUPG is oscillation-free in the classical sense only for P1 with the optimal `tau` (Christie et al. 1976):
   on a 1D-reducible problem the solution is nodally exact (measured error at most 4.33e-15 for Peclet numbers 1.6
   to 3.1e6), and Galerkin undershoots by up to -2.32. P2 SUPG with the same `tau` overshoots by 0.455 and is
   claimed consistent only (open question 4).
7. DG is a method-of-lines model family registered in `cfdlab.registry` (five rows, section 4); the 1D rows reuse
   Phase 03's conservation laws (`cfdlab.fv.laws`) and numerical fluxes (`cfdlab.fv.riemann.fluxes`: `Rusanov`,
   which is the upwind flux for linear advection, and `HLLC`). FEM problems are steady solvers without a
   time-dependent model and get no registry row (Phase 06 precedent).
8. No core interface change and no new dependency (`scipy`, `sympy` and `mpmath` are already locked;
   `jax.experimental.sparse.linalg.spsolve` ships with the pinned jax 0.12.0.1).
9. Phase 7F (fluid-structure interaction) is designed for but not built: section 13 lists what its contract can
   reuse (node coordinates as a differentiable leaf, residual forms with `jax.jacfwd` tangents, reaction-force
   recovery at constrained dofs, `SparseDirect` with implicit adjoints) and what it must add.

## 2. Conventions

### 2.1 Inherited (docs/design/phase-01.md, phase-02.md and phase-06.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as a `ClassVar`; no
`from __future__ import annotations` in modules that implement abstract classes; static floats coerced with
`float()`; `eqx.tree_at` for updates; dtype-generic library code; `eqx.filter_jit` only at public API boundaries;
module docstrings state discretization, design order, AD modes, invariants and limitations; in-library imports use
full module paths; workers never edit package `__init__.py`, NOTICE, docs/api/index.md or PROGRESS.md. States are
PyTrees of arrays. ValueError policy: value-range checks only, one `test_invalid_config_raises` case per rule,
`pytest.raises(ValueError, match=<field>)`. Setup-time NumPy in float64 (quadrature, reference matrices, dof maps,
sparsity patterns, DG connectivity) cast with `jnp.asarray` to the default float, as Phase 06 does. Literal-typed
static options are rejected by the beartype hook before `__check_init__` (Phase 03 amendment 8), so no ValueError
test exists for them.

### 2.2 New in Phase 07

- Dimensions. FEM and DG are 2D (triangles, quadrilaterals) plus 1D DG. 3D elements (tetrahedra, hexahedra) are
  out of scope and raise ValueError (the Phase 01 meshes support 3D; `# PHASE2:` tags mark the extension points).
- Reference cells. Triangle `T = {(xi, eta): xi, eta >= 0, xi + eta <= 1}` with vertices `(0,0), (1,0), (0,1)`;
  quadrilateral `Q = [-1, 1]^2` with Phase 01 vertex order (counterclockwise, VTK). DG triangles use the
  Hesthaven-Warburton reference `(-1,-1), (1,-1), (-1,1)` internally (`r = 2 xi - 1`, `s = 2 eta - 1`).
- Local dof order. P1: vertices 0, 1, 2. P2: vertices, then edge midpoints of local edges (0,1), (1,2), (2,0).
  Q1: vertices 0..3. Q2: vertices, edge midpoints of (0,1), (1,2), (2,3), (3,0), then the centre. Global numbering:
  mesh vertices first (Phase 01 node ids), then unique edges in `numpy.unique` order of their sorted vertex pairs,
  then cells (Q2 centres).
- Geometry map. Affine (triangles) or bilinear (quadrilaterals) through the P1/Q1 shape functions at quadrature
  points; P2 and Q2 are subparametric (straight edges). `x_q`, `J_q`, `det J_q`, `J_q^{-1}` and physical basis
  gradients are recomputed from `mesh.nodes` inside every traced call, so node coordinates are a differentiable
  leaf (shape derivatives, needed by Phase 7F).
- Default quadrature per form. Triangles: conical rule with `n = p + 2` points per direction (exact to degree
  `2p + 3`); quadrilaterals: tensor Gauss with `n = p + 2`. Error norms: `n = p + 3`.
- Vector fields. A vector field of `d` components is stored as `(n_dofs, d)`; flat vectors interleave components,
  index `d a + i` (dof `a`, component `i`). Mixed systems order unknowns velocity then pressure.
- Constraints. A constrained dof is eliminated: the system is restricted to the free dofs `F`, the load becomes
  `b_F - A_FC g_C`. Free slip on a box constrains the normal component (`u_x` on `x = const` walls, `u_y` on
  `y = const` walls; corners both); no slip constrains both. The pressure gauge constrains pressure dof 0 to 0 and
  the returned pressure has zero mean (`p - (int p) / |Omega|`).
- Norms. `||e||_L2^2 = sum_K sum_q w_q det J_q e(x_q)^2`, `|e|_H1^2` the same with `|grad e|^2` per element.
  `h = 1/N` for structured meshes, `h = max edge length` for the unstructured family.
- Static float configuration (bounds, `M`, `gamma`, `delta`, `nu`, `kappa`, `theta`, `beta`, `eta_ratio`,
  `contrast`, `x_jump` and similar) is annotated `float | int`, because the beartype hook rejects an `int` for a
  `float` annotation (lessons of Phases 03 and 06), and coerced with `float()`: `eqx.field(static=True,
  converter=float)` for scalars, `converter=_floats` (`tuple(float(v) for v in t)`) for tuples, and `float(x)` on
  entry for function arguments. Each unit file has a `test_int_config_accepted` case (an `int` stored as `float`).
- Round-off scale rule (all phases since 03): a round-off assertion's `scale` is the summed magnitude of the terms
  that cancel (for a residual `A u - b` at a free dof: `(|A| |u| + |b|)_i`); for a forward error of a solve:
  `||A_FF^{-1}||_inf max_i (|A||u| + |b|)_i`. `n_ops` is stated per assertion.
- ValueError rules (each one case of `test_invalid_config_raises` in the module's unit file):

  | Object | ValueError rules |
  | --- | --- |
  | `gauss_legendre`, `triangle_rule`, `quadrilateral_rule`, `gauss_jacobi` | `n < 1`; `alpha <= -1` or `beta <= -1` |
  | `LagrangeElement` | `degree` not in (1, 2) |
  | `DofMap` | mesh `ndim != 2`; cell type and element mismatch (`SimplexMesh` with a quadrilateral element and vice versa) |
  | `FunctionSpace` | `components < 1`; `quadrature_n < 1` |
  | `MassForm`, `DiffusionForm` | space with `components != 1` for `DiffusionForm` (vector diffusion uses `ViscousForm`) |
  | `DirichletConstraint` | dof index out of range; duplicate dofs; `values` shape differs from `dofs` |
  | `NitscheDirichlet` | `gamma <= 0` |
  | `PoissonProblem` | `components != 1` |
  | `AdvectionDiffusionSUPG` | `kappa <= 0`; element degree not 1 or 2 on triangles (quadrilateral SUPG raises: `# PHASE2:`) |
  | `TaylorHoodStokes` | velocity degree not 2 or pressure degree not 1 (or the same mesh not shared) |
  | `PSPGStokes` | velocity or pressure degree not 1; `delta <= 0` |
  | `discrete_inf_sup` | `n_eigs < 2` |
  | `SparsePattern` | `free` not sorted and unique; index out of range |
  | `red_refine`, `delaunay_box_mesh` | non-triangle mesh; `n_boundary < 1`; `n_interior < 0` |
  | `solcx_solution`, `solkz_solution` | `eta_ratio <= 0`; `contrast <= 0`; `x_jump` not in (0, 1) |
  | `ReferenceInterval`, `ReferenceTriangle` | `order < 1`; triangle `order > 8` (`cond(V)` measured to p = 8) |
  | `DGMesh1D` | `elements < 2`; `upper <= lower` |
  | `DGTriangleMesh` | `shape` entries `< 1`; `upper <= lower` |
  | `TVBLimiter` | `M < 0` |
  | DG final models | flux or law not the row's (Phase 03 decision (iii) pattern) |

## 3. Modules and typed public signatures

Python blocks are signatures only (`...` bodies). Every final class names the abstract class it implements;
classes marked "plain" implement none.

### 3.1 `fem/quadrature.py`

```python
class QuadratureRule(eqx.Module):  # final, plain
    points: Float[Array, "q dim"]
    weights: Float[Array, " q"]
    degree: int = eqx.field(
        static=True
    )  # exact for every polynomial of total (triangle) or per-variable (quad) degree <= degree


def gauss_jacobi(
    n: int, alpha: float | int = 0.0, beta: float | int = 0.0
) -> tuple[Float[Array, " n"], Float[Array, " n"]]: ...
def gauss_legendre(n: int) -> QuadratureRule: ...  # [-1, 1], degree 2n - 1
def triangle_rule(n: int) -> QuadratureRule: ...  # n^2 points, degree 2n - 1
def quadrilateral_rule(n: int) -> QuadratureRule: ...  # tensor of gauss_legendre(n), degree 2n - 1 per variable
```

Golub and Welsch (1969): the symmetric Jacobi matrix of the monic Jacobi recurrence, diagonal
`(b^2 - a^2) / ((2k + a + b)(2k + a + b + 2))` (`k >= 1`) and `(b - a)/(a + b + 2)` (`k = 0`), off-diagonal
`sqrt(4k (k + a)(k + b)(k + a + b) / ((2k + a + b)^2 (2k + a + b + 1)(2k + a + b - 1)))`; nodes are its
eigenvalues (`numpy.linalg.eigh`, float64), weights `mu_0 v_{0j}^2` with
`mu_0 = 2^{a+b+1} Gamma(a+1) Gamma(b+1) / Gamma(a+b+2)`. Triangle (conical product, Stroud; Duffy 1982 collapse):
`xi = u`, `eta = v (1 - u)` with `u` from `gauss_jacobi(n, 1, 0)` mapped to `[0, 1]` (weights divided by 4)
and `v` from `gauss_legendre(n)` mapped to `[0, 1]` (weights divided by 2). The integrand of a degree-`d`
polynomial is a polynomial of degree at most `d` in `u` and in `v`, so the rule is exact to `2n - 1`; for `eta^{2n}`
the `v`-factor `v^{2n}` is not integrated exactly, so degree `2n` fails (section 8, P07-C01). Rules are computed in
NumPy at construction and cast with `jnp.asarray`.

### 3.2 `fem/elements.py`

```python
class LagrangeElement(eqx.Module):  # final, plain
    cell: Literal["triangle", "quadrilateral"] = eqx.field(static=True)
    degree: int = eqx.field(static=True)  # 1 or 2

    def n_local(self) -> int: ...  # 3, 6, 4, 9
    def nodes(self) -> Float[Array, "n_loc 2"]: ...  # reference nodes in the local order of section 2.2
    def basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc"]: ...
    def grad_basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc 2"]: ...
    def hessian_basis(self, xi: Float[Array, "q 2"]) -> Float[Array, "q n_loc 2 2"]: ...  # used by SUPG (P2)
```

Triangle bases in barycentric `lambda_0 = 1 - xi - eta`, `lambda_1 = xi`, `lambda_2 = eta`: P1 `lambda_i`; P2
vertex `lambda_i (2 lambda_i - 1)`, edge `(i, j)` `4 lambda_i lambda_j`. Quadrilateral bases are tensor products of
the 1D Lagrange polynomials on `{-1, 1}` (Q1) and `{-1, 0, 1}` (Q2) (Hughes 2000, ch. 3). All are closed-form `jnp`
polynomials (differentiable, dtype of `xi`).

### 3.3 `fem/dofmap.py`

```python
class DofMap(eqx.Module):  # final, plain
    cell_dofs: Int[Array, "n_cells n_loc"]
    dof_coordinates: Float[Array, "n_dofs 2"]
    boundary_dofs: Int[Array, " n_bnd"]  # sorted; dofs on boundary facets (vertices and edge midpoints)
    n_dofs: int = eqx.field(static=True)

    def __init__(self, mesh: SimplexMesh | QuadMesh, element: LagrangeElement) -> None: ...
    def boundary_facets(
        self,
    ) -> tuple[Int[Array, " n_bf"], Int[Array, " n_bf"]]: ...  # (cell, local facet) of each boundary facet
```

Built in NumPy from `mesh.facets`, `mesh.cell_facets` and `mesh.facet_cells` (Phase 01, concrete arrays; inside
`jit` the map is closed over, as `cfdlab.bc.weak.boundary_node_indices` does). The vertex subset of
`boundary_dofs` equals `cfdlab.bc.weak.boundary_node_indices(mesh)` (unit test, exact). P2 edge dofs: local edge
`(0,1)`, `(1,2)`, `(2,0)` is the facet opposite local vertex 2, 0, 1, so its global id is
`n_vertices + mesh.cell_facets[c, [2, 0, 1]]`. Q2: facet `k` of `QuadMesh` is edge `(k, k+1)`.

### 3.4 `fem/space.py`

```python
class FunctionSpace(AbstractMesh):  # final
    nodes: Float[Array, "n_dofs ndim"]  # dof coordinates
    cells: Int[Array, "n_cells n_vert"]  # cell_dofs, n_vert = n_loc
    mesh: SimplexMesh | QuadMesh
    element: LagrangeElement
    dofmap: DofMap
    rule: QuadratureRule
    components: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)  # 2

    def __init__(
        self, mesh: SimplexMesh | QuadMesh, degree: int, *, components: int = 1, quadrature_n: int | None = None
    ) -> None: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "dof" or "node": dof coordinates
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # "dof": int phi_a (consistent-mass row sums)
    def geometry(self) -> ElementGeometry: ...  # traced: x_q, det J_q, physical grads, from self.mesh.nodes
    def interpolate(self, fn: Callable[[Float[Array, "*pts 2"]], Float[Array, "*pts"]]) -> Float[Array, " n"]: ...
    def evaluate(
        self, u: Float[Array, " n"]
    ) -> tuple[Float[Array, "n_cells q *c"], Float[Array, "n_cells q *c 2"]]: ...
    def error_norms(
        self, u: Float[Array, " n"], exact: Callable[..., Any], grad_exact: Callable[..., Any]
    ) -> tuple[Scalar, Scalar]: ...  # (L2, H1 seminorm), quadrature n = degree + 3


class ElementGeometry(eqx.Module):  # final, plain
    x: Float[Array, "n_cells q 2"]
    weights: Float[Array, "n_cells q"]  # w_q det J_q
    grads: Float[Array, "n_cells q n_loc 2"]  # physical basis gradients
    values: Float[Array, "q n_loc"]
```

`measure("dof")` sums to the area. The exact P2 triangle vertex entries are 0 (`int lambda_i (2 lambda_i - 1) =
0`), but the assembled row sums are round-off of either sign (measured -6.5e-19 to 1.8e-18 on the 6 x 5, 200-cell
unstructured and 32 x 32 meshes, edge entries at least 1.6e-4), so `measure("dof")` sets the P2 triangle vertex
entries to exactly 0.0 (their exact value) and keeps the assembled sums elsewhere; this satisfies the
non-negativity of `AbstractDomain.measure` (unit test: all entries `>= 0`, vertex entries `== 0`, sum equals the
area at round-off). A `Field` on a FEM space is
`Field(data=(n_dofs, ncomp), domain=space, location="dof")`.

### 3.5 `fem/forms.py`

```python
class AbstractForm(eqx.Module):  # abstract
    """Bilinear form a(u, v) on trial space `trial` and test space `test`, applied matrix-free."""

    trial: AbstractVar[FunctionSpace]
    test: AbstractVar[FunctionSpace]

    @abc.abstractmethod
    def element_apply(
        self, ue: Float[Array, "n_cells m_trial"], params: Params
    ) -> Float[Array, "n_cells m_test"]: ...  # local action, linear in ue

    # concrete, shared (final classes never override them)
    def apply(self, u: Float[Array, " n_trial"], params: Params) -> Float[Array, " n_test"]: ...  # gather, element_apply, scatter-add
    def element_matrices(self, params: Params) -> Float[Array, "n_cells m_test m_trial"]: ...  # jax.jacfwd of element_apply
    def to_bcoo(self, params: Params) -> jsparse.BCOO: ...  # static nse = n_cells m_test m_trial, duplicates summed by BCOO
    def pattern(self, free_test: Int[Array, " nf"], free_trial: Int[Array, " nf2"]) -> SparsePattern: ...  # NumPy, static


class MassForm(AbstractForm):  # final; int c(x) u v, c = params["c"](x) or 1
class DiffusionForm(AbstractForm):  # final; int kappa(x) grad u . grad v, kappa = params["kappa"](x) or 1
class ViscousForm(AbstractForm):  # final; vector space, int 2 eta(x) eps(u) : eps(v), eta = params["eta"](x)
class DivergenceForm(AbstractForm):  # final; trial vector P2 (or P1), test scalar P1: -int q div u
class LoadForm(eqx.Module):  # final, plain; b_a = int f(x) . phi_a, f = params["f"](x)
```

Element actions (`G` physical gradients, `w` weights of `ElementGeometry`): diffusion
`y_a = sum_q w_q kappa_q G_qa . (sum_b G_qb u_b)`; viscous `A[(a,i),(b,j)] = sum_q w_q eta_q (delta_ij
G_qa . G_qb + G_qaj G_qbi)` (the `2 eps : eps` form, whose natural condition is zero traction, so free slip
is "normal component constrained, tangential traction natural"); divergence `B[c,(b,j)] = -sum_q w_q psi_qc G_qbj`.
Coefficients are callables of the quadrature coordinates in `params` (traced, differentiable), so piecewise and
exponential viscosities need no special code; a viscosity jump on an element edge (SolCx with `N` even) is
integrated exactly by element.

### 3.6 `fem/constraints.py` and `linalg/sparse_direct.py`

```python
class DirichletConstraint(eqx.Module):  # final, plain
    dofs: Int[Array, " nc"]  # flat (interleaved) indices
    n: int = eqx.field(static=True)

    def free(self) -> Int[Array, " nf"]: ...
    def restrict(
        self, op: Callable[[Float[Array, " n"]], Float[Array, " n"]], values: Float[Array, " nc"]
    ) -> tuple[
        lx.FunctionLinearOperator, Callable[[Float[Array, " n"]], Float[Array, " nf"]]
    ]: ...  # (A_FF as an operator, b -> b_F - A_FC g)
    def extend(self, u_free: Float[Array, " nf"], values: Float[Array, " nc"]) -> Float[Array, " n"]: ...
    def reaction(
        self, op: Callable[..., Any], u: Float[Array, " n"], b: Float[Array, " n"]
    ) -> Float[Array, " nc"]: ...  # (A u - b)_C


def free_slip_dofs(
    space: FunctionSpace, lower: tuple[float | int, float | int], upper: tuple[float | int, float | int]
) -> Int[Array, " nc"]: ...
def no_slip_dofs(space: FunctionSpace) -> Int[Array, " nc"]: ...


class SparsePattern(eqx.Module):  # final, plain (linalg/sparse_direct.py)
    keep: Int[Array, " nk"]  # entries of the stacked element matrices that land in the free-free block
    segment: Int[Array, " nk"]  # their CSR slot
    indices: Int[Array, " nnz"]
    indptr: Int[Array, " nf1"]
    transpose_perm: Int[Array, " nnz"]  # CSR of A^T from the same values
    transpose_indices: Int[Array, " nnz"]
    transpose_indptr: Int[Array, " nf1"]
    nnz: int = eqx.field(static=True)
    symmetric: bool = eqx.field(static=True)

    def values(self, element_matrices: Float[Array, "n_cells m m2"]) -> Float[Array, " nnz"]: ...  # segment_sum


class SparseDirect(AbstractLinearSolver):  # final
    pattern: SparsePattern
    values: Float[Array, " nnz"]  # CSR values of the operator in pattern order (a field, not a closure)

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...
```

`SparseDirect.solve` returns `jax.lax.custom_linear_solve(op.mv, b, solve=s, transpose_solve=t,
symmetric=pattern.symmetric)` with `s(_, r) = spsolve(v, indices, indptr, r, tol=0)`, `v =
jax.lax.stop_gradient(self.values)` applied inside `solve`, and `t` the same on the transposed CSR
(`v[transpose_perm]`, `transpose_indices`, `transpose_indptr`, precomputed in NumPy). Reasons for the wrapper
rather than calling `spsolve` directly: (a) the operator is matrix-free, so derivatives must flow through
`op.mv` (the form's traced dependence on coefficients and node coordinates) by the implicit function theorem,
like Phase 02's Krylov wrappers, and never through the factorization; the stored `values` only select the
factorization; (b) the transpose solve uses the precomputed transposed pattern instead of `spsolve`'s own
transpose rule, which re-sorts the CSR at every call and exists only with respect to the right-hand side.
`residual_norm = max |op x - b|` under `stop_gradient`, `num_steps = 0`, `converged = isfinite(residual_norm)`.
The FEM problem classes build the solver from their own forms (`problem.sparse_direct(params)` fills `values`
from `pattern.values(form.element_matrices(params))`); any other `AbstractLinearSolver` (Phase 02 `DenseLU`,
`CG`, `GMRES`) is accepted in its place. Constrained-dof scatters inside `op.mv` use
`.at[free].set(v, unique_indices=True)`: measured, without `unique_indices` the nonsymmetric transpose fails
("scatter transpose is only implemented where unique_indices=True").

Limitations (stated in the docstring and tested): `spsolve` has no batching rule, so `jax.vmap`, `jax.jacfwd`,
`jax.jacrev` and `jax.hessian` of anything containing a `SparseDirect` solve raise `NotImplementedError`
("Batching rule for 'spsolve' not implemented", measured for all four); `jax.jvp`, `jax.vjp` and `jax.grad` of a
scalar work. `test_sparse_direct.py::test_batched_transforms_raise[transform]` asserts the four raises. CPU calls
SciPy SuperLU through a host callback, and the API is `jax.experimental` (pinned with jax 0.12.0.1; open
question 7).

Phase 02's `cfdlab.linalg.sparse` helpers: `bcoo_operator` is reused (test_assembly.py wraps the exported BCOO
as a lineax operator for the matrix-free comparison); `to_bcoo` is not, because it materializes a dense
`m x n` matrix (`O(n^2)` memory); `probe_bcoo` is not, because the values are known exactly from the element
matrices, so probing by colored matvecs would only add `n_colors` matvecs and a coloring step.

### 3.7 `fem/nitsche.py`

```python
class NitscheDirichlet(AbstractBoundaryCondition):  # final, kind "weak"
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "weak"
    value: BoundaryData = eqx.field(static=True)  # Phase 01 type from cfdlab.bc.ghost, g(x_b, t, params)
    gamma: float | int = eqx.field(static=True, converter=float)  # penalty constant, > 0
    kappa: float | int = eqx.field(static=True, default=1.0, converter=float)

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...  # raises NotImplementedError
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]: ...  # length n_dofs
    def bilinear(self, space: FunctionSpace) -> AbstractForm: ...  # the u-dependent part, for assembly
```

Symmetric Nitsche (Nitsche 1971) for `-div(kappa grad u) = f`, `u = g` on the boundary, on every boundary facet
`e` with outward unit normal `n` and length `h_e`, Gauss rule of `p + 2` points on the facet:
`R_a(u) = sum_e int_e [ -kappa (dn u) phi_a - kappa (dn phi_a)(u - g) + gamma kappa p^2 / h_e (u - g) phi_a ]`.
`f` is a `Field` on a `FunctionSpace` at `"dof"`; the residual is added to the Galerkin residual. Phase 01's
`PenaltyDirichlet` (nodal SAT) is unchanged; Nitsche is the consistent finite-element form its docstring
announces. Measured with `gamma = 10`: consistent at round-off and optimal orders (section 8, P07-C03).

### 3.8 `fem/poisson.py` and `fem/supg.py`

```python
class PoissonProblem(eqx.Module):  # final, plain; -div(kappa grad u) = f
    space: FunctionSpace
    boundary: Literal["dirichlet", "nitsche"] = eqx.field(static=True, default="dirichlet")
    gamma: float | int = eqx.field(static=True, default=10.0, converter=float)

    def residual(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]: ...
    def operator(
        self, params: Params
    ) -> lx.FunctionLinearOperator: ...  # free-free block, symmetric_tag, positive_semidefinite_tag
    def sparse_direct(self, params: Params) -> SparseDirect: ...
    def solve(self, params: Params, solver: AbstractLinearSolver) -> Float[Array, " n"]: ...


class AdvectionDiffusionSUPG(eqx.Module):  # final, plain; -kappa Lap u + beta . grad u = f
    space: FunctionSpace  # triangles, P1 or P2
    kappa: float | int = eqx.field(static=True, converter=float)
    stabilized: bool = eqx.field(static=True, default=True)

    def tau(self, params: Params) -> Float[Array, " n_cells"]: ...
    def residual(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]: ...
    def operator(self, params: Params) -> lx.FunctionLinearOperator: ...
    def sparse_direct(self, params: Params) -> SparseDirect: ...  # nonsymmetric pattern
    def solve(self, params: Params, solver: AbstractLinearSolver) -> Float[Array, " n"]: ...
```

`params` holds the callables `"kappa"`, `"f"`, `"g"` (Dirichlet data) for Poisson and `"beta"`, `"f"`, `"g"` for
SUPG. SUPG (Brooks and Hughes 1982): `a(u, v) + sum_K tau_K (beta . grad v, beta . grad u - kappa Lap u)_K =
(f, v) + sum_K tau_K (beta . grad v, f)_K`, with `Lap u` from `hessian_basis` (zero for P1).
`tau_K = h_K / (2 |beta|_K p) (coth Pe_K - 1/Pe_K)`, `Pe_K = |beta|_K h_K / (2 kappa p)`, `|beta|_K` the mean of
`|beta(x_q)|` and `h_K` the mean over quadrature points of the element length in the flow direction
`2 |beta| / sum_a |beta . grad phi_a|` (Tezduyar and Park 1986). `coth Pe - 1/Pe` is evaluated as
`1/tanh(Pe) - 1/Pe` for `Pe > 1e-3` and `Pe/3` below (series; no cancellation). `stabilized = False` is plain
Galerkin (the negative control of P07-C04).

### 3.9 `fem/stokes.py` and `fem/navier_stokes.py`

```python
class StokesSolution(eqx.Module):  # final, plain
    velocity: Float[Array, "n_u 2"]
    pressure: Float[Array, " n_p"]  # zero mean
    solve: LinearSolution


class TaylorHoodStokes(eqx.Module):  # final, plain; -div(2 eta eps(u)) + grad p = f, div u = 0
    velocity: FunctionSpace  # P2, components = 2
    pressure: FunctionSpace  # P1 on the same mesh
    walls: Literal["free_slip", "no_slip"] = eqx.field(static=True)
    lower: tuple[float | int, float | int] = eqx.field(static=True, default=(0.0, 0.0), converter=_floats)
    upper: tuple[float | int, float | int] = eqx.field(static=True, default=(1.0, 1.0), converter=_floats)

    def blocks(self, params: Params) -> tuple[AbstractForm, AbstractForm]: ...  # (ViscousForm, DivergenceForm)
    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]: ...
    def operator(self, params: Params) -> lx.FunctionLinearOperator: ...  # constrained saddle block, symmetric_tag
    def sparse_direct(self, params: Params) -> SparseDirect: ...
    def solve(self, params: Params, solver: AbstractLinearSolver) -> StokesSolution: ...
    def error_norms(
        self, sol: StokesSolution, exact: Callable[..., Any]
    ) -> tuple[Scalar, Scalar, Scalar]: ...  # (u L2, u H1, p L2), means removed


class PSPGStokes(eqx.Module):  # final, plain; equal-order P1-P1 with -sum_K tau_K (grad q, grad p - f)_K
    velocity: FunctionSpace
    pressure: FunctionSpace
    delta: float | int = eqx.field(static=True, default=1 / 3, converter=float)  # tau_K = delta h_K^2 / nu
    walls: Literal["free_slip", "no_slip"] = eqx.field(static=True, default="no_slip")
    # same methods as TaylorHoodStokes


def discrete_inf_sup(
    a: Float[Array, "nu nu"] | Any, b: Float[Array, "np nu"] | Any, m_p: Float[Array, "np np"] | Any, *, n_eigs: int = 4
) -> tuple[
    np.ndarray, int
]: ...  # forward only: generalized eigenvalues of B A^-1 B^T q = lam M_p q, and the zero count


class StabilizedNavierStokes(eqx.Module):  # final, plain; SUPG/PSPG residual, P1-P1
    velocity: FunctionSpace
    pressure: FunctionSpace
    nu: float | int = eqx.field(static=True, converter=float)

    def tau(self, u: Float[Array, " n_u2"]) -> Float[Array, " n_cells"]: ...
    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]: ...
    def solve(
        self, params: Params, nonlinear: AbstractNonlinearSolver, linear: AbstractLinearSolver
    ) -> StokesSolution: ...
```

`discrete_inf_sup` is a forward-only float64 NumPy/SciPy diagnostic (Malkus 1981; Chapelle and Bathe 1993):
`A` is the vector-Laplacian block (`ViscousForm` replaced by the gradient inner product, unit viscosity) on the
free velocity dofs, `B` the divergence block, `M_p` the pressure mass; `S = B A^{-1} B^T` by `splu`; the
eigenvalues of `(S + S^T)/2` against `M_p` by `scipy.linalg.eigh`. Zero eigenvalues (count) are the pressure
modes `q` with `b(v, q) = 0` for every admissible `v`; `beta_h = sqrt(lambda_min^+)` is the inf-sup constant.
Inputs are BCOO or dense; the function converts to SciPy and returns NumPy (never traced; the eigen solve is not
differentiated, as Phase 06's Orr-Sommerfeld).

PSPG (Hughes, Franca and Balestra 1986), P1-P1, `nu = 1`: the pressure block becomes
`-C`, `C_cd = sum_K tau_K int_K grad psi_c . grad psi_d`, load `-sum_K tau_K int_K grad psi_c . f` (`Lap u_h = 0`
for P1), `tau_K = delta h_K^2`, `h_K = sqrt(2 |K|)`. `StabilizedNavierStokes` (Tezduyar 1991): momentum
`nu (grad u, grad v) + (u . grad u - f, v) - (p, div v) + sum_K tau_K (u . grad v, r_m)_K`, continuity
`(div u, q) + sum_K tau_K (grad q, r_m)_K` with the strong residual `r_m = u . grad u + grad p - f` (P1:
`Lap u = 0`) and `tau_K = ((2 |u|_K / h_K)^2 + (4 nu / h_K^2)^2)^{-1/2}`, `|u|_K` the mean over quadrature
points. `solve` uses the injected Phase 02 `AbstractNonlinearSolver` (Newton/JFNK through optimistix with
`ImplicitAdjoint`); its convergence test on Kovasznay flow is not part of this contract (open question 6).

### 3.10 `meshes/refine.py`

```python
def red_refine(mesh: SimplexMesh) -> SimplexMesh: ...  # every triangle -> 4 (edge midpoints), orientation kept
def delaunay_box_mesh(n_boundary: int, n_interior: int, seed: int) -> SimplexMesh: ...  # unit square
```

`delaunay_box_mesh`: `n_boundary` equally spaced points per side (corners once), `n_interior` points
`0.1 + 0.8 U[0, 1)^2` from `numpy.random.default_rng(seed)`, `scipy.spatial.Delaunay`, cells reoriented
counterclockwise. The unstructured family of P07-C03 is `delaunay_box_mesh(6, 14, 3)` (50 cells, `h_0 = 0.3812`)
and its red refinements (200, 800, 3200, 12800 cells; `h` halves exactly). New module in the Phase 01 package; no
Phase 01 file is edited.

### 3.11 `verification/exact/stokes.py`

```python
class StokesExact(eqx.Module):  # final, plain
    def __call__(
        self, x: Float[Array, "*pts 2"]
    ) -> tuple[Float[Array, "*pts 2"], Float[Array, "*pts"], Float[Array, "*pts 2 2"]]: ...  # u, p, grad u
    def viscosity(self, x: Float[Array, "*pts 2"]) -> Float[Array, "*pts"]: ...
    def forcing(self, x: Float[Array, "*pts 2"]) -> Float[Array, "*pts 2"]: ...


def solcx_solution(eta_ratio: float | int = 1e6, x_jump: float | int = 0.5) -> StokesExact: ...
def solkz_solution(contrast: float | int = 1e6) -> StokesExact: ...
```

Problem definitions (Duretz, May, Gerya and Tackley 2011, section 4.1, eqs. 36 to 40; open copy read at ETH
Research Collection, doi:10.3929/ethz-c-000038797; Zhong 1996, eq. 25 for the single-mode forcing and section 2
for the method): `Omega = [0, 1]^2`, free slip on every side, `-div(2 eta eps(u)) + grad p = F`, `div u = 0`.
SolCx: `F = (0, -sin(pi y) cos(pi x))`, `eta = 1` for `x <= 1/2`, `eta_ratio` for `x > 1/2`. SolKz:
`F = (0, -sin(2 y) cos(3 pi x))`, `eta = exp(2 B y)` with `exp(2 B) = contrast` (`B = ln(contrast)/2`, derived).
The sign convention of `F` is the solver's; the test derives the solution for exactly this equation, so a sign
mismatch with another code cannot hide an error.

Derivation (implemented with mpmath at 40 digits; coefficients cast to float64 once; fields evaluated with `jnp`):

- SolCx. `u = (U(x) cos(pi y), V(x) sin(pi y))`, `p = P(x) cos(pi y)`, continuity `V = -U'/pi`. In each
  constant-viscosity half `eta (U'''' - 2 pi^2 U'' + pi^4 U) = pi^2 sin(pi x)`, so
  `U = (a + b x) e^{pi x} + (c + d x) e^{-pi x} + sin(pi x)/(4 pi^2 eta)` and `P = eta (U''' - pi^2 U')/pi^2 +
  cos(pi x)/pi`. Eight conditions fix the eight coefficients: `U = U'' = 0` at `x = 0, 1` (free slip), and
  continuity of `U`, `U'`, `eta (U'' + pi^2 U)` (shear traction) and `eta (U''' - 3 pi^2 U')` (normal traction)
  at `x = 1/2`; `mpmath.lu_solve`.
- SolKz. `u = (U(y) sin(k x), V(y) cos(k x))`, `k = 3 pi`, `p = P(y) cos(k x)`, `U = -V'/k`,
  `P = (2 eta k^2 U - (eta (U' - k V))')/k`. The y-momentum divided by `eta` is the constant-coefficient ODE
  `V''''/k^2 + (4B/k^2) V''' + (4B^2/k^2 - 2) V'' - 4B V' + (4B^2 + k^2) V = -sin(2y) e^{-2By}` (coefficients
  derived with SymPy from the momentum equations in the build, not copied from here: the unit test compares
  the symbolic derivation with the closed form above). `V = sum_j c_j e^{lam_j y} + a_+ e^{mu_+ y} + a_- e^{mu_- y}`,
  `lam_j` the roots of the characteristic quartic (`mpmath.polyroots`), `mu_pm = -2B pm 2i`,
  `a_+ = -1/(2i L(mu_+))`, `a_- = 1/(2i L(mu_-))` (`L` the characteristic polynomial); `V = V'' = 0` at `y = 0, 1` fix `c_j` (`mpmath.lu_solve`, complex), real part taken.

Both pressures have zero mean by construction (`int cos(pi y) dy = int cos(3 pi x) dx = 0`). Measured: momentum
residual by central differences (`h = 1e-5`, float64) at most 3.0e-10 (SolCx) and 9.9e-10 (SolKz) at six interior
points where `|F|` is 0.22 to 0.94 (the floor of the difference quotient), divergence exactly 0, normal velocity
and shear traction on the walls at most 6.1e-43 (mpmath). Derived values recorded in the registry (section 11):
SolCx `u_y(0.25, 0.5) = 6.26791937e-4`, SolKz `u_y(0, 0.5) = -2.46460045e-6`.

### 3.12 `dg/reference1d.py` and `dg/mesh1d.py`

```python
class ReferenceInterval(eqx.Module):  # final, plain; nodal DG on GLL nodes of order p
    order: int = eqx.field(static=True)
    r: Float[Array, " np1"]  # cfdlab.sem.gll.gll_nodes_weights(p)[0]
    V: Float[Array, "np1 np1"]  # orthonormal Legendre Vandermonde, V_ij = sqrt((2j+1)/2) P_j(r_i)
    Dr: Float[Array, "np1 np1"]  # Vr V^{-1}
    M: Float[Array, "np1 np1"]  # (V V^T)^{-1}
    Minv: Float[Array, "np1 np1"]  # V V^T
    mean_weights: Float[Array, " np1"]  # row sums of M / 2 (sum to 1)


class DGMesh1D(AbstractMesh):  # final; K uniform periodic elements on [lower, upper)
    nodes: Float[Array, "n_nodes 1"]  # all DG nodes, element-major
    cells: Int[Array, "n_cells n_vert"]  # (K, p + 1) node indices
    ndim: int = eqx.field(static=True)  # 1
    elements: int = eqx.field(static=True)
    lower: float | int = eqx.field(static=True, converter=float)
    upper: float | int = eqx.field(static=True, converter=float)
    reference: ReferenceInterval

    def h(self) -> float: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "dof"/"node": (K, p + 1, 1)
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # "dof": (h/2) M row sums; "cell": h
```

Hesthaven and Warburton 2008, ch. 3. Orthonormal Legendre values and derivatives by the three-term recurrence
(the Phase 06 `cfdlab.sem.gll.legendre` scaled by `sqrt((2n+1)/2)`); GLL nodes reused from Phase 06.

### 3.13 `dg/reference2d.py` and `dg/mesh2d.py`

```python
def warp_blend_nodes(order: int) -> tuple[Float[Array, " np"], Float[Array, " np"]]: ...  # (r, s), alpha = 0
def dubiner_vandermonde(
    order: int, r: Float[Array, " q"], s: Float[Array, " q"]
) -> tuple[Any, Any, Any]: ...  # V, Vr, Vs


class ReferenceTriangle(eqx.Module):  # final, plain
    order: int = eqx.field(static=True)
    r: Float[Array, " np"]
    s: Float[Array, " np"]
    Dr: Float[Array, "np np"]
    Ds: Float[Array, "np np"]
    M: Float[Array, "np np"]
    lift: Float[Array, "np nfp3"]  # M^{-1} E, E the three 1D face mass matrices on the face nodes
    face_nodes: Int[Array, "3 nfp"]  # counterclockwise along each face


class DGTriangleMesh(
    AbstractMesh
):  # final; Freudenthal triangulation of a periodic box (Phase 01 structured_simplex_mesh)
    nodes: Float[Array, "n_nodes 2"]
    cells: Int[Array, "n_cells np"]
    ndim: int = eqx.field(static=True)  # 2
    shape: tuple[int, int] = eqx.field(static=True)
    lower: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    upper: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    reference: ReferenceTriangle
    geometric: dict[str, Any]  # rx, sx, ry, sy, J (per cell), nx, ny, sJ, Fscale (per cell and face)
    neighbor_nodes: Int[Array, "n_cells 3 nfp"]  # flat index of the matching exterior node (periodic)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...
```

Hesthaven and Warburton 2008, ch. 6 (formulas, implemented from the text): orthonormal Dubiner basis
`psi_ij = sqrt(2) P_i^{(0,0)}(a) P_j^{(2i+1,0)}(b) (1 - b)^i` on collapsed coordinates
`a = 2(1 + r)/(1 - s) - 1`, `b = s` (`a = -1` at the top vertex) and its gradient; nodes by warp and blend
(Warburton 2006) with blending parameter `alpha = 0`, so the edge nodes are the GLL points and no tabulated
optimization constant is used (open question 8). Measured `cond(V)` (2-norm): 2.00, 4.15, 5.90, 6.78, 7.83, 9.73, 11.33, 13.97 for p = 1 to 8 (17.46 and 22.66 at
p = 9, 10); `ReferenceTriangle` raises ValueError for `order > 8`.
Exterior nodes are matched once in NumPy by coordinates modulo the period (tolerance 1e-9 of the box size).

### 3.14 `dg/fluxes.py`, `dg/operators.py`

```python
class CentralFlux(AbstractNumericalFlux):  # final (cfdlab.fv.riemann.fluxes.AbstractNumericalFlux)
    def __call__(self, law: AbstractConservationLaw, u_l: Any, u_r: Any) -> Any: ...  # (f(u_l) + f(u_r)) / 2


class DGOperator1D(eqx.Module):  # final, plain
    mesh: DGMesh1D
    law: AbstractConservationLaw  # Phase 03: LinearAdvection, Burgers, Euler1D
    flux: AbstractNumericalFlux  # Phase 03 Rusanov, HLLC, or CentralFlux

    def rhs(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K np1 ncomp"]: ...
    def face_fluxes(
        self, s: Float[Array, "K np1 ncomp"]
    ) -> Float[Array, "K ncomp"]: ...  # flux at the right face of each element
    def cell_means(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K ncomp"]: ...
    def totals(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, " ncomp"]: ...  # sum_K (h/2) w . u_K
    def energy(self, s: Float[Array, "K np1 ncomp"]) -> Scalar: ...  # (1/2) sum_K (h/2) u_K^T M u_K (scalar laws)
    def energy_scale(self, s: Float[Array, "K np1 ncomp"]) -> Scalar: ...  # sum of |summands| of energy
    def jump_dissipation(
        self, s: Float[Array, "K np1 1"]
    ) -> Scalar: ...  # -(theta |a|/2) sum_faces [u]^2 (linear advection)


class DGAdvectionOperator2D(eqx.Module):  # final, plain; u_t + beta . grad u = 0, constant beta
    mesh: DGTriangleMesh
    beta: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    theta: float | int = eqx.field(static=True, converter=float)  # 1 upwind, 0 central
    # rhs, totals, energy, energy_scale, jump_dissipation, cell_means as in 1D
```

Strong form (HW eqs. 3.5, 6.4): `du/dt = -(2/h) Dr f(u) + (2/h) M^{-1} [e_p (f(u_p) - F_R) - e_0 (f(u_0) - F_L)]`
in 1D; in 2D `du/dt = -beta . grad u + LIFT (Fscale (beta.n u^- - F_n))` with
`F_n = (beta.n)(u^- + u^+)/2 - theta |beta.n| (u^+ - u^-)/2`. For linear advection, Phase 03 `Rusanov` is the
upwind flux (`S = |a|`) and `CentralFlux` the `theta = 0` flux. Elementwise conservation is the identity
`(h/2) w . du_K/dt = -(F_{K+1/2} - F_{K-1/2})` (1D) and `int_K du/dt = -sum_faces int F_n` (2D), exact in exact
arithmetic because `w^T Dr = e_p^T - e_0^T` and `1^T M M^{-1} e = 1` on GLL nodes.

### 3.15 `dg/limiters.py` and `dg/stepping.py`

```python
class TVBLimiter(eqx.Module):  # final, plain (Cockburn and Shu 1989; Shu 1987)
    M: float | int = eqx.field(static=True, converter=float)

    def __call__(
        self, s: Float[Array, "K np1 ncomp"], mesh: DGMesh1D
    ) -> tuple[Float[Array, "K np1 ncomp"], Bool[Array, "K ncomp"]]: ...


class AbstractLimitedModel(eqx.Module):  # abstract mixin
    @abc.abstractmethod
    def limit(self, s: PyTree) -> PyTree: ...


class LimitedSSPRK3(AbstractTimeStepper[PyTree, None]):  # final; order 3
    order: ClassVar[int] = 3
```

Limiter, component-wise in conservative variables (characteristic limiting is out of scope, as in Phase 03):
cell mean `ub_K = mean_weights . u_K`; face deviations `a = u_K(r = 1) - ub_K`, `b = ub_K - u_K(r = -1)`;
modified minmod `m~(a1, a2, a3) = a1` if `|a1| <= M h^2`, else `minmod(a1, a2, a3)` (zero unless all signs agree,
signs compared with `jnp.sign`, never by products: Phase 03 amendment 6), with `a2 = ub_{K+1} - ub_K`,
`a3 = ub_K - ub_{K-1}`. A cell is flagged when `m~(a, .) != a` or `m~(b, .) != b`; flagged cells become
`ub_K + (x - x_K) minmod(c_1, a2/h, a3/h)` with `c_1 = 3 (2/h) sum_j w_j r_j u_j` the Legendre mode-1 slope;
unflagged cells are returned by `jnp.where` unchanged (bitwise). Cell means are preserved (GLL weights are
symmetric). `LimitedSSPRK3.step`: Shu-Osher SSPRK3 with `model.limit` applied to each stage and to the result
(Cockburn and Shu 1989); `init` returns `None`; requires an `AbstractLimitedModel` (TypeError otherwise).

Choice of `M`: at a smooth extremum the deviation is `a = u' h/2 + u'' h^2/12 + O(h^3)`, and minmod fails only
where `u'` changes sign within one cell, so `|u'| <= sup|u''| h` and `|a| <= (7/12) sup|u''| h^2 + O(h^3)`
(derived); the tests use `M = sup|u''|`, a bound the test computes from the data's Fourier coefficients.

### 3.16 `dg/models.py` and `dg/cases.py`

```python
class AbstractDGModel1D(AbstractModel[Float[Array, "K np1 ncomp"]]):  # abstract; concrete methods delegate to `operator`
    operator: AbstractVar[DGOperator1D]
    # explicit_rhs = operator.rhs; implicit_rhs = zeros; conserved_totals = operator.totals;
    # max_stable_dt = cfl h / (max|lambda| (2p + 1)); ops_per_step = 3 K (p + 1) ncomp (4 (p + 1) + 20)


class DGAdvectionUpwind1D(AbstractDGModel1D):  # final; also total_entropy / entropy_scale (EntropyModel protocol)
class DGAdvectionCentral1D(AbstractDGModel1D):  # final
class DGBurgersRusanovTVB1D(AbstractDGModel1D, AbstractLimitedModel):  # final; limit = TVBLimiter(M)
class DGEulerHLLCTVB1D(AbstractDGModel1D, AbstractLimitedModel):  # final
class DGAdvectionUpwind2D(AbstractModel[Float[Array, "K np 1"]]):  # final; operator DGAdvectionOperator2D; EntropyModel protocol


DG_ROWS: tuple[SolverEntry, ...]
```

One final class per row (Phase 03 decision (iii)); `__check_init__` rejects a law or flux other than the row's.
The `EntropyModel` methods are the discrete energy `(1/2) sum_K J_K u_K^T M u_K` and the sum of the absolute
element summands; models do not import `cfdlab.testing` (the protocol is structural).

## 4. Registry rows and smoke cases (`dg/cases.py`, `registry/entries.py`)

`dg/cases.py` defines `DG_ROWS` (five rows); `registry/entries.py` gets one appended line `*DG_ROWS,` in `ALL`
and its import at the sorted position (append-only, section 14). Identity rule: `entry.metadata is
ModelClass.metadata`, checked by `tests/unit/registry/test_dg_rows.py` (counts only `family="dg"` rows). Every row:
`family = "dg"`, `time_order = 3`, `dtypes_verified = {"float64"}`, `gpl_oracles = ()`, domain `[0, 1)` (1D) or
`[0, 1)^2` (2D), periodic, `objective = mean(final state^2)` through `integrate(..., checkpoint_inner=True)`.

| Key | Model | Equations | space_order | AD modes | Invariants | Smoke case |
| --- | --- | --- | --- | --- | --- | --- |
| `dg1d.advection.upwind.p3.ssprk3` | `DGAdvectionUpwind1D` | `advection1d` | 4 | jvp, vjp_unrolled, vjp_checkpointed | conservation, entropy | `a = 1`, p = 3, K = 8, `u0 = 0.5 + sin 2 pi x + 0.3 cos(4 pi x + 0.7)`, SSPRK3, `dt = 0.012`, 32 steps |
| `dg1d.advection.central.p3.ssprk3` | `DGAdvectionCentral1D` | `advection1d` | 3 | jvp, vjp_unrolled, vjp_checkpointed | conservation | as above, `dt = 0.006`, 32 steps |
| `dg1d.burgers.rusanov.tvb.p2.ssprk3` | `DGBurgersRusanovTVB1D` | `burgers1d` | 3 | jvp | conservation | p = 2, K = 8, `u0 = 1 + 0.2 sin 2 pi x`, `M = 0.2 (2 pi)^2`, `LimitedSSPRK3`, `dt = 0.015`, 32 steps |
| `dg1d.euler.hllc.tvb.p2.ssprk3` | `DGEulerHLLCTVB1D` | `euler1d` | 3 | jvp | conservation | `gamma = 1.4`, p = 2, K = 4, `rho = 1 + 0.2 sin 2 pi x`, `v = 0.5 + 0.1 cos 2 pi x`, `p = 1 + 0.1 sin(2 pi x + 0.3)`, `M = 0.2 (2 pi)^2`, `LimitedSSPRK3`, `dt = 0.016`, 8 steps |
| `dg2d.advection.upwind.p2.ssprk3` | `DGAdvectionUpwind2D` | `advection2d` | 3 | jvp, vjp_unrolled, vjp_checkpointed | conservation, entropy | `beta = (1, 0.5)`, p = 2, 4 x 4 boxes (32 triangles), `u0 = 0.5 + sin 2 pi x cos 2 pi y + 0.3 sin(2 pi (x + 2y) + 0.4)`, SSPRK3, `dt = 0.01`, 16 steps |

`space_order` is the measured design order of the row's scheme: `p + 1` for upwind; central DG converges at `p`
for odd `p` (measured 3.156 at p = 3) and is listed as 3; the limited rows are `p + 1 = 3` on smooth data (the
limiter is inactive there, P07-C08). References per row: Hesthaven and Warburton 2008, Cockburn and Shu 1989/1998
(limited rows), Shu and Osher 1988 (SSPRK3), and the Phase 03 flux DOIs.

Non-vacuity and measurements (prototype models with the formulas of section 3, run through the repository's
`CATALOG[inv](entry, case)`, `SSPRK3` and `integrate` on CPU, JIT included): conserved totals are nonzero (0.5,
0.5, 1.0, Euler `(1.0, 0.5, 2.63)` to two digits, 0.5); conservation drifts 5.6e-16, 7.8e-16, 1.6e-15, 4.4e-16,
2.2e-16 against tolerances 6.1e-11, 6.1e-11, 8.2e-11, 2.7e-11, 3.4e-10; entropy (energy non-increase per step)
defects 0.0 (tolerances 3.0e-12 and 2.2e-11) with energies 0.40 and 0.57; no limiter flag fires during either
limited smoke run. Per-case runtime: upwind conservation 1.08 s, entropy 1.27 s; central conservation 0.57 s;
Burgers 1.01 s; Euler 1.89 s; 2D conservation 0.51 s, entropy 0.69 s; total 7.02 s for 7 generated cases.

Runtime rule (docs/decisions/invariants.md, "2026-11-23 Runtime budget of
tests/invariants/test_generated_invariants.py", conductor ruling): every generated case at most 10 s, and this
phase's new rows add at most 15 s to the file, both measured on an idle machine (no other agent running) against a
baseline run of the file in the same session; the file itself is exempt from the 60 s per-file rule. The per-case
times above were measured on a loaded machine (a NumPy prototype ran concurrently), so they are evidence of the
order of magnitude only (largest case 1.89 s, sum 7.02 s against the 15 s allowance); they were not re-measured
idle. The claim set is the minimal one; the extended set (adding `translation`, `free_stream` and
`dt_independence` on the 1D rows, measured passing: dt_independence fits 2.998 upwind, 2.941 central with a first
level at local 2.848) costs 26.5 s under the same load and is not claimed. Step 25 measures as the ruling requires:
on an idle machine, `uv run pytest tests/invariants/test_generated_invariants.py -q --durations=0` on main before
merging its branch (baseline) and on the branch after, in the same session; if a case exceeds 10 s or the
difference exceeds 15 s, the step stops before committing and the conductor amends the smoke cases (fewer cells or
steps, same claims) with verifier review. `energy_budget` is not claimed: its
closure test expects order `min(q, 2) = 2`, while SSPRK3's stage error dominates the trapezoid error at any
practical `dt` (measured closure order 2.994 for the upwind row, which fails the check).

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| fem/quadrature.py, fem/elements.py | none |
| fem/dofmap.py | meshes.simplex, meshes.quad, fem.elements |
| fem/space.py | core.interfaces, meshes.*, fem.elements, fem.dofmap, fem.quadrature |
| fem/forms.py | fem.space, linalg.sparse_direct |
| fem/constraints.py | fem.space |
| fem/nitsche.py | core.interfaces, bc.ghost (BoundaryData), core.field, fem.space, fem.forms |
| fem/poisson.py, fem/supg.py, fem/stokes.py, fem/navier_stokes.py | core.interfaces, fem.*, linalg.sparse_direct |
| linalg/sparse_direct.py | core.interfaces |
| meshes/refine.py | meshes.simplex |
| verification/exact/stokes.py | none (mpmath, sympy, jax.numpy) |
| dg/reference1d.py | sem.gll |
| dg/mesh1d.py, dg/mesh2d.py | core.interfaces, dg.reference1d, dg.reference2d, meshes.simplex |
| dg/fluxes.py | fv.riemann.fluxes, fv.laws |
| dg/operators.py | dg.mesh1d, dg.mesh2d, fv.laws, fv.riemann.fluxes |
| dg/limiters.py | dg.mesh1d |
| dg/stepping.py | core.interfaces, dg.limiters |
| dg/models.py, dg/cases.py | core.interfaces, dg.*, fv.laws, fv.riemann.fluxes, time.ssp, time.integrate |
| registry/entries.py | dg.cases (plus every other phase's rows) |

No Phase 07 library module imports `cfdlab.registry` or `cfdlab.testing`. Tests import
`cfdlab.registry.admodes` (Phase 03). Conductor exports at merge: `cfdlab.fem` (every public name of sections
3.1 to 3.9), `cfdlab.dg` (sections 3.12 to 3.16 except `cases`), `cfdlab.linalg.SparseDirect` and
`SparsePattern`, `cfdlab.meshes.red_refine` and `delaunay_box_mesh`, `cfdlab.verification.exact.solcx_solution`
and `solkz_solution`.

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| DG advection rows (1D upwind, 1D central, 2D upwind) | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure `jnp` | tests/ad/test_dg_ad.py |
| DG limited rows (Burgers, Euler) | yes | not declared | TVB minmod and Rusanov/HLLC wave-speed `max`/`min` are piecewise linear (Phase 03 decision (v) rule) | tests/ad/test_dg_ad.py (jvp; reverse raises) |
| `PoissonProblem.solve`, `AdvectionDiffusionSUPG.solve` with `SparseDirect` | yes | `vjp_implicit` w.r.t. `params` callables' arrays and `space.mesh.nodes` | `custom_linear_solve` (section 3.6) | tests/ad/test_fem_ad.py |
| `SparseDirect.solve` (generic) | yes | `vjp_implicit` | as above, symmetric and transposed patterns | tests/unit/linalg/test_sparse_direct.py |
| forms (`apply`, `element_matrices`, `to_bcoo`), `LoadForm`, `NitscheDirichlet.residual`, residual methods | yes | yes (linear or polynomial maps) | pure `jnp` | `check_grads(order=1, modes=["fwd", "rev"])` in each unit file |
| `TaylorHoodStokes.solve`, `PSPGStokes.solve`, `StabilizedNavierStokes.solve` | not claimed | not claimed | the mechanism is the same `SparseDirect`, but no Stokes Taylor test was prototyped | none; open question 3 (Phase 7F) |
| quadrature, dof maps, patterns, `discrete_inf_sup`, warp and blend nodes, exact solutions | not claimed | not claimed | NumPy / SciPy / mpmath setup | none |

Registry AD tests (tests/ad/test_dg_ad.py, parametrized over `registry.select(family="dg", ad_mode=mode)`) start
with `case = require_ad_mode(entry, mode)` (Phase 03 `cfdlab.registry.admodes`) and reach the model only through
that case. `J(u0) = mean(integrate(case.model, case.stepper, u0, t0=0, dt=case.dt, n_snapshots=4,
recorder=SnapshotRecorder((), case.n_steps // 4), params=case.params, checkpoint_inner=flag)[0]^2)`, direction
`du = jax.random.normal(jax.random.key(0), u0.shape)` for every row (never chosen per row, Phase 06 amendment 9):

- `test_jvp_taylor[entry]`: `dJ = jax.jvp(J, (u0,), (du,))[1]` (jvp checked with jvp itself), `hs = h0 2^-k`,
  `k = 0..4`, `assert_taylor_slopes(hs, r0, r1, scale=|J(u0)|)`, and the start condition `h0 |dJ| / r1(h0) >= 10`
  asserted per row (`assert_positive([h0 |dJ| / r1(h0) - 10], scale=10)`).
- `test_vjp_unrolled_taylor[entry]`: `dJ = vdot(jax.grad(J)(u0), du)`, same slopes.
- `test_vjp_checkpointed[entry]`: `flag = True`; Taylor slopes and `assert_array_roundoff(g_ckpt, g_plain,
  n_ops = n_steps 4 ops_per_step)`.
- `test_undeclared_modes_raise[entry][mode]` for every mode not declared (`none`, `vjp_implicit`, and the reverse
  modes for the limited rows): `pytest.raises(ValueError, match=mode)` around `require_ad_mode(entry, mode)`.

Measured (prototype rows of section 4, same `J`, `jax.random.key(0)`):

| Row | h0 | J0 | p0 | p1 | r1 range | h0 dJ / r1 | jvp vs vjp | ckpt vs plain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1D upwind | 1e-3 | 0.794768 | 1.0002 | 2.0000 | 4.43e-7 .. 1.73e-9 | 1350 | 3.3e-16 | 0.0 |
| 1D central | 1e-3 | 0.794911 | 1.0034 | 2.0000 | 1.22e-6 .. 4.76e-9 | 93.9 | 1.1e-16 | 0.0 |
| 1D Burgers TVB | 1e-4 | 1.018846 | 1.0000 | 2.0000 | 6.17e-9 .. 2.41e-11 | 12424 | (jvp only) | |
| 1D Euler TVB (K = 4) | 1e-3 | 2.761641 | 0.9955 | 1.9968 | 8.99e-7 .. 3.53e-9 | 72.9 | (jvp only) | |
| 2D upwind | 1e-3 | 0.570807 | 0.9977 | 2.0000 | 9.47e-7 .. 3.70e-9 | 143 | 5.6e-17 | 0.0 (`max|g| = 0.0671`) |

The Burgers row needs `h0 = 1e-4`: at `h0 = 1e-3` the random direction makes the Rusanov `max` switch inside the
step range (`p0 = 0.852`, `p1 = 3.79`, ratio 2.5, failing the start condition); `1e-4` and `1e-5` give clean
slopes. Every other row uses `h0 = 1e-3`; the central row fails the start condition at `1e-2` (ratio 9.4).

FEM implicit AD (tests/ad/test_fem_ad.py; prototype: P1 on 16 x 16 and P2 on 8 x 8 structured triangles,
homogeneous Dirichlet, `theta = (a, c, s)` with load `f = a sin(pi x) sin(2 pi y) + 1`, conductivity
`kappa = 1 + c x y`, node displacement `x += s sin(pi x) sin(pi y)`; `J = sum(u_h^2)/n_dofs`; `theta0 = (1, 0.5,
0)`, direction `(0.7, -0.4, 0.05)`): P1 `J0 = 1.329497e-3`, `dJ = 3.0924e-4`, `|jvp - vjp| = 2.2e-19`; at
`h0 = 1e-2`: `p0 = 1.0005`, `p1 = 2.0002`, ratio 701; P2 `J0 = 1.339182e-3`, `p0 = 1.0005`, `p1 = 2.0002`,
ratio 687, `|jvp - vjp| = 0.0`. Nonsymmetric operator through the transposed CSR (P1 16 x 16, a skew
perturbation `0.05 beta sign(col - row)` on the pattern, `J = sum u^3 / n_f`): `|jvp - vjp| = 0.0`, `p1 = 1.9996`
(`h0 = 1e-2`, ratio 252). Tests: `test_poisson_taylor[p]` (the measured setup above, `h0 = 1e-2`),
`test_sparse_direct_nonsymmetric_taylor` (unit file, the measured setup) and `test_supg_taylor` (P1, 16 x 16
structured, homogeneous Dirichlet, `kappa = 1e-2`, `beta = (1 + c y, 0.5)`, load `a sin(pi x) sin(2 pi y) + 1`
including the SUPG load term, node shift `s sin(pi x) sin(pi y)` in `x`; `theta0 = (1, 0.5, 0)`, direction
`(0.7, -0.4, 0.05)`, `J = sum u_h^2 / n_free`, nonsymmetric `SparseDirect`). Measured (JAX): `J0 = 2.262752e-1`,
`dJ = 1.3298e-1`, `|jvp - vjp| = 2.8e-17`; `h0 = 1e-2`: `p0 = 1.0011`, `p1 = 2.0006`, r1 4.42e-6 .. 1.72e-8,
ratio 301 (`h0 = 1e-1`: ratio 29.6, p1 2.0063). Each test also compares jvp with vjp by
`assert_roundoff(|jvp - vjp|, scale = |dJ|, n_ops = 2 n_free)` and asserts the start condition.

## 7. Invariants

CATALOG claims (section 4): `conservation` (all five rows), `entropy` (1D upwind, 2D upwind; the models satisfy
the runtime-checkable `EntropyModel` protocol). CATALOG is unchanged; no deferred name is claimed. Not claimed,
with reason: `energy_budget` (closure order, section 4), `translation`, `free_stream`, `dt_independence`
(runtime budget, open question 1; measured passing), `positivity` (TVB limiting in conservative variables does
not guarantee it; the Zhang-Shu limiter is Phase 04), `galilean`, `steady_state`, `rotation_reflection`,
`similarity`, `limits` (no such structure or deferred).

Properties claimed in docstrings and gated directly (not CATALOG names): quadrature exactness to `2n - 1` and
failure at `2n`; partition of unity; patch test; mass sums to area; stiffness symmetric positive semi-definite with
zero row sums; matrix-free equals assembled; Galerkin orthogonality (consistency) of SUPG, Nitsche and SUPG/PSPG;
inf-sup stability and the single pressure nullspace mode of Taylor-Hood and PSPG; DG semi-discrete energy identity
and elementwise conservation; limiter inactivity on smooth data and mean preservation.

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions go through `cfdlab.testing.tolerances`;
docstrings name the law or theorem and the reference key. "Ratio" is the measured defect over the tolerance.
Implementations must reproduce the measured magnitudes within a factor of 2 (Phase 02 rule); a change of level,
problem or parameter needs a recorded measurement in docs/decisions/phase07-contract-amendments.md. The FEM
prototypes were NumPy/SciPy float64 with the formulas of section 3 (the matrix-free comparison, AD and DG rows in
JAX with the repository's steppers and checks).

### P07-C01 tests/unit/fem (unit)

The gate runs the whole directory: every FEM unit file of section 9 plus the C02 and C05 files. Criterion tests:

- `test_quadrature.py::test_gauss_legendre_exact[n]`, n in {1, 2, 3, 4, 5, 8, 12}: every monomial `x^m`,
  `m <= 2n - 1`; `assert_roundoff(|Q - int|, scale = sum_i w_i |x_i|^m, n_ops = n)`. Measured worst ratio 0.46.
- `test_gauss_legendre_fails_at_2n[n]`: the defect for `x^{2n}` equals `E_n = int_{-1}^{1} pi_n(x)^2 dx` with
  `pi_n` the monic Legendre polynomial (derived: `x^{2n} - pi_n^2` has degree `2n - 1` and is integrated exactly,
  and the rule annihilates `pi_n^2`); the test computes `E_n` exactly with SymPy (it equals
  `2^{2n+1} (n!)^4 / ((2n+1) ((2n)!)^2)`) and asserts `assert_roundoff(|defect - E_n|, scale = 2, n_ops = n)`
  (measured `|defect - E_n|` at most 5.3e-16, at n = 5, ratio 0.048), and
  `pytest.raises(ToleranceError)` around `assert_roundoff(defect, scale = 2, n_ops = n)` (defect over tolerance
  at least 6.9e6, n <= 12).
- `test_triangle_rule_exact[n]`, n in {1, 2, 3, 4, 5, 6, 8, 10}: every `xi^a eta^b`, `a + b <= 2n - 1`, against
  `a! b! / (a + b + 2)!`; `scale = sum_q w_q |f(x_q)|`, `n_ops = n^2`. Measured worst ratio 0.233.
- `test_triangle_rule_fails_at_2n[n]`: `pytest.raises(ToleranceError)` for `eta^{2n}` (measured defect over
  tolerance at least 336, at n = 10; 1.1e5 at n = 8). The weights are positive and sum to 1/2 (measured
  `|sum - 1/2|` at most 4.4e-16).
- `test_quadrilateral_rule_exact[n]`, n in {1, 2, 3, 4, 6}: every `x^a y^b`, `a, b <= 2n - 1`; measured worst
  ratio 0.113; `x^{2n}` fails (ratio at least 9.2e9).
- `test_elements.py::test_partition_of_unity[cell][p]`: 1000 points from `numpy.random.default_rng(0)` (rejection
  into the triangle), `assert_roundoff(max |sum_a phi_a - 1|, scale = max sum_a |phi_a|, n_ops = n_loc + 4)` and
  the same for `sum_a grad phi_a` (scale `max sum_a |grad phi_a|`). Measured defects 0 to 2.2e-16 (values; scales
  1.000, 1.662, 1.000, 1.562 for P1, P2, Q1, Q2; tolerances 7.8e-15 to 2.3e-14) and 0 to 4.6e-16 (gradients;
  tolerances 8.9e-15 to 1.1e-13).
- `test_kronecker[cell][p]`: `phi_a(node_b) = delta_ab` exactly (`jnp.array_equal`; measured 0.0 everywhere).
- `test_patch.py::test_patch_test[cell][p][field]` (Irons patch test; Taylor, Simo, Zienkiewicz and Chan 1986):
  the 3 x 3 unit-square patch (Phase 01 `structured_simplex_mesh` / `structured_quad_mesh`) with the four interior
  vertices moved by (0.08, -0.05), (-0.06, 0.07), (0.05, 0.09), (-0.07, -0.04) (vertex ids 5, 6, 9, 10), Poisson with
  Dirichlet data of the exact field on the patch boundary and `DenseLU`; fields: linear
  `0.3 + 1.7 x - 0.9 y` (`f = 0`) for P1, P2, Q1, Q2, and quadratic `+ 0.8 x^2 - 1.1 x y + 0.6 y^2`
  (`f = -2.8`) for P2. `assert_roundoff(max_dofs |u_h - u|, scale = ||A_FF^{-1}||_inf max_F (|A||u| + |b|),
  n_ops = 2 max_row_nnz)`. Measured ratios: P1 0.0012, P2 linear 0.0003, P2 quadratic 0.0004, Q1 0.0025, Q2
  linear 0.0002 (errors 1.1e-16 to 8.9e-16). Q2 with the bilinear (subparametric) map is not claimed to pass a
  quadratic patch on distorted quadrilaterals.

### P07-C02 tests/unit/fem/test_assembly.py (unit)

Meshes: triangles and quadrilaterals 6 x 5 on `[0, 2] x [0, 1.5]` (area 3); the unstructured family's first red
refinement (200 cells); a 5 x 5 unit-square quadrilateral mesh with interior nodes mapped by
`(x, y) + 0.06 sin(pi x) sin(pi y) (1, 1)` (area 1). For P1, P2 (triangles) and Q1, Q2 (quadrilaterals):

- `test_mass_sums_to_area`: `assert_roundoff(|1^T M 1 - area|, scale = area, n_ops = n_dofs max_row_nnz)`.
  Measured defects 0 to 2.2e-15 against tolerances 3.6e-13 to 1.2e-11.
- `test_stiffness_rows_sum_to_zero`: `assert_roundoff(max_i |(K 1)_i|, scale = max_i (|K| 1)_i, n_ops =
  max_row_nnz)`. Measured 6.1e-16 to 5.3e-15 against 5.4e-14 to 6.8e-13 (scales 5.4 to 27.7).
- `test_stiffness_symmetric`: `assert_roundoff(max |K - K^T|, scale = max|K|, n_ops = 2 n_q n_loc)`. Measured 0 to
  1.8e-15 (`max|K|` 3.9 to 23.3).
- `test_stiffness_psd`: float64 `numpy.linalg.eigvalsh` of the assembled matrix (forward only):
  `assert_roundoff(min(lam_0, 0), scale = lam_max, n_ops = n_dofs)`, and exactly one eigenvalue at round-off (the
  constants of a connected mesh): `assert_positive([lam_1 - 1000 roundoff_atol(n_dofs, lam_max)], scale = lam_max)`.
  Measured `lam_0` in [-8.2e-16, 1.2e-15], `lam_1` 0.0196 to 0.215, `lam_max` 3.9 to 23.3.
- `test_matrix_free_equals_assembled[p]` (unstructured, `kappa = 1 + 0.5 sin(3x) y`, `u` from
  `jax.random.key(1)`): `assert_roundoff(max |apply(u) - to_bcoo() @ u|, scale = max(|A| |u|), n_ops = 2
  max_row_nnz)`. Measured (JAX): P1 3.6e-15 (scale 23.9, ratio 0.0084), P2 7.1e-15 (scale 38.6, ratio 0.0038);
  BCOO `nse` 1800 and 7200 (`n_cells n_loc^2`).
- `test_element_matrices_are_jacobian`: `element_matrices` against `jax.jacfwd(element_apply)` on one cell,
  bitwise (it is the same call).

### P07-C03 tests/verification/fem/test_poisson_order.py (verification)

Manufactured solution (non-homogeneous Dirichlet, no symmetry): `u = sin(1.3 pi x + 0.4) cos(0.9 pi y - 0.3) +
x^2 y`, `f = -Lap u` by `cfdlab.verification.mms.manufactured_source` (SymPy), `kappa = 1`, strong Dirichlet by
nodal interpolation of `u` at the boundary dofs, `SparseDirect`, error norms with `n = p + 3` quadrature.
`assert_convergence_order(hs, errs, expected = p + 1 (L2) or p (H1), reference_abs = ||u||_L2 or |u|_H1)`;
`n_ops_hint = 2 max_row_nnz` (floors far below every error: the finest error is 1.5e-6 against floors near 1e-12).

| Case | Levels | L2 errors | L2 order (local) | H1 order (local) |
| --- | --- | --- | --- | --- |
| P1 structured | N = 8, 16, 32, 64, 128 | 2.38e-2 .. 9.56e-5 | 1.991 (1.969, 1.992, 1.998, 1.999) | 0.997 (0.990 .. 1.000) |
| P2 structured | N = 4, 8, 16, 32, 64 | 6.17e-3 .. 1.50e-6 | 3.002 (3.009, 3.000, 3.000, 3.000) | 1.985 (1.950 .. 1.999) |
| P1 unstructured | 50, 200, 800, 3200, 12800 cells | 6.18e-2 .. 2.57e-4 | 1.980 (1.937, 1.980, 1.994, 1.998) | 0.990 (0.970 .. 0.999) |
| P2 unstructured | 50, 200, 800, 3200 cells | 4.54e-3 .. 9.18e-6 | 2.983 (2.982, 2.981, 2.988) | 1.974 (1.958, 1.976, 1.989) |
| Q1 structured | N = 8 .. 128 | 1.48e-2 .. 5.79e-5 | 1.999 | 1.001 |
| Q2 structured | N = 4 .. 64 | 3.04e-3 .. 7.56e-7 | 2.994 | 1.997 |
| Q1 distorted (`x + 0.05 sin(pi x) sin(2 pi y)`, `y + 0.05 sin(2 pi x) sin(pi y)`) | N = 8 .. 128 | 1.68e-2 .. 6.66e-5 | 1.995 | 0.998 |
| Q2 distorted | N = 4 .. 64 | 3.09e-3 .. 8.15e-7 | 2.975 (2.917 .. 2.999) | 1.981 (1.938 .. 1.999) |

`test_nitsche_order[p][mesh]` (same solution, `NitscheDirichlet(gamma = 10)`, `h_e` the facet length):
structured N = 8 .. 64 (P1) and 4 .. 32 (P2), unstructured 50 .. 3200 cells. Measured L2 orders 1.957, 1.943
(P1) and 2.964, 2.962 (P2), H1 1.001, 0.989, 1.968, 1.966; the coarsest P1 local orders are 1.918 and 1.906, and the
fits stay inside 0.15. `test_nitsche_consistency[p]` (unstructured, 200 cells): the residual of the interpolant of
the linear (P1) and quadratic (P2) fields of the patch test vanishes:
`assert_roundoff(max_i |R_i|, scale = max_i (|A + N||u| + |b|)_i, n_ops = 2 max_row_nnz)`; measured 7.1e-15 (scale
40.4) and 2.8e-14 (scale 148.4), ratios at most 0.011 and 0.0045 (with `max_row_nnz >= 7` and `>= 19`).

Runtime (JAX prototype: jitted assembly, `SparseDirect` with the static CSR pattern, error norm; per case from
mesh construction, compile included, no other prototype of this session running, idle state of the machine not
verified): P1 structured 5.3 s, P2 structured 3.8 s, P1 unstructured 3.8 s, P2 unstructured 2.4 s, total 15.3 s,
orders reproduced (1.991, 3.002, 1.980, 2.983). These four criterion cases are the fast tier. The Q1/Q2 (structured
and distorted) and Nitsche cases were measured only in NumPy and are marked `slow` from the start (they still run in
`gate.py --check`). Rule over 60 s: if step 15 measures the file's fast tier above 60 s or a case above 10 s, the
worker stops; the conductor marks the finest level of the heaviest case `slow` as a separate parametrization (the
level set and assertions do not change) and records it in the amendments file with the measured durations.

### P07-C04 tests/verification/fem/test_supg.py (verification)

- `test_supg_consistency[p][kappa]`, p in {1, 2}, kappa in {1e-1, 1e-3, 1e-6}, unstructured mesh (200 cells),
  `beta = (1 + 0.3 y, -0.5 + 0.2 x)`, exact solution in `V_h` (the patch fields), `f = -kappa Lap u + beta . grad u`,
  Dirichlet data `u`. The residual of the interpolant at the free dofs: `assert_roundoff(max_F |r|, scale =
  max_F (|A||u| + |b|), n_ops = 2 max_row_nnz)`. Measured ratios at most 0.0076 (P1) and 0.0050 (P2).
  Negative controls (a property of the test, `pytest.raises(ToleranceError)`): P1 without the SUPG load term
  `tau (beta . grad v, f)` (ratio at least 1.97e11), P2 without `-kappa Lap u_h` in the stabilization (ratio at
  least 1.65e5). The controls are private test helpers that rebuild the form; the library has no inconsistent
  option.
- `test_supg_oscillation_free[n][kappa]`, P1, `n` in {16, 32}, `kappa` in {1e-2, 1e-3, 1e-4, 1e-6, 1e-8} (cell Peclet
  1.6 to 3.1e6): `beta = (1, 0)`, `f = 1` on `[0, 1] x [0, 1/4]` (Phase 01 `structured_simplex_mesh((n, 4), ...)`),
  Dirichlet data on the whole boundary equal to the exact solution `u = x - (e^{(x-1)/kappa} - e^{-1/kappa}) /
  (1 - e^{-1/kappa})` (evaluated with `expm1` and an overflow-free form for `kappa <= 1e-6`). With the optimal `tau`
  the 1D-reducible scheme is nodally exact (Christie, Griffiths, Mitchell and Zienkiewicz 1976): the test asserts
  `assert_roundoff(max_dofs |u_h - u|, scale = ||A_FF^{-1}||_inf max_F (|A||u| + |b - A_FC g|), n_ops = 2
  max_row_nnz = 14)`, the section 2.2 forward-error scale (`A_FF` materialized in float64 NumPy, forward only).
  Measured errors 3.3e-16 to 4.33e-15, `||A_FF^{-1}||_inf` 151 to 1121, scales 24.9 to 176, ratios 0.0003 to
  0.0018 over n in {16, 32} and the five `kappa`; and `assert_positive([min u_h + roundoff_atol(14, 1)], scale = 1)` (min 0.0). The interior
  rows reduce exactly to the 1D scheme because every interior vertex star of the Freudenthal mesh is symmetric;
  natural (Neumann) conditions on `y = 0, 1/4` break the reduction at boundary rows (measured overshoot 0.2), which
  is why the boundary data are prescribed.
- `test_galerkin_oscillates` (negative control, same problem, `stabilized = False`): `min u_h < -0.4` for
  `kappa <= 1e-3` (measured -0.41 to -2.32) by `pytest.raises(ToleranceError)` around the same `assert_positive`.
- P2 is not claimed oscillation-free: with the same `tau` its maximum exceeds the exact maximum by 0.45 to 0.455
  (n = 16, 32, `kappa <= 1e-4`); recorded as a limitation in the module docstring (open question 4).

### P07-C05 tests/unit/fem/test_inf_sup.py (unit)

`discrete_inf_sup` on structured triangles `N` in {4, 8, 16, 32} (N = 32 marked slow: 7.1 s and 9.8 s in SciPy):

| Pair | Walls | Zero eigenvalues | `beta_h` for N = 4, 8, 16, 32 | `beta_h(32) / beta_h(4)` |
| --- | --- | --- | --- | --- |
| Taylor-Hood P2-P1 | no slip | 1, 1, 1, 1 | 0.3677, 0.3662, 0.3656, 0.3653 | 0.993 |
| Taylor-Hood P2-P1 | free slip | 1, 1, 1, 1 | 0.9270, 0.9289, 0.9289, 0.9289 | 1.002 |
| P1-P1 (control) | no slip | 8, 8, 8, 8 | 0.1005, 0.0717, 0.0405, 0.0209 | 0.208 |
| P1-P1 (control) | free slip | 4, 4, 4, 4 | 0.1557, 0.1008, 0.0566, 0.0288 | 0.185 |
| PSPG P1-P1 (`delta = 1/3`, `B A^-1 B^T + C`) | no slip | 1, 1, 1 (N = 4, 8, 16) | `lam_min^+` 0.534, 0.364, 0.289 | |

Assertions: the zero eigenvalue by `assert_roundoff(lam_0, scale = lam_max, n_ops = n_p)` (measured `|lam_0|` at
most 2.4e-15, `lam_max` 0.993 to 1.000); exactly one zero mode by
`assert_positive([lam_1 - 1000 roundoff_atol(n_p, lam_max)], scale = lam_max)`; bounded under refinement by
`assert_positive([beta_h(N) / beta_h(4) - 1/2 for N], scale = 1)` (an O(h) decay would give 1/8 over three
halvings). Negative control: P1-P1 fails both the single-mode and the bound assertion (`pytest.raises`).

### P07-C06 tests/verification/fem/test_solcx.py (verification)

`TaylorHoodStokes(walls = "free_slip")` on Phase 01 `structured_simplex_mesh((N, N), (0, 0), (1, 1))` (N even, so
`x = 1/2` is a mesh line), viscosity and forcing from `solcx_solution()` / `solkz_solution()` (section 3.11)
passed as `params` callables, `SparseDirect`, pinned pressure dof and zero-mean pressure, quadrature `n = 5`
(degree 9). Errors against the derived solution: velocity L2, velocity H1 seminorm (elementwise), pressure L2
(means removed). `assert_convergence_order(..., reference_abs = ||u||_L2 / |u|_H1 / ||p||_L2)` of the exact
solution (computed by the test with a 60 x 60 Gauss rule per viscosity subdomain), `n_ops_hint = 2 max_row_nnz =
90` (the largest Taylor-Hood velocity row couples 45 unknowns, counted on the structured mesh), so every floor is
`100 roundoff_atol(90, ref) = 1.0e-11 ref`. Rule 1: the test derives every expected value itself (section 3.11) and never calls
`reference()`; the registry leaves `zhong1996_solcx.solcx` and `.solkz` record the source formulas and the
derivation (section 11), and their test docstrings name them.

| Problem | Levels | u L2 order (local) | u H1 order (local) | p L2 order (local) | Expected |
| --- | --- | --- | --- | --- | --- |
| SolCx, `eta_ratio = 1e6` | N = 16, 32, 64 | 3.008 (3.012, 3.004) | 1.996 (1.993, 1.998) | 0.505 (0.506, 0.503) | 3, 2, 1/2 |
| SolKz, `contrast = 1e6` | N = 24, 32, 48, 64 | 2.959 (2.927, 2.964, 2.983) | 1.977 (1.958, 1.980, 1.991) | 2.005 (2.004, 2.006, 2.005) | 3, 2, 2 |

Measured magnitudes: SolCx `||u||_L2 = 1.262e-3`, `||p||_L2 = 0.1262`, errors at N = 64: 3.20e-8, 1.47e-5, 4.85e-3;
SolKz `||u||_L2 = 2.521e-5`, `||p||_L2 = 4.873e-2`, errors at N = 64: 5.27e-9, 2.33e-6, 7.91e-5. Solve times (SciPy
`spsolve` on the pinned system, the same SuperLU path as the JAX CPU callback): SolCx N = 64 10.1 s, SolKz N = 48
2.87 s and N = 64 8.84 s; the module is marked `slow` (still run by `gate.py --check`). Expected orders: velocity
`p + 1 = 3` and `p = 2` (Taylor-Hood, smooth data on each side of an aligned jump); pressure 2 for SolKz and 1/2
for SolCx, because SolCx's pressure jumps at `x = 1/2` (the derived `P(x)` is discontinuous there) and the L2
distance of a unit jump from continuous piecewise linears on an aligned mesh is `O(h^{1/2})` (open question 2). The
coarser SolKz levels are pre-asymptotic (N = 16 gives local u L2 2.853, H1 1.907): the variation of `exp(2By)`
over a cell is a factor 2.4 at N = 16. Also asserted: `||div u_h||_L2` decreases at order 2 (`reference_abs = |u|_H1`): SolKz 6.69e-6, 3.84e-6,
1.74e-6, 9.84e-7 at N = 24, 32, 48, 64 (local 1.93, 1.95, 1.98, fit about 1.96); SolCx 1.13e-4, 2.88e-5, 7.25e-6
at N = 16, 32, 64 (fit 1.981).

Floors and margins (finest error over floor): exact norms SolCx `|u|_H1 = 1.2133e-2`, SolKz `|u|_H1 =
3.8802e-4`. SolCx floors 1.3e-14 (u L2), 1.2e-13 (H1 and div), 1.3e-12 (p); margins 2.5e6, 1.2e8, 3.8e9, 6.0e7.
SolKz floors 2.5e-16, 3.9e-15 (H1 and div), 4.9e-13 (p); margins 2.1e7, 6.0e8, 1.6e8, 2.5e8. No level is dropped.

`test_solcx_isoviscous` (`eta_ratio = 1`, N = 4, 8, 16, no pressure jump): orders 3.110, 1.994, 2.070 (u L2
local 3.155, 3.064). It separates "jump-limited pressure" from a solver defect. `test_exact_solution_residual`
(tests/unit/verification/test_exact_stokes.py) checks the derivation of section 3.11.

### P07-C07 tests/verification/dg (verification)

The gate runs the directory; three test files plus tests/verification/dg/conftest.py, which provides the test-local wrapper
`_OperatorModel` as a fixture (section 15):

- `test_dg_order.py::test_order_1d[p]` (upwind `DGOperator1D`, `LinearAdvection(1)`, Phase 03 `Rusanov`, `RK4`,
  `T = 1`, `u0` of the 1D smoke case, `dt = T / ceil(T / min(0.5 h / (p + 1)^2, 0.25 h^{(p+1)/4}))`, L2 error by
  the 12-point Gauss rule per element against the exact translate): `expected = p + 1`.

  | p | K levels | L2 errors | order (local) |
  | --- | --- | --- | --- |
  | 1 | 64, 128, 256 | 1.31e-3 .. 7.19e-5 | 2.095 (2.126, 2.065) |
  | 2 | 16, 32, 64 | 5.74e-4 .. 8.50e-6 | 3.039 (3.068, 3.009) |
  | 3 | 8, 16, 32 | 4.04e-4 .. 1.54e-6 | 4.016 (4.028, 4.004) |
  | 4 | 8, 16, 32 | 3.07e-5 .. 2.98e-8 | 5.003 (4.991, 5.014) |

  p = 1 needs fine levels (K = 16 to 64 give local 2.31, 2.22; known pre-asymptotic behaviour of the upwind
  projection error). `reference_abs = ||u0||_L2 = sqrt(0.795) = 0.8916` (from the Fourier coefficients),
  `n_ops_hint = 12 K_finest` (the error quadrature sum, 12 points per element): floors 3.0e-10 (p = 1), 7.6e-11
  (p = 2), 3.8e-11 (p = 3, 4); finest-level margins 2.4e5, 1.1e5, 4.0e4, 784; no level dropped. Central flux order is not claimed (p for odd p: measured 3.156 at p = 3).
- `test_order_2d[p]` (upwind `DGAdvectionOperator2D`, `beta = (1, 0.5)`, `RK4`, `T = 0.25`, `dt` as in 1D with
  `h = 1/n`, L2 error by `triangle_rule(p + 4)`), `slow`: p = 1, n = 16, 32, 64: 2.042 (2.040, 2.044); p = 2,
  n = 16, 32, 64: 3.039 (3.066, 3.012); p = 3, n = 8, 16, 32: 3.978 (3.942, 4.015). L2 errors: p = 1 3.036e-2,
  7.382e-3, 1.790e-3; p = 2 1.097e-3, 1.310e-4, 1.624e-5; p = 3 1.084e-3, 7.052e-5, 4.363e-6. (p = 2 on n = 8, 16,
  32 fits 3.134, too close to the bound, hence the finer levels.) `reference_abs = ||u0||_L2 = sqrt(0.545) =
  0.7382`, `n_ops_hint = (p + 4)^2 n_cells_finest` (the error quadrature sum): floors 1.7e-8, 2.4e-8, 8.2e-9;
  margins 1.1e5, 671, 531; no level dropped.
- `test_dg_energy.py::test_semidiscrete_energy_identity[dim][p][flux]`: data = smooth smoke data plus
  `0.1 normal` (`numpy.random.default_rng(0)`), 1D K = 16, p = 1..4, 2D 6 x 6 boxes, p = 1..3. `rate = <dE/du,
  du/dt> = sum_K J_K u_K^T M du_K` against `jump_dissipation` (`-(|a|/2) sum [u]^2` upwind, 0 central; in 2D the face
  integral uses the 1D GLL face mass): `assert_roundoff(rate - terms, scale = sum |u M du| + |terms|, n_ops =
  4 (p+1)^2)` (2D: `4 n_p^2`). Measured ratios at most 0.006 (1D) and 0.001 (2D); upwind rates are negative
  (-0.103 to -0.270 in 1D, -0.074 to -0.099 in 2D), asserted by `assert_positive([-rate], scale)`, which makes the
  "non-increasing" claim non-vacuous; central rates are 2.6e-16 to 7.6e-16 (round-off).
- `test_upwind_energy_nonincreasing_fully_discrete[p][cfl]`, 1D, p = 1, 2, 3, K = 16, SSPRK3,
  `dt = 2 cfl h / (p + 1)^2`, cfl in {0.1, 0.2, 0.3, 0.5}, 400 steps: every step
  `assert_roundoff(max(E_{k+1} - E_k, 0), scale = E_k + E_{k+1}, n_ops = ops_per_step)`. Measured
  `max(E_{k+1} - E_k)` from -3.0e-11 to -1.6e-5 (strictly decreasing at every tested step); Sun and Shu 2019 prove
  strong stability of third-order RK for semi-negative linear operators under a step restriction.
- `test_central_energy_drift_order[p]`, 1D p = 1, 2, 3, K = 16, SSPRK3, `T = 0.25`,
  `dt_j = (0.2 h / (p + 1)^2) / 2^j` adjusted to an integer step count, j = 0..4: `|E(T) - E(0)|` at order 3
  (the stepper order; RK4 would be superconvergent, Phase 06 decision 3), `reference_abs = E0`, `n_ops_hint =
  K (p + 1)^2` (one energy evaluation; `E(T) - E(0)` is a difference of two). Measured drifts (steps 80 .. 5120):
  p = 1: 6.751e-7, 8.445e-8, 1.056e-8, 1.320e-9, 1.650e-10 (`E0 = 0.3890`, floor 2.8e-12, all kept, finest margin
  60, fit 3.000); p = 2: 5.491e-8, 6.867e-9, 8.585e-10, 1.073e-10, 1.349e-11 (`E0 = 0.3975`, floor 6.4e-12, all kept,
  finest margin 2.1, fit 2.998); p = 3: 9.445e-9, 1.181e-9, 1.476e-10, 1.851e-11, 2.440e-12 (floor 1.1e-11: the
  finest level is dropped and logged, 4 kept, fit 2.998, fourth-level margin 1.6). Where the floor drops levels:
  only p = 3 at j = 4; if the factor-2 reproduction moves the fourth p = 3 level under the floor, three levels
  remain (MIN_LEVELS) with local orders 3.00, 3.00. A count-of-steps hint (`n_ops_hint = n_steps`) would keep only
  3 and 2 levels for p = 2 and 3, and the flop-count hint `n_steps ops_per_step` none, which is why the hint is the
  energy evaluation (the measured drifts follow order 3 down to 2.4e-12, so accumulated step round-off is below
  it).
- `test_dg_conservation.py::test_elementwise[law][p]`: advection (upwind and central, p = 1..4, K = 16),
  Burgers (Rusanov, p = 2 and 4) and Euler (HLLC, p = 2), data with 5 percent multiplicative noise
  (`default_rng(0)`): `assert_roundoff(max_K |(h/2) w . du_K - (F_{K-1/2} - F_{K+1/2})|`, per element scale
  `(h/2) w . |du_K| + |F_{K+1/2}| + |F_{K-1/2}|`, `n_ops = 4 (p+1)^2)`. Measured worst ratios 0.006 (advection),
  0.0017 (Burgers p = 2), 0.0006 (p = 4), 0.0019 (Euler). 2D: the face-integral form, measured at most 0.005.
- `test_global_conservation[law]` (through `_OperatorModel` and SSPRK3, the smoke configurations of section 4) and
  `test_limiter_preserves_means` (TVB with `M = 0` on the smooth data, which
  flags 4 or 5 cells): cell means unchanged to `assert_roundoff(scale = max |ub|, n_ops = 2 (p + 1))`; measured
  at most 4.4e-16.

### P07-C08 tests/unit/dg/test_limiter.py (unit)

`test_inactive_on_smooth[p][K]`, p in {1, 2, 3}, K in {16, 32, 64, 128, 256}: nodal data
`0.5 + sin 2 pi x + 0.3 cos(4 pi x + 0.7)`, `M = sup |u''|` computed by the test from the Fourier coefficients as
`(2 pi)^2 (1 + 0.3 * 4)` (an upper bound, section 3.15): the limiter returns its input bitwise
(`jnp.array_equal`) and flags no cell. Measured: 0 flags and bitwise equality at all 15 configurations; flags vs
`M / sup|u''|` (p = 2, K = 64): 0 -> 4, 1/24 -> 4, 1/12 -> 4, 1/6 -> 3, 1/3 -> 1, 1/2 -> 0, 2/3 -> 0, 1 -> 0
(K = 16 still flags one cell at 1/2 for p = 2 and 3, consistent with the derived bound 7/12 = 0.583; the test
uses 1).
Negative controls in the same file: `M = 0` (pure minmod) flags 4 or 5 cells at every level and changes the data
by 7.2e-2 (p = 1, K = 16) down to 3.2e-4 (K = 256), i.e. the clipping of smooth extrema the TVB modification
avoids; a step at `x = 1/2` is flagged (1 cell, p = 2, K = 64, `M = sup|u''|`). `test_mean_preserved`: as in C07.

## 9. Unit tests without a gate criterion (fast tier, coverage, hierarchy)

tests/unit/fem/{test_quadrature.py, test_elements.py, test_dofmap.py, test_space.py, test_assembly.py,
test_constraints.py, test_nitsche.py, test_poisson_unit.py, test_patch.py, test_supg_unit.py, test_stokes_unit.py,
test_inf_sup.py, test_navier_stokes.py}, tests/unit/linalg/test_sparse_direct.py, tests/unit/meshes/test_refine.py,
tests/unit/verification/test_exact_stokes.py, tests/unit/dg/{test_reference1d.py, test_reference2d.py,
test_mesh1d.py, test_mesh2d.py, test_dg_fluxes.py, test_operators.py, test_limiter.py, test_stepping.py,
test_dg_models.py, test_dg_cases.py} and tests/unit/registry/test_dg_rows.py, each following the D4 checklist
(hand value, shapes and dtypes, jit/eager, float32 stays float32, vmap where meaningful, invalid config raises,
`check_grads` where differentiable, no retrace). Unique basenames are used for new non-gate files (Phase 06
amendment 7); the gate-named files keep their `phase_gates.json` paths. Measured items:

| Test | Quantity | Scale | `n_ops` | Measured |
| --- | --- | --- | --- | --- |
| test_dofmap.py::test_vertex_boundary_matches_bc_weak | vertex subset of `boundary_dofs` vs `boundary_node_indices(mesh)` | none | none | exact (`jnp.array_equal`) by construction of both from `facet_cells` |
| test_space.py::test_measure_sums_to_area[p] | `|sum measure("dof") - area|` | area | `n_dofs` | 2.2e-16 on the three meshes above (P2); P2 vertex entries set to 0.0, all entries `>= 0` |
| test_stokes_unit.py::test_pspg_velocity_order | PSPG P1-P1, no slip, `u = curl(sin^2(pi x) sin^2(pi y))`, `p = cos(pi x) cos(pi y)`, N = 16, 32, 64, `expected = 2` | `||u||_L2` | `2 max_row_nnz` | 1.943 (local 1.919, 1.967); errors 5.70e-2 .. 3.86e-3 (pressure order 1.46 measured, not asserted) |
| test_navier_stokes.py::test_supg_pspg_consistency[nu] | residual of the exact linear solution `u = u0 + G x` (`tr G = 0`), `p` linear, `f = (u . grad) u + grad p`, unstructured 200 cells, nu in {1e-1, 1e-4} | per row, the summed magnitudes of the residual's terms; at least 1 here | `4 n_loc = 12` | momentum 7.2e-17 and 5.6e-17, continuity 3.0e-17 and 3.4e-16, so ratios at most 0.026 for any scale >= 1 |
| test_sparse_direct.py::test_matches_dense | `spsolve` path vs a dense solve on the P1 16 x 16 Poisson free block | `||A^{-1}||_inf max(|A||x| + |b|)` = 12.6 | `3 n_free = 675` | 1.5e-16, ratio 1.6e-5 |
| test_refine.py::test_red_refine | areas of children equal parent / 4 (exact in binary for midpoints), conformity (`facet_cells` at most two), `h` halves | parent area | 4 | structural; 50, 200, 800, 3200, 12800 cells measured |
| test_sparse_direct.py::test_batched_transforms_raise[transform] | `jax.vmap`, `jax.jacfwd`, `jax.jacrev`, `jax.hessian` of the SUPG objective of section 6 | none | none | all four raise `NotImplementedError` ("Batching rule for 'spsolve' not implemented"), `pytest.raises` |
| test_navier_stokes.py::test_solve_exact_linear_solution | `StabilizedNavierStokes.solve` with the Phase 02 Newton solver (optimistix, `ImplicitAdjoint`), zero start, on the exact linear solution of the row above (nu = 1e-1, unstructured 200 cells), inner linear solves by `SparseDirect`. Newton tolerances `rtol = 1e-12`, `atol = 1e-14` (solver settings, not assertion tolerances; Phase 05 amendment 13), `max_steps = 20`. Stopping rule: after the optimistix convergence test passes, one further Newton step is taken; the returned iterate is that step's result (equivalently, the loop also stops on an exactly zero update, which counts as converged). Assertions: (a) the discrete residual `R(u, p)` at the returned iterate at round-off, `assert_roundoff(max |R|, scale = max_i (sum of |terms| of row i), n_ops = 4 n_loc = 12)`; (b) the forward error `max |(u, p) - (u_exact, p_exact)|` against the stated Newton tolerance, `assert_positive([rtol max|(u, p)| + atol + roundoff_atol(2 max_row_nnz, s_fwd) - err], scale = max|(u, p)|)` with `s_fwd` the section 2.2 forward-error scale of the final Newton Jacobian (materialized in float64 NumPy); (c) the Newton step count is at most `max_steps` | residual scale `>= 1` | `12`; `2 max_row_nnz` | not prototyped; step 18 records the residual, the forward error, the step count and whether the extra step or the zero-update form stopped the loop |
| test_exact_stokes.py::test_momentum_residual[problem] | `max(|r_x|, |r_y|)` of `-div(2 eta eps(u)) + grad p - F` and `|div u|` at (0.2, 0.3), (0.7, 0.6), (0.45, 0.85), full stress divergence with `eta(x)` by nested `mpmath.diff` at `mp.dps = 40` | `|F|` at the point (0.071 to 0.89) | threshold `C_ROUNDOFF gamma_n |F|` with the 40-digit unit round-off `u = 1e-40` and `n = 100`, i.e. `1e-37 |F|` (formula of `cfdlab.testing.tolerances` with `u` replaced; asserted by `assert_positive([tol - r], scale = |F|)`, since the helpers take NumPy dtypes) | SolCx 0, 1.1e-41, 4.3e-42; SolKz 8.6e-42, 6.9e-41, 2.3e-41; divergence 0 everywhere; worst ratio 7.8e-4 (SolKz at (0.7, 0.6)) |
| test_reference2d.py::test_vandermonde_condition[p] | `cond(V)`, p = 1..8 | none | none | 2.00 .. 13.97 (p = 1..8), asserted `< 20` by `assert_positive([20 - cond], scale = 20)`; `order = 9` raises ValueError |
| test_dg_cases.py::test_smoke_case_runtime | each claimed CATALOG case | | | 0.51 to 1.89 s per case, measured under load (section 4); asserted `<= 10 s` |

## 10. Prototype measurements (design evidence)

Prototypes ran in the worktree's `.scratch/` (deleted before this commit) with the pinned stack (jax 0.12.0.1,
SciPy 1.18.1, NumPy 2.5.5, SymPy 1.14.0, x64). FEM: NumPy/SciPy float64 with the formulas of section 3; JAX for the
matrix-free comparison, `SparseDirect` and its AD; DG: NumPy for orders and identities, JAX models run through the
repository's `CATALOG`, `SSPRK3`, `RK4` and `integrate` for rows, runtimes and Taylor tests. Findings that fixed the
design:

1. Quadrature: Golub-Welsch Gauss-Jacobi rules reproduce every monomial up to `2n - 1` within 0.46 of tolerance;
   the `x^{2n}` defect equals `int pi_n^2` at round-off; the conical rule fails on `eta^{2n}` by at least 336
   tolerances (n <= 10).
2. Patch tests pass at 0.0025 of tolerance or better on a distorted patch; mass sums to area, stiffness rows sum to
   zero, symmetry and one zero eigenvalue hold on every mesh family.
3. Matrix-free equals assembled at 0.0084 and 0.0038 of tolerance (JAX, P1 and P2, variable conductivity).
4. Poisson orders within 0.025 of `p + 1` (L2) and 0.03 of `p` (H1) on every family; Nitsche (`gamma = 10`)
   within 0.06 and consistent at round-off.
5. SUPG consistent at round-off for P1 and P2; P1 nodally exact (4.3e-15) at cell Peclet up to 3.1e6 when the
   boundary rows are Dirichlet; natural boundary rows on the Freudenthal mesh break the 1D reduction (overshoot
   0.2); P2 overshoots 0.455.
6. Taylor-Hood: one pressure mode and `beta_h` constant to 0.7 percent (no slip) under refinement; P1-P1 has 8 / 4
   spurious modes and `beta_h ~ h`; PSPG restores the single mode.
7. SolCx / SolKz: derived exact solutions verified; pinned-pressure solves 13 times faster than bordered at
   N = 48; orders as in section 8 (SolCx pressure 0.505, the jump-limited rate; with a pressure space split at the
   interface the pressure order is 2.006 and the velocity unchanged to five digits, open question 2).
8. DG 1D: optimal orders need p-dependent levels (p = 1 is pre-asymptotic up to K = 64); energy identity and
   elementwise conservation at round-off for advection, Burgers and Euler; SSPRK3 decreases the upwind energy at
   every step for cfl up to 0.5; central drift order 3.
9. DG 2D (warp and blend, alpha = 0): orders 2.042, 3.039, 3.978; identities at round-off; the 2D row costs
   0.5 to 0.7 s per CATALOG case.
10. Limiter: inactive (bitwise) on smooth data at `M = sup|u''|` for every p and K tested; `M = 0` clips extrema;
    means preserved to 4.4e-16.
11. AD: DG Taylor slopes 1 and 2 with checkpointed gradients equal to the plain ones (0.0, 1D and 2D); SUPG
    Taylor `p1 = 2.0006` through the nonsymmetric `SparseDirect`; the Burgers row needs
    `h0 = 1e-4`; `SparseDirect` gives `|jvp - vjp| <= 2.2e-19` and clean slopes through load, coefficients and node
    coordinates, and through the transposed pattern.
12. `energy_budget` fails for DG with SSPRK3 (closure order 2.994 instead of 2), so it is not claimed;
    `dt_independence` needs `dt` near the stability limit to clear the floor (`ops_per_step` counts every flop).

## 11. Reference keys

| Key | Criterion | Status now | Route | Plan |
| --- | --- | --- | --- | --- |
| `zhong1996_solcx` (split: `solcx`, `solkz`) | P07-C06 | UNVERIFIED (seed; source string "Zhong, Phys. Earth Planet. Inter. (1996)", locator "SolCx/SolKz analytic solutions (derive and check)") | rule 1 (derivable): the expected fields follow analytically from the problem definitions | provenance-auditor (step P), below |

Step P records, for each leaf, `status = "VERIFIED"`, `method = "derived"`, and:

- `zhong1996_solcx.solcx`: `source` = Zhong 1996, Geophys. J. Int. 124, 18-28 (doi:10.1111/j.1365-246X.1996.tb06349.x;
  Crossref confirms GJI, not Phys. Earth Planet. Inter., so the seed source string is corrected) and Duretz, May,
  Gerya and Tackley 2011, Geochem. Geophys. Geosyst. 12(7) (doi:10.1029/2011GC003567; open copy doi:10.3929/ethz-c-000038797);
  `locator` = Duretz et al. 2011 section 4.1.1, eqs. 36-38 (domain, free slip, `F = (0, -sin(pi y) cos(pi x))`,
  `eta = 1 | 1e6` at `x = 1/2`) and Zhong 1996 section 2, eq. 25 (single-mode forcing, propagator method); `quote` =
  the derivation of section 3.11 (the ODE, the eight conditions, the mpmath solve) as text; `value` = the derived
  `u_y(0.25, 0.5) = 6.26791937e-4` (printed from the 40-digit computation); `band` = nan, `band_kind` = "published"
  (unused: the test reads nothing from the entry).
- `zhong1996_solcx.solkz`: `source` = Duretz et al. 2011 and Revenaugh and Parsons 1987, Geophys. J. Int. 90(2),
  349-368 (doi:10.1111/j.1365-246X.1987.tb00731.x, the exponential-viscosity solution Duretz cites);
  `locator` = Duretz et al. 2011 section 4.1.2, eqs. 39-40 (`F = (0, -sin(2y) cos(3 pi x))`, `eta = exp(2By)`,
  contrast 1e6) and Revenaugh and Parsons 1987 section 2, eqs. 4 to 7 (`eta(z) = eta_0 exp(gamma z)`, the
  stream-function equation with the `2 gamma` and `gamma^2` terms, and its horizontal Fourier transform, a
  constant-coefficient fourth-order ODE per wavenumber after division by `eta`: the structure the SolKz derivation
  uses); `quote` = the derivation of section 3.11; `value` = `u_y(0, 0.5) = -2.46460045e-6`.

Sources read for this contract (2026-11-23): Duretz et al. 2011 pages 11 and 12 (eqs. 36 to 40, rendered from the
ETH Research Collection PDF; the AGU pages answered HTTP 403); Zhong 1996 pages 19 and 20 (scanned PDF served by
the OUP article page; eqs. 1 to 26); Revenaugh and Parsons 1987 pages 350 and 351 (scanned PDF served by the OUP
article page; eqs. 1 to 7); the ASPECT manual SolCx page (documentation text only, no code) states the same
viscosity law and free-slip conditions but prints the density as `sin(pi x_1) cos(pi x_2)`, which disagrees with
Duretz eq. 37 and with the single-mode form of Zhong eq. 25; the contract follows the primary sources and the
auditor records the discrepancy in `notes`. If the auditor cannot re-read a source, rule 2 applies: the leaf stays
UNVERIFIED, BLOCKERS.md gets an entry and `gate.py --block 07 P07-C06 --kind reference`; the test still derives its
values and must pass.

Seed-test bookkeeping in the same step P commit (tests/harness/test_provenance.py): `VERIFIED_KEYS` gains
`"zhong1996_solcx.solcx": "derived"` and `"zhong1996_solcx.solkz": "derived"`, `ADDED_KEYS` the two leaves,
`SPLIT_KEYS` `zhong1996_solcx`. The split happens even if a leaf stays UNVERIFIED (the leaf set must match exactly).
`phase_gates.json` keeps the key name `zhong1996_solcx`, which counts as VERIFIED only when both leaves are
(gate.py split-key rule). Step P runs serially with any other phase's step P, and runs
`uv run pytest tests/harness/test_provenance.py -q` and `uv run python scripts/guard_tests.py` before committing.

No other key: every other expected value is derived inside its test (exact quadrature integrals, Gauss remainders,
polynomial fields, the 1D advection-diffusion solution, translates for DG, closed-form `M` bounds).

## 12. Algorithm references (DOIs checked 2026-11-23)

Each DOI below returned `responseCode 1` from `https://doi.org/api/handles/<doi>`, and its Crossref (DataCite for
the ETH copy) record shows the cited title and authors:

- Golub and Welsch 1969 (Gauss rules): doi:10.1090/S0025-5718-69-99647-1; Duffy 1982 (collapsed coordinates):
  doi:10.1137/0719090; Dunavant 1985 (triangle rules, background): doi:10.1002/nme.1620210612.
- Taylor, Simo, Zienkiewicz and Chan 1986 (patch test): doi:10.1002/nme.1620220105.
- Ern and Guermond 2004: doi:10.1007/978-1-4757-4355-5; Brenner and Scott 2008: doi:10.1007/978-0-387-75934-0;
  Elman, Silvester and Wathen 2014: doi:10.1093/acprof:oso/9780199678792.001.0001.
- Nitsche 1971: doi:10.1007/BF02995904.
- Brooks and Hughes 1982 (SUPG): doi:10.1016/0045-7825(82)90071-8; Christie, Griffiths, Mitchell and Zienkiewicz
  1976 (optimal upwinding): doi:10.1002/nme.1620100617; Tezduyar and Park 1986 (element length):
  doi:10.1016/0045-7825(86)90003-4.
- Hughes, Franca and Balestra 1986 (PSPG): doi:10.1016/0045-7825(86)90025-3; Tezduyar 1991 (SUPG/PSPG
  Navier-Stokes): doi:10.1016/S0065-2156(08)70153-4.
- Taylor and Hood 1973: doi:10.1016/0045-7930(73)90027-3; Brezzi 1974: doi:10.1051/m2an/197408R201291; Boffi, Brezzi
  and Fortin 2013: doi:10.1007/978-3-642-36519-5; Malkus 1981 (inf-sup eigenproblem):
  doi:10.1016/0020-7225(81)90013-6; Chapelle and Bathe 1993 (inf-sup test): doi:10.1016/0045-7949(93)90340-J.
- Zhong 1996: doi:10.1111/j.1365-246X.1996.tb06349.x; Revenaugh and Parsons 1987:
  doi:10.1111/j.1365-246X.1987.tb00731.x; Duretz, May, Gerya and Tackley 2011: doi:10.1029/2011GC003567 (open copy
  doi:10.3929/ethz-c-000038797); Kronbichler, Heister and Bangerth 2012 (SolCx/SolKz with Q2Q1, background):
  doi:10.1111/j.1365-246X.2012.05609.x.
- Hesthaven and Warburton 2008: doi:10.1007/978-0-387-72067-8; Warburton 2006 (warp and blend):
  doi:10.1007/s10665-006-9086-6.
- Cockburn and Shu 1989 (TVB RKDG II): doi:10.1090/S0025-5718-1989-0983311-4; Cockburn, Lin and Shu 1989 (RKDG
  III, systems): doi:10.1016/0021-9991(89)90183-6; Cockburn and Shu 1998 (RKDG V): doi:10.1006/jcph.1998.5892;
  Cockburn and Shu 2001 (review): doi:10.1023/A:1012873910884; Shu 1987 (TVB): doi:10.1090/S0025-5718-1987-0890256-5.
- Shu and Osher 1988 (SSPRK3): doi:10.1016/0021-9991(88)90177-5; Gottlieb, Shu and Tadmor 2001:
  doi:10.1137/S003614450036757X; Sun and Shu 2019 (strong stability of RK3): doi:10.1137/18M122892X.
- Higham 2002: doi:10.1137/1.9780898718027; Patera 1984 (spectral element, the GLL reuse):
  doi:10.1016/0021-9991(84)90128-1.
- Hughes 2000, The Finite Element Method (Dover, ISBN 978-0-486-41181-1, no DOI; cited by Phase 01 for isoparametric
  maps).

GPL: no code from jax-fem, FEniCS, ASPECT, Underworld or any other GPL/LGPL project was read or copied; the ASPECT
page read was documentation text. No external oracle is used in Phase 07 (`gpl_oracles = ()` on every row); every
expected value is derived. Libraries used in-process are BSD/MIT/Apache (SciPy SuperLU through JAX's own
`spsolve` callback, mpmath, SymPy).

## 13. Interface proposals, dependencies and Phase 7F

Core interfaces: none. Fits as they are: `FunctionSpace`, `DGMesh1D` and `DGTriangleMesh` implement `AbstractMesh`
(`cells` is the gather map, as `SEMMesh`); `NitscheDirichlet` implements `AbstractBoundaryCondition` (kind
`"weak"`, `residual` returns a length-`n_dofs` vector, `pad` raises by design); `SparseDirect` implements
`AbstractLinearSolver`; `LimitedSSPRK3` implements `AbstractTimeStepper`; the DG models implement `AbstractModel`
(entropy through the structural `EntropyModel` protocol); `CentralFlux` implements Phase 03's
`AbstractNumericalFlux`. New abstract classes live in their packages: `cfdlab.fem.forms.AbstractForm`,
`cfdlab.dg.models.AbstractDGModel1D`, `cfdlab.dg.stepping.AbstractLimitedModel`. Dependencies: none added
(`jax.experimental.sparse.linalg.spsolve` is part of the pinned jax; SciPy, SymPy and mpmath are locked).

Phase 7F (partitioned FSI, depends on 05 and 07) will reuse, without Phase 07 building anything for it:

- node coordinates as a differentiable leaf of every form (shape derivatives measured in section 6), which is what
  ALE mesh motion by harmonic extension needs: a vector `DiffusionForm` solve with the interface displacement as
  Dirichlet data;
- `AbstractForm.element_apply` for linear forms; a nonlinear St. Venant-Kirchhoff structure needs a residual-form
  sibling (`AbstractResidualForm` with `element_residual(ue, params)` and the tangent by `jax.jacfwd`), proposed by
  the 7F contract, not here;
- `DirichletConstraint.reaction` (consistent interface tractions as reaction forces at constrained dofs) for the
  fluid load on the structure;
- `SparseDirect` with implicit adjoints for the inner solves of an optimistix fixed point with `ImplicitAdjoint`;
  the Stokes and Navier-Stokes AD claim (open question 3) must be measured by 7F or by an amendment here;
- a time-dependent FEM model (`M du/dt = -K u + f` with `SparseDirect` mass solves inside an implicit Phase 02
  stepper) does not exist in Phase 07; 7F adds it with its own registry row.

## 14. Merge coordination

| Shared file | Phase 07 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | one appended line `*DG_ROWS,` in `ALL` (step 25) and `from cfdlab.dg.cases import DG_ROWS` at its sorted position | multi-writer, append-only (docs/decisions/interfaces.md ruling): no existing line edited or reordered; the conductor merges serially and runs the fast tier after each merge; keys `dg1d.*`, `dg2d.*` are disjoint from every other family |
| tests/unit/registry/test_dg_rows.py | created by step 25; counts only `family="dg"` rows (5) | single writer (Phase 07) |
| src/cfdlab/registry/admodes.py | none (read-only, Phase 03) | |
| src/cfdlab/references/registry.toml, tests/harness/test_provenance.py | step P: `zhong1996_solcx` split into two leaves and `VERIFIED_KEYS`, `ADDED_KEYS`, `SPLIT_KEYS` updated in the same commit | step Ps of different phases run one after another under the conductor |
| docs/decisions/index.md | `phase07-contract-amendments` appended to the toctree (step 0) | append-only; other phases' entries kept |
| docs/decisions/invariants.md | one appended entry "Phase 07 DG claims" (step 0): the claim set of section 4, the `energy_budget` closure finding and the runtime measurements under the 2026-11-23 ruling | append-only, dated heading |
| src/cfdlab/testing/invariants.py, tests/unit/testing/test_invariants.py, src/cfdlab/testing/fixtures.py | none | CATALOG unchanged |
| tests/invariants/test_generated_invariants.py | none (picks up the 7 new cases) | budget and stop-and-amend rule of section 4 |
| tests/ad/ | new files test_dg_ad.py, test_fem_ad.py | Phase 07 single writer; Phase 03's test_taylor.py selects `FV1D_MODELS` keys only (Phase 03 amendment 17), so DG rows do not enter it |
| src/cfdlab/linalg/ (new sparse_direct.py), src/cfdlab/meshes/ (new refine.py), src/cfdlab/verification/exact/ (new stokes.py) | new modules only; no Phase 01, 02 or 05 file edited | exports added by the conductor to the package `__init__` files |
| src/cfdlab/fv/ | none (imported read-only: laws, fluxes) | Phase 03 owns it; Phase 04 may extend it, never rename |
| src/cfdlab/sem/ | none (imports `gll_nodes_weights`, `legendre`) | Phase 06 owns it |
| NOTICE, docs/api/index.md, package `__init__` files, PROGRESS.md | references and exports returned by workers | conductor only |
| pyproject.toml, uv.lock, scripts/vast/queue.txt | none | no dependency, no gpu criterion |

## 15. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `07/<module>: ...`. Steps run in parallel worktrees from main, at most 3
at a time; within a wave no two steps edit the same file.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: stub docs/decisions/phase07-contract-amendments.md (title only) and its toctree line in docs/decisions/index.md; docs/decisions/invariants.md entry (section 14). Check `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: the two `zhong1996_solcx` leaves and the seed-test sets (section 11) | contract OK; no other step P running |
| 1 | fem/quadrature.py, tests/unit/fem/test_quadrature.py (C01 part) | none |
| 2 | fem/elements.py, test_elements.py (C01 part) | none |
| 3 | meshes/refine.py, tests/unit/meshes/test_refine.py | none |
| 4 | linalg/sparse_direct.py, tests/unit/linalg/test_sparse_direct.py | none |
| 5 | fem/dofmap.py, test_dofmap.py | 2 |
| 6 | verification/exact/stokes.py, tests/unit/verification/test_exact_stokes.py | none |
| 7 | fem/space.py, test_space.py | 1, 2, 5 |
| 8 | fem/forms.py, tests/unit/fem/test_assembly.py (P07-C02) | 4, 7 |
| 9 | fem/constraints.py, test_constraints.py | 4, 7 |
| 10 | fem/poisson.py, test_poisson_unit.py, test_patch.py (C01 part) | 8, 9, 12 (`boundary = "nitsche"` uses fem.nitsche) |
| 11 | fem/supg.py, test_supg_unit.py | 8, 9 |
| 12 | fem/nitsche.py, test_nitsche.py | 8 |
| 13 | fem/stokes.py, test_stokes_unit.py (PSPG order) | 8, 9 |
| 14 | tests/unit/fem/test_inf_sup.py (P07-C05) | 13 |
| 15 | tests/verification/fem/test_poisson_order.py (P07-C03) | 3, 10, 12 |
| 16 | tests/verification/fem/test_supg.py (P07-C04) | 11 |
| 17 | tests/verification/fem/test_solcx.py (P07-C06) | 6, 13 |
| 18 | fem/navier_stokes.py, test_navier_stokes.py | 13 |
| 19 | dg/reference1d.py, dg/mesh1d.py, tests/unit/dg/test_reference1d.py, test_mesh1d.py | none |
| 20 | dg/reference2d.py, dg/mesh2d.py, test_reference2d.py, test_mesh2d.py | 1 |
| 21 | dg/fluxes.py, dg/operators.py, test_dg_fluxes.py, test_operators.py | 19, 20 |
| 22 | dg/limiters.py, tests/unit/dg/test_limiter.py (P07-C08) | 19 |
| 23 | dg/stepping.py, test_stepping.py | 22 |
| 24 | tests/verification/dg/test_dg_order.py, test_dg_energy.py, test_dg_conservation.py (P07-C07), and tests/verification/dg/conftest.py (the `operator_model` fixture, below; step 24 is its only writer) | 21, 22 |
| 25 | one commit, one worker: dg/models.py, dg/cases.py, the two appended lines of registry/entries.py, tests/unit/dg/test_dg_models.py, test_dg_cases.py, tests/unit/registry/test_dg_rows.py; measures test_generated_invariants.py (stop-and-amend, section 4) | 21, 22, 23 |
| 26 | tests/ad/test_dg_ad.py | 25 |
| 27 | tests/ad/test_fem_ad.py | 10, 11 |

Waves (at most 3 workers, every dependency in an earlier wave): A = {1, 2, 3}; B = {4, 5, 6}; C = {7, 19, 20};
D = {8, 9, 22}; E = {11, 12, 13}; F = {10, 21, 23}; G = {14, 15, 16}; H = {17, 18, 24}; I = {25, 27}; J = {26}.
Review 1 asked for step 12 in wave D; step 12 depends on step 8 (`NitscheDirichlet.bilinear` returns an
`AbstractForm`), which is itself in wave D, so step 12 runs in the first wave after it (E) and step 10, which now
depends on 12, moves to wave F. Step 24's time-stepped tests (orders with `RK4`, the SSPRK3 energy tests, global
conservation) need an `AbstractModel`; they use a test-local final wrapper `_OperatorModel(AbstractModel)` defined in
tests/verification/dg/conftest.py and exposed by the fixture `operator_model`, which returns the factory
`make(operator) -> _OperatorModel` (`explicit_rhs = operator.rhs`, `implicit_rhs = 0`, `conserved_totals =
operator.totals`, metadata of a non-registered key). A helper module would not be importable: pytest runs with
`--import-mode=importlib` and `pythonpath = ["tests/harness"]`, so test files cannot import a sibling module, while
conftest fixtures are injected by pytest; pyproject.toml is unchanged. Step 24 is the only writer of that conftest.
The wrapper is used instead of step 25's models, so step 24 does not
wait for step 25. The hierarchy test walks only classes whose module starts with `cfdlab` (measured in
tests/unit/core/test_class_hierarchy.py), as for Phase 06's test-local `ToyDecay`. The global-conservation check of
the registered rows is the generated `conservation` case (step 25).
Step 0 precedes wave A; step P runs beside the waves and gates nothing (P07-C06 derives its values; the block
route of section 11 applies only if a leaf stays UNVERIFIED). No file has two writers inside Phase 07. Then the
reviewer pass, `gate.py --check 07`, the verifier.

## 16. How the phase closes

- `gate.py --check 07` must show C01 to C08 passing on CPU. Slow-marked tests (C05 N = 32, C06, the 2D DG orders)
  run in the gate because `gate.py --check` applies no marker filter.
- P07-C06 lists `zhong1996_solcx`. Expected: both leaves VERIFIED by derivation at step P, so the gate is `passed`.
  If step P cannot record a source, the criterion is reference-blocked (`--kind reference`, BLOCKERS.md), the test
  still passes, and `gate.py --mark 07` gives `passed_with_blocks` (green for Phase 7F under human standing rule 3).
- No gpu, openfoam or other pending criterion; nothing is queued.

## 17. Risks and open questions (rulings of contract review 1)

1. Generated-invariants budget. Ruled by the conductor (docs/decisions/invariants.md, 2026-11-23): at most 10 s
   per case and at most +15 s per phase, idle-measured against a same-session baseline. The minimal claim set
   (7 cases, 7.02 s measured under load) is kept; step 25 measures it idle (section 4).
2. SolCx pressure order 1/2. Continuous Taylor-Hood pressure cannot represent the pressure jump at `x = 1/2`, so the
   expected pressure order is the approximation rate of a jump (measured 0.505), while velocity is optimal.
   Recommendation: accept "3, 2, 1/2" as the SolCx expected orders, with the isoviscous control and SolKz showing
   pressure order 2. Alternative (not built): a pressure space discontinuous across a material interface (measured
   pressure order 2.006, velocity unchanged). Ruled: accepted; the interface-split pressure is tagged `# PHASE2:`
   in `fem/stokes.py`.
3. Stokes and Navier-Stokes AD are not claimed: the `SparseDirect` mechanism is measured on Poisson and on a
   generic nonsymmetric operator, but no Stokes Taylor test was prototyped. Recommendation: Phase 7F measures and
   claims it (it needs it for the fluid adjoint). Ruled: accepted; no Stokes or Navier-Stokes AD claim appears
   anywhere in Phase 07 (section 6 lists them as not claimed).
4. SUPG P2 overshoot (0.455 with the coth `tau`). Recommendation: claim P1 oscillation-free only (the classical
   result) and P2 consistency; P2 shock-capturing (SOLD) is out of scope. Ruled: accepted.
5. 2D DG is linear advection only (upwind and central fluxes). Appendix F's "Rusanov/HLLC" is met by the 1D rows
   (Rusanov for Burgers, HLLC for Euler, reusing Phase 03). A 2D Euler DG needs a rotated 2D HLLC that Phase 04
   builds for its finite-volume solver. Ruled: accepted; `# PHASE2:` tags on 2D Euler DG (dg/operators.py) and
   on 2D limiting (dg/limiters.py).
6. Navier-Stokes SUPG/PSPG ships the residual, its consistency test and a `solve` through the injected Phase 02
   nonlinear solver, without a convergence test: a Kovasznay study was not prototyped. Recommendation: no gate
   criterion depends on it; add the Kovasznay order test by amendment with measurements when 7F needs NS.
   Ruled: accepted, plus `test_navier_stokes.py::test_solve_exact_linear_solution` (step 18), specified in
   section 9; step 18 records the measured magnitudes and which stopping form it used in the amendments file (not
   prototyped here).
7. `SparseDirect` relies on `jax.experimental.sparse.linalg.spsolve` (CPU: SciPy callback, no `vmap`;
   experimental API). Recommendation: accept for Phase 07 (Phase 02 `DenseLU` and Krylov solvers stay injectable);
   a jax upgrade that changes the API is caught by test_sparse_direct.py. Ruled: accepted, subject to the
   review-1 changes now in section 3.6 (`values` field, `stop_gradient` inside `solve`, batched transforms raise).
8. Warp and blend with `alpha = 0` (no tabulated optimization constant, so nothing is remembered); measured
   `cond(V)` at most 13.97 for p <= 8. Ruled: accepted with the order cap; the module raises for `order > 8`.
9. `zhong1996_solcx` source string and secondary-source discrepancy (section 11). Recommendation: the auditor
   corrects the journal (GJI) and records the ASPECT density discrepancy in `notes`; Duretz eqs. 36 to 40 and Zhong
   eq. 25 are the definitions; Revenaugh and Parsons eqs. 4 to 7 the SolKz method. Ruled: accepted.
10. Phase 03 and Phase 06 code reuse. DG imports `cfdlab.fv.laws` and `cfdlab.fv.riemann.fluxes` (Phase 03 is
    `passed_with_blocks`; its blocks are reference blocks on the Toro tables, not on the flux code) and
    `cfdlab.sem.gll` (Phase 06, `passed`), while `phase_gates.json` lists only `02` as a dependency.
    Recommendation (accepted in review 1): code on main, not a gate dependency; the DG tests depend on no Toro key.
11. Runtimes: C05 N = 32 (7 to 10 s), C06 (SolCx N = 64 10.1 s, SolKz N = 64 8.8 s solve) and the 2D DG order test
    are `slow`, as are the Q1/Q2 and Nitsche cases of C03. Ruled: accepted; `gate.py --check` runs them.
12. Largest order deviations against the 0.15 slack: 1D DG p = 1 (0.095, hence K = 64 to 256), P1 unstructured
    Nitsche L2 (0.057), SolKz u L2 (0.041), 2D DG p = 2 (0.039). Mitigation: the levels are fixed here; any change is an amendment with measurements, never a retry. Ruled: accepted.
