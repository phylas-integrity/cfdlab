"""Implicit differentiation through linear and nonlinear solves (criterion P02-C11).

Each case defines a scalar loss ``J(theta) = mean(u(theta)^2)`` through one solve and checks two laws.

1. Taylor's theorem: for a gradient ``g`` that is the true derivative of ``J``, the remainders
   ``r0(h) = |J(theta + h d) - J(theta)|`` and ``r1(h) = |J(theta + h d) - J(theta) - h g.d|`` decay as
   ``O(h)`` and ``O(h^2)`` (``assert_taylor_slopes``, ``hs = 1e-2 / 2^k``, ``k = 0..4``, ``d`` from
   ``jax.random.key(2)``, ``scale = |J(theta)|``). The finite differences ``J(theta + h d) - J(theta)``
   therefore match the implicit gradient.
2. Implicit, not unrolled, reverse mode (conductor rule for step 28): at the top level of
   ``cfdlab.testing.jaxprs.backward_jaxpr`` (call wrappers such as ``jit`` and ``custom_jvp_call`` inlined)
   there is no ``scan`` and no ``while``, and there are 2 solve primitives (``linear_solve`` for lineax-based
   solvers, ``custom_linear_solve`` for multigrid): the forward solve and its adjoint, because
   ``backward_jaxpr`` includes the forward pass (docs/decisions/phase02-contract-amendments.md item 1). The
   recursive ``eqn_count`` is the same for two iteration limits. Multigrid: every nested ``scan`` and
   ``while`` sits inside a solve primitive's sub-jaxpr. Newton and JFNK: the single top-level ``while`` is the
   forward Newton loop (equal to the forward-only jaxpr's, its Newton solves inside it), not inside the
   adjoint solve, so 1 solve is at the top level. FFT: no solve primitive and no loop. A
   Python-unrolled damped Jacobi solve is the negative control: its
   equation count grows with the iteration count and check 2 fails for it.

Implicit differentiation of ``A(theta) u = b(theta)`` gives ``du = A^{-1} (db - dA u)`` and of a root of
``F(u, theta) = 0`` gives ``du = -F_u^{-1} F_theta dtheta`` (implicit function theorem; Rader, Lyons and
Kidger 2023 for the lineax primitive). Scope exception: this file parametrizes over solver configurations,
not ``registry.select`` (docs/decisions/solvers.md entry (vii)). Contract: docs/design/phase-02.md section 10
P02-C11; operators from P02-C07 (advection-diffusion) and section 4.1 (``PoissonProblem``), Bratu from
``cfdlab.testing.problems``.

References
----------
- Rader, J., Lyons, T. and Kidger, P. (2023), Lineax: unified linear solves and linear least-squares in JAX
  and Equinox, arXiv:2311.17283.
- Kelley, C. T. (2003), Solving Nonlinear Equations with Newton's Method, SIAM. doi:10.1137/1.9780898718898
- Knoll, D. A. and Keyes, D. E. (2004), Jacobian-free Newton-Krylov methods: a survey of approaches and
  applications, J. Comput. Phys. 193, 357-397. doi:10.1016/j.jcp.2003.08.010
"""

from collections import Counter
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from cfdlab.bc.ghost import Dirichlet, GhostBC
from cfdlab.core.field import make_field
from cfdlab.fd.derivative import Derivative
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG, GMRES, BiCGStab
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import JFNK, NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.jaxprs import backward_jaxpr, eqn_count, primitive_counts
from cfdlab.testing.problems import bratu_residual
from cfdlab.testing.tolerances import assert_taylor_slopes

pytestmark = pytest.mark.ad

# requested solver tolerances (they configure solvers, they are not assertion tolerances)
LINEAR_RTOL = 1.0e-13  # contract: 1e-13 for linear solves
LINEAR_ATOL = 0.0
# GMRES: absolute tolerance. With the relative setting LINEAR_RTOL (also 1e-12) and zero absolute tolerance the
# adjoint (transpose) solve of the GMRES case stops with "iterative breakdown" (componentwise criterion on a
# cotangent with tiny entries; the mechanism of docs/decisions/solvers.md (iii)), also at restart 256; the
# absolute setting below converges (accepted by the conductor).
GMRES_RTOL = 0.0
GMRES_ATOL = 1.0e-13
NEWTON_TOL = 1.0e-11  # dense Newton, rtol = atol (section 5.1: 1e-13 does not terminate on Bratu)
JFNK_NEWTON_TOL = 1.0e-10  # P02-C10 configuration
JFNK_KRYLOV_RTOL = 0.0  # absolute inner tolerance (decision solvers.md (iii))
JFNK_KRYLOV_ATOL = 1.0e-12
JFNK_ADJOINT_RTOL = 1.0e-10
JFNK_ADJOINT_ATOL = 1.0e-14
RESTART = 50
STAGNATION_ITERS = 50

# iteration limits compared by check 2 (contract P02-C11)
KRYLOV_LIMITS = (100, 1000)
MULTIGRID_LIMITS = (10, 100)
NEWTON_LIMITS = (16, 256)
JACOBI_ITERS = (5, 10)  # negative control
JACOBI_WEIGHT = 2.0 / 3.0

# problem data
N = 16
N_NEWTON = 8
SHIFT = 3.0  # Helmholtz shift s
NU = 0.05  # P02-C07 advection-diffusion
ADVECTION = (1.0, 0.5)
LAM_JFNK = 6.5
LAM_NEWTON = 6.5
LAM_ONE_STEP = 6.0
SOURCE_WIDTH = 4.0  # c in the multigrid / FFT source exp(-c |x - x_c|^2)
TAYLOR_HS = [1.0e-2 / 2**k for k in range(5)]
SPD_TAGS: frozenset[object] = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
NO_TAGS: frozenset[object] = frozenset()
D = "dirichlet"

Loss = Callable[[jax.Array], jax.Array]


def _problem(n: int) -> PoissonProblem:
    """Cell-centered ``-Lap_h`` on ``(n, n)`` cells of ``[0, 1]^2``, homogeneous Dirichlet, ``sigma = 0``."""
    grid = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=grid, kinds=((D, D), (D, D)), sigma=0.0)


def _zero(x: Any, t: Any, params: Any) -> jax.Array:
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


def _random_rhs(n: int) -> jax.Array:
    """P02-C07 right-hand side ``jax.random.normal(jax.random.key(0), (n, n))``."""
    return jax.random.normal(jax.random.key(0), (n, n))


def _source(problem: PoissonProblem, c: jax.Array) -> jax.Array:
    """Smooth source ``exp(-c |x - (1/2, 1/2)|^2)`` at cell centers; ``c`` is the shape parameter."""
    xy = problem.grid.coordinates("cell")
    r2 = (xy[..., 0] - 0.5) ** 2 + (xy[..., 1] - 0.5) ** 2
    return jnp.exp(-c * r2)


def _helmholtz_op(problem: PoissonProblem, s: jax.Array, like: jax.Array) -> lx.FunctionLinearOperator:
    """``u -> -Lap_h u + s u`` (symmetric positive definite for ``s > 0``), tagged for CG."""
    return lx.FunctionLinearOperator(lambda u: problem.apply(u) + s * u, jax.eval_shape(lambda: like), tags=SPD_TAGS)


def _advection_diffusion_op(problem: PoissonProblem, w: jax.Array, like: jax.Array) -> lx.FunctionLinearOperator:
    """P02-C07 operator ``nu (-Lap_h u) + w sum_d a_d upwind_d(u)`` with wind scale ``w`` (nonsymmetric)."""
    grid = problem.grid
    bc = GhostBC(rules=tuple((Dirichlet(_zero), Dirichlet(_zero)) for _ in range(2)), order=2)

    def apply(u: jax.Array) -> jax.Array:
        field = make_field(u[..., None], grid, "cell", ("u",))
        out = NU * problem.apply(u)
        for d in range(2):
            out = out + w * ADVECTION[d] * Derivative(UpwindDifference(1, d, +1), bc)(field, 0.0, None).data[..., 0]
        return out

    return lx.FunctionLinearOperator(apply, jax.eval_shape(lambda: like))


def _krylov(name: str, limit: int) -> CG | GMRES | BiCGStab:
    if name == "cg":
        return CG(rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_steps=limit)
    if name == "gmres":
        return GMRES(
            rtol=GMRES_RTOL, atol=GMRES_ATOL, max_steps=limit, restart=RESTART, stagnation_iters=STAGNATION_ITERS
        )
    return BiCGStab(rtol=LINEAR_RTOL, atol=LINEAR_ATOL, max_steps=limit)


def _loss_of(u: jax.Array) -> jax.Array:
    return jnp.mean(u**2)


def _helmholtz_loss(solver_of: Callable[[int], Any]) -> Callable[[int], Loss]:
    """``J(s, beta) = mean(u^2)``, ``(-Lap_h + s) u = (1 + beta) b``, ``b`` the P02-C07 random rhs."""
    problem = _problem(N)
    b = _random_rhs(N)

    def make(limit: int) -> Loss:
        solver = solver_of(limit)

        def loss(theta: jax.Array) -> jax.Array:
            op = _helmholtz_op(problem, theta[0], b)
            return _loss_of(solver.solve(op, (1.0 + theta[1]) * b).value)

        return loss

    return make


def _advection_loss(name: str) -> Callable[[int], Loss]:
    """``J(w, beta) = mean(u^2)`` with the advection-diffusion operator and rhs ``(1 + beta) b``."""
    problem = _problem(N)
    b = _random_rhs(N)

    def make(limit: int) -> Loss:
        solver = _krylov(name, limit)

        def loss(theta: jax.Array) -> jax.Array:
            op = _advection_diffusion_op(problem, theta[0], b)
            return _loss_of(solver.solve(op, (1.0 + theta[1]) * b).value)

        return loss

    return make


def _poisson_rhs_loss(solver_of: Callable[[PoissonProblem, int], Any]) -> Callable[[int], Loss]:
    """``J(beta, c) = mean(u^2)``, ``-Lap_h u = (1 + beta) exp(-c |x - x_c|^2)`` (fixed operator)."""
    problem = _problem(N)

    def make(limit: int) -> Loss:
        solver = solver_of(problem, limit)

        def loss(theta: jax.Array) -> jax.Array:
            b = (1.0 + theta[0]) * _source(problem, theta[1])
            return _loss_of(solver.solve(problem.operator(b.dtype), b).value)

        return loss

    return make


def _multigrid(problem: PoissonProblem, limit: int) -> MultigridSolver:
    """V(2,2) cycle with red-black Gauss-Seidel smoothing."""
    return MultigridSolver(
        problem=problem,
        cycle="V",
        smoother="rbgs",
        pre_sweeps=2,
        post_sweeps=2,
        rtol=LINEAR_RTOL,
        atol=LINEAR_ATOL,
        max_cycles=limit,
    )


def _bratu_fn(u: jax.Array, params: tuple[PoissonProblem, jax.Array]) -> jax.Array:
    problem, lam = params
    return bratu_residual(u, lam, problem)


def _bratu_loss(n: int, solver_of: Callable[[int], Any]) -> Callable[[int], Loss]:
    """``J(lam) = mean(u^2)`` with ``u`` the Bratu root ``-Lap_h u = lam e^u`` from ``u0 = 0``."""
    problem = _problem(n)
    u0 = jnp.zeros((n, n))

    def make(limit: int) -> Loss:
        solver = solver_of(limit)

        def loss(theta: jax.Array) -> jax.Array:
            return _loss_of(solver.root(_bratu_fn, u0, (problem, theta[0])))

        return loss

    return make


def _jfnk(limit: int) -> JFNK:
    krylov = GMRES(
        rtol=JFNK_KRYLOV_RTOL, atol=JFNK_KRYLOV_ATOL, restart=RESTART, stagnation_iters=STAGNATION_ITERS, throw=False
    )
    adjoint = GMRES(
        rtol=JFNK_ADJOINT_RTOL, atol=JFNK_ADJOINT_ATOL, restart=RESTART, stagnation_iters=STAGNATION_ITERS, throw=False
    )
    return JFNK(
        rtol=JFNK_NEWTON_TOL, atol=JFNK_NEWTON_TOL, max_steps=limit, krylov=krylov, adjoint_krylov=adjoint, throw=True
    )


def _newton(limit: int) -> NewtonSolver:
    return NewtonSolver(
        rtol=NEWTON_TOL,
        atol=NEWTON_TOL,
        max_steps=limit,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


def _one_step_affine_fn(u: jax.Array, params: tuple[PoissonProblem, jax.Array, jax.Array, jax.Array]) -> jax.Array:
    problem, b, s, beta = params
    return problem.apply(u) + s * u - (1.0 + beta) * b


def _one_step_affine(limit: int) -> Loss:
    """``J(s, beta) = mean(u^2)``, ``u`` one Newton step from 0 on ``-Lap_h u + s u - (1 + beta) b``."""
    del limit  # direct: no iteration limit
    problem = _problem(N)
    b = _random_rhs(N)
    u0 = jnp.zeros((N, N))
    solver = OneStepNewton(linear_solver=DenseLU(throw=True), tags=NO_TAGS)

    def loss(theta: jax.Array) -> jax.Array:
        return _loss_of(solver.root(_one_step_affine_fn, u0, (problem, b, theta[0], theta[1])))

    return loss


def _one_step_nonlinear(limit: int) -> Loss:
    """``J(lam, beta) = mean(u^2)``, ``u`` one Newton step from 0 on Bratu with parameter ``lam (1 + beta)``."""
    del limit
    problem = _problem(N)
    u0 = jnp.zeros((N, N))
    solver = OneStepNewton(linear_solver=DenseLU(throw=True), tags=NO_TAGS)

    def loss(theta: jax.Array) -> jax.Array:
        return _loss_of(solver.root(_bratu_fn, u0, (problem, theta[0] * (1.0 + theta[1]))))

    return loss


# Call wrappers that only group equations (equinox filter_jit, jax.jit, custom_jvp of the implicit adjoint);
# "top level" means the backward jaxpr with these inlined. Loops and solve primitives are not wrappers.
TRANSPARENT = frozenset({"jit", "pjit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call"})
SOLVE_PRIMITIVES = ("linear_solve", "custom_linear_solve")
LOOPS = ("while", "scan")
TRACKED = (*SOLVE_PRIMITIVES, *LOOPS)


def _top_level_counts(jaxpr: Any) -> Counter[str]:
    """Count primitives of ``jaxpr`` with the TRANSPARENT call wrappers inlined (no other recursion)."""
    out: Counter[str] = Counter()
    for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        name = str(eqn.primitive.name)
        if name in TRANSPARENT:
            for value in eqn.params.values():
                for sub in _sub_jaxprs(value):
                    out += _top_level_counts(sub)
        else:
            out[name] += 1
    return out


def _sub_jaxprs(value: Any) -> list[Any]:
    """Jaxprs held in one equation parameter (also inside lists and tuples)."""
    if hasattr(value, "eqns") or hasattr(value, "jaxpr"):
        return [value]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _sub_jaxprs(item)]
    return []


def _loops_by_place(jaxpr: Any, inside_solve: bool = False) -> Counter[tuple[str, bool]]:
    """Count ``while`` and ``scan`` anywhere, keyed by (primitive, nested inside a solve primitive's sub-jaxpr)."""
    out: Counter[tuple[str, bool]] = Counter()
    for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        name = str(eqn.primitive.name)
        if name in LOOPS:
            out[name, inside_solve] += 1
        for value in eqn.params.values():
            for sub in _sub_jaxprs(value):
                out += _loops_by_place(sub, inside_solve or name in SOLVE_PRIMITIVES)
    return out


class Case:
    """One P02-C11 case: loss factory over the iteration limit, ``theta0`` and the expected jaxpr structure."""

    def __init__(
        self,
        make: Callable[[int], Loss],
        theta0: tuple[float, ...],
        kind: str,
        limits: tuple[int, ...],
    ) -> None:
        self.make = make
        self.theta0 = theta0
        # "lineax": DenseLU / Krylov / OneStepNewton, "multigrid", "direct" (FFT, no solve primitive),
        # "newton": optimistix root find (forward Newton while loop plus one adjoint solve)
        self.kind = kind
        self.limits = limits  # two iteration limits, or one entry (ignored) for direct solves
        self.primitive = "custom_linear_solve" if kind == "multigrid" else "linear_solve"
        # top-level solve primitives in backward_jaxpr: forward plus adjoint (amendment item 1); the Newton
        # forward solves sit inside the forward while loop, so only the adjoint solve is at the top level
        self.top_solves = {"lineax": 2, "multigrid": 2, "direct": 0, "newton": 1}[kind]


DIRECT = (0,)
CASES: dict[str, Case] = {
    "cg": Case(_helmholtz_loss(lambda k: _krylov("cg", k)), (SHIFT, 0.0), "lineax", KRYLOV_LIMITS),
    "gmres": Case(_advection_loss("gmres"), (1.0, 0.0), "lineax", KRYLOV_LIMITS),
    "bicgstab": Case(_advection_loss("bicgstab"), (1.0, 0.0), "lineax", KRYLOV_LIMITS),
    "dense_lu": Case(_helmholtz_loss(lambda k: DenseLU(throw=True)), (SHIFT, 0.0), "lineax", DIRECT),
    "multigrid": Case(_poisson_rhs_loss(_multigrid), (0.0, SOURCE_WIDTH), "multigrid", MULTIGRID_LIMITS),
    "fft": Case(_poisson_rhs_loss(lambda p, k: FFTPoissonSolver(problem=p)), (0.0, SOURCE_WIDTH), "direct", DIRECT),
    "jfnk": Case(_bratu_loss(N, _jfnk), (LAM_JFNK,), "newton", NEWTON_LIMITS),
    "newton": Case(_bratu_loss(N_NEWTON, _newton), (LAM_NEWTON,), "newton", NEWTON_LIMITS),
    "one_step_affine": Case(_one_step_affine, (SHIFT, 0.0), "lineax", DIRECT),
    "one_step_nonlinear": Case(_one_step_nonlinear, (LAM_ONE_STEP, 0.0), "lineax", DIRECT),
}
# measured nested structure of the multigrid backward jaxpr (jax 0.12.0.1): the 2 top-level solves hold the
# cycle while loop, the fixed-count smoother sweeps (fori_loop lowered to scan) and the coarsest dense solve
# (jnp.linalg.solve, itself a custom_linear_solve); identical at both max_cycles
MULTIGRID_NESTED = {"custom_linear_solve": 6, "while": 4, "scan": 24}


def _backward_findings(case: Case, theta0: jax.Array) -> tuple[list[str], list[int], list[dict[str, int]]]:
    """Check 2 of P02-C11 (conductor rule) at each iteration limit; return (findings, eqn counts, counts)."""
    findings: list[str] = []
    eqns: list[int] = []
    counts: list[dict[str, int]] = []
    for limit in case.limits:
        loss = case.make(limit)
        jaxpr = backward_jaxpr(loss, theta0)
        top = _top_level_counts(jaxpr)
        nested = primitive_counts(jaxpr)
        places = _loops_by_place(jaxpr)
        eqns.append(eqn_count(jaxpr))
        counts.append({**{f"top_{k}": top[k] for k in TRACKED}, **{f"all_{k}": nested[k] for k in TRACKED}})
        other = next(p for p in SOLVE_PRIMITIVES if p != case.primitive)
        if top[case.primitive] != case.top_solves or top[other] != 0:
            findings.append(f"limit {limit}: top-level solves {dict(top)}, expected {case.top_solves} {case.primitive}")
        if top["scan"] != 0:
            findings.append(f"limit {limit}: top-level scan {top['scan']}")
        if case.kind == "newton":
            forward = _top_level_counts(jax.make_jaxpr(loss)(theta0))
            if top["while"] != forward["while"] or places["while", True] != 0:
                findings.append(f"limit {limit}: while {top['while']} vs forward-only {forward['while']}, {places}")
        elif top["while"] != 0:
            findings.append(f"limit {limit}: top-level while {top['while']}")
        outside = places["while", False] + places["scan", False]
        if case.kind == "multigrid":
            if outside != 0:
                findings.append(f"limit {limit}: {outside} loops outside a solve sub-jaxpr")
            if {k: nested[k] for k in MULTIGRID_NESTED} != MULTIGRID_NESTED:
                findings.append(f"limit {limit}: nested counts {dict(nested)}, expected {MULTIGRID_NESTED}")
        elif case.kind != "newton" and nested["while"] + nested["scan"] != 0:
            findings.append(f"limit {limit}: nested loops {places}")
    if len(set(eqns)) != 1:
        findings.append(f"eqn_count changes with the iteration limit: {dict(zip(case.limits, eqns, strict=True))}")
    return findings, eqns, counts


def _theta(case: Case) -> jax.Array:
    return jnp.asarray(case.theta0, dtype=jnp.float64)


def _jacobi_unrolled(iters: int) -> Loss:
    """Python-unrolled damped Jacobi on the Helmholtz system of the CG case (negative control, no implicit AD)."""
    problem = _problem(N)
    b = _random_rhs(N)

    def loss(theta: jax.Array) -> jax.Array:
        s, beta = theta[0], theta[1]
        rhs = (1.0 + beta) * b
        diag = problem.diagonal() + s
        u = jnp.zeros_like(rhs)
        for _ in range(iters):  # unrolled on purpose: every iteration is traced and differentiated
            u = u + JACOBI_WEIGHT * (rhs - problem.apply(u) - s * u) / diag
        return _loss_of(u)

    return loss


# measured 10.3 s for the multigrid case (jit of the loss and of its gradient), so it is marked slow
TAYLOR_PARAMS = [pytest.param(n, marks=pytest.mark.slow) if n == "multigrid" else n for n in CASES]


@pytest.mark.parametrize("name", TAYLOR_PARAMS)
def test_taylor_remainders(name):
    """Taylor's theorem: r0 = O(h) and r1 = O(h^2) for the implicit reverse-mode gradient (P02-C11, check 1)."""
    case = CASES[name]
    loss = jax.jit(case.make(case.limits[-1]))
    theta0 = _theta(case)
    d = jax.random.normal(jax.random.key(2), theta0.shape, theta0.dtype)
    j0 = float(loss(theta0))
    dj = float(jnp.vdot(jax.jit(jax.grad(case.make(case.limits[-1])))(theta0), d))
    r0, r1 = [], []
    for h in TAYLOR_HS:
        jh = float(loss(theta0 + h * d))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * dj))
    assert_taylor_slopes(TAYLOR_HS, r0, r1, scale=abs(j0), label=f"implicit_solves.taylor.{name}")


@pytest.mark.parametrize("name", list(CASES))
def test_backward_jaxpr_not_unrolled(name):
    """Implicit differentiation: 2 top-level solves, no top-level loop, eqn_count independent of the limit (check 2).

    Multigrid: its fixed-count smoother sweeps (scan), cycle loop (while) and coarsest dense solve are forward-only
    parts of the solve, nested inside the custom_linear_solve sub-jaxprs; the transpose rule calls the solve
    again instead of differentiating its loop, so reverse mode never unrolls the cycles. Newton and JFNK: the one
    top-level while is the forward Newton loop (it equals the forward-only jaxpr's), not inside the adjoint solve.
    """
    case = CASES[name]
    findings, eqns, counts = _backward_findings(case, _theta(case))
    label = f"implicit_solves.backward.{name}: eqns {eqns}, counts {counts}"
    assert findings == [], label


def test_unrolled_iteration_detected():
    """Negative control: an unrolled Jacobi solve grows eqn_count with the iteration count and fails check 2."""
    control = Case(_jacobi_unrolled, (SHIFT, 0.0), "direct", JACOBI_ITERS)
    findings, eqns, counts = _backward_findings(control, _theta(control))
    assert eqns[1] > eqns[0]
    assert all(c["all_linear_solve"] == 0 and c["all_custom_linear_solve"] == 0 for c in counts)
    assert len(findings) == 1
    assert findings[0].startswith("eqn_count changes")
