"""Reproduce the Phase 05 DFG 2D-1 D/h = 80 confirmation of S1 option b (amendments 27 and 28).

Amendment 28 records c_D 5.57757471 and c_L 0.01068355 at D/h = 80 (option b, ``r_d/h = 0.42``, residual 4.9e-9,
slip 5.0e-16), warm started from the D/h = 40 option-b steady state; the pre-registered confirmation requires c_D inside
5.58 +/- 0.01 at D/h = 40 and 80 and ``|c_D(80) - c_D(40)| < 0.01``.

This script reuses the case of ``tests/validation/incompressible/test_dfg_2d1.py`` (``steady_coefficients``): it runs
D/h = 40 to the S1 steady tolerance, prolongs that state to the D/h = 80 faces by bilinear interpolation, runs D/h = 80
to the same tolerance and prints both coefficient sets. The D/h = 80 run is very expensive (880 x 164 becomes
1760 x 328, about 53000 steps at dt = 0.2 h^2 / nu after the warm start; many hours on a laptop CPU). Run it in the
background with a log, for example
``uv run python scripts/repro/p05_dfg_dh80.py > artifacts/p05_dfg_dh80.log 2>&1 &``.

The D/h = 40 steady state is saved to ``--state40`` (default ``artifacts/repro/p05_dfg_dh40_state.npz``) as soon as it
is reached; if that file exists the D/h = 40 run is skipped and its stored coefficients are reused, so a crash during
the D/h = 80 run does not cost the D/h = 40 run again.

D/h = 80 runs first with the test's forcing solve, ``CG(rtol=1e-12, atol=1e-10, max_steps=20000)``. From a cold
(Poiseuille) start at D/h = 80 that CG reaches ``max_steps`` in the first steps (measured 2026-12-14; the Couette
script shows the same lineax CG failure). If it fails here too, the D/h = 80 run restarts from the same prolonged
state with ``FactoredSolve``: an LU factorization of the same forcing matrix, checked at every solve against the
CG's own residual test with the same atol and rtol. The log says which solver produced the D/h = 80 values.
"""

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from cfdlab.config import enable_x64
from cfdlab.grids.staggered import StaggeredGrid

enable_x64()

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.scipy.linalg as jsl  # noqa: E402
from p05_couette_calibration import CG_ATOL, CG_RTOL, FactoredSolve  # noqa: E402 (same folder, sys.path[0])

TEST = Path(__file__).resolve().parents[2] / "tests" / "validation" / "incompressible" / "test_dfg_2d1.py"
SPEC = importlib.util.spec_from_file_location("dfg_2d1_case", TEST)
case = importlib.util.module_from_spec(SPEC)
sys.modules["dfg_2d1_case"] = case
SPEC.loader.exec_module(case)

PUBLISHED = {"c_d": (5.58, 0.01), "c_l": (0.0107, 0.0003)}
RECORDED = {"c_d": 5.57757471, "c_l": 0.01068355}


def _grid(dh):
    """Return the channel grid of the case at ``D/h = dh`` (same construction as ``make_case``)."""
    h = case.D / dh
    return StaggeredGrid(
        shape=(round(case.L / h), round(case.H / h)),
        lower=(0.0, 0.0),
        upper=(case.L, case.H),
        periodic=(False, False),
        halo=1,
    )


def prolong(state, dh_from, dh_to):
    """Bilinearly interpolate a MAC state ``(u, v)`` from level ``dh_from`` to ``dh_to`` (face coordinates)."""
    out = []
    for comp, loc in zip(state, ("face0", "face1"), strict=True):
        xs, xt = (np.asarray(_grid(dh).coordinates(loc)) for dh in (dh_from, dh_to))
        f = RegularGridInterpolator((xs[:, 0, 0], xs[0, :, 1]), np.asarray(comp), bounds_error=False, fill_value=None)
        out.append(jnp.asarray(f(xt.reshape(-1, 2)).reshape(xt.shape[:-1])))
    return tuple(out)


_MAKE_CASE_CG = case.make_case


def _make_case_lu(dh, option="b", rd_over_h=case.RD_OVER_H):
    """``make_case`` with the option-b forcing solve replaced by ``FactoredSolve`` (same matrix, same residual test)."""
    model, body, st, h = _MAKE_CASE_CG(dh, option, rd_over_h)
    assert (case.CG_RTOL, case.CG_ATOL) == (CG_RTOL, CG_ATOL)  # FactoredSolve checks the test's own CG tolerances
    st = eqx.tree_at(lambda s: s.force_solver, st, FactoredSolve(*jsl.lu_factor(st.forcing_matrix)))
    return model, body, st, h


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = Path(__file__).resolve().parents[2] / "artifacts" / "repro" / "p05_dfg_dh40_state.npz"
    ap.add_argument("--state40", type=Path, default=default, help="D/h = 40 state file (written, or reused)")
    a = ap.parse_args()
    print(f"started {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()} state40 {a.state40}", flush=True)
    t0 = time.time()
    if a.state40.exists():
        z = np.load(a.state40)
        s40 = (jnp.asarray(z["u"]), jnp.asarray(z["v"]))
        cd40, cl40, res40, slip40 = (float(z[k]) for k in ("cd", "cl", "res", "slip"))
        print(f"D/h = 40 state reused from {a.state40}", flush=True)
    else:
        cd40, cl40, res40, slip40, s40 = case.steady_coefficients(40, "b")
        a.state40.parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.state40, u=np.asarray(s40[0]), v=np.asarray(s40[1]), cd=cd40, cl=cl40, res=res40, slip=slip40)
    print(f"D/h = 40: c_D {cd40:.8f}  c_L {cl40:.8f}  residual {res40:.2e}  slip {slip40:.2e}", flush=True)
    print(f"  wall {time.time() - t0:.0f} s; D/h = 80 started {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    t1 = time.time()
    s80 = prolong(s40, 40, 80)
    try:
        cd80, cl80, res80, slip80, _ = case.steady_coefficients(80, "b", state=s80)
        used = "CG (the test's configuration)"
    except jax.errors.JaxRuntimeError as err:  # the forcing CG reached max_steps (measured from a cold start at 80)
        print(f"  CG forcing solve failed at {time.time() - t1:.0f} s: {str(err).splitlines()[-1][:160]}", flush=True)
        print(f"  retrying D/h = 80 from the same prolonged state with FactoredSolve (LU), {time.ctime()}", flush=True)
        case.make_case = _make_case_lu
        cd80, cl80, res80, slip80, _ = case.steady_coefficients(80, "b", state=s80)
        used = "FactoredSolve (LU, checked against the CG residual test)"
    print(f"D/h = 80: c_D {cd80:.8f}  c_L {cl80:.8f}  residual {res80:.2e}  slip {slip80:.2e}", flush=True)
    print(f"  forcing solve: {used}", flush=True)
    print(f"  wall {time.time() - t1:.0f} s", flush=True)
    print(f"recorded (amendment 28): c_D {RECORDED['c_d']}  c_L {RECORDED['c_l']}")
    ok = (
        abs(cd40 - 5.58) <= 0.01
        and abs(cd80 - 5.58) <= 0.01
        and abs(cl80 - 0.0107) <= 0.0003
        and abs(cd80 - cd40) < 0.01
    )
    print(f"|c_D(80) - c_D(40)| = {abs(cd80 - cd40):.4f}; pre-registered confirmation {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
