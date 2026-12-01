# Getting Started

This part takes you from an empty environment to a differentiated, precision-checked simulation. It introduces
the handful of objects that every later part builds on: the semi-discrete model, the time stepper, the
`integrate` driver, the `Case` bundle and the solver registry. Each chapter is an executed notebook: the numbers
and plots you see were produced by the code cells above them.

**What the part covers**

1. Installing cfdlab with uv and running a registry case, the inviscid Burgers equation, end to end.
2. The method-of-lines abstractions (`AbstractModel`, steppers, `integrate`, `Case`), by writing a heat-equation
   model from scratch and running it with explicit and implicit steppers.
3. The solver registry: keys, metadata (orders, dtypes, AD modes, invariants), filtering, smoke cases and the
   invariant checks generated from the metadata.
4. Differentiating a solver end to end with `jax.grad`, checked against finite differences and Taylor
   remainders, and the two-level checkpointing that bounds its memory.
5. Precision: float32 against float64, unit round-off, and the forward error bounds cfdlab uses as tolerances.

**Prerequisites**

Python and NumPy; basic numerical analysis of ODEs (Runge-Kutta methods, stability regions) and of PDEs (finite
differences and finite volumes on a uniform grid). No prior JAX experience is assumed, although familiarity with
`jax.jit` and `jax.grad` helps in Chapter 4.

```{toctree}
:numbered:
:maxdepth: 1

01_installation_first_solve
02_model_case_stepper
03_registry
04_differentiating
05_precision_dtypes
```

## Precision

cfdlab does not enable 64-bit JAX on import, so arrays are float32 by default, and stiff solves (for example RANS)
can return NaN at float32. Call `jax.config.update("jax_enable_x64", True)` before importing cfdlab (or
`cfdlab.config.enable_x64()`, which does the same). The test suite does this in `tests/conftest.py`; Chapter 1 and
Chapter 5 show it in the notebooks.
