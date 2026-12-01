# Edge deployment decisions (Phase 15)

Built without a separate design contract under the standing human ruling in docs/decisions/gates.md; KICKOFF_FULL.md
(Phase 15 row of the phase table, P15 criteria, Appendix F row 15) is the spec.

## Deployed row set

`cfdlab.deploy.export.DEPLOY_FAMILIES = ("fv", "dg", "lbm")`, selected from `registry.ALL` by family. Measured on
Windows, Python 3.13, jax 0.12.0.1, iree-base-compiler 3.14.0, TensorFlow 2.22.0 (jax2tf and TFLite converter),
ai-edge-litert 2.4.1:

- `jax.export` serializes every FV, DG, LBM, FD (MAC, vorticity), ROM and RANS step map; it refuses the SPH, vortex
  and FSI rows (host callbacks and a boolean `sub`; the spectral rows were not exported to float32).
- IREE fails on the three `fd2d.*` projection rows (the FFT/DST Poisson solve in `linalg/fft_poisson.py`) and the
  TFLite converter fails on the same rows (`linalg/poisson.py:259`, `tfl.sin` not legalized). The FD family is
  therefore not in the deployed set; nothing is skipped inside it, the family is not selected.
- Every FV, DG and LBM row lowers on both runtimes.

## Float32 policy

`step_map(key, case, float32)` casts every floating leaf of model, stepper, state and parameters to float32 (complex
to complex64) before tracing. Tolerances are `roundoff_atol(n_ops, scale, float32)`, `n_ops = n_steps * ops_per_step`,
the same count as the float64 invariant tests. No tolerance constant is changed.

## Backends

- IREE: `iree.compiler.compile_str(exported.mlir_module(), input_type="stablehlo", target_backends=["llvm-cpu"])`,
  default `--iree-llvmcpu-target-cpu=generic` (portable; `host` is selectable), run on the `local-task` driver.
- LiteRT fallback: `jax2tf.convert(fn, with_gradient=False)` to `tf.lite.TFLiteConverter` (TensorFlow is a
  conversion-time dependency only), run by `ai_edge_litert.interpreter.Interpreter`.
- The `deploy` extra lists `iree-base-compiler`, `iree-base-runtime`, `tensorflow` and `ai-edge-litert`.
  `tflite-runtime` has no cp313 wheel and is not used.
