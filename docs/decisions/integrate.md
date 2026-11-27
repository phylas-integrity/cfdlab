# integrate() decisions

## 2026-11-16 Phase 0: two-level checkpointing

KICKOFF Appendix D2 gives a reference `integrate` whose docstring claims reverse-mode memory
O(n_snapshots + every) states when `checkpoint_inner=True`. Phase 0 measured that claim.

Method: `jax.jit(jax.grad(J)).lower(u0).compile().memory_analysis().temp_size_in_bytes` for
`J(u0) = sum(u_final^2)`, with `CubicDecay` (du/dt = -k u^3), RK4, 2000 float64 unknowns
(16000 bytes per state), CPU, jax 0.12.0.1. Results are reported in states (bytes / 16000).

Hypotheses tested:

1. Probe with `LinearDecay`: both variants measured 0 states. Refuted as a probe: the model is
   linear in u, so reverse mode stores no residuals. The probe was switched to `CubicDecay`.
2. H1, "D2 as written (jax.checkpoint on the single step only) still stores one carry per step":
   confirmed.

| n_snap | every | total | plain | D2 as written | fixed | n_snap + every |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 8 | 64 | 289.0 | 73.0 | 18.0 | 16 |
| 16 | 16 | 256 | 1089.0 | 273.0 | 34.0 | 32 |
| 32 | 32 | 1024 | 4225.0 | 1057.0 | 66.0 | 64 |
| 16 | 64 | 1024 | 4353.0 | 1089.0 | 82.0 | 80 |
| 64 | 16 | 1024 | 4161.0 | 1041.0 | 82.0 | 80 |

Fix: with `checkpoint_inner=True`, `integrate` also wraps the whole inner segment (the inner
`lax.scan`) in `jax.checkpoint`. The outer scan then saves one carry per snapshot, and the backward
pass replays one segment at a time, saving one carry per step of that segment. The measured
memory is exactly n_snapshots + every + 2 states in every configuration. The docstring claim now
holds. Test: `tests/unit/time/test_integrate.py::test_memory_two_level_checkpointing` (bound
n_snapshots + every + 4 states; plain >= total states).

Other Phase 0 properties (tests/unit/time/test_integrate.py):

- The jitted nested scan equals a Python loop of jitted RK4 steps bitwise on CPU (`jnp.array_equal`),
  for linear and cubic decay, final state and snapshot observables.
- Checkpointed and plain gradients (with respect to u0 and k) agree to round-off
  (`assert_array_roundoff`, n_ops = 64 steps x 32 x 2).
- `eqx.filter_checkpoint` exists in Equinox 0.13.8. `integrate` does not need it: the model is
  closed over, not passed to `jax.checkpoint`, so non-array leaves (the `str` field
  `LinearDecay.label`) never reach it. Passing such a model as an argument to `jax.checkpoint`
  raises TypeError, while `eqx.filter_checkpoint` handles it. Future code that checkpoints a
  function taking a model as an argument must use `eqx.filter_checkpoint`.
