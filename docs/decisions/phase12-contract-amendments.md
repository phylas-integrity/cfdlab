# Phase 12 contract amendments

## 1. Section 16 build-time check, step 3 (2026-11-28, conductor)
Optimized DMD reproduces exact DMD continuous eigenvalues on noise-free data with absolute error 1.17e-15 (scale
13.4, round-off tolerance 3.56e-12), well inside the 1e-10 solver tolerance; recorded from 023c4c0. Gap fills
accepted: eigenvalues stored as exp(alpha (t1 - t0)) with `init` given as continuous eigenvalues; RuntimeError on
non-convergence; shape ValueError cases tested on the unwrapped function (as Phase 11 amendment 10).

## 2. Step 1 (rom/pod) build-time check and gap fills (2026-11-28, conductor, from 59dfc59)
- Snapshot-method orthonormality with `RANK_TOL = 1e-10` (module constant; the contract signature has no rank_tol):
  numerical rank 5, error 5.57e-9 against derived scale 2.84e8 (round-off tolerance 5.17e-3); passes.
- Shape-mismatch ValueError tested on the unwrapped function; the hooked call may raise TypeCheckError first (Phase
  11 amendment 10 precedent).
- jit versus eager for float32 `project` is compared to round-off (`C gamma(n_ops) scale`), not bitwise: XLA fuses
  the float32 contraction differently under jit. float64 paths keep their stated checks.
- Runtime: 80 s loaded (T1 construction 28.6 s); decided at the idle re-time.

## 3. Step 5 (ml/layers) gap fills (2026-11-28, conductor, from 9120a52)
Accepted: "gelu" is the exact erf form (Hendrycks and Gimpel); parameters cast to the input dtype at call;
`PeriodicConv1d` bias initialized to zero; unknown activations raise ValueError (unreachable behind the beartype
hook, so untested). Glorot and Bengio 2010 is cited by its PMLR URL (no DOI). check_grads tests wrap NumPy inputs in
`jnp.asarray` (test-side only). Runtime 155 s loaded; decided at the idle re-time.

## 4. Step 4 (rom/opinf) gap fills (2026-11-28, conductor, from 569d6d4)
Accepted: the section 3.4 rank rules apply also when regularization > 0; the data matrix has 1 + r + s columns
(r + s with `constant=False`); extra ValueError rules for negative regularization, non-finite data and malformed
`QuadraticOperators` shapes (shape cases tested on the unwrapped function, Phase 11 amendment 10).

## 5. Step 7 (ml/fno) gap fills (2026-11-28, conductor, from 65ccccc)
Accepted: the PRNG key splits into `2 depth + 2` keys (lifting, then per layer dense and spectral, then
projection); pointwise dense maps carry zero-initialized biases; `depth >= 1`; odd `n` raises ValueError ("even
n" in the contract). The failing-first run was obtained by moving the finished module aside (collection error);
accepted as equivalent. 11 tests over 10 s and the file at 723 s loaded; slow marks decided at the idle re-time.

## 6. DeepONet step 10 training check (2026-11-28, conductor; pre-registered before the rerun)
Measured on the worker's first setup (section 3.9 fixes none; 64 inputs, 4 Fourier modes with 1/k amplitudes from
key 20, 32 sensors, 16 query points, branch (32, 32, 16), trunk (1, 32, 16) with a linear output, tanh, key 21,
lr 1e-3): loss 5.88e-2 to 6.42e-3 after 500 Adam steps, ratio 9.15 against the required 10; a 1000-step diagnostic
shows a plateau (6.08e-3), about 14% of the signal energy.
Ruling: the 10x threshold is not changed. The trunk follows Lu et al. 2021 (doi:10.1038/s42256-021-00302-5), whose
trunk applies the activation on its last layer, so section 3.9 is amended: the trunk MLP applies the activation to
its output layer (branch output stays linear). Everything else in the setup above is fixed as written (keys, sizes,
data, lr, 500 steps), before the rerun. One run. If the ratio is still below 10, the training test stays failing,
the result is recorded here, and P12 step 10 is reported to the human; no further setup changes.
Gap fills accepted: `DeepONet(branch_sizes, trunk_sizes, activation, *, key)`, keys from `split(key)`, `b0 = 0`;
value rules on latent widths, MLP sizes, `len(u) == m`, `y.shape[1] == d_y`.

## 7. Step 6 (rom/galerkin) gap fills (2026-11-28, conductor, from e6ac582)
- P11-C01 sweeps for `rom.galerkin`: Taylor p0 1.0035, p1 2.0000 (h0 0.01, start ratio 91.5); dot-product defect
  1.94e-16 (scale 3.889, tol 2.94e-10, n_ops 68112).
- The construction check evaluates the FOM rhs by `jax.eval_shape` with a params mapping that returns zero for any
  key; a FOM that reads params other than by key is rejected with ValueError (documented limitation).
- `ORTHONORMALITY_TOL = 1e-10` is skipped for a traced basis; factory ValueError rules for n_snapshots < 1, dt <= 0,
  nu < 0 and rank out of range; the basis is cached per configuration.
- R2: the smoke case's FOM compile exceeds 10 s loaded (the row smoke test measured 21 s); decided at the idle
  re-time. The module is 595 lines (mostly docstrings) against the "about 400" guideline; accepted.

## 8. Step 8 (ml/pinn) (2026-11-28, conductor, from 9102651)
`PINN_E_BASE = 1.55e-4` lives in ml/pinn.py (the frozen C05 value of section 8 and Q2; step 16 is tests-only).
ValueError for `nu <= 0` and for any count below 1. check_grads runs at order 1, the order section 6 claims (order
2 finite differences were too coarse, 7e-5 relative). Cole-Hopf initial error 7.71e-13 (scale 1.13e4, tol 3.2e-9).
12 tests marked slow on loaded timings; full-repo pyright to be confirmed at the gate.

## 9. Step 9 (ml/closures) (2026-11-28, conductor, from a1b2b23)
- `coarse_trajectories` return annotation `"b n_steps+1 n_coarse"` raises jaxtyping AnnotationError; written
  `"b T nc"` with `T = n_steps + 1` documented.
- Extra ValueError rules (`h <= 0`, `n_channels < 1`, empty `keys`, counts or `dt_coarse` out of range); the `(n, 1)`
  state rule is tested on the unwrapped `step` (Phase 11 amendment 10).
- The loss rolls out one `Unrolled` step per step so every intermediate state enters it (`integrate` is not an
  allowed import; exact for one-step base steppers such as SSPRK3); model `params = {}`.
- Module 520 lines (guideline about 400); accepted. Loaded runtimes up to 68 s per case; decided at the idle re-time.

## 10. Step 11 (ml/meshgraphnet) (2026-11-28, conductor, from 03f4d85)
Accepted: `MeshGraphNet(node_in, edge_in, width, n_message, out, *, key, activation="gelu")`, sizes >= 1; key split
into `2 n_message + 3`; two hidden layers of `width` per MLP (Pfaff et al. 2021); edge update `g + f_E([g, h_s,
h_r])`, node update `h + f_V([h, segment_sum(g, receivers)])`; no LayerNorm or feature normalization (the contract
specifies plain `MLP`); edge indices not range-checked. Early step 17 shift check on the 32-node ring: 0.0 bitwise.
Result of the pre-registered run (197c399 on wt/p12C1, not merged): loss 5.78e-2 to 6.42e-3 after 500 Adam steps,
ratio 9.01 (< 10). The training test stays failing; the step is held off main and reported to the human.
Human ruling (2026-11-30): merge as a failing test. The training test is marked slow (55 s loaded) and stays
failing with no skip or xfail; it records a measured shortfall (ratio 9.01 against 10) and blocks the Phase 12 gate
until the human rules again.

## 11. Steps 12 to 19 records (2026-11-30, conductor)
- Step 12 (rom/autoencoder, ef4ab3a): the contract leaves the training setup open. The worker tried, in order, a
  narrow bump with latent 2 (ratio 4.0, fails), latent 4 (15.7), latent 8 (83.7), and committed a wide bump
  `exp(cos(2 pi (x - s)) - 1)` on 32 cells, latent 2, key 8 (ratio 55.7 against 10). Because the committed setup was
  selected after seeing a failure, this is flagged for the verifier and the human at the Phase 12 gate (compare the
  DeepONet ruling, amendment 6). Gap fills: tanh after the decoder dense layer and first convolution, linear output;
  positional `key`; ValueError for `n < 4` and wrong input length.
- Step 13 (C02, 0ec9c7e): C02b ratios are gated over k = 1..80; at k = 0 the error is the projection error only
  (ratios 0.274, 0.309, 0.224, 0.115 logged). Band and floor unchanged.
- Step 14 (C03, cf62cde): continuous-eigenvalue check uses the discrete scale (contract: "same assertion").
- Step 16 (C05, ee9aa15): logged Adam and BFGS runtimes are understated (timer stops before `block_until_ready`);
  values and assertions unaffected. Run took about 24 min loaded against the contract estimate of about 5 min.
- Step 17 (C06, cac28a3): measured scales differ from the prototype table (depth-1 scale 1.48 vs 0.46, depth-4 0.28
  vs 0.34, diagnostic 1.5e-8 vs 5.8e-10, positional break 4.4e-2 vs 7.8e-2), attributed to the amendment 5 FNO
  initialization; thresholds unchanged, measured values recorded here.
- Steps 18 and 19 (C07, C08; 74ce249, 7c962ca): values match the prototype; each file takes about 10 min loaded and
  prints nothing for 9 min during training (gate runs them in the background).

## 12. Pointer (2026-12-02): DeepONet training withdrawn
Amendments 6 and 10: the DeepONet training criterion (ratio 9.01 against 10) was withdrawn as a recorded shortfall by
human ruling on 2026-12-02 (docs/decisions/gates.md, "Human rulings of 2026-12-02"); the test remains, marked
`known_shortfall`, threshold unchanged. It was never a P12 gate criterion.
