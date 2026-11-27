# Theory

One page per method family: governing equations, discretization, stability, order of accuracy,
AD modes, limitations, and references with DOIs. Pages are added by the phase that implements
the family (KICKOFF Appendix H).

## Time integration driver

`cfdlab.time.integrate` advances any `AbstractTimeStepper` with a nested `lax.scan`: the outer
scan records snapshots, the inner scan takes `every` steps. In reverse mode with
`checkpoint_inner=True` both the single step and the whole inner segment are rematerialized
(two-level checkpointing, Griewank and Walther 2000, doi:10.1145/347837.347846), so the
backward pass stores $n_\mathrm{snapshots} + \mathrm{every}$ states instead of
$n_\mathrm{snapshots} \cdot \mathrm{every}$. Phase 0 measured exactly
$n_\mathrm{snapshots} + \mathrm{every} + 2$ states (docs/decisions/integrate.md).
