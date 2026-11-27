"""Entry point for AD tests: a registry row's smoke case, only for a declared AD mode.

Discretization
    None (registry lookup).
Design order
    Not applicable.
AD modes
    Enforces the KICKOFF rule "undeclared modes raise a clear error" where a mode is requested: every AD test
    obtains its case through ``require_ad_mode`` before differentiating (contract section 8).
Invariants
    ``require_ad_mode(entry, mode)`` returns ``entry.smoke_case()`` iff ``mode in entry.metadata.ad_modes``.
Limitations
    Nothing stops a caller from applying a raw ``jax.grad`` to a ``jvp``-only model; the guard is on this
    documented entry point (docs/decisions/fv.md (v)). This module imports no solver package.
"""

from cfdlab.core.interfaces import ADMode, Case, SolverEntry

__all__ = ["require_ad_mode"]


def require_ad_mode(entry: SolverEntry, mode: ADMode) -> Case:
    """Return the smoke case of ``entry`` if it declares the AD mode ``mode``.

    Parameters
    ----------
    entry : SolverEntry
        Registry row.
    mode : ADMode
        Requested mode (``"jvp"``, ``"vjp_unrolled"``, ``"vjp_checkpointed"``, ``"vjp_implicit"``, ...).

    Returns
    -------
    Case
        ``entry.smoke_case()``.

    Raises
    ------
    ValueError
        ``"{key}: AD mode {mode!r} not declared; declared: [...]"`` if ``mode`` is not in
        ``entry.metadata.ad_modes``.

    Notes
    -----
    The check runs before the smoke case is built, so an undeclared request costs nothing.

    Examples
    --------
    >>> from cfdlab.registry import get
    >>> require_ad_mode(get("fv1d.advection.rusanov.eno3.ssprk3"), "vjp_unrolled")
    Traceback (most recent call last):
    ...
    ValueError: fv1d.advection.rusanov.eno3.ssprk3: AD mode 'vjp_unrolled' not declared; declared: ['jvp']
    """
    modes = entry.metadata.ad_modes
    if mode not in modes:
        raise ValueError(f"{entry.metadata.key}: AD mode {mode!r} not declared; declared: {sorted(modes)}")
    return entry.smoke_case()
