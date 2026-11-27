"""Explicit, immutable solver registry and selection helpers."""

from collections.abc import Iterable

from cfdlab.core.interfaces import ADMode, SolverEntry
from cfdlab.registry.entries import ALL

__all__ = ["ALL", "get", "keys", "select"]


def keys(entries: Iterable[SolverEntry] = ALL) -> tuple[str, ...]:
    """Return the registry keys in registration order.

    Parameters
    ----------
    entries : iterable of SolverEntry, optional
        Entries to list; defaults to the full registry.

    Returns
    -------
    tuple of str
        One key per entry.
    """
    return tuple(e.metadata.key for e in entries)


def select(
    *,
    family: str | None = None,
    equations: str | None = None,
    ad_mode: ADMode | None = None,
    invariant: str | None = None,
    dtype: str | None = None,
    entries: Iterable[SolverEntry] = ALL,
) -> tuple[SolverEntry, ...]:
    """Return the entries matching every given filter.

    Parameters
    ----------
    family, equations : str, optional
        Exact matches on the metadata fields.
    ad_mode : ADMode, optional
        Entries declaring this AD mode.
    invariant : str, optional
        Entries claiming this invariant from ``cfdlab.testing.invariants.CATALOG``.
    dtype : str, optional
        Entries verified in this dtype.
    entries : iterable of SolverEntry, optional
        Entries to filter; defaults to the full registry.

    Returns
    -------
    tuple of SolverEntry
        Matching entries in registration order.
    """
    out: list[SolverEntry] = []
    for e in entries:
        m = e.metadata
        if family is not None and m.family != family:
            continue
        if equations is not None and m.equations != equations:
            continue
        if ad_mode is not None and ad_mode not in m.ad_modes:
            continue
        if invariant is not None and invariant not in m.invariants:
            continue
        if dtype is not None and dtype not in m.dtypes_verified:
            continue
        out.append(e)
    return tuple(out)


def get(key: str, entries: Iterable[SolverEntry] = ALL) -> SolverEntry:
    """Return the unique entry with ``key``.

    Parameters
    ----------
    key : str
        Registry key.
    entries : iterable of SolverEntry, optional
        Entries to search; defaults to the full registry.

    Returns
    -------
    SolverEntry
        The matching entry.

    Raises
    ------
    KeyError
        If no entry, or more than one entry, has this key.
    """
    hits = [e for e in entries if e.metadata.key == key]
    if len(hits) != 1:
        raise KeyError(f"{key}: {len(hits)} registry entries (expected exactly 1)")
    return hits[0]
