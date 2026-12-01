"""Reference-data fetcher: pooch downloads verified against the sha256 recorded in ``registry.toml``.

Discretization: not applicable (data access). Design order: not applicable. AD modes: not differentiable.
Claimed invariants: a returned path always holds bytes whose sha256 equals the registry value (pooch deletes a
failed download and raises ``ValueError``; a cached file with a wrong digest is downloaded again).
Known limitations: the registry ships the data files inside the wheel, so fetching is for mirrors and large
future series; the source is ``base_url`` or the ``CFDLAB_DATA_URL`` environment variable (no default URL).
``file://`` sources are supported through a local-copy downloader, because pooch itself speaks only http(s), ftp,
sftp and doi.
"""

import os
import pathlib
import shutil
import tomllib
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import pooch

__all__ = ["fetch", "known_hashes"]

_REGISTRY = pathlib.Path(__file__).resolve().parents[1] / "references" / "registry.toml"
ENV_VAR = "CFDLAB_DATA_URL"


def known_hashes() -> dict[str, str]:
    """Return ``{file name: sha256}`` for every data file with a sha256 in ``registry.toml``.

    Returns
    -------
    dict of str to str
        File names are the basenames of the ``data`` entries (e.g. ``"mkm1999_re180.csv"``).
    """
    out: dict[str, str] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "data" in node and "sha256" in node:
                out[pathlib.PurePosixPath(str(node["data"])).name] = str(node["sha256"])
            for v in node.values():
                walk(v)

    walk(tomllib.loads(_REGISTRY.read_text(encoding="utf-8")))
    return out


def _copy_file_url(url: str, output_file: Any, _pooch: Any) -> None:
    """Pooch downloader callable: copy the local file named by a ``file://`` URL into ``output_file``."""
    src = pathlib.Path(url2pathname(unquote(urlparse(url).path)))
    # urlparse of file:///C:/x gives "/C:/x"; url2pathname handles the drive form on Windows.
    if isinstance(output_file, str | os.PathLike):  # pooch passes a path (or a file object for some callers)
        shutil.copyfile(src, output_file)
        return
    with open(src, "rb") as f:
        shutil.copyfileobj(f, output_file)


def fetch(name: str, *, base_url: str | None = None, cache: pathlib.Path | None = None) -> pathlib.Path:
    """Fetch the reference data file ``name`` into ``cache`` and verify its sha256.

    Parameters
    ----------
    name : str
        File name from ``known_hashes()``.
    base_url : str, optional
        Directory URL holding the files (``https://`` or ``file://``); defaults to ``$CFDLAB_DATA_URL``.
    cache : pathlib.Path, optional
        Cache directory; defaults to ``pooch.os_cache("cfdlab")``.

    Returns
    -------
    pathlib.Path
        Path of the verified cached file.

    Raises
    ------
    KeyError
        If ``name`` has no sha256 in the registry.
    ValueError
        If no source URL is given, or the downloaded bytes do not match the registry sha256.
    """
    hashes = known_hashes()
    if name not in hashes:
        raise KeyError(f"{name}: no sha256 in registry.toml (known: {sorted(hashes)})")
    url = base_url or os.environ.get(ENV_VAR)
    if not url:
        raise ValueError(f"no data source: pass base_url or set {ENV_VAR}")
    path = cache if cache is not None else pathlib.Path(str(pooch.os_cache("cfdlab")))
    p = pooch.create(
        path=path,
        base_url=url if url.endswith("/") else url + "/",
        registry={name: f"sha256:{hashes[name]}"},
    )
    downloader: Any = _copy_file_url if url.startswith("file:") else None  # pooch types it as a Downloader protocol
    return pathlib.Path(p.fetch(name, downloader=downloader))
