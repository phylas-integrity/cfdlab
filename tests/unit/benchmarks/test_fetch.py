"""Reference-data fetcher: every download is verified against the sha256 recorded in registry.toml (P13-C02).

No test touches the network: sources are local ``file://`` directories. No reference key is read; the digests
under test are the registry's own ``sha256`` fields.
"""

import hashlib
import pathlib
import shutil

import pytest

from cfdlab.benchmarks import fetch

pytestmark = pytest.mark.unit

DATA = pathlib.Path(fetch.__file__).resolve().parents[1] / "references" / "data"


def _source(tmp_path: pathlib.Path) -> pathlib.Path:
    src = tmp_path / "src"
    shutil.copytree(DATA, src)
    return src


def test_known_hashes_match_the_shipped_files() -> None:
    """The registry's sha256 fields (the fetcher's trust anchor) equal the digests of the shipped CSV files."""
    known = fetch.known_hashes()
    assert len(known) >= 11
    for name, digest in known.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name


def test_fetch_from_file_url_verifies_and_caches(tmp_path: pathlib.Path) -> None:
    """A file:// source is fetched into the cache, the bytes match, and every known name is fetchable."""
    src = _source(tmp_path)
    cache = tmp_path / "cache"
    for name in fetch.known_hashes():
        p = fetch.fetch(name, base_url=src.as_uri(), cache=cache)
        assert p.parent == cache
        assert p.read_bytes() == (DATA / name).read_bytes()


def test_corrupted_source_is_rejected(tmp_path: pathlib.Path) -> None:
    """A source file whose bytes differ from the registry sha256 raises ValueError and leaves no cached file."""
    src = _source(tmp_path)
    name = "martin_moyce1952.csv"
    (src / name).write_bytes((src / name).read_bytes() + b"1,2\n")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="sha256"):
        fetch.fetch(name, base_url=src.as_uri(), cache=cache)
    assert not (cache / name).exists()


def test_tampered_cache_is_redownloaded(tmp_path: pathlib.Path) -> None:
    """A cached file with a wrong digest is replaced by a fresh verified download."""
    src = _source(tmp_path)
    cache = tmp_path / "cache"
    name = "mkm1999_re180.csv"
    p = fetch.fetch(name, base_url=src.as_uri(), cache=cache)
    p.write_bytes(b"tampered")
    p2 = fetch.fetch(name, base_url=src.as_uri(), cache=cache)
    assert p2.read_bytes() == (DATA / name).read_bytes()


def test_unknown_name_raises_keyerror(tmp_path: pathlib.Path) -> None:
    """Only files with a registry sha256 can be fetched; anything else raises KeyError."""
    with pytest.raises(KeyError, match=r"not_registered\.csv"):
        fetch.fetch("not_registered.csv", base_url=tmp_path.as_uri(), cache=tmp_path / "c")


def test_missing_base_url_raises(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With neither base_url nor CFDLAB_DATA_URL there is no source; ValueError names the variable."""
    monkeypatch.delenv("CFDLAB_DATA_URL", raising=False)
    with pytest.raises(ValueError, match="CFDLAB_DATA_URL"):
        fetch.fetch("martin_moyce1952.csv", cache=tmp_path / "c")


def test_base_url_from_environment(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CFDLAB_DATA_URL supplies the source when base_url is omitted."""
    src = _source(tmp_path)
    monkeypatch.setenv("CFDLAB_DATA_URL", src.as_uri())
    p = fetch.fetch("martin_moyce1952.csv", cache=tmp_path / "c")
    assert p.read_bytes() == (DATA / "martin_moyce1952.csv").read_bytes()
