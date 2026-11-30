"""reference() refuses anything not VERIFIED with provenance (criterion P00-C04)."""

import hashlib
import math
import tomllib

import numpy as np
import pytest

from cfdlab.testing import provenance

pytestmark = pytest.mark.unit

GOOD = """
[ok]
value = 2.5
band = 0.1
band_kind = "published"
units = "m/s"
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "VERIFIED"

[unverified]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5 m/s"
status = "UNVERIFIED"

[conflict]
value = 2.5
source = "A; B"
locator = "Table 1; Table 3"
quote = "2.5; 2.6"
status = "CONFLICT"

[noquote]
value = 2.5
source = "Primary source"
locator = "Table 1"
quote = ""
status = "VERIFIED"

[nolocator]
value = 2.5
source = "Primary source"
locator = ""
quote = "u = 2.5"
status = "VERIFIED"

[nanvalue]
value = nan
source = "Primary source"
locator = "Table 1"
quote = "u = 2.5"
status = "VERIFIED"

[nested.inner]
value = 1.0
source = "Primary source"
locator = "eq. 4"
quote = "x = 1"
status = "VERIFIED"

[table]
data = "data/table.csv"
sha256 = "SHA"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"

[badtable]
data = "data/table.csv"
sha256 = "0000"
source = "Primary source"
locator = "Table II"
quote = "see table"
status = "VERIFIED"
"""


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """Point provenance at a temporary registry with one CSV table."""
    (tmp_path / "references" / "data").mkdir(parents=True)
    csv = tmp_path / "references" / "data" / "table.csv"
    csv.write_bytes(b"# provenance: test\n0.0,1.0\n0.5,2.0\n")
    reg = tmp_path / "references" / "registry.toml"
    reg.write_text(GOOD.replace("SHA", hashlib.sha256(csv.read_bytes()).hexdigest()), encoding="utf-8")
    monkeypatch.setattr(provenance, "PKG", tmp_path)
    monkeypatch.setattr(provenance, "REGISTRY", reg)
    provenance._load.cache_clear()
    yield reg
    provenance._load.cache_clear()


def test_verified_scalar(registry):
    """A VERIFIED entry with quote and locator returns its value, band and provenance."""
    r = provenance.reference("ok")
    assert (r.value, r.band, r.units, r.locator, r.quote) == (2.5, 0.1, "m/s", "Table 1", "u = 2.5 m/s")


def test_dotted_key(registry):
    """Nested tables are addressed by dotted keys."""
    assert provenance.reference("nested.inner").value == 1.0


@pytest.mark.parametrize("key", ["unverified", "conflict", "noquote", "nolocator", "missing", "nested.missing"])
def test_refuses_incomplete(registry, key):
    """UNVERIFIED, CONFLICT, missing quote or locator, and missing keys all raise."""
    with pytest.raises(provenance.UnverifiedReference):
        provenance.reference(key)


def test_refuses_nan_value(registry):
    """A VERIFIED status with a nan value raises: the value was never filled."""
    with pytest.raises(provenance.UnverifiedReference, match="nan"):
        provenance.reference("nanvalue")


def test_table_sha_checked(registry):
    """Tabular data loads only when its sha256 matches the registry entry."""
    r = provenance.reference("table")
    assert isinstance(r.value, np.ndarray)
    assert r.value.shape == (2, 2)
    with pytest.raises(provenance.UnverifiedReference, match="sha256 mismatch"):
        provenance.reference("badtable")


# The 26 leaf keys of the Phase 0 seed (KICKOFF Appendix G).
SEED_KEYS = frozenset(
    {
        "chandrasekhar1961_ra_c",
        "ergun1952",
        "ghia1982",
        "ginzburg_trt_magic",
        "hairer_wanner_rk4_imag_limit",
        "hiocfd_tgv1600",
        "johnson1985_hertz",
        "lamb_kirchhoff_ellipse",
        "martin_moyce1952",
        "mkm1999",
        "orszag1971_re_c",
        "ouertatani2008_nu",
        "pope2000_keps_decay",
        "richardson_zaki1954",
        "schafer_turek1996_2d1",
        "schafer_turek1996_2d2",
        "tgv_compressible_reference",
        "toro2009_table4_1",
        "toro2009_table4_2",
        "turek_hron2006_cfd",
        "turek_hron2006_csm",
        "turek_hron2006_fsi1",
        "turek_hron2006_fsi2",
        "turek_hron2006_fsi3",
        "wilcox2006_komega",
        "zhong1996_solcx",
    }
)
# Every leaf that has left the seed state, with its verification method (docs/decisions/gates.md rules 1-2):
# "derived" (rule 1) or "tabulated" (rule 2, read in an open primary source). Each entry is added deliberately,
# in the same commit as the registry change, and is checked in full below.
VERIFIED_KEYS: dict[str, str] = {
    "hairer_wanner_rk4_imag_limit": "derived",
    "orszag1971_re_c": "tabulated",
    "hiocfd_tgv1600.series": "tabulated",
    "hiocfd_tgv1600.peak_dissipation": "tabulated",
    "hiocfd_tgv1600.peak_time": "tabulated",
    # Phase 05 build step P (docs/design/phase-05.md section 12).
    "chandrasekhar1961_ra_c.free_free": "derived",
    "chandrasekhar1961_ra_c.free_free_k": "derived",
    "schafer_turek1996_2d1.c_d": "tabulated",
    "schafer_turek1996_2d1.c_l": "tabulated",
    "schafer_turek1996_2d2.c_d_max": "tabulated",
    "schafer_turek1996_2d2.st": "tabulated",
    "ouertatani2008_nu.ra1e4": "tabulated",
    "ouertatani2008_nu.ra1e5": "tabulated",
    "ouertatani2008_nu.table2_ra1e5_n32": "tabulated",
    "ouertatani2008_nu.table2_ra1e5_n64": "tabulated",
    "ouertatani2008_nu.table2_ra1e5_n128": "tabulated",
    "ouertatani2008_nu.table2_ra1e5_n256": "tabulated",
    # Phase 07 build step P (docs/design/phase-07.md section 11).
    "zhong1996_solcx.solcx": "derived",
    "zhong1996_solcx.solkz": "derived",
    # Phase 04 P04-C10 (human ruling, docs/decisions/references.md "P04-C10 reference"; amendment 10).
    "tgv_compressible_reference.series": "tabulated",
    "tgv_compressible_reference.peak_dissipation": "tabulated",
    "tgv_compressible_reference.peak_time": "tabulated",
    # Phase 09 build step P (docs/design/phase-09.md section 11).
    "johnson1985_hertz": "derived",
    "lamb_kirchhoff_ellipse": "derived",
    "martin_moyce1952": "tabulated",
    "ergun1952.viscous": "tabulated",
    "ergun1952.inertial": "tabulated",
    # Phase 08 build step P (docs/design/phase-08.md section 11).
    "ginzburg_trt_magic": "derived",
    # Phase 7F build step P (docs/design/phase-7F.md section 10).
    "turek_hron2006_csm.params": "tabulated",
    "turek_hron2006_csm.csm1.ux": "tabulated",
    "turek_hron2006_csm.csm1.uy": "tabulated",
    "turek_hron2006_csm.csm2.ux": "tabulated",
    "turek_hron2006_csm.csm2.uy": "tabulated",
    "turek_hron2006_csm.csm3.ux_mean": "tabulated",
    "turek_hron2006_csm.csm3.ux_amp": "tabulated",
    "turek_hron2006_csm.csm3.uy_mean": "tabulated",
    "turek_hron2006_csm.csm3.uy_amp": "tabulated",
    "turek_hron2006_csm.csm3.freq_x": "tabulated",
    "turek_hron2006_csm.csm3.freq_y": "tabulated",
    "turek_hron2006_cfd.params": "tabulated",
    "turek_hron2006_cfd.cfd1.drag": "tabulated",
    "turek_hron2006_cfd.cfd1.lift": "tabulated",
    "turek_hron2006_cfd.cfd2.drag": "tabulated",
    "turek_hron2006_cfd.cfd2.lift": "tabulated",
    "turek_hron2006_fsi1.params": "tabulated",
    "turek_hron2006_fsi1.ux": "tabulated",
    "turek_hron2006_fsi1.uy": "tabulated",
    "turek_hron2006_fsi1.drag": "tabulated",
    "turek_hron2006_fsi1.lift": "tabulated",
    "turek_hron2006_fsi2.params": "tabulated",
    "turek_hron2006_fsi2.ux_mean": "tabulated",
    "turek_hron2006_fsi2.ux_amp": "tabulated",
    "turek_hron2006_fsi2.freq_x": "tabulated",
    "turek_hron2006_fsi2.uy_mean": "tabulated",
    "turek_hron2006_fsi2.uy_amp": "tabulated",
    "turek_hron2006_fsi2.freq_y": "tabulated",
    "turek_hron2006_fsi3.params": "tabulated",
    "turek_hron2006_fsi3.ux_mean": "tabulated",
    "turek_hron2006_fsi3.ux_amp": "tabulated",
    "turek_hron2006_fsi3.freq_x": "tabulated",
    "turek_hron2006_fsi3.uy_mean": "tabulated",
    "turek_hron2006_fsi3.uy_amp": "tabulated",
    "turek_hron2006_fsi3.freq_y": "tabulated",
    # Phase 10 build step P (docs/design/phase-10.md section 10).
    "mkm1999.re180": "tabulated",
    "mkm1999.re395": "tabulated",
    "mkm1999.re590": "tabulated",
}
# Dotted leaf keys added after the seed (e.g. sub-keys of a split seed entry, or a substitute source).
ADDED_KEYS: frozenset[str] = frozenset(
    {
        "hiocfd_tgv1600.series",
        "hiocfd_tgv1600.peak_dissipation",
        "hiocfd_tgv1600.peak_time",
        # Phase 05 build step P (docs/design/phase-05.md section 12).
        "ghia1982.re100_u",
        "ghia1982.re100_v",
        "ghia1982.re1000_u",
        "ghia1982.re1000_v",
        "botella_peyret1998.re1000_u",
        "botella_peyret1998.re1000_v",
        "schafer_turek1996_2d1.c_d",
        "schafer_turek1996_2d1.c_l",
        "schafer_turek1996_2d2.c_d_max",
        "schafer_turek1996_2d2.c_l_max",
        "schafer_turek1996_2d2.st",
        "chandrasekhar1961_ra_c.free_free",
        "chandrasekhar1961_ra_c.free_free_k",
        "chandrasekhar1961_ra_c.rigid_rigid",
        "chandrasekhar1961_ra_c.rigid_rigid_k",
        "ouertatani2008_nu.ra1e4",
        "ouertatani2008_nu.ra1e5",
        "ouertatani2008_nu.table2_ra1e5_n32",
        "ouertatani2008_nu.table2_ra1e5_n64",
        "ouertatani2008_nu.table2_ra1e5_n128",
        "ouertatani2008_nu.table2_ra1e5_n256",
        # Phase 07 build step P (docs/design/phase-07.md section 11).
        "zhong1996_solcx.solcx",
        "zhong1996_solcx.solkz",
        # Phase 04 P04-C10 (human ruling, docs/decisions/references.md "P04-C10 reference"; amendment 10).
        "tgv_compressible_reference.series",
        "tgv_compressible_reference.peak_dissipation",
        "tgv_compressible_reference.peak_time",
        # Phase 09 build step P (docs/design/phase-09.md section 11).
        "ergun1952.viscous",
        "ergun1952.inertial",
        "richardson_zaki1954.n_low_re",
        # Human ruling 2026-11-25 (OQ15', docs/decisions/gates.md): wen_yu1966 added to P09-C11 (not a seed key).
        "wen_yu1966.c1",
        "wen_yu1966.c2",
        "wen_yu1966.voidage_exponent",
        # Phase 7F build step P (docs/design/phase-7F.md section 10).
        "turek_hron2006_csm.params",
        "turek_hron2006_csm.csm1.ux",
        "turek_hron2006_csm.csm1.uy",
        "turek_hron2006_csm.csm2.ux",
        "turek_hron2006_csm.csm2.uy",
        "turek_hron2006_csm.csm3.ux_mean",
        "turek_hron2006_csm.csm3.ux_amp",
        "turek_hron2006_csm.csm3.uy_mean",
        "turek_hron2006_csm.csm3.uy_amp",
        "turek_hron2006_csm.csm3.freq_x",
        "turek_hron2006_csm.csm3.freq_y",
        "turek_hron2006_cfd.params",
        "turek_hron2006_cfd.cfd1.drag",
        "turek_hron2006_cfd.cfd1.lift",
        "turek_hron2006_cfd.cfd2.drag",
        "turek_hron2006_cfd.cfd2.lift",
        "turek_hron2006_fsi1.params",
        "turek_hron2006_fsi1.ux",
        "turek_hron2006_fsi1.uy",
        "turek_hron2006_fsi1.drag",
        "turek_hron2006_fsi1.lift",
        "turek_hron2006_fsi2.params",
        "turek_hron2006_fsi2.ux_mean",
        "turek_hron2006_fsi2.ux_amp",
        "turek_hron2006_fsi2.freq_x",
        "turek_hron2006_fsi2.uy_mean",
        "turek_hron2006_fsi2.uy_amp",
        "turek_hron2006_fsi2.freq_y",
        "turek_hron2006_fsi3.params",
        "turek_hron2006_fsi3.ux_mean",
        "turek_hron2006_fsi3.ux_amp",
        "turek_hron2006_fsi3.freq_x",
        "turek_hron2006_fsi3.uy_mean",
        "turek_hron2006_fsi3.uy_amp",
        "turek_hron2006_fsi3.freq_y",
        # Phase 10 build step P (docs/design/phase-10.md section 10).
        "mkm1999.re180",
        "mkm1999.re395",
        "mkm1999.re590",
    }
)
# Seed leaves that were turned into containers of sub-keys (their sub-keys are listed in ADDED_KEYS).
SPLIT_KEYS: frozenset[str] = frozenset(
    {
        "hiocfd_tgv1600",
        "ghia1982",
        "schafer_turek1996_2d1",
        "schafer_turek1996_2d2",
        "chandrasekhar1961_ra_c",
        "ouertatani2008_nu",
        "zhong1996_solcx",
        "tgv_compressible_reference",
        "ergun1952",
        "richardson_zaki1954",
        # Phase 7F build step P (docs/design/phase-7F.md section 10).
        "turek_hron2006_cfd",
        "turek_hron2006_csm",
        "turek_hron2006_fsi1",
        "turek_hron2006_fsi2",
        "turek_hron2006_fsi3",
        # Phase 10 build step P (docs/design/phase-10.md section 10).
        "mkm1999",
    }
)


def _leaves(node: dict, prefix: str = "") -> dict[str, dict]:
    """Registry leaves (tables with a status) by dotted key."""
    out: dict[str, dict] = {}
    for k, v in node.items():
        if isinstance(v, dict):
            key = f"{prefix}.{k}" if prefix else k
            out.update({key: v} if "status" in v else _leaves(v, key))
    return out


def test_shipped_registry_seed_is_unverified():
    """Phase 0 seed (KICKOFF Appendix G): every shipped key is UNVERIFIED with nan value and empty quote.

    Exceptions (human standing rules 1-2, docs/decisions/gates.md): the leaf key set is exactly the seed minus
    SPLIT_KEYS plus ADDED_KEYS, and only keys listed in VERIFIED_KEYS may be VERIFIED. Each listed key is checked
    in full: method, a derivation quote and finite value (derived), or a non-empty quote and a finite value or a
    sha256-checked data table (tabulated); reference() returns it. Every other leaf stays in the seed state.
    """
    provenance._load.cache_clear()
    data = _leaves(tomllib.loads(provenance.REGISTRY.read_text(encoding="utf-8")))
    assert set(data) == (SEED_KEYS - SPLIT_KEYS) | ADDED_KEYS
    assert set(VERIFIED_KEYS) <= set(data)
    for key, node in data.items():
        assert node["source"], key
        assert node["locator"], key
        method = VERIFIED_KEYS.get(key)
        if method is not None:
            assert node["status"] == "VERIFIED", key
            assert node["method"] == method, key
            assert node["quote"], key
            if method == "derived":
                assert math.isfinite(node["value"]), key
                assert "Derivation" in node["quote"], key
            else:
                assert method == "tabulated", key
                assert "data" in node or math.isfinite(node["value"]), key
            ref = provenance.reference(key)
            if "data" not in node:
                assert ref.value == node["value"], key
            continue
        assert node["status"] == "UNVERIFIED", key
        assert math.isnan(node["value"]), key
        assert node["quote"] == "", key
        with pytest.raises(provenance.UnverifiedReference):
            provenance.reference(key)
