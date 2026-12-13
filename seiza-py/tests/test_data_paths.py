"""Catalog path resolution through the bindings.

Opening real catalogs needs data files, so these tests exercise the
resolution wiring through its error paths: directories with nothing
usable and missing files must raise FileNotFoundError with the same
messages the Rust library produces.
"""

import pytest

import seiza


def test_open_directory_without_a_catalog_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="star catalog"):
        seiza.StarCatalog.open(tmp_path)


def test_open_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        seiza.StarCatalog.open(tmp_path / "nope.bin")


def test_blind_index_directory_without_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="blind index"):
        seiza.BlindIndex.open(tmp_path)


def test_blind_index_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        seiza.BlindIndex.open(tmp_path / "nope.idx")


def test_catalog_download_rejects_an_unknown_release(tmp_path):
    with pytest.raises(ValueError, match="expected dr4, dr4-g17 or dr3"):
        seiza.fetch_catalogs(cache_dir=tmp_path, gaia_release="dr2")


def test_compact_dr4_release_recognizes_the_g17_selection_before_downloading(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        seiza.fetch_catalogs("missing.idx", cache_dir=tmp_path, gaia_release="dr4-g17")


def test_dr4_solver_selection_rejects_a_different_release(tmp_path):
    with pytest.raises(ValueError, match="requires Gaia DR4 G17"):
        seiza.fetch_catalogs("gaia-dr4-solver", cache_dir=tmp_path, gaia_release="dr3")


def test_optional_regional_products_reject_out_of_range_pixels(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        seiza.fetch_catalogs("gaia-dr4-xp-pixel-00000768.bin", cache_dir=tmp_path)
