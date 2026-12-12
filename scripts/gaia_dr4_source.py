"""Shared ESA Gaia DR4 source and distance columns for catalog builds."""

import hashlib
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"

SOURCE_FIELDS = {
    "ra": "ra",
    "dec": "dec",
    "g": "phot_g_mean_mag",
    "bp": "phot_bp_mean_mag",
    "rp": "phot_rp_mean_mag",
    "g_flux_over_error": "phot_g_mean_flux_over_error",
    "bp_flux_over_error": "phot_bp_mean_flux_over_error",
    "rp_flux_over_error": "phot_rp_mean_flux_over_error",
    "ruwe": "ruwe",
    "pmra": "pmra",
    "pmdec": "pmdec",
    "parallax_mas": "parallax",
    "parallax_error_mas": "parallax_error",
}
DISTANCE_FIELDS = {
    "distance_parsecs": "distance_gspphot",
    "lower_parsecs": "distance_gspphot_lower",
    "upper_parsecs": "distance_gspphot_upper",
}


def healpix_center_ring(order, pixel):
    """North-to-south ring of a NESTED cell's center."""
    side = 1 << order
    face, within = divmod(pixel, side * side)
    x = sum(((within >> (2 * i)) & 1) << i for i in range(order))
    y = sum(((within >> (2 * i + 1)) & 1) << i for i in range(order))
    return (2 + face // 4) * side - x - y - 1


def hemisphere_pixels(order, northern):
    """Partition NESTED cells, giving equator-crossing cells to the northern pass."""
    equator = 2 << order
    for pixel in range(12 << (2 * order)):
        # The north vertex is one ring above the center.
        if (healpix_center_ring(order, pixel) <= equator) == northern:
            yield pixel


def science_columns():
    return (
        ["g.source_id", "g.ref_epoch"]
        + [f"g.{name}" for name in SOURCE_FIELDS.values()]
        + [f"p.{name}" for name in DISTANCE_FIELDS.values()]
    )


def fetch(url):
    with urlopen(url, timeout=90) as response:
        return response.read()


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def finite(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
