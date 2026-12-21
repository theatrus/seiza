"""The starless model's known-truth composites: stars put back into a clean
sky, their truth, and the catalogue fit of them."""

import json
import math

import numpy as np
import pytest

from seiza_training import starless_bank as bank
from seiza_training import starless_sky as ss
from seiza_training import starless_stars as stars


def clean_sky_case(rng, size=(400, 400), count=150, faintest=19.0):
    """A smooth sky with noise, and a clean-sky star table as the pass
    leaves one: magnitudes, and fluxes on a scale of 1 and zero 25."""
    yy, xx = np.mgrid[0:size[0], 0:size[1]].astype(np.float64)
    sky = 100.0 + 20.0 * np.exp(-((xx - 200) ** 2 + (yy - 180) ** 2) / (2 * 90.0**2))
    noise_level = 2.0
    sky = (sky + rng.standard_normal(size) * noise_level).astype(np.float32)
    magnitudes = rng.uniform(13.0, faintest, count)
    flux = 10 ** (-0.4 * (magnitudes - 25.0))
    table = np.zeros((count, len(ss.STAR_COLUMNS)))
    col = {name: index for index, name in enumerate(ss.STAR_COLUMNS)}
    table[:, col["x"]], table[:, col["y"]] = rng.uniform(0, size[1], count), rng.uniform(0, size[0], count)
    table[:, col["magnitude"]], table[:, col["flux"]] = magnitudes, flux
    table[:, col["flux_error"]] = flux / 1000.0
    summary = {"fwhm_px": 4.0, "photon_term": 0.5, "clip_level": 30000.0}
    return sky, table, summary, np.full(size, noise_level, np.float32)


def test_a_composite_s_layers_add_back_and_its_stars_are_the_stack_s_kind(monkeypatch):
    # Without galaxies, the starless truth is the clean sky.
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    rng = np.random.default_rng(5)
    sky, table, summary, noise = clean_sky_case(rng)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise)
    # The truths add back to the input, and the starless one is the sky.
    np.testing.assert_allclose(made["starless"] + made["stars"], made["input"], atol=1e-3)
    np.testing.assert_array_equal(made["starless"], sky)
    count = len(made["placed"])
    assert bank.DENSITY[0] * len(table) - 1 <= count <= bank.DENSITY[1] * len(table) + 1
    # The stars' light is what was put back, at the stack's magnitude scale.
    put = made["placed"][:, 3]
    np.testing.assert_allclose(put, 10 ** (-0.4 * (made["placed"][:, 2] - 25.0)), rtol=1e-9)
    # All of a star far from the edges is drawn; the light is the stars'
    # (less what falls off the edges, plus the few halos).
    star = int(np.argmin(np.abs(made["placed"][:, 0] - 200) + np.abs(made["placed"][:, 1] - 200)))
    lone = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    alone = np.zeros_like(made["light"], dtype=np.float64)
    x, y, _, flux = made["placed"][star]
    stamp = lone.stamp_for(x, y, flux, float(np.median(noise)))
    bank.add_star(alone, stamp, x, y, flux)
    # (the shift by a fraction of a pixel loses a sliver of the stamp's edge)
    assert alone.sum() == pytest.approx(flux * stamp.sum(), rel=1e-3)
    assert 0.8 * put.sum() < made["light"].sum() < 1.2 * put.sum()
    # Nothing over the clip level, and the stars' photon noise where they
    # are bright.
    assert np.nanmax(made["input"]) <= summary["clip_level"]
    bright = made["light"] > 500.0
    shot = (made["stars"] - made["light"])[bright]
    unclipped = made["input"][bright] < summary["clip_level"]
    ratio = np.var(shot[unclipped]) / np.mean(summary["photon_term"] * made["light"][bright][unclipped])
    assert ratio == pytest.approx(1.0, rel=0.25)


def one_bright_star_case(rng):
    """Faint stars and one far brighter, so its light stands alone."""
    sky, table, summary, noise = clean_sky_case(rng, size=(500, 500), count=300, faintest=19.0)
    col = {name: index for index, name in enumerate(ss.STAR_COLUMNS)}
    table[:, col["magnitude"]] = np.clip(table[:, col["magnitude"]], 17.0, None)
    # Several bright entries, so a draw of the table always takes one.
    table[:5, col["magnitude"]] = 9.0
    table[:, col["flux"]] = 10 ** (-0.4 * (table[:, col["magnitude"]] - 25.0))
    table[:, col["flux_error"]] = table[:, col["flux"]] / 1000.0
    return sky, table, summary, noise


def annulus(made, star, inner, outer):
    x, y = star[0], star[1]
    yy, xx = np.mgrid[0:made["light"].shape[0], 0:made["light"].shape[1]]
    distance = np.hypot(xx - x, yy - y)
    return float(made["light"][(distance >= inner) & (distance < outer)].mean())


def redrawn(made, telescope, noise, *, without=()):
    """The composite's stars drawn again from its own list, with their
    plain profiles alone (no halos), each on the stamp `composite` picks,
    leaving out those `without` lists."""
    light = np.zeros(made["light"].shape, dtype=np.float64)
    floor = float(np.nanmedian(noise))
    for index, (x, y, _, flux) in enumerate(made["placed"]):
        if index not in without:
            bank.add_star(light, telescope.stamp_for(x, y, flux, floor), x, y, flux)
    return light


def test_a_sharp_star_moved_within_its_pixel_leaves_no_cross_and_keeps_its_light():
    # A core narrower than its sampling, as a well-focused pupil's: moved by
    # Fourier transform it rings along its row and column far past its
    # light; moved as the fit draws it, by Lanczos-3, it does not.
    stamp = stars.moffat_stamp(101, 1.2, 3.0)
    light = np.zeros((201, 201))
    bank.add_star(light, stamp, 100.3, 99.6, 1e6)
    assert light.sum() == pytest.approx(1e6 * stamp.sum(), rel=1e-6)
    fourier = np.zeros((201, 201))
    fourier[50:151, 50:151] = 1e6 * ss.placed(stamp, 100.3, 99.6)
    yy, xx = np.mgrid[0:201, 0:201]
    distance = np.hypot(xx - 100.3, yy - 99.6)
    along = ((np.abs(yy - 100) <= 1) | (np.abs(xx - 100) <= 1)) & (distance > 20) & (distance < 45)
    off = ~along & (distance > 20) & (distance < 45)

    def cross(plane):
        """The most light along the row and column 20-45 px out, over the
        most off them at those distances (the Moffat's own wing)."""
        return np.abs(plane[along]).max() / np.abs(plane[off]).max()

    assert cross(fourier) > 5.0
    assert cross(light) < 1.5


def test_the_brightest_stars_carry_halos_wider_than_their_stamps():
    plain = stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0)
    telescope = bank.Telescope(stamp=plain, fwhm=4.0)
    sky, table, summary, noise = one_bright_star_case(np.random.default_rng(6))
    made = bank.composite(sky, table, summary, telescope, np.random.default_rng(16), noise)
    halos = made["light"] - redrawn(made, telescope, noise)
    bright = made["placed"][np.argmin(made["placed"][:, 2])]
    share = halos.sum() / made["placed"][made["placed"][:, 2] <= bright[2] + 0.5, 3].sum()
    # The halos hold their share of the bright stars' light...
    assert bank.HALO_LIGHT[0] * 0.8 < share < (bank.HALO_LIGHT[1] + bank.RING_LIGHT[1]) * 1.2
    # ...far past the core (30 to 40 px, 8 to 10 FWHM), where the star's own
    # profile has next to none.
    own = bright[3] * float(np.mean([plain[bank.WIDE_STAMP // 2, bank.WIDE_STAMP // 2 + r] for r in range(30, 40)]))
    assert annulus({"light": halos}, bright, 30, 40) > 20 * own


def test_a_halo_reaches_as_far_as_its_light_stays_over_the_noise(monkeypatch):
    # A halo's reach is where its profile falls to HALO_FADE of the noise.
    for light, fwhm, beta in ((1e6, 10.0, 1.2), (3e4, 6.0, 1.8)):
        reach = bank.halo_reach(light, fwhm, beta, 2.0)
        alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
        middle = light * (beta - 1.0) / (math.pi * alpha**2)
        assert middle * (1 + reach**2 / alpha**2) ** -beta == pytest.approx(bank.HALO_FADE * 2.0, rel=1e-6)
    assert bank.halo_reach(1e12, 10.0, 1.1, 2.0) == bank.HALO_REACH
    assert bank.halo_reach(1.0, 10.0, 1.5, 2.0) == 20.0
    # On 2 px stars, a bright star's shallow halo runs on far past the 6 × 8
    # star widths (48 px) its stamps once ended at, past the window's edge.
    monkeypatch.setattr(bank, "HALO_BETA", (1.2, 1.2))
    monkeypatch.setattr(bank, "HALO_LIGHT", (0.1, 0.1))
    monkeypatch.setattr(bank, "RING_SHARE", 0.0)
    plain = stars.moffat_stamp(bank.WIDE_STAMP, 2.0, 3.0)
    telescope = bank.Telescope(stamp=plain, fwhm=2.0)
    sky, table, summary, noise = one_bright_star_case(np.random.default_rng(6))
    summary = dict(summary, fwhm_px=2.0, clip_level=None)
    made = bank.composite(sky, table, summary, telescope, np.random.default_rng(16), noise)
    bright = made["placed"][np.argmin(made["placed"][:, 2])]
    halos = {"light": made["halos"]}
    assert annulus(halos, bright, 60, 80) > 0.25 * 2.0
    assert annulus(halos, bright, 60, 80) < annulus(halos, bright, 30, 40)


def test_a_bright_star_is_drawn_as_far_as_its_light_reaches(monkeypatch):
    monkeypatch.setattr(bank, "HALO_STARS", 0.0)
    plain = stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 1.5)
    telescope = bank.Telescope(stamp=plain, fwhm=4.0)
    sky, table, summary, noise = one_bright_star_case(np.random.default_rng(9))
    made = bank.composite(sky, table, summary, telescope, np.random.default_rng(19), noise)
    np.testing.assert_allclose(made["light"], redrawn(made, telescope, noise), atol=1e-2)
    bright = made["placed"][int(np.argmin(made["placed"][:, 2]))]
    others = redrawn(made, telescope, noise, without={index for index in range(len(made["placed"]))
                                                      if made["placed"][index, 2] <= bright[2] + 0.5})
    # Its wings reach 20 to 26 px out (5 to 6.5 FWHM) as the profile has them
    # there, far past where a faint star's stamp ends.
    expected = bright[3] * float(np.mean([plain[bank.WIDE_STAMP // 2, bank.WIDE_STAMP // 2 + r] for r in range(20, 26)]))
    assert annulus({"light": made["light"] - others}, bright, 20, 26) == pytest.approx(expected, rel=0.3)
    faint = telescope.stamp_for(0.0, 0.0, 0.1, float(np.median(noise)))
    assert faint.shape[0] < 2 * 20 + 1


def test_a_star_s_stamp_reaches_as_far_as_its_light_and_ends_round():
    plain = stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 1.5)
    telescope = bank.Telescope(stamp=plain, fwhm=4.0)
    floor = 2.0
    for flux in (10.0, 1e4, 1e7):
        stamp = telescope.stamp_for(10.0, 10.0, flux, floor)
        reach = telescope.reach(flux, floor)
        half = stamp.shape[0] // 2
        distance = bank.radii(stamp.shape[0])
        # Out to its reach the stamp is the profile's, untouched...
        inside = distance <= min(reach, half / bank.FADE_BAND) - 1
        np.testing.assert_allclose(stamp[inside], bank.cropped(plain, stamp.shape[0])[inside])
        # ...past its reach the profile's light is under the fade...
        if half < bank.WIDE_STAMP // 2:
            middle = bank.WIDE_STAMP // 2
            assert flux * plain[middle, middle + int(math.ceil(reach)) + 1] < bank.FADE * floor
        # ...and it ends in a circle: nothing at its half side or past it.
        assert np.all(stamp[distance >= half] == 0.0)
        assert stamp[half, 0] == 0.0 and stamp[0, 0] == 0.0
    # The brighter, the further.
    assert telescope.reach(1e3, floor) < telescope.reach(1e6, floor)
    assert telescope.reach(1e-3, floor) == bank.CORE_REACH * 4.0


class StampField:
    """A stand-in for a PSF field: one stamp everywhere."""

    def __init__(self, stamp):
        self.stamp = stamp
        self.arrays = {"stamps": stamp[None, None]}

    def stamp_at(self, x, y):
        return self.stamp


def test_a_field_s_stamp_is_carried_on_by_a_wing_matched_where_it_ends():
    rng = np.random.default_rng(21)
    truth = stars.moffat_stamp(bank.WIDE_STAMP, 6.0, 2.5)
    # The field's stamp: the middle 65 px, with noise near its edges.
    small = bank.cropped(truth, 65) + rng.normal(0.0, 2e-6, (65, 65)) * (bank.radii(65) > 20)
    telescope = bank.Telescope(field=StampField(small), fwhm=6.0, wing_beta=2.5)
    stamp = telescope.stamp_for(0.0, 0.0, 1e8, 1.0)
    assert stamp.shape[0] > 65
    middle = stamp.shape[0] // 2
    along = stamp[middle, middle:]
    profile = truth[bank.WIDE_STAMP // 2, bank.WIDE_STAMP // 2:]
    # The field's own stamp in its trusted middle; past its edge a wing with
    # the profile's light, carried on smoothly.
    np.testing.assert_allclose(along[:15], profile[:15], rtol=1e-3)
    np.testing.assert_allclose(along[35:60], profile[35:60], rtol=0.15)
    # A faint star's stamp stays inside the field's own.
    assert telescope.stamp_for(0.0, 0.0, 1.0, 1.0).shape[0] <= 65


def test_bright_cores_clip_where_the_stack_clips():
    rng = np.random.default_rng(10)
    sky, table, summary, noise = one_bright_star_case(rng)
    summary = {**summary, "clip_level": 2000.0}
    made = bank.composite(sky, table, summary, bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0),
                          rng, noise)
    assert np.nanmax(made["input"]) == pytest.approx(2000.0)
    assert np.sum(made["input"] == np.float32(2000.0)) >= 4
    # The stars truth is what the image shows of them, clipped too.
    np.testing.assert_allclose(made["starless"] + made["stars"], made["input"], atol=1e-3)


def test_a_composite_is_fitted_as_the_runtime_fits_an_image(monkeypatch):
    # No made galaxy catalogued: within a catalogued galaxy the runtime
    # leaves a star it fits poorly, as a bright star's fit is, for the
    # galaxy's (test_the_fit_leaves_a_catalogued_made_galaxy_unmarked_...).
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED", 0.0)
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED_SHARP", 0.0)
    rng = np.random.default_rng(7)
    sky, table, summary, noise = clean_sky_case(rng, size=(500, 500), count=260, faintest=17.0)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise)
    fit = bank.fitted(made, noise)
    # The runtime's own fit of the composite from the catalogue's sources.
    listed = [(x, y, m) for x, y, m, _ in bank.catalogued(made)]
    free = np.nan_to_num(made["galaxies"]) > bank.HALO_FREE_GALAXY * noise
    twin = ss.runtime_fit(made["input"], listed, noise=noise, galaxies=made["catalogued"], halo_free=free)
    np.testing.assert_array_equal(fit["sky"], twin["sky"])
    assert fit["taken"] == twin["taken"] and fit["refine"] == twin["refine"]
    # The stars the composite shows: most of those put, not the faintest.
    assert 0.5 * len(listed) < fit["shown"] <= len(listed)
    kept = ~fit["mask"][20:-20, 20:-20]
    left = (fit["sky"] - made["starless"])[20:-20, 20:-20][kept]
    # The fit takes most of the stars out: what is left is near the noise.
    assert abs(float(np.nanmean(left))) < 0.5
    assert float(np.nanstd(left)) < 1.6 * float(np.median(noise))


def test_a_short_list_fits_only_the_sources_to_its_depth_and_none_without_a_solution(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED", 0.0)
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED_SHARP", 0.0)
    rng = np.random.default_rng(7)
    sky, table, summary, noise = clean_sky_case(rng, size=(500, 500), count=260, faintest=17.0)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise)
    whole = bank.fitted(made, noise)
    # To G 15: the runtime's fit from the sources to it, galaxies known.
    short = bank.fitted(made, noise, listed_to=15.0)
    listed = [(x, y, m) for x, y, m, _ in bank.catalogued(made) if m <= 15.0]
    free = np.nan_to_num(made["galaxies"]) > bank.HALO_FREE_GALAXY * noise
    twin = ss.runtime_fit(made["input"], listed, noise=noise, galaxies=made["catalogued"], halo_free=free)
    np.testing.assert_array_equal(short["sky"], twin["sky"])
    assert short["taken"] == twin["taken"]
    assert 0 < short["listed"] == len(listed) < whole["listed"]
    # No solution: nothing listed, no galaxy known, the detector's stars.
    unsolved = bank.fitted(made, noise, listed_to=-math.inf)
    alone = ss.runtime_fit(made["input"], [], noise=noise)
    np.testing.assert_array_equal(unsolved["sky"], alone["sky"])
    assert unsolved["listed"] == unsolved["shown"] == 0 < unsolved["detected"]


def test_a_short_list_s_depth_is_drawn_for_its_share_a_quarter_of_them_none():
    rng = np.random.default_rng(3)
    assert all(bank.list_depth(rng, 0.0) is None for _ in range(100))
    depths = [bank.list_depth(rng, 0.5) for _ in range(4000)]
    whole = sum(depth is None for depth in depths)
    none = sum(depth == -math.inf for depth in depths)
    drawn = [depth for depth in depths if depth is not None and math.isfinite(depth)]
    assert abs(whole / 4000 - 0.5) < 0.03
    assert abs(none / (4000 - whole) - bank.SHORT_UNSOLVED) < 0.04
    assert bank.SHORT_DEPTH[0] <= min(drawn) and max(drawn) <= bank.SHORT_DEPTH[1]


def test_a_listed_galaxy_may_carry_more_sources_about_its_middle(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (60.0, 60.0))
    monkeypatch.setattr(bank, "GALAXY_LISTED", 1.0)
    monkeypatch.setattr(bank, "GALAXY_MORE_SHARE", 1.0)
    monkeypatch.setattr(bank, "GALAXY_MORE", (2, 2))
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    finite = np.ones((400, 400), bool)
    _, listed, _ = bank.made_galaxies(finite.shape, finite, np.array([14.0, 15.0, 16.0]), (1.0, -25.0),
                                      telescope, np.random.default_rng(5))
    # Each galaxy's middle, then two more sources about it, fainter.
    assert len(listed) == 3 * round(400 * 400 / 1e6 * 60.0)
    for core, *more in listed.reshape(-1, 3, 4):
        for row in more:
            reach = math.hypot(row[0] - core[0], row[1] - core[1])
            assert bank.GALAXY_MORE_SPREAD[0] * 4.0 - 1e-9 <= reach <= bank.GALAXY_MORE_SPREAD[1] * 4.0 + 1e-9
            assert core[2] <= row[2] <= core[2] + bank.GALAXY_MORE_FAINTER[1]
            assert row[3] == pytest.approx(10 ** (-0.4 * (row[2] - 25.0)))


def test_a_galaxy_no_catalogue_lists_as_sharp_as_a_star_is_no_brighter_than_a_compact_galaxy_shows(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (20.0, 20.0))
    monkeypatch.setattr(bank, "GALAXY_LISTED", 1.0)
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED", 0.0)
    monkeypatch.setattr(bank, "GALAXY_CATALOGUED_SHARP", 0.0)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    finite = np.ones((600, 600), bool)
    bright = np.array([10.0, 10.5, 11.0])
    star_peak = float(bank.blur_for(telescope, 0.0, 0.0).max()) * 10 ** (-0.4 * (11.0 + 2.0 - 25.0))
    assert star_peak > 10.0 * bank.GALAXY_POINT_PEAK

    def made(disc):
        monkeypatch.setattr(bank, "GALAXY_DISC", disc)
        light, listed, ellipses = bank.made_galaxies(finite.shape, finite, bright, (1.0, -25.0), telescope,
                                                     np.random.default_rng(8), floor=1.0)
        assert len(ellipses) == 0
        return light, listed

    light, listed = made((0.25, 0.3))
    assert len(listed) == round(600 * 600 / 1e6 * 20.0)
    for x, y, core, flux in listed:
        peak = float(light[int(round(y)) - 3:int(round(y)) + 4, int(round(x)) - 3:int(round(x)) + 4].max())
        assert 0.9 * bank.GALAXY_POINT_PEAK < peak < 1.05 * bank.GALAXY_POINT_PEAK
        # Its source is dimmed with it, still fainter than the galaxy.
        assert flux == pytest.approx(10 ** (-0.4 * (core - 25.0)))
        assert core > 13.0
    # A large galaxy is as bright as drawn.
    light, listed = made((5.0, 6.0))
    assert float(light.max()) > 2.0 * bank.GALAXY_POINT_PEAK
    assert float(listed[:, 2].max()) <= 13.0 + bank.GALAXY_CORE[1]


def test_a_catalogued_galaxy_as_sharp_as_a_star_keeps_its_light_and_has_an_ellipse(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (20.0, 20.0))
    monkeypatch.setattr(bank, "GALAXY_LISTED", 1.0)
    monkeypatch.setattr(bank, "GALAXY_DISC", (0.25, 0.3))
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    finite = np.ones((600, 600), bool)

    def made(share):
        monkeypatch.setattr(bank, "GALAXY_CATALOGUED_SHARP", share)
        return bank.made_galaxies(finite.shape, finite, np.array([10.0, 10.5, 11.0]), (1.0, -25.0), telescope,
                                  np.random.default_rng(8), floor=1.0)

    _, dimmed, none = made(0.0)
    light, listed, ellipses = made(1.0)
    assert len(none) == 0 and len(ellipses) == len(listed) == round(600 * 600 / 1e6 * 20.0)
    # The same galaxies in the same places: the listing takes nothing from
    # the composite's stream.
    np.testing.assert_array_equal(listed[:, :2], dimmed[:, :2])
    np.testing.assert_array_equal(ellipses[:, :2], listed[:, :2])
    for (x, y, major, minor, _), core in zip(ellipses, listed[:, 2]):
        # As bright as drawn, its source too, and as wide as it shows.
        peak = float(light[int(round(y)) - 3:int(round(y)) + 4, int(round(x)) - 3:int(round(x)) + 4].max())
        assert peak > 5.0 * bank.GALAXY_POINT_PEAK
        assert core <= 13.0 + bank.GALAXY_CORE[1]
        assert bank.GALAXY_CATALOGUE_REACH * 4.0 <= minor <= major < bank.GALAXY_CATALOGUE_REACH * 4.2
    # The listing is drawn from the place alone, one in the share.
    places = np.random.default_rng(9).uniform(0, 600, (4000, 2))
    drawn = [bank.catalogued_draw(x, y, 0.6) for x, y in places]
    assert drawn == [bank.catalogued_draw(x, y, 0.6) for x, y in places]
    assert 0.57 < np.mean(drawn) < 0.63


def test_the_fit_leaves_a_catalogued_made_galaxy_unmarked_and_marks_one_listed_nowhere(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (150.0, 150.0))
    monkeypatch.setattr(bank, "GALAXY_LISTED", 1.0)
    monkeypatch.setattr(bank, "GALAXY_DISC", (0.25, 0.3))
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    marked = {}
    for share in (0.0, 1.0):
        monkeypatch.setattr(bank, "GALAXY_CATALOGUED", share)
        monkeypatch.setattr(bank, "GALAXY_CATALOGUED_SHARP", share)
        rng = np.random.default_rng(23)
        sky, table, summary, noise = clean_sky_case(rng, count=150)
        made = bank.composite(sky, table, summary, telescope, rng, noise)
        assert len(made["catalogued"]) == share * len(made["listed"])
        fit = bank.fitted(made, noise)
        taken = np.array([(x, y) for x, y, _ in fit["taken"]]).reshape(-1, 2)
        put = made["placed"][:, :2]
        # The galaxies' middles with no star put near them.
        middles = [(x, y) for x, y in made["listed"][:, :2] if np.min(np.hypot(*(put - (x, y)).T)) > 6.0]
        marked[share] = sum(bool(np.min(np.hypot(*(taken - middle).T)) < 1.5) for middle in middles)
    assert len(middles) >= 10
    # Listed nowhere, a galaxy is fitted and marked as a star; catalogued,
    # its source is the galaxy's, as the runtime takes a catalogued one.
    assert marked[1.0] == 0 and marked[0.0] >= 0.5 * len(middles)


def test_a_points_plane_marks_each_star_by_its_light_share():
    placed = np.array([[10.2, 20.7, 12.0, 0.0], [30.0, 5.0, 14.5, 0.0], [-3.0, 5.0, 10.0, 0.0]])
    plane = bank.points_plane(placed, (40, 40))
    assert plane[21, 10] == pytest.approx(10 ** (-0.4 * 2.0))
    assert plane[5, 30] == pytest.approx(10 ** (-0.4 * 4.5))
    assert np.count_nonzero(plane) == 2


def test_a_bank_holds_windows_whose_truth_adds_back_and_whose_mask_is_the_clean_sky_s(tmp_path, monkeypatch):
    import json

    from seiza_training.store import Store

    monkeypatch.setattr(bank, "PUPIL_SHARE", 1.0)
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    monkeypatch.setattr(bank, "LARGE_SHARE", 0.0)
    # A comet stack's window may hold a comet in its truth; none here.
    monkeypatch.setattr(bank, "TRAILED_HEAD_SHARE", 0.0)
    rng = np.random.default_rng(11)
    sky, table, summary, noise = clean_sky_case(rng, size=(500, 500), count=260, faintest=17.0)
    mask = np.zeros(sky.shape, bool)
    mask[0:120, 0:120] = True
    store = Store(tmp_path / "store", tmp_path / "scratch")
    here = ss.directory(store, "abc/deep")
    here.mkdir(parents=True)
    np.save(here / "sky.npy", sky)
    np.save(here / "mask.npy", mask)
    np.savez_compressed(here / "stars.npz", stars=table, columns=np.array(ss.STAR_COLUMNS))
    (here / "sky.json").write_text(json.dumps({**summary, "version": ss.CLEAN_SKY_VERSION}))
    done = bank.cut(store, [{"id": "abc/deep"}], work=tmp_path / "banks", draws=2, windows=3, side=128, seed=4,
                    workers=1)
    assert done["windows"] == 6 and done["telescopes"] == {"field": 0, "pupil": 6} and not done["dropped"]
    directory = tmp_path / "banks" / done["name"]
    planes = {name: np.load(directory / f"{name}.npy", mmap_mode="r")[:done["windows"]] for name in bank.PLANES}
    records = json.loads((directory / "sources.json").read_text())
    for index, record in enumerate(records):
        top, left = record["top"], record["left"]
        # The starless truth is the clean sky there, and the window's valid
        # plane is the clean sky's mask's complement.
        np.testing.assert_allclose(planes["starless"][index], sky[top:top + 128, left:left + 128], atol=1e-4)
        np.testing.assert_array_equal(planes["valid"][index].astype(bool), ~mask[top:top + 128, left:left + 128])
        assert planes["valid"][index].mean() >= bank.VALID_SHARE
    # The two draws are different composites of one sky.
    assert not np.array_equal(planes["input"][0], planes["input"][3])
    # A finished bank is opened, not cut again.
    assert bank.cut(store, [{"id": "abc/deep"}], work=tmp_path / "banks", draws=2, windows=3, side=128, seed=4,
                    workers=1) == done


def test_a_bank_with_short_lists_fits_the_same_composites_from_them(tmp_path, monkeypatch):
    from seiza_training.store import Store

    monkeypatch.setattr(bank, "PUPIL_SHARE", 1.0)
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    monkeypatch.setattr(bank, "LARGE_SHARE", 0.0)
    monkeypatch.setattr(bank, "TRAILED_SHARE", 0.0)
    rng = np.random.default_rng(11)
    sky, table, summary, noise = clean_sky_case(rng, size=(400, 400), count=200, faintest=17.0)
    store = Store(tmp_path / "store", tmp_path / "scratch")
    here = ss.directory(store, "abc/deep")
    here.mkdir(parents=True)
    np.save(here / "sky.npy", sky)
    np.save(here / "mask.npy", np.zeros(sky.shape, bool))
    np.savez_compressed(here / "stars.npz", stars=table, columns=np.array(ss.STAR_COLUMNS))
    (here / "sky.json").write_text(json.dumps({**summary, "version": ss.CLEAN_SKY_VERSION}))
    cut = {"work": tmp_path / "banks", "draws": 3, "windows": 2, "side": 128, "seed": 4, "workers": 1}
    plain = bank.cut(store, [{"id": "abc/deep"}], **cut)
    short = bank.cut(store, [{"id": "abc/deep"}], short_lists=1.0, **cut)
    assert short["name"] != plain["name"] and plain["short_list_windows"] == 0
    assert short["short_list_windows"] == short["windows"] == plain["windows"] == 6

    def opened(done):
        directory = tmp_path / "banks" / done["name"]
        planes = {name: np.load(directory / f"{name}.npy", mmap_mode="r")[:done["windows"]] for name in bank.PLANES}
        return planes, json.loads((directory / "sources.json").read_text())

    (plain_planes, plain_records), (short_planes, short_records) = opened(plain), opened(short)
    # The same composites and truths, fitted from shorter lists.
    for name in ("input", "starless", "halos", "valid"):
        np.testing.assert_array_equal(short_planes[name], plain_planes[name])
    assert not np.array_equal(short_planes["points"], plain_planes["points"])
    for record in plain_records:
        assert not record["unsolved"] and record["listed_to"] is None
    for record in short_records:
        assert record["unsolved"] != (record["listed_to"] is not None)
        assert record["unsolved"] or bank.SHORT_DEPTH[0] <= record["listed_to"] <= bank.SHORT_DEPTH[1]


def test_a_plain_bank_s_comet_stack_draws_hold_trailed_windows_with_nothing_fitted(tmp_path, monkeypatch):
    import json

    from seiza_training.store import Store

    monkeypatch.setattr(bank, "PUPIL_SHARE", 1.0)
    monkeypatch.setattr(bank, "TRAILED_SHARE", 1.0)
    monkeypatch.setattr(bank, "TRAILED_HEAD_SHARE", 0.0)
    monkeypatch.setattr(bank, "TRAILED_LENGTH", (8.0, 40.0))
    rng = np.random.default_rng(11)
    sky, table, summary, noise = clean_sky_case(rng, size=(400, 400), count=200, faintest=17.0)
    store = Store(tmp_path / "store", tmp_path / "scratch")
    here = ss.directory(store, "abc/deep")
    here.mkdir(parents=True)
    np.save(here / "sky.npy", sky)
    np.save(here / "mask.npy", np.zeros(sky.shape, bool))
    np.savez_compressed(here / "stars.npz", stars=table, columns=np.array(ss.STAR_COLUMNS))
    (here / "sky.json").write_text(json.dumps({**summary, "version": ss.CLEAN_SKY_VERSION}))
    done = bank.cut(store, [{"id": "abc/deep"}], work=tmp_path / "banks", draws=2, windows=2, side=128, seed=4,
                    workers=1)
    assert done["windows"] == 4 and done["trailed_windows"] == 4 and done["sharpened_windows"] == 0
    directory = tmp_path / "banks" / done["name"]
    planes = {name: np.load(directory / f"{name}.npy", mmap_mode="r")[:done["windows"]] for name in bank.PLANES}
    records = json.loads((directory / "sources.json").read_text())
    for index, record in enumerate(records):
        top, left = record["top"], record["left"]
        assert 8.0 <= record["trailed"]["length"] <= 40.0 and record["sharpened"] is None
        np.testing.assert_allclose(planes["starless"][index], sky[top:top + 128, left:left + 128], atol=1e-4)
        np.testing.assert_array_equal(planes["fit_starless"][index], planes["input"][index])
        assert not np.asarray(planes["fit_model"][index]).any() and np.asarray(planes["points"][index]).any()
        assert float(np.asarray(planes["noise"][index]).mean()) > 0.0


def test_a_pupil_telescope_has_the_stack_s_width():
    rng = np.random.default_rng(8)
    for _ in range(3):
        telescope = bank.pupil_telescope(rng, 4.0)
        stamp = telescope.stamp
        assert stamp.shape == (bank.WIDE_STAMP, bank.WIDE_STAMP) and stamp.sum() == pytest.approx(1.0)
        middle = bank.WIDE_STAMP // 2
        row = stamp[middle]
        above = np.nonzero(row >= row.max() / 2)[0]
        assert 2.5 <= above[-1] - above[0] + 1 <= 6.5


def vaned_telescope(vanes=4, hexagon=False):
    """A pupil telescope of known vanes, and its PSF without them."""
    pupil = stars.Pupil(obstruction=0.3, vanes=vanes, vane_width=0.02, angle=20.0, hexagon=hexagon)
    optics = stars.Optics(diffraction_px=1.5, seeing_fwhm=2.5, pupil=pupil)
    bare = stars.Optics(diffraction_px=1.5, seeing_fwhm=2.5, pupil=stars.Pupil(obstruction=0.3))
    return (bank.Telescope(stamp=stars.pupil_psf(optics, bank.WIDE_STAMP), fwhm=3.0,
                           plain=stars.pupil_psf(bare, bank.WIDE_STAMP)), pupil)


def test_a_pupil_s_spikes_are_its_stamp_less_the_same_optics_without_vanes():
    telescope, pupil = vaned_telescope()
    drawn, spikes = telescope.stamps_for(0.0, 0.0, 1e7, 1.0)
    assert spikes.shape == drawn.shape
    directions = stars.spike_directions(pupil)
    # The spikes hold the light along the spikes and next to none between...
    seen = stars.spikes_seen(spikes, directions, 15.0, 60.0)
    assert seen["on"] > 20 * abs(seen["between"])
    # ...and the stamp less them throws none.
    rest = stars.spikes_seen(drawn - spikes, directions, 15.0, 60.0)
    assert rest["on"] < 1.5 * rest["between"]
    # The spikes are the vanes' alone: the obstruction's rings stay with the
    # star (4 to 12 px out, the spikes hold 1% of the light; with the
    # obstruction's rings, 17%).
    middle = drawn.shape[0] // 2
    yy, xx = np.mgrid[0:drawn.shape[0], 0:drawn.shape[1]]
    near = (np.hypot(xx - middle, yy - middle) >= 4) & (np.hypot(xx - middle, yy - middle) < 12)
    assert abs(spikes[near].sum()) < 0.05 * drawn[near].sum()
    # A telescope without vanes, as the stack's own field, throws none.
    assert bank.Telescope(stamp=telescope.stamp, fwhm=3.0).stamps_for(0.0, 0.0, 1e7, 1.0)[1] is None
    # And a drawn pupil telescope keeps its PSF without vanes where it has vanes.
    rng = np.random.default_rng(31)
    for _ in range(6):
        drawn_telescope = bank.pupil_telescope(rng, 3.0)
        has_vanes = not drawn_telescope.description.startswith("pupil vanes 0 ")
        assert (drawn_telescope.plain is not None) == has_vanes
        if has_vanes:
            thrown = drawn_telescope.stamp - drawn_telescope.plain
            assert abs(thrown[near].sum()) < 0.05 * drawn_telescope.stamp[near].sum()


def test_a_composite_keeps_its_halos_and_spikes_light_apart():
    telescope, pupil = vaned_telescope()
    sky, table, summary, noise = one_bright_star_case(np.random.default_rng(6))
    made = bank.composite(sky, table, summary, telescope, np.random.default_rng(16), noise)
    # The halos' light is what the stars hold past their own profiles.
    np.testing.assert_allclose(made["halos"], made["light"] - redrawn(made, telescope, noise),
                               atol=1e-6 * float(made["light"].max()))
    assert made["halos"].sum() > 0
    # The spikes' light runs along the brightest star's spikes.
    bright = made["placed"][np.argmin(made["placed"][:, 2])]
    half = 80
    row, column = int(round(bright[1])), int(round(bright[0]))
    if half <= row < sky.shape[0] - half and half <= column < sky.shape[1] - half:
        cut = made["spikes"][row - half:row + half + 1, column - half:column + half + 1]
        seen = stars.spikes_seen(cut, stars.spike_directions(pupil), 15.0, 60.0)
        assert seen["on"] > 10 * abs(seen["between"])
    assert np.abs(made["spikes"]).sum() > 0
    # A telescope without vanes leaves the spikes' plane empty.
    plain = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    assert not bank.composite(sky, table, summary, plain, np.random.default_rng(16), noise)["spikes"].any()


def test_a_made_galaxy_is_of_unit_light_centred_and_as_long_as_asked():
    stamp = stars.galaxy_stamp(61, 5.0, 1.0, 0.3, 0.3, 0.9, 30.0)
    assert stamp.sum() == pytest.approx(1.0) and stamp.min() >= 0.0
    yy, xx = np.mgrid[0:61, 0:61].astype(np.float64) - 30.0
    assert float((stamp * xx).sum()) == pytest.approx(0.0, abs=1e-6)
    assert float((stamp * yy).sum()) == pytest.approx(0.0, abs=1e-6)
    # Its long axis lies at the angle asked, and it is as flattened.
    cov = np.array([[(stamp * xx * xx).sum(), (stamp * xx * yy).sum()],
                    [(stamp * xx * yy).sum(), (stamp * yy * yy).sum()]])
    values, vectors = np.linalg.eigh(cov)
    angle = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1])) % 180.0
    assert angle == pytest.approx(30.0, abs=3.0)
    assert math.sqrt(values[0] / values[1]) < 0.6
    # A galaxy under a pixel keeps its light, sampled finer.
    assert stars.galaxy_stamp(15, 0.3, 0.1, 0.5, 0.5, 0.8, 0.0).sum() == pytest.approx(1.0)


def test_a_thin_edge_on_disc_sampled_finer_stays_thin_and_whole():
    # A disc of axis ratio 0.08 at 30 degrees, its minor axis under a pixel:
    # sampled finer, it keeps its light and its thinness; at the pixels'
    # centres alone, it is not the same disc.
    fine = stars.galaxy_stamp(61, 6.0, 1.0, 0.0, 0.08, 0.8, 30.0, oversample=stars.OVERSAMPLE)
    coarse = stars.galaxy_stamp(61, 6.0, 1.0, 0.0, 0.08, 0.8, 30.0, oversample=1)
    assert fine.sum() == pytest.approx(1.0)
    yy, xx = np.mgrid[0:61, 0:61] - 30.0
    cov = np.array([[(fine * xx * xx).sum(), (fine * xx * yy).sum()],
                    [(fine * xx * yy).sum(), (fine * yy * yy).sum()]])
    values, vectors = np.linalg.eigh(cov)
    assert math.degrees(math.atan2(vectors[1, 1], vectors[0, 1])) % 180.0 == pytest.approx(30.0, abs=2.0)
    assert math.sqrt(values[0] / values[1]) < 0.15
    assert float(np.abs(fine - coarse).sum()) > 0.1
    assert 0.0 < bank.GALAXY_THIN < 1.0 and bank.GALAXY_THIN_RATIO[1] <= bank.GALAXY_RATIO[0] * 1.5


def test_a_composite_keeps_its_galaxies_in_the_starless_truth(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (1500.0, 1500.0))
    rng = np.random.default_rng(21)
    sky, table, summary, noise = clean_sky_case(rng, count=150)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise)
    galaxies = made["galaxies"].astype(np.float64)
    assert galaxies.sum() > 0 and galaxies.min() >= 0.0
    # The starless truth is the sky with the galaxies and their photon
    # noise; the stars layer, the composite less it, is the stars' alone.
    unclipped = made["input"] < summary["clip_level"]
    left = (made["starless"] - sky - galaxies)[unclipped]
    assert abs(float(left.mean())) < 0.05
    bright = (galaxies > 200.0) & unclipped & (made["light"] < 1e-3)
    if bright.sum() > 100:
        ratio = np.var((made["starless"] - sky - galaxies)[bright]) / np.mean(summary["photon_term"] * galaxies[bright])
        assert ratio == pytest.approx(1.0, rel=0.3)
    np.testing.assert_allclose(made["starless"] + made["stars"], made["input"], atol=1e-3)
    away = (made["light"] < 1e-6) & unclipped
    assert float(np.abs(made["stars"][away]).max()) < 1e-5 * float(np.abs(made["input"][away]).max()) + 1e-3
    # Some of them carry a catalogue source, fitted and marked as a star.
    count = int(round(400 * 400 / 1e6 * 1500.0))
    # (with more sources about some of their middles).
    assert 0.15 * count < len(made["listed"]) < 0.45 * count * (1 + bank.GALAXY_MORE_SHARE * bank.GALAXY_MORE[1])
    assert bank.catalogued(made).shape == (len(made["placed"]) + len(made["listed"]), 4)
    plane = bank.points_plane(bank.catalogued(made), sky.shape)
    x, y = made["listed"][0, :2]
    assert plane[int(round(y)), int(round(x))] > 0


def test_a_large_galaxy_s_parts_are_of_unit_light_centred_and_its_arms_wind_about_it():
    for arms in (0.0, 0.6):
        disc, bulge = stars.large_galaxy_parts(301, 40.0, 4.0, 0.7, 0.9, 20.0, arms=arms, pitch_deg=15.0)
        for stamp in (disc, bulge):
            assert stamp.sum() == pytest.approx(1.0) and stamp.min() >= 0.0
        assert np.unravel_index(int(np.argmax(bulge)), bulge.shape) == (150, 150)
        assert (bulge > 0).sum() < (disc > 0).sum()
    # Round a circle of the disc's radius in its plane: smooth, a smooth
    # disc's light; wound, it rises and falls twice.
    face = [stars.large_galaxy_parts(301, 40.0, 4.0, 1.0, 1.0, 0.0, arms=a, pitch_deg=15.0)[0] for a in (0.0, 0.6)]
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ring = [stamp[(150 + 40 * np.sin(angles)).round().astype(int), (150 + 40 * np.cos(angles)).round().astype(int)]
            for stamp in face]
    assert ring[0].std() / ring[0].mean() < 0.02 and ring[1].std() / ring[1].mean() > 0.2
    power = np.abs(np.fft.rfft(ring[1] - ring[1].mean()))
    assert power[2] > 5.0 * max(power[1], power[3], power[4])


def test_large_galaxies_go_in_a_share_of_the_windows_bright_to_their_peak(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    rng = np.random.default_rng(22)
    sky, table, summary, noise = clean_sky_case(rng, size=(600, 600), count=150)
    finite = np.isfinite(sky)
    corners = [(top, left) for top in (0, 300) for left in (0, 300)] * 50
    places = bank.large_places(corners, 300, finite, rng)
    assert 0.1 * len(corners) < len(places) < 0.3 * len(corners)
    margin = 300 * (1 - bank.LARGE_MIDDLE) / 2
    for (x, y) in places:
        assert margin <= x % 300 <= 300 - margin and margin <= y % 300 <= 300 - margin
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    monkeypatch.setattr(bank, "GALAXY_LISTED", 1.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise, [(300.0, 280.0)])
    galaxies = made["galaxies"].astype(np.float64)
    peak = np.unravel_index(int(np.argmax(galaxies)), galaxies.shape)
    assert abs(peak[0] - 280) <= 1 and abs(peak[1] - 300) <= 1
    floor = float(np.median(noise))
    low, high = bank.LARGE_LIGHT[0], bank.LARGE_LIGHT[1] * bank.LARGE_BULGE_PEAK[1]
    assert low * floor <= galaxies.max() <= 1.1 * high * floor
    # Many pixels across, kept in the starless truth, and its middle listed.
    assert (galaxies > floor).sum() > 400
    np.testing.assert_allclose(made["starless"] + made["stars"], made["input"], atol=1e-3)
    assert len(made["listed"]) == 1 and made["listed"][0, :2].tolist() == [300.0, 280.0]
    assert 0.0 < made["listed"][0, 3] < galaxies.sum()


def test_a_bright_made_galaxy_is_drawn_as_far_as_its_light_reaches_and_ends_round():
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 2.0), fwhm=4.0)
    light = np.zeros((401, 401))
    # A round galaxy two star widths across, its middle 10,000 times the
    # noise: its blurred light reaches past its own stamp's 60 px.
    bank.placed_galaxy(light, [], [], (200.0, 200.0), 12.0, 8.0, 1.6, (0.3, 1.0, 1.0, 0.0), False, 13.0,
                       (1.0, -25.0), telescope, np.random.default_rng(1), 1.0, peak=1e4)
    assert float(light.max()) == pytest.approx(1e4, rel=0.05)
    distance = bank.radii(401)
    along = light[200, 200:]
    assert along[80] > bank.FADE
    # It ends in a circle, nothing past it, and fades out smoothly: no step
    # where a stamp ended.
    assert float(light[distance >= bank.WIDE_STAMP // 2 + 1].max()) < 1e-9
    assert float(np.abs(np.diff(along[60:])).max()) < 0.05
    diagonal = np.array([light[200 + int(round(r / math.sqrt(2))), 200 + int(round(r / math.sqrt(2)))]
                         for r in (40, 70, 100)])
    np.testing.assert_allclose(diagonal, along[[40, 70, 100]], rtol=0.2)


def test_a_large_galaxy_s_bright_bulge_is_drawn_as_far_as_its_light_reaches_and_ends_round(monkeypatch):
    for name, value in (("LARGE_DISC", (15.0, 15.0)), ("LARGE_RATIO", (1.0, 1.0)), ("LARGE_BULGE", (2.0, 2.0)),
                        ("LARGE_ARMED", 0.0), ("LARGE_LIGHT", (100.0, 100.0)),
                        ("LARGE_BULGE_PEAK", (100.0, 100.0)), ("GALAXY_BULGE_RATIO", (1.0, 1.0))):
        monkeypatch.setattr(bank, name, value)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 2.0), fwhm=4.0)
    light, _, _ = bank.large_galaxies((601, 601), [(300.0, 300.0)], (1.0, -25.0), telescope, 1.0,
                                      np.random.default_rng(2))
    assert float(light.max()) == pytest.approx(1e4, rel=0.05)
    along = light[300, 300:]
    # Past its disc's own 87 px the bulge's light still tops the fade, and
    # it ends in a circle with no step.
    assert along[95] > bank.FADE
    reach = int(np.nonzero(along > 1e-9)[0][-1])
    assert float(light[bank.radii(601) >= reach + 3].max()) < 1e-9
    assert float(np.abs(np.diff(along[75:])).max()) < 0.05


def test_crowded_windows_lie_over_the_clean_sky_s_own_crowd_of_catalogued_galaxies():
    valid = np.ones((2048, 2048), bool)
    rng = np.random.default_rng(5)
    # A crowd of 40 catalogued galaxies about (1500, 500), a few strewn.
    crowd = np.column_stack([rng.normal(1500, 60, 40), rng.normal(500, 60, 40), np.full((40, 3), 5.0)])
    strewn = np.column_stack([rng.uniform(0, 2048, (6, 2)), np.full((6, 3), 5.0)])
    galaxies = np.vstack([crowd, strewn])
    # Without `crowded` the windows are as they were drawn before.
    assert (bank.window_corners(valid, 512, 8, np.random.default_rng(1), galaxies, 0.0)
            == bank.window_corners(valid, 512, 8, np.random.default_rng(1)))
    grid = [(top, left) for top in range(0, 1537, 256) for left in range(0, 1537, 256)]
    dense = int((bank.catalogued_in(grid, 512, galaxies) >= bank.CROWD_LEAST).sum())
    assert 2 < dense < len(grid) - 4
    # Every window over the crowd while there are such windows, the rest
    # drawn from the others.
    for count, crowds in ((2, 2), (dense + 4, dense)):
        for seed in range(10):
            corners = bank.window_corners(valid, 512, count, np.random.default_rng(seed), galaxies, 1.0)
            assert len(corners) == count and len(set(corners)) == count
            assert int((bank.catalogued_in(corners, 512, galaxies) >= bank.CROWD_LEAST).sum()) == crowds
    # A sky with no crowd draws as before.
    assert (bank.window_corners(valid, 512, 8, np.random.default_rng(3), strewn, 1.0)
            == bank.window_corners(valid, 512, 8, np.random.default_rng(3)))


def test_a_cluster_packs_compact_galaxies_about_its_middle_most_of_them_catalogued(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    monkeypatch.setattr(bank, "CLUSTER_MEMBERS", (40.0, 40.0))
    monkeypatch.setattr(bank, "CLUSTER_CORE", (40.0, 40.0))
    rng = np.random.default_rng(31)
    sky, table, summary, noise = clean_sky_case(rng, size=(600, 600), count=150)
    finite = np.isfinite(sky)
    corners = [(top, left) for top in (0, 300) for left in (0, 300)] * 50
    assert bank.cluster_places(corners, 300, finite, 0.0, rng) == []
    places = bank.cluster_places(corners, 300, finite, 0.5, rng)
    assert 0.35 * len(corners) < len(places) < 0.65 * len(corners)
    margin = 300 * (1 - bank.CLUSTER_MIDDLE) / 2
    for x, y in places:
        assert margin <= x % 300 <= 300 - margin and margin <= y % 300 <= 300 - margin
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise, brightest=None, clusters_at=[(300.0, 300.0)])
    assert made["clusters"] == [{"x": 300.0, "y": 300.0, "members": 40, "core": 40.0}]
    galaxies = made["galaxies"].astype(np.float64)
    floor = float(np.median(noise))
    # Many galaxies well over the noise, most apart from the rest, each
    # peaking within its bounds (two may meet).
    assert len(bank.patches(galaxies > 10.0 * floor)) >= 20
    assert float(galaxies.max()) <= 2.0 * bank.CLUSTER_PEAK[1] * floor
    # All within the cluster's edge (four core radii) and their stamps,
    # half of them within 1.8 core radii.
    yy, xx = np.nonzero(galaxies > 0.1 * floor)
    reach = bank.CLUSTER_REACH * 40.0 + bank.GALAXY_REACH * bank.CLUSTER_DISC[1] * 4.0 + bank.GALAXY_BLUR * 4.0
    assert float(np.hypot(xx - 300.0, yy - 300.0).max()) <= reach
    catalogued = made["catalogued"]
    assert len(catalogued) >= 0.5 * 40
    assert 40.0 < float(np.median(np.hypot(catalogued[:, 0] - 300.0, catalogued[:, 1] - 300.0))) < 110.0
    # Kept in the starless truth.
    np.testing.assert_allclose(made["starless"] + made["stars"], made["input"], atol=1e-3)
    assert float((made["starless"] - sky)[galaxies > 10.0 * floor].mean()) > 5.0 * floor


def test_no_made_star_outshines_what_its_stack_allows(monkeypatch):
    monkeypatch.setattr(bank, "GALAXY_DENSITY", (0.0, 0.0))
    rng = np.random.default_rng(23)
    sky, table, summary, noise = clean_sky_case(rng, count=150)
    # A table with stars measured absurdly bright, as some stacks' are.
    col = {name: index for index, name in enumerate(ss.STAR_COLUMNS)}
    table[:20, col["magnitude"]], table[:20, col["flux"]] = -5.0, 10 ** (-0.4 * (-5.0 - 25.0))
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    loose = {key: value for key, value in summary.items() if key != "clip_level"}
    made = bank.composite(sky, table, loose, telescope, np.random.default_rng(1), noise, brightest=5000.0)
    assert 2500.0 < made["light"].max() <= 5000.0 * 1.05
    # Listed at the light it was put with.
    slope, zero = bank.magnitude_light(table)
    np.testing.assert_allclose(made["placed"][:, 3], 10 ** (-0.4 * (slope * made["placed"][:, 2] + zero)),
                               rtol=1e-9)
    # Where the stack clips, up to PEAK_OVER_CLIP times its clip level.
    clipped = bank.composite(sky, table, summary, telescope, np.random.default_rng(1), noise)
    assert summary["clip_level"] < clipped["light"].max() <= bank.PEAK_OVER_CLIP * summary["clip_level"] * 1.05


def test_a_galaxy_s_sources_are_left_and_a_star_before_it_is_not():
    galaxies = np.array([[100.0, 100.0, 40.0, 20.0, 0.0]])
    x = np.array([100.0, 120.0, 120.0, 100.0, 104.0, 130.0, 300.0])
    y = np.array([100.0, 100.0, 100.0, 110.0, 100.0, 100.0, 300.0])
    chi2 = np.array([50.0, 0.9, 8.0, 0.95, 0.9, np.nan, 30.0])
    # The nucleus, a poorly fitted source and one at the middle are the
    # galaxy's; a point-like one off the middle is a star before it; one
    # outside every galaxy is a star.
    np.testing.assert_array_equal(ss.galaxy_sources(galaxies, x, y, chi2),
                                  [True, False, True, False, True, True, False])
    out = ss.within_galaxies(galaxies, x, y)
    assert out[0] == 0.0 and out[1] == pytest.approx(0.5) and out[3] == pytest.approx(0.5) and np.isinf(out[6])
    mask = ss.galaxy_mask(galaxies, (200, 200))
    assert mask.sum() == pytest.approx(math.pi * 40.0 * 20.0, rel=0.03)
    assert mask[100, 139] and not mask[100, 141] and mask[119, 100] and not mask[121, 100]
    assert not ss.galaxy_mask(np.zeros((0, 5)), (20, 20)).any()


def test_the_built_in_sharpening_narrows_stars_keeps_the_level_and_is_linear():
    sharpen, what = bank.deconvolving(np.random.default_rng(3), 6.0)
    assert what["sharpener"] == "deconvolve"
    assert bank.DECONVOLVE_RATIO[0] <= what["ratio"] <= bank.DECONVOLVE_RATIO[1]
    star = np.zeros((128, 128), np.float32)
    bank.add_star(star, stars.moffat_stamp(63, 6.0, 3.0), 64.0, 64.0, 1000.0)
    sky = 100.0 + star
    sky[:8, :8] = np.nan
    out = sharpen(sky)
    # Not finite where the input is not, the level kept, the star narrower
    # (its peak higher for its light).
    assert np.isnan(out[:8, :8]).all()
    assert float(np.nanmean(out[32:96, 32:96])) == pytest.approx(float(np.nanmean(sky[32:96, 32:96])), rel=1e-3)
    assert out[64, 64] - 100.0 > 1.3 * star[64, 64]
    # Linear: the sum's sharpening is the sharpenings' sum.
    other = np.random.default_rng(4).standard_normal((128, 128)).astype(np.float32)
    np.testing.assert_allclose(sharpen(star + other), sharpen(star) + sharpen(other), atol=1e-3)


def test_a_sharpened_composite_s_layers_still_add_back_to_its_input(monkeypatch):
    monkeypatch.setattr(bank, "LARGE_SHARE", 0.0)
    rng = np.random.default_rng(5)
    sky, table, summary, noise = clean_sky_case(rng)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    made = bank.composite(sky, table, summary, telescope, rng, noise)
    sharpen, _ = bank.deconvolving(np.random.default_rng(1), 4.0)
    sharp = bank.sharpened(made, sharpen)
    # The input and the starless truth are each sharpened; the stars layer
    # is what lies between them, and the halos', spikes' and galaxies'
    # light is sharpened with them (exactly, for a linear sharpening).
    np.testing.assert_allclose(sharp["input"], sharpen(made["input"]), atol=1e-3)
    np.testing.assert_allclose(sharp["starless"], sharpen(made["starless"]), atol=1e-3)
    for name in ("halos", "spikes", "galaxies"):
        np.testing.assert_allclose(sharp[name], sharpen(made[name]) - sharpen(np.zeros_like(sky)), atol=2e-2)
    assert sharp["placed"] is made["placed"]
    # A sharpener is named, or found as module:function.
    assert bank.sharpener("deconvolve") is bank.deconvolving
    assert bank.sharpener("seiza_training.starless_bank:deconvolving") is bank.deconvolving
    with pytest.raises(ValueError):
        bank.sharpener("nothing")


def test_a_comet_stack_s_track_runs_between_its_ends_and_holds_its_reference_frame_still():
    for seed in range(20):
        track = bank.drawn_track(np.random.default_rng(seed))
        moves, ends = track["moves"], track["ends"]
        assert len(moves) == track["frames"] and 1 <= track["blocks"] <= bank.TRAILED_BLOCKS[1]
        assert np.abs(moves).sum(axis=1).min() == pytest.approx(0.0, abs=1e-9)
        path = ends[1] - ends[0]
        assert float(np.hypot(*path)) == pytest.approx(track["length"])
        along = (moves - ends[0]) @ path / float(path @ path)
        assert along.min() > 0.0 and along.max() < 1.0
        # The frames lie on the path.
        across = (moves - ends[0]) @ np.array([-path[1], path[0]]) / float(np.hypot(*path))
        assert np.abs(across).max() < 1e-6


def test_a_comet_stack_s_stars_are_marked_along_their_tracks():
    placed = np.array([[20.0, 20.0, 12.0, 0.0], [5.0, 30.0, 14.5, 0.0]])
    ends = np.array([[-10.0, 0.0], [5.0, 0.0]])
    plane = bank.segments_plane(placed, ends, (40, 40))
    # From s − ends[0] to s − ends[1]: x from 30 to 15 on row 20.
    assert plane[20, 15:31].min() == pytest.approx(1.0) and plane[20, 14] == 0.0 and plane[20, 31] == 0.0
    assert plane[30, 0:16].min() == pytest.approx(10 ** (-0.4 * 2.5))
    assert np.count_nonzero(plane) == 16 + 16


def test_a_comet_stack_s_window_leaves_dashes_of_slow_stars_and_little_of_fast_ones(monkeypatch):
    monkeypatch.setattr(bank, "TRAILED_FRAMES", (40, 40))
    monkeypatch.setattr(bank, "TRAILED_BLOCKS", (1, 1))
    monkeypatch.setattr(bank, "TRAILED_KAPPA", (3.0, 3.0))
    monkeypatch.setattr(bank, "TRAILED_HEAD_SHARE", 0.0)
    rng = np.random.default_rng(3)
    sky, table, summary, noise = clean_sky_case(rng, count=150, faintest=17.0)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    left = {}
    for name, length in (("slow", 6.0), ("fast", 300.0)):
        monkeypatch.setattr(bank, "TRAILED_LENGTH", (length, length))
        window = bank.trailed_window(sky, table, summary, telescope, np.random.default_rng(7), noise, 100, 120, 128)
        assert set(bank.PLANES) - {"noise", "valid", "galaxy_mask"} <= set(window)
        np.testing.assert_array_equal(window["starless"], sky[100:228, 120:248])
        np.testing.assert_array_equal(window["fit_starless"], window["input"])
        assert not window["fit_model"].any() and not window["galaxies"].any()
        assert window["track"]["frames"] == 40 and window["track"]["length"] == pytest.approx(length)
        stars_left = window["input"] - window["starless"]
        left[name] = float(np.percentile(stars_left, 99.9)) / 2.0
        # Each star listed is marked along its track where it crosses the window.
        assert np.count_nonzero(window["points"]) > 0
    # A star moving under a pixel a frame stays in every frame and is kept;
    # one moving 7 px a frame lies on any pixel in a frame or two and is
    # rejected, leaving a faint streak at most.
    assert left["slow"] > 100.0
    assert left["fast"] < 0.2 * left["slow"]


def test_a_comet_is_brightest_at_its_nucleus_and_its_tail_runs_its_own_way():
    rng = np.random.default_rng(5)
    for seed in range(10):
        light, drawn = bank.comet_light(np.random.default_rng(seed), 256, 4.0, 2.0)
        x0, y0 = drawn["middle"]
        assert np.isfinite(light).all() and light.min() >= 0.0
        assert bank.HEAD_PEAK[0] <= drawn["peak"] <= bank.HEAD_PEAK[1]
        if 8 <= x0 < 248 and 8 <= y0 < 248:
            row, column = int(round(y0)), int(round(x0))
            near = light[row - 3:row + 4, column - 3:column + 4]
            assert near.max() == light.max()
            assert near.max() >= 0.8 * 2.0 * drawn["peak"] * (1.0 + 0.5 * drawn["nucleus"])
    # The tail: brighter down its own direction than up it, at the same distance.
    light, drawn = bank.comet_light(rng, 512, 4.0, 2.0)
    x0, y0 = drawn["middle"]
    for distance in (60.0, 120.0):
        dx, dy = math.cos(drawn["tail_angle"]) * distance, math.sin(drawn["tail_angle"]) * distance
        down, up = (int(round(y0 + dy)), int(round(x0 + dx))), (int(round(y0 - dy)), int(round(x0 - dx)))
        if all(0 <= p < 512 for p in down + up):
            assert light[down] > light[up]


def test_a_comet_stack_s_window_keeps_its_comet_in_the_truth_and_unmarked(monkeypatch):
    monkeypatch.setattr(bank, "TRAILED_HEAD_SHARE", 1.0)
    monkeypatch.setattr(bank, "TRAILED_LENGTH", (30.0, 30.0))
    rng = np.random.default_rng(3)
    sky, table, summary, noise = clean_sky_case(rng, count=150, faintest=17.0)
    telescope = bank.Telescope(stamp=stars.moffat_stamp(bank.WIDE_STAMP, 4.0, 3.0), fwhm=4.0)
    window = bank.trailed_window(sky, table, summary, telescope, np.random.default_rng(9), noise, 100, 120, 128)
    comet = window["track"]["comet"]
    assert comet is not None
    added = window["starless"] - sky[100:228, 120:248]
    # The comet is the truth's, not the stars': the image less the truth holds
    # only what the rejection left of the stars, as without a comet.
    x0, y0 = comet["middle"]
    if 4 <= x0 < 124 and 4 <= y0 < 124:
        row, column = int(round(y0)), int(round(x0))
        assert added[row - 2:row + 3, column - 2:column + 3].max() > 0.5 * comet["peak"] * 2.0
    assert float(added.sum()) > 0.0
    np.testing.assert_array_equal(window["fit_starless"], window["input"])
    assert not window["fit_model"].any()


def spot(size, x, y, flux, wide):
    yy, xx = np.mgrid[:size, :size]
    light = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / wide**2)
    return flux * light / light.sum()


def test_a_relabelled_bank_takes_out_the_galaxies_nothing_tells_from_stars_and_keeps_the_rest(tmp_path):
    rng = np.random.default_rng(4)
    size, sky = 96, rng.normal(10.0, 1.0, (4, 96, 96)).astype(np.float32)
    point, wide = spot(size, 30, 30, 900.0, 1.5), spot(size, 66, 60, 4000.0, 5.0)
    core = spot(size, 66, 60, 1200.0, 1.5)
    galaxies, model = np.zeros((2, 4, size, size), dtype=np.float32)
    # A window with a galaxy the fit takes whole as a star, and one wide
    # galaxy of which it takes the core; a window with the first alone,
    # which no catalogue lists and no fit takes; one with no galaxy, and a
    # star; and one of a wide galaxy whose middle the fit digs too deep, by
    # as much light as it leaves about it.
    galaxies[0], model[0] = point + wide, point + core
    galaxies[1] = point
    model[2] = point
    galaxies[3], model[3] = wide, spot(size, 66, 60, 4000.0, 2.0)
    starless = sky + galaxies
    planes = {"galaxies": galaxies, "fit_model": model, "starless": starless, "noise": np.ones_like(sky),
              "fit_starless": starless - np.where(galaxies > 0, model, 0.0), "input": starless.copy(),
              "valid": np.ones(sky.shape, dtype=np.uint8)}
    planes["fit_starless"][2] = sky[2]
    planes["input"][2] += model[2]
    source = tmp_path / "starless-source"
    source.mkdir()
    for name, plane in planes.items():
        np.save(source / f"{name}.npy", plane)
    (source / "sources.json").write_text("[{}, {}, {}, {}]")
    (source / "done.json").write_text(json.dumps({"name": source.name, "windows": 4, "planes": list(planes)}))

    made = bank.relabelled(source, tmp_path, workers=1)

    assert made["star_like_windows"] == 1 and made["relabelled"] == source.name
    there = tmp_path / made["name"]
    new = {name: np.load(there / f"{name}.npy") for name in planes}
    # The point is the stars' now, and the wide galaxy as it was.
    assert new["galaxies"][0, 20:40, 20:40].max() < 0.06
    np.testing.assert_allclose(new["starless"][0, 24:37, 24:37], sky[0, 24:37, 24:37], atol=0.1)
    np.testing.assert_array_equal(new["galaxies"][0, 45:80, 50:85], galaxies[0, 45:80, 50:85])
    np.testing.assert_array_equal(new["starless"][0, 45:80, 50:85], starless[0, 45:80, 50:85])
    for name in ("galaxies", "starless"):
        np.testing.assert_array_equal(new[name][1:], planes[name][1:])
        # The bank it was made from is not changed, and the rest is linked.
        np.testing.assert_array_equal(np.load(source / f"{name}.npy"), planes[name])
    assert (there / "input.npy").samefile(source / "input.npy")
    assert not (there / "starless.npy").samefile(source / "starless.npy")
    assert bank.relabelled(source, tmp_path) == made


def test_a_galaxy_no_larger_than_the_window_s_stars_goes_with_them_though_the_fit_leaves_it():
    rng = np.random.default_rng(6)
    size = 256
    sky = rng.normal(10.0, 1.0, (size, size))
    # Four bright stars the fit has; five unmarked galaxies it leaves: one
    # as narrow as the stars, one 1.4 times as wide, one twice as wide, a
    # bulge as narrow as a star in a wide disc, and a faint one as narrow as
    # the stars, which stays.
    model = sum(spot(size, x, y, 1500.0, 1.4 + 0.05 * k) for k, (x, y) in enumerate(((60, 60), (196, 60),
                                                                                     (60, 196), (196, 196))))
    narrow, near, wide = spot(size, 128, 30, 600.0, 1.45), spot(size, 128, 80, 600.0, 2.1), \
        spot(size, 128, 130, 2400.0, 2.9)
    bulge = spot(size, 128, 200, 3000.0, 1.45) + spot(size, 128, 200, 3000.0, 12.0)
    faint = spot(size, 40, 128, 60.0, 1.45)
    galaxies = narrow + near + wide + bulge + faint
    starless = sky + galaxies
    planes = {"galaxies": galaxies, "fit_model": model, "starless": starless, "noise": np.ones_like(sky),
              "fit_starless": starless.copy(), "valid": np.ones(sky.shape, dtype=np.uint8)}

    where = bank.star_like_galaxies(planes)

    assert where[30, 128] and not where[80, 128] and not where[130, 128] and not where[200, 128] \
        and not where[128, 40]
    # With fewer stars than it needs to know their size, the rule waits.
    planes["fit_model"] = spot(size, 60, 60, 1500.0, 1.4) + spot(size, 196, 60, 1500.0, 1.4)
    assert not bank.star_like_galaxies(planes).any()


def test_a_relabelled_bank_can_leave_the_galaxies_only_as_small_as_a_star_out_of_the_loss(tmp_path):
    rng = np.random.default_rng(7)
    size = 256
    sky = rng.normal(10.0, 1.0, (size, size))
    stars = sum(spot(size, x, y, 1500.0, 1.4 + 0.05 * k) for k, (x, y) in enumerate(((60, 60), (196, 60),
                                                                                     (60, 196), (196, 196))))
    # Unmarked and as narrow as the stars, which the fit leaves; as narrow,
    # which the fit takes; and twice as wide, which stays a galaxy.
    left, taken = spot(size, 128, 30, 600.0, 1.45), spot(size, 128, 200, 600.0, 1.45)
    wide = spot(size, 128, 130, 2400.0, 2.9)
    galaxies = left + taken + wide
    starless = sky + galaxies
    planes = {"galaxies": galaxies, "fit_model": stars + taken, "starless": starless, "noise": np.ones_like(sky),
              "fit_starless": starless - taken, "input": starless + stars,
              "valid": np.ones(sky.shape, dtype=np.uint8)}
    source = tmp_path / "starless-source"
    source.mkdir()
    for name, plane in planes.items():
        np.save(source / f"{name}.npy", plane[None].astype(np.uint8 if name == "valid" else np.float32))
    (source / "sources.json").write_text("[{}]")
    (source / "done.json").write_text(json.dumps({"name": source.name, "windows": 1, "planes": list(planes)}))

    unsure = bank.relabelled(source, tmp_path, workers=1, unsure="ignore")
    moved = bank.relabelled(source, tmp_path, workers=1)

    assert unsure["name"] != moved["name"] and unsure["unsure_pixels"] > 0
    there = tmp_path / unsure["name"]
    new = {name: np.load(there / f"{name}.npy")[0] for name in planes}
    # The galaxy the fit takes goes with the stars, as before.
    assert new["galaxies"][195:206, 123:134].max() < 0.06
    # The one it leaves keeps its truth, out of the loss; the wide one is a
    # galaxy, in it.
    np.testing.assert_allclose(new["galaxies"][20:41, 118:139], galaxies[20:41, 118:139], atol=1e-4)
    np.testing.assert_allclose(new["starless"][20:41, 118:139], starless[20:41, 118:139], atol=1e-4)
    assert new["valid"][30, 128] == 0 and new["valid"][130, 128] == 1 and new["valid"][200, 128] == 1
    assert new["valid"].mean() > 0.95
    np.testing.assert_array_equal(np.load(source / "valid.npy")[0], planes["valid"])
    assert not (there / "valid.npy").samefile(source / "valid.npy")
    assert (there / "input.npy").samefile(source / "input.npy")
    # Taken out with the stars instead, both go.
    old = np.load(tmp_path / moved["name"] / "galaxies.npy")[0]
    assert old[20:41, 118:139].max() < 0.06 and old[195:206, 123:134].max() < 0.06


def test_a_relabelled_bank_can_raise_the_size_tests_cut(tmp_path):
    rng = np.random.default_rng(11)
    size = 256
    sky = rng.normal(10.0, 1.0, (size, size))
    stars = sum(spot(size, x, y, 1500.0, 1.4 + 0.05 * k) for k, (x, y) in enumerate(((60, 60), (196, 60),
                                                                                     (60, 196), (196, 196))))
    # A little wider than the stars, about 0.3 of its light past the grown
    # star; and twice as wide, about 0.55.
    near, wide = spot(size, 30, 128, 1500.0, 2.3), spot(size, 128, 130, 2400.0, 2.9)
    galaxies = near + wide
    starless = sky + galaxies
    planes = {"galaxies": galaxies, "fit_model": stars, "starless": starless, "noise": np.ones_like(sky),
              "fit_starless": starless, "input": starless + stars, "valid": np.ones(sky.shape, dtype=np.uint8)}
    source = tmp_path / "starless-source"
    source.mkdir()
    for name, plane in planes.items():
        np.save(source / f"{name}.npy", plane[None].astype(np.uint8 if name == "valid" else np.float32))
    (source / "sources.json").write_text("[{}]")
    (source / "done.json").write_text(json.dumps({"name": source.name, "windows": 1, "planes": list(planes)}))

    default = bank.relabelled(source, tmp_path, workers=1, unsure="ignore")
    same = bank.relabelled(source, tmp_path / "again", workers=1, unsure="ignore", past=bank.STAR_LIKE_LEFT)
    raised = bank.relabelled(source, tmp_path, workers=1, unsure="ignore", past=0.4)

    # The default cut names the copy as before it could be raised.
    assert same["name"] == default["name"] != raised["name"]
    assert default["unsure_pixels"] == 0 and raised["unsure_pixels"] > 0 and raised["past"] == 0.4
    valid = np.load(tmp_path / raised["name"] / "valid.npy")[0]
    assert valid[128, 30] == 0 and valid[130, 128] == 1
    np.testing.assert_allclose(np.load(tmp_path / raised["name"] / "galaxies.npy")[0], galaxies, atol=1e-4)


def cored_window(rng):
    """Four bright stars the fit has, and three galaxies on wide discs whose
    middles it takes as stars: a core as narrow as the stars; a bulge twice
    as wide, of which it takes a star of the bulge's peak; and the narrow
    core again in a catalogued galaxy."""
    size = 256
    sky = rng.normal(10.0, 1.0, (size, size))
    stars = sum(spot(size, x, y, 1500.0, 1.4 + 0.05 * k) for k, (x, y) in enumerate(((60, 60), (196, 60),
                                                                                     (60, 196), (196, 196))))
    narrow, bulge, listed = spot(size, 128, 60, 3000.0, 1.45), spot(size, 128, 128, 3000.0, 3.0), \
        spot(size, 128, 196, 3000.0, 1.45)
    discs = sum(spot(size, 128, y, 6000.0, 12.0) for y in (60, 128, 196))
    galaxies = narrow + bulge + listed + discs
    # A star at the bulge's peak (3000 / 2π 3²), as wide as the stars.
    fitted = narrow + spot(size, 128, 128, 3000.0 / 9.0 * 1.45**2, 1.45) + listed
    starless = sky + galaxies
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[176:217, 108:149] = 1
    planes = {"galaxies": galaxies, "fit_model": stars + fitted, "starless": starless,
              "noise": np.ones_like(sky), "fit_starless": starless - fitted, "input": starless + stars,
              "valid": np.ones(sky.shape, dtype=np.uint8), "galaxy_mask": mask}
    return planes, narrow, discs


def test_a_galaxy_s_core_the_fit_takes_as_a_star_and_that_fits_as_one_is_the_stars_share():
    planes, narrow, discs = cored_window(np.random.default_rng(12))

    share, unsure = bank.star_like_cores(planes)

    # The narrow core goes, near whole, and no more than the galaxy holds;
    # the disc under it stays the galaxy's.
    np.testing.assert_allclose(share[50:71, 118:139].sum(), narrow.sum(), rtol=0.1)
    assert (share <= planes["galaxies"] + 1e-9).all()
    assert (planes["galaxies"] - share)[60, 128] > 0.8 * discs[60, 128]
    # The wider bulge, which the fit misses, and the catalogued galaxy's core
    # stay given back; the stars on no galaxy are no galaxy's.
    assert not share[110:147, 110:147].any() and not share[176:217, 108:149].any()
    assert not share[50:71, 50:71].any()
    assert not unsure.any()
    # With fewer stars than it needs to know their size (the cores it takes
    # count among them), the rule waits.
    planes["fit_model"] = narrow + spot(256, 60, 60, 1500.0, 1.4)
    assert not any(found.any() for found in bank.star_like_cores(planes))


def knotted_window(rng):
    """`cored_window`, with a sharp knot of the galaxy's beside its narrow
    core, that the fit leaves: what is left of the galaxy when the core
    goes would peak at the knot."""
    planes, narrow, discs = cored_window(rng)
    knot = spot(256, 131, 60, 1.0, 0.8)
    planes["galaxies"] = planes["galaxies"] + knot * 0.6 * narrow.max() / knot.max()
    planes["starless"] = planes["starless"] + knot * 0.6 * narrow.max() / knot.max()
    planes["input"] = planes["input"] + knot * 0.6 * narrow.max() / knot.max()
    return planes


def test_of_a_galaxy_the_fit_takes_whole_only_the_star_like_part_goes_and_no_hole_is_left():
    planes, _, _ = cored_window(np.random.default_rng(14))
    stars = planes["input"] - planes["starless"]
    # A galaxy of a core as narrow as the stars on a wider part, on a large
    # neighbour's light, that the fit takes as a star of all its light.
    narrow, wide = spot(256, 128, 128, 2400.0, 1.5), spot(256, 128, 128, 1200.0, 4.0)
    neighbour = spot(256, 150, 128, 20000.0, 20.0)
    planes["galaxies"] = narrow + wide + neighbour
    planes["fit_model"] = stars + spot(256, 128, 128, 3600.0, 1.45)
    planes["galaxy_mask"] = np.zeros_like(planes["galaxy_mask"])

    share, _ = bank.star_like_cores(planes)
    around = (slice(110, 147), slice(110, 147))
    # The core goes, near whole; the wider part stays the galaxy's, peaked
    # where it was, and nothing under it goes.
    assert 0.8 * narrow.sum() < share[around].sum() < narrow.sum()
    left = (planes["galaxies"] - share - neighbour)[around]
    assert np.unravel_index(int(np.argmax(left)), left.shape) == (18, 18)
    assert left.min() > -1e-9
    assert (left >= 0.9 * wide[around]).all()


def test_a_core_that_fits_as_a_star_but_is_no_star_s_share_is_unsure():
    planes = knotted_window(np.random.default_rng(15))

    share, unsure = bank.star_like_cores(planes)

    # Under half the fit's peak can go and leave the galaxy peaked where it
    # was: nothing goes, and the core is neither surely a star nor the
    # galaxy's. Only it.
    assert not share[40:81, 108:149].any()
    assert unsure[60, 128] and unsure[60, 131]
    assert not unsure[:, :100].any() and not unsure[90:].any()


def test_a_relabelled_bank_can_take_the_star_like_cores_out_with_the_stars(tmp_path):
    planes, narrow, _ = cored_window(np.random.default_rng(13))
    source = tmp_path / "starless-source"
    source.mkdir()
    for name, plane in planes.items():
        np.save(source / f"{name}.npy", plane[None].astype(np.uint8 if name in ("valid", "galaxy_mask")
                                                           else np.float32))
    (source / "sources.json").write_text("[{}]")
    (source / "done.json").write_text(json.dumps({"name": source.name, "windows": 1, "planes": list(planes)}))

    plain = bank.relabelled(source, tmp_path, workers=1, unsure="ignore", past=0.35)
    cored = bank.relabelled(source, tmp_path, workers=1, unsure="ignore", past=0.35, cores=True)

    assert plain["name"] != cored["name"] and "cores" not in plain
    assert cored["cores"] and cored["core_pixels"] > 0 and cored["star_like_windows"] == 1
    old = {name: np.load(tmp_path / plain["name"] / f"{name}.npy")[0] for name in ("starless", "galaxies")}
    new = {name: np.load(tmp_path / cored["name"] / f"{name}.npy")[0] for name in ("starless", "galaxies")}
    moved = old["galaxies"] - new["galaxies"]
    # The core's light leaves the starless truth and the galaxies' alike, so
    # the stars (the input less the starless) take it; nothing else moves.
    np.testing.assert_allclose(old["starless"] - new["starless"], moved, atol=1e-3)
    np.testing.assert_allclose(moved[50:71, 118:139].sum(), narrow.sum(), rtol=0.1)
    np.testing.assert_allclose(moved[80:, :], 0.0, atol=1e-6)
    assert (tmp_path / cored["name"] / "galaxy_mask.npy").samefile(source / "galaxy_mask.npy")


def test_a_relabelled_bank_takes_the_unsure_cores_out_of_the_loss_when_it_ignores_the_unsure(tmp_path):
    planes = knotted_window(np.random.default_rng(16))
    source = tmp_path / "starless-source"
    source.mkdir()
    for name, plane in planes.items():
        np.save(source / f"{name}.npy", plane[None].astype(np.uint8 if name in ("valid", "galaxy_mask")
                                                           else np.float32))
    (source / "sources.json").write_text("[{}]")
    (source / "done.json").write_text(json.dumps({"name": source.name, "windows": 1, "planes": list(planes)}))

    ignored = bank.relabelled(source, tmp_path, workers=1, unsure="ignore", past=0.35, cores=True)
    kept = bank.relabelled(source, tmp_path, workers=1, cores=True)

    valid = np.load(tmp_path / ignored["name"] / "valid.npy")[0]
    galaxies = np.load(tmp_path / ignored["name"] / "galaxies.npy")[0]
    # The unsure core leaves the loss, its truth unchanged; nothing else does.
    assert valid[60, 128] == 0 and valid[60, 131] == 0 and ignored["unsure_pixels"] > 0
    assert valid[:, :100].all() and valid[90:].all()
    np.testing.assert_allclose(galaxies[40:81, 108:149], planes["galaxies"][40:81, 108:149], rtol=1e-6)
    # Kept as before when the unsure go with the stars.
    assert (tmp_path / kept["name"] / "valid.npy").samefile(source / "valid.npy")
