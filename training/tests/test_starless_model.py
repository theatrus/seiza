"""The starless model's trainer: its two ways, the tiles it reads, its loss
and its baseline, and that a short run beats the baseline."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from seiza_training import starless_bank as bank  # noqa: E402
from seiza_training import starless_model as sm  # noqa: E402
from seiza_training import starless_sky as ss  # noqa: E402
from seiza_training import starless_stars as stars  # noqa: E402
from seiza_training.store import Store  # noqa: E402
from seiza_training.unet import ResidualUNet, widened  # noqa: E402
from torch import nn  # noqa: E402


@pytest.fixture(scope="module")
def small_bank(tmp_path_factory):
    """A bank of composites of one synthetic clean sky, pupil telescopes of
    four vanes, with made galaxies."""
    tmp_path = tmp_path_factory.mktemp("starless")
    rng = np.random.default_rng(12)
    size = (512, 512)
    yy, xx = np.mgrid[0:size[0], 0:size[1]].astype(np.float64)
    sky = (100.0 + 30.0 * np.exp(-((xx - 250) ** 2 + (yy - 260) ** 2) / (2 * 110.0**2))
           + rng.standard_normal(size) * 2.0).astype(np.float32)
    count = 300
    table = np.zeros((count, len(ss.STAR_COLUMNS)))
    col = {name: index for index, name in enumerate(ss.STAR_COLUMNS)}
    magnitudes = rng.uniform(11.0, 17.0, count)
    table[:, col["magnitude"]], table[:, col["flux"]] = magnitudes, 10 ** (-0.4 * (magnitudes - 25.0))
    table[:, col["flux_error"]] = table[:, col["flux"]] / 1000.0
    store = Store(tmp_path / "store", tmp_path / "scratch")
    here = ss.directory(store, "syn/deep")
    here.mkdir(parents=True)
    np.save(here / "sky.npy", sky)
    np.save(here / "mask.npy", np.zeros(size, bool))
    np.savez_compressed(here / "stars.npz", stars=table, columns=np.array(ss.STAR_COLUMNS))
    (here / "sky.json").write_text(json.dumps({"fwhm_px": 4.0, "photon_term": 0.5, "clip_level": 40000.0,
                                               "version": ss.CLEAN_SKY_VERSION}))
    original = bank.PUPIL_SHARE, bank.VANES, bank.TRAILED_SHARE
    # Composites alone: a comet stack's windows have tests of their own.
    bank.PUPIL_SHARE, bank.VANES, bank.TRAILED_SHARE = 1.0, (4,), 0.0
    try:
        done = bank.cut(store, [{"id": "syn/deep"}], work=tmp_path / "banks", draws=2, windows=4, side=128,
                        seed=1, workers=1)
    finally:
        bank.PUPIL_SHARE, bank.VANES, bank.TRAILED_SHARE = original
    return store, tmp_path / "banks" / done["name"]


def test_compression_and_its_inverse_meet():
    plane = np.array([[-5.0, 100.0, 1e5]], np.float32)
    back = sm.released(sm.compressed(plane, 10.0, 2.0), 10.0, 2.0)
    np.testing.assert_allclose(back, plane, rtol=1e-5)


@pytest.mark.parametrize("way, start", [("fit", "fit_starless"), ("image", "input")])
def test_a_run_starts_as_its_baseline(small_bank, way, start):
    _, directory = small_bank
    found = sm.Bank(directory)
    settings = sm.Settings(way=way, tile=64, width=8, levels=3)
    model = ResidualUNet(inputs=len(sm.READS[way]), outputs=1, width=8, levels=3)
    batch = sm.batch_from(found, np.array([0, 1]), settings, np.random.default_rng(2))
    assert batch["planes"].shape == (2, len(sm.READS[way]), 64, 64)
    run_loss, base_loss, _ = sm.loss_of(model, batch)
    assert float(run_loss) == pytest.approx(float(base_loss))
    planes = {name: np.asarray(found.planes[name][0, :64, :64]) for name in found.planes}
    # The fit way starts at the fit's starless estimate, the image way at the
    # image.
    np.testing.assert_allclose(sm.starless(model, planes, settings), planes[start], rtol=1e-4, atol=1e-2)


def test_the_stars_model_is_read_about_zero_and_the_images_about_the_sky(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    planes = {name: np.asarray(found.planes[name][0]) for name in found.planes}
    read, level, scale = sm.network_reads(planes, "fit")
    by_name = dict(zip(sm.READS["fit"], read))
    starless = np.abs(planes["input"] - planes["starless"]) < planes["noise"]
    # Where no star is, the image and the fit's estimate read near zero (the
    # level is the window's median, which its stars raise a little over the
    # sky's), and so does the stars model, which holds no sky.
    for name in ("input", "fit_starless", "fit_model"):
        assert abs(float(np.median(by_name[name][starless]))) < 0.3, name
    assert level > 50.0 * scale / sm.ASINH


def test_the_noise_map_can_be_read_compressed(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    planes = {name: np.asarray(found.planes[name][0]) for name in found.planes}
    planes["noise"] = planes["noise"].copy()
    planes["noise"][10, 10] = 3e4 * float(np.median(planes["noise"]))
    plain, _, scale = sm.network_reads(planes, "fit")
    eased, _, _ = sm.network_reads(planes, "fit", compressed_noise=True)
    at = sm.READS["fit"].index("noise")
    # As it is, a bright star's raised noise reads tens of thousands; through
    # asinh, about ten, and the rest of the planes read the same.
    np.testing.assert_allclose(plain[at], planes["noise"] / scale)
    np.testing.assert_allclose(eased[at], np.arcsinh(planes["noise"] / scale), rtol=1e-6)
    assert float(plain[at].max()) > 1e4 and float(eased[at].max()) < 12.0
    for index, name in enumerate(sm.READS["fit"]):
        if name != "noise":
            np.testing.assert_array_equal(plain[index], eased[index])
    settings = sm.Settings(way="fit", tile=64, width=8, levels=3, compressed_noise=True)
    example = sm.example(found, 0, settings, np.random.default_rng(3))
    assert float(example["planes"][at].max()) < 12.0
    # A run kept before the setting reads the noise as it is.
    assert sm.Settings(way="fit", tile=256, width=32, levels=5).compressed_noise is False


def test_the_loss_weighs_where_stars_were_and_skips_what_is_not_valid(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    example = sm.example(found, 0, sm.Settings(way="image", tile=128, width=8, levels=3), np.random.default_rng(3))
    weight = example["weight"]
    assert set(np.unique(weight)) <= {0.0, 1.0, sm.STAR_WEIGHT}
    assert (weight == sm.STAR_WEIGHT).any() and (weight == 1.0).any()


def test_the_sky_s_sharp_structure_is_found_away_from_the_valid_edge():
    rng = np.random.default_rng(4)
    noise = np.full((160, 160), 2.0)
    sky = 100.0 + rng.standard_normal((160, 160)) * 2.0
    # A nebula's edge: a step of ten times the noise down the middle.
    sky[:, 80:] += 20.0
    valid = np.ones((160, 160), bool)
    sharp = sm.sky_structure(sky, noise, valid)
    assert sharp[40:120, 70:90].all()
    # The large box sees the step from up to half its side away.
    assert not sharp[40:120, :48].any() and not sharp[40:120, 112:].any()
    # Within the large box of an invalid pixel, nothing is structure.
    valid[:, :8] = False
    assert not sm.sky_structure(sky, noise, valid)[:, :40].any()


def test_the_loss_can_weigh_the_sky_s_sharp_structure_up(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    plain = sm.Settings(way="image", tile=128, width=8, levels=3)
    weighed = sm.Settings(way="image", tile=128, width=8, levels=3, structure_weight=4.0)
    # The window with the most structure, so that some lies away from stars.
    index = int(np.argmax([
        sm.sky_structure(np.asarray(found.planes["starless"][i]), np.asarray(found.planes["noise"][i]),
                         np.asarray(found.planes["valid"][i]) > 0).sum() for i in range(found.count)]))
    a = sm.example(found, index, plain, np.random.default_rng(5))["weight"]
    b = sm.example(found, index, weighed, np.random.default_rng(5))["weight"]
    # Only sky pixels of weight 1 move, and only to the structure's weight.
    assert set(np.unique(b[a != b])) == {4.0} and set(np.unique(a[a != b])) == {1.0}
    with pytest.raises(ValueError):
        sm.Settings(structure_weight=0.0)


def test_the_loss_can_weigh_the_galaxies_light_up(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    plain = sm.Settings(way="image", tile=128, width=8, levels=3, layers=True, galaxies=True)
    weighed = sm.Settings(way="image", tile=128, width=8, levels=3, layers=True, galaxies=True, galaxy_light_weight=3.0)
    changed = False
    for index in range(found.count):
        a = sm.example(found, index, plain, np.random.default_rng(5))
        b = sm.example(found, index, weighed, np.random.default_rng(5))
        moved = a["weight"] != b["weight"]
        # Only galaxies' pixels of a star's weight move, and only to three
        # times it; where a star's light is, nothing does.
        if moved.any():
            changed = True
            assert set(np.unique(a["weight"][moved])) == {sm.STAR_WEIGHT}
            assert set(np.unique(b["weight"][moved])) == {3.0 * sm.STAR_WEIGHT}
    assert changed
    with pytest.raises(ValueError):
        sm.Settings(galaxy_light_weight=0.0)


def test_the_stars_on_galaxies_can_be_weighed_up_with_them(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    common = dict(way="image", tile=128, width=8, levels=3, layers=True, galaxies=True, galaxy_light_weight=3.0)
    alone = sm.Settings(**common)
    with_stars = sm.Settings(**common, galaxy_light_stars=True)
    more = False
    for index in range(found.count):
        a = sm.example(found, index, alone, np.random.default_rng(5))["weight"]
        b = sm.example(found, index, with_stars, np.random.default_rng(5))["weight"]
        # With the stars, only stars' pixels of a star's weight move, to
        # three times it; the galaxies' own were weighed up already.
        assert (b >= a).all()
        moved = a != b
        if moved.any():
            more = True
            assert set(np.unique(a[moved])) == {sm.STAR_WEIGHT}
            assert set(np.unique(b[moved])) == {3.0 * sm.STAR_WEIGHT}
    assert more
    with pytest.raises(ValueError):
        sm.Settings(galaxy_light_stars=True)


def test_windows_too_bright_for_a_stack_can_be_left_out_of_the_draws(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    peaks = []
    for index in range(found.count):
        light = np.asarray(found.planes["input"][index], np.float64) - found.planes["starless"][index]
        peaks.append(light.max() / np.median(found.planes["noise"][index]))
    limit = float(np.median(peaks))
    bright = sm.bright_windows(found, limit)
    np.testing.assert_array_equal(bright, np.flatnonzero(np.array(peaks) > limit))
    # Drawn from a pool, a batch holds none of the others; from a count,
    # it is drawn as before.
    pool = np.setdiff1d(np.arange(found.count), bright)
    chosen = sm.drawn(pool, [], 64, np.random.default_rng(1))
    assert set(chosen.tolist()) <= set(pool.tolist())
    np.testing.assert_array_equal(sm.drawn(found.count, [], 8, np.random.default_rng(2)),
                                  np.random.default_rng(2).integers(0, found.count, 8))


def test_a_short_run_beats_its_baseline(small_bank, tmp_path):
    store, directory = small_bank
    record = sm.train(store, name="tiny", bank=directory, validation_bank=directory,
                      settings=sm.Settings(way="image", tile=64, width=8, levels=3), steps=300, batch=8,
                      learning_rate=3e-3, log_every=100, checkpoint_every=300, validation_batches=2,
                      where=torch.device("cpu"))
    last = record["history"][-1]
    assert last["validation"] < 0.8 * last["validation_baseline"]
    assert (sm.run_directory(store, "tiny") / "weights.pt").exists()
    with pytest.raises(ValueError):
        sm.Settings(way="both")
    # Its evaluation: closer to the truth than its baseline where stars
    # were, and a sheet beside the numbers.
    found = sm.evaluate(store, "tiny", directory, count=8, sheet_rows=2, where=torch.device("cpu"))
    run, base = found["measures"]["all/run"]["median"], found["measures"]["all/baseline"]["median"]
    assert run["stars_rms"] < base["stars_rms"] and run["light_left"] < base["light_left"]
    assert run["stars_stretched"] < base["stars_stretched"]
    assert found["measures"]["pupil/run"] and "field/run" not in found["measures"]
    evaluation = sm.run_directory(store, "tiny") / "evaluation"
    assert (evaluation / f"{directory.name}.json").exists() and (evaluation / f"{directory.name}.png").exists()


def test_runs_of_two_seeds_can_be_checked_on_the_same_windows(small_bank):
    store, directory = small_bank
    settings = sm.Settings(way="image", tile=64, width=8, levels=3)

    def baseline(name: str, seed: int, validation_seed: int | None) -> float:
        record = sm.train(store, name=name, bank=directory, validation_bank=directory, settings=settings,
                          steps=2, batch=4, log_every=2, checkpoint_every=2, validation_batches=2,
                          where=torch.device("cpu"), seed=seed, validation_seed=validation_seed)
        config = json.loads((sm.run_directory(store, name) / "config.json").read_text())
        assert config["seed"] == seed and config["validation_seed"] == (seed if validation_seed is None
                                                                        else validation_seed)
        # The baseline's loss reads only the windows drawn.
        return record["history"][-1]["validation_baseline"]

    shared = baseline("seed-0", 0, None)
    assert baseline("seed-1-on-0", 1, 0) == pytest.approx(shared, rel=1e-6)
    assert baseline("seed-1", 1, None) != pytest.approx(shared, rel=1e-6)


def test_a_stopped_run_goes_on_as_if_it_had_not_been(small_bank):
    store, directory = small_bank

    def trained(name: str, **asked):
        return sm.train(store, name=name, bank=directory, validation_bank=directory,
                        settings=sm.Settings(way="image", tile=64, width=8, levels=3),
                        **{"steps": 8, "batch": 4, "log_every": 2, "checkpoint_every": 2, "validation_batches": 1,
                           "where": torch.device("cpu"), **asked})

    def weights(name: str):
        return torch.load(sm.run_directory(store, name) / "weights.pt")

    whole = trained("whole")
    stopped = trained("stopped", stop_at=4)
    assert [entry["step"] for entry in stopped["history"]] == [2, 4]
    gone_on = trained("gone-on", resume="stopped")
    assert [entry["step"] for entry in gone_on["history"]] == [2, 4, 6, 8]
    # The schedule, the optimizer and the draws are all where they were: a
    # run from the stopped one's weights alone ends elsewhere.
    for key, value in weights("whole").items():
        torch.testing.assert_close(weights("gone-on")[key], value)
    assert gone_on["history"][-1]["validation"] == pytest.approx(whole["history"][-1]["validation"], rel=1e-5)
    assert gone_on["history"][-1]["seconds"] >= stopped["history"][-1]["seconds"]
    # Its batches are the same whatever the threads that build them.
    trained("unthreaded", batch_threads=0)
    for key, value in weights("whole").items():
        torch.testing.assert_close(weights("unthreaded")[key], value, rtol=0, atol=0)
    trained("from-weights", init_from="stopped", steps=4)
    assert not all(torch.allclose(weights("from-weights")[key], value) for key, value in weights("whole").items())
    # A whole run keeps nothing to go on from; and a run is only gone on
    # with as it was asked for.
    assert not (sm.run_directory(store, "whole") / sm.STATE).exists()
    with pytest.raises(ValueError, match="other seed"):
        trained("another", resume="stopped", seed=1)
    with pytest.raises(ValueError, match="other steps"):
        trained("another", resume="stopped", steps=10)
    with pytest.raises(ValueError, match="already"):
        trained("another", resume="stopped", stop_at=4)
    for stop_at in (0, 3, 10):
        with pytest.raises(ValueError, match="cannot stop"):
            trained("another", stop_at=stop_at)


def test_a_run_with_context_goes_on_from_one_without(small_bank):
    store, directory = small_bank

    def trained(name: str, **asked):
        context = asked.pop("context", ())
        return sm.train(store, name=name, bank=directory, validation_bank=directory,
                        settings=sm.Settings(way="image", tile=64, width=8, levels=3, context=context),
                        **{"steps": 8, "batch": 4, "log_every": 8, "checkpoint_every": 8, "validation_batches": 1,
                           "where": torch.device("cpu"), **asked})

    trained("near")
    near, settings = sm.load_run(store, "near", torch.device("cpu"))
    far = sm.Settings(way="image", tile=64, width=8, levels=3, context=(2, 4)).network()
    found = far.load_state_dict(near.state_dict(), strict=False)
    assert found.missing_keys and all(key.startswith("context.") for key in found.missing_keys)
    planes = torch.randn(1, len(settings.reads), 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(far(planes), near(planes))  # it starts as the run it goes on from
    trained("far", context=(2, 4), init_from="near")
    far, settings = sm.load_run(store, "far", torch.device("cpu"))
    assert settings.context == (2, 4), "read back from its configuration"
    assert far.context is not None and far.context.last.weight.abs().max() > 0, "its context learns"
    # Not the other way, nor from another network.
    with pytest.raises(ValueError, match="another network"):
        trained("nearer", init_from="far")
    with pytest.raises(ValueError, match="dilations"):
        sm.Settings(context=(0,))


def test_a_wider_network_starts_as_the_narrower_one():
    torch.manual_seed(0)
    # In doubles, where the zero weights change no sum's rounding.
    narrow = ResidualUNet(inputs=3, outputs=2, width=4, levels=3, context=(2,)).double()
    # Every weight trained, the ones that start at zero too.
    for parameter in narrow.parameters():
        nn.init.normal_(parameter, std=0.3)
    wide = ResidualUNet(inputs=3, outputs=2, width=6, levels=3, context=(2,)).double()
    wide.load_state_dict(widened(narrow.state_dict(), wide))
    planes = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    with torch.no_grad():
        torch.testing.assert_close(wide(planes), narrow(planes))
    # The new channels carry something, and the old ones learn to read them:
    # the first up block's old outputs, from the new lifted and skipped channels.
    wide(planes).square().sum().backward()
    grown = wide.up[0][0].weight.grad
    assert grown[:4, 4:6].abs().max() > 0 and grown[:4, 10:12].abs().max() > 0
    with pytest.raises(ValueError, match="does not widen"):
        widened(wide.state_dict(), narrow)
    other = ResidualUNet(inputs=4, outputs=2, width=6, levels=3, context=(2,))
    with pytest.raises(ValueError, match="does not widen"):
        widened(narrow.state_dict(), other)


def test_a_wider_run_goes_on_from_a_narrower_one(small_bank):
    store, directory = small_bank

    def trained(name: str, width: int, **asked):
        return sm.train(store, name=name, bank=directory, validation_bank=directory,
                        settings=sm.Settings(way="image", tile=64, width=width, levels=3, context=(2,)),
                        **{"steps": 8, "batch": 4, "log_every": 8, "checkpoint_every": 8, "validation_batches": 1,
                           "where": torch.device("cpu"), **asked})

    trained("narrow", 8)
    narrow, settings = sm.load_run(store, "narrow", torch.device("cpu"))
    trained("wide", 12, init_from="narrow", learning_rate=0.0)
    wide, settings = sm.load_run(store, "wide", torch.device("cpu"))
    assert settings.width == 12
    planes = torch.randn(1, len(settings.reads), 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(wide(planes), narrow(planes))  # unmoved, it is the narrower run
    with pytest.raises(RuntimeError, match="size mismatch"):
        trained("narrower", 4, init_from="narrow")


def test_banks_are_drawn_as_one(small_bank, tmp_path):
    store, directory = small_bank
    one = sm.Bank(directory)
    both = sm.Banks([directory, directory])
    assert both.count == 2 * one.count and len(both.records) == 2 * one.count
    assert both.planes["input"].shape == (2 * one.count, *one.planes["input"].shape[1:])
    np.testing.assert_array_equal(both.planes["input"][one.count + 1], one.planes["input"][1])
    np.testing.assert_array_equal(both.planes["halos"][(one.count, slice(3, 9), slice(0, 5))],
                                  one.planes["halos"][0, 3:9, 0:5])
    assert both.records[one.count + 2] == one.records[2]
    with pytest.raises(IndexError):
        both.planes["input"][2 * one.count]
    assert len(sm.spiky_windows(both)) == 2 * len(sm.spiky_windows(one))
    record = sm.train(store, name="joined", bank=directory, more_banks=(directory,), validation_bank=None,
                      settings=sm.Settings(way="fit", tile=64, width=8, levels=3, layers=True), steps=4,
                      batch=4, log_every=2, checkpoint_every=4, where=torch.device("cpu"), spike_share=0.25)
    assert record["history"]
    config = json.loads((sm.run_directory(store, "joined") / "config.json").read_text())
    assert config["windows"] == 2 * one.count and config["more_banks"] == [str(directory)]


def test_the_starlight_from_beyond_reach_falls_off_smoothly_and_far():
    fit_model = np.zeros((600, 1000), np.float32)
    fit_model[300, 100] = 1000.0
    fit_model[10, 10] = -5000.0  # a fit's negative light is not starlight
    fit_model[20, 20] = np.nan
    spread = sm.reach_plane(fit_model)
    assert spread.shape == fit_model.shape and spread.dtype == np.float32
    along = spread[300, 100:700]
    assert along[0] == pytest.approx(along.max(), rel=0.05)
    # Falling all the way, with no step, and heard 500 px off.
    assert np.all(np.diff(along[8:500]) < 0)
    assert np.abs(np.diff(along[8:500], 2)).max() < 1e-2 * along[0]
    assert along[500] == pytest.approx(1000.0 / (1.0 + (500.0 / sm.REACH_CORE) ** 2), rel=0.1)
    assert spread.min() >= 0.0
    # A tile cut from a whole image's plane is the whole image's, not its own.
    assert sm.reach_plane(fit_model[:, 400:656])[300, 0] == 0.0 < spread[300, 400]


def test_a_run_can_read_the_starlight_from_beyond_its_reach(small_bank, tmp_path):
    store, directory = small_bank
    found = sm.Bank(directory)
    with pytest.raises(ValueError):
        sm.Settings(way="image", reach=True)
    settings = sm.Settings(way="fit", tile=64, width=8, levels=3, layers=True, reach=True)
    assert settings.reads == sm.READS["fit"] + (sm.REACH,)
    planes = {name: np.asarray(found.planes[name][0], dtype=np.float32) for name in found.planes}
    read, _, scale = sm.network_reads(planes, "fit", reach=True)
    assert len(read) == len(sm.READS["fit"]) + 1
    np.testing.assert_allclose(read[-1], np.arcsinh(sm.reach_plane(planes["fit_model"]) / (scale * sm.REACH_SOFT)),
                               rtol=1e-5)
    # Training reads a tile's reach from its whole window.
    batch = sm.batch_from(found, np.array([0]), settings, np.random.default_rng(4))
    whole = np.arcsinh(sm.reach_plane(planes["fit_model"]) / (scale * sm.REACH_SOFT))
    tile = batch["planes"][0, -1].numpy()
    assert tile.shape == (64, 64) and tile.max() <= whole.max() + 1e-3 and tile.min() >= whole.min() - 1e-3
    record = sm.train(store, name="reaching", bank=directory, validation_bank=directory, settings=settings,
                      steps=4, batch=4, log_every=2, checkpoint_every=4, where=torch.device("cpu"))
    assert record["history"]
    model, loaded = sm.load_run(store, "reaching", torch.device("cpu"))
    assert loaded.reach and loaded.reads == settings.reads
    out = sm.layers(model, planes, loaded, torch.device("cpu"))
    np.testing.assert_allclose(out["starless"] + out["halos"] + out["spikes"] + out["stars"], planes["input"],
                               rtol=1e-4, atol=1e-3)


def with_a_halo(planes):
    """A window's planes with a halo of 20 times the noise at its middle
    added to its input and its halos."""
    planes = dict(planes)
    side = planes["input"].shape[0]
    yy, xx = np.mgrid[0:side, 0:side] - (side - 1) / 2.0
    halo = (20.0 * float(np.median(planes["noise"])) * np.exp(-(xx**2 + yy**2) / (2 * 12.0**2))).astype(np.float32)
    planes["input"] = planes["input"] + halo
    planes["halos"] = planes["halos"] + halo
    return planes


def test_a_layered_run_starts_with_no_halos_or_spikes_and_its_layers_add_back(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    settings = sm.Settings(way="fit", tile=64, width=8, levels=3, layers=True)
    assert settings.outputs == 1 + len(sm.LAYERS) and sm.Settings().outputs == 1
    model = ResidualUNet(inputs=len(sm.READS["fit"]), outputs=settings.outputs, width=8, levels=3)
    batch = sm.batch_from(found, np.array([0, 1]), settings, np.random.default_rng(2))
    assert batch["spikes"].shape == batch["halos"].shape == (2, 64, 64)
    run_loss, base_loss, parts = sm.loss_of(model, batch)
    assert float(run_loss) == pytest.approx(float(base_loss))
    assert set(parts) == {f"{name}{part}" for name in ("starless", *sm.LAYERS) for part in ("", "_baseline")}
    planes = with_a_halo({name: np.asarray(found.planes[name][0, :64, :64]) for name in found.planes})
    layers = sm.layers(model, planes, settings)
    assert not layers["halos"].any() and not layers["spikes"].any()
    np.testing.assert_allclose(layers["starless"], planes["fit_starless"], rtol=1e-4, atol=1e-2)
    # Given the halo, the four add back to the input, and the share of it
    # kept moves it from the stars to the starless image, the three a user
    # takes still adding back.
    layers["halos"] = planes["halos"]
    layers["stars"] = planes["input"] - layers["starless"] - layers["halos"] - layers["spikes"]
    for share in (0.0, 0.3, 1.0):
        taken = sm.kept(layers, share)
        np.testing.assert_allclose(taken["starless"] + taken["stars"] + taken["spikes"], planes["input"], atol=1e-2)
        np.testing.assert_allclose(taken["starless"] - layers["starless"], share * planes["halos"], atol=1e-3)
    with pytest.raises(ValueError):
        sm.kept(layers, 1.5)


def test_the_spike_penalty_is_a_setting_that_defaults_to_every_part_s(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    plain = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True)
    eased = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True, spike_quadratic=0.25,
                        spike_weight=4.0)
    torch.manual_seed(3)
    model = ResidualUNet(inputs=len(sm.READS["image"]), outputs=plain.outputs, width=8, levels=3)
    torch.nn.init.normal_(model.last.weight, std=0.05)
    batch = sm.batch_from(found, np.array([0, 1]), plain, np.random.default_rng(2))
    with torch.no_grad():
        out = model(batch["planes"])
        run, _, parts = sm.loss_of(model, batch, plain)
        weight, total = batch["weight"], batch["weight"].sum()

        def charbonnier(estimate, truth, quadratic):
            return float((weight * (torch.sqrt((estimate - truth) ** 2 + quadratic**2) - quadratic
                                    + sm.CHARBONNIER)).sum() / total)

        # By default, the spikes are penalised as the starless image and the
        # halos are, and weigh as the halos do; without settings, alike.
        assert float(parts["spikes"]) == pytest.approx(charbonnier(out[:, 2], batch["spikes"], sm.CHARBONNIER))
        assert float(run) == pytest.approx(float(parts["starless"]) + sm.LAYER_WEIGHT
                                           * (float(parts["halos"]) + float(parts["spikes"])))
        assert float(sm.loss_of(model, batch)[0]) == pytest.approx(float(run))
        # Eased, only the spikes' part changes: quadratic to 0.25, from the
        # same floor (a perfect estimate pays the usual epsilon), weighed four
        # times.
        run_eased, _, parts_eased = sm.loss_of(model, batch, eased)
        assert float(parts_eased["starless"]) == pytest.approx(float(parts["starless"]))
        assert float(parts_eased["halos"]) == pytest.approx(float(parts["halos"]))
        assert float(parts_eased["spikes"]) == pytest.approx(charbonnier(out[:, 2], batch["spikes"], 0.25))
        assert float(parts_eased["spikes"]) < float(parts["spikes"])
        assert charbonnier(batch["spikes"], batch["spikes"], 0.25) == pytest.approx(
            float((weight * sm.CHARBONNIER).sum() / total))
        assert float(run_eased) == pytest.approx(float(parts["starless"]) + sm.LAYER_WEIGHT * float(parts["halos"])
                                                 + 4.0 * float(parts_eased["spikes"]))
    with pytest.raises(ValueError):
        sm.Settings(layers=True, spike_quadratic=0.0)
    # A run kept before the setting reads as the default penalty.
    kept_before = {"way": "fit", "tile": 256, "width": 32, "levels": 5, "layers": True}
    assert sm.Settings(**kept_before) == sm.Settings(layers=True)


def test_a_share_of_each_batch_can_be_drawn_from_the_windows_with_spikes(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    # The windows with spikes are those whose truth tops the noise over
    # enough pixels.
    over = [int((np.asarray(found.planes["spikes"][index]) > np.asarray(found.planes["noise"][index])).sum())
            for index in range(found.count)]
    for pixels in (1, sm.SPIKY_PIXELS):
        np.testing.assert_array_equal(sm.spiky_windows(found, pixels),
                                      [index for index, count in enumerate(over) if count >= pixels])
    # The windows with bright stars and no spikes: none of their spike
    # truth over the noise, their stars' light peaking high enough.
    plain = [index for index, count in enumerate(over) if not count
             and float((np.asarray(found.planes["input"][index]) - np.asarray(found.planes["starless"][index])).max())
             >= 5.0 * float(np.median(found.planes["noise"][index]))]
    np.testing.assert_array_equal(sm.spikeless_windows(found, 5.0), plain)
    # With no share, a batch is drawn as before; with a quarter, four of
    # sixteen come from the windows with spikes, and with another eighth,
    # two from those without.
    spiky, spikeless = np.array([3, 7]), np.array([11, 13])
    before = np.random.default_rng(5).integers(0, 100, 16)
    np.testing.assert_array_equal(sm.drawn(100, [(spiky, 0.0)], 16, np.random.default_rng(5)), before)
    np.testing.assert_array_equal(sm.drawn(100, [], 16, np.random.default_rng(5)), before)
    picked = sm.drawn(100, [(spiky, 0.25)], 16, np.random.default_rng(5))
    assert len(picked) == 16 and set(picked[-4:]) <= {3, 7}
    picked = sm.drawn(100, [(spiky, 0.25), (spikeless, 0.125)], 16, np.random.default_rng(5))
    assert len(picked) == 16 and set(picked[-6:-2]) <= {3, 7} and set(picked[-2:]) <= {11, 13}
    np.testing.assert_array_equal(sm.drawn(100, [(np.zeros(0, np.int64), 0.25)], 16, np.random.default_rng(5)),
                                  before)
    with pytest.raises(ValueError):
        sm.drawn(100, [(spiky, 0.75), (spikeless, 0.5)], 16, np.random.default_rng(5))
    store, _ = small_bank
    with pytest.raises(ValueError):
        sm.train(store, name="no-layers", bank=directory, validation_bank=None,
                 settings=sm.Settings(way="image", tile=64, width=8, levels=3), steps=1, spike_share=0.25)
    with pytest.raises(ValueError):
        sm.train(store, name="too-much", bank=directory, validation_bank=None,
                 settings=sm.Settings(way="image", tile=64, width=8, levels=3, layers=True), steps=1,
                 spike_share=0.75, spikeless_share=0.5)


def test_a_tile_can_be_read_about_a_level_moved_from_its_own(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    planes = {name: np.asarray(found.planes[name][0, :64, :64], dtype=np.float32) for name in found.planes}
    _, level, scale = sm.network_reads(planes, "image")
    assert level == pytest.approx(float(np.nanmedian(planes["input"])))
    # Read about a level and noise given, the input is read less that level
    # in that noise, and the noise map as its ratio to it.
    given = (level - 20.0 * scale, 1.3 * scale)
    given_read, at, by = sm.network_reads(planes, "image", *given)
    assert (at, by) == pytest.approx(given)
    np.testing.assert_allclose(given_read[0], sm.compressed(planes["input"], *given), rtol=1e-6)
    np.testing.assert_allclose(given_read[1], planes["noise"] / given[1], rtol=1e-6)
    # The moves: most below the tile's own level, some near it, a few above,
    # none past 60 noise; the noise a little either side.
    rng = np.random.default_rng(4)
    moves = np.array([sm.jittered(0.0, 1.0, rng) for _ in range(4000)])
    assert 0.3 < np.mean(moves[:, 0] < -1.5) < 0.6 and np.mean(moves[:, 0] > 1.0) > 0.1
    assert moves[:, 0].min() >= -60.0 and moves[:, 0].max() <= 12.0
    assert 0.8 < np.median(moves[:, 1]) < 1.2
    # A run with jitter draws its tiles so; one without, as before.
    plain = sm.Settings(way="image", tile=64, width=8, levels=3)
    moved = sm.Settings(way="image", tile=64, width=8, levels=3, level_jitter=True)
    a = sm.example(found, 0, plain, np.random.default_rng(9))
    b = sm.example(found, 0, moved, np.random.default_rng(9))
    assert not np.allclose(a["planes"][0], b["planes"][0])
    # Its layers come back the same at any level given to a model that
    # does nothing (a residual of zero), as `layers` releases about it.
    model = ResidualUNet(inputs=len(sm.READS["image"]), outputs=moved.outputs, width=8, levels=3)
    own = sm.layers(model, planes, moved)
    other = sm.layers(model, planes, moved, level=level - 30.0 * scale, scale=scale)
    np.testing.assert_allclose(other["starless"], own["starless"], rtol=1e-4, atol=1e-3 * scale)


def test_a_short_layered_run_finds_the_spikes(small_bank):
    store, directory = small_bank
    record = sm.train(store, name="tiny-layers", bank=directory, validation_bank=directory,
                      settings=sm.Settings(way="image", tile=64, width=8, levels=3, layers=True), steps=300,
                      batch=8, learning_rate=3e-3, log_every=100, checkpoint_every=300, validation_batches=2,
                      where=torch.device("cpu"))
    last = record["history"][-1]
    assert last["validation"] < 0.8 * last["validation_baseline"]
    assert last["validation_spikes"] < 0.9 * last["validation_spikes_baseline"]
    assert record["config"]["layers"] == list(sm.LAYERS)
    found = sm.evaluate(store, "tiny-layers", directory, count=8, sheet_rows=2, where=torch.device("cpu"))
    run = found["measures"]["all/run"]["median"]
    assert run["spikes_found"] > 0.0 and "halos_rms" in run
    assert "spikes_rms" not in found["measures"]["all/baseline"]["median"]
    # Its sheet shows the halos and spikes beside the bank's: ten columns.
    from PIL import Image

    with Image.open(sm.run_directory(store, "tiny-layers") / "evaluation" / f"{directory.name}.png") as sheet:
        assert sheet.width == 10 * 128 + 9 * 6


def test_the_layer_measures_read_the_truth_as_perfect_and_none_as_nothing_found(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    # A window whose spikes top the noise somewhere.
    index = next(index for index in range(found.count)
                 if (found.planes["spikes"][index] > found.planes["noise"][index]).any())
    planes = with_a_halo({name: np.asarray(found.planes[name][index]) for name in found.planes})
    perfect = sm.layer_measures({name: planes[name] for name in sm.LAYERS}, planes)
    for name in sm.LAYERS:
        assert perfect[f"{name}_rms"] == 0.0 and perfect[f"{name}_stray"] == 0.0
        assert perfect[f"{name}_found"] == pytest.approx(1.0)
    none = sm.layer_measures({name: np.zeros_like(planes[name]) for name in sm.LAYERS}, planes)
    assert none["halos_found"] == 0.0 and none["halos_rms"] > 1.0 and none["halos_stray"] < 0.1
    # The halo given as spikes is found by neither, and strays from the
    # spikes.
    swapped = sm.layer_measures({"halos": np.zeros_like(planes["halos"]),
                                 "spikes": planes["spikes"] + planes["halos"]}, planes)
    assert swapped["halos_found"] == 0.0 and swapped["spikes_stray"] > 0.1


def test_the_measures_read_the_truth_as_perfect_and_the_input_as_all_the_stars_left(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    planes = {name: np.asarray(found.planes[name][1]) for name in found.planes}
    perfect = sm.measures(planes["starless"], planes)
    assert perfect["stars_rms"] == 0.0 and perfect["sky_rms"] == 0.0 and perfect["light_left"] == 0.0
    assert perfect["stars_stretched"] == 0.0 and perfect["sky_stretched"] == 0.0
    assert perfect["structure_rms"] in (0.0, None)
    untouched = sm.measures(planes["input"], planes)
    assert untouched["light_left"] == pytest.approx(1.0) and untouched["cores_mean"] > 10.0
    # A hole: the truth less the stars' light reads as a negative core.
    holed = sm.measures(planes["starless"] - (planes["input"] - planes["starless"]), planes)
    assert holed["cores_mean"] < -10.0 and holed["light_left"] == pytest.approx(-1.0)
    # The truth keeps all its noise where stars were; a smooth fill none.
    assert perfect["noise_kept"] == pytest.approx(1.0)
    smooth = sm.box_mean(planes["starless"], 15)
    assert sm.measures(smooth, planes)["noise_kept"] < 0.4


def test_a_box_mean_is_the_mean_over_the_box_within_the_plane():
    plane = np.random.default_rng(3).standard_normal((20, 30))
    found = sm.box_mean(plane, 5)
    for row, column in ((0, 0), (10, 15), (19, 29), (2, 27)):
        box = plane[max(0, row - 2):row + 3, max(0, column - 2):column + 3]
        assert found[row, column] == pytest.approx(box.mean())


def sky_with_a_smooth_fill(rng, rho=0.2):
    """A sky of correlated noise (neighbours correlating by `rho`), 2 a
    pixel, on a slope, with a disc of 40 px smoothed over as a network fills
    a star."""
    size = (300, 300)
    noise = sm.grained(size, rho, rho, rng) * 2.0
    yy, xx = np.mgrid[0:size[0], 0:size[1]]
    sky = 100.0 + 0.01 * xx + noise
    disc = np.hypot(xx - 150, yy - 150) < 40
    smooth = np.where(disc, 100.0 + 0.01 * xx, sky)
    return sky.astype(np.float32), smooth.astype(np.float32), disc, np.full(size, 2.0, np.float32)


def test_a_smooth_fill_gets_noise_of_the_image_s_grain_and_the_layers_still_add_back():
    rng = np.random.default_rng(4)
    sky, smooth, disc, noise = sky_with_a_smooth_fill(rng)
    image = sky + 50.0 * np.exp(-((np.mgrid[0:300, 0:300][1] - 150) ** 2
                                  + (np.mgrid[0:300, 0:300][0] - 150) ** 2) / (2 * 6.0**2))
    out, stars = sm.filled(image, smooth, seed=1)
    np.testing.assert_allclose(out + stars, image, atol=1e-3)
    # Within the disc, noise as the sky's, of its grain...
    inner = np.hypot(*(np.mgrid[0:300, 0:300] - 150)) < 30
    drawn = (out - smooth).astype(np.float64)
    assert np.std(drawn[inner]) == pytest.approx(2.0, rel=0.15)
    across = np.corrcoef(drawn[inner][:-1], drawn[inner][1:])[0, 1]
    assert across == pytest.approx(0.2, abs=0.08)
    # ...and away from it, where nothing is lacking, nothing drawn.
    away = np.hypot(*(np.mgrid[0:300, 0:300] - 150)) > 60
    np.testing.assert_array_equal(out[away], smooth[away])
    # The same each time for one seed.
    np.testing.assert_array_equal(sm.filled(image, smooth, seed=1)[0], out)
    # A grain read from white noise is near none.
    white = rng.standard_normal((200, 200))
    assert max(sm.grain(white, np.ones(white.shape, bool))) < 0.05


def test_a_galaxy_run_gives_their_layer_within_the_starless_image(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    with pytest.raises(ValueError):
        sm.Settings(galaxies=True)
    settings = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True, galaxies=True, marks=True)
    assert settings.channels == (*sm.LAYERS, sm.GALAXY) and settings.outputs == 2 + len(sm.LAYERS)
    assert settings.reads == (*sm.READS["image"], sm.MARKS)
    model = ResidualUNet(inputs=len(settings.reads), outputs=settings.outputs, width=8, levels=3)
    torch.nn.init.normal_(model.last.weight, std=0.05)
    batch = sm.batch_from(found, np.array([0, 5]), settings, np.random.default_rng(2))
    assert batch["planes"].shape[1] == len(settings.reads) and batch[sm.GALAXY].shape == (2, 64, 64)
    # With none of the clean sky's own galaxies, the galaxies' layer is
    # weighed as the rest.
    np.testing.assert_array_equal(batch["galaxy_weight"].numpy(), batch["weight"].numpy())
    _, _, parts = sm.loss_of(model, batch, settings)
    assert set(parts) == {f"{name}{part}" for name in ("starless", *settings.channels) for part in ("", "_baseline")}
    planes = {name: np.asarray(found.planes[name][5, :64, :64], dtype=np.float32) for name in found.planes}
    # The marks are where the points plane marks any star.
    read, _, _ = sm.network_reads(planes, "image", marks=True)
    np.testing.assert_array_equal(read[-1], (planes["points"] > 0).astype(np.float32))
    layers = sm.layers(model, planes, settings)
    # The galaxies are within the starless image: the stars are what the
    # starless image, halos and spikes leave, and a share of the galaxies
    # taken out still adds back.
    np.testing.assert_allclose(layers["stars"], planes["input"] - layers["starless"] - layers["halos"]
                               - layers["spikes"], atol=1e-3)
    for halo_kept, galaxy_kept in ((0.0, 1.0), (0.3, 0.4), (1.0, 0.0)):
        taken = sm.kept(layers, halo_kept, galaxy_kept)
        np.testing.assert_allclose(taken["starless"] + taken["stars"] + taken["spikes"] + taken[sm.GALAXY],
                                   planes["input"], atol=1e-2)
        np.testing.assert_allclose(taken[sm.GALAXY], (1.0 - galaxy_kept) * layers[sm.GALAXY], atol=1e-6)
    # A run without galaxies gives none, and keeps them all.
    plain = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True)
    old = ResidualUNet(inputs=len(plain.reads), outputs=plain.outputs, width=8, levels=3)
    assert not sm.layers(old, planes, plain)[sm.GALAXY].any()
    assert not sm.kept(sm.layers(old, planes, plain), 0.0)[sm.GALAXY].any()


def test_the_galaxy_penalty_and_share_are_settings_as_the_spikes_are(small_bank):
    store, directory = small_bank
    found = sm.Bank(directory)
    plain = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True, galaxies=True)
    eased = sm.Settings(way="image", tile=64, width=8, levels=3, layers=True, galaxies=True,
                        galaxy_quadratic=0.25, galaxy_weight=4.0)
    torch.manual_seed(3)
    model = ResidualUNet(inputs=len(plain.reads), outputs=plain.outputs, width=8, levels=3)
    torch.nn.init.normal_(model.last.weight, std=0.05)
    batch = sm.batch_from(found, np.array([0, 5]), plain, np.random.default_rng(2))
    with torch.no_grad():
        run, _, parts = sm.loss_of(model, batch, plain)
        run_eased, _, parts_eased = sm.loss_of(model, batch, eased)
    # Eased, only the galaxies' part changes, and it weighs four times.
    for name in ("starless", *sm.LAYERS):
        assert float(parts_eased[name]) == pytest.approx(float(parts[name]))
    assert float(parts_eased[sm.GALAXY]) < float(parts[sm.GALAXY])
    assert float(run_eased) == pytest.approx(float(run) - float(parts[sm.GALAXY])
                                             + 4.0 * float(parts_eased[sm.GALAXY]), rel=1e-5)
    with pytest.raises(ValueError):
        sm.Settings(layers=True, galaxy_quadratic=0.25)
    with pytest.raises(ValueError):
        sm.Settings(layers=True, galaxies=True, galaxy_weight=-1.0)
    # The windows with made galaxies are those whose light tops the noise
    # over enough valid pixels, away from the clean sky's own galaxies.
    over = [int(((np.asarray(found.planes[sm.GALAXY][index]) > np.asarray(found.planes["noise"][index]))
                 & (np.asarray(found.planes["valid"][index]) > 0)
                 & (np.asarray(found.planes["galaxy_mask"][index]) == 0)).sum()) for index in range(found.count)]
    for pixels in (1, 20):
        np.testing.assert_array_equal(sm.galaxy_windows(found, pixels),
                                      [index for index, count in enumerate(over) if count >= pixels])
    with pytest.raises(ValueError):
        sm.train(store, name="no-galaxies", bank=directory, validation_bank=None,
                 settings=sm.Settings(way="image", tile=64, width=8, levels=3, layers=True), steps=1,
                 galaxy_share=0.25)
    with pytest.raises(ValueError):
        sm.train(store, name="too-much", bank=directory, validation_bank=None, settings=plain, steps=1,
                 spike_share=0.5, galaxy_share=0.75)


def test_the_galaxies_kept_read_the_truth_as_all_and_its_sky_as_none(small_bank):
    _, directory = small_bank
    found = sm.Bank(directory)
    index = next(i for i in range(found.count)
                 if (np.asarray(found.planes[sm.GALAXY][i]) > np.asarray(found.planes["noise"][i])).sum() > 20)
    planes = {name: np.asarray(found.planes[name][index], dtype=np.float32) for name in found.planes}
    assert sm.measures(planes["starless"], planes)["galaxies_kept"] == pytest.approx(1.0, abs=1e-3)
    kept_none = sm.measures(planes["starless"] - planes[sm.GALAXY], planes)["galaxies_kept"]
    assert kept_none == pytest.approx(0.0, abs=1e-3)
    assert sm.measures(planes["starless"], planes)["real_galaxies_rms"] is None


def test_the_starless_image_is_held_to_the_image_and_its_noise_off_its_galaxies_first():
    # As seiza-model's own case: the noise map's median (here 0.1) stands
    # in where it has no positive value.
    image = np.array([1.0, 1.0, np.nan, 1.0, 1.0], dtype=np.float32)
    noise = np.array([0.1, 0.1, 0.1, np.nan, 0.1], dtype=np.float32)
    found = {"starless": np.array([1.2, 2.0, 5.0, 2.0, 1.6], dtype=np.float32),
             sm.GALAXY: np.array([0.0, 0.5, 1.0, 2.0, -0.3], dtype=np.float32)}
    held = sm.held_to_image(found, image, noise)
    np.testing.assert_allclose(held["starless"], [1.2, 1.4, 5.0, 1.4, 1.4], atol=1e-6)
    np.testing.assert_allclose(held[sm.GALAXY], [0.0, 0.0, 1.0, 1.4, -0.3], atol=1e-6)
    alone = sm.held_to_image({"starless": found["starless"]}, image, noise)
    np.testing.assert_allclose(alone["starless"], [1.2, 1.4, 5.0, 1.4, 1.4], atol=1e-6)


def test_a_run_has_collapsed_when_it_gives_its_baseline_back_after_learning():
    # X43's validation checks about its collapse, then a run still learning.
    x43 = [(0.4069, 0.4112), (0.4017, 0.4112), (0.3854, 0.4112), (0.4109, 0.4112), (0.4096, 0.4112)]
    assert not sm.collapsed(x43[:3])
    assert not sm.collapsed(x43[:4])
    assert sm.collapsed(x43)
    # Above the baseline before it ever learned is not a collapse.
    assert not sm.collapsed([(0.4197, 0.4112), (0.4464, 0.4112), (0.4142, 0.4112)])
    # Nor is one check back near the baseline among learning ones.
    assert not sm.collapsed([(0.30, 0.4112), (0.4110, 0.4112), (0.31, 0.4112)])
    assert not sm.collapsed([(0.30, 0.4112)])
