"""Drizzle evaluation: the shared fixture, refusals, cancelling and crops.

The Rust, C and Python tests build the same frames from one file of formulas,
and hold their bindings to its recorded answers; its ``notes`` say what each
number is.
"""

import copy
import json
import pathlib
import runpy

import numpy as np
import pytest
import seiza

fits = pytest.importorskip("astropy.io.fits")

FIXTURE = json.loads(
    (
        pathlib.Path(__file__).parents[2]
        / "seiza-stacking/tests/fixtures/drizzle_evaluation/fixture.json"
    ).read_text(encoding="utf-8")
)
CANDIDATES = [(c["scale"], c["drop_shrink"]) for c in FIXTURE["candidates"]]
REGIONS = [(r["x"], r["y"], r["width"], r["height"]) for r in FIXTURE["regions"]]
# Keys of the fixture's answers that the core's do not have.
FIXTURE_ONLY = {
    "region", "results", "interior_holes", "boundary_holes", "histogram_bins",
    "histogram_nonzero", "nan_samples", "weight_sum", "image_sum",
}


def recipe():
    """The functions the fixture gives for building its frames in numpy."""
    space = {"fixture": FIXTURE}
    exec("\n".join(FIXTURE["notes"]["numpy"]), space)
    return space


def hold(expected, actual, path="answer"):
    """`actual` has every member of `expected`, by the fixture's rule."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in FIXTURE_ONLY:
                assert key in actual, f"{path}.{key}"
                hold(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for index, (ours, theirs) in enumerate(zip(expected, actual)):
            hold(ours, theirs, f"{path}[{index}]")
    elif isinstance(expected, float) and not path.endswith("_fraction"):
        assert actual == pytest.approx(expected, rel=FIXTURE["relative_tolerance"], abs=0), path
    else:
        assert expected == actual, path


def same_bits(left, right):
    return left.shape == right.shape and np.array_equal(
        left.view(np.uint32), right.view(np.uint32)
    )


class Frames:
    """One of the fixture's sets, written as files."""

    def __init__(self, name, directory):
        self.set = FIXTURE["sets"][name]
        self.expected = self.set["expected"]
        self.images, self.sources = [], []
        made = recipe()
        for index, record in enumerate(self.set["frames"]):
            source, registered = made["frame_images"](self.set["layout"], index)
            assert made["checks"](source) == record["source"]
            assert made["checks"](registered) == record["registered"]
            self.images.append(directory / f"{name}-registered-{index}.fits")
            self.sources.append(directory / f"{name}-source-{index}.fits")
            stored = registered if registered.ndim == 2 else np.moveaxis(registered, -1, 0)
            header = fits.Header()
            header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
            header["CRVAL1"], header["CRVAL2"] = 56.0, 24.0
            header["CRPIX1"], header["CRPIX2"] = 48.5, 40.5
            header["CD1_1"], header["CD1_2"] = -0.001, 0.0
            header["CD2_1"], header["CD2_2"] = 0.0, 0.001
            fits.writeto(self.images[-1], stored, header)
            bayer = fits.Header()
            if self.set["layout"]:
                bayer["BAYERPAT"] = self.set["layout"]["pattern"]
            fits.writeto(self.sources[-1], source, bayer)

    @property
    def mappings(self):
        return [frame["mapping"] for frame in self.set["frames"]]

    def frames(self):
        return [
            {
                "mapping": copy.deepcopy(mapping),
                "width": FIXTURE["frame"]["width"],
                "height": FIXTURE["frame"]["height"],
                "layout": self.set["layout"],
            }
            for mapping in self.mappings
        ]

    def evaluate(self, candidates=CANDIDATES, **options):
        frames = options.pop("frames", None) or self.frames()
        options.setdefault("regions", REGIONS)
        return seiza.evaluate_drizzle_candidates(
            self.images, self.sources, frames, candidates,
            frame_weights=self.set["frame_weights"], **options,
        )


@pytest.fixture(params=["mono", "bayer"])
def frames(request, tmp_path):
    return Frames(request.param, tmp_path)


@pytest.fixture
def mono(tmp_path):
    return Frames("mono", tmp_path)


def test_shared_fixture(frames):
    evaluation = frames.evaluate()
    expected = frames.expected
    hold(expected["report"], evaluation.report)
    hold(expected["memory"], evaluation.memory)
    hold(expected["candidates"], evaluation.candidates)
    assert [(r["x"], r["y"], r["width"], r["height"]) for r in evaluation.regions] == REGIONS
    for frame, path, recorded in zip(
        evaluation.frames, frames.images, expected["baseline"]["frames"], strict=True
    ):
        assert frame.path == path
        assert frame.finite_samples == recorded["finite_samples"]
        assert frame.integrated_samples == recorded["integrated_samples"]
    baseline = evaluation.baseline
    assert int(baseline.coverage.sum()) == expected["baseline"]["accepted_samples"]
    assert int(baseline.rejected_samples.sum()) == expected["baseline"]["rejected_samples"]

    for candidate, (scale, drop_shrink) in enumerate(CANDIDATES):
        stack, alone, _ = seiza.integrate_and_drizzle_registered_frames(
            frames.images, frames.sources, frames.mappings, scale=scale,
            drop_shrink=drop_shrink, frame_weights=frames.set["frame_weights"],
        )
        assert same_bits(stack.image, baseline.image)
        whole, whole_weight = alone.image, alone.weight
        for region, (x, y, width, height) in enumerate(REGIONS):
            result = evaluation.result(candidate, region)
            recorded = expected["candidates"][candidate]["results"][region]
            image, weight = result.image, result.weight
            assert result.scale == recorded["scale"]
            assert image.shape[:2] == (recorded["height"], recorded["width"])
            assert np.count_nonzero(np.isnan(image)) == recorded["nan_samples"]
            assert weight.sum(dtype=np.float64) == pytest.approx(recorded["weight_sum"], rel=1e-6)
            assert np.nansum(image, dtype=np.float64) == pytest.approx(recorded["image_sum"], rel=1e-6)
            part = np.s_[y * scale:(y + height) * scale, x * scale:(x + width) * scale]
            assert same_bits(image, whole[part].copy())
            assert same_bits(weight, whole_weight[part].copy())
    # The whole grid is region 0, and the same object each time.
    assert evaluation.result(1) is evaluation.result(1, 0)
    for candidate, region in [(6, 0), (0, 5)]:
        with pytest.raises(IndexError, match="6 candidates and 5 regions"):
            evaluation.result(candidate, region)
    assert repr(evaluation) == "DrizzleEvaluation(candidates=6, regions=5, frames=8)"


def test_memory_shared_fixture(frames, tmp_path):
    arguments = dict(regions=REGIONS, frame_weights=frames.set["frame_weights"])
    memory = seiza.estimate_drizzle_evaluation_memory(frames.frames(), CANDIDATES, **arguments)
    assert memory == frames.expected["memory"]
    memory = seiza.estimate_drizzle_evaluation_memory(
        frames.frames(), CANDIDATES, scratch_directory=tmp_path, **arguments
    )
    assert memory == frames.expected["memory_with_scratch_directory"]


def test_geometry_shared_fixture(frames):
    expected = frames.expected["geometry"]
    geometry = seiza.analyze_drizzle_geometry(
        frames.frames(), CANDIDATES, regions=REGIONS,
        frame_weights=frames.set["frame_weights"], fwhm_pixels=FIXTURE["fwhm_pixels"],
    )
    hold(expected, geometry)
    for region, recorded in zip(geometry["regions"], expected["regions"], strict=True):
        for phases, held in zip(region["phases"], recorded["phases"], strict=True):
            assert len(phases["histogram"]) == held["histogram_bins"]
            filled = [[i, v] for i, v in enumerate(phases["histogram"]) if v != 0]
            hold(held["histogram_nonzero"], filled)

    # Without candidates the sampling alone; what is not given is None.
    sampling = seiza.analyze_drizzle_geometry(frames.frames())
    (whole,) = sampling["regions"]
    assert whole["coverage"] == []
    assert whole["fwhm_pixels"] is None and whole["registration_rms_pixels"] is None

    sampled = seiza.analyze_drizzle_geometry(frames.frames(), [(4, None)], sampled_tiles=2)
    coverage = sampled["regions"][0]["coverage"][0]
    assert coverage["evaluated_tiles"] < coverage["total_tiles"]
    assert coverage["channels"][0]["interior_hole_fraction_error"] > 0


KINDS = {
    "stack": seiza.StackError,
    "unsupported": seiza.DrizzleUnsupportedError,
    "memory_budget": seiza.DrizzleMemoryBudgetError,
}


@pytest.mark.parametrize("refusal", FIXTURE["refusals"], ids=lambda refusal: refusal["name"])
def test_refusals(refusal, mono):
    # None of these reads a file.
    for path in mono.images + mono.sources:
        path.unlink()
    change = refusal["change"]
    frames, options = mono.frames(), {}
    if "mapping" in change:
        frames[change["mapping"]["frame"]]["mapping"][change["mapping"]["field"]] = change["mapping"]["value"]
    candidates = [(c["scale"], c["drop_shrink"]) for c in change.get("candidates", FIXTURE["candidates"])]
    options["regions"] = [
        (r["x"], r["y"], r["width"], r["height"]) for r in change.get("regions", FIXTURE["regions"])
    ]
    if "kernel" in change:
        options["kernel"] = change["kernel"]
    peak = mono.expected["memory"]["peak_bytes"]
    budget = change.get("memory_budget_bytes")
    if "memory_budget_bytes_below_peak" in change:
        budget = peak - change["memory_budget_bytes_below_peak"]
    for call in refusal["calls"]:
        with pytest.raises(seiza.StackError) as raised:
            if call == "evaluation":
                mono.evaluate(candidates, frames=frames, memory_budget_bytes=budget, **options)
            elif call == "estimate":
                seiza.estimate_drizzle_evaluation_memory(
                    frames, candidates, frame_weights=mono.set["frame_weights"], **options
                )
            else:
                seiza.analyze_drizzle_geometry(
                    frames, candidates, frame_weights=mono.set["frame_weights"],
                    fwhm_pixels=FIXTURE["fwhm_pixels"], memory_budget_bytes=budget, **options
                )
        assert raised.type is KINDS[refusal["kind"]]
        assert raised.value.args[0] == refusal["message"]
        if refusal["kind"] == "memory_budget":
            _, needed, allowed = raised.value.args
            assert allowed == budget and needed > allowed
            if call == "evaluation":
                assert needed == peak


def test_python_arguments_are_checked(mono):
    frames = mono.frames()
    with pytest.raises(ValueError, match="8 frames need as many images and sources, not 8 and 7"):
        seiza.evaluate_drizzle_candidates(mono.images, mono.sources[:7], frames, [(1, None)])
    frames[1]["layout"] = {"pattern": "RGBW"}
    with pytest.raises(ValueError, match="frame 1"):
        seiza.analyze_drizzle_geometry(frames)
    frames[1] = {"mapping": mono.mappings[1], "width": 96}
    with pytest.raises(ValueError, match="invalid frame 1.*height"):
        seiza.analyze_drizzle_geometry(frames)
    frames[1] = {"mapping": mono.mappings[1], "width": 96, "height": 80, "binning": 1}
    with pytest.raises(ValueError, match="invalid frame 1.*binning"):
        seiza.analyze_drizzle_geometry(frames)


def test_cancel(mono):
    with pytest.raises(seiza.StackError, match="cancel"):
        mono.evaluate(cancel=lambda: True)
    with pytest.raises(seiza.StackError, match="cancel"):
        seiza.analyze_drizzle_geometry(mono.frames(), CANDIDATES, cancel=lambda: True)

    def broken():
        raise LookupError("the caller's own")

    with pytest.raises(LookupError, match="the caller's own"):
        mono.evaluate(cancel=broken)
    with pytest.raises(LookupError, match="the caller's own"):
        seiza.analyze_drizzle_geometry(mono.frames(), CANDIDATES, cancel=broken)


def test_a_region_and_its_crop_write_their_part_of_the_wcs(mono, tmp_path):
    region = (20, 12, 24, 18)
    evaluation = mono.evaluate([(2, None)], regions=[region])
    assert evaluation.candidates[0]["monochrome_drop_shrink"] == seiza.DRIZZLE_MONOCHROME_DROP_SHRINK
    evaluation.result(0).write_fits(tmp_path / "region.fits")
    header = fits.getheader(tmp_path / "region.fits")
    assert header["CRPIX1"] == (48.5 - 0.5 - 20) * 2 + 0.5
    assert header["CRPIX2"] == (40.5 - 0.5 - 12) * 2 + 0.5
    for taken in (mono.images[0], mono.sources[3]):
        with pytest.raises(ValueError, match="must not refer"):
            evaluation.result(0).write_fits(taken)

    baseline = evaluation.baseline
    part = baseline.crop(*region)
    for plane in ("image", "variance", "coverage", "weight_sum", "rejected_samples"):
        whole = getattr(baseline, plane)
        np.testing.assert_array_equal(getattr(part, plane), whole[12:30, 20:44])
    assert part.accepted_frames == baseline.accepted_frames
    part.write_fits(tmp_path / "part.fits")
    header = fits.getheader(tmp_path / "part.fits")
    assert (header["CRPIX1"], header["CRPIX2"]) == (28.5, 28.5)
    with pytest.raises(seiza.StackError, match="crop region"):
        baseline.crop(90, 0, 24, 8)


def test_the_example_runs(tmp_path, capsys):
    path = pathlib.Path(__file__).parents[1] / "examples" / "drizzle_evaluation.py"
    runpy.run_path(str(path))["main"](tmp_path)
    printed = capsys.readouterr().out
    assert "6 settings over 2 regions read 12 registered frames and 12 sources once." in printed
    for name in ("stars-2x-0.85.fits", "stars-integration.fits"):
        assert (tmp_path / name).is_file()
