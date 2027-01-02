//! Numerical parity: each candidate against its single-setting run, and each
//! region against the crop of the whole frame.
//!
//! Every comparison is of `f32::to_bits`, image and weight, between two runs
//! in one process: the evaluation, and the single call it replaces. Nothing
//! here is held to a recorded value.

use crate::frames::{
    Field, Frames, RGGB, SHIFTS, Source, frames, layouts, mosaic, moved, rotated, shifted, warped,
};
use seiza_stacking::{
    BAYER_DROP_SHRINK, BatchStackOptions, BatchStackPass, BatchStackResult, DrizzleEvaluation,
    DrizzleEvaluationPlan, DrizzleOptions, DrizzleResult, DrizzleSource, DrizzleSourceFrame,
    LinearImage, MONOCHROME_DROP_SHRINK, NormalizationMap, NormalizationMode, ReferenceRegion,
    evaluate_drizzle_candidates, integrate_and_drizzle_registered_frames_banded,
};

/// Frames as an evaluation takes them: each source with its own layout and
/// mapping, beside its registered image.
pub(crate) struct Set {
    /// What the frames are, for a failure's message.
    pub name: String,
    /// Each calibrated source as its loader returns it.
    pub sources: Vec<DrizzleSource>,
    /// Each frame on the reference grid.
    pub registered: Vec<LinearImage>,
    /// The integration's options.
    pub stack: BatchStackOptions,
}

impl Set {
    /// `frames` under the integration options their field names.
    pub fn of(name: &str, frames: Frames) -> Self {
        Self {
            name: name.to_owned(),
            sources: (0..frames.count())
                .map(|index| frames.source(index))
                .collect(),
            stack: frames.stack(),
            registered: frames.registered,
        }
    }

    /// How many frames.
    pub fn count(&self) -> usize {
        self.sources.len()
    }

    /// The whole reference grid.
    pub fn whole(&self) -> ReferenceRegion {
        region(0, 0, self.registered[0].width, self.registered[0].height)
    }

    /// Each frame as a plan describes it.
    pub fn descriptions(&self) -> Vec<DrizzleSourceFrame<'_>> {
        self.sources
            .iter()
            .map(|source| DrizzleSourceFrame {
                mapping: &source.mapping,
                width: source.image.width,
                height: source.image.height,
                layout: source.layout,
            })
            .collect()
    }

    /// Every candidate over every region, in one evaluation.
    pub fn evaluate(
        &self,
        candidates: &[DrizzleOptions],
        regions: &[ReferenceRegion],
    ) -> DrizzleEvaluation {
        evaluate_drizzle_candidates(
            &DrizzleEvaluationPlan {
                frames: &self.descriptions(),
                candidates,
                regions,
                memory_budget_bytes: None,
            },
            &self.stack,
            |index| Ok(self.registered[index].clone()),
            |index| Ok(self.sources[index].clone()),
            |_, _, _| {},
        )
        .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    /// The integration and the drizzle the existing call makes for one
    /// candidate alone.
    pub fn single(&self, options: DrizzleOptions) -> (BatchStackResult, DrizzleResult) {
        integrate_and_drizzle_registered_frames_banded(
            self.count(),
            &self.stack,
            &options,
            |index| Ok(self.registered[index].clone()),
            |index| Ok(self.sources[index].clone()),
            |_, _, _| {},
        )
        .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }
}

pub(crate) fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
    ReferenceRegion {
        x,
        y,
        width,
        height,
    }
}

pub(crate) fn candidate(scale: u32, drop_shrink: Option<f32>) -> DrizzleOptions {
    DrizzleOptions { scale, drop_shrink }
}

/// The first experiment's candidates: square drops of 0.6, 0.85 and 1.0 at
/// the reference's scale and at twice it.
pub(crate) fn six() -> Vec<DrizzleOptions> {
    [1, 2]
        .into_iter()
        .flat_map(|scale| [0.6, 0.85, 1.0].map(|drop| candidate(scale, Some(drop))))
        .collect()
}

/// [`six`], and the default drop at three and four times the scale.
fn eight() -> Vec<DrizzleOptions> {
    let mut candidates = six();
    candidates.extend([candidate(3, None), candidate(4, None)]);
    candidates
}

pub(crate) fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Where two images first differ in a sample's bits, as (x, y, channel) and
/// the two values.
fn first_difference(actual: &LinearImage, expected: &LinearImage) -> Option<String> {
    let at = actual
        .data
        .iter()
        .zip(&expected.data)
        .position(|(actual, expected)| actual.to_bits() != expected.to_bits())?;
    let pixel = at / actual.channels;
    Some(format!(
        "at ({}, {}) channel {}: {:?} ({:#010x}), not {:?} ({:#010x})",
        pixel % actual.width,
        pixel / actual.width,
        at % actual.channels,
        actual.data[at],
        actual.data[at].to_bits(),
        expected.data[at],
        expected.data[at].to_bits(),
    ))
}

/// `actual` is the part of `whole` over `region` of the reference grid:
/// the shape, the samples no drop reached, and every bit of image and
/// weight.
pub(crate) fn assert_is_the_crop(
    actual: &DrizzleResult,
    whole: &DrizzleResult,
    region: ReferenceRegion,
    what: &str,
) {
    assert_eq!(actual.scale, whole.scale, "{what}: scale");
    let scale = whole.scale as usize;
    let window = ReferenceRegion {
        x: region.x * scale,
        y: region.y * scale,
        width: region.width * scale,
        height: region.height * scale,
    };
    let image = whole.image.crop(window).unwrap();
    let weight = whole.weight.crop(window).unwrap();
    for (name, actual, expected) in [
        ("image", &actual.image, &image),
        ("weight", &actual.weight, &weight),
    ] {
        assert_eq!(
            (actual.width, actual.height, actual.channels),
            (expected.width, expected.height, expected.channels),
            "{what}: the {name}'s shape"
        );
    }
    let missing = |image: &LinearImage| {
        image
            .data
            .iter()
            .map(|value| value.is_nan())
            .collect::<Vec<_>>()
    };
    assert!(
        missing(&actual.image) == missing(&image),
        "{what}: the samples without a value differ"
    );
    let unweighted = |weight: &LinearImage| {
        weight
            .data
            .iter()
            .map(|&weight| weight == 0.0)
            .collect::<Vec<_>>()
    };
    assert!(
        unweighted(&actual.weight) == unweighted(&weight),
        "{what}: the samples without weight differ"
    );
    // A sample has a value exactly where it has weight.
    assert!(
        missing(&actual.image) == unweighted(&actual.weight),
        "{what}: a sample's value and its weight disagree"
    );
    if let Some(difference) = first_difference(&actual.image, &image) {
        panic!("{what}: the image differs {difference}");
    }
    if let Some(difference) = first_difference(&actual.weight, &weight) {
        panic!("{what}: the weight differs {difference}");
    }
}

/// The evaluation's conventional integration is the single call's: image,
/// variance, coverage, rejections, weights and each frame's counts.
pub(crate) fn assert_same_baseline(
    actual: &BatchStackResult,
    expected: &BatchStackResult,
    what: &str,
) {
    let (stack, single) = (&actual.snapshot, &expected.snapshot);
    if let Some(difference) = first_difference(&stack.image, &single.image) {
        panic!("{what}: the baseline differs {difference}");
    }
    if let Some(difference) = first_difference(&stack.variance, &single.variance) {
        panic!("{what}: the baseline's variance differs {difference}");
    }
    assert!(stack.coverage == single.coverage, "{what}: coverage");
    assert!(
        stack.rejected_samples == single.rejected_samples,
        "{what}: rejected samples"
    );
    assert!(
        stack.weight_sum.as_deref().map(bits) == single.weight_sum.as_deref().map(bits),
        "{what}: weight sums"
    );
    assert_eq!(
        (stack.accepted_frames, stack.rejected_frames),
        (single.accepted_frames, single.rejected_frames),
        "{what}"
    );
    assert_eq!(actual.frames.len(), expected.frames.len(), "{what}");
    for (index, (actual, expected)) in actual.frames.iter().zip(&expected.frames).enumerate() {
        assert_eq!(
            (actual.finite_samples, actual.integrated_samples),
            (expected.finite_samples, expected.integrated_samples),
            "{what}: frame {index}"
        );
    }
}

/// One evaluation of `set` against a single call per candidate: the
/// baseline, each candidate's drop sizes, and each region's result against
/// the crop of that candidate's whole drizzle, in request order. `regions`
/// empty stands for the whole grid, as it does in a plan.
pub(crate) fn assert_matches_single_calls(
    set: &Set,
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
) -> DrizzleEvaluation {
    let evaluation = set.evaluate(candidates, regions);
    let expected_regions = if regions.is_empty() {
        vec![set.whole()]
    } else {
        regions.to_vec()
    };
    assert_eq!(evaluation.regions, expected_regions, "{}", set.name);
    assert_eq!(
        evaluation.candidates.len(),
        candidates.len(),
        "{}",
        set.name
    );
    let plain = set.sources.iter().any(|source| source.layout.is_none());
    let mosaics = set.sources.iter().any(|source| source.layout.is_some());
    for (index, options) in candidates.iter().enumerate() {
        let (baseline, whole) = set.single(*options);
        assert_same_baseline(&evaluation.baseline, &baseline, &set.name);
        let result = &evaluation.candidates[index];
        assert_eq!(result.options, *options, "{}: candidate {index}", set.name);
        assert_eq!(
            (result.monochrome_drop_shrink, result.bayer_drop_shrink),
            (
                plain.then(|| options.drop_shrink.unwrap_or(MONOCHROME_DROP_SHRINK)),
                mosaics.then(|| options.drop_shrink.unwrap_or(BAYER_DROP_SHRINK)),
            ),
            "{}: candidate {index}",
            set.name
        );
        assert_eq!(result.results.len(), expected_regions.len(), "{}", set.name);
        for (at, &region) in expected_regions.iter().enumerate() {
            let what = format!(
                "{}, candidate {index} ({}x, drop {:?}), region {at} {region:?}",
                set.name, options.scale, options.drop_shrink
            );
            assert_is_the_crop(&result.results[at], &whole, region, &what);
            assert!(
                std::ptr::eq(evaluation.result(index, at).unwrap(), &result.results[at]),
                "{what}"
            );
        }
    }
    evaluation
}

pub(crate) fn mono(width: usize, height: usize) -> Set {
    let field = Field::default().sized(width, height);
    Set::of("monochrome", frames(&field, shifted, |_| 1.0))
}

pub(crate) fn bayer(width: usize, height: usize) -> Set {
    let field = Field::of(Source::Bayer(RGGB)).sized(width, height);
    Set::of("mosaics", frames(&field, shifted, |_| 1.0))
}

pub(crate) fn warped_colour(width: usize, height: usize) -> Set {
    let field = Field::of(Source::Colour).sized(width, height);
    Set::of("warped colour", frames(&field, warped(&field), |_| 1.0))
}

/// Frames turned against one another, each brighter than the last and
/// normalized to the first, weighted apart.
fn rotated_weighted_normalized(width: usize, height: usize) -> Set {
    let field = Field {
        normalize: true,
        weights: Some(
            (0..SHIFTS.len())
                .map(|frame| vec![1.0 + 0.15 * frame as f32])
                .collect(),
        ),
        ..Field::default().sized(width, height)
    };
    let built = frames(&field, rotated(&field), |frame| 1.0 + 0.05 * frame as f32);
    assert!(
        built.mappings[1..]
            .iter()
            .all(|mapping| mapping.normalization() != built.mappings[0].normalization())
    );
    Set::of("rotated, weighted and normalized", built)
}

/// Mosaics registered a photosite at a time, turned against one another.
fn rotated_photosites(width: usize, height: usize) -> Set {
    let field = Field::of(Source::BayerPhotosites(layouts()[13])).sized(width, height);
    Set::of(
        "rotated mosaics registered by photosite",
        frames(&field, rotated(&field), |_| 1.0),
    )
}

/// A stack of colour frames and mosaics in turn, on one colour reference.
pub(crate) fn mixed(width: usize, height: usize) -> Set {
    let colour = frames(
        &Field::of(Source::Colour).sized(width, height),
        shifted,
        |_| 1.0,
    );
    let mosaics = frames(
        &Field::of(Source::Bayer(layouts()[6])).sized(width, height),
        shifted,
        |_| 1.0,
    );
    // A mosaic is registered from the colour frame it was cut from, so the
    // two sets share their registered frames and mappings.
    for index in 0..colour.count() {
        assert!(bits(&colour.registered[index].data) == bits(&mosaics.registered[index].data));
        assert_eq!(colour.mappings[index], mosaics.mappings[index]);
    }
    let sources = (0..colour.count())
        .map(|index| {
            if index % 2 == 0 {
                colour.source(index)
            } else {
                mosaics.source(index)
            }
        })
        .collect();
    Set {
        name: "colour frames and mosaics".to_owned(),
        sources,
        stack: colour.stack(),
        registered: colour.registered,
    }
}

/// Frames each brighter than the last, matched to the first by a grid of
/// gains and offsets.
fn locally_normalized(width: usize, height: usize) -> Set {
    let field = Field::default().sized(width, height);
    let built = frames(&field, shifted, |frame| 1.0 + 0.04 * frame as f32);
    let mut set = Set::of("locally normalized", built.clone());
    for index in 1..built.count() {
        let normalization = NormalizationMap::estimate(
            &built.registered[0],
            &built.registered[index],
            NormalizationMode::Local { tile_size: 32 },
        )
        .unwrap();
        let mapping = built.mappings[index]
            .with_normalization(normalization)
            .unwrap();
        assert_ne!(
            mapping.normalization(),
            built.mappings[index].normalization()
        );
        set.registered[index] = mapping
            .extract_region(&built.sources[index], field.whole())
            .unwrap();
        set.sources[index].mapping = mapping;
    }
    set
}

/// Monochrome frames with samples missing from their sources: a block of
/// one, a column of another and single pixels of a third.
fn with_missing_samples(width: usize, height: usize) -> Set {
    let field = Field::default().sized(width, height);
    let built = frames(&field, shifted, |_| 1.0);
    let mut set = Set::of("sources with missing samples", built.clone());
    let mut blank = |frame: usize, x: usize, y: usize| {
        set.sources[frame].image.data[y * width + x] = f32::NAN;
    };
    for y in 30..42 {
        for x in 50..64 {
            blank(1, x, y);
        }
    }
    for y in 0..height {
        blank(4, 66, y);
    }
    for at in 0..40 {
        blank(6, (at * 37) % width, (at * 53) % height);
    }
    for frame in [1, 4, 6] {
        set.registered[frame] = built.mappings[frame]
            .extract_region(&set.sources[frame].image, field.whole())
            .unwrap();
        assert!(
            set.registered[frame]
                .data
                .iter()
                .any(|value| value.is_nan())
        );
    }
    set
}

/// Every region the boundaries row asks for, on a `width` by `height`
/// reference of at least 130 by 100: odd origins, tile edges at every scale,
/// overlapping and equal regions, the trail of the fourth frame, and each
/// edge and corner of the reference.
fn boundary_regions(width: usize, height: usize) -> Vec<ReferenceRegion> {
    let mut regions = vec![
        // Odd origins.
        region(51, 29, 13, 17),
        region(1, 1, 7, 5),
        // Across output column 64 at twice the scale; across a tile corner.
        region(27, 3, 11, 9),
        region(30, 30, 40, 40),
        // Exactly one 64-pixel output tile at the reference's scale, at
        // twice and at four times it.
        region(64, 0, 64, 64),
        region(32, 32, 32, 32),
        region(16, 48, 16, 16),
        // Overlapping, and one of them again.
        region(4, 4, 24, 20),
        region(20, 10, 24, 20),
        region(4, 4, 24, 20),
        // The trail along source row 70 of the fourth frame, which lies
        // 1.2 rows higher on the reference: across it, and ending and
        // starting beside it.
        region(40, 64, 50, 10),
        region(40, 60, 50, 9),
        region(40, 69, 50, 8),
        // The reference's last half pixel.
        region(width - 5, height - 4, 5, 4),
        // Each edge and each corner.
        region(0, 40, 3, 30),
        region(60, 0, 30, 2),
        region(width - 2, 50, 2, 20),
        region(50, height - 3, 40, 3),
        region(0, 0, 1, 1),
        region(width - 1, 0, 1, 1),
        region(0, height - 1, 1, 1),
        region(width - 1, height - 1, 1, 1),
        // The whole grid, among the others.
        region(0, 0, width, height),
    ];
    // One reference pixel on either side of the first tile edge at each
    // scale, along each axis: output pixel 64 is reference pixel 64, 32,
    // 21 1/3 and 16.
    for edge in [64, 32, 21, 16] {
        regions.extend([
            region(edge - 1, edge + 3, 1, 1),
            region(edge, edge + 3, 1, 1),
            region(edge + 5, edge - 1, 1, 1),
            region(edge + 5, edge, 1, 1),
            region(edge - 1, edge - 1, 2, 2),
        ]);
    }
    // The reference pixel the tile edge at three times the scale cuts.
    regions.push(region(21, 21, 1, 1));
    regions.push(region(22, 42, 1, 1));
    regions
}

/// The field a test's frames share, by the region of the conventional
/// integration it names: the brightest star, the flattest sky, and the edge
/// fewest frames reach.
struct Landmarks {
    stars: ReferenceRegion,
    sky: ReferenceRegion,
    edge: ReferenceRegion,
}

fn landmarks(set: &Set) -> Landmarks {
    const SIDE: usize = 24;
    let (baseline, _) = set.single(candidate(1, Some(1.0)));
    let image = &baseline.snapshot.image;
    let (width, height, channels) = (image.width, image.height, image.channels);
    let value = |x: usize, y: usize| image.data[(y * width + x) * channels];
    let spread = |region: ReferenceRegion| {
        let values = (region.y..region.y + region.height)
            .flat_map(|y| (region.x..region.x + region.width).map(move |x| (x, y)))
            .map(|(x, y)| value(x, y))
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        values.iter().copied().fold(f32::MIN, f32::max)
            - values.iter().copied().fold(f32::MAX, f32::min)
    };
    // Blocks away from the edges, on odd origins.
    let blocks = (0..(height - 32) / 8)
        .flat_map(|row| (0..(width - 32) / 8).map(move |column| (column, row)))
        .map(|(column, row)| region(9 + column * 8, 9 + row * 8, SIDE, SIDE))
        .filter(|block| block.x + SIDE + 8 < width && block.y + SIDE + 8 < height)
        .collect::<Vec<_>>();
    let by_spread =
        |a: &&ReferenceRegion, b: &&ReferenceRegion| spread(**a).total_cmp(&spread(**b));
    let stars = **blocks.iter().max_by(by_spread).as_ref().unwrap();
    let sky = **blocks.iter().min_by(by_spread).as_ref().unwrap();
    assert!(spread(stars) > 300.0, "{}", spread(stars));
    assert!(spread(sky) < 30.0, "{}", spread(sky));

    // The bottom rows, which the frames dithered upwards do not reach.
    let edge = region(90, height - 3, 64, 3);
    let coverage = (edge.y..edge.y + edge.height)
        .flat_map(|y| (edge.x..edge.x + edge.width).map(move |x| (x, y)))
        .map(|(x, y)| baseline.snapshot.coverage[(y * width + x) * channels])
        .collect::<Vec<_>>();
    let frames = set.count() as u32;
    assert!(coverage.iter().all(|&count| count < frames), "{coverage:?}");
    assert!(coverage.iter().any(|&count| count <= frames / 2));
    Landmarks { stars, sky, edge }
}

/// The brief's first experiment: a monochrome and a Bayer fixture with known
/// shifts, six square-drop candidates, over the whole field and regions of
/// stars, of blank sky and of a poorly covered edge, each against the
/// existing single-candidate call.
#[test]
fn the_first_experiment_matches_the_single_candidate_path() {
    for set in [mono(192, 160), bayer(192, 160)] {
        let Landmarks { stars, sky, edge } = landmarks(&set);
        let regions = [set.whole(), stars, sky, edge];
        let evaluation = assert_matches_single_calls(&set, &six(), &regions);

        // The edge is poorly covered in the drizzles too: each candidate
        // has less weight there than on the sky every frame reaches.
        let weight = |result: &DrizzleResult| {
            result.weight.data.iter().sum::<f32>() / result.weight.data.len() as f32
        };
        for candidate in 0..6 {
            let (edge, sky) = (
                weight(evaluation.result(candidate, 3).unwrap()),
                weight(evaluation.result(candidate, 2).unwrap()),
            );
            assert!(edge < 0.75 * sky, "{}: {edge} against {sky}", set.name);
        }
        // The stars are in their region and not in the sky's.
        let peak = |result: &DrizzleResult| {
            let values = result.image.data.iter().filter(|value| value.is_finite());
            values.copied().fold(f32::MIN, f32::max)
        };
        let (star_peak, sky_peak) = (
            peak(evaluation.result(2, 1).unwrap()),
            peak(evaluation.result(2, 2).unwrap()),
        );
        assert!(star_peak > sky_peak + 300.0, "{star_peak} {sky_peak}");

        // A drizzle at the reference's scale is a candidate of its own, not
        // the conventional integration again.
        let unit = evaluation.result(2, 0).unwrap();
        let baseline = &evaluation.baseline.snapshot.image;
        assert_eq!(evaluation.candidates[2].options, candidate(1, Some(1.0)));
        assert!(unit.image.dimensions_match(baseline));
        assert!(
            bits(&unit.image.data) != bits(&baseline.data),
            "{}",
            set.name
        );
    }
}

/// One integration and one read of each source serve six candidates over
/// four regions.
#[test]
fn six_candidates_and_four_regions_load_each_frame_once() {
    for set in [mono(192, 160), bayer(192, 160)] {
        let scratch = tempfile::tempdir().unwrap();
        // In a named scratch directory the integration runs in bands or
        // fails: it cannot fall back to reading whole frames on every pass.
        let stack = BatchStackOptions {
            scratch_directory: Some(scratch.path().to_path_buf()),
            ..set.stack.clone()
        };
        let regions = [
            set.whole(),
            region(20, 24, 40, 40),
            region(100, 90, 32, 24),
            region(40, 0, 48, 5),
        ];
        let (mut registered, mut sources, mut estimates) = (Vec::new(), Vec::new(), 0);
        let evaluation = evaluate_drizzle_candidates(
            &DrizzleEvaluationPlan {
                frames: &set.descriptions(),
                candidates: &six(),
                regions: &regions,
                memory_budget_bytes: None,
            },
            &stack,
            |index| {
                registered.push(index);
                Ok(set.registered[index].clone())
            },
            |index| {
                sources.push(index);
                Ok(set.sources[index].clone())
            },
            |pass, _, total| {
                assert_eq!(total, 8);
                estimates += usize::from(pass == BatchStackPass::Estimate);
            },
        )
        .unwrap();
        let every = (0..set.count()).collect::<Vec<_>>();
        assert_eq!(registered, every, "{}", set.name);
        assert_eq!(sources, every, "{}", set.name);
        assert_eq!(estimates, set.count(), "{}", set.name);
        let report = evaluation.report;
        assert_eq!((report.registered_loads, report.source_loads), (8, 8));
        assert!(report.integration_bands.is_some_and(|bands| bands >= 1));
        assert_eq!(evaluation.candidates.len(), 6);
        assert!(
            evaluation
                .candidates
                .iter()
                .all(|candidate| candidate.results.len() == 4)
        );
        assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    }
}

/// What the evaluation replaces: the existing call once per candidate reads
/// every registered frame and every source once per candidate.
#[test]
fn a_loop_over_the_single_call_loads_six_times_as_often() {
    let set = mono(192, 160);
    let scratch = tempfile::tempdir().unwrap();
    let stack = BatchStackOptions {
        scratch_directory: Some(scratch.path().to_path_buf()),
        ..set.stack.clone()
    };
    let (mut registered, mut sources) = (vec![0; set.count()], vec![0; set.count()]);
    for options in six() {
        integrate_and_drizzle_registered_frames_banded(
            set.count(),
            &stack,
            &options,
            |index| {
                registered[index] += 1;
                Ok(set.registered[index].clone())
            },
            |index| {
                sources[index] += 1;
                Ok(set.sources[index].clone())
            },
            |_, _, _| {},
        )
        .unwrap();
    }
    assert_eq!(registered, [6; 8]);
    assert_eq!(sources, [6; 8]);
    assert_eq!(registered.iter().sum::<usize>(), 6 * set.count());
}

/// Each candidate of one evaluation over the whole grid is the single
/// call's result for that candidate alone, and the baseline is its
/// integration, for every kind of stack.
#[test]
fn every_candidate_is_its_single_setting_run() {
    let sets = [
        mono(192, 160),
        bayer(192, 160),
        warped_colour(192, 160),
        rotated_weighted_normalized(192, 160),
        Set::of("two mosaic panels", mosaic()),
        mixed(192, 160),
        locally_normalized(192, 160),
        rotated_photosites(128, 96),
    ];
    for set in &sets {
        let evaluation = assert_matches_single_calls(set, &eight(), &[]);
        // Each result is on its own grid.
        let whole = set.whole();
        for candidate in &evaluation.candidates {
            let scale = candidate.options.scale as usize;
            let image = &candidate.results[0].image;
            assert_eq!(
                (image.width, image.height),
                (whole.width * scale, whole.height * scale),
                "{}",
                set.name
            );
        }
    }
}

/// Each region's result is the crop of the candidate's whole drizzle, for
/// every kind of stack and every boundary a region can lie on.
#[test]
fn every_region_is_the_crop_of_the_whole_frame() {
    let (width, height) = (160, 120);
    let sets = [
        mono(width, height),
        bayer(width, height),
        warped_colour(width, height),
        rotated_weighted_normalized(width, height),
        mixed(width, height),
        locally_normalized(width, height),
        rotated_photosites(width, height),
        with_missing_samples(width, height),
    ];
    let regions = boundary_regions(width, height);
    for set in &sets {
        let evaluation = assert_matches_single_calls(set, &eight(), &regions);
        // The trail was rejected beside the regions that end and start at
        // it, so the fates they read were not all alike.
        let rejected = evaluation
            .baseline
            .snapshot
            .crop(region(40, 66, 50, 5))
            .unwrap()
            .rejected_samples
            .iter()
            .filter(|&&count| count > 0)
            .count();
        assert!(rejected >= 20, "{}: {rejected}", set.name);
    }
}

/// Regions across the seam of two mosaic panels, whose backgrounds the
/// integration matched, are the crops of the whole canvas's drizzle.
#[test]
fn regions_across_a_mosaic_seam_match_the_crop() {
    let set = Set::of("two mosaic panels", mosaic());
    assert!(set.stack.mosaic_panels.is_some());
    // The panels overlap in columns 48 to 79; the first has half its depth
    // from column 72.
    let regions = [
        region(40, 10, 48, 30),
        region(47, 0, 2, 64),
        region(72, 20, 16, 16),
        region(79, 5, 3, 9),
        region(0, 0, 48, 64),
        region(80, 31, 48, 33),
        region(0, 0, 128, 64),
    ];
    let mut candidates = six();
    candidates.extend([candidate(3, None), candidate(4, None)]);
    let evaluation = assert_matches_single_calls(&set, &candidates, &regions);
    // The seam is inside the first region: both panels' frames are in it.
    let coverage = evaluation
        .baseline
        .snapshot
        .crop(regions[0])
        .unwrap()
        .coverage;
    assert!(coverage.iter().any(|&count| count > 4));
    assert!(coverage.iter().any(|&count| count <= 4));

    // So they are with a gradient taken out of each panel and the frames
    // weighted, both of which reach the drizzle from the integration.
    let mut corrected = Set::of("two weighted panels less a gradient", mosaic());
    corrected.stack.correct_mosaic_gradient = true;
    corrected.stack.frame_weights = Some(
        (0..corrected.count())
            .map(|frame| vec![1.0 + 0.25 * frame as f32])
            .collect(),
    );
    let weighted = assert_matches_single_calls(&corrected, &candidates[4..], &regions);
    assert!(
        bits(&weighted.result(0, 0).unwrap().weight.data)
            != bits(&evaluation.result(4, 0).unwrap().weight.data)
    );

    // Without the panels named, the same frames integrate and drizzle
    // otherwise: the match across the seam reached the results above.
    let unmatched = Set {
        name: "two unmatched panels".to_owned(),
        sources: set.sources.clone(),
        registered: set.registered.clone(),
        stack: BatchStackOptions::default(),
    };
    let other = unmatched.evaluate(&candidates[..1], &regions[..1]);
    assert!(
        bits(&other.result(0, 0).unwrap().image.data)
            != bits(&evaluation.result(0, 0).unwrap().image.data)
    );
}

/// A mosaic's photosites keep their colours in a region, whatever the
/// pattern, wherever it starts and whether the region starts on an odd or
/// an even pixel.
#[test]
fn every_bayer_layout_keeps_its_photosites_in_a_region() {
    let (width, height) = (96, 80);
    let regions = [
        region(11, 7, 20, 15),
        region(12, 8, 21, 14),
        region(11, 8, 1, 1),
        region(12, 7, 2, 3),
        region(0, 0, 5, 5),
        region(width - 7, height - 7, 7, 7),
        region(31, 30, 3, 4),
    ];
    let candidates = [
        candidate(1, None),
        candidate(2, Some(0.7)),
        candidate(3, None),
        candidate(4, Some(0.5)),
    ];
    for layout in layouts() {
        let field = Field::of(Source::Bayer(layout)).sized(width, height);
        let set = Set::of(&format!("{layout:?}"), frames(&field, shifted, |_| 1.0));
        let evaluation = assert_matches_single_calls(&set, &candidates, &regions);
        // At four times the scale with half-size drops a colour's
        // photosites leave holes, and they fall where the whole drizzle's
        // do.
        let fine = evaluation.result(3, 0).unwrap();
        assert!(fine.image.data.iter().any(|value| value.is_nan()));
        assert!(fine.image.data.iter().any(|value| value.is_finite()));
    }
    // Registered a photosite at a time, a registered pixel's fate is its
    // nearest photosite's: on the frame's edge too.
    for layout in [layouts()[0], layouts()[7], layouts()[9], layouts()[14]] {
        let field = Field::of(Source::BayerPhotosites(layout)).sized(width, height);
        let set = Set::of(
            &format!("by photosite, {layout:?}"),
            frames(&field, shifted, |_| 1.0),
        );
        assert_matches_single_calls(&set, &candidates[..3], &regions);
    }
}

/// Frames that miss a region, a region no frame reaches, and regions across
/// the limit of the frames' reach.
#[test]
fn regions_the_frames_miss_hold_what_the_whole_drizzle_holds() {
    // 100 by 90 sources on a 160 by 120 reference: half the frames on its
    // left, half further right, none past column 139 or row 99.
    let field = Field {
        width: 160,
        height: 120,
        source_width: 100,
        source_height: 90,
        trail: Some((2, 41)),
        ..Field::default()
    };
    let offsets = [
        (0.0, 0.0),
        (38.5, 8.25),
        (1.75, 3.5),
        (36.25, 6.0),
        (3.5, 9.75),
        (39.75, 2.5),
        (2.25, 7.0),
        (37.0, 4.25),
    ];
    let set = Set::of(
        "frames that reach part of the grid",
        frames(&field, moved(&offsets), |_| 1.0),
    );
    let regions = [
        // Reached by the left frames alone, and by the right alone.
        region(4, 12, 28, 40),
        region(110, 12, 28, 40),
        // By every frame.
        region(50, 20, 30, 30),
        // By none.
        region(142, 10, 16, 50),
        region(20, 102, 60, 16),
        // Across each limit.
        region(130, 80, 30, 40),
        region(0, 0, 50, 12),
        region(90, 0, 70, 120),
        region(0, 0, 160, 120),
    ];
    let candidates = [
        candidate(1, Some(1.0)),
        candidate(2, Some(0.6)),
        candidate(2, None),
        candidate(3, Some(0.85)),
        candidate(4, None),
    ];
    let evaluation = assert_matches_single_calls(&set, &candidates, &regions);
    let coverage = |at: usize| {
        evaluation
            .baseline
            .snapshot
            .crop(regions[at])
            .unwrap()
            .coverage
    };
    assert!(coverage(0).iter().all(|&count| count <= 4));
    assert!(coverage(1).iter().all(|&count| count <= 4));
    assert!(coverage(2).iter().all(|&count| count >= 7));
    assert!(
        coverage(3)
            .iter()
            .chain(&coverage(4))
            .all(|&count| count == 0)
    );
    for candidate in 0..candidates.len() {
        for unreached in [3, 4] {
            let result = evaluation.result(candidate, unreached).unwrap();
            assert!(result.image.data.iter().all(|value| value.is_nan()));
            assert!(result.weight.data.iter().all(|&weight| weight == 0.0));
        }
        for reached in [0, 1, 2] {
            let result = evaluation.result(candidate, reached).unwrap();
            assert!(result.weight.data.iter().any(|&weight| weight > 0.0));
        }
        let across = evaluation.result(candidate, 5).unwrap();
        assert!(across.image.data.iter().any(|value| value.is_nan()));
        assert!(across.image.data.iter().any(|value| value.is_finite()));
    }
}

/// Candidates come back in the order they were asked for, whatever that
/// order, equal candidates and equal regions each with their own equal
/// result, and the order changes no sample.
#[test]
fn candidates_and_regions_come_back_in_request_order() {
    for set in [mono(128, 96), mixed(128, 96)] {
        let candidates = [
            candidate(3, None),
            candidate(1, Some(0.85)),
            candidate(2, Some(0.6)),
            candidate(2, None),
            candidate(1, Some(0.85)),
            candidate(4, Some(1.0)),
            candidate(2, Some(0.6)),
            candidate(1, Some(0.6)),
            candidate(2, Some(1.0)),
        ];
        let regions = [
            region(30, 20, 40, 30),
            region(0, 0, 128, 96),
            region(50, 30, 40, 30),
            region(30, 20, 40, 30),
            region(63, 63, 2, 2),
        ];
        let evaluation = assert_matches_single_calls(&set, &candidates, &regions);
        let same = |a: &DrizzleResult, b: &DrizzleResult| {
            a.scale == b.scale
                && bits(&a.image.data) == bits(&b.image.data)
                && bits(&a.weight.data) == bits(&b.weight.data)
        };
        // Equal candidates, and equal regions.
        for region in 0..regions.len() {
            for (first, again) in [(1, 4), (2, 6)] {
                assert!(same(
                    evaluation.result(first, region).unwrap(),
                    evaluation.result(again, region).unwrap()
                ));
            }
        }
        for candidate in 0..candidates.len() {
            assert!(same(
                evaluation.result(candidate, 0).unwrap(),
                evaluation.result(candidate, 3).unwrap()
            ));
        }

        // Asked for the other way round, each result is the same.
        let backwards = candidates.iter().rev().copied().collect::<Vec<_>>();
        let turned = regions.iter().rev().copied().collect::<Vec<_>>();
        let reversed = set.evaluate(&backwards, &turned);
        assert_eq!(reversed.regions, turned);
        for candidate in 0..candidates.len() {
            let mirrored = candidates.len() - 1 - candidate;
            assert_eq!(reversed.candidates[mirrored].options, candidates[candidate]);
            for region in 0..regions.len() {
                assert!(
                    same(
                        evaluation.result(candidate, region).unwrap(),
                        reversed
                            .result(mirrored, regions.len() - 1 - region)
                            .unwrap()
                    ),
                    "{}: candidate {candidate}, region {region}",
                    set.name
                );
            }
        }
        // A candidate alone gives what it gives among the others.
        let alone = set.evaluate(&candidates[5..6], &regions[2..3]);
        assert!(same(
            alone.result(0, 0).unwrap(),
            evaluation.result(5, 2).unwrap()
        ));
    }
}

/// A drop centred outside a region still lands in it. Every frame lies three
/// quarters of a pixel right of and below the reference, so that with drops
/// the size of a pixel each output pixel takes one pixel's worth of drops
/// from a frame, most of it from drops whose centres lie beyond the region.
#[test]
fn a_drop_centred_outside_a_region_lands_in_it() {
    let field = Field {
        trail: None,
        ..Field::default().sized(96, 80)
    };
    let mut set = Set::of(
        "frames three quarters of a pixel off the reference",
        frames(&field, moved(&[(0.75, 0.75)]), |_| 1.0),
    );
    // Nothing is rejected, so every drop that reaches a pixel weighs in it.
    set.stack.minimum_sigma = 1.0e6;
    let count = set.count() as f32;
    let one = region(40, 37, 1, 1);
    let candidates = [candidate(1, Some(1.0)), candidate(2, Some(1.0))];
    let evaluation = assert_matches_single_calls(&set, &candidates, &[one]);
    assert_eq!(
        evaluation.baseline.snapshot.rejected_samples,
        vec![0; 96 * 80]
    );

    // At the reference's scale the region is one output pixel. The drop
    // centred a quarter of a pixel inside it covers nine sixteenths of it;
    // the three centred outside it cover the rest.
    let weight = &evaluation.result(0, 0).unwrap().weight;
    assert_eq!((weight.width, weight.height), (1, 1));
    assert!((weight.data[0] - count).abs() < 1e-3 * count, "{weight:?}");
    assert!(weight.data[0] > 0.5625 * count + 0.4 * count);

    // At twice the scale a drop is two output pixels wide and centred on
    // every other one. One is centred in the region, on its first output
    // pixel, and gives the last a quarter of what the pixel holds: the
    // other three quarters are of drops centred outside the region.
    let weight = &evaluation.result(1, 0).unwrap().weight;
    assert_eq!((weight.width, weight.height), (2, 2));
    for (at, &value) in weight.data.iter().enumerate() {
        assert!((value - count).abs() < 1e-3 * count, "{at}: {weight:?}");
    }
    assert!(weight.data[3] > 0.25 * count + 0.7 * count);
}

/// Bands of a few rows, which hold one or two sources at a time rather than
/// four, change no result.
#[test]
fn sources_taken_one_or_two_at_a_time_match_the_single_call() {
    for mut set in [bayer(96, 80), mixed(96, 80)] {
        // Two mosaics fit half of this, and one colour frame does.
        set.stack.band_memory_bytes = 2 * 2 * 96 * 80 * 4;
        let scratch = tempfile::tempdir().unwrap();
        set.stack.scratch_directory = Some(scratch.path().to_path_buf());
        let evaluation = assert_matches_single_calls(
            &set,
            &six(),
            &[region(0, 0, 96, 80), region(31, 7, 33, 41)],
        );
        assert!(evaluation.report.integration_bands.unwrap() > 1);
    }
}

/// The smallest stacks and drops an evaluation takes are the single call's
/// too: one frame, a frame without a sample, a grid of 16 pixels a side, and
/// a drop that all but vanishes.
#[test]
fn the_least_an_evaluation_takes_matches_the_single_call() {
    let drops = [
        candidate(1, Some(1.0e-3)),
        candidate(3, Some(1.0e-3)),
        candidate(4, Some(1.0)),
    ];
    let mut one = mono(40, 30);
    one.name = "one frame".to_owned();
    one.sources.truncate(1);
    one.registered.truncate(1);
    assert_matches_single_calls(&one, &drops, &[region(0, 0, 40, 30), region(39, 29, 1, 1)]);

    let mut blank = mono(40, 30);
    blank.name = "a frame without a sample".to_owned();
    blank.sources[2].image.data.fill(f32::NAN);
    blank.registered[2].data.fill(f32::NAN);
    assert_matches_single_calls(&blank, &drops, &[region(3, 5, 20, 20)]);

    assert_matches_single_calls(&mono(16, 16), &drops, &[]);
    assert_matches_single_calls(&bayer(16, 16), &drops, &[region(15, 0, 1, 16)]);
}

/// The progress an evaluation reports is the progress the single call
/// reports for the same frames, event for event, however many candidates
/// and regions it drizzles.
#[test]
fn progress_is_the_single_call_s() {
    for set in [mono(96, 80), bayer(96, 80)] {
        let scratch = tempfile::tempdir().unwrap();
        for band_memory_bytes in [1 << 30, 64 * 1024] {
            let stack = BatchStackOptions {
                scratch_directory: Some(scratch.path().to_path_buf()),
                band_memory_bytes,
                ..set.stack.clone()
            };
            let mut single = Vec::new();
            integrate_and_drizzle_registered_frames_banded(
                set.count(),
                &stack,
                &candidate(2, Some(0.6)),
                |index| Ok(set.registered[index].clone()),
                |index| Ok(set.sources[index].clone()),
                |pass, index, total| single.push((pass, index, total)),
            )
            .unwrap();
            let mut heard = Vec::new();
            let evaluation = evaluate_drizzle_candidates(
                &DrizzleEvaluationPlan {
                    frames: &set.descriptions(),
                    candidates: &six(),
                    regions: &[region(20, 24, 40, 40), region(3, 50, 32, 24)],
                    memory_budget_bytes: None,
                },
                &stack,
                |index| Ok(set.registered[index].clone()),
                |index| Ok(set.sources[index].clone()),
                |pass, index, total| heard.push((pass, index, total)),
            )
            .unwrap();
            assert_eq!(heard, single, "{}, {band_memory_bytes}", set.name);
            // Every frame is estimated once, in order. The integration's
            // bands report the first frames as integrated and the sources
            // report from the first frame again, as the single call does: a
            // frame's index can come more than once, and each comes.
            let of = |pass: BatchStackPass| {
                heard
                    .iter()
                    .filter(|event| event.0 == pass)
                    .map(|event| event.1)
                    .collect::<Vec<_>>()
            };
            let every = (0..set.count()).collect::<Vec<_>>();
            assert_eq!(of(BatchStackPass::Estimate), every, "{}", set.name);
            let mut integrated = of(BatchStackPass::Integrate);
            assert!(integrated.len() > set.count(), "{integrated:?}");
            assert_eq!(integrated.last(), Some(&(set.count() - 1)));
            integrated.sort_unstable();
            integrated.dedup();
            assert_eq!(integrated, every, "{}", set.name);
            assert!(heard.iter().all(|event| event.2 == set.count()));
            assert!(evaluation.report.integration_bands.is_some());
        }
        assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    }
}
