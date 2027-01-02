//! The fixture the Rust, C and Python tests share.
//!
//! `tests/fixtures/drizzle_evaluation/fixture.json` holds formulas, not
//! pixels: each binding's test builds the same frames from it, runs its
//! binding on them and holds the answers to the file's `expected` values.
//! The file's own `notes` say what every number is.
//!
//! The test here builds each frame twice, in the `f32` steps the notes give
//! and in whole quarters, so the formula is known to be exact in `f32`. It
//! then proves the core right for these frames by a route that needs no
//! recorded value, every time it runs: each candidate's whole-grid result
//! against the single call for that candidate alone, and each region against
//! the crop of that, by bits. Only then are the summaries held to the file,
//! or written to it under `SEIZA_UPDATE_FIXTURE`.

use crate::frames::channel_at;
use seiza_fits::BayerPattern;
use seiza_stacking::{
    BatchStackOptions, BatchStackResult, BayerLayout, DrizzleChannelCoverage, DrizzleChannelPhases,
    DrizzleEvaluation, DrizzleEvaluationPlan, DrizzleGeometry, DrizzleGeometryOptions,
    DrizzleKernel, DrizzleOptions, DrizzleResult, DrizzleSource, DrizzleSourceFrame, Error,
    GpuOptions, Interpolation, LinearImage, MasterRejectionOptions, NormalizationMap,
    ReferenceRegion, RegisteredFrameMapping, SimilarityTransform, analyze_drizzle_geometry,
    estimate_drizzle_evaluation_memory, evaluate_drizzle_candidates,
    integrate_and_drizzle_registered_frames_banded,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The fixture, beside this crate's manifest.
const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/drizzle_evaluation/fixture.json"
);

/// Set to write the file's recorded parts instead of holding to them.
const UPDATE: &str = "SEIZA_UPDATE_FIXTURE";

/// The widest line the file is written with, where a value can be broken.
const LINE: usize = 100;

/// The modulus of a checksum's ramp: a prime, so no row or channel count
/// divides it.
const RAMP: usize = 251;

/// The whole file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema_version: u32,
    notes: Notes,
    /// How far a recorded number with a fraction part may be from a
    /// binding's, relative to the larger of the two.
    relative_tolerance: f64,
    frame: Formula,
    candidates: Vec<Candidate>,
    regions: Vec<NamedRegion>,
    integration: Integration,
    /// Each frame's stellar FWHM in its own source pixels.
    fwhm_pixels: Vec<Option<f64>>,
    sets: Sets,
    refusals: Vec<Refusal>,
}

impl Fixture {
    /// The candidates, as a plan takes them.
    fn options(&self) -> Vec<DrizzleOptions> {
        self.candidates
            .iter()
            .map(|candidate| candidate.options())
            .collect()
    }

    /// The regions, as a plan takes them.
    fn rectangles(&self) -> Vec<ReferenceRegion> {
        self.regions.iter().map(NamedRegion::region).collect()
    }
}

/// What the file says of itself, a list of lines under each heading.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Notes {
    purpose: Vec<String>,
    conventions: Vec<String>,
    sources: Vec<String>,
    registered: Vec<String>,
    numpy: Vec<String>,
    checksums: Vec<String>,
    mappings: Vec<String>,
    requests: Vec<String>,
    expected_evaluation: Vec<String>,
    expected_memory: Vec<String>,
    expected_geometry: Vec<String>,
    refusals: Vec<String>,
    comparison: Vec<String>,
    recording: Vec<String>,
}

/// The constants every frame's pixels are made from.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Formula {
    width: usize,
    height: usize,
    sky: u32,
    pattern: Pattern,
    colour_step: u32,
    star_half_width: u32,
    stars: Vec<Star>,
    trail: Trail,
    /// Each frame's source-to-reference translation, `[dx, dy]`.
    translations: Vec<[f64; 2]>,
}

/// The coefficients of the sky's repeating pattern.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pattern {
    x: u32,
    y: u32,
    frame: u32,
    modulus: u32,
}

/// A star at a position on the sky, which is the reference grid.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Star {
    x: f64,
    y: f64,
    amplitude: u32,
}

/// A bright trail along one source row of one frame.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trail {
    frame: usize,
    row: usize,
    value: u32,
}

/// A drizzle candidate, as [`DrizzleOptions`] spells it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    scale: u32,
    drop_shrink: Option<f32>,
}

impl Candidate {
    fn options(self) -> DrizzleOptions {
        DrizzleOptions {
            scale: self.scale,
            drop_shrink: self.drop_shrink,
        }
    }
}

/// A region of the reference grid, and the name results are recorded under.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedRegion {
    name: String,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl NamedRegion {
    fn region(&self) -> ReferenceRegion {
        ReferenceRegion {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }
}

/// The integration's rejection thresholds.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Integration {
    sigma_low: f32,
    sigma_high: f32,
}

/// The two sets of frames.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sets {
    mono: Set,
    bayer: Set,
}

/// One set: what its sources are, and what the core makes of them.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Set {
    reference_channels: usize,
    layout: Option<Layout>,
    /// Each frame's weight per reference channel.
    frame_weights: Vec<Vec<f32>>,
    /// Recorded: each frame's mapping and the checksums of its images.
    frames: Vec<FrameRecord>,
    /// Recorded: the core's answers.
    expected: Option<Expected>,
}

/// A mosaic's colour filter array, as a binding's frame description spells it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    pattern: String,
    x_offset: usize,
    y_offset: usize,
}

impl Layout {
    fn layout(&self) -> BayerLayout {
        BayerLayout {
            pattern: self.pattern.parse::<BayerPattern>().unwrap(),
            x_offset: self.x_offset,
            y_offset: self.y_offset,
        }
    }
}

/// One frame's mapping as the core serializes it, and its images' checksums.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameRecord {
    mapping: RegisteredFrameMapping,
    source: Checks,
    registered: Checks,
}

/// What a generated image must come to before it is used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checks {
    /// Four times the sum of the finite samples.
    sum_times_4: i64,
    /// Four times the sum of each finite sample times one more than its
    /// index modulo [`RAMP`].
    ramp_sum_times_4: i64,
    nan_samples: usize,
}

impl Checks {
    fn of(image: &LinearImage) -> Self {
        let mut checks = Self {
            sum_times_4: 0,
            ramp_sum_times_4: 0,
            nan_samples: 0,
        };
        for (index, &value) in image.data.iter().enumerate() {
            if value.is_nan() {
                checks.nan_samples += 1;
                continue;
            }
            let quarters = f64::from(value) * 4.0;
            assert_eq!(quarters.fract(), 0.0, "sample {index} is {value}");
            checks.sum_times_4 += quarters as i64;
            checks.ramp_sum_times_4 += quarters as i64 * (1 + index % RAMP) as i64;
        }
        checks
    }
}

/// What the core makes of one set.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    baseline: BaselineSummary,
    report: ReportSummary,
    candidates: Vec<CandidateSummary>,
    memory: Memory,
    memory_with_scratch_directory: Memory,
    geometry: GeometrySummary,
}

/// The conventional integration every result followed.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BaselineSummary {
    width: usize,
    height: usize,
    channels: usize,
    nan_samples: usize,
    image_sum: f64,
    /// The coverage plane's sum.
    accepted_samples: u64,
    /// The rejected-samples plane's sum.
    rejected_samples: u64,
    frames: Vec<FrameSamples>,
}

/// What rejection did with one frame.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameSamples {
    finite_samples: usize,
    integrated_samples: usize,
}

/// The counts of an evaluation's report; its times are not recorded.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReportSummary {
    registered_loads: u64,
    source_loads: u64,
    integration_bands: Option<usize>,
}

/// One candidate as it ran, and a summary of its result over each region.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidateSummary {
    options: Candidate,
    monochrome_drop_shrink: Option<f32>,
    bayer_drop_shrink: Option<f32>,
    results: Vec<ResultSummary>,
}

/// One result: its shape, what it leaves uncovered and what it adds up to.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultSummary {
    region: String,
    scale: u32,
    width: usize,
    height: usize,
    channels: usize,
    /// NaN samples of the image, which are the weight's zeros.
    nan_samples: usize,
    weight_sum: f64,
    image_sum: f64,
}

impl ResultSummary {
    fn of(region: &str, result: &DrizzleResult) -> Self {
        let (image, weight) = (&result.image, &result.weight);
        assert!(image.dimensions_match(weight), "{region}");
        for (index, (value, weight)) in image.data.iter().zip(&weight.data).enumerate() {
            assert_eq!(
                value.is_nan(),
                *weight == 0.0,
                "{region}, sample {index}: {value} with weight {weight}"
            );
            assert!(weight.is_finite() && *weight >= 0.0, "{region}: {weight}");
        }
        Self {
            region: region.to_owned(),
            scale: result.scale,
            width: image.width,
            height: image.height,
            channels: image.channels,
            nan_samples: image.data.iter().filter(|value| value.is_nan()).count(),
            weight_sum: weight.data.iter().map(|&weight| f64::from(weight)).sum(),
            image_sum: finite_sum(&image.data),
        }
    }
}

/// [`seiza_stacking::DrizzleEvaluationMemory`], field for field: read from
/// the core's own serialization, so a field the core gains fails the test
/// until the file records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Memory {
    baseline_bytes: u64,
    fate_bytes: u64,
    integration_bytes: u64,
    source_bytes: u64,
    map_bytes: u64,
    accumulator_bytes: u64,
    peak_bytes: u64,
    retained_bytes: u64,
    scratch_disk_bytes: u64,
    whole_frame_fallback: bool,
}

/// The geometry analysis, without its histograms' zeros and its errors.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeometrySummary {
    reference_width: usize,
    reference_height: usize,
    channels: usize,
    regions: Vec<RegionSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegionSummary {
    region: String,
    reaching_frames: usize,
    fwhm_pixels: Option<Measure>,
    registration_rms_pixels: Option<Measure>,
    phases: Vec<PhaseSummary>,
    coverage: Vec<CoverageSummary>,
}

/// [`seiza_stacking::DrizzleFrameMeasure`], field for field.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measure {
    frames: usize,
    minimum: f64,
    median: f64,
    maximum: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PhaseSummary {
    period_pixels: u32,
    bins_per_pixel: u32,
    /// The histogram's length.
    histogram_bins: usize,
    /// Every bin that is not 0, as `[index, fraction]`.
    histogram_nonzero: Vec<(usize, f64)>,
    total_weight: f64,
    contributing_frames: usize,
    distinct_phases: Vec<u32>,
    distinct_phases_minimum: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CoverageSummary {
    total_tiles: usize,
    evaluated_tiles: usize,
    fwhm_output_pixels: Option<f64>,
    registration_rms_output_pixels: Option<f64>,
    channels: Vec<ChannelSummary>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChannelSummary {
    pixels: u64,
    /// `interior_hole_fraction * pixels`, a whole number.
    interior_holes: u64,
    /// `boundary_hole_fraction * pixels`, a whole number.
    boundary_holes: u64,
    zero_weight_fraction: f64,
    interior_hole_fraction: f64,
    boundary_hole_fraction: f64,
    weight_median: Option<f64>,
    weight_lower_decile: Option<f64>,
}

/// A request the core refuses before it loads anything: the mono set's
/// request with one thing changed.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Refusal {
    name: String,
    calls: Vec<Call>,
    change: Change,
    kind: Kind,
    /// Recorded: the error's text.
    message: String,
}

/// A call that takes a drizzle evaluation's plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Call {
    /// `evaluate_drizzle_candidates`.
    Evaluation,
    /// `estimate_drizzle_evaluation_memory`.
    Estimate,
    /// `analyze_drizzle_geometry`.
    Geometry,
}

/// Which of the core's errors a refusal is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    /// `Error::Stack`.
    Stack,
    /// `Error::DrizzleUnsupported`.
    Unsupported,
    /// `Error::DrizzleMemoryBudget`.
    MemoryBudget,
}

/// What a refused request changes in the mono set's.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    /// A binding's `kernel` word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kernel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    candidates: Option<Vec<Candidate>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    regions: Option<Vec<ReferenceRegion>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory_budget_bytes: Option<u64>,
    /// A budget this many bytes under the evaluation's recorded
    /// `memory.peak_bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory_budget_bytes_below_peak: Option<u64>,
    /// One member of one frame's serialized mapping, replaced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mapping: Option<MappingChange>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MappingChange {
    frame: usize,
    field: String,
    value: Value,
}

impl Formula {
    fn translation(&self, frame: usize) -> (f64, f64) {
        let [dx, dy] = self.translations[frame];
        (dx, dy)
    }

    /// Colour plane `colour` of frame `frame`'s source, in the `f32` steps
    /// the file's notes give.
    fn plane(&self, frame: usize, colour: u32) -> Vec<f32> {
        let (dx, dy) = self.translation(frame);
        let reach = self.star_half_width as f32;
        let tent = |at: usize, shift: f64, centre: f64| {
            (reach - (at as f32 + shift as f32 - centre as f32).abs()).max(0.0)
        };
        let mut data = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let mut value =
                    (self.sky + self.repeat(x, y, frame) + self.colour_step * colour) as f32;
                for star in &self.stars {
                    value += star.amplitude as f32 * tent(x, dx, star.x) * tent(y, dy, star.y);
                }
                if (frame, y) == (self.trail.frame, self.trail.row) {
                    value += self.trail.value as f32;
                }
                data.push(value);
            }
        }
        data
    }

    /// The sky's repeating pattern at source pixel `(x, y)` of `frame`.
    fn repeat(&self, x: usize, y: usize, frame: usize) -> u32 {
        let Pattern {
            x: by_x,
            y: by_y,
            frame: by_frame,
            modulus,
        } = self.pattern;
        (by_x * x as u32 + by_y * y as u32 + by_frame * frame as u32) % modulus
    }

    /// [`Self::plane`] in whole quarters, with no floating point: four times
    /// each value.
    fn plane_quarters(&self, frame: usize, colour: u32) -> Vec<i64> {
        let (dx, dy) = self.translation(frame);
        // Twice a tent's value: positions are whole halves.
        let tent = |at: usize, shift: f64, centre: f64| {
            let offset = 2 * at as i64 + halves(shift) - halves(centre);
            (2 * i64::from(self.star_half_width) - offset.abs()).max(0)
        };
        let mut data = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let mut level = self.sky + self.repeat(x, y, frame) + self.colour_step * colour;
                if (frame, y) == (self.trail.frame, self.trail.row) {
                    level += self.trail.value;
                }
                let stars = self
                    .stars
                    .iter()
                    .map(|star| {
                        i64::from(star.amplitude) * tent(x, dx, star.x) * tent(y, dy, star.y)
                    })
                    .sum::<i64>();
                data.push(4 * i64::from(level) + stars);
            }
        }
        data
    }

    /// The source pixels along one axis that a bilinear sample at `position`
    /// reads: one at a whole position, two at a half, and none when one of
    /// them is outside `0..size`.
    fn neighbours(position: f64, size: usize) -> Option<std::ops::Range<usize>> {
        let first = position.floor();
        let count = if position == first { 1 } else { 2 };
        (first >= 0.0 && first as usize + count <= size)
            .then(|| first as usize..first as usize + count)
    }

    /// The source pixels the registered pixel `(x, y)` of `frame` reads.
    fn reads(
        &self,
        frame: usize,
        x: usize,
        y: usize,
    ) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)> {
        let (dx, dy) = self.translation(frame);
        Self::neighbours(x as f64 - dx, self.width)
            .zip(Self::neighbours(y as f64 - dy, self.height))
    }

    /// `plane` of frame `frame` on the reference grid, in the `f32` steps
    /// the file's notes give: the sum of the source pixels read, divided by
    /// their count.
    fn registered(&self, frame: usize, plane: &[f32]) -> Vec<f32> {
        let mut data = Vec::with_capacity(plane.len());
        for y in 0..self.height {
            for x in 0..self.width {
                data.push(match self.reads(frame, x, y) {
                    Some((columns, rows)) => {
                        let count = (columns.len() * rows.len()) as f32;
                        let mut sum = 0.0_f32;
                        for row in rows {
                            for column in columns.clone() {
                                sum += plane[row * self.width + column];
                            }
                        }
                        sum / count
                    }
                    None => f32::NAN,
                });
            }
        }
        data
    }

    /// [`Self::registered`] in whole quarters, `None` for NaN.
    fn registered_quarters(&self, frame: usize, plane: &[i64]) -> Vec<Option<i64>> {
        let mut data = Vec::with_capacity(plane.len());
        for y in 0..self.height {
            for x in 0..self.width {
                data.push(self.reads(frame, x, y).map(|(columns, rows)| {
                    let count = (columns.len() * rows.len()) as i64;
                    let sum = rows
                        .flat_map(|row| columns.clone().map(move |column| (row, column)))
                        .map(|(row, column)| plane[row * self.width + column])
                        .sum::<i64>();
                    assert_eq!(sum % count, 0, "frame {frame} at ({x}, {y})");
                    sum / count
                }));
            }
        }
        data
    }
}

/// Twice `value`, which must be a whole number of halves.
fn halves(value: f64) -> i64 {
    let doubled = value * 2.0;
    assert_eq!(doubled.fract(), 0.0, "{value} is not a multiple of a half");
    doubled as i64
}

/// `values` as their bit patterns.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The sum of the finite `values`, in order, in `f64`.
fn finite_sum(values: &[f32]) -> f64 {
    values
        .iter()
        .filter(|value| value.is_finite())
        .map(|&value| f64::from(value))
        .sum()
}

/// One set's frames, built from the formula.
struct Built {
    name: &'static str,
    /// Each calibrated source as its loader returns it.
    sources: Vec<DrizzleSource>,
    /// Each frame on the reference grid.
    registered: Vec<LinearImage>,
    /// What the file records of each frame.
    records: Vec<FrameRecord>,
    /// The integration's options.
    stack: BatchStackOptions,
}

impl Built {
    /// Build `set`'s frames both ways and hold one to the other.
    fn of(name: &'static str, fixture: &Fixture, set: &Set) -> Self {
        let formula = &fixture.frame;
        let (width, height) = (formula.width, formula.height);
        let layout = set.layout.as_ref().map(Layout::layout);
        let channels = set.reference_channels;
        assert_eq!(channels, if layout.is_some() { 3 } else { 1 }, "{name}");
        assert_eq!(set.frame_weights.len(), formula.translations.len());
        assert_eq!(fixture.fwhm_pixels.len(), formula.translations.len());

        let mut built = Self {
            name,
            sources: Vec::new(),
            registered: Vec::new(),
            records: Vec::new(),
            stack: BatchStackOptions {
                rejection: MasterRejectionOptions {
                    low_sigma: fixture.integration.sigma_low,
                    high_sigma: fixture.integration.sigma_high,
                },
                frame_weights: Some(set.frame_weights.clone()),
                ..Default::default()
            },
        };
        for frame in 0..formula.translations.len() {
            let (dx, dy) = formula.translation(frame);
            let transform = SimilarityTransform {
                scale: 1.0,
                rotation_radians: 0.0,
                translation_x: dx,
                translation_y: dy,
            };
            let mapping = |channels: usize| {
                let canvas = LinearImage::new(
                    width,
                    height,
                    channels,
                    vec![0.0; width * height * channels],
                )
                .unwrap();
                RegisteredFrameMapping::new(
                    width,
                    height,
                    transform,
                    NormalizationMap::identity(&canvas),
                )
                .unwrap()
            };

            // Each colour plane and its registered image, both ways.
            let mut planes = Vec::new();
            let mut registered = vec![0.0_f32; width * height * channels];
            for colour in 0..channels {
                let plane = formula.plane(frame, colour as u32);
                let quarters = formula.plane_quarters(frame, colour as u32);
                assert!(
                    plane
                        .iter()
                        .zip(&quarters)
                        .all(|(value, &quarters)| value.to_bits()
                            == (quarters as f32 / 4.0).to_bits()),
                    "{name}: frame {frame}'s source is not exact in f32"
                );
                // A source holds whole numbers, small enough that four of
                // them add up exactly in f32, so a mean of two or four is a
                // whole number of quarters.
                assert!(
                    quarters
                        .iter()
                        .all(|&quarters| quarters % 4 == 0 && (0..1 << 22).contains(&quarters)),
                    "{name}: frame {frame}"
                );
                let sampled = formula.registered(frame, &plane);
                let sampled_quarters = formula.registered_quarters(frame, &quarters);
                assert!(
                    sampled
                        .iter()
                        .zip(&sampled_quarters)
                        .all(|(value, quarters)| match quarters {
                            Some(quarters) => value.to_bits() == (*quarters as f32 / 4.0).to_bits(),
                            None => value.is_nan(),
                        }),
                    "{name}: frame {frame}'s registered image is not exact in f32"
                );
                // The registered image is what Seiza's own bilinear
                // resampling makes of the plane under the mapping: the
                // formula and the core agree on which way a translation
                // carries a source.
                let plane_image = LinearImage::new(width, height, 1, plane.clone()).unwrap();
                let resampled = mapping(1)
                    .extract_region_with_gpu(
                        &plane_image,
                        ReferenceRegion {
                            x: 0,
                            y: 0,
                            width,
                            height,
                        },
                        Interpolation::Bilinear,
                        &GpuOptions::cpu(),
                    )
                    .unwrap();
                for (index, (&ours, &core)) in sampled.iter().zip(&resampled.data).enumerate() {
                    assert!(
                        ours.to_bits() == core.to_bits() || (ours.is_nan() && core.is_nan()),
                        "{name}: frame {frame}, colour {colour}, sample {index}: {ours} by the \
                         formula, {core} by the mapping"
                    );
                }
                for (pixel, value) in sampled.into_iter().enumerate() {
                    registered[pixel * channels + colour] = value;
                }
                planes.push(plane);
            }

            let source = match layout {
                Some(layout) => (0..width * height)
                    .map(|pixel| planes[channel_at(layout, pixel % width, pixel / width)][pixel])
                    .collect(),
                None => planes.swap_remove(0),
            };
            let source = LinearImage::new(width, height, 1, source).unwrap();
            let registered = LinearImage::new(width, height, channels, registered).unwrap();
            let mapping = mapping(channels);
            built.records.push(FrameRecord {
                mapping: mapping.clone(),
                source: Checks::of(&source),
                registered: Checks::of(&registered),
            });
            built.sources.push(DrizzleSource {
                image: source,
                layout,
                mapping,
            });
            built.registered.push(registered);
        }
        built
    }

    fn count(&self) -> usize {
        self.sources.len()
    }

    /// Each frame as a plan describes it, under `mappings`.
    fn descriptions<'a>(
        &self,
        mappings: &'a [RegisteredFrameMapping],
    ) -> Vec<DrizzleSourceFrame<'a>> {
        self.sources
            .iter()
            .zip(mappings)
            .map(|(source, mapping)| DrizzleSourceFrame {
                mapping,
                width: source.image.width,
                height: source.image.height,
                layout: source.layout,
            })
            .collect()
    }

    fn mappings(&self) -> Vec<RegisteredFrameMapping> {
        self.sources
            .iter()
            .map(|source| source.mapping.clone())
            .collect()
    }

    /// Every candidate over `regions`, in one evaluation, with its loaders'
    /// calls counted here as well as in its report.
    fn evaluate(
        &self,
        candidates: &[DrizzleOptions],
        regions: &[ReferenceRegion],
    ) -> DrizzleEvaluation {
        let mappings = self.mappings();
        let (mut registered_loads, mut source_loads) = (0_u64, 0_u64);
        let evaluation = evaluate_drizzle_candidates(
            &DrizzleEvaluationPlan {
                frames: &self.descriptions(&mappings),
                candidates,
                regions,
                memory_budget_bytes: None,
            },
            &self.stack,
            |index| {
                registered_loads += 1;
                Ok(self.registered[index].clone())
            },
            |index| {
                source_loads += 1;
                Ok(self.sources[index].clone())
            },
            |_, _, _| {},
        )
        .unwrap_or_else(|error| panic!("{}: {error}", self.name));
        assert_eq!(
            (registered_loads, source_loads),
            (
                evaluation.report.registered_loads,
                evaluation.report.source_loads
            ),
            "{}",
            self.name
        );
        evaluation
    }

    /// The integration and the drizzle the single call makes for one
    /// candidate alone.
    fn single(&self, options: DrizzleOptions) -> (BatchStackResult, DrizzleResult) {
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

    /// Run the core on this set, prove each result by the single call, and
    /// summarize what it made.
    fn expected(&self, fixture: &Fixture) -> Expected {
        let name = self.name;
        let formula = &fixture.frame;
        let (width, height) = (formula.width, formula.height);
        let channels = self.registered[0].channels;
        let frames = self.count();
        let candidates = fixture.options();
        let regions = fixture.rectangles();
        let whole = ReferenceRegion {
            x: 0,
            y: 0,
            width,
            height,
        };
        assert_eq!(regions[0], whole, "the first region is the whole grid");

        let evaluation = self.evaluate(&candidates, &regions);
        assert_eq!(evaluation.regions, regions, "{name}");
        assert_eq!(evaluation.candidates.len(), candidates.len(), "{name}");
        let baseline = &evaluation.baseline;

        // The independent route: each candidate alone, through the call the
        // evaluation replaces. Nothing below is recorded unless these hold.
        for (index, &options) in candidates.iter().enumerate() {
            let candidate = &evaluation.candidates[index];
            assert_eq!(candidate.options, options, "{name}");
            assert_eq!(candidate.results.len(), regions.len(), "{name}");
            let (integration, drizzle) = self.single(options);
            assert!(
                bits(&baseline.snapshot.image.data) == bits(&integration.snapshot.image.data)
                    && bits(&baseline.snapshot.variance.data)
                        == bits(&integration.snapshot.variance.data)
                    && baseline.snapshot.coverage == integration.snapshot.coverage
                    && baseline.snapshot.rejected_samples == integration.snapshot.rejected_samples,
                "{name}: the baseline is not candidate {index}'s integration"
            );
            for (place, region) in regions.iter().enumerate() {
                let result = &candidate.results[place];
                let scale = options.scale as usize;
                let window = ReferenceRegion {
                    x: scale * region.x,
                    y: scale * region.y,
                    width: scale * region.width,
                    height: scale * region.height,
                };
                let what = format!(
                    "{name}, candidate {index}, region {}",
                    fixture.regions[place].name
                );
                assert_eq!(result.scale, options.scale, "{what}");
                assert_eq!(
                    (
                        result.image.width,
                        result.image.height,
                        result.image.channels
                    ),
                    (window.width, window.height, channels),
                    "{what}"
                );
                assert!(
                    bits(&result.image.data) == bits(&drizzle.image.crop(window).unwrap().data),
                    "{what}: the image is not the single call's"
                );
                assert!(
                    bits(&result.weight.data) == bits(&drizzle.weight.crop(window).unwrap().data),
                    "{what}: the weight is not the single call's"
                );
            }
            assert!(
                bits(&candidate.results[0].image.data) == bits(&drizzle.image.data)
                    && bits(&candidate.results[0].weight.data) == bits(&drizzle.weight.data),
                "{name}, candidate {index}: the whole grid is not the single call's"
            );
        }

        // A plan that names no region is evaluated over the whole grid.
        let unnamed = self.evaluate(&candidates, &[]);
        assert_eq!(unnamed.regions, [whole], "{name}");
        for (index, candidate) in unnamed.candidates.iter().enumerate() {
            let named = &evaluation.candidates[index].results[0];
            assert!(
                candidate.results.len() == 1
                    && bits(&candidate.results[0].image.data) == bits(&named.image.data)
                    && bits(&candidate.results[0].weight.data) == bits(&named.weight.data),
                "{name}, candidate {index}: no region is not the whole grid"
            );
        }

        // Shared computation: one load of each registered frame and of each
        // source, for six candidates over five regions.
        assert_eq!(evaluation.report.registered_loads, frames as u64, "{name}");
        assert_eq!(evaluation.report.source_loads, frames as u64, "{name}");

        let mappings = self.mappings();
        let descriptions = self.descriptions(&mappings);
        let plan = DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes: None,
        };
        let memory = estimate_drizzle_evaluation_memory(&plan, &self.stack).unwrap();
        assert_eq!(evaluation.memory, memory, "{name}");
        let with_scratch = estimate_drizzle_evaluation_memory(
            &plan,
            &BatchStackOptions {
                scratch_directory: Some(std::env::temp_dir()),
                ..self.stack.clone()
            },
        )
        .unwrap();
        let memory = mirror::<Memory>(&memory);
        let with_scratch = mirror::<Memory>(&with_scratch);
        self.check_memory(fixture, &memory, evaluation.report.integration_bands);
        assert_eq!(
            with_scratch,
            Memory {
                whole_frame_fallback: false,
                ..memory
            },
            "{name}"
        );

        let geometry = analyze_drizzle_geometry(
            &plan,
            &DrizzleGeometryOptions {
                frame_weights: self.stack.frame_weights.as_deref(),
                fwhm_pixels: Some(&fixture.fwhm_pixels),
                ..Default::default()
            },
        )
        .unwrap();
        let geometry = self.geometry(fixture, &geometry, &evaluation);
        self.check_predicted_holes(fixture, &geometry);

        let snapshot = &baseline.snapshot;
        let frame_samples = baseline
            .frames
            .iter()
            .map(|frame| FrameSamples {
                finite_samples: frame.finite_samples,
                integrated_samples: frame.integrated_samples,
            })
            .collect::<Vec<_>>();
        let accepted = snapshot
            .coverage
            .iter()
            .map(|&count| u64::from(count))
            .sum();
        assert_eq!(
            frame_samples
                .iter()
                .map(|frame| frame.integrated_samples as u64)
                .sum::<u64>(),
            accepted,
            "{name}"
        );
        for (frame, record) in frame_samples.iter().zip(&self.records) {
            assert_eq!(
                frame.finite_samples,
                width * height * channels - record.registered.nan_samples,
                "{name}"
            );
        }
        Expected {
            baseline: BaselineSummary {
                width: snapshot.image.width,
                height: snapshot.image.height,
                channels: snapshot.image.channels,
                nan_samples: snapshot.image.data.iter().filter(|v| v.is_nan()).count(),
                image_sum: finite_sum(&snapshot.image.data),
                accepted_samples: accepted,
                rejected_samples: snapshot
                    .rejected_samples
                    .iter()
                    .map(|&count| u64::from(count))
                    .sum(),
                frames: frame_samples,
            },
            report: ReportSummary {
                registered_loads: evaluation.report.registered_loads,
                source_loads: evaluation.report.source_loads,
                integration_bands: evaluation.report.integration_bands,
            },
            candidates: evaluation
                .candidates
                .iter()
                .zip(&fixture.candidates)
                .map(|(candidate, &options)| CandidateSummary {
                    options,
                    monochrome_drop_shrink: candidate.monochrome_drop_shrink,
                    bayer_drop_shrink: candidate.bayer_drop_shrink,
                    results: candidate
                        .results
                        .iter()
                        .zip(&fixture.regions)
                        .map(|(result, region)| ResultSummary::of(&region.name, result))
                        .collect(),
                })
                .collect(),
            memory,
            memory_with_scratch_directory: with_scratch,
            geometry,
        }
    }

    /// Hold the estimate's terms to their formulas, worked out here from the
    /// fixture's sizes alone.
    fn check_memory(&self, fixture: &Fixture, memory: &Memory, bands: Option<usize>) {
        const MEBIBYTE: u64 = 1 << 20;
        let name = self.name;
        let (width, height) = (fixture.frame.width as u64, fixture.frame.height as u64);
        let channels = self.registered[0].channels as u64;
        let frames = self.count() as u64;
        let samples = width * height * channels;
        // Frame weights make the integration keep a weight sum.
        assert_eq!(memory.baseline_bytes, 20 * samples, "{name}");
        assert_eq!(
            memory.fate_bytes,
            (frames + 1) * 8 * samples.div_ceil(32),
            "{name}"
        );
        assert_eq!(memory.scratch_disk_bytes, 4 * samples * frames, "{name}");
        let accumulator = fixture
            .candidates
            .iter()
            .flat_map(|candidate| {
                let scale = u64::from(candidate.scale);
                fixture.regions.iter().map(move |region| {
                    8 * channels * (scale * region.width as u64) * (scale * region.height as u64)
                })
            })
            .sum::<u64>();
        assert_eq!(memory.accumulator_bytes, accumulator, "{name}");
        // Four one-channel sources are held together, and a translation
        // needs no forward map.
        assert_eq!(memory.source_bytes, 4 * width * height * 4, "{name}");
        assert_eq!(memory.map_bytes, 0, "{name}");
        // The frames are small enough to be integrated in one band: two
        // sets of every frame's rows, a read buffer for every frame, the
        // space each tile of 1,024 pixels is integrated in, and the frame
        // being loaded. Whole frames would take less. The band has fewer
        // tiles than the threads allowed for in any pool, so each is
        // counted: 49 bytes a sample for the estimates and the fates' codes,
        // a bit a sample for each frame, two bits a sample and a word for
        // the packed fates, and 24 bytes a frame.
        assert_eq!(bands, Some(1), "{name}");
        let row = 4 * width * channels;
        let read = (MEBIBYTE / row).max(1) * row;
        let tile = 1024 * channels;
        let space = 49 * tile + frames * (tile / 64) * 8 + (tile / 32 + 1) * 8 + 24 * frames;
        let spaces = samples.div_ceil(tile) * space;
        let banded =
            (2 * height * frames * row + frames * read + spaces).max(5 * MEBIBYTE) + 4 * samples;
        let whole = 36 * samples + frames * samples.div_ceil(64) * 8;
        assert!(whole < banded, "{name}");
        assert_eq!(memory.integration_bytes, banded, "{name}");
        assert_eq!(
            memory.peak_bytes,
            memory.baseline_bytes
                + memory.fate_bytes
                + memory
                    .integration_bytes
                    .max(memory.accumulator_bytes + memory.source_bytes + memory.map_bytes),
            "{name}"
        );
        assert_eq!(
            memory.retained_bytes,
            memory.baseline_bytes + memory.accumulator_bytes,
            "{name}"
        );
        assert!(memory.whole_frame_fallback, "{name}");
    }

    /// Summarize `geometry`, holding it to what its fields promise of each
    /// other and to the evaluation of the same plan.
    fn geometry(
        &self,
        fixture: &Fixture,
        geometry: &DrizzleGeometry,
        evaluation: &DrizzleEvaluation,
    ) -> GeometrySummary {
        let name = self.name;
        assert_eq!(geometry.regions.len(), fixture.regions.len(), "{name}");
        let mut regions = Vec::new();
        for (place, (found, region)) in geometry.regions.iter().zip(&fixture.regions).enumerate() {
            let what = format!("{name}, region {}", region.name);
            assert_eq!(found.region, region.region(), "{what}");
            assert_eq!(found.phases.len(), geometry.channels, "{what}");
            assert_eq!(found.coverage.len(), fixture.candidates.len(), "{what}");
            let mut coverage = Vec::new();
            for (index, predicted) in found.coverage.iter().enumerate() {
                let what = format!("{what}, candidate {index}");
                let ran = &evaluation.candidates[index];
                assert_eq!(predicted.options, ran.options, "{what}");
                assert_eq!(
                    (
                        predicted.monochrome_drop_shrink,
                        predicted.bayer_drop_shrink
                    ),
                    (ran.monochrome_drop_shrink, ran.bayer_drop_shrink),
                    "{what}"
                );
                assert_eq!(predicted.evaluated_tiles, predicted.total_tiles, "{what}");
                assert_eq!(predicted.channels.len(), geometry.channels, "{what}");
                let weight = &ran.results[place].weight;
                let channels = predicted
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(channel, predicted)| {
                        let what = format!("{what}, channel {channel}");
                        let summary = ChannelSummary::of(&what, predicted);
                        assert_eq!(
                            summary.pixels,
                            (weight.width * weight.height) as u64,
                            "{what}"
                        );
                        // Rejection and the registered frames' edges only
                        // take weight away from the prediction.
                        assert!(
                            uncovered(weight, channel)
                                >= summary.interior_holes + summary.boundary_holes,
                            "{what}"
                        );
                        summary
                    })
                    .collect();
                coverage.push(CoverageSummary {
                    total_tiles: predicted.total_tiles,
                    evaluated_tiles: predicted.evaluated_tiles,
                    fwhm_output_pixels: predicted.fwhm_output_pixels,
                    registration_rms_output_pixels: predicted.registration_rms_output_pixels,
                    channels,
                });
            }
            regions.push(RegionSummary {
                region: region.name.clone(),
                reaching_frames: found.reaching_frames,
                fwhm_pixels: found.fwhm_pixels.as_ref().map(mirror::<Measure>),
                registration_rms_pixels: found
                    .registration_rms_pixels
                    .as_ref()
                    .map(mirror::<Measure>),
                phases: found
                    .phases
                    .iter()
                    .map(|phases| PhaseSummary::of(&what, phases))
                    .collect(),
                coverage,
            });
        }
        GeometrySummary {
            reference_width: geometry.reference_width,
            reference_height: geometry.reference_height,
            channels: geometry.channels,
            regions,
        }
    }

    /// The predicted holes by another route: an evaluation of frames of
    /// ones with nothing rejected leaves exactly the predicted number of
    /// output samples without weight, in every channel of every result.
    fn check_predicted_holes(&self, fixture: &Fixture, geometry: &GeometrySummary) {
        let ones = |image: &LinearImage| LinearImage {
            width: image.width,
            height: image.height,
            channels: image.channels,
            data: vec![1.0; image.data.len()],
        };
        let constant = Self {
            name: self.name,
            sources: self
                .sources
                .iter()
                .map(|source| DrizzleSource {
                    image: ones(&source.image),
                    layout: source.layout,
                    mapping: source.mapping.clone(),
                })
                .collect(),
            registered: self.registered.iter().map(ones).collect(),
            records: Vec::new(),
            stack: BatchStackOptions {
                rejection: MasterRejectionOptions {
                    low_sigma: 1.0e9,
                    high_sigma: 1.0e9,
                },
                ..self.stack.clone()
            },
        };
        let evaluation = constant.evaluate(&fixture.options(), &fixture.rectangles());
        for (place, region) in geometry.regions.iter().enumerate() {
            for (index, coverage) in region.coverage.iter().enumerate() {
                let weight = &evaluation.candidates[index].results[place].weight;
                for (channel, predicted) in coverage.channels.iter().enumerate() {
                    assert_eq!(
                        uncovered(weight, channel),
                        predicted.interior_holes + predicted.boundary_holes,
                        "{}, region {}, candidate {index}, channel {channel}",
                        self.name,
                        region.region
                    );
                }
            }
        }
    }
}

/// The samples of `weight`'s channel `channel` that no drop reached.
fn uncovered(weight: &LinearImage, channel: usize) -> u64 {
    weight
        .data
        .iter()
        .skip(channel)
        .step_by(weight.channels)
        .filter(|&&weight| weight == 0.0)
        .count() as u64
}

impl PhaseSummary {
    /// `phases` with its histogram as the bins that hold weight, held to
    /// its own size and to the smallest of its distinct phase counts.
    fn of(what: &str, phases: &DrizzleChannelPhases) -> Self {
        let side = (phases.period_pixels * phases.bins_per_pixel) as usize;
        assert_eq!(phases.histogram.len(), side * side, "{what}");
        assert_eq!(
            phases.distinct_phases.iter().min(),
            Some(&phases.distinct_phases_minimum),
            "{what}"
        );
        Self {
            period_pixels: phases.period_pixels,
            bins_per_pixel: phases.bins_per_pixel,
            histogram_bins: phases.histogram.len(),
            histogram_nonzero: phases
                .histogram
                .iter()
                .enumerate()
                .filter(|(_, fraction)| **fraction != 0.0)
                .map(|(index, &fraction)| (index, fraction))
                .collect(),
            total_weight: phases.total_weight,
            contributing_frames: phases.contributing_frames,
            distinct_phases: phases.distinct_phases.clone(),
            distinct_phases_minimum: phases.distinct_phases_minimum,
        }
    }
}

impl ChannelSummary {
    /// `coverage` with the counts behind its fractions: each fraction is a
    /// count over the pixels, divided in `f64`, and the total is the two
    /// fractions added. Every tile was weighed, so no fraction has an error.
    fn of(what: &str, coverage: &DrizzleChannelCoverage) -> Self {
        let pixels = coverage.pixels;
        let holes = |fraction: f64| {
            let count = (fraction * pixels as f64).round() as u64;
            assert_eq!(
                (count as f64 / pixels as f64).to_bits(),
                fraction.to_bits(),
                "{what}"
            );
            count
        };
        assert_eq!(
            coverage.zero_weight_fraction.to_bits(),
            (coverage.interior_hole_fraction + coverage.boundary_hole_fraction).to_bits(),
            "{what}"
        );
        assert_eq!(
            [
                coverage.zero_weight_fraction_error,
                coverage.interior_hole_fraction_error,
                coverage.boundary_hole_fraction_error
            ],
            [0.0; 3],
            "{what}"
        );
        Self {
            pixels,
            interior_holes: holes(coverage.interior_hole_fraction),
            boundary_holes: holes(coverage.boundary_hole_fraction),
            zero_weight_fraction: coverage.zero_weight_fraction,
            interior_hole_fraction: coverage.interior_hole_fraction,
            boundary_hole_fraction: coverage.boundary_hole_fraction,
            weight_median: coverage.weight_median,
            weight_lower_decile: coverage.weight_lower_decile,
        }
    }
}

/// `value` read back from its own serialization as `T`, which spells the
/// same fields.
fn mirror<T: serde::de::DeserializeOwned>(value: &impl Serialize) -> T {
    serde_json::from_value(serde_json::to_value(value).unwrap()).unwrap()
}

/// `value` as the file would hold it: written and read back, so an `f32`
/// is the number its shortest decimal form names.
fn as_written(value: &impl Serialize) -> Value {
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

/// Which error `error` is, for a refusal.
fn kind(error: &Error) -> Kind {
    match error {
        Error::Stack(_) => Kind::Stack,
        Error::DrizzleUnsupported(_) => Kind::Unsupported,
        Error::DrizzleMemoryBudget { .. } => Kind::MemoryBudget,
        other => panic!("not a refusal the fixture names: {other:?}"),
    }
}

/// The error each of `refusal`'s calls makes of the mono set's request with
/// the refusal's change, which must be one error, made before anything is
/// loaded.
fn refused(fixture: &Fixture, mono: &Built, peak_bytes: u64, refusal: &Refusal) -> Error {
    let change = &refusal.change;
    let name = &refusal.name;
    assert!(!refusal.calls.is_empty(), "{name}");
    // A binding parses its kernel word before anything else, and the Rust
    // calls take none.
    if let Some(word) = &change.kernel {
        return word
            .parse::<DrizzleKernel>()
            .expect_err("the kernel was accepted");
    }
    let mut mappings = mono.mappings();
    if let Some(changed) = &change.mapping {
        let mut readable = serde_json::to_value(&mappings[changed.frame]).unwrap();
        readable[&changed.field] = changed.value.clone();
        mappings[changed.frame] = serde_json::from_value(readable).unwrap();
    }
    let descriptions = mono.descriptions(&mappings);
    let candidates = change
        .candidates
        .as_ref()
        .unwrap_or(&fixture.candidates)
        .iter()
        .map(|candidate| candidate.options())
        .collect::<Vec<_>>();
    let regions = change
        .regions
        .clone()
        .unwrap_or_else(|| fixture.rectangles());
    let plan = DrizzleEvaluationPlan {
        frames: &descriptions,
        candidates: &candidates,
        regions: &regions,
        memory_budget_bytes: change.memory_budget_bytes.or(change
            .memory_budget_bytes_below_peak
            .map(|below| peak_bytes - below)),
    };
    let mut errors = refusal.calls.iter().map(|call| match call {
        Call::Evaluation => evaluate_drizzle_candidates(
            &plan,
            &mono.stack,
            |index| panic!("{name}: registered frame {index} was loaded"),
            |index| panic!("{name}: source {index} was loaded"),
            |_, _, _| panic!("{name}: progress was reported"),
        )
        .map(|_| ())
        .expect_err("the evaluation was served"),
        Call::Estimate => estimate_drizzle_evaluation_memory(&plan, &mono.stack)
            .map(|_| ())
            .expect_err("the estimate was served"),
        Call::Geometry => analyze_drizzle_geometry(
            &plan,
            &DrizzleGeometryOptions {
                frame_weights: mono.stack.frame_weights.as_deref(),
                fwhm_pixels: Some(&fixture.fwhm_pixels),
                ..Default::default()
            },
        )
        .map(|_| ())
        .expect_err("the analysis was served"),
    });
    let first = errors.next().unwrap();
    for error in errors {
        assert_eq!(
            (kind(&error), error.to_string()),
            (kind(&first), first.to_string()),
            "{name}: its calls refuse it differently"
        );
    }
    if let Error::DrizzleMemoryBudget {
        estimate,
        budget_bytes,
    } = &first
    {
        assert_eq!(Some(*budget_bytes), plan.memory_budget_bytes, "{name}");
        if refusal.calls == [Call::Evaluation] {
            assert_eq!(estimate.peak_bytes, peak_bytes, "{name}");
        }
    }
    first
}

/// Where `computed` and `recorded` differ, by the file's rule: a number
/// with a fraction part within `tolerance` of the larger, unless its key
/// ends in `_fraction`; everything else exactly.
fn differences(
    path: &str,
    computed: &Value,
    recorded: &Value,
    tolerance: f64,
    found: &mut Vec<String>,
) {
    match (computed, recorded) {
        (Value::Object(computed), Value::Object(recorded)) => {
            let keys = computed
                .keys()
                .chain(recorded.keys())
                .collect::<std::collections::BTreeSet<_>>();
            for key in keys {
                let path = format!("{path}.{key}");
                match (computed.get(key), recorded.get(key)) {
                    (Some(computed), Some(recorded)) => {
                        differences(&path, computed, recorded, tolerance, found);
                    }
                    (Some(_), None) => found.push(format!("{path}: not recorded")),
                    (None, _) => found.push(format!("{path}: recorded, no longer made")),
                }
            }
        }
        (Value::Array(computed), Value::Array(recorded)) => {
            if computed.len() != recorded.len() {
                found.push(format!(
                    "{path}: {} entries made, {} recorded",
                    computed.len(),
                    recorded.len()
                ));
                return;
            }
            for (index, (computed, recorded)) in computed.iter().zip(recorded).enumerate() {
                differences(
                    &format!("{path}[{index}]"),
                    computed,
                    recorded,
                    tolerance,
                    found,
                );
            }
        }
        (Value::Number(made), Value::Number(kept)) if made.is_f64() && kept.is_f64() => {
            let (made, kept) = (made.as_f64().unwrap(), kept.as_f64().unwrap());
            let exact = key_of(path).ends_with("_fraction");
            let allowed = if exact {
                0.0
            } else {
                tolerance * made.abs().max(kept.abs())
            };
            if (made - kept).abs() > allowed {
                found.push(format!("{path}: {made} made, {kept} recorded"));
            }
        }
        (computed, recorded) => {
            if computed != recorded {
                found.push(format!("{path}: {computed} made, {recorded} recorded"));
            }
        }
    }
}

/// The key a path ends in, without the indices of any list under it.
fn key_of(path: &str) -> &str {
    let key = path.rsplit('.').next().unwrap_or(path);
    key.split('[').next().unwrap_or(key)
}

/// A JSON value as its text, with members in the order they were written.
enum Node {
    Scalar(String),
    List(Vec<Node>),
    Map(Vec<(String, Node)>),
}

impl Node {
    /// Read the value of compact JSON `text` that starts at `at`.
    fn read(text: &[u8], at: &mut usize) -> Self {
        let scalar = |at: &mut usize| {
            let start = *at;
            if text[*at] == b'"' {
                *at += 1;
                while text[*at] != b'"' {
                    *at += if text[*at] == b'\\' { 2 } else { 1 };
                }
                *at += 1;
            } else {
                while !matches!(text[*at], b',' | b']' | b'}') {
                    *at += 1;
                }
            }
            String::from_utf8(text[start..*at].to_vec()).unwrap()
        };
        match text[*at] {
            open @ (b'[' | b'{') => {
                let close = if open == b'[' { b']' } else { b'}' };
                let (mut items, mut members) = (Vec::new(), Vec::new());
                *at += 1;
                while text[*at] != close {
                    if text[*at] == b',' {
                        *at += 1;
                    }
                    if open == b'[' {
                        items.push(Self::read(text, at));
                    } else {
                        let key = scalar(at);
                        assert_eq!(text[*at], b':');
                        *at += 1;
                        members.push((key, Self::read(text, at)));
                    }
                }
                *at += 1;
                if open == b'[' {
                    Self::List(items)
                } else {
                    Self::Map(members)
                }
            }
            _ => Self::Scalar(scalar(at)),
        }
    }

    /// The value on one line.
    fn flat(&self) -> String {
        match self {
            Self::Scalar(text) => text.clone(),
            Self::List(items) => {
                let items = items.iter().map(Self::flat).collect::<Vec<_>>();
                format!("[{}]", items.join(", "))
            }
            Self::Map(members) => {
                let members = members
                    .iter()
                    .map(|(key, value)| format!("{key}: {}", value.flat()))
                    .collect::<Vec<_>>();
                format!("{{{}}}", members.join(", "))
            }
        }
    }

    /// Write the value at `indent`, after `used` columns of its line: on
    /// that line when it fits in [`LINE`] columns. Otherwise its members
    /// follow on lines of their own, as many to a line as fit; a list's
    /// strings, lists and maps, and a member that does not fit a line, each
    /// start their own.
    fn write(&self, indent: usize, used: usize, out: &mut String) {
        let flat = self.flat();
        let (members, open, close): (Vec<(String, &Self)>, _, _) = match self {
            Self::List(items) if used + flat.len() > LINE => (
                items.iter().map(|item| (String::new(), item)).collect(),
                '[',
                ']',
            ),
            Self::Map(members) if used + flat.len() > LINE => (
                members
                    .iter()
                    .map(|(key, value)| (format!("{key}: "), value))
                    .collect(),
                '{',
                '}',
            ),
            _ => {
                out.push_str(&flat);
                return;
            }
        };
        out.push(open);
        let inner = indent + 2;
        // The columns written on the current line; past the line's end when
        // the next member must start another.
        let mut column = LINE;
        for (index, (key, value)) in members.iter().enumerate() {
            let text = format!("{key}{}", value.flat());
            let together = matches!(self, Self::Map(_))
                || matches!(value, Self::Scalar(text) if !text.starts_with('"'));
            // A comma may follow the member on its line.
            if together && column + text.len() + 2 <= LINE {
                out.push(' ');
                out.push_str(&text);
                column += text.len() + 1;
            } else {
                out.push('\n');
                out.push_str(&" ".repeat(inner));
                if together && inner + text.len() < LINE {
                    out.push_str(&text);
                    column = inner + text.len();
                } else {
                    out.push_str(key);
                    value.write(inner, inner + key.len() + 1, out);
                    column = LINE;
                }
            }
            if index + 1 < members.len() {
                out.push(',');
                column += 1;
            }
        }
        out.push('\n');
        out.push_str(&" ".repeat(indent));
        out.push(close);
    }
}

/// `fixture` as the file's text.
fn written(fixture: &Fixture) -> String {
    let compact = serde_json::to_string(fixture).unwrap();
    let mut text = String::new();
    Node::read(compact.as_bytes(), &mut 0).write(0, 0, &mut text);
    text.push('\n');
    text
}

#[test]
fn the_shared_fixture_evaluates_as_recorded() {
    let update = std::env::var_os(UPDATE).is_some();
    let kept = std::fs::read_to_string(FILE).unwrap();
    let mut fixture: Fixture = serde_json::from_str(&kept).unwrap();
    assert_eq!(fixture.schema_version, 1);

    let mono = Built::of("mono", &fixture, &fixture.sets.mono);
    let bayer = Built::of("bayer", &fixture, &fixture.sets.bayer);
    let made = [
        (&mono, mono.expected(&fixture)),
        (&bayer, bayer.expected(&fixture)),
    ];
    let peak_bytes = made[0].1.memory.peak_bytes;
    let refusals = fixture
        .refusals
        .iter()
        .map(|refusal| {
            let error = refused(&fixture, &mono, peak_bytes, refusal);
            assert_eq!(kind(&error), refusal.kind, "{}: {error}", refusal.name);
            error.to_string()
        })
        .collect::<Vec<_>>();

    if update {
        let [(_, mono_expected), (_, bayer_expected)] = made;
        fixture.sets.mono.frames = mono.records;
        fixture.sets.mono.expected = Some(mono_expected);
        fixture.sets.bayer.frames = bayer.records;
        fixture.sets.bayer.expected = Some(bayer_expected);
        for (refusal, message) in fixture.refusals.iter_mut().zip(refusals) {
            refusal.message = message;
        }
        let text = written(&fixture);
        // What is written reads back as what was made.
        assert_eq!(
            as_written(&serde_json::from_str::<Fixture>(&text).unwrap()),
            as_written(&fixture)
        );
        std::fs::write(FILE, text).unwrap();
        return;
    }

    let mut found = Vec::new();
    let sets = [&fixture.sets.mono, &fixture.sets.bayer];
    for ((built, expected), set) in made.iter().zip(sets) {
        let path = format!("sets.{}", built.name);
        differences(
            &format!("{path}.frames"),
            &as_written(&built.records),
            &as_written(&set.frames),
            fixture.relative_tolerance,
            &mut found,
        );
        match &set.expected {
            Some(recorded) => differences(
                &format!("{path}.expected"),
                &as_written(expected),
                &as_written(recorded),
                fixture.relative_tolerance,
                &mut found,
            ),
            None => found.push(format!("{path}.expected: nothing is recorded")),
        }
    }
    for (index, (refusal, message)) in fixture.refusals.iter().zip(&refusals).enumerate() {
        if &refusal.message != message {
            found.push(format!(
                "refusals[{index}].message: \"{message}\" made, \"{}\" recorded",
                refusal.message
            ));
        }
    }
    assert!(
        found.is_empty(),
        "the core no longer makes what {FILE} records:\n  {}\nIf the drizzle's output was meant \
         to change, follow AGENTS.md on output versions first; then record it with \
         `{UPDATE}=1 cargo test -p seiza-stacking --test drizzle_evaluation fixture` and commit \
         the file.",
        found.join("\n  ")
    );
    // The file is kept as the recording writes it, so a recording changes
    // only what the core changed.
    assert!(
        kept.replace("\r\n", "\n") == written(&fixture),
        "{FILE} is not laid out as a recording writes it: run `{UPDATE}=1 cargo test -p \
         seiza-stacking --test drizzle_evaluation fixture` and commit the file"
    );
}

/// The comparison a held fixture is given: whole numbers and fractions
/// exactly, other numbers within the tolerance, and a missing or extra
/// member named.
#[test]
fn a_recorded_number_is_held_by_its_kind() {
    let recorded = serde_json::json!({
        "pixels": 100,
        "weight_sum": 1000.0,
        "interior_hole_fraction": 0.25,
        "histogram_nonzero": [[3, 0.5]],
        "fwhm_pixels": null,
        "region": "sky"
    });
    let different = |computed: Value| {
        let mut found = Vec::new();
        differences("expected", &computed, &recorded, 1.0e-6, &mut found);
        found
    };
    let with = |key: &str, value: Value| {
        let mut computed = recorded.clone();
        computed[key] = value;
        computed
    };
    assert_eq!(different(recorded.clone()), Vec::<String>::new());
    assert!(different(with("weight_sum", 1000.0009.into())).is_empty());
    assert_eq!(
        different(with("weight_sum", 1000.002.into())),
        ["expected.weight_sum: 1000.002 made, 1000 recorded"]
    );
    assert_eq!(different(with("pixels", 101.into())).len(), 1);
    // A whole number is not a number with a fraction part that happens to
    // be whole.
    assert_eq!(different(with("pixels", 100.0.into())).len(), 1);
    assert_eq!(
        different(with("interior_hole_fraction", 0.250_000_000_1.into())).len(),
        1
    );
    assert!(
        different(with(
            "histogram_nonzero",
            serde_json::json!([[3, 0.500_000_1]])
        ))
        .is_empty()
    );
    assert_eq!(
        different(with("histogram_nonzero", serde_json::json!([[4, 0.5]]))).len(),
        1
    );
    assert_eq!(different(with("fwhm_pixels", 2.5.into())).len(), 1);
    assert_eq!(different(with("region", "edge".into())).len(), 1);
    assert_eq!(
        different(with("extra", 1.into())),
        ["expected.extra: not recorded"]
    );
    let mut missing = recorded.clone();
    missing.as_object_mut().unwrap().remove("pixels");
    assert_eq!(
        different(missing),
        ["expected.pixels: recorded, no longer made"]
    );
}

/// The file's layout loses nothing: what is written reads back as the same
/// JSON. A value that fits stays on its line; a longer one breaks, with a
/// map's members and a list's numbers gathered on lines and a list's strings
/// one to a line.
#[test]
fn the_written_layout_reads_back() {
    let compact = concat!(
        r#"{"a":[1,2.5,null],"b":{"text":"a \"quoted\" word, [x] {y}","deep":[{"k":[]},{}]},"#,
        r#""lines":["0123456789012345678901234567890123456789","short","#,
        r#""0123456789012345678901234567890123456789","also short"],"#,
        r#""numbers":[1000000000,1000000001,1000000002,1000000003,1000000004,1000000005,"#,
        r#"1000000006,1000000007,1000000008,1000000009]}"#
    );
    let mut text = String::new();
    Node::read(compact.as_bytes(), &mut 0).write(0, 0, &mut text);
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        serde_json::from_str::<Value>(compact).unwrap()
    );
    let expected = concat!(
        "{\n",
        r#"  "a": [1, 2.5, null], "b": {"text": "a \"quoted\" word, [x] {y}", "deep": [{"k": []}, {}]},"#,
        "\n",
        "  \"lines\": [\n",
        "    \"0123456789012345678901234567890123456789\",\n",
        "    \"short\",\n",
        "    \"0123456789012345678901234567890123456789\",\n",
        "    \"also short\"\n",
        "  ],\n",
        "  \"numbers\": [\n",
        "    1000000000, 1000000001, 1000000002, 1000000003, 1000000004, 1000000005, 1000000006,",
        " 1000000007,\n",
        "    1000000008, 1000000009\n",
        "  ]\n",
        "}"
    );
    assert_eq!(text, expected);
    assert!(text.lines().all(|line| line.len() <= LINE), "{text}");
}
