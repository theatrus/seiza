//! The geometry analysis: sampling phases and predicted coverage.
//!
//! Through the public API alone. A prediction is held to the weights an
//! evaluation of the same plan returns for constant frames with nothing
//! rejected, counted again here by the definitions the fields give.

use crate::frames::{
    Field, Frames, Geometry, RGGB, SHIFTS, Source, frames, moved, rotated, shifted, warped,
};
use crate::parity::{candidate, region};
use seiza_stacking::{
    BatchStackOptions, BayerLayout, CancelSignal, DRIZZLE_PHASE_BINS, DrizzleChannelCoverage,
    DrizzleChannelPhases, DrizzleEvaluation, DrizzleEvaluationMemory, DrizzleEvaluationPlan,
    DrizzleFrameMeasure, DrizzleGeometry, DrizzleGeometryOptions, DrizzleOptions,
    DrizzleSourceFrame, DrizzleUnsupported, Error, LinearImage, MasterRejectionOptions,
    NormalizationMap, ReferenceRegion, RegisteredFrameMapping, SimilarityTransform,
    analyze_drizzle_geometry, evaluate_drizzle_candidates,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Frames as a plan describes them, with no pixel made: all a geometry
/// analysis takes.
struct Described {
    mappings: Vec<RegisteredFrameMapping>,
    /// Each source's width and height.
    size: (usize, usize),
    layout: Option<BayerLayout>,
}

impl Described {
    /// `field`'s frames under `geometry`, mapped as [`frames`] maps them.
    fn of(field: &Field, geometry: impl Fn(usize) -> Geometry) -> Self {
        let channels = field.source.channels();
        let canvas = LinearImage::new(
            field.width,
            field.height,
            channels,
            vec![0.0; field.width * field.height * channels],
        )
        .unwrap();
        let mappings = (0..field.frames)
            .map(|frame| {
                let (transform, warp) = geometry(frame);
                let mut mapping = RegisteredFrameMapping::new(
                    field.width,
                    field.height,
                    transform,
                    NormalizationMap::identity(&canvas),
                )
                .unwrap();
                mapping.set_warp(warp).unwrap();
                mapping
            })
            .collect();
        Self {
            mappings,
            size: (field.source_width, field.source_height),
            layout: field.source.layout(),
        }
    }

    /// Monochrome frames the size of their `width` by `height` reference,
    /// each carried onto it by its entry of `offsets`.
    fn mono(width: usize, height: usize, offsets: &[(f64, f64)]) -> Self {
        let field = Field {
            frames: offsets.len(),
            ..Field::default().sized(width, height)
        };
        Self::of(&field, moved(offsets))
    }

    /// RGGB mosaics the size of their `width` by `height` reference, each
    /// carried onto it by its entry of `offsets`.
    fn mosaics(width: usize, height: usize, offsets: &[(f64, f64)]) -> Self {
        let field = Field {
            frames: offsets.len(),
            ..Field::of(Source::Bayer(RGGB)).sized(width, height)
        };
        Self::of(&field, moved(offsets))
    }

    fn frames(&self) -> Vec<DrizzleSourceFrame<'_>> {
        self.mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: self.size.0,
                height: self.size.1,
                layout: self.layout,
            })
            .collect()
    }

    fn analyze(
        &self,
        candidates: &[DrizzleOptions],
        regions: &[ReferenceRegion],
        options: &DrizzleGeometryOptions<'_>,
    ) -> DrizzleGeometry {
        analyzed(&self.frames(), candidates, regions, options)
    }
}

fn analyzed(
    frames: &[DrizzleSourceFrame<'_>],
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
    options: &DrizzleGeometryOptions<'_>,
) -> DrizzleGeometry {
    let plan = DrizzleEvaluationPlan {
        frames,
        candidates,
        regions,
        memory_budget_bytes: None,
    };
    analyze_drizzle_geometry(&plan, options).unwrap()
}

/// A histogram of `bins` bins along each axis with `fractions` at their
/// (x, y) bins and 0 elsewhere.
fn histogram(bins: usize, fractions: &[((usize, usize), f64)]) -> Vec<f64> {
    let mut histogram = vec![0.0; bins * bins];
    for &((x, y), fraction) in fractions {
        histogram[y * bins + x] = fraction;
    }
    histogram
}

/// An evaluation of `built`'s plan with every source and registered frame
/// of ones and nothing rejected: the drizzle a geometry analysis predicts
/// the weights of.
fn constant_field(
    built: &Frames,
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
) -> DrizzleEvaluation {
    let mut constant = built.clone();
    for image in constant.sources.iter_mut().chain(&mut constant.registered) {
        image.data.fill(1.0);
    }
    let stack = BatchStackOptions {
        rejection: MasterRejectionOptions {
            low_sigma: 1.0e9,
            high_sigma: 1.0e9,
        },
        ..constant.stack()
    };
    evaluated(&constant, &stack, candidates, regions)
}

fn evaluated(
    built: &Frames,
    stack: &BatchStackOptions,
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
) -> DrizzleEvaluation {
    evaluate_drizzle_candidates(
        &DrizzleEvaluationPlan {
            frames: &built.descriptions(),
            candidates,
            regions,
            memory_budget_bytes: None,
        },
        stack,
        |index| Ok(built.registered[index].clone()),
        |index| Ok(built.source(index)),
        |_, _, _| {},
    )
    .unwrap()
}

/// Whether `frame`'s source holds reference position `(x, y)`: within half
/// a pixel of one of its pixels' centres.
fn holds(frame: &DrizzleSourceFrame<'_>, x: f64, y: f64) -> bool {
    let (source_x, source_y) = match frame.mapping.warp() {
        Some(warp) => warp.apply(x, y),
        None => frame.mapping.transform().inverse_apply(x, y),
    };
    (-0.5..frame.width as f64 - 0.5).contains(&source_x)
        && (-0.5..frame.height as f64 - 0.5).contains(&source_y)
}

/// A part of a drizzle's weights, in their own pixels: left, top, right and
/// bottom, the last two past the end.
type Part = (usize, usize, usize, usize);

/// One channel's coverage as [`DrizzleChannelCoverage`]'s fields define it,
/// counted from `weight`, a drizzle's weights over `region` at `scale`:
/// every pixel without weight is a hole, inside the field when a frame with
/// a weight in the channel holds its centre; the quantiles are nearest
/// ranks over the weights above 0 and a 0 for each hole inside the field.
fn recounted(
    weight: &LinearImage,
    channel: usize,
    scale: u32,
    region: ReferenceRegion,
    frames: &[DrizzleSourceFrame<'_>],
    frame_weights: Option<&[Vec<f32>]>,
) -> DrizzleChannelCoverage {
    let whole = (0, 0, weight.width, weight.height);
    let part = counted(weight, channel, scale, region, frames, frame_weights, whole);
    let mut field = part.field;
    field.sort_by(f32::total_cmp);
    // The value at place `ceil(n / parts)` of `n`, counting from 1.
    let at_rank = |parts: usize| {
        (!field.is_empty()).then(|| f64::from(field[field.len().div_ceil(parts) - 1]))
    };
    let pixels = part.pixels as f64;
    let (interior, boundary) = (part.interior as f64 / pixels, part.boundary as f64 / pixels);
    DrizzleChannelCoverage {
        pixels: part.pixels,
        zero_weight_fraction: interior + boundary,
        zero_weight_fraction_error: 0.0,
        interior_hole_fraction: interior,
        interior_hole_fraction_error: 0.0,
        boundary_hole_fraction: boundary,
        boundary_hole_fraction_error: 0.0,
        weight_median: at_rank(2),
        weight_lower_decile: at_rank(10),
    }
}

/// What one part of a channel's weights holds.
struct Counted {
    /// Its holes inside the field.
    interior: u64,
    /// Its holes outside every sensor.
    boundary: u64,
    pixels: u64,
    /// The weights above 0, and a 0 for each hole inside the field.
    field: Vec<f32>,
}

/// Count `part` of `weight`, which holds `region` at `scale`.
fn counted(
    weight: &LinearImage,
    channel: usize,
    scale: u32,
    region: ReferenceRegion,
    frames: &[DrizzleSourceFrame<'_>],
    frame_weights: Option<&[Vec<f32>]>,
    (left, top, right, bottom): Part,
) -> Counted {
    let grid = scale as usize;
    assert_eq!(
        (weight.width, weight.height),
        (region.width * grid, region.height * grid)
    );
    let mut part = Counted {
        interior: 0,
        boundary: 0,
        pixels: ((right - left) * (bottom - top)) as u64,
        field: Vec::new(),
    };
    for output_y in top..bottom {
        for output_x in left..right {
            let value =
                weight.data[(output_y * weight.width + output_x) * weight.channels + channel];
            if value > 0.0 {
                part.field.push(value);
                continue;
            }
            assert_eq!(value, 0.0);
            let centre = |origin: usize, output: usize| {
                ((origin * grid + output) as f64 + 0.5) / f64::from(scale) - 0.5
            };
            let (x, y) = (centre(region.x, output_x), centre(region.y, output_y));
            let inside = frames.iter().enumerate().any(|(index, frame)| {
                frame_weights.is_none_or(|weights| weights[index][channel] > 0.0)
                    && holds(frame, x, y)
            });
            if inside {
                part.interior += 1;
                part.field.push(0.0);
            } else {
                part.boundary += 1;
            }
        }
    }
    part
}

/// The pixels `coverage` gives no weight: its fraction of them as a count.
fn unweighed(coverage: &DrizzleChannelCoverage) -> u64 {
    (coverage.zero_weight_fraction * coverage.pixels as f64).round() as u64
}

/// The samples of `image` in `channel` that are NaN.
fn uncovered(image: &LinearImage, channel: usize) -> u64 {
    image
        .data
        .iter()
        .skip(channel)
        .step_by(image.channels)
        .filter(|sample| sample.is_nan())
        .count() as u64
}

#[test]
fn whole_pixel_shifts_share_one_phase() {
    // Eight frames at whole pixels, each a ten-millionth of a pixel off, as
    // a registration leaves them.
    let jitter = 1.0e-7;
    let offsets = [
        (0.0, 0.0),
        (1.0 + jitter, 0.0),
        (2.0 - jitter, -1.0 + jitter),
        (-3.0, 2.0 - jitter),
        (5.0 + jitter, 5.0 + jitter),
        (-jitter, -4.0),
        (-2.0 - jitter, -2.0 + jitter),
        (3.0, 1.0 + jitter),
    ];
    let geometry = Described::mono(96, 80, &offsets).analyze(
        &[],
        &[region(20, 20, 40, 30)],
        &Default::default(),
    );
    assert_eq!(
        (
            geometry.reference_width,
            geometry.reference_height,
            geometry.channels
        ),
        (96, 80, 1)
    );
    let sampling = &geometry.regions[0];
    assert_eq!(sampling.region, region(20, 20, 40, 30));
    assert_eq!(sampling.reaching_frames, 8);
    assert!(sampling.coverage.is_empty());
    assert_eq!(
        sampling.phases,
        [DrizzleChannelPhases {
            period_pixels: 1,
            bins_per_pixel: DRIZZLE_PHASE_BINS,
            histogram: histogram(12, &[((0, 0), 1.0)]),
            total_weight: 8.0,
            contributing_frames: 8,
            distinct_phases: vec![1; 9],
            distinct_phases_minimum: 1,
        }]
    );
}

#[test]
fn a_half_pixel_dither_has_four_phases_in_known_bins() {
    // The four half-pixel positions, twice.
    let offsets = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)].repeat(2);
    let geometry = Described::mono(96, 80, &offsets).analyze(
        &[candidate(2, Some(0.5)), candidate(1, Some(0.5))],
        &[region(20, 20, 40, 30)],
        &Default::default(),
    );
    let sampling = &geometry.regions[0];
    assert_eq!(
        sampling.phases,
        [DrizzleChannelPhases {
            period_pixels: 1,
            bins_per_pixel: 12,
            histogram: histogram(
                12,
                &[
                    ((0, 0), 0.25),
                    ((6, 0), 0.25),
                    ((0, 6), 0.25),
                    ((6, 6), 0.25)
                ]
            ),
            total_weight: 8.0,
            contributing_frames: 8,
            distinct_phases: vec![4; 9],
            distinct_phases_minimum: 4,
        }]
    );
    // At twice the scale a drop of half a source pixel is one output pixel
    // wide, and the four positions lie one output pixel apart: every output
    // pixel takes a quarter of a drop from each of the eight frames.
    let fine = sampling.coverage[0].channels[0];
    assert_eq!(fine.pixels, 80 * 60);
    assert_eq!(fine.zero_weight_fraction, 0.0);
    assert_eq!(
        (fine.weight_median, fine.weight_lower_decile),
        (Some(2.0), Some(2.0))
    );
    // At the reference's scale the same drops fall between the pixels: a
    // frame on the grid fills a quarter of each pixel, and a frame half a
    // pixel off fills a quarter shared between two or four.
    let coarse = sampling.coverage[1].channels[0];
    assert_eq!(coarse.zero_weight_fraction, 0.0);
    assert_eq!(
        (coarse.weight_median, coarse.weight_lower_decile),
        (Some(2.0), Some(2.0))
    );
}

#[test]
fn frame_weights_weigh_the_histogram_and_the_prediction() {
    let built = frames(
        &Field {
            frames: 3,
            trail: None,
            weights: Some(vec![vec![1.0], vec![3.0], vec![0.5]]),
            ..Field::default().sized(96, 80)
        },
        moved(&[(0.0, 0.0), (0.5, 0.0), (0.0, 0.25)]),
        |_| 1.0,
    );
    let weights = built.field.weights.clone().unwrap();
    let options = DrizzleGeometryOptions {
        frame_weights: Some(&weights),
        ..Default::default()
    };
    let candidates = [candidate(1, Some(1.0)), candidate(2, Some(0.6))];
    let regions = [region(20, 20, 40, 30), region(0, 0, 96, 80)];
    let descriptions = built.descriptions();
    let geometry = analyzed(&descriptions, &candidates, &regions, &options);
    // Each frame's share of the weight, 1 and 3 and a half of 4.5, in the
    // bin of its own position.
    assert_eq!(
        geometry.regions[0].phases,
        [DrizzleChannelPhases {
            period_pixels: 1,
            bins_per_pixel: 12,
            histogram: histogram(
                12,
                &[
                    ((0, 0), 1.0 / 4.5),
                    ((6, 0), 3.0 / 4.5),
                    ((0, 3), 0.5 / 4.5)
                ]
            ),
            total_weight: 4.5,
            contributing_frames: 3,
            distinct_phases: vec![3; 9],
            distinct_phases_minimum: 3,
        }]
    );
    // Full drops at the reference's scale, away from the edges: every pixel
    // takes each frame's whole weight.
    let unit = geometry.regions[0].coverage[0].channels[0];
    assert_eq!(
        (unit.weight_median, unit.weight_lower_decile),
        (Some(4.5), Some(4.5))
    );
    // And the weighted prediction is the weighted drizzle's coverage.
    let evaluation = constant_field(&built, &candidates, &regions);
    for (place, candidate) in candidates.iter().enumerate() {
        for (index, &region) in regions.iter().enumerate() {
            let weight = &evaluation.result(place, index).unwrap().weight;
            assert_eq!(
                geometry.regions[index].coverage[place].channels,
                [recounted(
                    weight,
                    0,
                    candidate.scale,
                    region,
                    &descriptions,
                    Some(&weights)
                )],
                "{candidate:?}, {region:?}"
            );
        }
    }

    // A frame without weight still reaches the region, and counts for
    // nothing in it.
    let weights = vec![vec![1.0], vec![0.0], vec![0.0]];
    let options = DrizzleGeometryOptions {
        frame_weights: Some(&weights),
        ..Default::default()
    };
    let sampling = &analyzed(&descriptions, &[], &regions[..1], &options).regions[0];
    assert_eq!(sampling.reaching_frames, 3);
    assert_eq!(sampling.phases[0].contributing_frames, 1);
    assert_eq!(sampling.phases[0].total_weight, 1.0);
    assert_eq!(
        sampling.phases[0].histogram,
        histogram(12, &[((0, 0), 1.0)])
    );
    assert_eq!(sampling.phases[0].distinct_phases, [1; 9]);
}

/// A turn by `radians` about `centre`, with nothing else moved.
fn turned(radians: f64, centre: (f64, f64)) -> SimilarityTransform {
    let (sine, cosine) = radians.sin_cos();
    SimilarityTransform {
        scale: 1.0,
        rotation_radians: radians,
        translation_x: centre.0 - (cosine * centre.0 - sine * centre.1),
        translation_y: centre.1 - (sine * centre.0 + cosine * centre.1),
    }
}

#[test]
fn rotation_changes_the_phases_across_a_region() {
    // The second frame is turned by a hundredth of a radian about the
    // middle of the 101 by 101 grid, (50, 50): there its pixels lie on the
    // first frame's, and 40 pixels away along an axis they lie 0.4 of a
    // pixel off.
    let field = Field {
        frames: 2,
        trail: None,
        ..Field::default().sized(101, 101)
    };
    let geometry = |frame: usize| (turned(0.01 * frame as f64, (50.0, 50.0)), None);
    let described = Described::of(&field, geometry);
    let sampling = &described
        .analyze(&[], &[region(10, 10, 81, 81)], &Default::default())
        .regions[0];
    assert_eq!(sampling.reaching_frames, 2);
    let phases = &sampling.phases[0];
    // One position at the centre probe, two at each of the eight others.
    assert_eq!(phases.distinct_phases, [2, 2, 2, 2, 1, 2, 2, 2, 2]);
    assert_eq!(phases.distinct_phases_minimum, 1);
    assert_ne!(phases.distinct_phases[4], phases.distinct_phases[0]);
    assert_eq!(phases.contributing_frames, 2);
    assert_eq!(phases.total_weight, 2.0);
    // The unmoved frame at all nine probes and the turned one at the
    // centre are in bin 0: ten of eighteen samples.
    assert!((phases.histogram[0] - 10.0 / 18.0).abs() < 1.0e-12);
    assert!((phases.histogram.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);

    // A smaller region about the middle sees one position everywhere: the
    // frames lie less than half a bin apart four pixels out.
    let sampling = &described
        .analyze(&[], &[region(46, 46, 9, 9)], &Default::default())
        .regions[0];
    assert_eq!(sampling.phases[0].distinct_phases, [1; 9]);
}

#[test]
fn a_mosaic_s_weak_colour_is_reported_alone() {
    // RGGB mosaics at even whole shifts: every frame's red photosites lie
    // on the same quarter of the reference pixels, its blue ones on
    // another, and its green ones on the other half.
    let even = [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (-2.0, 2.0), (4.0, -2.0)];
    let field = Field {
        frames: even.len(),
        trail: None,
        ..Field::of(Source::Bayer(RGGB)).sized(96, 80)
    };
    let built = frames(&field, moved(&even), |_| 1.0);
    let descriptions = built.descriptions();
    let candidates = [candidate(2, Some(0.6)), candidate(1, Some(0.6))];
    let regions = [region(16, 16, 32, 32)];
    let geometry = analyzed(&descriptions, &candidates, &regions, &Default::default());
    let sampling = &geometry.regions[0];
    assert_eq!(geometry.channels, 3);
    assert_eq!(sampling.reaching_frames, 5);
    for (phases, positions) in sampling.phases.iter().zip([1, 2, 1]) {
        assert_eq!(phases.period_pixels, 2);
        assert_eq!(phases.bins_per_pixel, 12);
        assert_eq!(phases.histogram.len(), 24 * 24);
        assert_eq!(phases.contributing_frames, 5);
        assert_eq!(phases.distinct_phases, [positions; 9]);
    }
    assert_eq!(
        sampling.phases[0].histogram,
        histogram(24, &[((0, 0), 1.0)])
    );
    assert_eq!(
        sampling.phases[1].histogram,
        histogram(24, &[((12, 0), 0.5), ((0, 12), 0.5)])
    );
    assert_eq!(
        sampling.phases[2].histogram,
        histogram(24, &[((12, 12), 1.0)])
    );

    // At twice the scale a drop no wider than a source pixel stays on the
    // four output pixels of its own reference pixel: red and blue leave
    // three quarters of the region without weight and green a half, all of
    // it inside the field. The constant field's drizzle leaves as many NaN.
    let evaluation = constant_field(&built, &candidates, &regions);
    let fine = &sampling.coverage[0];
    assert_eq!(
        (fine.monochrome_drop_shrink, fine.bayer_drop_shrink),
        (None, Some(0.6))
    );
    let drizzle = evaluation.result(0, 0).unwrap();
    for (channel, holes) in [0.75, 0.5, 0.75].into_iter().enumerate() {
        let coverage = fine.channels[channel];
        assert_eq!(coverage.pixels, 64 * 64);
        assert_eq!(coverage.interior_hole_fraction, holes);
        assert_eq!(coverage.boundary_hole_fraction, 0.0);
        assert_eq!(coverage.zero_weight_fraction, holes);
        assert_eq!(uncovered(&drizzle.image, channel), unweighed(&coverage));
        assert_eq!(
            coverage,
            recounted(&drizzle.weight, channel, 2, regions[0], &descriptions, None)
        );
    }
    // At the reference's scale the same frames leave the same pixels
    // without a colour.
    let coarse = &sampling.coverage[1];
    let drizzle = evaluation.result(1, 0).unwrap();
    for (channel, holes) in [0.75, 0.5, 0.75].into_iter().enumerate() {
        assert_eq!(coarse.channels[channel].interior_hole_fraction, holes);
        assert_eq!(
            coarse.channels[channel],
            recounted(&drizzle.weight, channel, 1, regions[0], &descriptions, None)
        );
    }

    // Mosaics a pixel apart along the rows give green every pixel, and red
    // and blue every other row: the weak colours are reported, and green is
    // not.
    let along = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)];
    let geometry =
        Described::mosaics(96, 80, &along).analyze(&candidates[..1], &regions, &Default::default());
    let sampling = &geometry.regions[0];
    assert_eq!(
        sampling
            .phases
            .iter()
            .map(|phases| phases.distinct_phases_minimum)
            .collect::<Vec<_>>(),
        [2, 4, 2]
    );
    let holes = sampling.coverage[0]
        .channels
        .iter()
        .map(|channel| {
            (
                channel.interior_hole_fraction,
                channel.boundary_hole_fraction,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(holes, [(0.5, 0.0), (0.0, 0.0), (0.5, 0.0)]);
}

/// The fixtures a prediction is held to a drizzle on: their name and
/// frames, on a 96 by 80 reference.
fn fixtures() -> Vec<(&'static str, Frames)> {
    let mono = Field {
        trail: None,
        ..Field::default().sized(96, 80)
    };
    let colour = Field {
        normalize: true,
        weights: Some(
            (0..8)
                .map(|frame| {
                    let frame = frame as f32;
                    vec![1.0 + 0.1 * frame, 2.0 - 0.2 * frame, 0.5 + 0.05 * frame]
                })
                .collect(),
        ),
        ..Field::of(Source::Colour).sized(96, 80)
    };
    let mosaic = Field {
        trail: None,
        ..Field::of(Source::Bayer(RGGB)).sized(96, 80)
    };
    // Four frames smaller than the reference, which leave its first seven
    // columns, its last three and its last three rows to no sensor.
    let short = Field {
        frames: 4,
        source_width: 84,
        source_height: 72,
        ..mono.clone()
    };
    let inset = [(7.0, 0.0), (7.5, 0.5), (8.25, 1.75), (9.0, 5.5)];
    vec![
        ("shifted", frames(&mono, shifted, |_| 1.0)),
        (
            "rotated, weighted and normalized",
            frames(&colour, rotated(&colour), |frame| 1.0 + 0.05 * frame as f32),
        ),
        ("warped mosaic", frames(&mosaic, warped(&mosaic), |_| 1.0)),
        ("short of the edges", frames(&short, moved(&inset), |_| 1.0)),
    ]
}

#[test]
fn predicted_coverage_is_a_constant_field_s_coverage() {
    let candidates = [
        candidate(1, Some(0.6)),
        candidate(1, Some(0.85)),
        candidate(1, Some(1.0)),
        candidate(2, Some(0.6)),
        candidate(2, Some(0.85)),
        candidate(2, Some(1.0)),
        candidate(3, None),
        candidate(4, None),
        candidate(3, Some(0.3)),
    ];
    let regions = [
        region(0, 0, 96, 80),
        region(27, 3, 11, 9),
        region(30, 30, 40, 40),
        region(0, 20, 12, 40),
        region(91, 76, 5, 4),
    ];
    // What the fixtures show between them, so that no comparison below is
    // of nothing with nothing.
    let (mut interior, mut boundary, mut uneven) = (false, false, false);
    for (name, built) in fixtures() {
        let descriptions = built.descriptions();
        let weights = built.field.weights.as_deref();
        let options = DrizzleGeometryOptions {
            frame_weights: weights,
            ..Default::default()
        };
        let geometry = analyzed(&descriptions, &candidates, &regions, &options);
        let evaluation = constant_field(&built, &candidates, &regions);
        let (_, _, channels) = built.reference();
        assert_eq!(geometry.channels, channels);
        assert_eq!(geometry.regions.len(), regions.len());
        for (index, &region) in regions.iter().enumerate() {
            let sampling = &geometry.regions[index];
            assert_eq!(sampling.region, region);
            assert_eq!(sampling.coverage.len(), candidates.len());
            for (place, candidate) in candidates.iter().enumerate() {
                let what = format!("{name}, {candidate:?}, {region:?}");
                let coverage = &sampling.coverage[place];
                let drizzled = &evaluation.candidates[place];
                assert_eq!(coverage.options, *candidate, "{what}");
                assert_eq!(
                    (coverage.monochrome_drop_shrink, coverage.bayer_drop_shrink),
                    (drizzled.monochrome_drop_shrink, drizzled.bayer_drop_shrink),
                    "{what}"
                );
                assert_eq!(coverage.evaluated_tiles, coverage.total_tiles, "{what}");
                let drizzle = evaluation.result(place, index).unwrap();
                assert_eq!(coverage.channels.len(), channels, "{what}");
                for (channel, predicted) in coverage.channels.iter().enumerate() {
                    let counted = recounted(
                        &drizzle.weight,
                        channel,
                        candidate.scale,
                        region,
                        &descriptions,
                        weights,
                    );
                    assert_eq!(*predicted, counted, "{what}, channel {channel}");
                    // What has no weight is what the drizzle left NaN.
                    assert_eq!(
                        uncovered(&drizzle.image, channel),
                        unweighed(predicted),
                        "{what}, channel {channel}"
                    );
                    interior |= predicted.interior_hole_fraction > 0.0;
                    boundary |= predicted.boundary_hole_fraction > 0.0;
                    uneven |= predicted.weight_lower_decile < predicted.weight_median;
                }
            }
        }
    }
    assert!(interior && boundary && uneven);
}

#[test]
fn rejection_leaves_less_coverage_than_predicted() {
    // Frame 3 carries a bright trail along source row 40, which the
    // integration rejects. The prediction knows nothing of it.
    let settings = [candidate(2, Some(0.6))];
    for source in [Source::Mono, Source::Bayer(RGGB)] {
        let field = Field {
            trail: Some((3, 40)),
            ..Field::of(source).sized(96, 80)
        };
        let built = frames(&field, shifted, |_| 1.0);
        let descriptions = built.descriptions();
        let predicted = constant_field(&built, &settings, &[]);
        let predicted = predicted.result(0, 0).unwrap();
        let actual = evaluated(&built, &built.stack(), &settings, &[]);
        let actual = actual.result(0, 0).unwrap();
        let geometry = analyzed(&descriptions, &settings, &[], &Default::default());
        let channels = source.channels();

        // A drizzle never has more weight than predicted.
        assert!(
            actual
                .weight
                .data
                .iter()
                .zip(&predicted.weight.data)
                .all(|(actual, predicted)| actual <= predicted),
            "{source:?}"
        );
        // The trail's drops are missing. Frame 3 lies 1.2 pixels up, so its
        // row 40 falls on reference row 38.8: output rows 78 and 79.
        let lost = |row: usize, column: usize, channel: usize| {
            let at = (row * actual.weight.width + column) * channels + channel;
            actual.weight.data[at] < predicted.weight.data[at]
        };
        for column in 16..176 {
            assert!(
                (0..channels).any(|channel| lost(78, column, channel) || lost(79, column, channel)),
                "{source:?}, column {column}"
            );
        }

        // So the prediction is of at most the holes a drizzle has.
        for channel in 0..channels {
            let coverage = geometry.regions[0].coverage[0].channels[channel];
            let predicted_holes = uncovered(&predicted.image, channel);
            assert_eq!(unweighed(&coverage), predicted_holes);
            assert!(
                uncovered(&actual.image, channel) >= predicted_holes,
                "{source:?}, channel {channel}"
            );
        }
        // A monochrome field this well covered has no hole either way. A
        // mosaic has red and blue holes the trail's drops alone would have
        // filled: the drizzle has more of them than predicted.
        let holes =
            |drizzle: &LinearImage| (0..channels).map(|c| uncovered(drizzle, c)).sum::<u64>();
        let (predicted, actual) = (holes(&predicted.image), holes(&actual.image));
        match source {
            Source::Mono => assert_eq!((predicted, actual), (0, 0)),
            _ => assert!(
                predicted > 0 && actual > predicted,
                "{predicted} predicted, {actual} drizzled"
            ),
        }
    }
}

#[test]
fn holes_outside_every_sensor_are_boundary_holes() {
    // Two frames, both two pixels to the right of the reference: its first
    // two columns lie on neither sensor.
    let described = Described::mono(96, 80, &[(2.0, 0.0), (2.0, 0.0)]);
    let rim = [region(0, 5, 10, 10)];
    // Full drops at the reference's scale reach every pixel a sensor holds.
    let geometry = described.analyze(&[candidate(1, Some(1.0))], &rim, &Default::default());
    assert_eq!(
        geometry.regions[0].coverage[0].channels,
        [DrizzleChannelCoverage {
            pixels: 100,
            zero_weight_fraction: 0.2,
            zero_weight_fraction_error: 0.0,
            interior_hole_fraction: 0.0,
            interior_hole_fraction_error: 0.0,
            boundary_hole_fraction: 0.2,
            boundary_hole_fraction_error: 0.0,
            weight_median: Some(2.0),
            weight_lower_decile: Some(2.0),
        }]
    );
    // The frames hold the region's probes in its middle and right columns
    // and not those down its left edge: they reach it all the same.
    assert_eq!(geometry.regions[0].reaching_frames, 2);
    assert_eq!(
        geometry.regions[0].phases[0].distinct_phases,
        [0, 1, 1, 0, 1, 1, 0, 1, 1]
    );
    assert_eq!(geometry.regions[0].phases[0].distinct_phases_minimum, 0);
    // Drops of 0.3 pixels at three times the scale are 0.9 output pixels
    // wide, inside the middle one of the nine output pixels of their
    // reference pixel. Of the region's 900 output pixels 180 lie past the
    // sensors, and of the other 720 the 80 middle ones have weight.
    let geometry = described.analyze(&[candidate(3, Some(0.3))], &rim, &Default::default());
    let coverage = geometry.regions[0].coverage[0].channels[0];
    assert_eq!(coverage.pixels, 900);
    assert_eq!(coverage.boundary_hole_fraction, 180.0 / 900.0);
    assert_eq!(coverage.interior_hole_fraction, 640.0 / 900.0);
    assert_eq!(
        coverage.zero_weight_fraction,
        coverage.interior_hole_fraction + coverage.boundary_hole_fraction
    );
    assert_eq!(
        (
            coverage.zero_weight_fraction_error,
            coverage.interior_hole_fraction_error,
            coverage.boundary_hole_fraction_error
        ),
        (0.0, 0.0, 0.0)
    );
    // A region wholly past the sensors has no pixel inside the field.
    let geometry = described.analyze(
        &[candidate(2, None)],
        &[region(0, 5, 2, 10)],
        &Default::default(),
    );
    assert_eq!(
        geometry.regions[0].coverage[0].channels,
        [DrizzleChannelCoverage {
            pixels: 80,
            zero_weight_fraction: 1.0,
            zero_weight_fraction_error: 0.0,
            interior_hole_fraction: 0.0,
            interior_hole_fraction_error: 0.0,
            boundary_hole_fraction: 1.0,
            boundary_hole_fraction_error: 0.0,
            weight_median: None,
            weight_lower_decile: None,
        }]
    );
    assert_eq!(geometry.regions[0].reaching_frames, 0);
    assert_eq!(geometry.regions[0].phases[0].distinct_phases, [0; 9]);

    // A frame without weight is no part of the field: a third frame over
    // the whole reference, weighed 0, reaches the region and leaves the
    // first two columns at the field's edge.
    let described = Described::mono(96, 80, &[(2.0, 0.0), (2.0, 0.0), (0.0, 0.0)]);
    let weights = vec![vec![1.0], vec![1.0], vec![0.0]];
    let options = DrizzleGeometryOptions {
        frame_weights: Some(&weights),
        ..Default::default()
    };
    let geometry = described.analyze(&[candidate(1, Some(1.0))], &rim, &options);
    assert_eq!(geometry.regions[0].reaching_frames, 3);
    assert_eq!(geometry.regions[0].phases[0].contributing_frames, 2);
    let coverage = geometry.regions[0].coverage[0].channels[0];
    assert_eq!(
        (
            coverage.interior_hole_fraction,
            coverage.boundary_hole_fraction
        ),
        (0.0, 0.2)
    );
    assert_eq!(
        (coverage.weight_median, coverage.weight_lower_decile),
        (Some(2.0), Some(2.0))
    );
}

#[test]
fn weight_quantiles_count_interior_holes_and_not_the_edge() {
    // Mosaics at (0, 0), a pixel right and a pixel down, with full drops at
    // the reference's scale. Red reaches every pixel but those of odd
    // column and odd row.
    let described = Described::mosaics(32, 32, &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
    // Columns 8 to 12 of rows 8 and 9: ten pixels, two of them red's holes,
    // inside the field.
    let geometry = described.analyze(
        &[candidate(1, None)],
        &[region(8, 8, 5, 2)],
        &Default::default(),
    );
    let red = geometry.regions[0].coverage[0].channels[0];
    assert_eq!(
        (red.interior_hole_fraction, red.boundary_hole_fraction),
        (0.2, 0.0)
    );
    // Two zeros and eight ones: the first of ten is a hole, the fifth is
    // not.
    assert_eq!(red.weight_lower_decile, Some(0.0));
    assert_eq!(red.weight_median, Some(1.0));

    // A fifth of a region past every sensor does not count: the decile is
    // of the eighty pixels a sensor holds.
    let described = Described::mono(96, 80, &[(2.0, 0.0), (2.0, 0.0), (3.0, 0.0)]);
    let geometry = described.analyze(
        &[candidate(1, Some(1.0))],
        &[region(0, 5, 10, 10)],
        &Default::default(),
    );
    let edge = geometry.regions[0].coverage[0].channels[0];
    assert_eq!(
        (edge.interior_hole_fraction, edge.boundary_hole_fraction),
        (0.0, 0.2)
    );
    // Column 2 has two frames and the seven after it three: ten twos and
    // seventy threes.
    assert_eq!(edge.weight_lower_decile, Some(2.0));
    assert_eq!(edge.weight_median, Some(3.0));
}

#[test]
fn seeing_summaries_carry_counts_units_and_absence() {
    // Three frames of the reference's pixels and one of pixels twice the
    // size, half as many each way; a fifth frame far off the grid.
    let fine = Field {
        frames: 3,
        ..Field::default().sized(96, 80)
    };
    let mut described = Described::of(&fine, shifted);
    let canvas = LinearImage::new(96, 80, 1, vec![0.0; 96 * 80]).unwrap();
    let placed = |transform| {
        RegisteredFrameMapping::new(96, 80, transform, NormalizationMap::identity(&canvas)).unwrap()
    };
    let coarse = placed(SimilarityTransform {
        scale: 2.0,
        rotation_radians: 0.0,
        translation_x: 0.5,
        translation_y: 0.5,
    });
    let far = placed(SimilarityTransform {
        translation_x: 500.0,
        ..SimilarityTransform::IDENTITY
    });
    described.mappings.push(far);
    let mut described_frames = described.frames();
    described_frames.insert(
        3,
        DrizzleSourceFrame {
            mapping: &coarse,
            width: 48,
            height: 40,
            layout: None,
        },
    );
    let candidates = [candidate(1, None), candidate(2, None), candidate(3, None)];
    let analyze = |fwhm: Option<&[Option<f64>]>, rms: Option<&[Option<f64>]>| {
        let options = DrizzleGeometryOptions {
            fwhm_pixels: fwhm,
            registration_rms_pixels: rms,
            ..Default::default()
        };
        analyzed(
            &described_frames,
            &candidates,
            &[region(30, 30, 21, 21)],
            &options,
        )
        .regions
        .remove(0)
    };

    // In source pixels: 2.5 in the coarse frame is 5 reference pixels.
    let fwhm = [Some(3.0), Some(2.0), None, Some(2.5), Some(1.0)];
    let rms = [Some(0.3), None, Some(0.1), Some(0.2), Some(9.0)];
    let sampling = analyze(Some(&fwhm), Some(&rms));
    assert_eq!(sampling.reaching_frames, 4);
    assert_eq!(
        sampling.fwhm_pixels,
        Some(DrizzleFrameMeasure {
            frames: 3,
            minimum: 2.0,
            median: 3.0,
            maximum: 5.0,
        })
    );
    // As given, in reference pixels, over the three reaching frames that
    // have one.
    assert_eq!(
        sampling.registration_rms_pixels,
        Some(DrizzleFrameMeasure {
            frames: 3,
            minimum: 0.1,
            median: 0.2,
            maximum: 0.3,
        })
    );
    // In each candidate's output pixels: the median times its scale.
    for (coverage, scale) in sampling.coverage.iter().zip([1.0, 2.0, 3.0]) {
        assert_eq!(coverage.fwhm_output_pixels, Some(3.0 * scale));
        assert_eq!(coverage.registration_rms_output_pixels, Some(0.2 * scale));
    }

    // The lower median of an even count.
    let sampling = analyze(Some(&[Some(3.0), Some(2.0), None, None, None]), None);
    assert_eq!(
        sampling.fwhm_pixels,
        Some(DrizzleFrameMeasure {
            frames: 2,
            minimum: 2.0,
            median: 2.0,
            maximum: 3.0,
        })
    );
    assert_eq!(sampling.registration_rms_pixels, None);
    assert_eq!(sampling.coverage[1].fwhm_output_pixels, Some(4.0));
    assert_eq!(sampling.coverage[1].registration_rms_output_pixels, None);

    // Not given, and given for no frame that reaches the region.
    let sampling = analyze(None, Some(&[None, None, None, None, Some(0.5)]));
    assert_eq!(
        (sampling.fwhm_pixels, sampling.registration_rms_pixels),
        (None, None)
    );
    for coverage in &sampling.coverage {
        assert_eq!(
            (
                coverage.fwhm_output_pixels,
                coverage.registration_rms_output_pixels
            ),
            (None, None)
        );
    }
}

#[test]
fn a_warped_frame_s_seeing_takes_the_warp_s_scale_at_the_region() {
    // One frame on a 96 by 80 grid under a warp that leaves the rows alone
    // and carries reference column `x` to source column
    // `x + 4.8 * u * u`, `u = (x - 48) / 48`: a reference pixel is
    // `1 + 0.2 * u` source pixels wide.
    let canvas = LinearImage::new(96, 80, 1, vec![0.0; 96 * 80]).unwrap();
    let mut mapping = RegisteredFrameMapping::new(
        96,
        80,
        SimilarityTransform::IDENTITY,
        NormalizationMap::identity(&canvas),
    )
    .unwrap();
    let warp = serde_json::from_value(serde_json::json!({
        "order": 2,
        "center_x": 48.0,
        "center_y": 40.0,
        "scale": 48.0,
        "x": [48.0, 48.0, 0.0, 4.8, 0.0, 0.0],
        "y": [40.0, 0.0, 48.0, 0.0, 0.0, 0.0],
    }))
    .unwrap();
    mapping.set_warp(Some(warp)).unwrap();
    let frames = [DrizzleSourceFrame {
        mapping: &mapping,
        width: 96,
        height: 80,
        layout: None,
    }];
    // Regions centred on columns 24 and 72, where `u` is a half either way:
    // a source pixel is the root of 1 / 0.9 and of 1 / 1.1 reference pixels
    // a side, the root of its area.
    let regions = [region(19, 30, 11, 11), region(67, 30, 11, 11)];
    let fwhm = [Some(2.0)];
    let options = DrizzleGeometryOptions {
        fwhm_pixels: Some(&fwhm),
        ..Default::default()
    };
    let geometry = analyzed(&frames, &[candidate(2, None)], &regions, &options);
    for (sampling, area) in geometry.regions.iter().zip([0.9_f64, 1.1]) {
        assert_eq!(sampling.reaching_frames, 1);
        let measure = sampling.fwhm_pixels.unwrap();
        let expected = 2.0 / area.sqrt();
        assert_eq!(measure.frames, 1);
        assert!((measure.median - expected).abs() < 1.0e-9, "{measure:?}");
        assert_eq!(
            (measure.minimum, measure.maximum),
            (measure.median, measure.median)
        );
        assert_eq!(
            sampling.coverage[0].fwhm_output_pixels,
            Some(measure.median * 2.0)
        );
    }
}

#[test]
fn positions_within_half_a_bin_are_one_phase() {
    // Two frames each time, the second to the right of the first by a
    // little under half a bin, by between a half and a whole bin, and by
    // almost a whole pixel.
    let distinct = |offset: f64| {
        let geometry = Described::mono(96, 80, &[(0.0, 0.0), (offset, 0.0)]).analyze(
            &[],
            &[region(20, 20, 40, 30)],
            &Default::default(),
        );
        let phases = geometry.regions[0].phases[0].clone();
        assert_eq!(phases.contributing_frames, 2);
        assert_eq!(phases.distinct_phases, [phases.distinct_phases_minimum; 9]);
        (phases.distinct_phases_minimum, phases.histogram)
    };
    // A bin is a twelfth of a pixel, 0.0833.
    assert_eq!(distinct(0.04), (1, histogram(12, &[((0, 0), 1.0)])));
    assert_eq!(
        distinct(0.06),
        (2, histogram(12, &[((0, 0), 0.5), ((1, 0), 0.5)]))
    );
    assert_eq!(
        distinct(0.1),
        (2, histogram(12, &[((0, 0), 0.5), ((1, 0), 0.5)]))
    );
    // Across the pixel's edge the two are 0.03 apart.
    assert_eq!(distinct(0.97), (1, histogram(12, &[((0, 0), 1.0)])));
    assert_eq!(
        distinct(0.5),
        (2, histogram(12, &[((0, 0), 0.5), ((6, 0), 0.5)]))
    );
}

/// The message `options` are refused with for `frames`, whatever the
/// candidates.
fn refusal(frames: &[DrizzleSourceFrame<'_>], options: &DrizzleGeometryOptions<'_>) -> String {
    let plan = DrizzleEvaluationPlan {
        frames,
        candidates: &[candidate(2, None)],
        regions: &[],
        memory_budget_bytes: None,
    };
    match analyze_drizzle_geometry(&plan, options) {
        Err(Error::Stack(message)) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn bad_geometry_options_are_refused() {
    let field = Field {
        frames: 3,
        ..Field::of(Source::Colour).sized(48, 40)
    };
    let described = Described::of(&field, shifted);
    let frames = described.frames();

    let weights = vec![vec![1.0; 3]; 2];
    assert_eq!(
        refusal(
            &frames,
            &DrizzleGeometryOptions {
                frame_weights: Some(&weights),
                ..Default::default()
            }
        ),
        "a drizzle geometry analysis has 2 frame weights for 3 frames"
    );
    let weights = vec![vec![1.0; 3], vec![1.0], vec![1.0; 3]];
    assert_eq!(
        refusal(
            &frames,
            &DrizzleGeometryOptions {
                frame_weights: Some(&weights),
                ..Default::default()
            }
        ),
        "frame 1 has 1 weights for 3 channel(s)"
    );
    for bad in [-0.5, f32::NAN, f32::INFINITY] {
        let mut weights = vec![vec![1.0; 3]; 3];
        weights[2][1] = bad;
        assert_eq!(
            refusal(
                &frames,
                &DrizzleGeometryOptions {
                    frame_weights: Some(&weights),
                    ..Default::default()
                }
            ),
            "frame 2's weights must be finite and not negative"
        );
    }

    let short = [Some(2.5), None];
    assert_eq!(
        refusal(
            &frames,
            &DrizzleGeometryOptions {
                fwhm_pixels: Some(&short),
                ..Default::default()
            }
        ),
        "a drizzle geometry analysis has 2 FWHM values for 3 frames"
    );
    assert_eq!(
        refusal(
            &frames,
            &DrizzleGeometryOptions {
                registration_rms_pixels: Some(&short),
                ..Default::default()
            }
        ),
        "a drizzle geometry analysis has 2 registration RMS values for 3 frames"
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let values = [Some(2.5), None, Some(bad)];
        assert_eq!(
            refusal(
                &frames,
                &DrizzleGeometryOptions {
                    fwhm_pixels: Some(&values),
                    ..Default::default()
                }
            ),
            "frame 2's FWHM must be finite and above 0"
        );
        assert_eq!(
            refusal(
                &frames,
                &DrizzleGeometryOptions {
                    registration_rms_pixels: Some(&values),
                    ..Default::default()
                }
            ),
            "frame 2's registration RMS must be finite and above 0"
        );
    }
    for tiles in [0, 1] {
        assert_eq!(
            refusal(
                &frames,
                &DrizzleGeometryOptions {
                    sampled_tiles: Some(tiles),
                    ..Default::default()
                }
            ),
            "a sampled drizzle geometry analysis needs at least two tiles"
        );
    }
}

/// A mapping as another host would send it, with one field of its readable
/// form set.
fn mapping_with(
    mapping: &RegisteredFrameMapping,
    field: &str,
    value: serde_json::Value,
) -> RegisteredFrameMapping {
    let mut readable = serde_json::to_value(mapping).unwrap();
    readable[field] = value;
    serde_json::from_value(readable).unwrap()
}

#[test]
fn bad_plans_are_refused_as_an_evaluation_refuses_them() {
    let field = Field {
        frames: 3,
        ..Field::of(Source::Colour).sized(48, 40)
    };
    let described = Described::of(&field, shifted);
    let frames = described.frames();
    let candidates = [candidate(2, None)];
    let plan = DrizzleEvaluationPlan {
        frames: &frames,
        candidates: &candidates,
        regions: &[],
        memory_budget_bytes: None,
    };
    let refused = |plan: &DrizzleEvaluationPlan<'_>| {
        analyze_drizzle_geometry(plan, &Default::default()).expect_err("the plan was analyzed")
    };
    let message = |plan: &DrizzleEvaluationPlan<'_>| match refused(plan) {
        Error::Stack(message) => message,
        other => panic!("{other:?}"),
    };

    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &[],
            ..plan
        }),
        "a drizzle evaluation needs at least one frame"
    );
    for (scale, drop_shrink, problem) in [
        (0, None, "drizzle scale must be 1 to 4"),
        (5, None, "drizzle scale must be 1 to 4"),
        (
            2,
            Some(0.0),
            "drizzle drop shrink must be greater than 0 and at most 1",
        ),
        (
            2,
            Some(1.5),
            "drizzle drop shrink must be greater than 0 and at most 1",
        ),
        (
            2,
            Some(f32::NAN),
            "drizzle drop shrink must be greater than 0 and at most 1",
        ),
    ] {
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                candidates: &[candidate(1, None), candidate(scale, drop_shrink)],
                ..plan
            }),
            format!("candidate 1: {problem}")
        );
    }
    for (bad, described) in [
        (region(4, 4, 0, 8), "0x8 at (4, 4)"),
        (region(40, 4, 9, 8), "9x8 at (40, 4)"),
        (region(4, 33, 8, 8), "8x8 at (4, 33)"),
        (
            region(usize::MAX, 4, 2, 8),
            "2x8 at (18446744073709551615, 4)",
        ),
    ] {
        assert_eq!(
            message(&DrizzleEvaluationPlan {
                regions: &[region(0, 0, 48, 40), bad],
                ..plan
            }),
            format!("drizzle region 1 ({described}) is empty or outside the 48x40 reference")
        );
    }

    // A frame of another grid, a mosaic on a one-channel grid, and a source
    // without a pixel.
    let other = Described::of(&Field::of(Source::Colour).sized(64, 40), shifted);
    let mut mixed = frames.clone();
    mixed[2].mapping = &other.mappings[2];
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &mixed,
            ..plan
        }),
        "frame 2 maps onto a 64x40 grid with 3 channels; frame 0's is 48x40 with 3"
    );
    let mono = Described::mono(48, 40, &[(0.0, 0.0), (1.0, 0.0)]);
    let mut mosaics = mono.frames();
    mosaics[1].layout = Some(RGGB);
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &mosaics,
            ..plan
        }),
        "frame 1 has a Bayer layout, which needs a three-channel reference"
    );
    let mut empty = frames.clone();
    empty[1].height = 0;
    assert_eq!(
        message(&DrizzleEvaluationPlan {
            frames: &empty,
            ..plan
        }),
        "frame 1's source is empty"
    );

    // A mapping for binned frames, and one that places each channel apart:
    // refused by what they are, with or without a candidate.
    let binned = mapping_with(&described.mappings[1], "bin_factor", 2.into());
    let sited = mapping_with(
        &described.mappings[2],
        "channel_sites",
        serde_json::json!([[0.25, 0.25], [0.0, 0.0], [-0.25, -0.25]]),
    );
    for candidates in [&candidates[..], &[]] {
        let mut unsupported = frames.clone();
        unsupported[1].mapping = &binned;
        let error = refused(&DrizzleEvaluationPlan {
            frames: &unsupported,
            candidates,
            ..plan
        });
        assert!(
            matches!(
                error,
                Error::DrizzleUnsupported(DrizzleUnsupported::BinnedMapping {
                    frame: 1,
                    bin_factor: 2
                })
            ),
            "{error:?}"
        );
        let mut unsupported = frames.clone();
        unsupported[2].mapping = &sited;
        let error = refused(&DrizzleEvaluationPlan {
            frames: &unsupported,
            candidates,
            ..plan
        });
        assert!(
            matches!(
                error,
                Error::DrizzleUnsupported(DrizzleUnsupported::ChannelSites { frame: 2 })
            ),
            "{error:?}"
        );
    }
}

#[test]
fn geometry_needs_no_file() {
    // Mappings as a host holds them, read from their serialized form, and
    // three numbers a frame: no image, no path and no loader.
    let sent = (0..4)
        .map(|frame| {
            let (transform, _) = shifted(frame);
            serde_json::json!({
                "schema_version": 1,
                "reference_width": 64,
                "reference_height": 48,
                "transform": transform,
                "normalization": NormalizationMap::identity(
                    &LinearImage::new(64, 48, 1, vec![0.0; 64 * 48]).unwrap()
                ),
            })
            .to_string()
        })
        .collect::<Vec<_>>();
    let mappings = sent
        .iter()
        .map(|mapping| serde_json::from_str::<RegisteredFrameMapping>(mapping).unwrap())
        .collect::<Vec<_>>();
    let frames = mappings
        .iter()
        .map(|mapping| DrizzleSourceFrame {
            mapping,
            width: 64,
            height: 48,
            layout: None,
        })
        .collect::<Vec<_>>();
    let geometry = analyzed(
        &frames,
        &[candidate(2, Some(0.6))],
        &[],
        &Default::default(),
    );
    assert_eq!(geometry.regions.len(), 1);
    assert_eq!(geometry.regions[0].region, region(0, 0, 64, 48));
    assert_eq!(geometry.regions[0].phases[0].contributing_frames, 4);
    assert_eq!(geometry.regions[0].coverage[0].channels[0].pixels, 128 * 96);
    // The whole answer serializes, with nothing left out for a binding to
    // add.
    let written = serde_json::to_value(&geometry).unwrap();
    assert_eq!(written["reference_width"], 64);
    assert_eq!(
        written["regions"][0]["fwhm_pixels"],
        serde_json::Value::Null
    );
    assert_eq!(written["regions"][0]["coverage"][0]["options"]["scale"], 2);
    assert_eq!(
        written["regions"][0]["phases"][0]["histogram"]
            .as_array()
            .unwrap()
            .len(),
        144
    );
}

/// The estimate an analysis of `plan` is refused with under a budget of
/// nothing.
fn need(
    plan: &DrizzleEvaluationPlan<'_>,
    options: &DrizzleGeometryOptions<'_>,
) -> DrizzleEvaluationMemory {
    let plan = DrizzleEvaluationPlan {
        memory_budget_bytes: Some(0),
        ..*plan
    };
    match analyze_drizzle_geometry(&plan, options) {
        Err(Error::DrizzleMemoryBudget {
            estimate,
            budget_bytes: 0,
        }) => estimate,
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_exact_geometry_over_budget_is_refused() {
    // One 512 by 384 frame at twice the scale.
    let described = Described::mono(512, 384, &[(0.0, 0.0)]);
    let frames = described.frames();
    let candidates = [candidate(1, None), candidate(2, None)];
    let plan = DrizzleEvaluationPlan {
        frames: &frames,
        candidates: &candidates,
        regions: &[],
        memory_budget_bytes: None,
    };
    let exact = DrizzleGeometryOptions::default();
    let estimate = need(&plan, &exact);
    // The larger candidate's sums and weights over 1,024 by 768 output
    // pixels and a copy of its weights, the frame of ones, and two bits a
    // reference sample of fates; half a kilobyte for the one window, a
    // kilobyte for the one frame, and the answer: a histogram of 24 by 24
    // bins, a kilobyte for the region and one for each candidate. Nothing of
    // an integration.
    let answer = 576 * 8 + 3 * 1024;
    assert_eq!(
        estimate,
        DrizzleEvaluationMemory {
            accumulator_bytes: 12 * 1024 * 768 + 512,
            source_bytes: 4 * 512 * 384,
            fate_bytes: 512 * 384 / 4,
            map_bytes: 1024,
            peak_bytes: 12 * 1024 * 768 + 512 + 4 * 512 * 384 + 512 * 384 / 4 + 1024 + answer,
            retained_bytes: answer,
            ..DrizzleEvaluationMemory::default()
        }
    );
    let budgeted = |bytes: u64| DrizzleEvaluationPlan {
        memory_budget_bytes: Some(bytes),
        ..plan
    };
    // Exactly what it needs is enough.
    let admitted = analyze_drizzle_geometry(&budgeted(estimate.peak_bytes), &exact).unwrap();
    assert_eq!(admitted, analyze_drizzle_geometry(&plan, &exact).unwrap());
    match analyze_drizzle_geometry(&budgeted(estimate.peak_bytes - 1), &exact) {
        Err(Error::DrizzleMemoryBudget {
            estimate: refused,
            budget_bytes,
        }) => {
            assert_eq!(refused, estimate);
            assert_eq!(budget_bytes, estimate.peak_bytes - 1);
        }
        other => panic!("{other:?}"),
    }
    let error = analyze_drizzle_geometry(&budgeted(1 << 20), &exact).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "drizzle evaluation needs an estimated {} bytes, over its budget of 1048576 bytes",
            estimate.peak_bytes
        )
    );

    // A sample of the same plan is admitted under a budget the whole grid is
    // over. The frame ends with the grid, so the 52 tiles around the larger
    // candidate's 16 by 12 are weighed, and eight of the 140 inside.
    let sampled = DrizzleGeometryOptions {
        sampled_tiles: Some(8),
        ..Default::default()
    };
    let sample = need(&plan, &sampled);
    // Each of the 192 is noted in a byte, and each of their 12 rows in a
    // vector.
    assert_eq!(
        sample.accumulator_bytes,
        12 * 60 * 4096 + 60 * 512 + 192 + 12 * 24
    );
    assert_eq!(
        (sample.source_bytes, sample.fate_bytes, sample.map_bytes),
        (
            estimate.source_bytes,
            estimate.fate_bytes,
            estimate.map_bytes
        )
    );
    assert!(sample.peak_bytes < estimate.peak_bytes);
    let geometry = analyze_drizzle_geometry(&budgeted(sample.peak_bytes), &sampled).unwrap();
    assert_eq!(geometry.regions[0].coverage[1].evaluated_tiles, 60);
    assert!(matches!(
        analyze_drizzle_geometry(&budgeted(sample.peak_bytes), &exact),
        Err(Error::DrizzleMemoryBudget { estimate: refused, .. }) if refused == estimate
    ));

    // Without a candidate nothing is weighed, and no budget is too small.
    let sampling = DrizzleEvaluationPlan {
        candidates: &[],
        ..budgeted(0)
    };
    assert!(analyze_drizzle_geometry(&sampling, &exact).is_ok());
}

#[test]
fn cancelling_a_geometry_analysis_stops_it() {
    let described = Described::of(&Field::default().sized(96, 80), shifted);
    let frames = described.frames();
    let candidates = [candidate(1, None), candidate(2, Some(0.6))];
    let regions = [region(0, 0, 96, 80), region(10, 10, 20, 20)];
    let plan = DrizzleEvaluationPlan {
        frames: &frames,
        candidates: &candidates,
        regions: &regions,
        memory_budget_bytes: None,
    };
    let unasked = analyze_drizzle_geometry(&plan, &Default::default()).unwrap();

    // A signal raised beforehand stops the analysis at its first question.
    let raised = Arc::new(AtomicBool::new(true));
    let options = DrizzleGeometryOptions {
        cancel: Some(CancelSignal::from(Arc::clone(&raised))),
        ..Default::default()
    };
    assert!(matches!(
        analyze_drizzle_geometry(&plan, &options),
        Err(Error::Cancelled)
    ));
    // Lowered, it changes nothing.
    raised.store(false, Ordering::Relaxed);
    assert_eq!(analyze_drizzle_geometry(&plan, &options).unwrap(), unasked);

    // Raised at any later question it stops the analysis there: no answer
    // comes back, and the signal is not asked again.
    let run = |stop_at: usize, sampled_tiles: Option<usize>| {
        let asked = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&asked);
        let options = DrizzleGeometryOptions {
            sampled_tiles,
            cancel: Some(CancelSignal::new(move || {
                counter.fetch_add(1, Ordering::SeqCst) + 1 >= stop_at
            })),
            ..Default::default()
        };
        let result = analyze_drizzle_geometry(&plan, &options);
        (result, asked.load(Ordering::SeqCst))
    };
    for sampled_tiles in [None, Some(2)] {
        let (result, questions) = run(usize::MAX, sampled_tiles);
        assert!(result.is_ok());
        // Once before each region's phases, and once before each batch of
        // frames of each candidate and region: the eight frames are two
        // batches at least.
        assert!(questions >= 2 + 2 * 2 * 2, "{questions}");
        for stop_at in 1..=questions {
            let (result, asked) = run(stop_at, sampled_tiles);
            assert!(
                matches!(result, Err(Error::Cancelled)),
                "{stop_at}: {result:?}"
            );
            assert_eq!(asked, stop_at);
        }
    }
}

/// The fixtures a sample's fractions are held to the whole grid's on: 512
/// by 384 references.
fn wide_fixtures() -> Vec<(&'static str, Described)> {
    let mono = Field::default().sized(512, 384);
    let mosaic = Field::of(Source::Bayer(RGGB)).sized(512, 384);
    // Frames 400 pixels wide in two panels that overlap in the middle, the
    // first of them short of the reference's left edge.
    let panels = Field {
        source_width: 300,
        ..mono.clone()
    };
    let placed = (0..8)
        .map(|frame| {
            let (dx, dy) = SHIFTS[frame];
            let panel = if frame % 2 == 0 { 30.0 } else { 205.0 };
            (panel + f64::from(dx), f64::from(dy))
        })
        .collect::<Vec<_>>();
    vec![
        ("shifted", Described::of(&mono, shifted)),
        ("rotated", Described::of(&mono, rotated(&mono))),
        ("warped mosaic", Described::of(&mosaic, warped(&mosaic))),
        ("two panels", Described::of(&panels, moved(&placed))),
    ]
}

/// The most a sample's quantiles lie from the whole region's, as parts of
/// the exact ones, over a fixture's candidates, regions and channels.
#[derive(Clone, Copy, Debug, Default)]
struct QuantileError {
    median: f64,
    decile: f64,
}

/// `sampled` against `exact`, as a part of `exact`; 0 where both are 0 or
/// absent.
fn relative(sampled: Option<f64>, exact: Option<f64>) -> f64 {
    match (sampled, exact) {
        (None, None) => 0.0,
        (Some(sampled), Some(exact)) if sampled == exact => 0.0,
        (Some(sampled), Some(exact)) => (sampled - exact).abs() / exact,
        other => panic!("{other:?}"),
    }
}

/// Every fraction within four of its errors of the exact one, with no error
/// only where it is the exact one; the field's edge exact, which no part of
/// is left to a sample; the quantiles' errors.
///
/// Returns them with how many coverages were a sample.
fn sample_error(
    what: &str,
    frames: &[DrizzleSourceFrame<'_>],
    candidates: &[DrizzleOptions],
    regions: &[ReferenceRegion],
    exact: &DrizzleGeometry,
    tiles: usize,
) -> (QuantileError, usize) {
    let options = DrizzleGeometryOptions {
        sampled_tiles: Some(tiles),
        ..Default::default()
    };
    let geometry = analyzed(frames, candidates, regions, &options);
    let (mut worst, mut samples) = (QuantileError::default(), 0);
    for (sampled, exact) in geometry.regions.iter().zip(&exact.regions) {
        // The phases are not sampled.
        assert_eq!(sampled.phases, exact.phases);
        for (sample, whole) in sampled.coverage.iter().zip(&exact.coverage) {
            let what = format!(
                "{what}, {:?}, {:?}, {tiles} tiles",
                sampled.region, sample.options
            );
            assert_eq!(sample.total_tiles, whole.total_tiles, "{what}");
            let partial = sample.evaluated_tiles < sample.total_tiles;
            samples += usize::from(partial);
            if !partial {
                assert_eq!(sample, whole, "{what}");
                continue;
            }
            assert!(sample.evaluated_tiles >= tiles, "{what}");
            for (sample, whole) in sample.channels.iter().zip(&whole.channels) {
                assert!(sample.pixels < whole.pixels, "{what}");
                assert_eq!(
                    (
                        sample.boundary_hole_fraction,
                        sample.boundary_hole_fraction_error
                    ),
                    (whole.boundary_hole_fraction, 0.0),
                    "{what}"
                );
                for (sampled, error, exact) in [
                    (
                        sample.zero_weight_fraction,
                        sample.zero_weight_fraction_error,
                        whole.zero_weight_fraction,
                    ),
                    (
                        sample.interior_hole_fraction,
                        sample.interior_hole_fraction_error,
                        whole.interior_hole_fraction,
                    ),
                ] {
                    assert!(error > 0.0 && error.is_finite(), "{what}");
                    assert!(
                        (sampled - exact).abs() <= 4.0 * error,
                        "{what}: {sampled} with an error of {error} against {exact}"
                    );
                }
                worst.median = worst
                    .median
                    .max(relative(sample.weight_median, whole.weight_median));
                worst.decile = worst.decile.max(relative(
                    sample.weight_lower_decile,
                    whole.weight_lower_decile,
                ));
            }
        }
    }
    (worst, samples)
}

#[test]
fn sampled_fractions_stay_within_their_error() {
    let candidates = [
        candidate(2, Some(0.6)),
        candidate(3, Some(0.6)),
        candidate(3, None),
    ];
    // The whole grid, its middle, a corner, and a strip over its left edge.
    let regions = [
        region(0, 0, 512, 384),
        region(130, 100, 256, 192),
        region(0, 0, 200, 150),
        region(0, 3, 140, 380),
    ];
    for (name, described) in wide_fixtures() {
        let frames = described.frames();
        let exact = analyzed(&frames, &candidates, &regions, &Default::default());
        for tiles in [2, 4, 16, 64] {
            let (worst, samples) =
                sample_error(name, &frames, &candidates, &regions, &exact, tiles);
            println!("{name}, {tiles} tiles, {samples} sampled: {worst:?}");
            assert!(tiles > 16 || samples > 0, "{name}, {tiles}");
            // The quantiles carry no error of their own. A tenth of a
            // mosaic's weak colours is near the holes, where its weights
            // fall steeply, and two panels' weights lie on a few levels a
            // quantile moves between whole: those are held to nothing.
            let (median, decile) = match name {
                "warped mosaic" => (0.1, f64::INFINITY),
                "two panels" => (f64::INFINITY, f64::INFINITY),
                _ => (0.1, 0.1),
            };
            assert!(
                tiles < 16 || worst.median <= median && worst.decile <= decile,
                "{name}, {tiles} tiles: {worst:?}"
            );
        }
    }
}

#[test]
fn a_mosaic_s_crossed_tiles_are_sampled_and_its_edge_is_not() {
    // One frame holds all but a margin of the grid, and thirty more, turned
    // a little further each and spread below its top edge, cross nearly every tile: a
    // sample that weighed each of those would be no sample.
    let field = Field {
        trail: None,
        frames: 31,
        source_width: 760,
        source_height: 560,
        ..Field::default().sized(800, 600)
    };
    let placed = (0..31)
        .map(|frame| {
            let step = frame as f64;
            let (x, y) = match frame {
                0 => (20.0, 20.0),
                _ => (
                    20.0 + 700.0 * ((step * 0.618_034).fract() - 0.5),
                    20.0 + 300.0 * (step * 0.754_878).fract(),
                ),
            };
            SimilarityTransform {
                scale: 1.0,
                rotation_radians: (1.5 * step).to_radians(),
                translation_x: x,
                translation_y: y,
            }
        })
        .collect::<Vec<_>>();
    let described = Described::of(&field, |frame| (placed[frame], None));
    let frames = described.frames();
    let candidates = [
        candidate(1, Some(0.6)),
        candidate(2, Some(0.6)),
        candidate(3, Some(0.3)),
    ];
    let whole = [region(0, 0, 800, 600)];
    let exact = analyzed(&frames, &candidates, &whole, &Default::default());
    for channel in &exact.regions[0].coverage[2].channels {
        assert!(channel.interior_hole_fraction > 0.01 && channel.boundary_hole_fraction > 0.0);
    }
    for tiles in [16, 64, 128] {
        // Within its errors, and the edge exact. The quantiles carry none.
        let (worst, samples) = sample_error("mosaic", &frames, &candidates, &whole, &exact, tiles);
        println!("{tiles} tiles: {worst:?}");
        assert!(samples >= 2, "{tiles}");
        let options = DrizzleGeometryOptions {
            sampled_tiles: Some(tiles),
            ..Default::default()
        };
        let sampled = analyzed(&frames, &candidates, &whole, &options);
        let largest = &sampled.regions[0].coverage[2];
        println!("{} of {}", largest.evaluated_tiles, largest.total_tiles);
        // The tiles the field ends in, and at most two samples.
        assert!(
            largest.evaluated_tiles <= 200 + 2 * tiles && largest.total_tiles == 38 * 29,
            "{} of {}",
            largest.evaluated_tiles,
            largest.total_tiles
        );
    }
}

#[test]
fn holes_gathered_where_a_sample_misses_them_are_within_its_error() {
    // One frame covers the whole grid and three, with the other phases of a
    // half-pixel dither, all but its last columns. At three times the scale
    // a small drop alone leaves eight output pixels in nine empty and the
    // four together leave none: every hole lies in a strip some three tiles
    // wide of the 48, which a small sample can miss.
    let wide = Field {
        frames: 1,
        ..Field::default().sized(1024, 768)
    };
    let narrow = Field {
        frames: 3,
        source_width: 950,
        ..Field::default().sized(1024, 768)
    };
    let covering = Described::of(&wide, moved(&[(0.0, 0.0)]));
    let dithered = Described::of(&narrow, moved(&[(0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]));
    let frames = covering
        .frames()
        .into_iter()
        .chain(dithered.frames())
        .collect::<Vec<_>>();
    let candidates = [candidate(3, Some(0.3))];
    let analyze = |sampled_tiles| {
        let options = DrizzleGeometryOptions {
            sampled_tiles,
            ..Default::default()
        };
        let geometry = analyzed(&frames, &candidates, &[], &options);
        geometry.regions[0].coverage[0].clone()
    };
    let exact = analyze(None).channels[0].interior_hole_fraction;
    assert!(exact > 0.06 && exact < 0.07, "{exact}");
    let mut missed = 0;
    for tiles in [2, 4, 8, 16, 32, 64] {
        let sample = analyze(Some(tiles));
        assert!(sample.evaluated_tiles < sample.total_tiles);
        let channel = sample.channels[0];
        let (holes, error) = (
            channel.interior_hole_fraction,
            channel.interior_hole_fraction_error,
        );
        println!("{tiles} tiles: {holes} with an error of {error} against {exact}");
        assert!((holes - exact).abs() <= 2.0 * error, "{tiles} tiles");
        missed += usize::from(holes < 0.5 * exact);
    }
    assert!(missed > 0);
}

#[test]
fn a_sample_sees_a_mosaic_s_weak_colours() {
    // Red and blue photosites are a quarter of a mosaic's, and at twice the
    // scale their drops leave holes across the whole field: every sample
    // reports them, within its error, and fewer in green. With 64 tiles they
    // stand three of its errors above 0.
    let (_, described) = wide_fixtures().remove(2);
    let frames = described.frames();
    let candidates = [candidate(2, Some(0.6))];
    let exact = analyzed(&frames, &candidates, &[], &Default::default());
    let exact = &exact.regions[0].coverage[0].channels;
    assert!(exact[0].interior_hole_fraction > 0.03 && exact[2].interior_hole_fraction > 0.03);
    assert!(exact[1].interior_hole_fraction < 0.002);
    for tiles in [16, 64] {
        let options = DrizzleGeometryOptions {
            sampled_tiles: Some(tiles),
            ..Default::default()
        };
        let sampled = analyzed(&frames, &candidates, &[], &options);
        let channels = &sampled.regions[0].coverage[0].channels;
        for weak in [0, 2] {
            let (holes, error) = (
                channels[weak].interior_hole_fraction,
                channels[weak].interior_hole_fraction_error,
            );
            assert!(
                error > 0.0 && (tiles < 64 || holes > 3.0 * error),
                "{tiles}: {holes} {error}"
            );
            assert!(
                (holes - exact[weak].interior_hole_fraction).abs() <= 4.0 * error,
                "{tiles}: {holes} {error}"
            );
            assert!(holes > 10.0 * channels[1].interior_hole_fraction, "{tiles}");
        }
    }
}

/// The key a tile of the output grid's lattice is sampled by, from its row
/// and column among the grid's 64-pixel tiles: the first output of a
/// SplitMix64 generator seeded with them and a constant. The tiles with the
/// smallest keys are the sample.
fn tile_key(row: usize, column: usize) -> u64 {
    let seed = 0x5EED_D812_2E0A_0001_u64 ^ ((row as u64) << 32 | column as u64);
    let mut mixed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

#[test]
fn a_sample_is_its_tiles_counts_and_the_error_of_their_ratio() {
    // Four frames smaller than the reference, two panels of two, which leave
    // its edges to no sensor and overlap in the middle, so that the edges of
    // each panel cross tiles the other holds; and a region that cuts the
    // tiles of either grid unevenly.
    let field = Field {
        trail: None,
        frames: 4,
        source_width: 200,
        source_height: 200,
        ..Field::default().sized(300, 220)
    };
    let inset = [(9.0, 4.0), (9.5, 4.5), (80.25, 11.75), (81.0, 12.5)];
    let built = frames(&field, moved(&inset), |_| 1.0);
    let descriptions = built.descriptions();
    let candidates = [candidate(3, Some(0.3)), candidate(4, Some(0.3))];
    let regions = [region(2, 9, 290, 205)];
    let sampled_tiles = 7;
    let options = DrizzleGeometryOptions {
        sampled_tiles: Some(sampled_tiles),
        ..Default::default()
    };
    let sampled = analyzed(&descriptions, &candidates, &regions, &options);
    let evaluation = constant_field(&built, &candidates, &regions);
    for (place, candidate) in candidates.iter().enumerate() {
        let grid = candidate.scale as usize;
        let (left, top) = (regions[0].x * grid, regions[0].y * grid);
        let (right, bottom) = (
            left + regions[0].width * grid,
            top + regions[0].height * grid,
        );
        // Whether one frame holds a tile whole, all the reference positions
        // within a pixel of the tile being on its sensor, and whether
        // another holds only some of them. The frames are moved alone, so
        // the corners and the sides' ends tell.
        let reach = |(left, top, right, bottom): Part| {
            let edge = |output: usize, out: f64| output as f64 / grid as f64 - 0.5 + out;
            let steps = |low: usize, high: usize| {
                let (low, high) = (edge(low, -1.0), edge(high, 1.0));
                let count = ((high - low) * 4.0).ceil() as usize;
                (0..=count)
                    .map(|step| low + (high - low) * step as f64 / count as f64)
                    .collect::<Vec<_>>()
            };
            let (across, down) = (steps(left, right), steps(top, bottom));
            let (mut held, mut crossed) = (false, false);
            for frame in &descriptions {
                let count = down
                    .iter()
                    .flat_map(|&y| across.iter().map(move |&x| (x, y)))
                    .filter(|&(x, y)| holds(frame, x, y))
                    .count();
                if count == across.len() * down.len() {
                    held = true;
                } else if count > 0 {
                    crossed = true;
                }
            }
            (held, crossed)
        };
        // The tiles of the grid's lattice the window touches, each cut to
        // the window.
        let tiles = (top / 64..bottom.div_ceil(64))
            .flat_map(|row| (left / 64..right.div_ceil(64)).map(move |column| (row, column)))
            .map(|(row, column)| {
                let part: Part = (
                    (column * 64).max(left),
                    (row * 64).max(top),
                    ((column + 1) * 64).min(right),
                    ((row + 1) * 64).min(bottom),
                );
                (tile_key(row, column), part)
            })
            .collect::<Vec<_>>();
        // Those no frame holds are all weighed. Of those one holds, the ones
        // an edge crosses and the ones none does are a group each, which the
        // seven with the smallest keys stand for.
        let of = |wanted: fn((bool, bool)) -> bool| {
            let mut group = tiles
                .iter()
                .copied()
                .filter(|&(_, part)| wanted(reach(part)))
                .collect::<Vec<_>>();
            group.sort();
            group
        };
        let open = of(|(held, _)| !held);
        let groups = [
            of(|reach| reach == (true, true)),
            of(|reach| reach == (true, false)),
        ];
        assert!(!open.is_empty() && groups.iter().all(|group| group.len() > sampled_tiles));

        let coverage = &sampled.regions[0].coverage[place];
        assert_eq!(
            (coverage.total_tiles, coverage.evaluated_tiles),
            (tiles.len(), open.len() + 2 * sampled_tiles)
        );
        let weight = &evaluation.result(place, 0).unwrap().weight;
        let count = |&(_, part): &(u64, Part)| {
            let in_window = (part.0 - left, part.1 - top, part.2 - left, part.3 - top);
            counted(
                weight,
                0,
                candidate.scale,
                regions[0],
                &descriptions,
                None,
                in_window,
            )
        };
        let pixels = |tiles: &[(u64, Part)]| -> f64 {
            let size = |part: Part| (part.2 - part.0) * (part.3 - part.1);
            tiles.iter().map(|&(_, part)| size(part)).sum::<usize>() as f64
        };
        let interior = |parts: &[Counted]| parts.iter().map(|part| part.interior).sum::<u64>();
        let known = open.iter().map(count).collect::<Vec<_>>();
        let boundary = known.iter().map(|part| part.boundary).sum::<u64>();
        assert!(boundary > 0 && interior(&known) > 0);

        let whole = (regions[0].width * regions[0].height * grid * grid) as f64;
        let mut holes = interior(&known) as f64;
        let mut variance = 0.0;
        let mut weighed = pixels(&open);
        let mut field = known
            .iter()
            .flat_map(|part| part.field.iter().map(|&value| (value, 1.0)))
            .collect::<Vec<_>>();
        for group in &groups {
            let taken = &group[..sampled_tiles];
            let sample = taken.iter().map(count).collect::<Vec<_>>();
            assert!(interior(&sample) > 0 && sample.iter().all(|part| part.boundary == 0));
            // The group's holes are the sample's over its pixels.
            let (group_pixels, sampled_pixels) = (pixels(group), pixels(taken));
            let fraction = interior(&sample) as f64 / sampled_pixels;
            let share = sampled_tiles as f64 / group.len() as f64;
            let squares = sample
                .iter()
                .map(|part| (part.interior as f64 - fraction * part.pixels as f64).powi(2))
                .sum::<f64>();
            let size = sampled_tiles as f64;
            let spread = ((1.0 - share) * size / (size - 1.0) * squares).sqrt() / sampled_pixels;
            let error = spread.max((1.0 - share) / size);
            holes += fraction * group_pixels;
            variance += (error * group_pixels).powi(2);
            weighed += sampled_pixels;
            // Each sampled value stands for as many as the group has pixels
            // to the sample's.
            let stands_for = group_pixels / sampled_pixels;
            field.extend(
                sample
                    .iter()
                    .flat_map(|part| part.field.iter().map(|&value| (value, stands_for))),
            );
        }
        let (holes, error) = (holes / whole, variance.sqrt() / whole);
        field.sort_by(|left, right| left.0.total_cmp(&right.0));
        let count = field.iter().map(|&(_, share)| share).sum::<f64>();
        let at = |part: f64| {
            let mut below = 0.0;
            field
                .iter()
                .find(|&&(_, share)| {
                    below += share;
                    below >= part * count * (1.0 - 1.0e-12)
                })
                .map(|&(value, _)| f64::from(value))
        };

        let reported = coverage.channels[0];
        let near = |reported: f64, counted: f64| (reported - counted).abs() <= 1.0e-12 * counted;
        assert_eq!(reported.pixels as f64, weighed);
        assert_eq!(reported.boundary_hole_fraction, boundary as f64 / whole);
        assert_eq!(reported.boundary_hole_fraction_error, 0.0);
        assert!(
            near(reported.interior_hole_fraction, holes)
                && near(reported.interior_hole_fraction_error, error)
                && near(
                    reported.zero_weight_fraction,
                    holes + boundary as f64 / whole
                )
                && near(reported.zero_weight_fraction_error, error),
            "{candidate:?}: {reported:?} against {holes} and {error}"
        );
        assert_eq!(
            (reported.weight_median, reported.weight_lower_decile),
            (at(0.5), at(0.1)),
            "{candidate:?}"
        );
    }
}

#[test]
fn sampling_every_tile_is_the_exact_answer() {
    let candidates = [candidate(2, Some(0.6)), candidate(3, None)];
    let regions = [region(0, 0, 512, 384), region(100, 90, 201, 133)];
    for (name, described) in wide_fixtures() {
        let frames = described.frames();
        let exact = analyzed(&frames, &candidates, &regions, &Default::default());
        for (index, sampling) in exact.regions.iter().enumerate() {
            for coverage in &sampling.coverage {
                assert_eq!(coverage.evaluated_tiles, coverage.total_tiles);
                let grid = coverage.options.scale as usize;
                let tiles = |origin: usize, size: usize| {
                    ((origin + size) * grid).div_ceil(64) - origin * grid / 64
                };
                let region = regions[index];
                assert_eq!(
                    coverage.total_tiles,
                    tiles(region.x, region.width) * tiles(region.y, region.height)
                );
            }
        }
        // As many tiles as the largest window touches, and more.
        for tiles in [24 * 18, 10_000, usize::MAX] {
            let options = DrizzleGeometryOptions {
                sampled_tiles: Some(tiles),
                ..Default::default()
            };
            assert_eq!(
                analyzed(&frames, &candidates, &regions, &options),
                exact,
                "{name}, {tiles} tiles"
            );
        }
    }
}
