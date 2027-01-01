//! Frames a host registered itself: each calibrated source, its registered
//! image and the mapping between them.
//!
//! These are the builders of the host drizzle cases in
//! `tests/output_version.rs`, which keeps its own, with the size, the layout,
//! the frame weights, the normalization and a mosaic's panels left to the
//! test.
#![allow(dead_code)]

use seiza_fits::BayerPattern;
use seiza_stacking::{
    BatchStackOptions, BayerLayout, DrizzleSource, DrizzleSourceFrame, LinearImage,
    NormalizationMap, NormalizationMode, PolynomialWarp, ReferenceRegion, RegisteredFrameMapping,
    SimilarityTransform,
};

/// The dithers of the frames, in pixels, used in turn.
pub const SHIFTS: [(f32, f32); 8] = [
    (0.0, 0.0),
    (2.3, -1.6),
    (-3.1, 2.7),
    (4.6, 1.2),
    (-1.8, -3.9),
    (0.7, 4.4),
    (-4.2, -0.5),
    (3.4, 3.1),
];

/// An RGGB mosaic that starts on its red photosite.
pub const RGGB: BayerLayout = BayerLayout {
    pattern: BayerPattern::Rggb,
    x_offset: 0,
    y_offset: 0,
};

/// Every pattern at every offset of its origin.
pub fn layouts() -> Vec<BayerLayout> {
    let patterns = [
        BayerPattern::Rggb,
        BayerPattern::Bggr,
        BayerPattern::Grbg,
        BayerPattern::Gbrg,
    ];
    patterns
        .into_iter()
        .flat_map(|pattern| {
            [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x_offset, y_offset)| BayerLayout {
                pattern,
                x_offset,
                y_offset,
            })
        })
        .collect()
}

/// The channel (0 red, 1 green, 2 blue) the photosite at `(x, y)` of a
/// mosaic with `layout` records, read from the pattern's name.
pub fn channel_at(layout: BayerLayout, x: usize, y: usize) -> usize {
    let (column, row) = ((x + layout.x_offset) & 1, (y + layout.y_offset) & 1);
    match layout.pattern.as_str().as_bytes()[row * 2 + column] {
        b'R' => 0,
        b'G' => 1,
        _ => 2,
    }
}

/// What a host's calibrated source holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// One channel.
    Mono,
    /// Three channels.
    Colour,
    /// A mosaic, registered from the whole colour frame.
    Bayer(BayerLayout),
    /// A mosaic, registered a photosite at a time, so each registered pixel
    /// holds only its nearest photosite's colour.
    BayerPhotosites(BayerLayout),
}

impl Source {
    /// The mosaic's layout, when the source is one.
    pub fn layout(self) -> Option<BayerLayout> {
        match self {
            Self::Mono | Self::Colour => None,
            Self::Bayer(layout) | Self::BayerPhotosites(layout) => Some(layout),
        }
    }

    /// The reference grid's channels.
    pub fn channels(self) -> usize {
        if self == Self::Mono { 1 } else { 3 }
    }
}

/// What a set of frames is built from.
#[derive(Clone, Debug)]
pub struct Field {
    /// The reference grid's width, in pixels.
    pub width: usize,
    /// The reference grid's height.
    pub height: usize,
    /// Each source's width: the reference's, unless a mosaic's panels are
    /// smaller than its canvas.
    pub source_width: usize,
    /// Each source's height.
    pub source_height: usize,
    /// What each source holds.
    pub source: Source,
    /// How many frames.
    pub frames: usize,
    /// Whether each mapping carries the global normalization that matches
    /// its registered frame to the first.
    pub normalize: bool,
    /// A bright trail along a source row of one frame, as (frame, row).
    pub trail: Option<(usize, usize)>,
    /// Each frame's weight per reference channel, for the integration.
    pub weights: Option<Vec<Vec<f32>>>,
    /// Each frame's mosaic panel, for the integration. A panel after the
    /// first was taken under a brighter sky, by 40 and 0.3 a reference row
    /// for each panel before it.
    pub panels: Option<Vec<u32>>,
}

impl Default for Field {
    /// The host drizzle cases' field: eight 192 by 160 monochrome frames
    /// with a trail across row 70 of the fourth.
    fn default() -> Self {
        Self {
            width: 192,
            height: 160,
            source_width: 192,
            source_height: 160,
            source: Source::Mono,
            frames: SHIFTS.len(),
            normalize: false,
            trail: Some((3, 70)),
            weights: None,
            panels: None,
        }
    }
}

impl Field {
    /// The default field holding `source`.
    pub fn of(source: Source) -> Self {
        Self {
            source,
            ..Self::default()
        }
    }

    /// This field on a `width` by `height` reference, with sources of that
    /// size.
    pub fn sized(self, width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            source_width: width,
            source_height: height,
            ..self
        }
    }

    /// The whole reference grid.
    pub fn whole(&self) -> ReferenceRegion {
        ReferenceRegion {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        }
    }
}

/// A frame's source-to-reference transform, and the warp that bends it.
pub type Geometry = (SimilarityTransform, Option<PolynomialWarp>);

/// Frames a host registered itself.
#[derive(Clone, Debug)]
pub struct Frames {
    /// What they were built from.
    pub field: Field,
    /// Each calibrated source, before debayering or resampling.
    pub sources: Vec<LinearImage>,
    /// Each frame registered onto the reference grid and normalized.
    pub registered: Vec<LinearImage>,
    /// Each source's mapping, with the normalization its registered image
    /// was given.
    pub mappings: Vec<RegisteredFrameMapping>,
}

impl Frames {
    /// How many frames.
    pub fn count(&self) -> usize {
        self.sources.len()
    }

    /// The sources' layout, when they are mosaics.
    pub fn layout(&self) -> Option<BayerLayout> {
        self.field.source.layout()
    }

    /// The reference grid's width, height and channels.
    pub fn reference(&self) -> (usize, usize, usize) {
        (
            self.field.width,
            self.field.height,
            self.field.source.channels(),
        )
    }

    /// Each frame as a drizzle evaluation's plan describes it.
    pub fn descriptions(&self) -> Vec<DrizzleSourceFrame<'_>> {
        self.mappings
            .iter()
            .zip(&self.sources)
            .map(|(mapping, source)| DrizzleSourceFrame {
                mapping,
                width: source.width,
                height: source.height,
                layout: self.layout(),
            })
            .collect()
    }

    /// The integration's options: the defaults, with the field's frame
    /// weights and mosaic panels.
    pub fn stack(&self) -> BatchStackOptions {
        BatchStackOptions {
            frame_weights: self.field.weights.clone(),
            mosaic_panels: self.field.panels.clone(),
            ..Default::default()
        }
    }

    /// Frame `index` as a source loader returns it.
    pub fn source(&self, index: usize) -> DrizzleSource {
        DrizzleSource {
            image: self.sources[index].clone(),
            layout: self.layout(),
            mapping: self.mappings[index].clone(),
        }
    }
}

/// `field`'s frames of a star field under `geometry`'s source-to-reference
/// transform and warp, each frame's signal scaled by `gain`.
pub fn frames(
    field: &Field,
    geometry: impl Fn(usize) -> Geometry,
    gain: impl Fn(usize) -> f32,
) -> Frames {
    const SKY: [f32; 3] = [400.0, 300.0, 200.0];
    const COLOR: [f32; 3] = [1.0, 0.8, 0.6];
    let stars = stars(field.width, field.height);
    let channels = field.source.channels();
    let layout = field.source.layout();
    let (width, height) = (field.source_width, field.source_height);
    let canvas = LinearImage::new(
        field.width,
        field.height,
        channels,
        vec![0.0; field.width * field.height * channels],
    )
    .unwrap();
    let mut frames = Frames {
        field: field.clone(),
        sources: Vec::new(),
        registered: Vec::new(),
        mappings: Vec::new(),
    };
    for frame in 0..field.frames {
        let (transform, warp) = geometry(frame);
        let panel = field.panels.as_ref().map_or(0, |panels| panels[frame]);
        let mut data = Vec::with_capacity(width * height * channels);
        for index in 0..width * height {
            let (x, y) = ((index % width) as f64, (index / width) as f64);
            // Where this source pixel lies on the reference grid.
            let mut at = transform.apply(x, y);
            if let Some(warp) = &warp {
                for _ in 0..8 {
                    let (source_x, source_y) = warp.apply(at.0, at.1);
                    at = (at.0 - (source_x - x), at.1 - (source_y - y));
                }
            }
            let (at_x, at_y) = (at.0 as f32, at.1 as f32);
            let light = star_light(&stars, at_x, at_y);
            let gradient = 0.05 * at_x + 0.03 * at_y;
            let night = panel as f32 * (40.0 + 0.3 * at_y);
            let trail = if field.trail == Some((frame, index / width)) {
                3_000.0
            } else {
                0.0
            };
            for channel in 0..channels {
                let sky = if channels == 1 {
                    100.0 + gradient + light
                } else {
                    SKY[channel] + gradient + COLOR[channel] * light
                };
                data.push(
                    gain(frame) * sky
                        + night
                        + trail
                        + noise(index * channels + channel, frame, 3.0),
                );
            }
        }
        let full = LinearImage::new(width, height, channels, data).unwrap();
        let mut mapping = RegisteredFrameMapping::new(
            field.width,
            field.height,
            transform,
            NormalizationMap::identity(&canvas),
        )
        .unwrap();
        mapping.set_warp(warp).unwrap();
        let register = |mapping: &RegisteredFrameMapping| match field.source {
            Source::BayerPhotosites(layout) => mapping
                .extract_region_photosites(&full, field.whole(), layout)
                .unwrap(),
            _ => mapping.extract_region(&full, field.whole()).unwrap(),
        };
        let mut registered = register(&mapping);
        if field.normalize {
            let reference = frames.registered.first().unwrap_or(&registered);
            let normalization =
                NormalizationMap::estimate(reference, &registered, NormalizationMode::Global)
                    .unwrap();
            mapping = mapping.with_normalization(normalization).unwrap();
            registered = register(&mapping);
        }
        let source = match layout {
            Some(layout) => {
                let mosaic = (0..width * height)
                    .map(|index| {
                        full.data[index * 3 + channel_at(layout, index % width, index / width)]
                    })
                    .collect();
                LinearImage::new(width, height, 1, mosaic).unwrap()
            }
            None => full,
        };
        frames.sources.push(source);
        frames.registered.push(registered);
        frames.mappings.push(mapping);
    }
    frames
}

/// Each frame moved by its whole dither, with no rotation.
pub fn shifted(frame: usize) -> Geometry {
    let (dx, dy) = SHIFTS[frame % SHIFTS.len()];
    (
        SimilarityTransform {
            scale: 1.0,
            rotation_radians: 0.0,
            translation_x: -f64::from(dx),
            translation_y: -f64::from(dy),
        },
        None,
    )
}

/// Each frame's pixels carried onto the reference by its entry of
/// `offsets`, used in turn: the source pixel `(x, y)` is the reference's
/// `(x + dx, y + dy)`.
pub fn moved(offsets: &[(f64, f64)]) -> impl Fn(usize) -> Geometry + '_ {
    move |frame| {
        let (dx, dy) = offsets[frame % offsets.len()];
        (
            SimilarityTransform {
                scale: 1.0,
                rotation_radians: 0.0,
                translation_x: dx,
                translation_y: dy,
            },
            None,
        )
    }
}

/// Each frame of `field` dithered and turned about the field's middle, by
/// 0.016 radians more from one frame to the next: a little over three
/// degrees either way across eight frames, far enough that its drops are
/// parallelograms.
pub fn rotated(field: &Field) -> impl Fn(usize) -> Geometry {
    let (center_x, center_y) = (
        (field.width - 1) as f64 / 2.0,
        (field.height - 1) as f64 / 2.0,
    );
    let middle = (field.frames as f64 - 1.0) / 2.0;
    move |frame| {
        let (dx, dy) = SHIFTS[frame % SHIFTS.len()];
        let rotation = 0.016 * (frame as f64 - middle);
        let (sine, cosine) = rotation.sin_cos();
        (
            SimilarityTransform {
                scale: 1.0,
                rotation_radians: rotation,
                translation_x: center_x - (cosine * center_x - sine * center_y) - f64::from(dx),
                translation_y: center_y - (sine * center_x + cosine * center_y) - f64::from(dy),
            },
            None,
        )
    }
}

/// Each frame of `field` dithered and bent by a quadratic warp of up to a
/// pixel or so at the corners, growing with the frame.
pub fn warped(field: &Field) -> impl Fn(usize) -> Geometry {
    let (center_x, center_y) = (field.width as f64 * 0.5, field.height as f64 * 0.5);
    let scale = field.width.max(field.height) as f64 * 0.5;
    move |frame| {
        let (transform, _) = shifted(frame);
        let bend = 0.5 + 0.1 * frame as f64;
        // The source position of a reference pixel: the dither undone, then
        // the bend.
        let warp = serde_json::from_value(serde_json::json!({
            "order": 2,
            "center_x": center_x,
            "center_y": center_y,
            "scale": scale,
            "x": [
                center_x - transform.translation_x,
                scale,
                0.0,
                0.8 * bend,
                -0.3 * bend,
                0.5 * bend,
            ],
            "y": [
                center_y - transform.translation_y,
                0.0,
                scale,
                -0.4 * bend,
                0.6 * bend,
                0.7 * bend,
            ],
        }))
        .unwrap();
        (transform, Some(warp))
    }
}

/// Two panels of four 80 by 64 monochrome frames each on a 128 by 64
/// canvas, overlapping in columns 48 to 79. The second panel's night was
/// brighter. Two of the first panel's frames lie 8 pixels further left, so
/// it has half its depth in columns 72 to 79, where the second has all of
/// its own.
pub fn mosaic() -> Frames {
    let field = Field {
        width: 128,
        height: 64,
        source_width: 80,
        source_height: 64,
        trail: None,
        panels: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
        ..Field::default()
    };
    let offsets = [
        (0.0, 0.0),
        (1.0, 1.0),
        (-8.0, -1.0),
        (-7.0, 2.0),
        (48.0, 0.0),
        (49.0, -1.0),
        (47.0, 1.0),
        (50.0, 2.0),
    ];
    frames(&field, moved(&offsets), |_| 1.0)
}

/// A star for every 768 pixels of a `width` by `height` field, eight at
/// least, as (x, y, flux), clear of its edges.
fn stars(width: usize, height: usize) -> Vec<(f32, f32, f32)> {
    let mut state = 0x2545_f491_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    (0..(width * height / 768).max(8))
        .map(|_| {
            let x = 8.0 + next() * (width as f32 - 16.0);
            let y = 8.0 + next() * (height as f32 - 16.0);
            (x, y, 400.0 + next() * 4_000.0)
        })
        .collect()
}

/// Uniform noise in `[-amplitude, amplitude)` from a hash of the sample and
/// the frame.
fn noise(index: usize, frame: usize, amplitude: f32) -> f32 {
    let mut hash = (index as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((frame as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    hash ^= hash >> 31;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= hash >> 29;
    ((hash >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0) * amplitude
}

/// The light of `stars` at `(x, y)`.
fn star_light(stars: &[(f32, f32, f32)], x: f32, y: f32) -> f32 {
    stars
        .iter()
        .map(|&(star_x, star_y, flux)| {
            let (dx, dy) = (x - star_x, y - star_y);
            flux * (-(dx * dx + dy * dy) / 4.5).exp()
        })
        .sum()
}

mod tests {
    use super::*;
    use seiza_stacking::{
        BatchStackResult, DrizzleEvaluationPlan, DrizzleOptions, DrizzleResult,
        estimate_drizzle_evaluation_memory, integrate_and_drizzle_registered_frames_banded,
    };

    /// The integration and the drizzle the single call makes of `frames`.
    fn drizzled(frames: &Frames, options: DrizzleOptions) -> (BatchStackResult, DrizzleResult) {
        integrate_and_drizzle_registered_frames_banded(
            frames.count(),
            &frames.stack(),
            &options,
            |index| Ok(frames.registered[index].clone()),
            |index| Ok(frames.source(index)),
            |_, _, _| {},
        )
        .unwrap()
    }

    /// The median difference between `drizzle` and `integration` in each
    /// channel, away from the edges, where both have a value.
    fn median_differences(drizzle: &LinearImage, integration: &LinearImage) -> Vec<f32> {
        assert!(drizzle.dimensions_match(integration));
        (0..drizzle.channels)
            .map(|channel| {
                let mut differences = (8..drizzle.height - 8)
                    .flat_map(|y| (8..drizzle.width - 8).map(move |x| (x, y)))
                    .map(|(x, y)| (y * drizzle.width + x) * drizzle.channels + channel)
                    .map(|at| (drizzle.data[at] - integration.data[at]).abs())
                    .filter(|difference| difference.is_finite())
                    .collect::<Vec<_>>();
                assert!(differences.len() > 1000, "channel {channel}");
                differences.sort_by(f32::total_cmp);
                differences[differences.len() / 2]
            })
            .collect()
    }

    /// A drizzle at the reference's scale lands each source pixel where its
    /// registered sample was integrated, in the channel its photosite
    /// records: a mosaic built with another layout than it declares would
    /// put a sky a hundred or more apart in the wrong channel.
    #[test]
    fn every_kind_of_source_drizzles_onto_its_integration() {
        let unit = DrizzleOptions {
            scale: 1,
            drop_shrink: Some(1.0),
        };
        let mut sources = vec![Source::Mono, Source::Colour];
        sources.extend(layouts().into_iter().map(Source::Bayer));
        sources.extend(
            [layouts()[0], layouts()[7], layouts()[9], layouts()[14]]
                .into_iter()
                .map(Source::BayerPhotosites),
        );
        for source in sources {
            let field = Field::of(source).sized(96, 80);
            let built = frames(&field, shifted, |_| 1.0);
            assert_eq!(built.count(), 8);
            assert_eq!(built.reference(), (96, 80, source.channels()));
            let (integration, drizzle) = drizzled(&built, unit);
            let differences = median_differences(&drizzle.image, &integration.snapshot.image);
            assert!(
                differences.iter().all(|&difference| difference < 10.0),
                "{source:?}: {differences:?}"
            );
        }
    }

    /// Rotated, warped, normalized and weighted frames, which the default
    /// field is not, go through the single call and describe themselves to
    /// a plan.
    #[test]
    fn every_geometry_builds_frames_a_plan_accepts() {
        let candidates = [DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        }];
        let colour = Field {
            normalize: true,
            weights: Some(
                (0..8)
                    .map(|frame| vec![1.0 + 0.1 * frame as f32; 3])
                    .collect(),
            ),
            ..Field::of(Source::Colour).sized(96, 80)
        };
        let mono = Field::default().sized(96, 80);
        let mosaic = Field::of(Source::Bayer(layouts()[6])).sized(96, 80);
        let built = [
            frames(&colour, rotated(&colour), |frame| 1.0 + 0.05 * frame as f32),
            frames(&colour, warped(&colour), |_| 1.0),
            frames(&mono, rotated(&mono), |_| 1.0),
            frames(&mosaic, warped(&mosaic), |_| 1.0),
        ];
        for frames in &built {
            let descriptions = frames.descriptions();
            let plan = DrizzleEvaluationPlan {
                frames: &descriptions,
                candidates: &candidates,
                regions: &[],
                memory_budget_bytes: None,
            };
            let estimate = estimate_drizzle_evaluation_memory(&plan, &frames.stack()).unwrap();
            let (_, _, channels) = frames.reference();
            assert_eq!(
                estimate.accumulator_bytes,
                (8 * channels * 192 * 160) as u64
            );
            assert_eq!(
                estimate.map_bytes > 0,
                frames.mappings[0].warp().is_some(),
                "{:?}",
                frames.field
            );
            let (integration, drizzle) = drizzled(frames, candidates[0]);
            assert_eq!((drizzle.image.width, drizzle.image.height), (192, 160));
            assert_eq!(integration.frames.len(), 8);
            // The normalization matched the brighter frames to the first, so
            // the trail alone was rejected, not a frame's whole sky.
            let rejected = integration
                .snapshot
                .rejected_samples
                .iter()
                .filter(|&&count| count > 0)
                .count();
            assert!(
                rejected < integration.snapshot.rejected_samples.len() / 10,
                "{:?}: {rejected}",
                frames.field
            );
        }
    }

    #[test]
    fn a_mosaic_s_panels_overlap_on_the_canvas() {
        let built = mosaic();
        assert_eq!(built.reference(), (128, 64, 1));
        assert!(
            built
                .sources
                .iter()
                .all(|source| (source.width, source.height) == (80, 64))
        );
        assert_eq!(
            built.stack().mosaic_panels,
            Some(vec![0, 0, 0, 0, 1, 1, 1, 1])
        );
        let (integration, drizzle) = drizzled(
            &built,
            DrizzleOptions {
                scale: 1,
                drop_shrink: Some(1.0),
            },
        );
        // One panel alone, both, and the other alone: four frames at most
        // where one panel reaches, more where both do.
        let coverage = |x: usize| integration.snapshot.coverage[32 * 128 + x];
        assert!(coverage(20) <= 4 && coverage(110) <= 4, "{}", coverage(20));
        assert!(coverage(60) > 4, "{}", coverage(60));
        for x in [20, 60, 110] {
            assert!(drizzle.image.data[32 * 128 + x].is_finite());
            assert!(drizzle.weight.data[32 * 128 + x] > 0.0);
        }
    }
}
