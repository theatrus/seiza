//! How results are compared: known star positions, a crop's sky, noise at
//! matched scales and close pairs.
//!
//! These use nothing an evaluation does not already return: the results,
//! the baseline, the regions, and the crate's own noise, matching and file
//! functions.

use crate::parity::{Set, candidate, region, six};
use seiza_fits::HeaderValue;
use seiza_stacking::{
    BatchStackOptions, DrizzleResult, DrizzleSource, FitsFrame, Interpolation, LinearImage,
    LinearMatchOptions, NormalizationMap, ReferenceRegion, RegisteredFrameMapping,
    SimilarityTransform, cropped_reference_headers, drizzle_reference_headers, frame_noise,
    match_linear, noise_at_scale, write_drizzle_fits_f32,
};
use std::num::NonZeroUsize;

/// A transform that carries a source pixel `(x, y)` to the reference's
/// `(x + dx, y + dy)`, turned by `rotation` about the reference point
/// `(centre_x, centre_y)`.
fn placed(
    dx: f64,
    dy: f64,
    rotation: f64,
    (centre_x, centre_y): (f64, f64),
) -> SimilarityTransform {
    let (sine, cosine) = rotation.sin_cos();
    SimilarityTransform {
        scale: 1.0,
        rotation_radians: rotation,
        translation_x: centre_x - (cosine * centre_x - sine * centre_y) + dx,
        translation_y: centre_y - (sine * centre_x + cosine * centre_y) + dy,
    }
}

/// The source position a transform carries to the reference's `(x, y)`.
fn source_of(transform: &SimilarityTransform, (x, y): (f64, f64)) -> (f64, f64) {
    let (sine, cosine) = transform.rotation_radians.sin_cos();
    let (dx, dy) = (x - transform.translation_x, y - transform.translation_y);
    (
        (cosine * dx + sine * dy) / transform.scale,
        (cosine * dy - sine * dx) / transform.scale,
    )
}

/// Round Gaussian stars on the reference grid, as (x, y, flux).
struct Stars {
    stars: Vec<(f64, f64, f64)>,
    /// Their width, as a standard deviation in reference pixels.
    sigma: f64,
}

impl Stars {
    /// Their light at a reference position.
    fn light(&self, x: f64, y: f64) -> f64 {
        let reach = (8.0 * self.sigma).powi(2);
        self.stars
            .iter()
            .map(|&(star_x, star_y, flux)| {
                let distance = (x - star_x).powi(2) + (y - star_y).powi(2);
                if distance > reach {
                    return 0.0;
                }
                flux * (-distance / (2.0 * self.sigma * self.sigma)).exp()
            })
            .sum()
    }
}

/// Near-Gaussian noise of unit standard deviation from a hash of the frame
/// and the sample: the sum of four uniform values.
fn noise(frame: usize, index: usize) -> f32 {
    let mut hash = (index as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((frame as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    hash ^= hash >> 31;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= hash >> 29;
    let sum = (0..4)
        .map(|part| ((hash >> (16 * part)) & 0xffff) as f32 / 65_536.0)
        .sum::<f32>();
    // Four uniform values have a variance of a third between them.
    (sum - 2.0) * 3.0_f32.sqrt()
}

/// How [`render`] makes a set of frames.
struct Rendering<'a> {
    /// What the frames are, for a failure's message.
    name: &'a str,
    /// The reference's width and height, which are each source's too.
    size: (usize, usize),
    /// Each frame's source-to-reference transform.
    transforms: &'a [SimilarityTransform],
    /// How each frame is registered.
    interpolation: Interpolation,
    /// The points along each side of a source pixel the scene is read at.
    subsamples: usize,
    /// The integration's options.
    stack: BatchStackOptions,
}

/// Frames of a scene on a `width` by `height` reference, with sources of
/// that size: each source pixel is the mean of `scene` over its own square,
/// at `subsamples` by `subsamples` points each carried to the reference by
/// the frame's transform, plus `noise(frame, pixel)`. Each is registered
/// with `interpolation`, and nothing is rejected when `stack` says so.
fn render(
    rendering: Rendering<'_>,
    scene: impl Fn(f64, f64) -> f64,
    noise: impl Fn(usize, usize) -> f32,
) -> Set {
    let Rendering {
        name,
        size: (width, height),
        transforms,
        interpolation,
        subsamples,
        stack,
    } = rendering;
    let canvas = LinearImage::new(width, height, 1, vec![0.0; width * height]).unwrap();
    let whole = region(0, 0, width, height);
    let mut set = Set {
        name: name.to_owned(),
        sources: Vec::new(),
        registered: Vec::new(),
        stack,
    };
    for (frame, transform) in transforms.iter().enumerate() {
        let data = (0..width * height)
            .map(|index| {
                let (x, y) = ((index % width) as f64, (index / width) as f64);
                let mut sum = 0.0;
                for row in 0..subsamples {
                    for column in 0..subsamples {
                        let at = |part: usize| (part as f64 + 0.5) / subsamples as f64 - 0.5;
                        let (at_x, at_y) = transform.apply(x + at(column), y + at(row));
                        sum += scene(at_x, at_y);
                    }
                }
                (sum / (subsamples * subsamples) as f64) as f32 + noise(frame, index)
            })
            .collect();
        let image = LinearImage::new(width, height, 1, data).unwrap();
        let mapping = RegisteredFrameMapping::new(
            width,
            height,
            *transform,
            NormalizationMap::identity(&canvas),
        )
        .unwrap();
        set.registered.push(
            mapping
                .extract_region_with(&image, whole, interpolation)
                .unwrap(),
        );
        set.sources.push(DrizzleSource {
            image,
            layout: None,
            mapping,
        });
    }
    set
}

/// Integration options that reject nothing: for frames without noise, which
/// give a rejection no scatter to measure a star's sampling against.
fn unrejecting() -> BatchStackOptions {
    BatchStackOptions {
        minimum_sigma: 1.0e6,
        ..Default::default()
    }
}

/// The intensity-weighted centroid of a one-channel image, over the samples
/// that have a value.
fn centroid(image: &LinearImage) -> (f64, f64) {
    let (mut sum, mut sum_x, mut sum_y) = (0.0, 0.0, 0.0);
    for (index, &value) in image.data.iter().enumerate() {
        if value.is_finite() {
            let value = f64::from(value);
            sum += value;
            sum_x += value * (index % image.width) as f64;
            sum_y += value * (index / image.width) as f64;
        }
    }
    (sum_x / sum, sum_y / sum)
}

/// A star at a known place in each source is, in every candidate's result
/// over every region, where the frames' mappings and the region's origin
/// say: a position `P` on the reference grid is
/// `(P + 0.5) * scale - 0.5 - scale * origin` in the result.
#[test]
fn a_known_star_lands_where_its_mapping_says() {
    let (width, height) = (96, 72);
    let star = (41.3, 30.7);
    let stars = Stars {
        stars: vec![(star.0, star.1, 1_000.0)],
        sigma: 1.4,
    };
    let middle = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
    // Sixteen frames a quarter of a pixel apart each way, on whole-pixel
    // moves of their own; and eight dithered unevenly and turned by up to
    // two degrees.
    let lattice = (0..16)
        .map(|frame| {
            let (column, row) = (frame % 4, frame / 4);
            placed(
                column as f64 * 0.25 + ((frame * 7) % 5) as f64 - 2.0,
                row as f64 * 0.25 + ((frame * 3) % 4) as f64 - 1.0,
                0.0,
                middle,
            )
        })
        .collect::<Vec<_>>();
    let turned = (0..8)
        .map(|frame| {
            let (dx, dy) = crate::frames::SHIFTS[frame];
            placed(
                f64::from(dx),
                f64::from(dy),
                0.01 * (frame as f64 - 3.5),
                middle,
            )
        })
        .collect::<Vec<_>>();
    let mut candidates = six();
    candidates.extend([candidate(3, None), candidate(4, None)]);
    let regions = [
        region(0, 0, width, height),
        region(28, 19, 27, 23),
        region(31, 22, 20, 19),
    ];
    for (name, transforms) in [
        ("a quarter-pixel lattice", lattice),
        ("turned frames", turned),
    ] {
        let set = render(
            Rendering {
                name,
                size: (width, height),
                transforms: &transforms,
                interpolation: Interpolation::Bilinear,
                subsamples: 4,
                stack: unrejecting(),
            },
            |x, y| stars.light(x, y),
            |_, _| 0.0,
        );
        // The star is where each frame's mapping puts it in that frame's
        // source: the mapping carries that source position to the star's
        // place on the reference.
        for (transform, source) in transforms.iter().zip(&set.sources) {
            let (source_x, source_y) = source_of(transform, star);
            let back = source.mapping.transform().apply(source_x, source_y);
            assert!((back.0 - star.0).abs() < 1e-9 && (back.1 - star.1).abs() < 1e-9);
            let found = centroid(&source.image);
            assert!(
                (found.0 - source_x).abs() < 0.01 && (found.1 - source_y).abs() < 0.01,
                "{name}: {found:?}, not ({source_x}, {source_y})"
            );
        }

        let evaluation = set.evaluate(&candidates, &regions);
        let mut worst = 0.0_f64;
        for (at, region) in regions.iter().enumerate() {
            // The conventional integration, on the reference grid.
            let baseline = evaluation.baseline.snapshot.image.crop(*region).unwrap();
            let found = centroid(&baseline);
            let expected = (star.0 - region.x as f64, star.1 - region.y as f64);
            assert!(
                (found.0 - expected.0).abs() < 0.05 && (found.1 - expected.1).abs() < 0.05,
                "{name}, baseline, region {at}: {found:?}, not {expected:?}"
            );
            for (index, options) in candidates.iter().enumerate() {
                let result = evaluation.result(index, at).unwrap();
                let scale = f64::from(options.scale);
                let expected = (
                    (star.0 + 0.5) * scale - 0.5 - scale * region.x as f64,
                    (star.1 + 0.5) * scale - 0.5 - scale * region.y as f64,
                );
                let found = centroid(&result.image);
                // In output pixels, which are `1 / scale` of a reference
                // pixel.
                let error = (found.0 - expected.0)
                    .abs()
                    .max((found.1 - expected.1).abs());
                worst = worst.max(error);
                assert!(
                    error < 0.05,
                    "{name}, candidate {index}, region {at}: {found:?}, not {expected:?}"
                );
                // And back: the centroid measured in a region's result, on
                // the reference grid.
                let reference = (
                    (found.0 + 0.5) / scale - 0.5 + region.x as f64,
                    (found.1 + 0.5) / scale - 0.5 + region.y as f64,
                );
                assert!(
                    (reference.0 - star.0).abs() < 0.05 / scale
                        && (reference.1 - star.1).abs() < 0.05 / scale
                );
            }
        }
        println!("{name}: the worst centroid is {worst:.4} output pixels from its place");
    }
}

fn card(headers: &[(String, HeaderValue)], key: &str) -> Option<f64> {
    headers
        .iter()
        .find(|(name, _)| name == key)
        .and_then(|(_, value)| value.as_f64())
}

fn wcs_of(headers: &[(String, HeaderValue)]) -> seiza::Wcs {
    seiza::Wcs::from_fits_values(
        |key| card(headers, key),
        |key| {
            headers
                .iter()
                .find(|(name, _)| name == key)
                .and_then(|(_, value)| value.as_str().map(str::to_owned))
        },
    )
    .unwrap()
}

/// A region's drizzle, written with the reference's headers moved to the
/// region's origin, reads back on the sky the whole drizzle has there.
#[test]
fn a_written_region_reads_back_on_the_same_sky() {
    let set = crate::parity::mono(96, 80);
    let regions = [region(11, 7, 40, 30), set.whole()];
    let candidates = [
        candidate(2, None),
        candidate(3, Some(0.7)),
        candidate(1, None),
    ];
    let evaluation = set.evaluate(&candidates, &regions);
    let (accepted, rejected) = (
        evaluation.baseline.snapshot.accepted_frames,
        evaluation.baseline.snapshot.rejected_frames,
    );
    // The reference frame's solution: a tangent plane with distortion.
    let solved: Vec<(String, HeaderValue)> = [
        ("CTYPE1", HeaderValue::String("RA---TAN-SIP".into())),
        ("CTYPE2", HeaderValue::String("DEC--TAN-SIP".into())),
        ("CRVAL1", HeaderValue::Float(10.68)),
        ("CRVAL2", HeaderValue::Float(41.27)),
        ("CRPIX1", HeaderValue::Float(48.25)),
        ("CRPIX2", HeaderValue::Float(40.5)),
        ("CD1_1", HeaderValue::Float(-1.95e-4)),
        ("CD1_2", HeaderValue::Float(2.0e-6)),
        ("CD2_1", HeaderValue::Float(-2.0e-6)),
        ("CD2_2", HeaderValue::Float(1.95e-4)),
        ("A_ORDER", HeaderValue::Integer(2)),
        ("A_2_0", HeaderValue::Float(3.1e-6)),
        ("A_0_2", HeaderValue::Float(-1.2e-6)),
        ("B_ORDER", HeaderValue::Integer(2)),
        ("B_1_1", HeaderValue::Float(2.2e-6)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect();
    let directory = tempfile::tempdir().unwrap();

    for extension in ["fits", "xisf"] {
        for (index, options) in candidates.iter().enumerate() {
            let scale = f64::from(options.scale);
            let write = |name: &str, result: &DrizzleResult, headers: &[(String, HeaderValue)]| {
                let path = directory.path().join(format!("{name}-{index}.{extension}"));
                write_drizzle_fits_f32(&path, result, accepted, rejected, headers).unwrap();
                path
            };
            let part_result = evaluation.result(index, 0).unwrap();
            let whole_result = evaluation.result(index, 1).unwrap();
            let part_path = write(
                "region",
                part_result,
                &cropped_reference_headers(&solved, regions[0]),
            );
            let whole_path = write("whole", whole_result, &solved);
            // The whole grid is a region like any other: its headers are
            // the reference's own, and its file the whole drizzle's.
            let as_region = write(
                "whole-as-region",
                whole_result,
                &cropped_reference_headers(&solved, regions[1]),
            );
            assert!(std::fs::read(&as_region).unwrap() == std::fs::read(&whole_path).unwrap());

            let part = FitsFrame::open(&part_path).unwrap();
            let whole = FitsFrame::open(&whole_path).unwrap();
            // The pixels are the result's, and the whole drizzle's over the
            // region.
            let same = |read: &LinearImage, written: &LinearImage| {
                read.dimensions_match(written)
                    && read.data.iter().zip(&written.data).all(|(read, written)| {
                        read.to_bits() == written.to_bits() || (read.is_nan() && written.is_nan())
                    })
            };
            assert!(same(&part.image, &part_result.image), "{extension} {index}");
            assert!(
                same(&whole.image, &whole_result.image),
                "{extension} {index}"
            );
            let window = ReferenceRegion {
                x: 11 * options.scale as usize,
                y: 7 * options.scale as usize,
                width: 40 * options.scale as usize,
                height: 30 * options.scale as usize,
            };
            assert!(same(&part.image, &whole.image.crop(window).unwrap()));

            // The reference pixel moved to the region's origin, then to the
            // finer grid, in FITS's count from 1.
            assert_eq!(
                card(&part.headers, "CRPIX1"),
                Some((48.25 - 0.5 - 11.0) * scale + 0.5),
                "{extension} {index}"
            );
            assert_eq!(
                card(&part.headers, "CRPIX2"),
                Some((40.5 - 0.5 - 7.0) * scale + 0.5),
                "{extension} {index}"
            );
            assert_eq!(
                card(&whole.headers, "CRPIX1"),
                Some((48.25 - 0.5) * scale + 0.5)
            );
            assert_eq!(card(&part.headers, "DRIZSCL"), Some(scale));
            // The matrix and the distortion are the whole drizzle's.
            let expected = drizzle_reference_headers(&solved, options.scale);
            for key in [
                "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "A_2_0", "A_0_2", "B_1_1",
            ] {
                let written = card(&part.headers, key).unwrap();
                assert_eq!(Some(written), card(&whole.headers, key), "{key}");
                let wanted = card(&expected, key).unwrap();
                assert!(
                    (written - wanted).abs() <= 1e-12 * wanted.abs(),
                    "{extension} {index} {key}: {written}, not {wanted}"
                );
            }

            // A pixel of the region's file and the pixel `scale` times the
            // origin further on in the whole drizzle's are the same sky, to
            // a billionth of an output pixel.
            let (part_wcs, whole_wcs) = (wcs_of(&part.headers), wcs_of(&whole.headers));
            let pixel_degrees = 1.95e-4 / scale;
            for (x, y) in [
                (0.0, 0.0),
                (17.25, 30.5),
                (40.0 * scale - 1.0, 30.0 * scale - 1.0),
            ] {
                let here = part_wcs.pixel_to_world(x, y);
                let there = whole_wcs.pixel_to_world(x + 11.0 * scale, y + 7.0 * scale);
                assert!(
                    (here.0 - there.0).abs() <= 1e-9 * pixel_degrees
                        && (here.1 - there.1).abs() <= 1e-9 * pixel_degrees,
                    "{extension} {index} ({x}, {y}): {here:?} against {there:?}"
                );
            }
        }
    }
}

/// The mean of each `block` by `block` square of a one-channel image whose
/// sides are multiples of it.
fn block_mean(image: &LinearImage, block: usize) -> LinearImage {
    let (width, height) = (image.width / block, image.height / block);
    let data = (0..width * height)
        .map(|index| {
            let (x, y) = (index % width * block, index / width * block);
            let sum = (0..block * block)
                .map(|at| image.data[(y + at / block) * image.width + x + at % block])
                .sum::<f32>();
            sum / (block * block) as f32
        })
        .collect();
    LinearImage::new(width, height, 1, data).unwrap()
}

fn blocks(block: usize) -> NonZeroUsize {
    NonZeroUsize::new(block).unwrap()
}

/// Background noise is compared between the conventional integration and a
/// drizzle over the same sky, in blocks of the same sky: 8 native pixels
/// against 16 at twice the scale. Where a region is too small for a scale,
/// there is no reading, not a poor one.
#[test]
fn noise_compares_at_matched_sky_scales() {
    // Sky without stars: noise of standard deviation 12 on a plane that
    // slopes across the field, which gives the two images a signal to be
    // matched on and which second differences cancel.
    let (width, height) = (768, 640);
    let transforms = crate::frames::SHIFTS
        .iter()
        .map(|&(dx, dy)| placed(f64::from(dx), f64::from(dy), 0.0, (0.0, 0.0)))
        .collect::<Vec<_>>();
    let set = render(
        Rendering {
            name: "sky without stars",
            size: (width, height),
            transforms: &transforms,
            interpolation: Interpolation::Bilinear,
            subsamples: 1,
            stack: BatchStackOptions::default(),
        },
        |x, y| 300.0 + 0.5 * x + 0.3 * y,
        |frame, index| 12.0 * noise(frame, index),
    );
    let sky = region(128, 64, 512, 512);
    let small = region(320, 256, 128, 128);
    let candidates = [
        candidate(2, None),
        candidate(2, Some(0.6)),
        candidate(1, None),
    ];
    let evaluation = set.evaluate(&candidates, &[sky, small]);

    let baseline = evaluation.baseline.snapshot.crop(sky).unwrap().image;
    assert_eq!((baseline.width, baseline.height), (512, 512));
    let fine_baseline = frame_noise(&baseline).unwrap()[0];
    for (index, options) in candidates.iter().enumerate() {
        let scale = options.scale as usize;
        let result = evaluation.result(index, 0).unwrap();
        assert_eq!(
            (result.image.width, result.image.height),
            (512 * scale, 512 * scale)
        );

        // On the baseline's grid, over the sky both have: a sample missing
        // from either is missing from both, and the share left out is
        // reported.
        let mut averaged = block_mean(&result.image, scale);
        let mut common = baseline.clone();
        let mut masked = 0;
        for (drizzled, integrated) in averaged.data.iter_mut().zip(&mut common.data) {
            if drizzled.is_nan() || integrated.is_nan() {
                (*drizzled, *integrated) = (f32::NAN, f32::NAN);
                masked += 1;
            }
        }
        let masked_fraction = masked as f64 / common.data.len() as f64;
        assert_eq!(masked_fraction, 0.0, "candidate {index}");

        // One normalization served both, so they are on one scale: the fit
        // that would align them finds nothing to do.
        let fit = match_linear(&averaged, &common, None, &LinearMatchOptions::default()).unwrap();
        assert!(
            (fit[0].gain - 1.0).abs() < 1e-3,
            "candidate {index}: gain {}",
            fit[0].gain
        );
        assert!(fit[0].offset.abs() < 0.5, "candidate {index}: {:?}", fit[0]);

        // The same sky in each block: 4 and 8 native pixels against 4 and 8
        // times the scale.
        let mut readings = Vec::new();
        for native in [4, 8] {
            let integrated = noise_at_scale(&common, blocks(native)).unwrap()[0];
            let drizzled = noise_at_scale(&result.image, blocks(native * scale)).unwrap()[0];
            assert!(integrated > 0.0 && drizzled > 0.0);
            // Eight frames of noise 12 leave about 4.2 a pixel, and a block
            // of `native` pixels a side that over `native`, less what the
            // resampling shares between neighbours. Both images hold the
            // same frames' noise, so at matched scales they read alike.
            assert!(
                integrated < 4.3 / native as f32 && integrated > 2.0 / native as f32,
                "{integrated} in blocks of {native}"
            );
            let ratio = drizzled / integrated;
            assert!(
                (0.8..1.25).contains(&ratio),
                "candidate {index}, {native} pixels: {drizzled} against {integrated}"
            );
            readings.push((native, integrated, drizzled));
        }
        // 16 native pixels leave 32 blocks a side, fewer than the 1,024
        // differences an axis a reading needs: unavailable, for both.
        assert_eq!(noise_at_scale(&common, blocks(16)), None);
        assert_eq!(noise_at_scale(&result.image, blocks(16 * scale)), None);
        // A 128 by 128 region is too small at every one of these scales.
        let small_baseline = evaluation.baseline.snapshot.crop(small).unwrap().image;
        let small_result = evaluation.result(index, 1).unwrap();
        for native in [4, 8, 16] {
            assert_eq!(noise_at_scale(&small_baseline, blocks(native)), None);
            assert_eq!(
                noise_at_scale(&small_result.image, blocks(native * scale)),
                None
            );
        }

        // Noise from pixel to pixel is a separate reading, and a low one on
        // drizzled data, whose neighbours share noise: against independent
        // pixels, which would read `block` times their blocks' noise, it
        // falls short.
        let fine = frame_noise(&result.image).unwrap()[0];
        let matched = readings[1].2 * (8 * scale) as f32;
        assert!(
            fine < matched,
            "candidate {index}: {fine} against {matched}"
        );
        println!(
            "candidate {index} ({scale}x, drop {:?}): masked {masked_fraction}, gain {:.5}, \
             noise in blocks of (native pixels, baseline, drizzle) {readings:?}; pixel to pixel \
             {fine:.3} (reads low on drizzled data: {:.2} of its blocks' noise), baseline \
             {fine_baseline:.3}",
            options.drop_shrink,
            fit[0].gain,
            fine / matched,
        );
    }
}

/// How deep the valley between two equal stars is in `image`, whose pixel
/// `(0, 0)` is at `origin` of the reference grid at `scale` pixels per
/// reference pixel: one less the least value between the stars over the
/// fainter star's peak. Each is read from the image's own pixels: along the
/// pair's axis the image is reduced to the largest value within a reference
/// pixel either side of it; a star's peak is the largest of those within
/// three quarters of a reference pixel of its place, and the valley the
/// least between the two peaks found.
fn valley_depth(
    image: &LinearImage,
    scale: usize,
    origin: (usize, usize),
    first: (f64, f64),
    second: (f64, f64),
) -> f64 {
    let along_x = first.1 == second.1;
    let place = |(x, y): (f64, f64)| {
        let at = |position: f64, origin: usize| {
            (position + 0.5) * scale as f64 - 0.5 - (scale * origin) as f64
        };
        let (x, y) = (at(x, origin.0), at(y, origin.1));
        if along_x { (x, y) } else { (y, x) }
    };
    let (start, across) = place(first);
    let (end, _) = place(second);
    let value = |along: usize, across: usize| {
        let (x, y) = if along_x {
            (along, across)
        } else {
            (across, along)
        };
        f64::from(image.data[y * image.width + x])
    };
    let reach = scale as f64;
    let ridge = |along: usize| {
        ((across - reach).ceil() as usize..=(across + reach).floor() as usize)
            .map(|across| value(along, across))
            .fold(f64::MIN, f64::max)
    };
    let peak = |at: f64| {
        let near = 0.75 * scale as f64;
        ((at - near).ceil() as usize..=(at + near).floor() as usize)
            .map(|along| (ridge(along), along))
            .fold(
                (f64::MIN, 0),
                |best, found| if found.0 > best.0 { found } else { best },
            )
    };
    let (first_peak, from) = peak(start);
    let (second_peak, to) = peak(end);
    let valley = (from..=to).map(ridge).fold(f64::MAX, f64::min);
    1.0 - valley / first_peak.min(second_peak)
}

/// Two stars two pixels apart, under a point spread 1.6 pixels wide, are
/// drawn further apart by a drizzle at twice the scale only when the frames
/// sample the sky between the reference's pixels. A narrower profile from
/// frames that all share one sub-pixel position is not resolution.
#[test]
fn a_close_pair_is_recovered_only_where_the_sampling_allows() {
    let (width, height) = (176, 112);
    // A full width at half maximum of 1.6 pixels.
    let sigma = 1.6 / (2.0 * (2.0 * 2.0_f64.ln()).sqrt());
    // Eight pairs along each axis, each at its own place between the
    // reference's pixels, so that no one alignment of a pair with the grid
    // decides the outcome.
    let mut pairs = Vec::new();
    for pair in 0..8 {
        let phase = pair as f64 / 8.0;
        let across = ((pair * 3) % 8) as f64 / 8.0;
        let x = 16.0 + 18.0 * pair as f64 + phase;
        pairs.push(((x, 24.0 + across), (x + 2.0, 24.0 + across)));
        let y = 48.0 + 6.0 * pair as f64 + phase;
        let x = 20.0 + 18.0 * pair as f64 + across;
        pairs.push(((x, y), (x, y + 2.0)));
    }
    let stars = Stars {
        stars: pairs
            .iter()
            .flat_map(|&(first, second)| [first, second])
            .map(|(x, y)| (x, y, 1_000.0))
            .collect(),
        sigma,
    };
    // Whole-pixel moves; and the same with each half-pixel position twice.
    let moves = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (2.0, -1.0),
        (-1.0, 2.0),
        (3.0, 0.0),
        (-2.0, -2.0),
    ];
    let whole_pixels = moves
        .iter()
        .map(|&(dx, dy)| placed(dx, dy, 0.0, (0.0, 0.0)))
        .collect::<Vec<_>>();
    let half_pixels = moves
        .iter()
        .enumerate()
        .map(|(frame, &(dx, dy))| {
            placed(
                dx + 0.5 * (frame % 2) as f64,
                dy + 0.5 * (frame / 2 % 2) as f64,
                0.0,
                (0.0, 0.0),
            )
        })
        .collect::<Vec<_>>();
    // The candidate the pair is read in, and the drizzle at the reference's
    // scale beside it.
    let candidates = [candidate(2, Some(0.6)), candidate(1, Some(0.6))];
    let within = region(8, 12, 160, 92);
    let mut depths = Vec::new();
    for (name, transforms) in [
        ("half-pixel dithers", half_pixels),
        ("whole-pixel moves", whole_pixels),
    ] {
        // The point spread is integrated over each source pixel, and the
        // conventional integration is given the sharper resampling. The
        // frames carry no noise, so nothing is rejected.
        let set = render(
            Rendering {
                name,
                size: (width, height),
                transforms: &transforms,
                interpolation: Interpolation::Lanczos3,
                subsamples: 8,
                stack: unrejecting(),
            },
            |x, y| stars.light(x, y),
            |_, _| 0.0,
        );
        let evaluation = set.evaluate(&candidates, &[within]);
        let baseline = evaluation.baseline.snapshot.crop(within).unwrap().image;
        let drizzled = &evaluation.result(0, 0).unwrap().image;
        assert!(
            drizzled.data.iter().all(|value| value.is_finite()),
            "{name}"
        );
        let mean = |image: &LinearImage, scale: usize| {
            pairs
                .iter()
                .map(|&(first, second)| {
                    valley_depth(image, scale, (within.x, within.y), first, second)
                })
                .sum::<f64>()
                / pairs.len() as f64
        };
        let (integrated, drizzle) = (mean(&baseline, 1), mean(drizzled, 2));
        println!(
            "{name}: mean valley depth {integrated:.4} in the conventional integration, \
             {drizzle:.4} at 2x with drops of 0.6"
        );
        depths.push((integrated, drizzle));
    }
    let (half, whole) = (depths[0], depths[1]);
    // Sampled between the pixels, the pair is drawn apart.
    assert!(half.1 > half.0, "{half:?}");
    // Sampled at one position, it is not: the finer grid repeats the
    // reference's pixels.
    assert!(whole.1 <= whole.0 + 0.02, "{whole:?}");
    // The pairs themselves are resolved somewhere: the comparison is not
    // between two blurs.
    assert!(half.1 > 0.05, "{half:?}");
}
