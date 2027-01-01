//! Is drizzle worth trying on these frames, and which settings deserve a
//! full integration?
//!
//! Usage: `cargo run --release -p seiza-stacking --example drizzle_evaluation [-- OUTPUT_DIR]`
//!
//! Needs no files: it makes twelve undersampled frames with known sub-pixel
//! shifts, then follows a host's steps:
//!
//! 1. `analyze_drizzle_geometry`: where the frames sample the reference
//!    grid, and the coverage each setting would have, from the mappings.
//! 2. `estimate_drizzle_evaluation_memory`: what the next step would hold.
//! 3. `evaluate_drizzle_candidates`: six settings over three regions from
//!    one integration.
//! 4. Each region against the same part of the plain integration: the same
//!    stars' widths, fluxes and centroids, noise in equal patches of sky,
//!    and how deep the gap between two close stars is.
//!
//! With OUTPUT_DIR it also writes one region and the integration beside it,
//! each with its own part of the reference's WCS.
//!
//! A host with its own files replaces `Frames`: a mapping per frame in
//! Seiza's convention (source to reference, pixels counted from 0 with
//! centres on whole numbers), the frames registered onto the reference grid
//! with NaN where they have no data, and the calibrated sources the mappings
//! were made for, neither debayered nor resampled.

use seiza_fits::HeaderValue;
use seiza_stacking::{
    BatchStackOptions, DrizzleEvaluationPlan, DrizzleGeometryOptions, DrizzleOptions,
    DrizzleSource, DrizzleSourceFrame, Interpolation, LinearImage, NormalizationMap,
    ReferenceRegion, RegisteredFrameMapping, SimilarityTransform, analyze_drizzle_geometry,
    cropped_reference_headers, estimate_drizzle_evaluation_memory, evaluate_drizzle_candidates,
    frame_noise, noise_at_scale, write_drizzle_fits_f32, write_fits_f32,
};
use std::num::NonZeroUsize;
use std::path::PathBuf;

const WIDTH: usize = 1152;
const HEIGHT: usize = 640;
/// The stars' FWHM in reference pixels: fewer than two, so undersampled.
const FWHM: f64 = 1.7;
/// Two equal stars this close, in reference pixels, at the first's place.
const PAIR: (f64, f64, f64) = (300.0, 300.0, 2.0);

/// What the example makes in place of a host's files.
struct Frames {
    sources: Vec<LinearImage>,
    mappings: Vec<RegisteredFrameMapping>,
}

/// A repeatable sequence of values from 0 to 1.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (value >> 40) as f64 / (1_u64 << 24) as f64
    }
}

impl Frames {
    fn make() -> Self {
        let mut random = Random(1);
        // Stars on the left half of the field, as (x, y, flux); the right
        // half is blank sky.
        let mut stars = vec![
            (PAIR.0, PAIR.1, 30_000.0),
            (PAIR.0 + PAIR.2, PAIR.1, 30_000.0),
        ];
        for row in 0..12 {
            for column in 0..12 {
                let place = |cell: usize, shift: f64| 50.0 + 40.0 * cell as f64 + 8.0 * shift;
                let star = (
                    place(column, random.next()),
                    place(row, random.next()),
                    8_000.0 + 30_000.0 * random.next(),
                );
                if (star.0 - PAIR.0).hypot(star.1 - PAIR.1) > 24.0 {
                    stars.push(star);
                }
            }
        }
        let blank = LinearImage::new(WIDTH, HEIGHT, 1, vec![0.0; WIDTH * HEIGHT]).unwrap();
        let (mut sources, mut mappings) = (Vec::new(), Vec::new());
        for frame in 0..12 {
            // The first frame is the reference; the rest are dithered by up
            // to 12 pixels, at no particular fraction of one.
            let shift = |value: f64| {
                if frame == 0 { 0.0 } else { 24.0 * value - 12.0 }
            };
            let (dx, dy) = (shift(random.next()), shift(random.next()));
            let mut data = (0..WIDTH * HEIGHT)
                .map(|_| {
                    let noise = (0..4).map(|_| random.next()).sum::<f64>() - 2.0;
                    (1000.0 + 20.0 * noise) as f32
                })
                .collect::<Vec<_>>();
            for &(x, y, flux) in &stars {
                add_star(&mut data, (x - dx, y - dy), flux);
            }
            sources.push(LinearImage::new(WIDTH, HEIGHT, 1, data).unwrap());
            // Source to reference. Nothing was scaled here, so the
            // normalization is the identity; a host's own gains and offsets
            // belong in it, and in its registered frames alike.
            let transform = SimilarityTransform {
                scale: 1.0,
                rotation_radians: 0.0,
                translation_x: dx,
                translation_y: dy,
            };
            let normalization = NormalizationMap::identity(&blank);
            mappings.push(
                RegisteredFrameMapping::new(WIDTH, HEIGHT, transform, normalization).unwrap(),
            );
        }
        Self { sources, mappings }
    }

    /// The frame on the reference grid, NaN where it does not reach.
    fn registered(&self, index: usize) -> seiza_stacking::Result<LinearImage> {
        let whole = region(0, 0, WIDTH, HEIGHT);
        self.mappings[index].extract_region_with(
            &self.sources[index],
            whole,
            Interpolation::Lanczos3,
        )
    }
}

/// Add a Gaussian star's light, averaged over each pixel's square.
fn add_star(data: &mut [f32], (x, y): (f64, f64), flux: f64) {
    const PARTS: i32 = 5;
    let falloff = 4.0 * std::f64::consts::LN_2 / (FWHM * FWHM);
    let peak = flux * falloff / std::f64::consts::PI;
    for row in y as usize - 8..y as usize + 9 {
        for column in x as usize - 8..x as usize + 9 {
            let mut sum = 0.0;
            for part in 0..PARTS * PARTS {
                let at = |part: i32| (f64::from(part) + 0.5) / f64::from(PARTS) - 0.5;
                let (dx, dy) = (
                    column as f64 + at(part % PARTS) - x,
                    row as f64 + at(part / PARTS) - y,
                );
                sum += (-falloff * (dx * dx + dy * dy)).exp();
            }
            data[row * WIDTH + column] += (peak * sum / f64::from(PARTS * PARTS)) as f32;
        }
    }
}

fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
    ReferenceRegion {
        x,
        y,
        width,
        height,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os().nth(1).map(PathBuf::from);
    let frames = Frames::make();
    let sources = frames
        .mappings
        .iter()
        .map(|mapping| DrizzleSourceFrame {
            mapping,
            width: WIDTH,
            height: HEIGHT,
            layout: None,
        })
        .collect::<Vec<_>>();
    let candidates =
        [(1, 0.6), (1, 0.85), (1, 1.0), (2, 0.6), (2, 0.85), (2, 1.0)].map(|(scale, drop)| {
            DrizzleOptions {
                scale,
                drop_shrink: Some(drop),
            }
        });
    let names = ["stars", "sky", "edge"];
    let regions = [
        region(32, 32, 512, 512),
        region(600, 64, 512, 512),
        region(0, 0, 96, 96),
    ];
    let plan = DrizzleEvaluationPlan {
        frames: &sources,
        candidates: &candidates,
        regions: &regions,
        memory_budget_bytes: Some(2 << 30),
    };

    println!("1. Geometry, from the mappings alone");
    let geometry = analyze_drizzle_geometry(&plan, &DrizzleGeometryOptions::default())?;
    for (name, found) in names.iter().zip(&geometry.regions) {
        let phases = &found.phases[0];
        println!(
            "  {name}: {} frames reach it, {:?} distinct sub-pixel positions",
            found.reaching_frames, phases.distinct_phases
        );
        for coverage in &found.coverage {
            let channel = &coverage.channels[0];
            println!(
                "    {}: no weight on {:.4}% inside and {:.4}% at the edge; weight, median {:.2} \
                 and lower decile {:.2}",
                label(&coverage.options),
                100.0 * channel.interior_hole_fraction,
                100.0 * channel.boundary_hole_fraction,
                channel.weight_median.unwrap_or(f32::NAN.into()),
                channel.weight_lower_decile.unwrap_or(f32::NAN.into()),
            );
        }
    }

    let stack = BatchStackOptions::default();
    let memory = estimate_drizzle_evaluation_memory(&plan, &stack)?;
    println!(
        "2. An evaluation would hold {:.0} MiB at most",
        memory.peak_bytes as f64 / f64::from(1 << 20)
    );

    let evaluation = evaluate_drizzle_candidates(
        &plan,
        &stack,
        |index| frames.registered(index),
        |index| {
            Ok(DrizzleSource {
                image: frames.sources[index].clone(),
                layout: None,
                mapping: frames.mappings[index].clone(),
            })
        },
        |_, _, _| {},
    )?;
    let report = &evaluation.report;
    println!(
        "3. Six settings over three regions, reading {} registered frames and {} sources once: \
         {:.2} s integrating, {:.2} s drizzling",
        report.registered_loads,
        report.source_loads,
        report.integration_seconds,
        report.drizzle_seconds
    );

    println!("4. Against the integration");
    let baseline = evaluation.baseline.snapshot.crop(regions[0])?.image;
    let stars = detect(&baseline);
    let plain = measure(&baseline, 1, &stars);
    println!("  stars: {} found in the integration", stars.len());
    println!(
        "    integration: gap between the close pair {:.0}% of the fainter peak",
        100.0 * gap(&baseline, 1, regions[0])
    );
    for (index, options) in candidates.iter().enumerate() {
        let result = evaluation.result(index, 0).unwrap();
        let scale = options.scale as usize;
        let found = measure(&result.image, scale, &stars);
        let matched = plain
            .iter()
            .zip(&found)
            .filter_map(|(plain, found)| Some((plain.as_ref()?, found.as_ref()?)))
            .collect::<Vec<_>>();
        // 100 x (integration's FWHM - candidate's) / integration's, star by
        // star: a change in measured width, not in itself resolution.
        let (change, spread) = middle(
            matched
                .iter()
                .map(|(plain, found)| 100.0 * (plain.fwhm - found.fwhm) / plain.fwhm),
        );
        let (width, _) = middle(matched.iter().map(|(_, found)| found.fwhm));
        let (flux, flux_spread) =
            middle(matched.iter().map(|(plain, found)| found.flux / plain.flux));
        let (moved, _) = middle(
            matched
                .iter()
                .map(|(plain, found)| (plain.x - found.x).hypot(plain.y - found.y)),
        );
        println!(
            "    {}: {} matched, FWHM {width:.3} px, narrower by {change:.1}% (spread \
             {spread:.1}), flux x {flux:.4} (spread {flux_spread:.4}), centroids {moved:.3} px \
             apart, gap {:.0}%",
            label(options),
            matched.len(),
            100.0 * gap(&result.image, scale, regions[0]),
        );
    }

    // One normalization served the integration and every candidate, so they
    // are on one photometric scale.
    let sky = evaluation.baseline.snapshot.crop(regions[1])?.image;
    for (index, options) in candidates.iter().enumerate() {
        let scale = options.scale as usize;
        let mut drizzled = evaluation.result(index, 1).unwrap().image.clone();
        let mut integrated = sky.clone();
        let masked = mask_together(&mut integrated, &mut drizzled, scale);
        print!("  sky, {}: {masked:.3}% masked", label(options));
        for native in [4, 8, 16] {
            let block = |side| NonZeroUsize::new(side).unwrap();
            match (
                noise_at_scale(&integrated, block(native)),
                noise_at_scale(&drizzled, block(native * scale)),
            ) {
                (Some(plain), Some(found)) => print!(
                    "; noise in {native} px squares {:.3} against {:.3}",
                    found[0], plain[0]
                ),
                _ => print!("; {native} px squares unavailable, too few of them"),
            }
        }
        // Neighbouring drizzled pixels share noise, so this reads low.
        println!(
            "; pixel to pixel {:.2} against {:.2}",
            frame_noise(&drizzled).map_or(f32::NAN, |noise| noise[0]),
            frame_noise(&integrated).map_or(f32::NAN, |noise| noise[0]),
        );
    }

    if let Some(output) = output {
        std::fs::create_dir_all(&output)?;
        let headers = [
            ("CTYPE1", HeaderValue::String("RA---TAN".into())),
            ("CTYPE2", HeaderValue::String("DEC--TAN".into())),
            ("CRVAL1", HeaderValue::Float(150.0)),
            ("CRVAL2", HeaderValue::Float(30.0)),
            ("CRPIX1", HeaderValue::Float(576.5)),
            ("CRPIX2", HeaderValue::Float(320.5)),
            ("CD1_1", HeaderValue::Float(-0.001)),
            ("CD1_2", HeaderValue::Float(0.0)),
            ("CD2_1", HeaderValue::Float(0.0)),
            ("CD2_2", HeaderValue::Float(0.001)),
        ]
        .map(|(key, value)| (key.to_string(), value));
        let headers = cropped_reference_headers(&headers, regions[0]);
        let part = evaluation.baseline.snapshot.crop(regions[0])?;
        write_fits_f32(output.join("stars-integration.fits"), &part, &headers)?;
        write_drizzle_fits_f32(
            output.join("stars-2x-0.85.fits"),
            evaluation.result(4, 0).unwrap(),
            part.accepted_frames,
            part.rejected_frames,
            &headers,
        )?;
        println!(
            "Wrote the stars region and its integration to {}",
            output.display()
        );
    }
    Ok(())
}

fn label(options: &DrizzleOptions) -> String {
    format!(
        "{}x, drop {:.2}",
        options.scale,
        options.drop_shrink.unwrap_or(f32::NAN)
    )
}

/// Places of the stars in the integration's crop, without the close pair.
fn detect(image: &LinearImage) -> Vec<(f64, f64)> {
    let peak = image.data.iter().copied().fold(f32::MIN, f32::max);
    let low = image.data.iter().copied().fold(f32::MAX, f32::min);
    let luma = image
        .data
        .iter()
        .map(|value| (value - low) / (peak - low))
        .collect::<Vec<_>>();
    let config = seiza::DetectConfig {
        backend: seiza::DetectBackend::F32,
        ..Default::default()
    };
    seiza::detect_stars_luma_f32(&luma, image.width as u32, image.height as u32, &config)
        .iter()
        .map(|star| (star.x, star.y))
        .filter(|&(x, y)| (x + 32.0 - PAIR.0).hypot(y + 32.0 - PAIR.1) > 12.0)
        .collect()
}

/// A star measured in an image, in the region's reference pixels: its flux
/// is the sum of its light within four of them.
struct Fitted {
    x: f64,
    y: f64,
    fwhm: f64,
    flux: f64,
}

/// Fit a round Gaussian to each star of an image `scale` times finer than
/// the reference: the same stars, the same circle of sky and the same units
/// whatever the scale.
fn measure(image: &LinearImage, scale: usize, stars: &[(f64, f64)]) -> Vec<Option<Fitted>> {
    let scale = scale as f64;
    // Output pixel `c` is at `(c + 0.5) / scale - 0.5` on the reference.
    let reference = |pixel: usize| (pixel as f64 + 0.5) / scale - 0.5;
    stars
        .iter()
        .map(|&(mut x, mut y)| {
            let (mut samples, mut ring) = (Vec::new(), Vec::new());
            let span = |at: f64, side: usize| {
                let low = ((at - 9.0) * scale).max(0.0) as usize;
                low..(((at + 10.0) * scale) as usize).min(side)
            };
            for row in span(y, image.height) {
                for column in span(x, image.width) {
                    let (at_x, at_y) = (reference(column), reference(row));
                    let value = f64::from(image.data[row * image.width + column]);
                    let distance = (at_x - x).hypot(at_y - y);
                    if distance < 4.0 {
                        // A star with a hole in it is not measured.
                        value
                            .is_finite()
                            .then(|| samples.push((at_x, at_y, value)))?;
                    } else if (6.0..9.0).contains(&distance) && value.is_finite() {
                        ring.push(value);
                    }
                }
            }
            let (sky, _) = middle(ring.into_iter());
            let (mut sum, mut sum_x, mut sum_y) = (0.0, 0.0, 0.0);
            for _ in 0..20 {
                (sum, sum_x, sum_y) = (0.0, 0.0, 0.0);
                for &(at_x, at_y, value) in &samples {
                    let distance = (at_x - x).powi(2) + (at_y - y).powi(2);
                    let weight = (value - sky) * (-distance / 2.0).exp();
                    sum += weight;
                    sum_x += weight * at_x;
                    sum_y += weight * at_y;
                }
                (x, y) = (sum_x / sum, sum_y / sum);
            }
            (sum > 0.0 && sum_x.is_finite() && sum_y.is_finite()).then_some(())?;
            // Gauss-Newton on the height and the falloff with distance.
            let (mut height, mut falloff) = (
                samples
                    .iter()
                    .map(|sample| sample.2 - sky)
                    .fold(0.0, f64::max),
                1.0,
            );
            for _ in 0..40 {
                let (mut hh, mut hf, mut ff, mut h, mut f) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for &(at_x, at_y, value) in &samples {
                    let distance = (at_x - x).powi(2) + (at_y - y).powi(2);
                    let shape = (-falloff * distance).exp();
                    let slope = -height * distance * shape;
                    let miss = value - sky - height * shape;
                    hh += shape * shape;
                    hf += shape * slope;
                    ff += slope * slope;
                    h += shape * miss;
                    f += slope * miss;
                }
                let determinant = hh * ff - hf * hf;
                height += (ff * h - hf * f) / determinant;
                falloff = (falloff + (hh * f - hf * h) / determinant).clamp(0.05, 8.0);
            }
            (height > 0.0).then(|| Fitted {
                x,
                y,
                fwhm: 2.0 * (std::f64::consts::LN_2 / falloff).sqrt(),
                flux: samples.iter().map(|sample| sample.2 - sky).sum::<f64>() / (scale * scale),
            })
        })
        .collect()
}

/// The median of some values and their spread about it, as a standard
/// deviation from the median absolute deviation.
fn middle(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let values = values.collect::<Vec<_>>();
    let centre = median(values.clone());
    let spread = median(values.iter().map(|value| (value - centre).abs()).collect());
    (centre, 1.4826 * spread)
}

/// How far the light falls between the close pair, as a share of the
/// fainter star's peak. Each column's brightest pixel near their row stands
/// for it. Zero is one star's profile.
fn gap(image: &LinearImage, scale: usize, region: ReferenceRegion) -> f64 {
    let at = |place: f64, origin: usize| {
        ((place + 0.5 - origin as f64) * scale as f64 - 0.5).round() as usize
    };
    let row = at(PAIR.1, region.y);
    let ridge = |column: usize| {
        (row - scale..=row + scale)
            .map(|row| f64::from(image.data[row * image.width + column]))
            .fold(f64::MIN, f64::max)
            - 1000.0
    };
    let peak = |place: f64| {
        let column = at(place, region.x);
        (column - scale / 2..=column + scale / 2)
            .max_by(|&left, &right| ridge(left).total_cmp(&ridge(right)))
            .unwrap()
    };
    let (first, second) = (peak(PAIR.0), peak(PAIR.0 + PAIR.2));
    let valley = (first..=second).map(ridge).fold(f64::MAX, f64::min);
    1.0 - valley / ridge(first).min(ridge(second))
}

/// Blank every reference pixel either image lacks in both, so their noise is
/// read from the same sky. Returns the share blanked, in percent.
fn mask_together(integrated: &mut LinearImage, drizzled: &mut LinearImage, scale: usize) -> f64 {
    let mut masked = 0;
    for index in 0..integrated.data.len() {
        let (x, y) = (index % integrated.width, index / integrated.width);
        let cells = || {
            (0..scale * scale).map(|cell| {
                let (column, row) = (x * scale + cell % scale, y * scale + cell / scale);
                row * integrated.width * scale + column
            })
        };
        if integrated.data[index].is_nan() || cells().any(|cell| drizzled.data[cell].is_nan()) {
            cells().for_each(|cell| drizzled.data[cell] = f32::NAN);
            integrated.data[index] = f32::NAN;
            masked += 1;
        }
    }
    100.0 * f64::from(masked) / integrated.data.len() as f64
}
