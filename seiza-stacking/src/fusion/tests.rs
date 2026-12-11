//! Fusion against skies whose truth is known.

use super::support::{Normal, box_mean};
use super::*;

const SIZE: usize = 320;
const SKY: f64 = 100.0;

/// Stars `(x, y, flux)` and nebulous blobs `(x, y, sigma, flux)`.
struct Scene {
    stars: Vec<(f64, f64, f64)>,
    blobs: Vec<(f64, f64, f64, f64)>,
}

fn scene() -> Scene {
    let mut stars = Vec::new();
    for row in 0..6 {
        for column in 0..6 {
            let i = row * 6 + column;
            let x = 50.0 + 44.0 * column as f64 + 0.37 * (i % 3) as f64;
            let y = 50.0 + 44.0 * row as f64 + 0.21 * (i % 4) as f64;
            // 3e3 to 3e5, mixed across the field.
            let flux = 3.0e3 * 100.0_f64.powf(((i * 17) % 36) as f64 / 35.0);
            stars.push((x, y, flux));
        }
    }
    let blobs = vec![
        (90.0, 120.0, 30.0, 4.0e5),
        (230.0, 200.0, 45.0, 6.0e5),
        (160.0, 260.0, 12.0, 6.0e4),
        (250.0, 70.0, 6.0, 2.0e4),
    ];
    Scene { stars, blobs }
}

/// The scene through a Gaussian PSF of `fwhm` pixels, its stars moved by
/// `shift`, on the sky level.
fn render(scene: &Scene, fwhm: f64, shift: (f64, f64)) -> Vec<f32> {
    let psf_sigma = fwhm / 2.354_820_045;
    let mut out = vec![SKY as f32; SIZE * SIZE];
    let mut add = |x0: f64, y0: f64, sigma: f64, flux: f64| {
        let reach = (6.0 * sigma).ceil() as isize;
        let (cx, cy) = (x0.round() as isize, y0.round() as isize);
        let norm = flux / (2.0 * std::f64::consts::PI * sigma * sigma);
        for y in (cy - reach).max(0)..(cy + reach + 1).min(SIZE as isize) {
            for x in (cx - reach).max(0)..(cx + reach + 1).min(SIZE as isize) {
                let r2 = (x as f64 - x0).powi(2) + (y as f64 - y0).powi(2);
                out[y as usize * SIZE + x as usize] +=
                    (norm * (-r2 / (2.0 * sigma * sigma)).exp()) as f32;
            }
        }
    };
    for &(x, y, flux) in &scene.stars {
        add(x + shift.0, y + shift.1, psf_sigma, flux);
    }
    for &(x, y, sigma, flux) in &scene.blobs {
        add(x + shift.0, y + shift.1, sigma.hypot(psf_sigma), flux);
    }
    out
}

fn noisy(plane: &[f32], sigma: f64, seed: u64) -> Vec<f32> {
    let mut normal = Normal::new(seed);
    plane
        .iter()
        .map(|&v| v + (sigma * normal.sample()) as f32)
        .collect()
}

fn input(plane: Vec<f32>, sigma: f64) -> FusionInput {
    FusionInput::new(
        LinearImage::new(SIZE, SIZE, 1, plane).unwrap(),
        NoiseSpectrum::white(&[sigma]).unwrap(),
    )
}

/// Three instruments: sharp and noisy, middling, broad and deep.
const INSTRUMENTS: [(f64, f64); 3] = [(3.0, 4.0), (5.0, 2.0), (8.0, 1.5)];

fn three(scene: &Scene) -> Vec<FusionInput> {
    INSTRUMENTS
        .iter()
        .enumerate()
        .map(|(i, &(fwhm, sigma))| {
            input(
                noisy(&render(scene, fwhm, (0.0, 0.0)), sigma, 10 + i as u64),
                sigma,
            )
        })
        .collect()
}

fn unmatched() -> FusionOptions {
    FusionOptions {
        match_levels: false,
        ..FusionOptions::default()
    }
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for v in values {
        sum += v * v;
        count += 1;
    }
    (sum / count as f64).sqrt()
}

/// RMS of `a - b` over the frame's interior, after a box mean of `radius`.
fn residual(a: &[f32], b: &[f32], radius: usize) -> f64 {
    let difference: Vec<f32> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let smoothed = if radius == 0 {
        difference
    } else {
        box_mean(&difference, SIZE, SIZE, radius)
    };
    let margin = 24 + radius;
    rms((margin..SIZE - margin)
        .flat_map(|y| (margin..SIZE - margin).map(move |x| (x, y)))
        .map(|(x, y)| f64::from(smoothed[y * SIZE + x])))
}

/// Inputs whose PSFs are given and whose levels and registration are
/// left alone: fusion is then linear, so a fusion of the noise-free
/// scene and one of the noise alone, with the same weights, separate its
/// resolution from its depth exactly.
fn linear() -> FusionOptions {
    FusionOptions {
        align: false,
        match_levels: false,
        guard: 0.0,
        ..FusionOptions::default()
    }
}

fn with_psfs(planes: Vec<Vec<f32>>) -> Vec<FusionInput> {
    planes
        .into_iter()
        .zip(INSTRUMENTS)
        .map(|(plane, (fwhm, sigma))| {
            let mut input = input(plane, sigma);
            input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
            input
        })
        .collect()
}

/// FWHM of the star nearest `(x, y)` in a noise-free plane.
fn star_fwhm(plane: &[f32], x: f64, y: f64) -> f64 {
    let (cx, cy) = (x.round() as usize, y.round() as usize);
    let mut stamp = Vec::with_capacity(41 * 41);
    for yy in cy - 20..=cy + 20 {
        for xx in cx - 20..=cx + 20 {
            stamp.push(plane[yy * SIZE + xx] - SKY as f32);
        }
    }
    FusionPsf::from_stamp(&stamp, 41, 1).unwrap().fwhm(0)
}

#[test]
fn target_psf_fusion_is_as_sharp_as_its_target_and_deeper_than_any_input() {
    let scene = scene();
    let clean: Vec<Vec<f32>> = INSTRUMENTS
        .iter()
        .map(|&(f, _)| render(&scene, f, (0.0, 0.0)))
        .collect();
    let noise: Vec<Vec<f32>> = INSTRUMENTS
        .iter()
        .enumerate()
        .map(|(i, &(_, sigma))| noisy(&vec![0.0; SIZE * SIZE], sigma, 30 + i as u64))
        .collect();
    let signal = fuse(&with_psfs(clean), &linear()).unwrap();
    let target = signal.report.target_fwhm[0];
    assert!((target - 3.75).abs() < 1e-9);
    // Resolution: a faint isolated star comes out at the target width,
    // flux kept.
    let faint = scene
        .stars
        .iter()
        .copied()
        .fold((0.0, 0.0, f64::MAX), |a, s| if s.2 < a.2 { s } else { a });
    let fwhm = star_fwhm(&signal.image.data, faint.0, faint.1);
    assert!((fwhm - target).abs() < 0.08 * target, "{fwhm} vs {target}");
    // Bright stars too, within what the regularisation gives away: it
    // damps frequencies where the inputs hold little information next to
    // their information at zero frequency, which here is mostly the deep,
    // broad input's.
    let truth = render(&scene, target, (0.0, 0.0));
    let peak = truth.iter().copied().fold(0.0_f32, f32::max) - SKY as f32;
    let worst = signal
        .image
        .data
        .iter()
        .zip(&truth)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(worst < 0.08 * peak, "{worst} of {peak}");

    // Depth: the fused noise is under the sharp input's at every pixel and
    // under the deepest input's at large scales.
    let fused_noise = fuse(&with_psfs(noise.clone()), &linear()).unwrap();
    let zero = vec![0.0_f32; SIZE * SIZE];
    let pixel = residual(&fused_noise.image.data, &zero, 0);
    assert!(pixel < 0.6 * INSTRUMENTS[0].1, "pixel noise {pixel}");
    // At large scales, where the broad input still holds signal.
    for radius in [12, 20] {
        let fused = residual(&fused_noise.image.data, &zero, radius);
        let deepest = residual(&noise[2], &zero, radius);
        assert!(
            fused < 0.85 * deepest,
            "radius {radius}: {fused} vs {deepest}"
        );
    }
}

#[test]
fn measured_psfs_match_the_instruments() {
    let scene = scene();
    let fused = fuse(&three(&scene), &unmatched()).unwrap();
    for (measured, (fwhm, _)) in fused.report.inputs.iter().zip(INSTRUMENTS) {
        assert!(
            (measured.fwhm[0] - fwhm).abs() < 0.05 * fwhm,
            "{} vs {fwhm}",
            measured.fwhm[0]
        );
        assert!(
            measured.shift_x.abs() < 0.05 && measured.shift_y.abs() < 0.05,
            "{measured:?}"
        );
    }
    assert!(fused.report.stars >= 20, "{}", fused.report.stars);
    assert!((fused.report.target_fwhm[0] - 3.75).abs() < 0.2);
    assert!(
        fused.report.warnings.is_empty(),
        "{:?}",
        fused.report.warnings
    );
}

#[test]
fn star_fluxes_survive_fusion() {
    let scene = scene();
    let clean: Vec<Vec<f32>> = INSTRUMENTS
        .iter()
        .map(|&(f, _)| render(&scene, f, (0.0, 0.0)))
        .collect();
    for options in [
        linear(),
        FusionOptions {
            guard: 0.02,
            ..linear()
        },
        FusionOptions {
            method: FusionMethod::Weighted,
            ..linear()
        },
    ] {
        let fused = fuse(&with_psfs(clean.clone()), &options).unwrap();
        // Stars clear of the frame's edge, where padding by reflection is
        // not the sky.
        for &(x, y, flux) in scene
            .stars
            .iter()
            .filter(|s| (80.0..=240.0).contains(&s.0) && (80.0..=240.0).contains(&s.1))
        {
            let (cx, cy) = (x.round() as usize, y.round() as usize);
            let sum = |plane: &[f32]| -> f64 {
                let mut total = 0.0;
                for yy in cy - 20..=cy + 20 {
                    for xx in cx - 20..=cx + 20 {
                        total += f64::from(plane[yy * SIZE + xx]) - SKY;
                    }
                }
                total
            };
            // The aperture also holds some of the blobs' light, which
            // depends on the PSF: compare with the scene as each method
            // should render it.
            let expected = match options.method {
                FusionMethod::TargetPsf => {
                    sum(&render(&scene, fused.report.target_fwhm[0], (0.0, 0.0)))
                }
                FusionMethod::Weighted => fused
                    .report
                    .inputs
                    .iter()
                    .zip(&clean)
                    .map(|(r, c)| r.weight[0] * sum(c))
                    .sum(),
            };
            let got = sum(&fused.image.data);
            assert!(
                (got - expected).abs() < 0.005 * expected,
                "{:?}, star of {flux}: {got} vs {expected}",
                options.method
            );
        }
    }
}

#[test]
fn the_weighted_mean_weighs_point_source_signal_to_noise() {
    let scene = scene();
    let inputs = three(&scene);
    let options = FusionOptions {
        method: FusionMethod::Weighted,
        align: false,
        ..unmatched()
    };
    let fused = fuse(&inputs, &options).unwrap();
    let raw: Vec<f64> = INSTRUMENTS
        .iter()
        .map(|(f, s)| 1.0 / (s * s * f * f))
        .collect();
    let total: f64 = raw.iter().sum();
    let mut expected = vec![0.0_f32; SIZE * SIZE];
    for ((report, raw), input) in fused.report.inputs.iter().zip(&raw).zip(&inputs) {
        let weight = report.weight[0];
        assert!(
            (weight - raw / total).abs() < 0.04,
            "{weight} vs {}",
            raw / total
        );
        for (e, v) in expected.iter_mut().zip(&input.image.data) {
            *e += weight as f32 * v;
        }
    }
    assert!(fused.report.target_fwhm.is_empty());
    let difference = residual(&fused.image.data, &expected, 0);
    assert!(difference < 1e-3, "{difference}");
}

#[test]
fn a_shifted_input_is_registered_on_its_stars() {
    let scene = scene();
    let mut inputs = three(&scene);
    inputs[1] = input(noisy(&render(&scene, 5.0, (0.4, -0.3)), 2.0, 21), 2.0);
    let fused = fuse(&inputs, &unmatched()).unwrap();
    let report = &fused.report.inputs[1];
    assert!(
        (report.shift_x + 0.4).abs() < 0.05 && (report.shift_y - 0.3).abs() < 0.05,
        "{report:?}"
    );
    assert!(report.alignment_scatter.unwrap() < 0.2);
    let unaligned = fuse(
        &inputs,
        &FusionOptions {
            align: false,
            ..unmatched()
        },
    )
    .unwrap();
    let truth = render(&scene, fused.report.target_fwhm[0], (0.0, 0.0));
    let (aligned_error, unaligned_error) = (
        residual(&fused.image.data, &truth, 0),
        residual(&unaligned.image.data, &truth, 0),
    );
    assert!(
        aligned_error < unaligned_error,
        "{aligned_error} vs {unaligned_error}"
    );
}

#[test]
fn a_narrow_footprint_is_filled_without_a_step() {
    let scene = scene();
    // PSFs given, so that both fusions weigh the inputs alike.
    let mut full = three(&scene);
    for (input, (fwhm, _)) in full.iter_mut().zip(INSTRUMENTS) {
        input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
    }
    let mut inputs = full.clone();
    // The sharp input sees only the left half.
    for y in 0..SIZE {
        for x in SIZE / 2..SIZE {
            inputs[0].image.data[y * SIZE + x] = f32::NAN;
        }
    }
    let options = FusionOptions {
        guard: 0.0,
        align: false,
        edge_taper: 8.0,
        ..unmatched()
    };
    let fused = fuse(&inputs, &options).unwrap();
    assert!(fused.image.data.iter().all(|v| v.is_finite()));
    assert!(
        fused.report.inputs[0].filled > 0.45,
        "{}",
        fused.report.inputs[0].filled
    );
    // Away from stars, whose cores cannot be as sharp where the sharp
    // input is missing, the level across its edge is the full fusion's:
    // no step.
    let reference = fuse(&full, &options).unwrap();
    let difference: Vec<f32> = fused
        .image
        .data
        .iter()
        .zip(&reference.image.data)
        .map(|(a, b)| a - b)
        .collect();
    let clear = |x: usize, y: usize| {
        scene
            .stars
            .iter()
            .all(|s| (s.0 - x as f64).hypot(s.1 - y as f64) > 20.0)
    };
    // Across the edge, at x = 160; farther right the sharp input is absent
    // and the fusion is, by design, softer than the reference.
    for x0 in (104..216).step_by(8) {
        let values: Vec<f64> = (40..SIZE - 40)
            .flat_map(|y| (x0..x0 + 8).map(move |x| (x, y)))
            .filter(|&(x, y)| clear(x, y))
            .map(|(x, y)| f64::from(difference[y * SIZE + x]))
            .collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        assert!(mean.abs() < 0.2, "columns {x0}..{}: {mean}", x0 + 8);
    }
    // Where it has data, far from its edge, the sharp input still counts.
    let far: Vec<f64> = (40..SIZE - 40)
        .flat_map(|y| (30..60).map(move |x| (x, y)))
        .map(|(x, y)| f64::from(difference[y * SIZE + x]))
        .collect();
    assert!(rms(far.into_iter()) < 0.5);
}

#[test]
fn a_thin_rim_costs_an_input_only_its_edge() {
    let scene = scene();
    let mut inputs = three(&scene);
    // The deep input lacks only a one-pixel rim, as a reprojection leaves.
    for y in 0..SIZE {
        for x in 0..SIZE {
            if x == 0 || y == 0 || x == SIZE - 1 || y == SIZE - 1 {
                inputs[2].image.data[y * SIZE + x] = f32::NAN;
            }
        }
    }
    let fused = fuse(
        &inputs,
        &FusionOptions {
            guard: 0.0,
            ..unmatched()
        },
    )
    .unwrap();
    let filled = fused.report.inputs[2].filled;
    // An 8-pixel band at most, not the whole frame within the edge taper.
    let band = 1.0 - ((SIZE - 18) as f64 / SIZE as f64).powi(2);
    assert!(filled > 0.0 && filled < band, "{filled} vs {band}");
}

#[test]
fn where_only_a_wide_input_has_data_it_is_not_sharpened() {
    // The sharp and middling inputs see only the left half; the broad one,
    // at four grid pixels a pixel, sees everything. On the right only the
    // broad input holds data: the fusion there must be that input, not a
    // version sharpened towards the narrow inputs, which rings around
    // every star.
    let scene = scene();
    let mut inputs = three(&scene);
    for input in &mut inputs[..2] {
        for y in 0..SIZE {
            for x in SIZE / 2..SIZE {
                input.image.data[y * SIZE + x] = f32::NAN;
            }
        }
    }
    inputs[2].native_scale = 4.0;
    for (input, (fwhm, _)) in inputs.iter_mut().zip(INSTRUMENTS) {
        input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
    }
    let options = FusionOptions {
        guard: 0.0,
        align: false,
        edge_taper: 4.0,
        ..unmatched()
    };
    let broad = &inputs[2].image.data;
    let right = |x: usize, y: usize| {
        (SIZE / 2 + 50..SIZE - 20).contains(&x) && (20..SIZE - 20).contains(&y)
    };
    // The weighted mean is the broad input itself there.
    let weighted = fuse(
        &inputs,
        &FusionOptions {
            method: FusionMethod::Weighted,
            ..options
        },
    )
    .unwrap();
    for y in 0..SIZE {
        for x in 0..SIZE {
            if right(x, y) {
                let (got, expected) = (weighted.image.data[y * SIZE + x], broad[y * SIZE + x]);
                assert!(
                    (got - expected).abs() < 1e-3,
                    "({x}, {y}): {got} vs {expected}"
                );
            }
        }
    }
    // Target-PSF fusion there is the broad input, smoothed a little: dark
    // rings, which sharpening it would leave around the bright stars,
    // would dip far below the sky.
    let sharp = fuse(&inputs, &options).unwrap();
    let mut worst = 0.0_f32;
    for y in 0..SIZE {
        for x in 0..SIZE {
            if right(x, y) {
                worst = worst.min(sharp.image.data[y * SIZE + x] - SKY as f32);
            }
        }
    }
    // The broad input's own noise, which smoothing lowers, reaches a few
    // sigma below the sky and no further.
    assert!(
        worst > -5.0 * INSTRUMENTS[2].1 as f32,
        "deepest dip {worst}"
    );
}

#[test]
fn clipped_cores_are_predicted_from_the_other_inputs() {
    let scene = scene();
    let mut inputs = three(&scene);
    let level = 900.0_f32;
    let mut clipped = vec![false; SIZE * SIZE];
    for (value, mask) in inputs[0].image.data.iter_mut().zip(&mut clipped) {
        if *value >= level {
            *value = level;
            *mask = true;
        }
    }
    assert!(clipped.iter().filter(|&&c| c).count() > 20);
    inputs[0].clipped = clipped;
    let fused = fuse(&inputs, &unmatched()).unwrap();
    assert!(fused.report.inputs[0].clipped > 0.0);
    let truth = render(&scene, fused.report.target_fwhm[0], (0.0, 0.0));
    let brightest = scene
        .stars
        .iter()
        .copied()
        .fold((0.0, 0.0, 0.0), |a, s| if s.2 > a.2 { s } else { a });
    let (cx, cy) = (brightest.0.round() as usize, brightest.1.round() as usize);
    let sum = |plane: &[f32]| -> f64 {
        let mut total = 0.0;
        for y in cy - 14..=cy + 14 {
            for x in cx - 14..=cx + 14 {
                total += f64::from(plane[y * SIZE + x]) - SKY;
            }
        }
        total
    };
    let (got, expected) = (sum(&fused.image.data), sum(&truth));
    assert!(
        (got - expected).abs() < 0.02 * expected,
        "{got} vs {expected}"
    );
    // Without the mask, the clipped core loses flux.
    inputs[0].clipped = Vec::new();
    let unmasked = fuse(&inputs, &unmatched()).unwrap();
    assert!(sum(&unmasked.image.data) < got - 0.02 * expected);
}

#[test]
fn levels_are_matched_to_the_reference() {
    let scene = scene();
    let original = three(&scene);
    let mut inputs = original.clone();
    for value in &mut inputs[2].image.data {
        *value = 0.5 * *value - 20.0;
    }
    inputs[2].noise = NoiseSpectrum::white(&[0.75]).unwrap();
    let options = FusionOptions {
        guard: 0.0,
        align: false,
        ..FusionOptions::default()
    };
    let fused = fuse(&inputs, &options).unwrap();
    let report = &fused.report.inputs[2];
    assert!(
        (report.gain[0] - 2.0).abs() < 0.02 && (report.offset[0] - 40.0).abs() < 2.0,
        "{report:?}"
    );
    let reference = fuse(
        &original,
        &FusionOptions {
            match_levels: false,
            ..options
        },
    )
    .unwrap();
    let difference = residual(&fused.image.data, &reference.image.data, 8);
    assert!(difference < 0.3, "{difference}");
}

#[test]
fn levels_are_matched_on_stars_alone() {
    // No nebula, only stars on a flat sky: matched at their own
    // resolutions the stars disagree, and only the sky's noise is left to
    // fit.
    let mut scene = scene();
    scene.blobs.clear();
    let mut inputs = three(&scene);
    for value in &mut inputs[1].image.data {
        *value = 0.25 * *value + 7.0;
    }
    inputs[1].noise = NoiseSpectrum::white(&[0.5]).unwrap();
    let options = FusionOptions {
        guard: 0.0,
        align: false,
        ..FusionOptions::default()
    };
    let fused = fuse(&inputs, &options).unwrap();
    let report = &fused.report.inputs[1];
    assert!(
        (report.gain[0] - 4.0).abs() < 0.04 && (report.offset[0] + 28.0).abs() < 2.0,
        "{report:?}"
    );
}

#[test]
fn a_gain_the_data_cannot_tell_is_refused() {
    // Flat skies of noise alone share no signal to measure a gain from.
    let flat = |sigma: f64, seed: u64| {
        let mut input = input(noisy(&vec![SKY as f32; SIZE * SIZE], sigma, seed), sigma);
        input.psf = Some(FusionPsf::gaussian(3.0, 1).unwrap());
        input
    };
    let error = fuse(
        &[flat(2.0, 1), flat(2.0, 2)],
        &FusionOptions {
            guard: 0.0,
            align: false,
            ..FusionOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            FusionError::UncertainLevels {
                input: 1,
                channel: 0,
                ..
            } | FusionError::LevelMatch { input: 1, .. }
        ),
        "{error:?}"
    );
}

#[test]
fn the_guard_keeps_bright_stars_on_the_weighted_mean() {
    let scene = scene();
    let inputs = three(&scene);
    let guarded = fuse(&inputs, &unmatched()).unwrap();
    assert!(guarded.report.guarded_stars >= 10);
    assert!(guarded.report.guarded_area > 0.0 && guarded.report.guarded_area < 1.0);
    let mean = fuse(
        &inputs,
        &FusionOptions {
            method: FusionMethod::Weighted,
            ..unmatched()
        },
    )
    .unwrap();
    let brightest = scene
        .stars
        .iter()
        .copied()
        .fold((0.0, 0.0, 0.0), |a, s| if s.2 > a.2 { s } else { a });
    let centre = brightest.1.round() as usize * SIZE + brightest.0.round() as usize;
    assert!((guarded.image.data[centre] - mean.image.data[centre]).abs() < 1e-3);
    let off = fuse(
        &inputs,
        &FusionOptions {
            guard: 0.0,
            ..unmatched()
        },
    )
    .unwrap();
    assert_eq!(off.report.guarded_stars, 0);
    assert!((off.image.data[centre] - mean.image.data[centre]).abs() > 1.0);
}

#[test]
fn given_psfs_are_used_as_given() {
    let scene = scene();
    let mut inputs = three(&scene);
    for (input, (fwhm, _)) in inputs.iter_mut().zip(INSTRUMENTS) {
        input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
    }
    let fused = fuse(
        &inputs,
        &FusionOptions {
            align: false,
            ..unmatched()
        },
    )
    .unwrap();
    assert_eq!(fused.report.stars, 0);
    for (report, (fwhm, _)) in fused.report.inputs.iter().zip(INSTRUMENTS) {
        assert!((report.fwhm[0] - fwhm).abs() < 1e-9);
    }
}

#[test]
fn an_undersampled_input_is_reported() {
    let scene = scene();
    let mut inputs = three(&scene);
    inputs[2].native_scale = 5.0;
    let fused = fuse(&inputs, &unmatched()).unwrap();
    let warning = fused
        .report
        .warnings
        .iter()
        .find(|w| w.kind == FusionWarningKind::Undersampled)
        .expect("an undersampled warning");
    assert_eq!(warning.input, Some(2));
    assert!((warning.value - 1.6).abs() < 0.15, "{}", warning.value);
    assert!(warning.to_string().contains("input 2"));
}

#[test]
fn a_single_input_is_returned_through_the_weighted_mean() {
    let scene = scene();
    let inputs = vec![three(&scene).remove(1)];
    let fused = fuse(
        &inputs,
        &FusionOptions {
            method: FusionMethod::Weighted,
            ..unmatched()
        },
    )
    .unwrap();
    for (a, b) in fused.image.data.iter().zip(&inputs[0].image.data) {
        assert!((a - b).abs() < 1e-2);
    }
}

#[test]
fn a_coarse_input_keeps_its_whole_band_where_nothing_reaches_higher() {
    // One input on pixels four times the grid's, without noise. Its band
    // falls to zero at its own Nyquist frequency, where it still holds a
    // little signal; cutting the output there would ring, dark around
    // every bright star. Target-PSF fusion is the input widened to the
    // target, the sky through a Gaussian 1.25 times as wide.
    let scene = scene();
    let fwhm = 8.0;
    let mut input = input(render(&scene, fwhm, (0.0, 0.0)), 0.01);
    input.native_scale = 4.0;
    input.psf = Some(FusionPsf::gaussian(fwhm, 1).unwrap());
    let fused = fuse(
        &[input],
        &FusionOptions {
            guard: 0.0,
            align: false,
            ..unmatched()
        },
    )
    .unwrap();
    let truth = render(&scene, 1.25 * fwhm, (0.0, 0.0));
    let peak = truth.iter().fold(0.0_f32, |a, &v| a.max(v - SKY as f32));
    let mut worst = 0.0_f32;
    for y in 30..SIZE - 30 {
        for x in 30..SIZE - 30 {
            let i = y * SIZE + x;
            // Off the cores, where rings show: the regularisation's
            // gentle roll-off takes a little from the brightest peaks.
            if truth[i] - (SKY as f32) < 0.02 * peak {
                worst = worst.max((fused.image.data[i] - truth[i]).abs());
            }
        }
    }
    assert!(worst < 1e-3 * peak, "{worst} of a peak of {peak}");
}

#[test]
fn prepare_carries_noise_and_clipping_to_the_grid() {
    // A master at 2 arcseconds per pixel, put on a 1 arcsecond grid.
    let (native_size, grid_size) = (200, 320);
    let from = Wcs::from_center_scale_rotation((150.0, 30.0), (99.5, 99.5), 2.0, 0.0, false);
    let to = Wcs::from_center_scale_rotation((150.0, 30.0), (159.5, 159.5), 1.0, 0.0, false);
    let mut normal = Normal::new(5);
    let mut data: Vec<f32> = (0..native_size * native_size)
        .map(|_| 100.0 + 3.0 * normal.sample() as f32)
        .collect();
    // A clipped star.
    for y in 96..104 {
        for x in 96..104 {
            data[y * native_size + x] = 5000.0;
        }
    }
    let native = LinearImage::new(native_size, native_size, 1, data).unwrap();
    let prepared = FusionInput::prepare(
        &native,
        &from,
        &to,
        grid_size,
        grid_size,
        &FusionPrepareOptions::default(),
    )
    .unwrap();
    assert!((prepared.native_scale - 2.0).abs() < 1e-9);
    assert_eq!(prepared.image.width, grid_size);
    // The clipped star, about 16 grid pixels across and grown, is marked.
    let marked = prepared.clipped.iter().filter(|&&c| c).count();
    assert!(marked > 256 && marked < 2500, "{marked}");
    assert!(prepared.clipped[159 * grid_size + 159]);
    // Noise above the master's own Nyquist frequency (0.25 cycles per grid
    // pixel) is nearly gone; below it the noise is the master's.
    let low = prepared.noise.power(0, 0.0, 0.05);
    let high = prepared.noise.power(0, 0.0, 0.4);
    assert!(high < 0.05 * low, "{high} vs {low}");
    let variance = prepared.noise.variance(0);
    assert!(variance > 1.0 && variance < 9.0, "{variance}");
}

#[test]
fn refusals() {
    assert_eq!(
        fuse::<FusionInput>(&[], &FusionOptions::default()).unwrap_err(),
        FusionError::NoInputs
    );
    let scene = scene();
    let mut inputs = three(&scene);
    inputs[1].image = LinearImage::new(10, 10, 1, vec![0.0; 100]).unwrap();
    assert_eq!(
        fuse(&inputs, &FusionOptions::default()).unwrap_err(),
        FusionError::Shape { input: 1 }
    );
    let inputs = three(&scene);
    for options in [
        FusionOptions {
            reference: 3,
            ..FusionOptions::default()
        },
        FusionOptions {
            guard: 2.0,
            ..FusionOptions::default()
        },
        FusionOptions {
            regularization: 0.0,
            ..FusionOptions::default()
        },
        FusionOptions {
            target_fwhm_factor: f64::NAN,
            ..FusionOptions::default()
        },
    ] {
        assert!(matches!(
            fuse(&inputs, &options),
            Err(FusionError::Option(_))
        ));
    }
    let mut inputs = three(&scene);
    inputs[0].noise = NoiseSpectrum::white(&[1.0, 1.0, 1.0]).unwrap();
    assert!(matches!(
        fuse(&inputs, &FusionOptions::default()),
        Err(FusionError::Channels { input: 0, .. })
    ));
    assert_eq!(
        "weighted".parse::<FusionMethod>().unwrap(),
        FusionMethod::Weighted
    );
    assert_eq!(FusionMethod::TargetPsf.to_string(), "target_psf");
    assert!("feather".parse::<FusionMethod>().is_err());
}
