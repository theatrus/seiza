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

/// The scene as the weighted mean of the instruments renders it, with the
/// weights `fused` reports.
fn as_weighted(scene: &Scene, fused: &Fusion) -> Vec<f32> {
    let mut out = vec![0.0_f32; SIZE * SIZE];
    for (report, (fwhm, _)) in fused.report.inputs.iter().zip(INSTRUMENTS) {
        for (o, v) in out.iter_mut().zip(render(scene, fwhm, (0.0, 0.0))) {
            *o += report.weight[0] as f32 * v;
        }
    }
    out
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
    {
        let options = linear();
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
            // depends on the PSF: compare with the scene as the mean should
            // render it.
            let expected: f64 = fused
                .report
                .inputs
                .iter()
                .zip(&clean)
                .map(|(r, c)| r.weight[0] * sum(c))
                .sum();
            let got = sum(&fused.image.data);
            assert!(
                (got - expected).abs() < 0.005 * expected,
                "star of {flux}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn the_weighted_mean_weighs_point_source_signal_to_noise() {
    let scene = scene();
    let inputs = three(&scene);
    let options = FusionOptions {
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
    let truth = as_weighted(&scene, &fused);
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
    let fused = fuse(&inputs, &FusionOptions { ..unmatched() }).unwrap();
    let filled = fused.report.inputs[2].filled;
    // An 8-pixel band at most, not the whole frame within the edge taper.
    let band = 1.0 - ((SIZE - 18) as f64 / SIZE as f64).powi(2);
    assert!(filled > 0.0 && filled < band, "{filled} vs {band}");
}

#[test]
fn where_only_a_wide_input_has_data_the_mean_is_that_input() {
    // The sharp and middling inputs see only the left half; the broad one,
    // at four grid pixels a pixel, sees everything. On the right only the
    // broad input holds data: the mean there must be that input, not the
    // predictions that complete the others' planes, which hold its detail
    // under their weights.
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
        align: false,
        edge_taper: 4.0,
        ..unmatched()
    };
    let broad = &inputs[2].image.data;
    let right = |x: usize, y: usize| {
        (SIZE / 2 + 50..SIZE - 20).contains(&x) && (20..SIZE - 20).contains(&y)
    };
    let weighted = fuse(&inputs, &options).unwrap();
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
    let truth = as_weighted(&scene, &fused);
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
    let fused = fuse(&inputs, &unmatched()).unwrap();
    for (a, b) in fused.image.data.iter().zip(&inputs[0].image.data) {
        assert!((a - b).abs() < 1e-2);
    }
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
            edge_taper: f64::NAN,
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
        "few_stars".parse::<FusionWarningKind>().unwrap(),
        FusionWarningKind::FewStars
    );
    assert!("no_guard_stars".parse::<FusionWarningKind>().is_err());
}

/// Blank `input` outside columns `from..to`.
fn only_columns(input: &mut FusionInput, from: usize, to: usize) {
    for (i, value) in input.image.data.iter_mut().enumerate() {
        if !(from..to).contains(&(i % SIZE)) {
            *value = f32::NAN;
        }
    }
}

#[test]
fn inputs_that_share_no_common_field_are_fused() {
    // A broad input sees everything, a sharp one the left and a middling
    // one the right: no pixel is in all three.
    let scene = scene();
    let shift = (0.6, -0.4);
    let mut inputs = vec![
        input(noisy(&render(&scene, 6.0, (0.0, 0.0)), 1.0, 1), 1.0),
        input(noisy(&render(&scene, 3.0, (0.0, 0.0)), 1.0, 2), 1.0),
        input(noisy(&render(&scene, 4.0, shift), 1.0, 3), 1.0),
    ];
    only_columns(&mut inputs[1], 0, 150);
    only_columns(&mut inputs[2], 170, SIZE);
    for value in &mut inputs[2].image.data {
        *value = 0.5 * *value + 30.0;
    }
    inputs[2].noise = NoiseSpectrum::white(&[0.5]).unwrap();
    let fused = fuse(&inputs, &FusionOptions::default()).unwrap();
    assert!(fused.image.data.iter().all(|v| v.is_finite()));
    for (report, fwhm) in fused.report.inputs.iter().zip([6.0, 3.0, 4.0]) {
        assert!((report.fwhm[0] - fwhm).abs() < 0.05 * fwhm, "{report:?}");
    }
    // The middling input meets the sharpest only through the broad one.
    let report = &fused.report.inputs[2];
    assert!(
        (report.shift_x + shift.0).abs() < 0.08 && (report.shift_y + shift.1).abs() < 0.08,
        "{report:?}"
    );
    assert!(
        (report.gain[0] - 2.0).abs() < 0.04 && (report.offset[0] + 60.0).abs() < 4.0,
        "{report:?}"
    );
    // Few stars are left for each here, and the warning names the input.
    let few: Vec<_> = fused
        .report
        .warnings
        .iter()
        .filter(|w| w.kind == FusionWarningKind::FewStars)
        .collect();
    assert!(!few.is_empty() && few.iter().all(|w| w.input.is_some()));
    let fewest = few.iter().map(|w| w.value as usize).min();
    assert_eq!(fewest, Some(fused.report.stars));

    // Without the broad input nothing links the other two: neither moves,
    // and the warning says so of the one that was not measured.
    let apart = fuse(
        &inputs[1..],
        &FusionOptions {
            match_levels: false,
            ..FusionOptions::default()
        },
    )
    .unwrap();
    assert_eq!(apart.report.inputs[1].alignment_scatter, None);
    assert_eq!(apart.report.inputs[1].shift_x, 0.0);
    assert!(
        apart
            .report
            .warnings
            .iter()
            .any(|w| w.input == Some(1) && w.to_string().contains("keeps its place"))
    );
}

#[test]
fn levels_reach_an_input_through_the_ones_between() {
    // Three strips in a row: the last overlaps the middle one alone.
    let scene = scene();
    let plane = render(&scene, 3.0, (0.0, 0.0));
    let mut inputs: Vec<FusionInput> = (1..=3)
        .map(|seed| input(noisy(&plane, 1.0, seed), 1.0))
        .collect();
    let levels = [(1.0, 0.0), (0.5, 10.0), (2.0, -40.0)];
    for (input, (gain, offset)) in inputs.iter_mut().zip(levels) {
        for value in &mut input.image.data {
            *value = gain * *value + offset;
        }
        input.noise = NoiseSpectrum::white(&[f64::from(gain)]).unwrap();
    }
    only_columns(&mut inputs[0], 0, 150);
    only_columns(&mut inputs[1], 50, 270);
    only_columns(&mut inputs[2], 170, SIZE);
    let fused = fuse(&inputs, &FusionOptions::default()).unwrap();
    for (report, (gain, offset)) in fused.report.inputs.iter().zip(levels) {
        let (gain, offset) = (f64::from(gain), f64::from(offset));
        assert!((report.gain[0] * gain - 1.0).abs() < 0.03, "{report:?}");
        assert!(
            (report.gain[0] * offset + report.offset[0]).abs() < 3.0,
            "{report:?}"
        );
    }
    // No step where one strip hands over to the next: all but the bright
    // stars' cores, which a prediction near an edge gives to a few percent,
    // are the scene to within the noise.
    let mut errors: Vec<f32> = fused
        .image
        .data
        .iter()
        .zip(&plane)
        .map(|(got, truth)| (got - truth).abs())
        .collect();
    errors.sort_by(f32::total_cmp);
    let within = errors[errors.len() * 98 / 100];
    assert!(within < 4.0, "{within}");

    // With nothing between them, the last strip's levels cannot be told.
    let apart = [inputs[0].clone(), inputs[2].clone()];
    assert!(matches!(
        fuse(&apart, &FusionOptions::default()),
        Err(FusionError::LevelMatch { input: 1, .. })
    ));
}

#[test]
fn the_blend_of_patterns_is_their_weighted_mean() {
    // Four inputs, two of them inside a taper: every pattern by hand.
    let models_psf = FusionPsf::gaussian(3.0, 1).unwrap();
    let noise = NoiseSpectrum::white(&[1.0]).unwrap();
    let model = super::engine::Model::new(&models_psf, &noise, 0, 1.0, (0.0, 0.0));
    let (value, snr) = ([1.0, 2.0, 4.0, 8.0], [1.0, 3.0, 2.0, 5.0]);
    let share = [1.0_f64, 0.3, 0.8, 0.0];
    let keep: Vec<Vec<f32>> = share.iter().map(|&k| vec![k as f32]).collect();
    let got = super::coverage::combine(super::coverage::Coverage {
        planes: value.iter().map(|&v| vec![v as f32]).collect(),
        models: &[model; 4],
        keep: &keep,
        snr: &[0.5, 1.0, 2.0, 5.0],
        // With these depths, the inputs' `snr` above.
        depth: &[vec![2.0], vec![3.0], Vec::new(), vec![1.0]],
        width: 1,
        height: 1,
        pad: 0,
    })[0];
    let mut expected = 0.0;
    for (with_1, with_2) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let taken = [1.0, f64::from(with_1), f64::from(with_2), 0.0];
        let alpha = [1, 2].iter().fold(1.0, |a, &i| {
            a * if taken[i] > 0.0 {
                share[i]
            } else {
                1.0 - share[i]
            }
        });
        let total: f64 = (0..4).map(|i| taken[i] * snr[i]).sum();
        let sum: f64 = (0..4).map(|i| taken[i] * snr[i] * value[i]).sum();
        expected += alpha * sum / total;
    }
    assert!((f64::from(got) - expected).abs() < 1e-6, "{got} {expected}");
}

/// A plane whose noise is `sigma` in the left half and `sigma / 3` in the
/// right, as where nine times as many frames reached, and its depth map.
fn deeper_on_the_right(plane: &[f32], sigma: f64, seed: u64) -> (Vec<f32>, LinearImage) {
    let mut normal = Normal::new(seed);
    let noisy = plane
        .iter()
        .enumerate()
        .map(|(p, &v)| {
            let sigma = if p % SIZE < SIZE / 2 {
                sigma
            } else {
                sigma / 3.0
            };
            v + (sigma * normal.sample()) as f32
        })
        .collect();
    let map = LinearImage::new(2, 1, 1, vec![10.0, 90.0]).unwrap();
    // One value for each pixel, so the step is where the noise's is.
    let whole = (0..SIZE * SIZE)
        .map(|p| map.data[usize::from(p % SIZE >= SIZE / 2)])
        .collect();
    (noisy, LinearImage::new(SIZE, SIZE, 1, whole).unwrap())
}

/// RMS of `a - b` over the columns `columns`, away from the borders.
fn residual_in(a: &[f32], b: &[f32], columns: std::ops::Range<usize>) -> f64 {
    rms((24..SIZE - 24)
        .flat_map(|y| columns.clone().map(move |x| y * SIZE + x))
        .map(|p| f64::from(a[p] - b[p])))
}

/// Two inputs of the same sharpness: one evenly deep, one nine times as
/// deep in its right half. `mapped` gives the second its depth map.
fn uneven_pair(truth: &[f32], mapped: bool) -> Vec<FusionInput> {
    let (uneven, map) = deeper_on_the_right(truth, 3.0, 41);
    let psf = || Some(FusionPsf::gaussian(4.0, 1).unwrap());
    let mut even = input(noisy(truth, 1.5, 40), 1.5);
    even.psf = psf();
    // The noise at the median depth, the mean of the two halves'.
    let sigma = 3.0 / 5.0_f64.sqrt();
    let mut uneven = input(uneven, sigma);
    uneven.psf = psf();
    if mapped {
        uneven = uneven.with_depth(&map).unwrap();
    }
    vec![even, uneven]
}

#[test]
fn an_input_counts_for_more_where_it_is_deeper() {
    let truth = render(&scene(), 4.0, (0.0, 0.0));
    let options = FusionOptions {
        edge_taper: 8.0,
        ..linear()
    };
    let with = fuse(&uneven_pair(&truth, true), &options).unwrap();
    let without = fuse(&uneven_pair(&truth, false), &options).unwrap();
    // Away from the step, each half reaches the noise of the best weights.
    for (columns, sigma) in [(24..120, 3.0_f64), (200..296, 1.0)] {
        let best = (1.0 / (1.0 / 1.5_f64.powi(2) + 1.0 / sigma.powi(2))).sqrt();
        let mapped = residual_in(&with.image.data, &truth, columns.clone());
        let plain = residual_in(&without.image.data, &truth, columns);
        assert!((mapped / best - 1.0).abs() < 0.03, "{mapped} {best}");
        assert!(mapped < 0.97 * plain, "{mapped} {plain}");
    }
}

#[test]
fn a_step_in_depth_leaves_no_step_in_the_image() {
    // Inputs of different sharpness, free of noise: what is left between
    // neighbouring columns is the change of the weights.
    let scene = Scene {
        stars: Vec::new(),
        blobs: vec![(160.0, 160.0, 14.0, 4.0e5)],
    };
    let planes = [
        render(&scene, 3.0, (0.0, 0.0)),
        render(&scene, 9.0, (0.0, 0.0)),
    ];
    let map = deeper_on_the_right(&planes[0], 1.0, 1).1;
    let mut inputs = planes.clone().map(|plane| input(plane, 1.0));
    inputs[0].psf = Some(FusionPsf::gaussian(3.0, 1).unwrap());
    inputs[1].psf = Some(FusionPsf::gaussian(9.0, 1).unwrap());
    let [sharp, broad] = inputs;
    let inputs = [sharp, broad.with_depth(&map).unwrap()];
    let fused = fuse(&inputs, &linear()).unwrap().image.data;
    // The second difference along the row through the middle, against the
    // sharper input's own.
    let bend = |plane: &[f32]| {
        (100..220)
            .map(|x| {
                let at = |x: usize| f64::from(plane[160 * SIZE + x]);
                (at(x - 1) - 2.0 * at(x) + at(x + 1)).abs()
            })
            .fold(0.0, f64::max)
    };
    assert!(
        bend(&fused) <= 1.02 * bend(&planes[0]),
        "{} {}",
        bend(&fused),
        bend(&planes[0])
    );
}

#[test]
fn an_even_depth_map_changes_nothing() {
    let scene = scene();
    let plain = fuse(&three(&scene), &unmatched()).unwrap();
    let map = LinearImage::new(5, 3, 1, vec![42.0; 15]).unwrap();
    let mapped: Vec<FusionInput> = three(&scene)
        .into_iter()
        .map(|input| input.with_depth(&map).unwrap())
        .collect();
    let mapped = fuse(&mapped, &unmatched()).unwrap();
    assert_eq!(plain.image.data, mapped.image.data);
    assert_eq!(plain.report, mapped.report);
}

#[test]
fn shares_sum_to_1_and_count_cover_and_depth() {
    let truth = render(&scene(), 4.0, (0.0, 0.0));
    let even = fuse(&uneven_pair(&truth, false), &linear()).unwrap();
    for report in &even.report.inputs {
        assert!((report.share[0] - report.weight[0]).abs() < 1e-9);
    }
    // The first input loses its left half.
    let mut inputs = uneven_pair(&truth, true);
    for (p, value) in inputs[0].image.data.iter_mut().enumerate() {
        if p % SIZE < SIZE / 2 {
            *value = f32::NAN;
        }
    }
    let fused = fuse(&inputs, &linear()).unwrap();
    let share: Vec<f64> = fused.report.inputs.iter().map(|r| r.share[0]).collect();
    assert!((share.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{share:?}");
    // On the right the second has 2.25 times the first's weight; on the
    // left, all of it. The taper takes a little more from the first.
    assert!((0.08..0.16).contains(&share[0]), "{share:?}");
}

#[test]
fn a_mosaic_is_not_taken_for_as_deep_as_its_deepest_panel() {
    // Nearly half of the master is 25 times as deep as the rest.
    const SIDE: usize = 1536;
    const DEEP: usize = 800;
    let wcs = seiza::Wcs::from_center_scale_rotation(
        (150.0, 30.0),
        ((SIDE as f64 - 1.0) / 2.0, (SIDE as f64 - 1.0) / 2.0),
        1.0,
        0.0,
        false,
    );
    let mut normal = Normal::new(5);
    let deep = |p: usize| p % SIDE >= DEEP;
    let data = (0..SIDE * SIDE)
        .map(|p| 100.0 + (normal.sample() * if deep(p) { 1.0 } else { 5.0 }) as f32)
        .collect();
    let master = LinearImage::new(SIDE, SIDE, 1, data).unwrap();
    let map = LinearImage::new(
        SIDE,
        SIDE,
        1,
        (0..SIDE * SIDE)
            .map(|p| if deep(p) { 25.0 } else { 1.0 })
            .collect(),
    )
    .unwrap();
    let prepare = |depth| {
        FusionInput::prepare(
            &master,
            &wcs,
            &wcs,
            SIDE,
            SIDE,
            &FusionPrepareOptions {
                depth,
                ..FusionPrepareOptions::default()
            },
        )
        .unwrap()
    };
    let plain = prepare(None).noise.variance(0).sqrt();
    let mapped = prepare(Some(&map));
    let sigma = mapped.noise.variance(0).sqrt();
    // Without the map, the quietest sky is the deep part's.
    assert!(plain < 1.2, "{plain}");
    assert!((sigma / 5.0 - 1.0).abs() < 0.1, "{sigma}");
    let at = |x: usize| f64::from(mapped.depth[700 * SIDE + x]);
    assert!((at(40) - 1.0).abs() < 1e-3 && (at(1200) / 25.0 - 1.0).abs() < 1e-2);
}

#[test]
fn depths_that_cannot_be_used_are_refused() {
    let plane = render(&scene(), 4.0, (0.0, 0.0));
    let mut short = input(plane.clone(), 1.0);
    short.depth = vec![1.0; 10];
    assert!(matches!(
        fuse(&[short], &linear()),
        Err(FusionError::Shape { .. })
    ));
    let mut zero = input(plane, 1.0);
    zero.depth = vec![0.0; SIZE * SIZE];
    assert!(matches!(
        fuse(&[zero], &linear()),
        Err(FusionError::Depth(_))
    ));
}
