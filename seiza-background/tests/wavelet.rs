//! Reference correction on a field with known diffuse light, stellar flux,
//! background and response. No external survey pixels or catalog needed.
use seiza_background::{
    BackgroundConfig, BackgroundFit, CorrectionMode, Error, ModelConfig, ProtectedRegion,
    SampleStatus, fit_background, fit_background_against_reference,
};

const W: usize = 512;
const H: usize = 384;
const SCALE: f64 = 2.0 / 0.7;

fn config(scale: Option<f64>) -> BackgroundConfig {
    BackgroundConfig {
        model: ModelConfig::Wavelet {
            scale: 0.125,
            smoothness: 0.5,
            reference_scale: scale.map(|gain| vec![gain]),
        },
        ..Default::default()
    }
}

fn fit(target: &[f32], reference: &[f32], config: &BackgroundConfig) -> BackgroundFit {
    fit_background_against_reference(target, reference, W, H, 1, None, config).unwrap()
}

fn raster(f: impl Fn(f64, f64) -> f64) -> Vec<f32> {
    (0..W * H)
        .map(|i| {
            f(
                (i % W) as f64 / (W - 1) as f64,
                (i / W) as f64 / (H - 1) as f64,
            ) as f32
        })
        .collect()
}

fn nebula(x: f64, y: f64) -> f64 {
    let cloud = (-((x - 0.45).powi(2) / 0.115 + (y - 0.56).powi(2) / 0.06)).exp();
    let lane =
        (-((x - 0.68 + 0.14 * (7. * y).sin()).powi(2) / 0.008 + (y - 0.39).powi(2) / 0.1)).exp();
    0.006 * cloud - 0.003 * lane
}

fn glow(x: f64, y: f64) -> f64 {
    0.02 * x - 0.012 * y + 0.03 * (-((1. - x).powi(2) + y * y) / 0.18).exp()
}

fn response(x: f64, y: f64) -> f64 {
    1.0 - 0.38 * ((x - 0.52).powi(2) + (y - 0.47).powi(2))
}

fn random(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1_u64 << 53) as f64
}

/// Conserve integrated stellar flux as the PSF broadens. The sky contains
/// positive and negative diffuse structure, up to half a frame across.
fn field(reference_sigma: f64) -> (Vec<f32>, Vec<f32>) {
    let mut state = 0x2e8d_3951_aa8e_2149;
    let mut target = raster(|x, y| 0.1 + 2.0 * nebula(x, y) + glow(x, y));
    let mut reference = raster(|x, y| 0.03 + 0.7 * nebula(x, y));
    for _ in 0..260 {
        let cx = random(&mut state) * W as f64;
        let cy = random(&mut state) * H as f64;
        let peak = 0.02 + 0.55 * random(&mut state).powi(3);
        for (img, sigma, gain) in [
            (&mut target, 1.4, 2.0),
            (&mut reference, reference_sigma, 0.7),
        ] {
            let radius = (sigma * 5.0).ceil() as usize;
            let amplitude = gain * peak * (1.4 / sigma).powi(2);
            for y in (cy as usize).saturating_sub(radius)..(cy as usize + radius + 1).min(H) {
                for x in (cx as usize).saturating_sub(radius)..(cx as usize + radius + 1).min(W) {
                    let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                    img[y * W + x] += (amplitude * (-d2 / (2.0 * sigma * sigma)).exp()) as f32;
                }
            }
        }
    }
    for value in target.iter_mut().chain(&mut reference) {
        let normal = (0..12).map(|_| random(&mut state)).sum::<f64>() - 6.0;
        *value += (normal * 0.002) as f32;
    }
    (target, reference)
}

fn error(surface: &[f32], truth: &[f32]) -> (f64, f64, f64) {
    // An additive constant is unconstrained. Remove only that constant.
    let n = surface.len() as f64;
    let offset = surface
        .iter()
        .zip(truth)
        .map(|(a, b)| f64::from(a - b))
        .sum::<f64>()
        / n;
    let sky = raster(|x, y| 2.0 * nebula(x, y));
    let center = sky.iter().copied().map(f64::from).sum::<f64>() / n;
    let (mut rms, mut peak, mut covariance, mut variance) = (0.0, 0.0_f64, 0.0, 0.0);
    for ((a, b), s) in surface.iter().zip(truth).zip(sky) {
        let e = f64::from(a - b) - offset;
        rms += e * e;
        peak = peak.max(e.abs());
        covariance += e * (f64::from(s) - center);
        variance += (f64::from(s) - center).powi(2);
    }
    ((rms / n).sqrt(), peak, 1.0 - covariance / variance)
}

#[test]
fn recovers_a_corner_glow_without_fitting_the_nebula_or_dark_lane() {
    for sigma in [1.4, 2.8] {
        let (target, reference) = field(sigma);
        let model = fit(&target, &reference, &config(None));
        let matching = model.diagnostics.matching.as_ref().unwrap();
        let gain = model.diagnostics.reference_scale.as_ref().unwrap()[0];
        let (rms, peak, retained) = error(&model.render_model().unwrap(), &raster(glow));
        assert_eq!(matching.mode, CorrectionMode::Subtract);
        assert!(matching.matches[0] > 100);
        assert!(matching.levels >= 3);
        assert!(matching.correlation.as_ref().unwrap()[0] > 0.95);
        assert!(
            (gain / SCALE - 1.0).abs() < 0.05,
            "sigma={sigma} gain={gain}"
        );
        assert!(
            rms < 0.0005 && peak < 0.007,
            "sigma={sigma} rms={rms} peak={peak}"
        );
        assert!(
            (retained - 1.0).abs() < 0.05,
            "sigma={sigma} retained={retained}"
        );
    }
}

#[test]
fn separates_a_multiplicative_response_from_additive_light() {
    let (mut target, reference) = field(1.4);
    let before_vignetting = target.clone();
    let gain = raster(response);
    target.iter_mut().zip(&gain).for_each(|(t, g)| *t *= g);
    let illumination = BackgroundConfig {
        model: ModelConfig::Illumination,
        ..Default::default()
    };
    let fit = fit(&target, &reference, &illumination);
    let matching = fit.diagnostics.matching.as_ref().unwrap();
    assert_eq!(matching.mode, CorrectionMode::Divide);
    assert_eq!(matching.levels, 0);
    assert!(fit.correct(&target, CorrectionMode::Subtract).is_err());
    let actual = fit.render_model().unwrap();
    let errors: Vec<_> = actual
        .iter()
        .zip(gain)
        .map(|(a, g)| f64::from(a / g) / SCALE)
        .collect();
    let average = errors.iter().sum::<f64>() / errors.len() as f64;
    let rms = (errors
        .iter()
        .map(|e| (e / average - 1.0).powi(2))
        .sum::<f64>()
        / errors.len() as f64)
        .sqrt();
    assert!(
        (average - 1.0).abs() < 0.03 && rms < 0.015,
        "relative response rms={rms} average={average}"
    );
    let flat = fit.correct(&target, CorrectionMode::Divide).unwrap();
    let after =
        fit_background_against_reference(&flat, &reference, W, H, 1, None, &config(None)).unwrap();
    let corrected = after.correct(&flat, CorrectionMode::Subtract).unwrap();
    // A fitted illumination stays positive and leaves the exposure at its median.
    assert!(actual.iter().all(|v| *v > 0.0));
    // Recover the original stars and diffuse sky up to an arbitrary
    // pedestal and the median illumination left by division.
    let exposure = fit.reference[0] / SCALE;
    let expected: Vec<_> = before_vignetting
        .iter()
        .zip(raster(glow))
        .map(|(t, g)| (f64::from(t - g) * exposure) as f32)
        .collect();
    let (rms, peak, retained) = error(&corrected, &expected);
    assert!(rms < 0.0006 && peak < 0.04, "rms={rms} peak={peak}");
    assert!((retained - 1.0).abs() < 0.05, "retained={retained}");
}

#[test]
fn forced_scale_pairs_identical_pixels_even_with_missing_data_and_masks() {
    let mut reference = raster(|x, y| 0.1 + nebula(x, y) + 0.04 * (120.0 * x + 97.0 * y).sin());
    let mut target: Vec<_> = reference
        .iter()
        .zip(raster(|x, y| 0.04 * x - 0.01 * y))
        .map(|(r, s)| 1.5 * r + s)
        .collect();
    let mut mask = vec![false; W * H];
    for i in 0..target.len() {
        let (x, y) = (i % W, i / W);
        if i % 7 == 0 || (110..195).contains(&x) && (180..255).contains(&y) {
            reference[i] = f32::NAN;
            target[i] = 300.0;
        }
        if x == 277 || (320..390).contains(&x) && (100..210).contains(&y) {
            mask[i] = true;
            target[i] = 500.0;
        }
        if (x as f64 / W as f64 - 0.3).hypot(y as f64 / H as f64 - 0.28) < 0.07 {
            target[i] = 800.0;
        }
    }
    target[W + 1] = f32::NAN;
    let mut opts = config(Some(1.5));
    opts.protected_regions.push(ProtectedRegion::Ellipse {
        center: [0.3, 0.28],
        radii: [0.08, 0.08],
        rotation_degrees: 0.,
    });
    let fit =
        fit_background_against_reference(&target, &reference, W, H, 1, Some(&mask), &opts).unwrap();
    let info = fit.diagnostics.matching.as_ref().unwrap();
    assert!(info.coverage < 0.9 && info.coverage > 0.6);
    assert!(info.correlation.is_none());
    assert_eq!(info.matches, vec![0]);
    assert_eq!(fit.diagnostics.protected_regions, 1);
    let (rms, peak, _) = error(
        &fit.render_model().unwrap(),
        &raster(|x, y| 0.04 * x - 0.01 * y),
    );
    assert!(
        rms < 0.00003 && peak < 0.00025,
        "masked plane rms={rms} peak={peak}"
    );
    let corrected = fit.correct(&target, CorrectionMode::Subtract).unwrap();
    assert!(corrected[W + 1].is_nan());
    assert!(fit.correct(&target, CorrectionMode::Divide).is_err());
}

#[test]
fn refuses_unconstrained_or_unrelated_references_and_accepts_a_known_scale() {
    let (target, reference) = field(1.4);
    assert!(matches!(
        fit_background(&target, W, H, 1, &config(None)),
        Err(Error::InvalidConfig(_))
    ));
    for bad in [vec![1.0; W * H], reference.iter().rev().copied().collect()] {
        assert!(matches!(
            fit_background_against_reference(&target, &bad, W, H, 1, None, &config(None)),
            Err(Error::ReferenceMismatch { channel: 0, .. })
        ));
    }
    for cfg in [config(Some(1.0)), config(None)] {
        for hole in [
            (0..W * H).map(|i| i % W < W * 3 / 4).collect::<Vec<_>>(),
            (0..W * H).map(|i| i % W >= W * 2 / 3).collect(),
            (0..W * H)
                .map(|i| i % W >= W / 2 && i / W < H / 2)
                .collect(),
        ] {
            assert!(matches!(
                fit_background_against_reference(&target, &reference, W, H, 1, Some(&hole), &cfg),
                Err(Error::ReferenceCoverage { .. })
            ));
        }
    }
    let plane = raster(|x, y| x + y);
    let manual = fit(&plane, &vec![0.0; W * H], &config(Some(1.)));
    assert_eq!(manual.diagnostics.reference_scale, Some(vec![1.0]));
    assert!(matches!(
        fit_background_against_reference(
            &plane,
            &vec![1.0; W * H],
            W,
            H,
            1,
            None,
            &config(Some(1e40))
        ),
        Err(Error::InvalidFit(_))
    ));
    for scale in [-1., 0., f64::NAN, f64::INFINITY] {
        assert!(matches!(
            config(Some(scale)).validate(),
            Err(Error::InvalidConfig(_))
        ));
    }
    assert!(matches!(
        fit_background_against_reference(
            &[0.; 256],
            &[0.; 256],
            16,
            16,
            1,
            None,
            &config(Some(1.))
        ),
        Err(Error::InvalidImage(_))
    ));
}

#[test]
fn signed_details_survive_round_trip_rejection_and_tiled_rgb_correction() {
    let config: BackgroundConfig =
        serde_json::from_str(r#"{"model":{"kind":"wavelet","referenceScale":[2.0,1.5,0.7]}}"#)
            .unwrap();
    let mut signal = Vec::new();
    let mut reference = Vec::new();
    for (i, v) in raster(nebula).into_iter().enumerate() {
        let g = ((i % W) as f32 * std::f32::consts::TAU * 3.0 / W as f32).sin() * 0.005;
        reference.extend([v, 2. * v, 3. * v]);
        signal.extend([2. * v + g, 3. * v - g, 2.1 * v + 2. * g]);
    }
    for y in 128..140 {
        for x in 120..132 {
            signal[(y * W + x) * 3] += 1.;
        }
    }
    let fit =
        fit_background_against_reference(&signal, &reference, W, H, 3, None, &config).unwrap();
    let stored: BackgroundFit = serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap();
    let corrected = fit
        .correct_with_strength(&signal, CorrectionMode::Subtract, 0.65)
        .unwrap();
    assert!(
        fit.samples
            .iter()
            .any(|s| s.status != SampleStatus::Accepted)
    );
    let (x, y, w, h) = (40, 150, 258, 108);
    let tile = |image: &[f32]| {
        (y..y + h)
            .flat_map(|row| {
                image[(row * W + x) * 3..(row * W + x + w) * 3]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>()
    };
    let mut part = tile(&signal);
    stored
        .correct_region_in_place_with_strength(
            &mut part,
            x,
            y,
            w,
            h,
            CorrectionMode::Subtract,
            0.65,
        )
        .unwrap();
    assert_eq!(tile(&corrected), part);
    let mut coarse = config.clone();
    if let ModelConfig::Wavelet { ref mut scale, .. } = coarse.model {
        *scale = 0.5;
    }
    let smooth =
        fit_background_against_reference(&signal, &reference, W, H, 3, None, &coarse).unwrap();
    let model = fit.render_model().unwrap();
    let coarse_model = smooth.render_model().unwrap();
    let index = (120 * W + 50) * 3;
    assert!(model[index] > 0.003 && model[index + 1] < -0.003);
    // Compare the response over all three cycles, including the edges.
    let amplitude = |image: &[f32], ch| {
        let projection: f64 = image
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(i, pixel)| {
                let phase = (i % W) as f64 * std::f64::consts::TAU * 3.0 / W as f64;
                f64::from(pixel[ch]) * phase.sin()
            })
            .sum();
        2.0 * projection / (W * H) as f64
    };
    for (ch, expected) in [0.005, -0.005, 0.01].into_iter().enumerate() {
        let fine = amplitude(&model, ch) / expected;
        let coarse = amplitude(&coarse_model, ch) / expected;
        assert!(fine > 0.75 && fine < 1.05, "channel {ch} fine={fine}");
        assert!(
            coarse.abs() < 0.5 && fine - coarse > 0.35,
            "channel {ch} fine={fine} coarse={coarse}"
        );
    }
    let wrong = vec![0.; W * H];
    assert!(matches!(
        fit_background_against_reference(&wrong, &wrong, W, H, 1, None, &config),
        Err(Error::InvalidConfig(_))
    ));
}

#[test]
fn a_steep_smooth_gradient_is_not_stellar_contamination() {
    let target = raster(|x, y| 0.1 + glow(x, y) + 2.0 * nebula(x, y));
    let reference = raster(|x, y| 0.03 + 0.7 * nebula(x, y));
    let model = fit(&target, &reference, &config(None));
    let (rms, peak, retained) = error(&model.render_model().unwrap(), &raster(glow));
    assert!(
        rms < 0.00025 && peak < 0.003,
        "starless rms={rms} peak={peak}"
    );
    assert!((retained - 1.0).abs() < 0.04, "retained={retained}");
}

#[test]
fn rounding_and_missing_pixels_cannot_turn_two_gradients_into_a_match() {
    let target = raster(|x, y| 0.35 + 0.07 * x - 0.05 * y);
    let mask: Vec<_> = (0..W * H).map(|i| i % 5 == 2).collect();
    for reference in [
        raster(|x, y| 0.01 + 0.01 * x - 0.003 * y),
        raster(|x, y| 0.1 + (x - 0.4).powi(2) + (y - 0.6).powi(2)),
    ] {
        for exclusion in [None, Some(mask.as_slice())] {
            assert!(matches!(
                fit_background_against_reference(
                    &target,
                    &reference,
                    W,
                    H,
                    1,
                    exclusion,
                    &config(None)
                ),
                Err(Error::ReferenceMismatch { channel: 0, .. })
            ));
        }
    }
}

#[test]
fn an_independent_colour_scale_is_measured_per_channel_in_any_pool() {
    let (t, r) = field(1.4);
    let mut target = Vec::new();
    let mut reference = Vec::new();
    for (i, (&t, &r)) in t.iter().zip(&r).enumerate() {
        target.extend([t, 0.5 * t + 0.1, 0.09 + t * 2.0]);
        reference.extend([r, 2.0 * r, 0.8 * r]);
        if i % 61 == 0 {
            reference[3 * i + 1] = f32::NAN;
        }
    }
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                fit_background_against_reference(&target, &reference, W, H, 3, None, &config(None))
                    .unwrap()
            })
    };
    let one = run(1);
    assert_eq!(one, run(4));
    for (got, expected) in
        one.diagnostics
            .reference_scale
            .unwrap()
            .iter()
            .zip([SCALE, SCALE * 0.25, SCALE * 2.5])
    {
        assert!((got / expected - 1.0).abs() < 0.03);
    }
}

#[test]
fn a_small_field_cannot_confirm_illumination_with_the_same_aperture_twice() {
    // A 10 by 10 grid has enough fine contrasts, but fewer than 32 can
    // be measured through the wider aperture.
    let size = 120;
    let mut seed = 42;
    let contrasts: Vec<f32> = (0..100).map(|_| random(&mut seed) as f32).collect();
    let sky: Vec<_> = (0..size * size)
        .map(|i| contrasts[(i / size / 12) * 10 + (i % size / 12)])
        .collect();
    let target: Vec<_> = sky.iter().map(|v| 0.3 + 1.5 * v).collect();
    let cfg = BackgroundConfig {
        model: ModelConfig::Illumination,
        ..Default::default()
    };
    assert!(matches!(
        fit_background_against_reference(&target, &sky, size, size, 1, None, &cfg),
        Err(Error::ReferenceMismatch { channel: 0, .. })
    ));
}

#[test]
fn inconsistent_responses_in_two_apertures_refuse_a_division() {
    // Finer and broader structures follow incompatible brightness laws.
    let signal = |x: f64, y: f64, slope: f64| {
        0.12 + 0.03 * (22.0 * x).sin() * (18.0 * y).cos()
            + 0.011 * (94.0 * x).sin() * (70.0 * y).cos() * (1.0 + slope * (x - 0.5))
    };
    let target = raster(|x, y| signal(x, y, 0.6));
    let reference = raster(|x, y| signal(x, y, 0.0));
    let cfg = BackgroundConfig {
        model: ModelConfig::Illumination,
        ..Default::default()
    };
    let result = fit_background_against_reference(&target, &reference, W, H, 1, None, &cfg);
    assert!(
        matches!(result, Err(Error::InconsistentIllumination { channel: 0, rms }) if rms > 0.03)
    );
}

#[test]
fn measured_diffuse_contrast_can_disagree_with_the_stars() {
    // The same H-alpha line through filters of different widths.
    // The stellar continuum has a larger brightness ratio than the sky.
    let (w, h) = (4096, 768);
    let mut reference = Vec::with_capacity(w * h);
    let mut target = Vec::with_capacity(w * h);
    let mut state = 0x836e_897f_12c1_7a5e;
    for y in 0..h {
        for x in 0..w {
            let sky = 0.012 * (x as f64 * 0.0145).sin() * (y as f64 * 0.018).cos();
            let star = if random(&mut state) < 0.003 {
                0.05 + 0.5 * random(&mut state)
            } else {
                0.0
            };
            let gradient = glow(x as f64 / (w - 1) as f64, y as f64 / (h - 1) as f64);
            target.push(
                (0.1 + 1.8 * sky + 5.0 * star + gradient + 0.001 * (random(&mut state) - 0.5))
                    as f32,
            );
            reference.push((0.02 + sky + star + 0.001 * (random(&mut state) - 0.5)) as f32);
        }
    }
    let fit = fit_background_against_reference(&target, &reference, w, h, 1, None, &config(None))
        .unwrap();
    let info = &fit.diagnostics;
    assert_eq!(info.matching.as_ref().unwrap().diffuse, [true]);
    assert!((info.reference_scale.as_ref().unwrap()[0] - 1.8).abs() < 0.015);
}

#[test]
fn a_horizontal_glow_cannot_cancel_the_evidence_in_vertical_filaments() {
    let (w, h) = (1152, 864);
    let mut target = Vec::new();
    let mut reference = Vec::new();
    for y in 0..h {
        let v = y as f64 / (h - 1) as f64;
        let glow = 0.06 * (-0.5 * ((v - 0.475) / 0.065).powi(2)).exp();
        for x in 0..w {
            let u = x as f64 / (w - 1) as f64;
            let sky = 0.1 + 0.004 * (12. * std::f64::consts::TAU * u).sin();
            reference.push(sky as f32);
            target.push((1.6 * sky + glow) as f32);
        }
    }
    let model = fit_background_against_reference(&target, &reference, w, h, 1, None, &config(None))
        .unwrap();
    assert!((model.diagnostics.reference_scale.unwrap()[0] - 1.6).abs() < 0.005);
}

#[test]
fn a_mask_can_leave_only_the_narrower_photometric_aperture() {
    let (w, h) = (1152, 768);
    let mut target = Vec::new();
    let mut reference = Vec::new();
    let mut mask = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let sky = (x as f32 * 0.033).sin() * 0.01 + 0.1;
            target.push(2.0 * sky + x as f32 * 0.00003);
            reference.push(sky);
            // A row of missing cells every twelve rows breaks every
            // 13-tap aperture, with room left for a 9-tap aperture.
            mask.push((y / 12) % 12 == 0);
        }
    }
    for exclusion in [None, Some(mask.as_slice())] {
        let fit = fit_background_against_reference(
            &target,
            &reference,
            w,
            h,
            1,
            exclusion,
            &config(None),
        )
        .unwrap();
        assert!((fit.diagnostics.reference_scale.unwrap()[0] - 2.0).abs() < 1.0e-4);
    }
}

#[test]
fn a_saturated_survey_core_cannot_pull_the_gradient_through_the_nebula() {
    // Well resolved wings in both frames, but the survey clips over
    // several cells. Even the neighbours of a bad cell can be bad.
    let cloud = |x: f64, y: f64| {
        nebula(x, y) + 0.8 * (-((x - 0.43).powi(2) + (y - 0.55).powi(2)) / 0.005).exp()
    };
    let t = raster(|x, y| 0.1 + glow(x, y) + 2.0 * cloud(x, y));
    let r = raster(|x, y| 0.03 + 0.7 * cloud(x, y).min(0.08));
    let fit = fit(&t, &r, &config(Some(SCALE)));
    let (rms, peak, _) = error(&fit.render_model().unwrap(), &raster(glow));
    assert!(rms < 0.0005 && peak < 0.004, "rms={rms} peak={peak}");
    assert!(fit.diagnostics.rejected_residual > 5);
    assert!(fit.diagnostics.accepted_samples > fit.diagnostics.candidate_samples * 3 / 4);
}

#[test]
fn a_local_glow_without_a_bright_survey_object_still_belongs_in_the_model() {
    let fast = |x: f64, y: f64| {
        0.02 * x - 0.01 * y + 0.14 * (-((x - 0.85).powi(2) + (y - 0.25).powi(2)) / 0.018).exp()
    };
    let t = raster(|x, y| 0.1 + 2.0 * nebula(x, y) + fast(x, y));
    let r = raster(|x, y| 0.03 + 0.7 * nebula(x, y));
    let fit = fit(&t, &r, &config(Some(SCALE)));
    let (rms, peak, _) = error(&fit.render_model().unwrap(), &raster(fast));
    // Its width is less than twice the cutoff. At least 85% of its
    // peak must be recovered, as before adding source exclusion.
    assert!(rms < 0.002 && peak < 0.14 * 0.15, "rms={rms} peak={peak}");
}
