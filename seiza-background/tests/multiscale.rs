//! The multiscale model and the fit against a reference, on synthetic
//! fields whose gradient is known.
//!
//! The field is a sky of stars and one faint extended object, with a
//! gradient no low polynomial follows: a tilt plus a glow in one corner.
//! Each test states how much of the gradient may remain and how much of the
//! object's flux must.

use seiza_background::{
    BackgroundConfig, BackgroundFit, CorrectionMode, FittedModel, ModelConfig, ProtectedRegion,
    fit_background, fit_background_against_reference, fit_background_masked,
};

const WIDTH: usize = 512;
const HEIGHT: usize = 384;
const NOISE: f64 = 0.002;
/// The object: a round blob with this peak, twice the pixel noise, and 60
/// pixels across at three sigma: the size of one cell of an eighth of the
/// frame.
const OBJECT_PEAK: f64 = 0.004;
const OBJECT_SIGMA: f64 = 10.0;
const OBJECT_CENTER: (f64, f64) = (300.0, 170.0);

fn uniform(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1_u64 << 53) as f64
}

/// About normal, with unit variance: twelve uniform draws.
fn normal(state: &mut u64) -> f64 {
    (0..12).map(|_| uniform(state)).sum::<f64>() - 6.0
}

/// The gradient at a pixel: a tilt and a glow from the top right corner.
/// It spans about 0.05, twelve times the object's peak.
fn gradient(x: usize, y: usize) -> f64 {
    let (u, v) = (x as f64 / WIDTH as f64, y as f64 / HEIGHT as f64);
    let glow = (-((1.0 - u).powi(2) + v.powi(2)) / 0.18).exp();
    0.02 * u - 0.012 * v + 0.03 * glow
}

fn object(x: usize, y: usize) -> f64 {
    let distance = (x as f64 - OBJECT_CENTER.0).powi(2) + (y as f64 - OBJECT_CENTER.1).powi(2);
    OBJECT_PEAK * (-distance / (2.0 * OBJECT_SIGMA * OBJECT_SIGMA)).exp()
}

/// The sky with no gradient, pedestal or noise: stars and the object.
fn sky() -> Vec<f64> {
    let mut sky: Vec<f64> = (0..WIDTH * HEIGHT)
        .map(|pixel| object(pixel % WIDTH, pixel / WIDTH))
        .collect();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..260 {
        let (cx, cy) = (
            uniform(&mut state) * WIDTH as f64,
            uniform(&mut state) * HEIGHT as f64,
        );
        let peak = 0.02 + 0.6 * uniform(&mut state).powi(3);
        let sigma = 1.3 + 0.6 * uniform(&mut state);
        let reach = (5.0 * sigma) as isize;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let (x, y) = (cx as isize + dx, cy as isize + dy);
                if x < 0 || y < 0 || x >= WIDTH as isize || y >= HEIGHT as isize {
                    continue;
                }
                let distance = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                sky[y as usize * WIDTH + x as usize] +=
                    peak * (-distance / (2.0 * sigma * sigma)).exp();
            }
        }
    }
    sky
}

/// `gain` times the sky on a pedestal, with noise from `seed`, and the
/// gradient when `with_gradient`.
fn image(sky: &[f64], gain: f64, pedestal: f64, with_gradient: bool, seed: u64) -> Vec<f32> {
    let mut state = seed;
    sky.iter()
        .enumerate()
        .map(|(pixel, sky)| {
            let tilt = if with_gradient {
                gradient(pixel % WIDTH, pixel / WIDTH)
            } else {
                0.0
            };
            (pedestal + gain * sky + tilt + NOISE * normal(&mut state)) as f32
        })
        .collect()
}

fn multiscale(scale: f64) -> BackgroundConfig {
    BackgroundConfig {
        model: ModelConfig::Multiscale {
            scale,
            smoothness: 0.5,
            protection: 1.0,
        },
        ..BackgroundConfig::default()
    }
}

/// What a fit leaves of the gradient, and what it takes of the object.
struct Outcome {
    /// The largest difference between the model and the gradient, once the
    /// constant between them is taken out, over the gradient's span.
    worst_share_of_span: f64,
    /// The same as a root mean square.
    rms_share_of_span: f64,
    /// The share of the object's flux, `gain` times the blob, the corrected
    /// image keeps, as an aperture with a ring for the sky measures it.
    object_flux_kept: f64,
}

fn outcome(fit: &BackgroundFit, expected: impl Fn(usize, usize) -> f64, gain: f64) -> Outcome {
    let model = fit.render_model().unwrap();
    let errors: Vec<f64> = (0..WIDTH * HEIGHT)
        .map(|pixel| f64::from(model[pixel]) - expected(pixel % WIDTH, pixel / WIDTH))
        .collect();
    let mut sorted = errors.clone();
    sorted.sort_by(f64::total_cmp);
    let constant = sorted[sorted.len() / 2];
    let (mut low, mut high) = (f64::MAX, f64::MIN);
    for pixel in 0..WIDTH * HEIGHT {
        let value = gradient(pixel % WIDTH, pixel / WIDTH);
        low = low.min(value);
        high = high.max(value);
    }
    let span = high - low;
    let worst = errors
        .iter()
        .map(|error| (error - constant).abs())
        .fold(0.0, f64::max);
    let rms = (errors
        .iter()
        .map(|error| (error - constant).powi(2))
        .sum::<f64>()
        / errors.len() as f64)
        .sqrt();
    // The object's flux as an aperture measures it: what is within three
    // sigma of its middle, above the level of a ring around it from four
    // sigma to six. What the model holds in the aperture above what it
    // holds in the ring was taken from the object.
    let (mut inside, mut ring, mut ring_pixels, mut pixels, mut flux) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (pixel, error) in errors.iter().enumerate() {
        let (x, y) = (pixel % WIDTH, pixel / WIDTH);
        let distance =
            ((x as f64 - OBJECT_CENTER.0).powi(2) + (y as f64 - OBJECT_CENTER.1).powi(2)).sqrt();
        if distance <= 3.0 * OBJECT_SIGMA {
            inside += error;
            pixels += 1.0;
            flux += gain * object(x, y);
        } else if (4.0 * OBJECT_SIGMA..=6.0 * OBJECT_SIGMA).contains(&distance) {
            ring += error;
            ring_pixels += 1.0;
        }
    }
    let taken = inside - pixels * ring / ring_pixels;
    Outcome {
        worst_share_of_span: worst / span,
        rms_share_of_span: rms / span,
        object_flux_kept: 1.0 - taken / flux,
    }
}

#[test]
fn multiscale_removes_a_gradient_and_keeps_a_faint_object() {
    let sky = sky();
    let data = image(&sky, 1.0, 0.1, true, 0x1234_5678_9abc_def1);
    let fit = fit_background(&data, WIDTH, HEIGHT, 1, &multiscale(0.125)).unwrap();
    assert!(matches!(fit.model, FittedModel::Grid { .. }));
    let outcome = outcome(&fit, gradient, 1.0);
    // The gradient spans 0.05. No more than 8 % of that is left anywhere,
    // which is in the corner the glow comes from, and 1 % as a root mean
    // square; the object keeps 85 % of its flux.
    assert!(
        outcome.worst_share_of_span < 0.08,
        "worst {}",
        outcome.worst_share_of_span
    );
    assert!(
        outcome.rms_share_of_span < 0.01,
        "rms {}",
        outcome.rms_share_of_span
    );
    assert!(
        outcome.object_flux_kept > 0.85,
        "kept {}",
        outcome.object_flux_kept
    );
    // A quadratic, the default surface, leaves several times as much.
    let quadratic = fit_background(&data, WIDTH, HEIGHT, 1, &BackgroundConfig::default()).unwrap();
    let quadratic = self::outcome(&quadratic, gradient, 1.0);
    assert!(
        quadratic.rms_share_of_span > 2.0 * outcome.rms_share_of_span,
        "quadratic {} multiscale {}",
        quadratic.rms_share_of_span,
        outcome.rms_share_of_span
    );

    // The corrected image keeps its pedestal: the model's median level.
    let corrected = fit.correct(&data, CorrectionMode::Subtract).unwrap();
    let mut levels: Vec<f32> = corrected.clone();
    levels.sort_by(f32::total_cmp);
    let level = f64::from(levels[levels.len() / 2]);
    assert!((level - fit.reference[0]).abs() < 0.002, "level {level}");
}

#[test]
fn multiscale_leaves_an_image_without_a_gradient_unchanged() {
    let sky = sky();
    let data = image(&sky, 1.0, 0.1, false, 0x0fed_cba9_8765_4321);
    let fit = fit_background(&data, WIDTH, HEIGHT, 1, &multiscale(0.125)).unwrap();
    let corrected = fit.correct(&data, CorrectionMode::Subtract).unwrap();
    let worst = data
        .iter()
        .zip(&corrected)
        .map(|(before, after)| f64::from((before - after).abs()))
        .fold(0.0, f64::max);
    // Within 15 % of the pixel noise everywhere.
    assert!(worst < 0.15 * NOISE, "worst change {worst}");
    let outcome = outcome(&fit, |_, _| 0.0, 1.0);
    assert!(
        outcome.object_flux_kept > 0.95,
        "kept {}",
        outcome.object_flux_kept
    );
}

#[test]
fn a_protected_region_keeps_an_object_the_scale_would_follow() {
    let sky = sky();
    let data = image(&sky, 1.0, 0.1, true, 0x1234_5678_9abc_def1);
    // At a sixteenth of the frame a node's cell is half the object's size,
    // and with no protection the model follows the object.
    let mut config = BackgroundConfig {
        model: ModelConfig::Multiscale {
            scale: 1.0 / 16.0,
            smoothness: 0.5,
            protection: 0.0,
        },
        ..BackgroundConfig::default()
    };
    let open = fit_background(&data, WIDTH, HEIGHT, 1, &config).unwrap();
    let open = outcome(&open, gradient, 1.0);
    assert!(
        open.object_flux_kept < 0.5,
        "kept {}",
        open.object_flux_kept
    );

    config.protected_regions = vec![ProtectedRegion::Ellipse {
        center: [
            OBJECT_CENTER.0 / (WIDTH - 1) as f64,
            OBJECT_CENTER.1 / (HEIGHT - 1) as f64,
        ],
        radii: [
            3.0 * OBJECT_SIGMA / WIDTH as f64,
            3.0 * OBJECT_SIGMA / HEIGHT as f64,
        ],
        rotation_degrees: 0.0,
    }];
    let protected = fit_background(&data, WIDTH, HEIGHT, 1, &config).unwrap();
    assert_eq!(protected.diagnostics.protected_regions, 1);
    let protected = outcome(&protected, gradient, 1.0);
    assert!(
        protected.object_flux_kept > 0.9,
        "kept {}",
        protected.object_flux_kept
    );

    // A mask over the same pixels does the same.
    config.protected_regions.clear();
    let mask: Vec<bool> = (0..WIDTH * HEIGHT)
        .map(|pixel| {
            let (x, y) = ((pixel % WIDTH) as f64, (pixel / WIDTH) as f64);
            ((x - OBJECT_CENTER.0).powi(2) + (y - OBJECT_CENTER.1).powi(2)).sqrt()
                <= 3.5 * OBJECT_SIGMA
        })
        .collect();
    let masked = fit_background_masked(&data, WIDTH, HEIGHT, 1, Some(&mask), &config).unwrap();
    let masked = outcome(&masked, gradient, 1.0);
    assert!(
        masked.object_flux_kept > 0.9,
        "kept {}",
        masked.object_flux_kept
    );
}

#[test]
fn a_clean_reference_recovers_the_gradient_at_a_fine_scale() {
    let sky = sky();
    // The image is twice as bright as the reference's 0.7, on another
    // pedestal, with its own noise.
    let (gain, reference_gain) = (2.0, 0.7);
    let data = image(&sky, gain, 0.1, true, 0x1234_5678_9abc_def1);
    let reference = image(&sky, reference_gain, 0.03, false, 0x5555_aaaa_3333_cccc);
    // A sixteenth of the frame, where a cell is half the object's size, and
    // no protection: the reference alone keeps the object out of the model.
    let config = BackgroundConfig {
        model: ModelConfig::Multiscale {
            scale: 1.0 / 16.0,
            smoothness: 0.5,
            protection: 0.0,
        },
        ..BackgroundConfig::default()
    };
    let fit = fit_background_against_reference(&data, &reference, WIDTH, HEIGHT, 1, None, &config)
        .unwrap();
    let scale = fit.diagnostics.reference_scale.as_ref().unwrap()[0];
    // The stars both images show give the factor to 5 % of the true 2.86.
    assert!(
        (scale / (gain / reference_gain) - 1.0).abs() < 0.05,
        "scale {scale}"
    );
    let outcome = outcome(&fit, gradient, gain);
    assert!(
        outcome.worst_share_of_span < 0.04,
        "worst {}",
        outcome.worst_share_of_span
    );
    assert!(
        outcome.rms_share_of_span < 0.01,
        "rms {}",
        outcome.rms_share_of_span
    );
    assert!(
        outcome.object_flux_kept > 0.95,
        "kept {}",
        outcome.object_flux_kept
    );

    // Without the reference the same settings take most of the object.
    let alone = fit_background(&data, WIDTH, HEIGHT, 1, &config).unwrap();
    let alone = self::outcome(&alone, gradient, gain);
    assert!(
        alone.object_flux_kept < 0.5,
        "alone {} with the reference {}",
        alone.object_flux_kept,
        outcome.object_flux_kept
    );
}

#[test]
fn a_reference_leaves_an_image_without_a_gradient_unchanged() {
    let sky = sky();
    let data = image(&sky, 2.0, 0.1, false, 0x1234_5678_9abc_def1);
    let reference = image(&sky, 0.7, 0.03, false, 0x5555_aaaa_3333_cccc);
    let fit = fit_background_against_reference(
        &data,
        &reference,
        WIDTH,
        HEIGHT,
        1,
        None,
        &multiscale(1.0 / 16.0),
    )
    .unwrap();
    let corrected = fit.correct(&data, CorrectionMode::Subtract).unwrap();
    let worst = data
        .iter()
        .zip(&corrected)
        .map(|(before, after)| f64::from((before - after).abs()))
        .fold(0.0, f64::max);
    // Within half the pixel noise everywhere. The cells are a quarter the
    // size of the default scale's, and the model holds the reference's
    // noise as well, 2.9 times over.
    assert!(worst < 0.5 * NOISE, "worst change {worst}");
}

#[test]
fn a_reference_is_refused_without_the_multiscale_model_or_the_image_size() {
    let data = vec![0.1_f32; 64 * 64];
    let error = fit_background_against_reference(
        &data,
        &data,
        64,
        64,
        1,
        None,
        &BackgroundConfig::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("multiscale"), "{error}");
    let error =
        fit_background_against_reference(&data, &data[..100], 64, 64, 1, None, &multiscale(0.125))
            .unwrap_err();
    assert!(error.to_string().contains("reference"), "{error}");
}

#[test]
fn a_multiscale_fit_survives_serialization_and_color() {
    let sky = sky();
    let mono = image(&sky, 1.0, 0.1, true, 0x1234_5678_9abc_def1);
    // Three channels with the gradient at three strengths.
    let color: Vec<f32> = (0..WIDTH * HEIGHT)
        .flat_map(|pixel| {
            let tilt = gradient(pixel % WIDTH, pixel / WIDTH) as f32;
            let value = mono[pixel];
            [value, value - 0.5 * tilt, value - tilt]
        })
        .collect();
    let fit = fit_background(&color, WIDTH, HEIGHT, 3, &multiscale(0.125)).unwrap();
    let json = serde_json::to_string(&fit).unwrap();
    let restored: BackgroundFit = serde_json::from_str(&json).unwrap();
    assert_eq!(restored, fit);
    let model = fit.render_model().unwrap();
    // The third channel has no gradient: its model is flat to 5 % of the
    // span the first channel's follows.
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    for third in model.iter().skip(2).step_by(3) {
        low = low.min(*third);
        high = high.max(*third);
    }
    assert!(
        high - low < 0.05 * 0.05,
        "third channel spans {}",
        high - low
    );
    let config = serde_json::to_value(multiscale(0.125)).unwrap();
    assert_eq!(config["model"]["kind"], "multiscale");
    let read: BackgroundConfig =
        serde_json::from_str(r#"{"model":{"kind":"multiscale"}}"#).unwrap();
    assert_eq!(read, multiscale(0.125));
}
