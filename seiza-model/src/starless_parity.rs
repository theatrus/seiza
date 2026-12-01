//! A star-removal run's own fit against the trainer's, on the answers
//! `tests/fixtures/make_starless_fit_fixtures.py` recorded: the stars it
//! lists, the catalogue fit's starless estimate and model, and the reach
//! plane. The trainer measures the PSF field, finds the stars and fits them
//! through this workspace's own code, so those agree to rounding; the rest
//! is the trainer's arithmetic, ported.

use crate::bundle::tests::starless_fit;
use crate::noise::{image_map, noise_input};
use crate::starless_fit::{GalaxyEllipse, Measured, fitted_sky, reach_plane, shown_stars};
use seiza_stars::CatalogueStar;
use serde::Deserialize;

#[derive(Deserialize)]
struct Expected {
    width: usize,
    height: usize,
    catalogue: Vec<[f64; 3]>,
    galaxies: Vec<[f64; 5]>,
    clip: Option<f64>,
    global: bool,
    fwhm_px: f64,
    stars: Vec<[f64; 3]>,
    refine: Vec<bool>,
    listed: usize,
    shown: usize,
    galaxy_sources: usize,
    detected: usize,
    psf_miss: Option<f64>,
    winged: usize,
    noise_median: f32,
}

fn plane(name: &str) -> Vec<f32> {
    let path = format!(
        "{}/tests/fixtures/starless/fit/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

fn expected() -> Expected {
    let path = format!(
        "{}/tests/fixtures/starless/fit/expected.json",
        env!("CARGO_MANIFEST_DIR")
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The largest difference between `found` and `truth` where both are
/// finite, and their 99th percentile; NaN must fall on NaN.
fn differences(found: &[f32], truth: &[f32]) -> (f64, f64) {
    let mut each: Vec<f64> = Vec::with_capacity(found.len());
    for (index, (&a, &b)) in found.iter().zip(truth).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "NaN at {index}: {a} against {b}");
        if a.is_finite() {
            each.push((f64::from(a) - f64::from(b)).abs());
        }
    }
    each.sort_by(f64::total_cmp);
    (
        *each.last().unwrap(),
        each[(each.len() as f64 * 0.99) as usize],
    )
}

#[test]
fn a_run_lists_and_fits_the_stars_as_the_trainer_does() {
    let expected = expected();
    let (width, height) = (expected.width, expected.height);
    let image = plane("image.f32");
    let card = crate::bundle::tests::starless_card_reading();
    let sigma = noise_input(image_map(&image, width, height, &card), &card);
    let fit = starless_fit();
    let catalogue: Vec<CatalogueStar> = expected
        .catalogue
        .iter()
        .map(|&[x, y, magnitude]| CatalogueStar { x, y, magnitude })
        .collect();
    let galaxies: Vec<GalaxyEllipse> = expected
        .galaxies
        .iter()
        .map(|&[x, y, semi_major, semi_minor, angle_deg]| GalaxyEllipse {
            x,
            y,
            semi_major,
            semi_minor,
            angle_deg,
        })
        .collect();

    let measured = Measured::of(&image, width, height, &fit).unwrap();
    assert_eq!(measured.clip, expected.clip.map(|clip| clip as f32));
    assert_eq!(measured.field.is_global(), expected.global);
    assert!(
        ((measured.fwhm * 1000.0).round() / 1000.0 - expected.fwhm_px).abs() < 1e-9,
        "FWHM {} against {}",
        measured.fwhm,
        expected.fwhm_px
    );
    let mut median: Vec<f32> = sigma.iter().copied().filter(|v| !v.is_nan()).collect();
    assert_eq!(
        crate::stats::median_f32(&mut median).unwrap(),
        expected.noise_median
    );

    let shown = shown_stars(
        &image, width, height, &catalogue, &galaxies, &sigma, &measured, &fit,
    )
    .unwrap();
    assert_eq!(
        (
            shown.listed,
            shown.shown,
            shown.galaxy_sources,
            shown.detected
        ),
        (
            expected.listed,
            expected.shown,
            expected.galaxy_sources,
            expected.detected
        )
    );
    assert_eq!(shown.stars.len(), expected.stars.len());
    for (star, &[x, y, magnitude]) in shown.stars.iter().zip(&expected.stars) {
        assert!(
            (star.x - x).abs() < 1e-9 && (star.y - y).abs() < 1e-9,
            "{star:?} against {x}, {y}"
        );
        assert!(
            (star.magnitude - magnitude).abs() < 1e-9,
            "{star:?} against magnitude {magnitude}"
        );
    }
    assert_eq!(shown.refine, expected.refine);

    let (sky, model, summary) =
        fitted_sky(&image, width, height, &shown, &sigma, &measured, &fit).unwrap();
    assert_eq!(summary.psf_miss, expected.psf_miss.is_some());
    assert_eq!(summary.winged, expected.winged);
    assert_eq!(
        summary.refined,
        expected.refine.iter().filter(|&&r| r).count()
    );
    let noise = f64::from(expected.noise_median);
    let (sky_most, sky_typical) = differences(&sky, &plane("sky.f32"));
    let (model_most, model_typical) = differences(&model, &plane("model.f32"));
    eprintln!(
        "sky: {sky_most:.3e} at most, {sky_typical:.3e} at the 99th percentile; model: \
         {model_most:.3e}, {model_typical:.3e}; noise {noise:.3}"
    );
    assert!(sky_most < 1e-3 * noise, "sky {sky_most}");
    assert!(model_most < 1e-3 * noise, "model {model_most}");

    let reading = crate::bundle::ReachReading {
        cell_px: 8,
        core_px: 16.0,
        radius_px: 512,
        soft: 1000.0,
    };
    let reach = reach_plane(&plane("model.f32"), width, height, &reading);
    let truth = plane("reach.f32");
    let largest = truth.iter().copied().fold(0.0_f32, f32::max);
    let (reach_most, reach_typical) = differences(&reach, &truth);
    eprintln!(
        "reach: {reach_most:.3e} at most, {reach_typical:.3e} at the 99th percentile, of \
         {largest:.3e}"
    );
    assert!(reach_most < 1e-5 * f64::from(largest), "reach {reach_most}");
}
