//! A star-removal run's own fit against the trainer's, on the answers
//! `tests/fixtures/make_starless_fit_fixtures.py` recorded: the stars it
//! lists, the catalogue fit's starless estimate and model, and the reach
//! plane. The trainer measures the PSF field, finds the stars and fits them
//! through this workspace's own code, so those agree to rounding; the rest
//! is the trainer's arithmetic, ported.

use crate::bundle::tests::starless_fit;
use crate::noise::{image_map, noise_input};
use crate::starless_fit::{GalaxyEllipse, Measured, fitted_sky, haloed, reach_plane, shown_stars};
use rayon::prelude::*;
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
    haloed: usize,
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

    let (sky, model, summary) = fitted_sky(
        &image, width, height, &shown, &galaxies, &sigma, &measured, &fit,
    )
    .unwrap();
    assert_eq!(summary.psf_miss, expected.psf_miss.is_some());
    assert_eq!(summary.winged, expected.winged);
    assert_eq!(summary.haloed, expected.haloed);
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

/// splitmix64 of `index` + `seed` << 40, as a uniform in [0, 1), as
/// `make_starless_halo_fixtures.py` draws it.
fn hashed(index: u64, seed: u64) -> f64 {
    let mut z = index
        .wrapping_add(seed << 40)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * 2.0_f64.powi(-53)
}

#[test]
fn bright_stars_halos_are_measured_and_taken_out_as_the_trainer_does() {
    let directory = format!(
        "{}/tests/fixtures/starless/halo",
        env!("CARGO_MANIFEST_DIR")
    );
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{directory}/expected.json")).unwrap(),
    )
    .unwrap();
    let size = expected["size"].as_u64().unwrap() as usize;
    let stride = expected["stride"].as_u64().unwrap() as usize;
    let fit = starless_fit();
    let mut names = Vec::new();
    for (name, scene) in expected["scenes"].as_object().unwrap() {
        names.push(name.as_str());
        let number = |key: &str| scene[key].as_f64().unwrap();
        let (x, y, amount) = (number("x"), number("y"), number("amount"));
        let seed = scene["seed"].as_u64().unwrap();
        let sky = scene["sky"].as_str().unwrap();
        // A nebula about the star: `broad` (Gaussian) or on its right only.
        let nebula = scene.get("nebula").map(|nebula| {
            (
                nebula["kind"] == "broad",
                nebula["amount"].as_f64().unwrap(),
                nebula["scale"].as_f64().unwrap(),
            )
        });
        // A galaxy's light: its middle, amount, semi-axes' ratios and angle.
        let galaxy = scene.get("galaxy").map(|galaxy| {
            let value = |key: &str| galaxy[key].as_f64().unwrap();
            let axes = &galaxy["axes"];
            (
                value("x"),
                value("y"),
                value("amount"),
                axes[0].as_f64().unwrap(),
                axes[1].as_f64().unwrap(),
                value("angle").to_radians(),
            )
        });
        let known: Vec<GalaxyEllipse> = scene
            .get("galaxies")
            .map(|known| {
                serde_json::from_value::<Vec<[f64; 5]>>(known.clone())
                    .unwrap()
                    .into_iter()
                    .map(|[x, y, semi_major, semi_minor, angle_deg]| GalaxyEllipse {
                        x,
                        y,
                        semi_major,
                        semi_minor,
                        angle_deg,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut image: Vec<f32> = (0..size * size)
            .into_par_iter()
            .map(|index| {
                let (column, row) = ((index % size) as f64, (index / size) as f64);
                let sky = match sky {
                    "sloping" => 100.0 + 0.002 * (column - 1200.0),
                    "vignetted" => {
                        let edge = ((400.0 - column) / 400.0).clamp(0.0, 1.0);
                        100.0 - 6.0 * (edge * edge)
                    }
                    _ => 100.0,
                };
                let halo =
                    amount / (1.0 + ((column - x) * (column - x) + (row - y) * (row - y)) / 900.0);
                let mut light = sky + halo;
                match nebula {
                    Some((true, nebula, scale)) => {
                        let square = (column - x) * (column - x) + (row - y) * (row - y);
                        light += nebula * (-square / (2.0 * (scale * scale))).exp();
                    }
                    Some((false, nebula, scale)) => {
                        light += if column > x {
                            nebula * (-(column - x).hypot(row - y) / scale).exp()
                        } else {
                            0.0
                        };
                    }
                    None => {}
                }
                if let Some((gx, gy, galaxy, a, b, turn)) = galaxy {
                    let along = (column - gx) * turn.cos() + (row - gy) * turn.sin();
                    let across = -(column - gx) * turn.sin() + (row - gy) * turn.cos();
                    light += galaxy * (-(along / a).hypot(across / b) / 40.0).exp();
                }
                let mut total = 0.0;
                for k in 0..12 {
                    total += hashed(index as u64 * 12 + k, seed);
                }
                (light + (total - 6.0)) as f32
            })
            .collect();
        let before = image.clone();
        let mut model = vec![0.0_f32; size * size];
        let star = seiza_stars::FittedStar {
            x,
            y,
            magnitude: 0.0,
            flux: vec![expected["flux"].as_f64().unwrap()],
            flux_error: vec![1.0],
            background: vec![0.0],
            reduced_chi_squared: 1.0,
            saturated: false,
        };
        let count = haloed(
            &mut image,
            &mut model,
            size,
            size,
            &[star],
            expected["stamp_size"].as_u64().unwrap() as usize,
            &vec![1.0; size * size],
            &known,
            fit.galaxies.least_px,
            &fit.wings,
            &fit.halos,
        );
        assert_eq!(count as u64, scene["haloed"].as_u64().unwrap(), "{name}");
        let truth: Vec<f32> = std::fs::read(format!("{directory}/{name}.f32"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let side = size.div_ceil(stride);
        let mut most = 0.0_f64;
        for (at, &recorded) in truth.iter().enumerate() {
            let index = (at / side) * stride * size + (at % side) * stride;
            let change = f64::from(image[index]) - f64::from(before[index]);
            most = most.max((change - f64::from(recorded)).abs());
        }
        let taken: f64 = model.iter().map(|&value| f64::from(value)).sum();
        eprintln!(
            "{name}: {count} haloed, the change {most:.3e} off at most, {taken:.1} taken against {}",
            number("taken")
        );
        // The noise is 1, and a value of 100 holds its rounding to 1e-5.
        assert!(most < 1e-4, "{name}: {most}");
        assert!(
            (taken - number("taken")).abs() <= 1e-4 * number("taken").abs().max(1.0),
            "{name}"
        );
    }
    // Each rule is held by a scene: the strength over the sky past the halo
    // (a nebula), the bound of the faint sectors (a nebula on one side), the
    // round test (a long galaxy) and the known galaxies (a round one).
    for scene in [
        "sloping",
        "vignetted",
        "faint",
        "nebula",
        "one-sided",
        "lopsided",
        "round-galaxy",
        "known-galaxy",
        "galaxy-beside",
    ] {
        assert!(names.contains(&scene), "no {scene} scene");
    }
}

#[test]
fn a_halo_taken_before_another_star_s_is_read_by_it_as_one_star_at_a_time_reads_it() {
    // Two stars' halos a few hundred pixels apart on a sloping sky: the
    // fainter is read after the brighter's is taken, as when the two are
    // taken one call at a time.
    let size = 1800;
    let image: Vec<f32> = (0..size * size)
        .into_par_iter()
        .map(|index| {
            let (column, row) = ((index % size) as f64, (index / size) as f64);
            let halo = |x: f64, y: f64, amount: f64| {
                amount / (1.0 + ((column - x).powi(2) + (row - y).powi(2)) / 900.0)
            };
            let mut total = 0.0;
            for k in 0..12 {
                total += hashed(index as u64 * 12 + k, 9);
            }
            (100.0
                + 0.002 * column
                + halo(700.0, 900.0, 70.0)
                + halo(1150.0, 900.0, 40.0)
                + (total - 6.0)) as f32
        })
        .collect();
    let star = |x: f64, flux: f64| seiza_stars::FittedStar {
        x,
        y: 900.0,
        magnitude: 0.0,
        flux: vec![flux],
        flux_error: vec![1.0],
        background: vec![0.0],
        reduced_chi_squared: 1.0,
        saturated: false,
    };
    let (bright, faint) = (star(700.0, 2e7), star(1150.0, 1e7));
    let fit = starless_fit();
    let noise = vec![1.0_f32; size * size];
    let run = |stars: &[seiza_stars::FittedStar], sky: &mut [f32], model: &mut [f32]| {
        haloed(
            sky,
            model,
            size,
            size,
            stars,
            33,
            &noise,
            &[],
            fit.galaxies.least_px,
            &fit.wings,
            &fit.halos,
        )
    };
    let (mut together, mut together_model) = (image.clone(), vec![0.0; size * size]);
    let both = run(
        &[faint.clone(), bright.clone()],
        &mut together,
        &mut together_model,
    );
    let (mut alone, mut alone_model) = (image.clone(), vec![0.0; size * size]);
    let one = run(std::slice::from_ref(&bright), &mut alone, &mut alone_model)
        + run(std::slice::from_ref(&faint), &mut alone, &mut alone_model);
    assert_eq!(both, 2);
    assert_eq!(both, one);
    assert!(together == alone && together_model == alone_model);
}
